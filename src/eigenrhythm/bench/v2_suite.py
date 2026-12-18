"""Unified honest evaluation suite for `encoder_v2` (and `encoder_v1`) checkpoints (`#578`).

Evaluates Stage-1 or Stage-2 standalone audio encoder checkpoints end-to-end across:
  1. `bench_p6` (Pure-Audio 0%-CF, Stage-1 Cold/CF-proj, STRM Stage-2, strict 5-fold 0-play-artist)
  2. `ug1k` (Cold, Ultra 5-40, Indie 41-500, Warm/R6, STRM Stage-2, exact MBID/NFKD zero-leakage audit)
  3. `MagnaTagATune` (official 12/1/3 + unseen-artist ROC-AUC / PR-AUC linear probes)
  4. `Spotify MPD` (strictly separated & labeled `0%-CF (Pure Audio)` vs `LB-CF Cross-Platform Transfer`)
  5. `library.db` (strictly read-only `mode=ro` chronological + unseen-artist holdout)

Every ranking benchmark reports disjoint-val calibrated `bits_per_play`, `bits_saved_vs_uniform`,
and `bits_saved_vs_pop` using `eval_harness.calibrate_softmax_temperature` and
`eval_harness.compute_bits_per_play_metrics` with zero test leakage. When both Stage-1 and Stage-2
checkpoints are provided, verifies exact acoustic head non-forgetting (`max_abs_diff == 0.0`).
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import sqlite3
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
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
    evaluate_audio_linear_probe,
    fit_coldstart_bg_grams,
    fit_coldstart_train_pop_log,
    load_mtt_official_split,
)
from eigenrhythm.bench.bench_1k_p6 import (
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_emb_cache import (
    CACHE_SCHEMA_VERSION,
    SharedEmbeddingStore,
    _atomic_save_npz,
    default_shared_emb_cache_dir,
    file_sha256,
    infer_arch_preset,
    infer_model_head_set,
)
from eigenrhythm.bench.eval_harness import (
    CallableRankerPlugin,
    Stage2RankerPlugin,
    _masks_from_pools_and_targets,
    assert_depth_variance_flat,
    assert_neural_health,
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
    eval_bench_p6,
    eval_bench_ug1k,
    eval_personal_library_ro,
    eval_strict_5fold,
    load_personal_readonly_context,
    run_hard_gates,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    fit_external_taste_precision,
)
from eigenrhythm.bench.fast_eval import (
    canonicalize_entity_artist_ids,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    load_fast_pack,
)
from eigenrhythm.bench.personal_p6f import build_universe_readonly
from eigenrhythm.bench.phase6g import (
    _build_setrank_dataset_chunked,
    _tune_splice_alpha_internal,
    make_p6g_stage1_specs,
    make_p6g_v3_config,
    sample_disjoint_external_users,
)
from eigenrhythm.bench.phase7_eval import (
    _l2_norm,
    _pca_whiten_safe,
    audit_catalog_mbid_and_nfkd_overlap,
)
from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, load_ug1k_corpus
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE, extract_stft_features_numpy
from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1, EncoderV1Config
from eigenrhythm.encoder_v2.distill import apply_ema_state_to_model
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.model.data import load_store
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.eval import _hash_holdout
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.phase8_wave2 import STRMStage2Ranker, infer_cf_feature_indices
from eigenrhythm.model.reranker_v1 import splice_top_k_scores
from eigenrhythm.model.setrank_v2 import (
    SETRANK_ARTIST_FEATURES,
    SETRANK_SINGLE_TRACK_FEATURES,
    build_setrank_features,
    precompute_catalog_setrank_aux,
)
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    make_loo_artist_embeddings,
    train_attentive_stats_cf_projector,
)

log = logging.getLogger(__name__)

ACOUSTIC_NON_FORGETTING_HEADS_V1: tuple[str, ...] = (
    "stream_compact",
    "stem_active",
    "mulan_emb",
    "clap2_emb",
    "dynamics_16",
    "trajectory",
)
ACOUSTIC_NON_FORGETTING_HEADS_V2: tuple[str, ...] = (
    "stream_compact",
    "stem_active",
    "mulan_emb",
    "clap2_emb",
    "clap2_l_emb",
    "mert_emb",
    "acoustic_mrl_emb",
    "dynamics_16",
    "trajectory",
)

# Explicit Spotify MPD regime labels (prevents conflating 0%-CF pure audio with LB-CF transfer).
MPD_REGIME_PURE_AUDIO_0PCT_CF = "0%-CF (pure_audio_stage1)"
MPD_REGIME_LB_CF_TRANSFER = "LB-CF cross-platform transfer (no_ext_pop)"
MPD_REGIME_LB_CF_TRANSFER_EXT_POP = "LB-CF cross-platform transfer (+ ext_pop)"


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{os.getpid()}_{path.name}")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{os.getpid()}_{path.name}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _strip_orig_mod_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if any(k.startswith("_orig_mod.") for k in state):
        return {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    return state


def load_encoder_checkpoint(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    with_teacher_heads: bool = False,
    use_ema: bool = True,
    strip_untrained_trajectory_delta: bool = False,
) -> tuple[EigenRhythmEncoderV1 | EncoderV2Base, dict[str, Any]]:
    """Auto-detect and load an `encoder_v2` or `encoder_v1` checkpoint into eval mode."""
    p = Path(ckpt_path)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    is_v2 = (
        ckpt.get("schema_version") == "encoder_v2_ckpt_v1"
        or "model_state" in ckpt
        or (isinstance(ckpt.get("cfg"), dict) and "backbone_type" in ckpt["cfg"])
    )

    ema_available = False
    ema_max_diff = 0.0
    traj_delta_untrained = False
    traj_delta_stripped = False

    if is_v2:
        raw_cfg = dict(ckpt.get("cfg") or {})
        raw_cfg["with_teacher_heads"] = bool(with_teacher_heads)
        cfg_v2 = EncoderV2BaseConfig.from_dict(raw_cfg)
        model: EigenRhythmEncoderV1 | EncoderV2Base = EncoderV2Base(cfg_v2)
        state = _strip_orig_mod_prefix(ckpt.get("model_state", ckpt.get("model", {})))
        if not with_teacher_heads:
            drop_prefixes = (
                "teacher_proj.",
                "mert_ep_alf_proj.",
                "mert_teacher_groups_proj.",
                "clap2_mid_proj.",
                "cf_branch.svd_head.",
            )
            state = {k: v for k, v in state.items() if not k.startswith(drop_prefixes)}
        model.load_state_dict(state, strict=True)
        ema_state = ckpt.get("ema_state")
        ema_available = bool(isinstance(ema_state, dict) and ema_state)
        ema_loaded = False
        if use_ema and ema_available:
            ema_info = apply_ema_state_to_model(model, ema_state)
            ema_loaded = bool(ema_info.get("loaded", False))
            ema_max_diff = float(ema_info.get("max_diff_vs_model_state", 0.0))
        traj_delta_untrained = bool(model.is_trajectory_delta_untrained())
        if strip_untrained_trajectory_delta and traj_delta_untrained:
            model.set_trajectory_delta_enabled(False)
            traj_delta_stripped = True
        if ckpt.get("stage2_frozen_trunk", False):
            model.enter_stage2_frozen_trunk()
        family = "encoder_v2"
    else:
        ema_loaded = False
        raw_cfg = dict(ckpt.get("cfg") or {})
        tier = str(ckpt.get("tier") or raw_cfg.get("tier") or "base")
        if raw_cfg:
            if "mrl_dims" in raw_cfg:
                raw_cfg["mrl_dims"] = tuple(int(x) for x in raw_cfg["mrl_dims"])
            raw_cfg["with_teacher_heads"] = bool(with_teacher_heads)
            cfg_v1 = EncoderV1Config(**raw_cfg)
        else:
            cfg_v1 = EncoderV1Config.base(with_teacher_heads=with_teacher_heads) if tier == "base" else EncoderV1Config.nano(with_teacher_heads=with_teacher_heads)
        model = EigenRhythmEncoderV1(cfg_v1)
        state = _strip_orig_mod_prefix(ckpt.get("model", ckpt.get("model_state", {})))
        if not with_teacher_heads:
            drop_prefixes = ("teacher_proj.", "pool_mert.", "mert_teacher_head.", "svd_head.")
            state = {k: v for k, v in state.items() if not k.startswith(drop_prefixes)}
        model.load_state_dict(state, strict=True)
        family = "encoder_v1"

    model.to(device)
    model.eval()
    extra_dict = ckpt.get("extra") if isinstance(ckpt.get("extra"), dict) else {}
    s2_init_dict = extra_dict.get("stage2_init") if isinstance(extra_dict.get("stage2_init"), dict) else {}
    stage2_init_from_ema = bool(s2_init_dict.get("loaded_from_ema", False))
    meta = {
        "path": str(p),
        "family": family,
        "stage": str(ckpt.get("stage", "unknown")),
        "step": int(ckpt.get("step", 0)),
        "arch_version": str(ckpt.get("arch_version") or getattr(model.cfg, "arch_version", "unknown")),
        "stem_type": str(getattr(model.cfg, "stem_type", "legacy")),
        "stage2_frozen_trunk": bool(ckpt.get("stage2_frozen_trunk", False)),
        "stage2_init_from_ema": stage2_init_from_ema,
        "ema_available": bool(ema_available),
        "loaded_from_ema": bool(ema_loaded),
        "ema_max_diff_vs_model_state": round(float(ema_max_diff), 6),
        "trajectory_delta_untrained": bool(traj_delta_untrained),
        "trajectory_delta_stripped": bool(traj_delta_stripped),
        "param_counts": model.count_parameters(),
    }
    return model, meta


def verify_stage1_vs_stage2_non_forgetting(
    stage1_model_or_ckpt: EigenRhythmEncoderV1 | EncoderV2Base | str | Path,
    stage2_model_or_ckpt: EigenRhythmEncoderV1 | EncoderV2Base | str | Path,
    *,
    feats: torch.Tensor | None = None,
    aux_stats: torch.Tensor | None = None,
    strict: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 7,
    use_ema: bool | None = None,
) -> dict[str, Any]:
    """Verify `max_abs_diff == 0.0` on all acoustic serving heads between Stage-1 and Stage-2.

    When checkpoint paths are passed and `use_ema is None` (auto-match), automatically matches
    Stage-1 EMA weights whenever Stage-2 records `extra["stage2_init"]["loaded_from_ema"] == True`,
    and falls back to raw `model_state` otherwise. Passing explicit `use_ema=True/False` forces
    that EMA loading mode for both checkpoints.
    """
    if str(device).startswith("cuda") and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False

    meta1: dict[str, Any] | None = None
    meta2: dict[str, Any] | None = None
    if isinstance(stage2_model_or_ckpt, (str, Path)):
        s2_load_ema = True if use_ema is None else bool(use_ema)
        m2, meta2 = load_encoder_checkpoint(
            stage2_model_or_ckpt, device=device, with_teacher_heads=False, use_ema=s2_load_ema
        )
    else:
        m2 = stage2_model_or_ckpt

    if isinstance(stage1_model_or_ckpt, (str, Path)):
        if use_ema is not None:
            s1_load_ema = bool(use_ema)
        elif meta2 is not None and meta2.get("stage2_init_from_ema", False):
            s1_load_ema = True
        else:
            s1_load_ema = False
        m1, meta1 = load_encoder_checkpoint(
            stage1_model_or_ckpt, device=device, with_teacher_heads=False, use_ema=s1_load_ema
        )
    else:
        m1 = stage1_model_or_ckpt

    is_v2 = isinstance(m1, EncoderV2Base) and isinstance(m2, EncoderV2Base)
    heads = ACOUSTIC_NON_FORGETTING_HEADS_V2 if is_v2 else ACOUSTIC_NON_FORGETTING_HEADS_V1

    if feats is None or aux_stats is None:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        audio = torch.randn((2, 2, CHUNK_SAMPLES), generator=g, dtype=torch.float32) * 0.1
        audio = audio.to(device)
        m1_dev = next(m1.parameters()).device
        feats_t, aux_t = m1.frontend(audio.to(m1_dev))
    else:
        feats_t, aux_t = feats, aux_stats

    m1_was_train, m2_was_train = m1.training, m2.training
    m1.eval()
    m2.eval()
    with torch.no_grad():
        dev1 = next(m1.parameters()).device
        dev2 = next(m2.parameters()).device
        out1 = m1.forward_features(feats_t.to(dev1), aux_t.to(dev1), return_teacher=False)
        out2 = m2.forward_features(feats_t.to(dev2), aux_t.to(dev2), return_teacher=False)
    if m1_was_train:
        m1.train()
    if m2_was_train:
        m2.train()

    per_head_diff: dict[str, float] = {}
    for h in heads:
        if h not in out1 or h not in out2:
            continue
        diff = float((out1[h].detach().cpu().float() - out2[h].detach().cpu().float()).abs().max().item())
        per_head_diff[h] = diff

    cf_diff = float((out1["cf_emb"].detach().cpu().float() - out2["cf_emb"].detach().cpu().float()).abs().max().item())
    if not per_head_diff:
        raise ValueError(
            f"Stage-1 vs Stage-2 non-forgetting check found zero shared acoustic heads "
            f"(expected subset of {heads}, out1={sorted(out1.keys())}, out2={sorted(out2.keys())})"
        )
    max_acoustic_diff = max(per_head_diff.values())
    exact_zero = bool(all(v == 0.0 for v in per_head_diff.values()))

    report = {
        "family": "encoder_v2" if is_v2 else "encoder_v1",
        "checked_heads": list(per_head_diff.keys()),
        "per_head_max_abs_diff": per_head_diff,
        "max_acoustic_abs_diff": max_acoustic_diff,
        "cf_emb_max_abs_diff": cf_diff,
        "exact_zero_non_forgetting": exact_zero,
        "strict_enforced": bool(strict),
        "passed": bool(exact_zero or not strict),
        "stage1_loaded_from_ema": bool(meta1["loaded_from_ema"]) if meta1 is not None else None,
        "stage2_loaded_from_ema": bool(meta2["loaded_from_ema"]) if meta2 is not None else None,
        "stage2_init_from_ema": bool(meta2["stage2_init_from_ema"]) if meta2 is not None else None,
    }
    if strict and not exact_zero:
        raise AssertionError(
            f"Stage-1 vs Stage-2 non-forgetting check FAILED: max_acoustic_abs_diff={max_acoustic_diff:.3e} != 0.0 "
            f"(per_head={per_head_diff})"
        )
    return report


def _pad_short_waveform(
    wav: np.ndarray,
    target_samples: int = CHUNK_SAMPLES,
    *,
    short_pad_mode: str = "tile",
) -> np.ndarray:
    """Extend a `(C, T)` waveform shorter than `target_samples` without dead-silence zero-padding."""
    t_len = int(wav.shape[1])
    if t_len >= target_samples:
        s0 = (t_len - target_samples) // 2
        return np.ascontiguousarray(wav[:, s0 : s0 + target_samples], dtype=np.float32)
    if t_len == 0 or short_pad_mode == "zero":
        pad = np.zeros((wav.shape[0], target_samples), dtype=np.float32)
        if t_len > 0:
            pad[:, :t_len] = wav
        return pad
    if short_pad_mode == "tile":
        reps = (target_samples + t_len - 1) // t_len
        return np.ascontiguousarray(np.tile(wav, (1, reps))[:, :target_samples], dtype=np.float32)
    if short_pad_mode == "reflect":
        if t_len == 1:
            return np.repeat(wav, target_samples, axis=1).astype(np.float32, copy=False)
        need = target_samples - t_len
        return np.ascontiguousarray(np.pad(wav, ((0, 0), (0, need)), mode="reflect"), dtype=np.float32)
    raise ValueError(f"Unsupported short_pad_mode={short_pad_mode!r}; expected 'reflect', 'tile', or 'zero'")


def _decode_chunk_to_wav(audio_path: Path, *, short_pad_mode: str = "tile") -> np.ndarray:
    """Decode an audio file to stereo 24 kHz `(2, CHUNK_SAMPLES)` float32 waveform."""
    if not audio_path.exists():
        return np.zeros((2, CHUNK_SAMPLES), dtype=np.float32)
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != SAMPLE_RATE and data.shape[0] > 0:
        g = math.gcd(int(sr), int(SAMPLE_RATE))
        data = sp_signal.resample_poly(data, SAMPLE_RATE // g, sr // g, axis=0).astype(np.float32)
    wav = data.T.astype(np.float32, copy=False)  # (2, T)
    return _pad_short_waveform(wav, CHUNK_SAMPLES, short_pad_mode=short_pad_mode)


def _decode_chunk_to_stft(
    audio_path: Path,
    *,
    short_pad_mode: str = "tile",
    contiguous_energy_bands: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode an audio file to stereo 24 kHz `CHUNK_SAMPLES` and extract `(feats (240, T), aux_stats (T, 4))`."""
    wav = _decode_chunk_to_wav(audio_path, short_pad_mode=short_pad_mode)
    fe, au = extract_stft_features_numpy(wav[None, :, :], contiguous_energy_bands=contiguous_energy_bands)
    return np.asarray(fe[0], dtype=np.float32), np.asarray(au[0], dtype=np.float32)


_UNIT_NORM_HEADS = frozenset(
    {
        "mulan_emb",
        "clap2_emb",
        "mert_emb",
        "cf_emb",
        "acoustic_mrl_emb",
        "stream_compact",
    }
)


def _resolve_amp_autocast_dtype(device: str | torch.device, amp_dtype: str) -> tuple[str | None, torch.dtype | None]:
    """Resolve safe autocast `(device_type, dtype)` for CUDA/ROCm/XLA while preserving CPU FP32."""
    dev_str = str(device).lower()
    mode = str(amp_dtype or "bf16").lower()
    if mode in ("none", "fp32", "float32", "off"):
        return None, None
    if dev_str.startswith("cuda"):
        if mode in ("bf16", "bfloat16", "auto"):
            bf16_ok = False
            try:
                bf16_ok = bool(torch.cuda.is_bf16_supported())
            except Exception:
                bf16_ok = False
            if bf16_ok:
                return "cuda", torch.bfloat16
            if mode in ("bf16", "bfloat16"):
                log.warning("bf16 autocast requested on CUDA/ROCm device without bf16 support; falling back to fp16")
            return "cuda", torch.float16
        if mode in ("fp16", "float16"):
            return "cuda", torch.float16
        raise ValueError(f"Unsupported amp_dtype={amp_dtype!r}")
    if dev_str.startswith("xla"):
        if mode in ("bf16", "bfloat16", "auto"):
            return "xla", torch.bfloat16
        if mode in ("fp16", "float16"):
            return "xla", torch.float16
        raise ValueError(f"Unsupported amp_dtype={amp_dtype!r}")
    # Strictly keep CPU in FP32 so CPU/FP32 reference accuracy is never altered.
    return None, None


def resolve_effective_amp_precision(
    device: str | torch.device,
    amp_dtype: str,
    *,
    use_amp: bool = True,
) -> str:
    """Return canonical effective extraction precision (`'fp32'`, `'bf16'`, or `'fp16'`)."""
    if not use_amp:
        return "fp32"
    _, torch_dtype = _resolve_amp_autocast_dtype(device, amp_dtype)
    if torch_dtype is torch.bfloat16:
        return "bf16"
    if torch_dtype is torch.float16:
        return "fp16"
    return "fp32"


def _finalize_amp_outputs_fp32(out: dict[str, Any]) -> dict[str, Any]:
    """Cast autocast outputs to float32 and re-normalize unit-sphere heads outside autocast.

    Prevents bf16/fp16 rounding inside `F.normalize` from introducing ~0.0036 unit-norm error.
    """
    fixed: dict[str, Any] = {}
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            vf = v.float()
            if k in _UNIT_NORM_HEADS:
                vf = F.normalize(vf, dim=-1)
            fixed[k] = vf
        else:
            fixed[k] = v
    return fixed


def load_sqlite_catalog_keys_and_chunks(
    sqlite_path: Path,
    chunks_dir: Path,
    *,
    prefix: str,
    n_chunks: int = 3,
) -> tuple[list[str], list[list[Path]]]:
    """Read ordered `ok` catalog track keys and chunk paths strictly read-only (`?mode=ro`)."""
    con = sqlite3.connect(f"file:{Path(sqlite_path).resolve()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT track_id FROM catalog_tracks WHERE chunk_status = 'ok' ORDER BY track_id"
        ).fetchall()
    finally:
        con.close()
    keys = [f"track:{int(r[0])}" for r in rows]
    chunk_paths = [
        [Path(chunks_dir) / f"{prefix}{int(r[0]):06d}_{c}.opus" for c in range(int(n_chunks))]
        for r in rows
    ]
    return keys, chunk_paths


def extract_catalog_embeddings_torch(
    model: EigenRhythmEncoderV1 | EncoderV2Base,
    keys: Sequence[str],
    chunk_paths: Sequence[Sequence[Path]],
    *,
    out_npz: Path | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 32,
    num_workers: int = 4,
    use_amp: bool = True,
    amp_dtype: str = "bf16",
    use_dataloader: bool = False,
    pin_memory: bool | None = None,
    short_pad_mode: str = "tile",
    save_subtokens: bool = True,
    storage_dtype: str = "float16",
) -> dict[str, np.ndarray]:
    """Extract multi-head embeddings for a catalog directly using PyTorch on GPU/TPU/CPU."""
    del use_dataloader  # Thread-pool bounded prefetch avoids fork-after-HIP/CUDA deadlock & extra worker RSS.
    if storage_dtype not in ("float16", "float32"):
        raise ValueError(f"Unsupported storage_dtype={storage_dtype!r}; expected 'float16' or 'float32'")
    out_np_dtype = np.float16 if storage_dtype == "float16" else np.float32
    dev_str = str(device).lower()
    is_cuda = dev_str.startswith("cuda")
    is_xla = dev_str.startswith("xla")
    is_accel = is_cuda or is_xla
    is_rocm = bool(is_cuda and getattr(torch.version, "hip", None) is not None)
    if is_rocm:
        torch.backends.cudnn.enabled = False
    amp_dev_type, amp_torch_dtype = (
        _resolve_amp_autocast_dtype(device, amp_dtype) if use_amp else (None, None)
    )
    effective_amp = resolve_effective_amp_precision(device, amp_dtype, use_amp=use_amp)
    n_tracks = len(keys)
    n_chunks = len(chunk_paths[0]) if n_tracks > 0 else 1
    is_v2 = isinstance(model, EncoderV2Base)
    model.eval()
    model.to(device)

    cf_arr = np.zeros((n_tracks, n_chunks, int(model.cfg.cf_dim)), dtype=out_np_dtype)
    c2_arr = np.zeros((n_tracks, n_chunks, int(model.cfg.clap2_dim)), dtype=out_np_dtype)
    mu_arr = np.zeros((n_tracks, n_chunks, int(model.cfg.mulan_dim)), dtype=out_np_dtype)
    mert_arr = np.zeros((n_tracks, n_chunks, int(getattr(model.cfg, "mert_dim", 512))), dtype=out_np_dtype) if is_v2 else None
    has_acoustic_mrl = is_v2 and bool(getattr(model.cfg, "with_acoustic_mrl_head", False))
    ac_mrl_arr = (
        np.zeros((n_tracks, n_chunks, int(getattr(model.cfg, "acoustic_mrl_dim", 256))), dtype=out_np_dtype)
        if has_acoustic_mrl
        else None
    )
    has_clap2_l = is_v2 and bool(getattr(model.cfg, "use_clap2_l_head", False))
    c2l_arr = (
        np.zeros((n_tracks, n_chunks, int(getattr(model.cfg, "clap2_l_dim", 960))), dtype=out_np_dtype)
        if has_clap2_l
        else None
    )
    mx_arr = np.zeros((n_tracks, n_chunks, int(model.cfg.compact_dim)), dtype=out_np_dtype)
    st_arr = np.zeros((n_tracks, n_chunks, 4, int(model.cfg.compact_dim)), dtype=out_np_dtype)
    sa_arr = np.zeros((n_tracks, n_chunks, 4), dtype=out_np_dtype)
    mx_k_arr: np.ndarray | None = None
    st_k_std_arr = (
        np.zeros((n_tracks, n_chunks, 4, int(model.cfg.compact_dim)), dtype=out_np_dtype)
        if save_subtokens
        else None
    )
    sa_k_arr: np.ndarray | None = None
    dyn_arr = np.zeros((n_tracks, n_chunks, int(model.cfg.dynamics_dim)), dtype=out_np_dtype)
    trj_arr = np.zeros((n_tracks, n_chunks, int(model.cfg.trajectory_dim)), dtype=out_np_dtype)

    flat_items = [(ti, ci, chunk_paths[ti][ci]) for ti in range(n_tracks) for ci in range(n_chunks)]
    if flat_items:
        n_exist = sum(1 for _, _, p in flat_items if p.exists())
        if n_exist < int(0.95 * len(flat_items)):
            raise FileNotFoundError(
                f"Resolved only {n_exist}/{len(flat_items)} audio chunks (sample={flat_items[0][2]}); "
                "refusing silent zero-audio fallback."
            )
    bs = max(1, int(batch_size))
    batches = [flat_items[b0 : b0 + bs] for b0 in range(0, len(flat_items), bs)]
    n_batches = len(batches)
    log_every = max(1, n_batches // 10)
    t_start = time.perf_counter()
    label = out_npz.name if out_npz is not None else f"{n_tracks}x{n_chunks}"

    use_contiguous_bands = bool(getattr(model.cfg, "contiguous_energy_bands", False))
    cuda_avail = bool(is_cuda and torch.cuda.is_available())
    if is_rocm:
        if pin_memory:
            log.warning("Disabling pin_memory on unified-memory ROCm device to avoid host RAM lockup")
        pin_mem = False
    else:
        pin_mem = cuda_avail if pin_memory is None else bool(pin_memory and cuda_avail)

    def _run_forward(arr0_t: torch.Tensor, arr1_t: torch.Tensor | None, bi_idx: int) -> dict[str, Any]:
        if is_accel:
            wav_t = arr0_t.to(device=device, dtype=torch.float32, non_blocking=pin_mem)
            feats_t, aux_t = model.frontend(wav_t)
            if amp_dev_type is not None and amp_torch_dtype is not None:
                with torch.amp.autocast(device_type=amp_dev_type, dtype=amp_torch_dtype):
                    out = model.forward_features(feats_t, aux_t, return_teacher=False)
                out = _finalize_amp_outputs_fp32(out)
                if any(
                    isinstance(v, torch.Tensor) and not torch.isfinite(v).all().item()
                    for v in out.values()
                ):
                    log.warning(
                        "Non-finite %s output in batch %d/%d (%s); retrying in fp32",
                        amp_torch_dtype, bi_idx + 1, n_batches, label,
                    )
                    out = _finalize_amp_outputs_fp32(model.forward_features(feats_t, aux_t, return_teacher=False))
                return out
            return model.forward_features(feats_t, aux_t, return_teacher=False)
        assert arr1_t is not None
        feats_t = arr0_t.to(device=device, dtype=torch.float32)
        aux_t = arr1_t.to(device=device, dtype=torch.float32)
        return model.forward_features(feats_t, aux_t, return_teacher=False)

    def _iter_batches():
        def _decode_wav_mode(p: Path) -> np.ndarray:
            return _decode_chunk_to_wav(p, short_pad_mode=short_pad_mode)

        def _decode_stft_mode(p: Path) -> tuple[np.ndarray, np.ndarray]:
            return _decode_chunk_to_stft(
                p,
                short_pad_mode=short_pad_mode,
                contiguous_energy_bands=use_contiguous_bands,
            )

        def _prep_batch_sync(
            batch_items: list[tuple[int, int, Path]],
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            paths = [p for _, _, p in batch_items]
            if is_accel:
                wavs = [_decode_wav_mode(p) for p in paths]
                t0 = torch.from_numpy(np.stack(wavs, axis=0))
                if pin_mem and hasattr(t0, "pin_memory"):
                    t0 = t0.pin_memory()
                return t0, None
            res = [_decode_stft_mode(p) for p in paths]
            return (
                torch.from_numpy(np.stack([r[0] for r in res], axis=0)),
                torch.from_numpy(np.stack([r[1] for r in res], axis=0)),
            )

        def _prep_batch_threaded(
            ex: ThreadPoolExecutor, batch_items: list[tuple[int, int, Path]]
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            paths = [p for _, _, p in batch_items]
            if is_accel:
                wavs = list(ex.map(_decode_wav_mode, paths))
                t0 = torch.from_numpy(np.stack(wavs, axis=0))
                if pin_mem and hasattr(t0, "pin_memory"):
                    t0 = t0.pin_memory()
                return t0, None
            res = list(ex.map(_decode_stft_mode, paths))
            return (
                torch.from_numpy(np.stack([r[0] for r in res], axis=0)),
                torch.from_numpy(np.stack([r[1] for r in res], axis=0)),
            )

        t_workers = max(0, int(num_workers))
        if t_workers == 0 or n_batches <= 1:
            for bi_idx, batch in enumerate(batches):
                arr0_t, arr1_t = _prep_batch_sync(batch)
                yield bi_idx, batch, arr0_t, arr1_t
            return

        # Bounded thread-pool prefetch (<= 2 batches in memory: 1 active + 1 prefetched);
        # zero fork() after HIP/CUDA init and zero extra worker process RSS.
        decode_workers = min(t_workers, max(1, bs))
        with ThreadPoolExecutor(max_workers=decode_workers) as decode_ex, ThreadPoolExecutor(max_workers=1) as prefetch_ex:
            next_fut = prefetch_ex.submit(_prep_batch_threaded, decode_ex, batches[0])
            for bi_idx, batch in enumerate(batches):
                arr0_t, arr1_t = next_fut.result()
                if bi_idx + 1 < n_batches:
                    next_fut = prefetch_ex.submit(_prep_batch_threaded, decode_ex, batches[bi_idx + 1])
                else:
                    next_fut = None
                yield bi_idx, batch, arr0_t, arr1_t

    with torch.no_grad():
        done_chunks = 0
        for bi_idx, batch, arr0_t, arr1_t in _iter_batches():
            out = _run_forward(arr0_t, arr1_t, bi_idx)

            for head_name, v in out.items():
                if not isinstance(v, torch.Tensor):
                    continue
                if not torch.isfinite(v).all().item():
                    if v.ndim >= 1 and int(v.shape[0]) == len(batch):
                        bad_bi = (
                            (~torch.isfinite(v.reshape(len(batch), -1)).all(dim=1))
                            .nonzero(as_tuple=False)
                            .flatten()
                            .tolist()
                        )
                        bad_tracks = list(dict.fromkeys(str(keys[batch[int(bi)][0]]) for bi in bad_bi))
                    else:
                        bad_tracks = list(dict.fromkeys(str(keys[ti]) for ti, _, _ in batch))
                    shown = bad_tracks[:10]
                    suffix = f" (+{len(bad_tracks) - 10} more)" if len(bad_tracks) > 10 else ""
                    raise RuntimeError(
                        f"Non-finite output tensor in head '{head_name}' after forward pass "
                        f"({label}, batch {bi_idx + 1}/{n_batches}); offending track IDs: {shown}{suffix}"
                    )

            sc = out["stream_compact"].detach().cpu().float().numpy()  # (B, 5, K, 256)
            sc_mean = sc.mean(axis=2)  # (B, 5, 256)
            sa_k = out["stem_active"].detach().cpu().float().numpy()  # (B, K, 4)
            sa_mean = sa_k.mean(axis=1)  # (B, 4)
            if save_subtokens and mx_k_arr is None:
                k_actual = int(sc.shape[2])
                mx_k_arr = np.zeros((n_tracks, n_chunks, k_actual, int(sc.shape[3])), dtype=out_np_dtype)
                sa_k_arr = np.zeros((n_tracks, n_chunks, int(sa_k.shape[1]), int(sa_k.shape[2])), dtype=out_np_dtype)
            cf_np = out["cf_emb"].detach().cpu().float().numpy()
            c2_np = out["clap2_emb"].detach().cpu().float().numpy()
            mu_np = out["mulan_emb"].detach().cpu().float().numpy()
            dy_np = out["dynamics_16"].detach().cpu().float().numpy()
            tj_np = out["trajectory"].detach().cpu().float().numpy()
            me_np = out["mert_emb"].detach().cpu().float().numpy() if (is_v2 and "mert_emb" in out) else None
            ac_mrl_np = out["acoustic_mrl_emb"].detach().cpu().float().numpy() if (has_acoustic_mrl and "acoustic_mrl_emb" in out) else None
            c2l_np = out["clap2_l_emb"].detach().cpu().float().numpy() if (has_clap2_l and "clap2_l_emb" in out) else None

            with np.errstate(over="ignore"):
                cf_out = cf_np.astype(out_np_dtype)
                c2_out = c2_np.astype(out_np_dtype)
                mu_out = mu_np.astype(out_np_dtype)
                me_out = me_np.astype(out_np_dtype) if (mert_arr is not None and me_np is not None) else None
                ac_mrl_out = ac_mrl_np.astype(out_np_dtype) if (ac_mrl_arr is not None and ac_mrl_np is not None) else None
                c2l_out = c2l_np.astype(out_np_dtype) if (c2l_arr is not None and c2l_np is not None) else None
                mx_out = sc_mean[:, 0].astype(out_np_dtype)
                st_out = sc_mean[:, 1:].astype(out_np_dtype)
                sa_out = sa_mean.astype(out_np_dtype)
                mx_k_out = sc[:, 0].astype(out_np_dtype) if mx_k_arr is not None else None
                st_k_std_out = sc[:, 1:].std(axis=2).astype(out_np_dtype) if st_k_std_arr is not None else None
                sa_k_out = sa_k.astype(out_np_dtype) if sa_k_arr is not None else None
                dy_out = dy_np.astype(out_np_dtype)
                tj_out = tj_np.astype(out_np_dtype)

            batch_out_heads: list[tuple[str, np.ndarray]] = [
                ("cf_emb", cf_out),
                ("clap2_emb", c2_out),
                ("mulan_emb", mu_out),
                ("stream_mix", mx_out),
                ("stream_stems", st_out),
                ("stem_active", sa_out),
                ("dynamics", dy_out),
                ("trajectory", tj_out),
            ]
            if mx_k_out is not None:
                batch_out_heads.append(("stream_mix_k", mx_k_out))
            if st_k_std_out is not None:
                batch_out_heads.append(("stream_stems_k_std", st_k_std_out))
            if sa_k_out is not None:
                batch_out_heads.append(("stem_active_k", sa_k_out))
            if me_out is not None:
                batch_out_heads.append(("mert_emb", me_out))
            if ac_mrl_out is not None:
                batch_out_heads.append(("acoustic_mrl_emb", ac_mrl_out))
            if c2l_out is not None:
                batch_out_heads.append(("clap2_l_emb", c2l_out))
            for head_name, arr_out in batch_out_heads:
                if not np.isfinite(arr_out).all():
                    bad_bi = np.where(~np.isfinite(arr_out.reshape(len(batch), -1)).all(axis=1))[0]
                    bad_tracks = list(dict.fromkeys(str(keys[batch[int(bi)][0]]) for bi in bad_bi))
                    shown = bad_tracks[:10]
                    suffix = f" (+{len(bad_tracks) - 10} more)" if len(bad_tracks) > 10 else ""
                    raise RuntimeError(
                        f"Non-finite {storage_dtype} embedding in head '{head_name}' after cast "
                        f"({label}, batch {bi_idx + 1}/{n_batches}); offending track IDs: {shown}{suffix}"
                    )

            for bi, (ti, ci, _) in enumerate(batch):
                cf_arr[ti, ci] = cf_out[bi]
                c2_arr[ti, ci] = c2_out[bi]
                mu_arr[ti, ci] = mu_out[bi]
                if mert_arr is not None and me_out is not None:
                    mert_arr[ti, ci] = me_out[bi]
                if ac_mrl_arr is not None and ac_mrl_out is not None:
                    ac_mrl_arr[ti, ci] = ac_mrl_out[bi]
                if c2l_arr is not None and c2l_out is not None:
                    c2l_arr[ti, ci] = c2l_out[bi]
                mx_arr[ti, ci] = mx_out[bi]
                st_arr[ti, ci] = st_out[bi]
                sa_arr[ti, ci] = sa_out[bi]
                if mx_k_arr is not None and mx_k_out is not None:
                    mx_k_arr[ti, ci] = mx_k_out[bi]
                if st_k_std_arr is not None and st_k_std_out is not None:
                    st_k_std_arr[ti, ci] = st_k_std_out[bi]
                if sa_k_arr is not None and sa_k_out is not None:
                    sa_k_arr[ti, ci] = sa_k_out[bi]
                dyn_arr[ti, ci] = dy_out[bi]
                trj_arr[ti, ci] = tj_out[bi]
            done_chunks += len(batch)
            if (bi_idx + 1) % log_every == 0 or (bi_idx + 1) == n_batches:
                el = max(time.perf_counter() - t_start, 1e-6)
                rate = done_chunks / el
                eta = (len(flat_items) - done_chunks) / max(rate, 1e-6)
                log.info(
                    "extract[%s]: %d/%d chunks (%.1f%%) | %.1f chunks/s | elapsed %.0fs | eta %.0fs",
                    label, done_chunks, len(flat_items), 100.0 * done_chunks / max(len(flat_items), 1), rate, el, eta,
                )

    payload: dict[str, np.ndarray] = {
        "keys": np.asarray(list(keys)),
        "cf_emb": cf_arr,
        "clap2_emb": c2_arr,
        "mulan_emb": mu_arr,
        "stream_mix": mx_arr,
        "stream_stems": st_arr,
        "stem_active": sa_arr,
        "dynamics": dyn_arr,
        "trajectory": trj_arr,
        "meta_json": np.frombuffer(
            json.dumps({
                "family": "encoder_v2" if is_v2 else "encoder_v1",
                "n_tracks": n_tracks,
                "n_chunks": n_chunks,
                "short_pad_mode": short_pad_mode,
                "save_subtokens": bool(save_subtokens),
                "storage_dtype": storage_dtype,
                "amp_dtype": effective_amp,
                "trajectory_delta_enabled": bool(getattr(model, "trajectory_delta_enabled", True)),
            }).encode("utf-8"),
            dtype=np.uint8,
        ),
    }
    if mx_k_arr is not None:
        payload["stream_mix_k"] = mx_k_arr
    if st_k_std_arr is not None:
        payload["stream_stems_k_std"] = st_k_std_arr
    if sa_k_arr is not None:
        payload["stem_active_k"] = sa_k_arr
    if mert_arr is not None:
        payload["mert_emb"] = mert_arr
    if ac_mrl_arr is not None:
        payload["acoustic_mrl_emb"] = ac_mrl_arr
    if c2l_arr is not None:
        payload["clap2_l_emb"] = c2l_arr
    for head_name, arr in payload.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            bad_ti = np.where(~np.isfinite(arr.reshape(n_tracks, -1)).all(axis=1))[0]
            bad_tracks = [str(keys[int(ti)]) for ti in bad_ti[:10]]
            suffix = f" (+{len(bad_ti) - 10} more)" if len(bad_ti) > 10 else ""
            raise RuntimeError(
                f"Non-finite embedding in head '{head_name}' before writing output ({label}); "
                f"offending track IDs: {bad_tracks}{suffix}"
            )
    if out_npz is not None:
        _atomic_save_npz(Path(out_npz), payload)
    return payload


def extract_or_load_catalog_embeddings_torch(
    model: EigenRhythmEncoderV1 | EncoderV2Base,
    keys: Sequence[str],
    chunk_paths: Sequence[Sequence[Path]],
    *,
    ckpt_path: str | Path,
    catalog_id: str,
    emb_cache_dir: str | Path,
    model_meta: dict[str, Any] | None = None,
    use_ema: bool = True,
    strip_untrained_trajectory_delta: bool = True,
    short_pad_mode: str = "tile",
    save_subtokens: bool = True,
    storage_dtype: str = "float16",
    device: str | torch.device = "cpu",
    batch_size: int = 32,
    num_workers: int = 4,
    use_amp: bool = True,
    amp_dtype: str = "bf16",
    use_dataloader: bool = False,
    use_emb_cache: bool = True,
    fallback_out_npz: Path | None = None,
    ckpt_sha256_override: str | None = None,
) -> tuple[dict[str, np.ndarray], Path | None, bool]:
    """Single canonical entry point for cached catalog embedding extraction across all eval runners."""
    store = SharedEmbeddingStore(emb_cache_dir)
    ckpt_digest = ckpt_sha256_override or file_sha256(ckpt_path)
    arch_preset = infer_arch_preset(model, model_meta)
    head_set = infer_model_head_set(model, save_subtokens=save_subtokens, with_teacher_heads=False)
    effective_amp = resolve_effective_amp_precision(device, amp_dtype, use_amp=use_amp)

    def _run_extract() -> dict[str, np.ndarray]:
        return extract_catalog_embeddings_torch(
            model,
            keys,
            chunk_paths,
            out_npz=None,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            use_dataloader=use_dataloader,
            short_pad_mode=short_pad_mode,
            save_subtokens=save_subtokens,
            storage_dtype=storage_dtype,
        )

    return store.get_or_extract(
        ckpt_sha256=ckpt_digest,
        catalog_id=catalog_id,
        keys=keys,
        chunk_paths=chunk_paths,
        arch_preset=arch_preset,
        head_set=head_set,
        short_pad_mode=short_pad_mode,
        use_ema=use_ema,
        strip_untrained_trajectory=strip_untrained_trajectory_delta,
        extract_fn=_run_extract,
        key_field="keys",
        storage_dtype=storage_dtype,
        amp_dtype=effective_amp,
        cache_schema_version=CACHE_SCHEMA_VERSION,
        enabled=use_emb_cache,
        out_npz_if_disabled=fallback_out_npz,
    )


def build_encoder_views(
    emb_npz: str | Path,
    raw_loudness: np.ndarray | None = None,
    *,
    mrl_dim: int | None = None,
    include_cf: bool = True,
    seed: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Build multi-view whitened representations for either `encoder_v1` or `encoder_v2` caches."""
    with np.load(Path(emb_npz), allow_pickle=False) as d:
        c23 = np.asarray(d["clap2_emb"], dtype=np.float32)
        mu3 = np.asarray(d["mulan_emb"], dtype=np.float32)
        mx3 = np.asarray(d["stream_mix"], dtype=np.float32)
        st3 = np.asarray(d["stream_stems"], dtype=np.float32)
        dyn3 = np.asarray(d["dynamics"], dtype=np.float32)
        has_mert = "mert_emb" in d.files
        me3 = np.asarray(d["mert_emb"], dtype=np.float32) if has_mert else None
        c2l3 = np.asarray(d["clap2_l_emb"], dtype=np.float32) if "clap2_l_emb" in d.files else None
        ac_mrl3 = np.asarray(d["acoustic_mrl_emb"], dtype=np.float32) if "acoustic_mrl_emb" in d.files else None
        if include_cf and "cf_emb" in d.files:
            cf_raw = np.asarray(d["cf_emb"], dtype=np.float32)
            eff_mrl_dim = int(cf_raw.shape[-1]) if mrl_dim is None else min(int(mrl_dim), int(cf_raw.shape[-1]))
            cf3: np.ndarray | None = cf_raw[:, :, :eff_mrl_dim]
        else:
            eff_mrl_dim = 0
            cf3 = None

    mu_mean = _l2_norm(mu3.mean(axis=1), axis=-1)
    mu_s = _pca_whiten_safe(mu_mean, k=min(384, mu_mean.shape[1]), eps_ratio=0.005, power=0.50, drop_pc1=False, seed=seed)
    mu_m = _pca_whiten_safe(mu_mean, k=min(384, mu_mean.shape[1]), eps_ratio=0.05, power=0.50, drop_pc1=False, seed=seed + 1)

    c2_mean = _l2_norm(c23.mean(axis=1), axis=-1)
    clap2_s = _pca_whiten_safe(c2_mean, k=min(384, c2_mean.shape[1]), eps_ratio=0.005, power=0.50, drop_pc1=False, seed=seed + 2)

    mx_mean = _l2_norm(mx3.mean(axis=1), axis=-1)
    omar_w = _pca_whiten_safe(mx_mean, k=min(256, mx_mean.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 3)

    st_mean = st3.mean(axis=1).reshape(st3.shape[0], -1)
    stems_w = _pca_whiten_safe(st_mean, k=min(256, st_mean.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 4)

    if me3 is not None:
        me_mean = _l2_norm(me3.mean(axis=1), axis=-1)
        mert_s = _pca_whiten_safe(me_mean, k=min(384, me_mean.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 5)
    else:
        me_mean = None
        mert_cat = _l2_norm(np.concatenate([0.65 * omar_w, 0.55 * stems_w], axis=1), axis=-1)
        mert_s = _pca_whiten_safe(mert_cat, k=min(256, mert_cat.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed + 5)

    loud = raw_loudness if raw_loudness is not None else dyn3.mean(axis=1)[:, 8]
    health: dict[str, dict[str, Any]] = {
        "clap2_emb": check_embedding_health(c2_mean, raw_loudness=loud, seed=seed),
        "mulan_emb": check_embedding_health(mu_mean, raw_loudness=loud, seed=seed),
        "stream_mix": check_embedding_health(mx_mean, raw_loudness=loud, seed=seed),
    }
    if me_mean is not None:
        health["mert_emb"] = check_embedding_health(me_mean, raw_loudness=loud, seed=seed)
    c2l_mean = _l2_norm(c2l3.mean(axis=1), axis=-1) if c2l3 is not None else None
    if c2l_mean is not None:
        health["clap2_l_emb"] = check_embedding_health(c2l_mean, raw_loudness=loud, seed=seed)

    views: dict[str, np.ndarray] = {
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

    if ac_mrl3 is not None:
        ac_mrl_full = _l2_norm(ac_mrl3.mean(axis=1), axis=-1)
        ac_d64 = _l2_norm(_l2_norm(ac_mrl3[:, :, : min(64, ac_mrl3.shape[-1])], axis=-1).mean(axis=1), axis=-1)
        views["acoustic_mrl_d64"] = ac_d64
        views["acoustic_mrl_d256"] = ac_mrl_full
        health["acoustic_mrl_d64"] = check_embedding_health(ac_d64, raw_loudness=loud, seed=seed)
        health["acoustic_mrl_d256"] = check_embedding_health(ac_mrl_full, raw_loudness=loud, seed=seed)

    if cf3 is not None:
        cf3_n = _l2_norm(cf3, axis=-1)
        cf_mean = _l2_norm(cf3_n.mean(axis=1), axis=-1)
        cf_std = cf3_n.std(axis=1)
        cf_delta = cf3_n[:, -1] - cf3_n[:, 0]
        cf_cat = np.concatenate([cf_mean, 0.45 * _l2_norm(cf_std, axis=-1), 0.30 * _l2_norm(cf_delta, axis=-1)], axis=1)
        cf_m = _pca_whiten_safe(cf_cat, k=min(eff_mrl_dim, cf_cat.shape[1]), eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed)
        views["cf_s"] = cf_mean
        views["r_cf_s"] = compute_csls_hubness(cf_mean, 20)
        views["cf_m"] = cf_m
        views["r_cf_m"] = compute_csls_hubness(cf_m, 20)
        health[f"cf_emb_d{eff_mrl_dim}"] = check_embedding_health(cf_mean, raw_loudness=loud, seed=seed)

    return views, health


def compute_disjoint_bits_per_play(
    val_scores: np.ndarray,
    val_pools: Sequence[np.ndarray],
    val_targets: Sequence[set[int] | Sequence[int]],
    test_scores: np.ndarray,
    test_pools: Sequence[np.ndarray],
    test_targets: Sequence[set[int] | Sequence[int]],
    *,
    pop_prior: np.ndarray | None = None,
    objective: str = "user_mean",
) -> dict[str, Any]:
    """Calibrate softmax `tau` strictly on disjoint validation users, then evaluate held-out `bits_per_play`."""
    n_items = int(test_scores.shape[1])
    val_pm, val_cm = _masks_from_pools_and_targets(n_items, val_pools, val_targets)
    cal = calibrate_softmax_temperature(val_scores, val_pm, val_cm, objective=objective)
    test_pm, test_cm = _masks_from_pools_and_targets(n_items, test_pools, test_targets)
    metrics = compute_bits_per_play_metrics(
        test_scores, test_pm, test_cm, tau=float(cal["tau"]), pop_prior=pop_prior
    )
    metrics["tau_source"] = "disjoint_val"
    metrics["val_calibration"] = cal
    return metrics


def _make_pure_audio_specs(views: dict[str, np.ndarray], precs: dict[str, np.ndarray] | None = None) -> list[UnifiedViewSpec]:
    """Pure-audio 0%-CF multi-view specs (excludes `cf_s` / `cf_m`)."""
    p = precs or {}
    return [
        UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.35 * 0.88, w_csls=0.35 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("mu_s")),
        UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.35 * 0.88, w_csls=0.35 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("clap2_s")),
        UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.20 * 0.88, w_csls=0.20 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("mert_s")),
        UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_ridge=0.10 * 0.88, w_csls=0.10 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("stems_w")),
    ]


def _load_catalog_records_ro(sqlite_path: Path) -> list[dict[str, Any]]:
    """Load catalog metadata strictly read-only (`mode=ro`) for exact MBID + NFKD overlap auditing."""
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(catalog_tracks)")}
        sel = [c for c in ("track_id", "artist", "norm_artist", "title", "recording_mbid", "artist_mbid", "pop_tier") if c in cols]
        rows = con.execute(f"SELECT {', '.join(sel)} FROM catalog_tracks").fetchall()
        return [dict(zip(sel, r)) for r in rows]
    finally:
        con.close()


def evaluate_bench_p6_v2(
    data_root: Path,
    *,
    s2_emb_npz: Path,
    s1_emb_npz: Path | None = None,
    seed: int = 7,
    run_strm: bool = True,
    run_5fold: bool = True,
    n_boot: int = 200,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate `bench_p6` across Pure-Audio (0%-CF), Cold/Stage-1, STRM Stage-2, 5-fold ZTA, and `bits_per_play`."""
    bdir = data_root / "bench_p6"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _, track_dom_genre = load_catalog_meta_and_genres(bdir)
    if len(cat_meta) == len(pack.track_artist_id):
        arts = canonicalize_entity_artist_ids(
            np.asarray(pack.track_artist_id, dtype=np.int64),
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
        )
    else:
        arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
    held_r6_set = {int(x) for x in held_r6}
    mix_db = pack.dynamics[:, 8]

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz", held_r6, seed=2026, track_artist_id_override=arts
    )
    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
        plays_p6 = np.asarray(d["train_play_sum"], dtype=np.float64)
        train_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    assert train_meta["zero_overlap_verified"] is True
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    # Strictly disjoint validation users (from train_npz, excluded from STRM training AND eval_users).
    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_npz,
        held_r6,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=9001,
        track_artist_id_override=arts,
    )
    val_local_set = {int(x) for x in val_local_ids}
    val_orig_ids = train_orig_ids[val_local_ids]
    assert set(val_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    lt_mask = pop_p6 <= float(np.median(pop_p6[pop_p6 > 0]))
    pop_prior_train = np.maximum(pop_p6.astype(np.float64), 0.0) + 1e-6

    with np.load(data_root / "phase8_wave1" / "cache_p6_views.npz", allow_pickle=False) as vp6:
        neutral = _l2_norm(np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1))

    c_train_items = [u["c_train_items"] for u in eval_users]
    r6_train_items = [u["r6_train_items"] for u in eval_users]
    val_c_train_items = [u["c_train_items"] for u in val_users]
    val_r6_train_items = [u["r6_train_items"] for u in val_users]

    test_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in eval_users
    ]
    test_targets = [u["c_test_tracks"] for u in eval_users]
    val_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in val_users
    ]
    val_targets = [u["c_test_tracks"] for u in val_users]

    cfg_v3 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    def _make_p6_ctx(sc: np.ndarray, sr: np.ndarray) -> dict[str, Any]:
        return {
            "arts": arts,
            "eval_users": eval_users,
            "plays_p6": plays_p6,
            "lt_mask": lt_mask,
            "neutral_emb": neutral,
            "track_dom_genre": track_dom_genre,
            "held_r6": held_r6,
            "base_scores": sc,
            "r6_eval_ctx": {"base_scores": sr},
        }

    # --- A. Pure-Audio (0%-CF) evaluation ---
    pure_npz = s1_emb_npz if (s1_emb_npz is not None and s1_emb_npz.exists()) else s2_emb_npz
    views_pa, health_pa = build_encoder_views(pure_npz, raw_loudness=mix_db, include_cf=False, seed=seed)
    u_pa = EigenRhythmUnifiedV3(_make_pure_audio_specs(views_pa), cfg_v3)
    s_pa_c = combine_track_and_artist_coherence(
        *u_pa.score_components(c_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    s_pa_r = combine_track_and_artist_coherence(
        *u_pa.score_components(r6_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    s_pa_val = combine_track_and_artist_coherence(
        *u_pa.score_components(val_c_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    pl_pa = CallableRankerPlugin("pure_audio_0pct_cf", lambda c: c["base_scores"])
    res_pa_cap2 = eval_bench_p6(pl_pa, _make_p6_ctx(s_pa_c, s_pa_r), cap=2, n_boot=n_boot, enforce_depth_gate=True)
    res_pa_peak = eval_bench_p6(pl_pa, _make_p6_ctx(s_pa_c, s_pa_r), cap=None, n_boot=n_boot, enforce_depth_gate=True)
    bits_pa = compute_disjoint_bits_per_play(
        s_pa_val, val_pools, val_targets, s_pa_c, test_pools, test_targets, pop_prior=pop_prior_train
    )

    # --- B. Cold Multi-Head Stage-1 (with encoder cf_emb + acoustic heads) ---
    views_s2, health_s2 = build_encoder_views(s2_emb_npz, raw_loudness=mix_db, include_cf=True, seed=seed)
    prec_m = {k: fit_external_taste_precision(views_s2[k], train_npz, max_users=20000, seed=seed) for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")}
    prec_r = {k: fit_external_taste_precision(views_s2[k], train_npz, exclude_track_ids=held_r6_set, max_users=20000, seed=seed + 10) for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")}

    u_s1_m = EigenRhythmUnifiedV3(make_p6g_stage1_specs(views_s2["cf_s"], views_s2["r_cf_s"], views_s2["cf_m"], views_s2["r_cf_m"], views_s2, prec_m), cfg_v3)
    u_s1_r = EigenRhythmUnifiedV3(make_p6g_stage1_specs(views_s2["cf_s"], views_s2["r_cf_s"], views_s2["cf_m"], views_s2["r_cf_m"], views_s2, prec_r), cfg_v3)
    s_s1_c = combine_track_and_artist_coherence(
        *u_s1_m.score_components(c_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    s_s1_r = combine_track_and_artist_coherence(
        *u_s1_r.score_components(r6_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    s_s1_val = combine_track_and_artist_coherence(
        *u_s1_m.score_components(val_c_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    pl_s1 = CallableRankerPlugin("multihead_stage1", lambda c: c["base_scores"])
    res_s1_cap2 = eval_bench_p6(pl_s1, _make_p6_ctx(s_s1_c, s_s1_r), cap=2, n_boot=n_boot, enforce_depth_gate=True)
    res_s1_peak = eval_bench_p6(pl_s1, _make_p6_ctx(s_s1_c, s_s1_r), cap=None, n_boot=n_boot, enforce_depth_gate=True)
    bits_s1 = compute_disjoint_bits_per_play(
        s_s1_val, val_pools, val_targets, s_s1_c, test_pools, test_targets, pop_prior=pop_prior_train
    )

    out: dict[str, Any] = {
        "n_test_users": len(eval_users),
        "n_disjoint_val_users": len(val_users),
        "zero_overlap_verified": True,
        "health_pure_audio": health_pa,
        "health_stage2": health_s2,
        "pure_audio_0pct_cf": {
            "source_npz": str(pure_npz),
            "cap2": res_pa_cap2,
            "peak": res_pa_peak,
            "bits": bits_pa,
        },
        "stage1_multihead_cold": {
            "cap2": res_s1_cap2,
            "peak": res_s1_peak,
            "bits": bits_s1,
        },
    }

    # --- C. Stage-2 CF-Proj + STRM Stage-2 Reranker ---
    if run_strm:
        tr_users_m, tr_ids_m = sample_disjoint_external_users(
            train_npz, arts, n_users=6000, exclude_local_user_ids=val_local_set, seed=seed + 2027
        )
        tr_users_r, _ = sample_disjoint_external_users(
            train_npz, arts, n_users=4000, exclude_local_user_ids=val_local_set,
            exclude_track_ids=held_r6_set, seed=seed + 3037,
        )
        assert set(train_orig_ids[tr_ids_m].tolist()).isdisjoint(set(eval_orig_ids.tolist()))
        assert set(train_orig_ids[tr_ids_m].tolist()).isdisjoint(set(val_orig_ids.tolist()))

        enc_audio_list = [views_s2["cf_s"], views_s2["mu_s"], views_s2["clap2_s"], views_s2["mert_s"], views_s2["stems_w"]]
        cf_p6_m = build_external_rdlae_fease_cf_pairs_and_svd(train_npz, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=256, seed=seed)
        _, cf_p6_emb_m = train_attentive_stats_cf_projector(
            enc_audio_list, cf_p6_m["pairs"], cf_p6_m["weights"], arts,
            anchor_indices=(0, 1, 2), svd_target=cf_p6_m["svd_target"], svd_mask=cf_p6_m["svd_mask"],
            proj_dim=256, steps=600, device=device, seed=seed,
        )
        cf_proj_s = _pca_whiten_safe(cf_p6_emb_m, k=256, eps_ratio=0.005, seed=seed)
        cf_proj_m = _pca_whiten_safe(cf_p6_emb_m, k=256, eps_ratio=0.05, seed=seed + 1)
        r_proj_s, r_proj_m = compute_csls_hubness(cf_proj_s, 20), compute_csls_hubness(cf_proj_m, 20)
        prec_pm = dict(prec_m)
        prec_pm["cf_s"] = fit_external_taste_precision(cf_proj_s, train_npz, max_users=20000, seed=seed)
        prec_pm["cf_m"] = fit_external_taste_precision(cf_proj_m, train_npz, max_users=20000, seed=seed)

        cf_p6_r = build_external_rdlae_fease_cf_pairs_and_svd(train_npz, exclude_track_ids=held_r6_set, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=256, seed=seed + 10)
        _, cf_p6_emb_r = train_attentive_stats_cf_projector(
            enc_audio_list, cf_p6_r["pairs"], cf_p6_r["weights"], arts,
            anchor_indices=(0, 1, 2), svd_target=cf_p6_r["svd_target"], svd_mask=cf_p6_r["svd_mask"],
            proj_dim=256, steps=600, device=device, seed=seed + 10,
        )
        cf_proj_sr = _pca_whiten_safe(cf_p6_emb_r, k=256, eps_ratio=0.005, seed=seed + 10)
        cf_proj_mr = _pca_whiten_safe(cf_p6_emb_r, k=256, eps_ratio=0.05, seed=seed + 11)
        r_proj_sr, r_proj_mr = compute_csls_hubness(cf_proj_sr, 20), compute_csls_hubness(cf_proj_mr, 20)
        prec_pr = dict(prec_r)
        prec_pr["cf_s"] = fit_external_taste_precision(cf_proj_sr, train_npz, exclude_track_ids=held_r6_set, max_users=20000, seed=seed + 10)
        prec_pr["cf_m"] = fit_external_taste_precision(cf_proj_mr, train_npz, exclude_track_ids=held_r6_set, max_users=20000, seed=seed + 10)

        u_pm = EigenRhythmUnifiedV3(make_p6g_stage1_specs(cf_proj_s, r_proj_s, cf_proj_m, r_proj_m, views_s2, prec_pm), cfg_v3)
        u_pr = EigenRhythmUnifiedV3(make_p6g_stage1_specs(cf_proj_sr, r_proj_sr, cf_proj_mr, r_proj_mr, views_s2, prec_pr), cfg_v3)
        s1_c_proj = combine_track_and_artist_coherence(*u_pm.score_components(c_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
        s1_r_proj = combine_track_and_artist_coherence(*u_pr.score_components(r6_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
        val_c_proj = combine_track_and_artist_coherence(*u_pm.score_components(val_c_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
        val_r_proj = combine_track_and_artist_coherence(*u_pr.score_components(val_r6_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)

        top_k = 500
        views_rr = {
            "cf_s": cf_proj_s, "r_cf_s": r_proj_s, "cf_m": cf_proj_m,
            "mu_s": views_s2["mu_s"], "r_mu_s": views_s2["r_mu_s"],
            "mert_s": views_s2["mert_s"], "r_mert_s": views_s2["r_mert_s"],
            "clap2_s": views_s2["clap2_s"], "r_clap2_s": views_s2["r_clap2_s"],
            "omar_w": views_s2["omar_w"], "r_omar": views_s2["r_omar_w"],
            "stems_w": views_s2["stems_w"], "r_stems": views_s2["r_stems_w"],
        }
        views_rr_r = {**views_rr, "cf_s": cf_proj_sr, "r_cf_s": r_proj_sr, "cf_m": cf_proj_mr}
        aux_cat = precompute_catalog_setrank_aux(views_rr, arts)
        aux_cat_r = precompute_catalog_setrank_aux(views_rr_r, arts)

        X_tr_m, Y_tr_m, A_tr_m, C_tr_m = _build_setrank_dataset_chunked(
            tr_users_m, views_rr, prec_pm, arts, cfg_v3, top_k=top_k, use_art_coh_base=True, chunk_size=1000, return_track_indices=True
        )
        X_tr_r, Y_tr_r, A_tr_r, C_tr_r = _build_setrank_dataset_chunked(
            tr_users_r, views_rr_r, prec_pr, arts, cfg_v3, top_k=top_k, use_art_coh_base=True, exclude_track_ids=held_r6_set, chunk_size=1000, return_track_indices=True
        )

        def _cands(u_list: list[dict], sc: np.ndarray, sr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            cc, rc = [], []
            for ui, u in enumerate(u_list):
                seen = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
                cc.append(fast_rank_subset(sc[ui], np.where(~np.isin(arts, seen))[0], top_k=top_k))
                rc.append(fast_rank_subset(sr[ui], held_r6, top_k=top_k))
            return np.asarray(cc, dtype=np.int64), np.asarray(rc, dtype=np.int64)

        v_cc, v_rc = _cands(val_users, val_c_proj, val_r_proj)
        e_cc, e_rc = _cands(eval_users, s1_c_proj, s1_r_proj)
        X_vc, _, setrank_feat_names = build_setrank_features(val_c_train_items, [v_cc[i] for i in range(len(v_cc))], val_c_proj, views_rr, arts, precs=prec_pm, v3_cfg=cfg_v3, include_artist_features=True, catalog_aux=aux_cat)
        X_vr, _, _ = build_setrank_features(val_r6_train_items, [v_rc[i] for i in range(len(v_rc))], val_r_proj, views_rr_r, arts, precs=prec_pr, v3_cfg=cfg_v3, include_artist_features=True, catalog_aux=aux_cat_r)
        X_ec, _, _ = build_setrank_features(c_train_items, [e_cc[i] for i in range(len(e_cc))], s1_c_proj, views_rr, arts, precs=prec_pm, v3_cfg=cfg_v3, include_artist_features=True, catalog_aux=aux_cat)
        X_er, _, _ = build_setrank_features(r6_train_items, [e_rc[i] for i in range(len(e_rc))], s1_r_proj, views_rr_r, arts, precs=prec_pr, v3_cfg=cfg_v3, include_artist_features=True, catalog_aux=aux_cat_r)

        # Strip depth-correlated features using true track indices C_tr_m (prevents W1-BUG-2 depth variance inflation).
        n_other_all = np.array([int((arts == a).sum()) - 1 for a in arts], dtype=np.float32)
        c_tr_flat = np.asarray(C_tr_m, dtype=np.int64).ravel()
        valid_c = c_tr_flat >= 0
        tr_depth = np.log1p(n_other_all[c_tr_flat[valid_c]])
        tr_depth_z = (tr_depth - tr_depth.mean()) / (tr_depth.std() + 1e-8)
        drop_cols = [
            fi for fi in range(X_tr_m.shape[-1])
            if abs(float(np.mean(((X_tr_m[:, :, fi].ravel()[valid_c] - X_tr_m[:, :, fi].ravel()[valid_c].mean()) / (X_tr_m[:, :, fi].ravel()[valid_c].std() + 1e-8)) * tr_depth_z))) > 0.30
        ]
        if drop_cols:
            for arr in (X_tr_m, X_tr_r, X_vc, X_vr, X_ec, X_er):
                arr[:, :, drop_cols] = 0.0

        y_vc = np.zeros((len(val_users), top_k), dtype=np.float32)
        y_vr = np.zeros((len(val_users), top_k), dtype=np.float32)
        for ui, u in enumerate(val_users):
            y_vc[ui] = np.isin(v_cc[ui], list(u["c_test_tracks"])).astype(np.float32)
            y_vr[ui] = np.isin(v_rc[ui], list(u["r6_test_tracks"])).astype(np.float32)

        A_vc, A_vr, A_ec, A_er = arts[v_cc], arts[v_rc], arts[e_cc], arts[e_rc]
        f_dim = int(X_tr_m.shape[-1])
        setrank_cf_idx = infer_cf_feature_indices(
            setrank_feat_names if setrank_feat_names else (SETRANK_SINGLE_TRACK_FEATURES + SETRANK_ARTIST_FEATURES)
        )

        strm_m = Stage2RankerPlugin(
            "strm_stage2_cold",
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.10),
            train_kwargs={"epochs": 14, "batch_size": 128, "lr": 1.5e-3, "weight_decay": 0.04, "cap": 2, "seed": seed, "cf_dropout_prob": 0.25, "cf_feature_indices": setrank_cf_idx},
            device=device,
        )
        strm_m.fit({"X_tr": X_tr_m, "y_tr": Y_tr_m, "cand_arts_tr": A_tr_m, "X_val": X_vc, "y_val": y_vc, "cand_arts_val": A_vc})
        X_tr_m_gate = X_tr_m[:32].copy()
        A_tr_m_gate = A_tr_m[:32].copy()
        del X_tr_m, Y_tr_m, C_tr_m, A_tr_m
        gc.collect()

        strm_r = Stage2RankerPlugin(
            "strm_stage2_r6",
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.10),
            train_kwargs={"epochs": 14, "batch_size": 128, "lr": 1.5e-3, "weight_decay": 0.04, "cap": 2, "seed": seed + 10, "cf_dropout_prob": 0.25, "cf_feature_indices": setrank_cf_idx},
            device=device,
        )
        strm_r.fit({"X_tr": X_tr_r, "y_tr": Y_tr_r, "cand_arts_tr": A_tr_r, "X_val": X_vr, "y_val": y_vr, "cand_arts_val": A_vr})
        del X_tr_r, Y_tr_r, C_tr_r, A_tr_r
        gc.collect()

        v_pred_c = strm_m.score({"X": X_vc, "cand_arts": A_vc})
        v_pred_r = strm_r.score({"X": X_vr, "cand_arts": A_vr})
        alpha_c, _ = _tune_splice_alpha_internal(val_c_proj, [v_cc[i] for i in range(len(v_cc))], v_pred_c, val_users, arts, is_r6=False)
        alpha_r, _ = _tune_splice_alpha_internal(val_r_proj, [v_rc[i] for i in range(len(v_rc))], v_pred_r, val_users, arts, is_r6=True, held_r6_indices=held_r6)

        val_s2_c = splice_top_k_scores(val_c_proj, [v_cc[i] for i in range(len(v_cc))], v_pred_c, alpha=alpha_c)
        e_pred_c = strm_m.score({"X": X_ec, "cand_arts": A_ec})
        e_pred_r = strm_r.score({"X": X_er, "cand_arts": A_er})
        s2_c = splice_top_k_scores(s1_c_proj, [e_cc[i] for i in range(len(e_cc))], e_pred_c, alpha=alpha_c)
        s2_r = splice_top_k_scores(s1_r_proj, [e_rc[i] for i in range(len(e_rc))], e_pred_r, alpha=alpha_r)

        pl_s2 = CallableRankerPlugin("strm_stage2", lambda c: c["base_scores"])
        res_s2_cap2 = eval_bench_p6(pl_s2, _make_p6_ctx(s2_c, s2_r), cap=2, n_boot=n_boot, enforce_depth_gate=True)
        res_s2_peak = eval_bench_p6(pl_s2, _make_p6_ctx(s2_c, s2_r), cap=None, n_boot=n_boot, enforce_depth_gate=True)
        bits_s2 = compute_disjoint_bits_per_play(
            val_s2_c, val_pools, val_targets, s2_c, test_pools, test_targets, pop_prior=pop_prior_train
        )

        # Hard gates on STRM Stage-2
        strm_m.model.train()
        strm_m.model.zero_grad(set_to_none=True)
        strm_m.model(torch.from_numpy(X_tr_m_gate), cand_arts=torch.from_numpy(A_tr_m_gate)).pow(2).mean().backward()
        rng_null = np.random.default_rng(seed + 777)
        null_ndcgs = []
        for _ in range(3):
            perm = rng_null.permutation(len(eval_users))
            sn = s2_c[perm]
            null_ndcgs.append(float(np.mean([
                extended_rank_metrics(fast_rank_subset_artist_capped(sn[i], test_pools[i], arts, top_k=20, max_per_artist=2), test_targets[i])["ndcg@20"]
                for i in range(len(eval_users))
            ])))
        held_mask_r6 = np.zeros(len(arts), dtype=bool)
        held_mask_r6[held_r6] = True

        def _fit_r6_precision_gate(emb_in: np.ndarray) -> np.ndarray:
            return fit_external_taste_precision(
                emb_in, train_npz, exclude_track_ids=held_r6_set, max_users=20000, seed=seed + 10
            )

        gates = run_hard_gates(
            zero_leakage={"fit_fn": _fit_r6_precision_gate, "clean_data": views_s2["mu_s"], "held_mask": held_mask_r6},
            depth_variance={"scores": s2_c, "track_artist_id": arts, "unseen_masks": test_pools, "max_ratio": 1.05},
            placebo_and_null={
                "candidate_score": float(res_s2_cap2["cold_ndcg@20"]["mean"]),
                "baseline_score": float(np.mean(null_ndcgs)),
                "placebo_score": float(res_pa_cap2["cold_ndcg@20"]["mean"]),
                "null_scores": null_ndcgs,
            },
            neural_health={"model": strm_m.model, "max_dead_grad_frac": 0.05},
            require_all=True,
        )
        out["strm_stage2"] = {
            "alpha_c": float(alpha_c),
            "alpha_r": float(alpha_r),
            "cap2": res_s2_cap2,
            "peak": res_s2_peak,
            "bits": bits_s2,
            "hard_gates": gates,
        }

    # --- D. Strict 5-Fold Zero-Train-Artist (0-play-artist, strictly Pure-Audio / Stage-1) ---
    if run_5fold:
        uniq_arts = np.unique(arts)
        art_fold = {int(a): int(i % 5) for i, a in enumerate(np.random.default_rng(2026).permutation(uniq_arts))}
        u_5f = EigenRhythmUnifiedV3(_make_pure_audio_specs(views_pa), cfg_v3)
        folds_5f: list[dict[str, Any]] = []
        for fi in range(5):
            held_a = {a for a, ff in art_fold.items() if ff == fi}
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
            sc_f = combine_track_and_artist_coherence(
                *u_5f.score_components(f_items, arts, compute_artist_coherence=True),
                arts, beta=0.35, tau=2.0, variance_preserve=True,
            )
            folds_5f.append({"base_scores": sc_f, "pools": f_pools, "tgts": f_tgts, "sticky": f_sticky})
        pl_5f = CallableRankerPlugin("strict_5fold_zero_train_artist", lambda c: c["base_scores"])
        f5_ctx = {"arts": arts, "plays": plays_p6, "folds": folds_5f}
        res_5f_cap2 = eval_strict_5fold(pl_5f, f5_ctx, cap=2)
        res_5f_peak = eval_strict_5fold(pl_5f, f5_ctx, cap=None)
        out["zero_train_artist_strict_5fold"] = {
            "source_npz": str(pure_npz),
            "cf_regime": "0%-CF (pure_audio_stage1)",
            "cap2": res_5f_cap2,
            "peak": res_5f_peak,
        }

    return out


def evaluate_ug1k_v2(
    data_root: Path,
    *,
    emb_npz: Path,
    seed: int = 7,
    run_strm: bool = True,
    n_boot: int = 200,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate `bench_underground_1k` (Cold/Ultra/Indie/Warm, MBID/NFKD audit, STRM, `bits_per_play`)."""
    ug_dir = data_root / "bench_underground_1k"
    bdir = data_root / "bench_p6"

    # Exact MBID + NFKD zero-leakage catalog overlap audit against bench_p6
    p6_records = _load_catalog_records_ro(bdir / "corpus.sqlite")
    ug_records = _load_catalog_records_ro(ug_dir / "corpus.sqlite")
    mbid_nfkd_audit = audit_catalog_mbid_and_nfkd_overlap(p6_records, ug_records)

    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_tracks = len(arts)
    with np.load(data_root / "phase8_wave1" / "cache_ug1k_views.npz", allow_pickle=False) as vug:
        neutral = np.asarray(vug["neutral_emb"], dtype=np.float32)

    dyn_ug_raw = np.asarray(np.load(ug_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    mix_db_ug = dyn_ug_raw[:, 0] if dyn_ug_raw.shape[-1] == 8 else dyn_ug_raw[:, 8]

    views, health = build_encoder_views(emb_npz, raw_loudness=mix_db_ug, include_cf=True, seed=seed)
    cfg_ug = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    t_items, c_items, r_items = corpus["t_train_items"], corpus["c_train_items"], corpus["r6_train_items"]
    test_pools = [
        np.where(~np.isin(arts, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
        for sp in corpus["c_splits"]
    ]
    test_targets = [sp.test_tracks for sp in corpus["c_splits"]]

    # Build strictly disjoint external LB train/val users for ug1k calibration & STRM training.
    ext_ug = ug_dir / "external_lb_underground.npz"
    with np.load(ext_ug, allow_pickle=False) as du:
        t_ptr_u, t_idx_u, t_cnt_u = du["t_ptr"], du["t_idx"], du["t_cnt"]
        meta_u = json.loads(bytes(du["meta_json"]).decode("utf-8"))
        assert int(meta_u["overlap_with_bench_users"]) == 0

    # Train-only popularity prior from external LB users (0 overlap with ug1k bench users).
    pop_ug = np.bincount(t_idx_u.astype(np.int64), minlength=n_tracks).astype(np.float64) + 1e-6

    def _sample_ug_ext_users(
        exclude_track_ids: set[int] | None = None,
        *,
        max_users: int = 3400,
        sample_seed: int = seed + 700,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rng_u = np.random.default_rng(sample_seed)
        excl_mask = np.zeros(n_tracks, dtype=bool)
        if exclude_track_ids:
            excl_mask[np.fromiter(exclude_track_ids, dtype=np.int64, count=len(exclude_track_ids))] = True
        all_u: list[dict[str, Any]] = []
        for u_i in rng_u.permutation(len(t_ptr_u) - 1):
            p0, p1 = int(t_ptr_u[u_i]), int(t_ptr_u[u_i + 1])
            if (p1 - p0) < 15 or (p1 - p0) > 1200:
                continue
            idxs = t_idx_u[p0:p1].astype(np.int64)
            cnts = t_cnt_u[p0:p1].astype(np.float32)
            if exclude_track_ids:
                keep = ~excl_mask[idxs]
                idxs = idxs[keep]
                cnts = cnts[keep]
                if len(idxs) < 15:
                    continue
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
            all_u.append({
                "train_items": (tr_idx, np.log1p(cnts[~is_hold]).astype(np.float32)),
                "seen_artists": {int(a) for a in arts[tr_idx]},
                "test_tracks": {int(x) for x in te_idx},
                "test_plays": {int(x): float(c) for x, c in zip(te_idx, cnts[is_hold])},
            })
            if len(all_u) >= max_users:
                break
        n_u_tr_loc = int(0.82 * len(all_u))
        return all_u[:n_u_tr_loc], all_u[n_u_tr_loc:]

    ug_tr_u, ug_val_u = _sample_ug_ext_users(exclude_track_ids=None, max_users=3400, sample_seed=seed + 700)
    val_items_ug = [u["train_items"] for u in ug_val_u]
    val_pools_ug = [
        np.where(~np.isin(arts, np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))))[0]
        for u in ug_val_u
    ]
    val_targets_ug = [u["test_tracks"] for u in ug_val_u]

    # --- Zero-shot Stage-1 (no external LB CF projection) ---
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
    s_zs_val = combine_track_and_artist_coherence(*u_zs.score_components(val_items_ug, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)

    pl_zs = CallableRankerPlugin("ug1k_zeroshot_s1", lambda c: c["base_scores"])
    res_ug_zs = eval_bench_ug1k(
        pl_zs,
        {"corpus": corpus, "arts": arts, "neutral_emb": neutral, "temporal_ctx": {"base_scores": s_zs_t}, "cold_ctx": {"base_scores": s_zs_c}, "r6_ctx": {"base_scores": s_zs_r}},
        cap=None, n_boot=n_boot, enforce_depth_gate=True,
    )
    bits_zs = compute_disjoint_bits_per_play(
        s_zs_val, val_pools_ug, val_targets_ug, s_zs_c, test_pools, test_targets, pop_prior=pop_ug
    )

    out: dict[str, Any] = {
        "n_test_users": len(corpus["c_splits"]),
        "n_disjoint_val_users": len(ug_val_u),
        "mbid_nfkd_overlap_audit": mbid_nfkd_audit,
        "health": health,
        "zero_shot_stage1": {"metrics": res_ug_zs, "bits": bits_zs},
    }

    if run_strm:
        held_r6_ug = {int(x) for x in corpus["held_r6_set"]}
        prec_ug_m = {k: fit_external_taste_precision(views[k], ext_ug, max_users=25000, seed=seed) for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")}
        prec_ug_r = {k: fit_external_taste_precision(views[k], ext_ug, exclude_track_ids=held_r6_ug, max_users=25000, seed=seed + 10) for k in ("cf_s", "cf_m", "mu_s", "mu_m", "mert_s", "clap2_s")}

        cf_ug = build_external_rdlae_fease_cf_pairs_and_svd(ext_ug, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=256, seed=seed)
        ug_audio_views = [views["cf_s"], views["mu_s"], views["clap2_s"], views["mert_s"], views["stems_w"]]
        _, cf_ug_emb = train_attentive_stats_cf_projector(
            ug_audio_views, cf_ug["pairs"], cf_ug["weights"], arts,
            anchor_indices=(0, 1, 2), svd_target=cf_ug["svd_target"], svd_mask=cf_ug["svd_mask"],
            proj_dim=256, steps=600, device=device, seed=seed,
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
            proj_dim=256, steps=600, device=device, seed=seed + 10,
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
        s1_val = combine_track_and_artist_coherence(*u_ug_m.score_components(val_items_ug, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)

        top_k = 500
        views_ug_rr = {
            "cf_s": cf_ug_s, "r_cf_s": r_ug_s, "cf_m": cf_ug_m,
            "mu_s": views["mu_s"], "r_mu_s": views["r_mu_s"],
            "mert_s": views["mert_s"], "r_mert_s": views["r_mert_s"],
            "clap2_s": views["clap2_s"], "r_clap2_s": views["r_clap2_s"],
            "omar_w": views["omar_w"], "r_omar": views["r_omar_w"],
            "stems_w": views["stems_w"], "r_stems": views["r_stems_w"],
        }
        # Strictly separate R6 views, aux, user histories, and STRM ranker excluding `held_r6_ug` (zero R6 leakage!)
        views_ug_rr_r = {**views_ug_rr, "cf_s": cf_ug_sr, "r_cf_s": r_ug_sr, "cf_m": cf_ug_mr}
        aux_ug = precompute_catalog_setrank_aux(views_ug_rr, arts)
        aux_ug_r = precompute_catalog_setrank_aux(views_ug_rr_r, arts)

        ug_tr_u_r, ug_val_u_r = _sample_ug_ext_users(
            exclude_track_ids=held_r6_ug, max_users=3400, sample_seed=seed + 1700
        )

        setrank_cf_idx_ug = infer_cf_feature_indices(SETRANK_SINGLE_TRACK_FEATURES + SETRANK_ARTIST_FEATURES)
        X_utr, Y_utr, A_utr, C_utr = _build_setrank_dataset_chunked(
            ug_tr_u, views_ug_rr, prec_ug_m, arts, cfg_ug, top_k=top_k, use_art_coh_base=True, chunk_size=700, return_track_indices=True
        )
        X_uva, Y_uva, A_uva, C_uva = _build_setrank_dataset_chunked(
            ug_val_u, views_ug_rr, prec_ug_m, arts, cfg_ug, top_k=top_k, use_art_coh_base=True, chunk_size=700, return_track_indices=True
        )
        c_va = np.asarray(C_uva, dtype=np.int64)
        strm_ug = Stage2RankerPlugin(
            "ug1k_strm_s2",
            STRMStage2Ranker(X_utr.shape[-1], d_model=48, n_steps=2, dropout=0.10),
            train_kwargs={"epochs": 12, "batch_size": 128, "lr": 1.5e-3, "weight_decay": 0.04, "cap": 2, "seed": seed, "cf_dropout_prob": 0.25, "cf_feature_indices": setrank_cf_idx_ug},
            device=device,
        )
        strm_ug.fit({"X_tr": X_utr, "y_tr": Y_utr, "cand_arts_tr": A_utr, "X_val": X_uva, "y_val": Y_uva, "cand_arts_val": A_uva})
        del X_utr, Y_utr, C_utr, A_utr
        gc.collect()

        X_utr_r, Y_utr_r, A_utr_r, C_utr_r = _build_setrank_dataset_chunked(
            ug_tr_u_r, views_ug_rr_r, prec_ug_r, arts, cfg_ug, top_k=top_k, use_art_coh_base=True, exclude_track_ids=held_r6_ug, chunk_size=700, return_track_indices=True
        )
        X_uva_r, Y_uva_r, A_uva_r, C_uva_r = _build_setrank_dataset_chunked(
            ug_val_u_r, views_ug_rr_r, prec_ug_r, arts, cfg_ug, top_k=top_k, use_art_coh_base=True, exclude_track_ids=held_r6_ug, chunk_size=700, return_track_indices=True
        )
        strm_ug_r = Stage2RankerPlugin(
            "ug1k_strm_s2_r6",
            STRMStage2Ranker(X_utr_r.shape[-1], d_model=48, n_steps=2, dropout=0.10),
            train_kwargs={"epochs": 12, "batch_size": 128, "lr": 1.5e-3, "weight_decay": 0.04, "cap": 2, "seed": seed + 10, "cf_dropout_prob": 0.25, "cf_feature_indices": setrank_cf_idx_ug},
            device=device,
        )
        strm_ug_r.fit({"X_tr": X_utr_r, "y_tr": Y_utr_r, "cand_arts_tr": A_utr_r, "X_val": X_uva_r, "y_val": Y_uva_r, "cand_arts_val": A_uva_r})
        del X_utr_r, Y_utr_r, C_utr_r, A_utr_r, X_uva_r, Y_uva_r, C_uva_r, A_uva_r
        gc.collect()

        c_t = np.asarray([fast_rank_subset(s1_t[i], np.arange(n_tracks), top_k=top_k) for i in range(len(t_items))], dtype=np.int64)
        c_c = np.asarray([fast_rank_subset(s1_c[i], test_pools[i], top_k=top_k) for i in range(len(c_items))], dtype=np.int64)
        c_r = np.asarray([fast_rank_subset(s1_r[i], corpus["held_r6_arr"], top_k=top_k) for i in range(len(r_items))], dtype=np.int64)
        X_et, _, _ = build_setrank_features(t_items, [c_t[i] for i in range(len(c_t))], s1_t, views_ug_rr, arts, precs=prec_ug_m, v3_cfg=cfg_ug, include_artist_features=True, catalog_aux=aux_ug)
        X_ec, _, _ = build_setrank_features(c_items, [c_c[i] for i in range(len(c_c))], s1_c, views_ug_rr, arts, precs=prec_ug_m, v3_cfg=cfg_ug, include_artist_features=True, catalog_aux=aux_ug)
        X_er, _, _ = build_setrank_features(r_items, [c_r[i] for i in range(len(c_r))], s1_r, views_ug_rr_r, arts, precs=prec_ug_r, v3_cfg=cfg_ug, include_artist_features=True, catalog_aux=aux_ug_r)
        A_et, A_ec, A_er = arts[c_t], arts[c_c], arts[c_r]

        alpha_ug = 0.75
        p_va = strm_ug.score({"X": X_uva, "cand_arts": A_uva})
        s2_val = splice_top_k_scores(s1_val, [c_va[i] for i in range(len(c_va))], p_va, alpha=alpha_ug)
        p_t = strm_ug.score({"X": X_et, "cand_arts": A_et})
        p_c = strm_ug.score({"X": X_ec, "cand_arts": A_ec})
        p_r = strm_ug_r.score({"X": X_er, "cand_arts": A_er})
        s2_t = splice_top_k_scores(s1_t, [c_t[i] for i in range(len(c_t))], p_t, alpha=alpha_ug)
        s2_c = splice_top_k_scores(s1_c, [c_c[i] for i in range(len(c_c))], p_c, alpha=alpha_ug)
        s2_r = splice_top_k_scores(s1_r, [c_r[i] for i in range(len(c_r))], p_r, alpha=alpha_ug)

        pl_ug_s2 = CallableRankerPlugin("ug1k_strm_s2", lambda c: c["base_scores"])
        res_ug_s2 = eval_bench_ug1k(
            pl_ug_s2,
            {"corpus": corpus, "arts": arts, "neutral_emb": neutral, "temporal_ctx": {"base_scores": s2_t}, "cold_ctx": {"base_scores": s2_c}, "r6_ctx": {"base_scores": s2_r}},
            cap=None, n_boot=n_boot, enforce_depth_gate=True,
        )
        bits_s2 = compute_disjoint_bits_per_play(
            s2_val, val_pools_ug, val_targets_ug, s2_c, test_pools, test_targets, pop_prior=pop_ug
        )
        out["ext_lb_stage2_strm"] = {"alpha_ug": alpha_ug, "metrics": res_ug_s2, "bits": bits_s2}

    return out


def evaluate_mtt_v2(
    data_root: Path,
    *,
    mtt_emb_npz: Path,
    probe_type: str = "logistic",
    device: str = "cpu",
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate MagnaTagATune official 12/1/3 + unseen-artist linear probes (ROC-AUC and PR-AUC/AP)."""
    ds = load_mtt_official_split(data_root / "academic_suite" / "mtt")
    with np.load(mtt_emb_npz, allow_pickle=False) as d:
        clip_ids = [str(x) for x in d["clip_ids"]]
        avail_keys = [k for k in ("embeddings", "mulan_emb", "clap2_emb", "mert_emb", "cf_emb", "stream_mix") if k in d.files]
        arrays = {k: np.asarray(d[k], dtype=np.float32) for k in avail_keys}

    id_to_row = {cid: i for i, cid in enumerate(clip_ids)}
    present = np.array([str(cid) in id_to_row for cid in ds.clip_ids], dtype=bool)
    tr_idx = ds.train_idx[present[ds.train_idx]]
    va_idx = ds.val_idx[present[ds.val_idx]]
    te_idx = ds.test_idx[present[ds.test_idx]]

    results: dict[str, Any] = {
        "dataset": "MagnaTagATune",
        "split": "official_12_1_3_plus_unseen_artist",
        "n_present": int(present.sum()),
        "n_total": len(ds.clip_ids),
        "heads": {},
    }
    for head_key in avail_keys:
        arr = arrays[head_key]
        if arr.ndim == 3:
            arr = arr.mean(axis=1)
        aligned = np.zeros((len(ds.clip_ids), arr.shape[1]), dtype=np.float32)
        for i, cid in enumerate(ds.clip_ids):
            r = id_to_row.get(str(cid))
            if r is not None:
                aligned[i] = arr[r]
        probe_res = evaluate_audio_linear_probe(
            aligned,
            ds.labels,
            tr_idx,
            va_idx,
            te_idx,
            model_name=head_key,
            artist_ids=ds.artist_ids,
            probe_type=probe_type,
            n_boot=n_boot,
            seed=seed,
            device=device,
            enforce_gates=True,
        )
        results["heads"][head_key] = probe_res
    return results


def evaluate_spotify_mpd_v2(
    data_root: Path,
    *,
    s1_emb_npz: Path | None = None,
    s2_emb_npz: Path | None = None,
    seed: int = 42,
    epochs: int = 24,
    n_boot: int = 200,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate sealed disjoint Spotify MPD strictly separating 0%-CF vs LB-CF cross-platform transfer."""
    mpd_dir = data_root / "academic_suite" / "spotify_mpd_sealed"
    with np.load(mpd_dir / "sealed_mpd_split.npz", allow_pickle=False) as d:
        arts = np.asarray(d["track_artist_id"], dtype=np.int64)
        held_r6 = np.asarray(d["held_r6_indices"], dtype=np.int64)
        z_mask = np.asarray(d["zero_train_artist_mask"], dtype=bool)
        tr_u, va_u, te_u = _unpack_users(d, "tr"), _unpack_users(d, "va"), _unpack_users(d, "te")

    pools_tr = _unseen_artist_pools(tr_u, arts)
    pools_va = _unseen_artist_pools(va_u, arts)
    pools_te = _unseen_artist_pools(te_u, arts)
    all_u = tr_u + va_u + te_u
    utc = _build_user_track_count_matrix(all_u, len(arts))
    held_u = np.zeros(len(all_u), dtype=bool)
    held_u[len(tr_u) :] = True
    train_pop_log = fit_coldstart_train_pop_log(utc, held_u)
    pop_prior_tr = np.asarray(utc[: len(tr_u)].sum(axis=0), dtype=np.float64) + 1e-6

    va_targets = [u["target_tracks"] for u in va_u]
    te_targets = [u["target_tracks"] for u in te_u]

    def _run_regime(
        emb_npz: Path,
        *,
        regime_key: str,
        cf_regime_label: str,
        uses_cf_embedding: bool,
        include_train_pop: bool,
    ) -> dict[str, Any]:
        with np.load(emb_npz, allow_pickle=False) as de:
            view_embs: dict[str, np.ndarray] = {
                "clap2": _l2_normalize_rows(np.asarray(de["clap2_emb"], dtype=np.float32).mean(axis=1)),
                "mulan": _l2_normalize_rows(np.asarray(de["mulan_emb"], dtype=np.float32).mean(axis=1)),
                "stream": _l2_normalize_rows(np.asarray(de["stream_mix"], dtype=np.float32).mean(axis=1)),
            }
            if "mert_emb" in de.files:
                view_embs["mert"] = _l2_normalize_rows(np.asarray(de["mert_emb"], dtype=np.float32).mean(axis=1))
            if uses_cf_embedding and "cf_emb" in de.files:
                view_embs["cf"] = _l2_normalize_rows(np.asarray(de["cf_emb"], dtype=np.float32).mean(axis=1))

        held_t_mask = z_mask[arts]
        bg_grams = fit_coldstart_bg_grams(view_embs, held_t_mask)
        loo_embs = {vn: make_loo_artist_embeddings(E, arts)[0] for vn, E in view_embs.items()}
        neutral = _l2_normalize_rows(np.concatenate([view_embs[k][:, :256] for k in sorted(view_embs)], axis=1))

        def _comp(users: list[dict], pools: list[np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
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
            "arts": arts,
            "val_users": va_u,
            "test_users": te_u,
            "pools_va": pools_va,
            "pools_te": pools_te,
            "held_r6": held_r6,
            "zero_train_artist_mask": z_mask,
            "neutral_emb": neutral,
            "val_eval_ctx": {"base_scores": base_s1_va, "cand_indices": s2_va["C"], "X": s2_va["X"], "cand_arts": s2_va["A"]},
            "test_eval_ctx": {"base_scores": base_s1_te, "cand_indices": s2_te["C"], "X": s2_te["X"], "cand_arts": s2_te["A"]},
        }
        pl_s1 = CallableRankerPlugin(f"{regime_key}_s1", lambda c: c["base_scores"])
        r_s1 = eval_external_coldstart_plugin(pl_s1, ctx_mpd, cap=2, n_boot=n_boot, enforce_depth_gate=True)
        bits_s1 = compute_disjoint_bits_per_play(
            base_s1_va, pools_va, va_targets, base_s1_te, pools_te, te_targets, pop_prior=pop_prior_tr
        )

        strm = Stage2RankerPlugin(
            f"{regime_key}_strm_s2",
            STRMStage2Ranker(int(s2_tr["X"].shape[-1]), d_model=48, n_steps=2, dropout=0.10),
            train_kwargs={"epochs": int(epochs), "batch_size": 64, "lr": 2.5e-3, "weight_decay": 1e-3, "cap": 2, "seed": seed, "cf_dropout_prob": 0.0},
            device=device,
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

        va_s2_full = splice_top_k_scores(base_s1_va, [s2_va["C"][i] for i in range(len(va_u))], va_pred, alpha=alpha_sel)
        te_s2_full = splice_top_k_scores(base_s1_te, [s2_te["C"][i] for i in range(len(te_u))], strm.score(ctx_mpd["test_eval_ctx"]), alpha=alpha_sel)

        r_s2_cap2 = eval_external_coldstart_plugin(strm, ctx_mpd, cap=2, alpha=alpha_sel, n_boot=n_boot, enforce_depth_gate=True)
        r_s2_peak = eval_external_coldstart_plugin(strm, ctx_mpd, cap=None, alpha=alpha_sel, n_boot=n_boot, enforce_depth_gate=True)
        bits_s2 = compute_disjoint_bits_per_play(
            va_s2_full, pools_va, va_targets, te_s2_full, pools_te, te_targets, pop_prior=pop_prior_tr
        )

        return {
            "cf_regime": cf_regime_label,
            "uses_cf_embedding": bool(uses_cf_embedding),
            "uses_external_pop": bool(include_train_pop),
            "views_used": vnames,
            "alpha_selected": float(alpha_sel),
            "stage1": r_s1,
            "stage1_bits": bits_s1,
            "stage2_strm_cap2": r_s2_cap2,
            "stage2_strm_peak": r_s2_peak,
            "stage2_bits": bits_s2,
        }

    regimes: dict[str, Any] = {}
    pure_src = s1_emb_npz if (s1_emb_npz is not None and s1_emb_npz.exists()) else s2_emb_npz
    if pure_src is not None and pure_src.exists():
        regimes["pure_audio_0pct_cf"] = _run_regime(
            pure_src,
            regime_key="mpd_pure_audio_0pct_cf",
            cf_regime_label=MPD_REGIME_PURE_AUDIO_0PCT_CF,
            uses_cf_embedding=False,
            include_train_pop=False,
        )
    if s2_emb_npz is not None and s2_emb_npz.exists():
        regimes["cross_platform_lb_cf_transfer"] = _run_regime(
            s2_emb_npz,
            regime_key="mpd_lb_cf_transfer",
            cf_regime_label=MPD_REGIME_LB_CF_TRANSFER,
            uses_cf_embedding=True,
            include_train_pop=False,
        )
        regimes["cross_platform_lb_cf_transfer_plus_ext_pop"] = _run_regime(
            s2_emb_npz,
            regime_key="mpd_lb_cf_transfer_ext_pop",
            cf_regime_label=MPD_REGIME_LB_CF_TRANSFER_EXT_POP,
            uses_cf_embedding=True,
            include_train_pop=True,
        )

    return {
        "n_train_users": len(tr_u),
        "n_val_users": len(va_u),
        "n_test_users": len(te_u),
        "strict_cf_separation_enforced": True,
        "regimes": regimes,
    }


def evaluate_personal_library_v2(
    data_root: Path,
    *,
    personal_emb_npz: Path,
    seed: int = 7,
) -> dict[str, Any]:
    """Evaluate personal `library.db` strictly read-only (`mode=ro`) with disjoint-val `bits_per_play`."""
    db_path = data_root / "library.db"
    stat_before = (db_path.stat().st_size, db_path.stat().st_mtime_ns)

    p_ctx = load_personal_readonly_context(data_root)
    store = load_store(data_root / "embeddings")
    uni = build_universe_readonly(db_path, store)
    p_k2i = {k: i for i, k in enumerate(store.keys)}
    n_items = len(store.keys)
    cutoff = int(p_ctx["cutoff"])
    art_of = dict(zip(uni.keys, uni.artist))
    local = [k for k, s in zip(uni.keys, uni.source) if s == 0 and k in p_k2i]
    held_arts = {a for a in sorted({art_of[k] for k in local}) if _hash_holdout(a)}

    def _build_ev(for_artist: bool) -> tuple[np.ndarray, np.ndarray]:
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

    ch_ev_i, ch_ev_t = _build_ev(for_artist=False)
    ar_ev_i, ar_ev_t = _build_ev(for_artist=True)

    with np.load(personal_emb_npz, allow_pickle=False) as d:
        keys_np = [str(k) for k in d["keys"]]
        has_cf = "cf_emb" in d.files
        cf_raw = _l2_norm(np.asarray(d["cf_emb"], dtype=np.float32).mean(axis=1)) if has_cf else None
        mu_raw = _l2_norm(np.asarray(d["mulan_emb"], dtype=np.float32).mean(axis=1))
        c2_raw = _l2_norm(np.asarray(d["clap2_emb"], dtype=np.float32).mean(axis=1))
        mx_raw = _l2_norm(np.asarray(d["stream_mix"], dtype=np.float32).mean(axis=1))

    idx_map = {k: i for i, k in enumerate(keys_np)}
    order = np.array([idx_map[k] for k in store.keys], dtype=np.int64)
    mu_e = _pca_whiten_safe(mu_raw[order], k=min(256, mu_raw.shape[1]), eps_ratio=0.01, seed=seed)
    c2_e = _pca_whiten_safe(c2_raw[order], k=min(256, c2_raw.shape[1]), eps_ratio=0.01, seed=seed + 1)
    mx_e = _pca_whiten_safe(mx_raw[order], k=min(256, mx_raw.shape[1]), eps_ratio=0.01, seed=seed + 2)
    if cf_raw is not None:
        cf_e = cf_raw[order]
        joint = _l2_norm(np.concatenate([0.50 * cf_e, 0.25 * mu_e, 0.15 * c2_e, 0.10 * mx_e], axis=1))
    else:
        joint = _l2_norm(np.concatenate([0.45 * mu_e, 0.35 * c2_e, 0.20 * mx_e], axis=1))

    def _ridge_score(emb: np.ndarray, ev_i: np.ndarray, ev_t: np.ndarray, lam: float = 8.0) -> np.ndarray:
        if len(ev_i) == 0:
            return np.zeros(n_items, dtype=np.float32)
        t_max = float(ev_t.max())
        w = np.exp(-(t_max - ev_t) / (365.0 * 86400.0 * 2.0)).astype(np.float64)
        uniq, inv = np.unique(ev_i, return_inverse=True)
        w_u = np.bincount(inv, weights=w).astype(np.float64)
        X = emb[uniq].astype(np.float64)
        G = (X.T * w_u) @ X + lam * np.eye(X.shape[1], dtype=np.float64)
        rhs = (X.T * w_u).sum(axis=1)
        coef = np.linalg.solve(G, rhs)
        return (emb.astype(np.float64) @ coef).astype(np.float32)

    s_chrono = _ridge_score(joint, ch_ev_i, ch_ev_t)
    s_artist = _ridge_score(joint, ar_ev_i, ar_ev_t)

    pl_pers = CallableRankerPlugin("personal_ro", lambda c: c["scores"])
    res_ch = eval_personal_library_ro(pl_pers, {**p_ctx, "scores": s_chrono})
    res_ar = eval_personal_library_ro(pl_pers, {**p_ctx, "scores": s_artist})
    res_pers = {
        "model": "personal_ro",
        "benchmark": "personal_library_ro",
        "chrono_new_vs_skip_auc": res_ch.get("chrono_new_vs_skip_auc"),
        "artist_local_ndcg@20": res_ar.get("artist_local_ndcg@20"),
        "artist_local_auc": res_ar.get("artist_local_auc"),
        "artist_sticky_auc": res_ar.get("artist_sticky_auc"),
        "latency_ms": res_ar.get("latency_ms"),
    }

    # Disjoint-val calibrated bits_per_play: calibrate tau on chrono unseen positives, evaluate on held-out artists.
    local_mask = np.zeros(n_items, dtype=bool)
    for k in local:
        local_mask[p_k2i[k]] = True
    held_art_mask = np.array([art_of.get(k, "") in held_arts for k in store.keys], dtype=bool) & local_mask
    held_pos_mask = np.array(
        [(art_of.get(k, "") in held_arts) and (len(uni.plays.get(k, [])) > 0) for k in store.keys],
        dtype=bool,
    ) & local_mask

    val_cand = local_mask & (~held_art_mask)
    val_pos = np.array([any(t >= cutoff for t in uni.plays.get(k, [])) for k in store.keys], dtype=bool) & val_cand
    bits_personal: dict[str, Any] | None = None
    if int(val_pos.sum()) > 0 and int(held_pos_mask.sum()) > 0:
        cal = calibrate_softmax_temperature(s_chrono[None, :], val_pos[None, :], val_cand[None, :])
        bits_personal = compute_bits_per_play_metrics(
            s_artist[None, :], held_pos_mask[None, :], held_art_mask[None, :], tau=float(cal["tau"])
        )
        bits_personal["tau_source"] = "disjoint_chrono_val"
        bits_personal["val_calibration"] = cal

    stat_after = (db_path.stat().st_size, db_path.stat().st_mtime_ns)
    if stat_before != stat_after:
        raise RuntimeError("library.db was modified during strictly read-only evaluation!")

    return {
        "readonly_verified": True,
        "n_items": n_items,
        "metrics": res_pers,
        "bits_unseen_artist": bits_personal,
    }


def render_v2_suite_markdown(report: dict[str, Any]) -> str:
    """Render a concise markdown summary table for a unified eval suite run."""
    lines: list[str] = [
        f"# Unified Honest Evaluation Report: `{report.get('model_name', 'unknown')}`",
        "",
        f"- **Timestamp (UTC)**: `{report.get('timestamp_utc', 'n/a')}`",
        f"- **Encoder family**: `{report.get('family', 'unknown')}`",
    ]
    if report.get("non_forgetting") is not None:
        nf = report["non_forgetting"]
        lines.append(
            f"- **Stage-1 vs Stage-2 Non-Forgetting**: "
            f"`exact_zero={nf['exact_zero_non_forgetting']}` "
            f"(max acoustic abs diff = `{nf['max_acoustic_abs_diff']:.3e}`, "
            f"cf_emb abs diff = `{nf['cf_emb_max_abs_diff']:.3e}`)"
        )
    lines.append("")

    def _fmt(v: Any, nd: int = 4) -> str:
        if v is None:
            return "n/a"
        return f"{float(v):.{nd}f}"

    lines.append("## Summary Metrics & Disjoint-Val Calibrated `bits_per_play`")
    lines.append("")
    lines.append("| Benchmark / Regime | CF Regime | NDCG@20 | ROC-AUC | bits/play | bits saved vs unif | bits saved vs pop | val tau |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    p6 = report.get("bench_p6")
    if p6:
        for key, label, regime in (
            ("pure_audio_0pct_cf", "bench_p6 Pure-Audio (cap=2)", "0%-CF"),
            ("stage1_multihead_cold", "bench_p6 Stage-1 Cold (cap=2)", "Encoder CF"),
            ("strm_stage2", "bench_p6 STRM Stage-2 (cap=2)", "LB-CF + STRM"),
        ):
            if key in p6:
                m = p6[key]["cap2"]
                b = p6[key]["bits"]
                nd = m["cold_ndcg@20"]["mean"] if isinstance(m["cold_ndcg@20"], dict) else m["cold_ndcg@20"]
                lines.append(
                    f"| {label} | {regime} | {_fmt(nd)} | {_fmt(m.get('roc_auc'))} | "
                    f"{_fmt(b['bits_per_play'])} | {_fmt(b['bits_saved_vs_uniform'])} | "
                    f"{_fmt(b.get('bits_saved_vs_pop'))} | {_fmt(b['tau'], 3)} |"
                )
        if "zero_train_artist_strict_5fold" in p6:
            z = p6["zero_train_artist_strict_5fold"]["cap2"]
            lines.append(
                f"| bench_p6 Strict 5-Fold 0-Play-Artist (cap=2) | 0%-CF | {_fmt(z.get('cold_ndcg@20'))} | n/a | n/a | n/a | n/a | n/a |"
            )

    ug = report.get("ug1k")
    if ug:
        for key, label, regime in (
            ("zero_shot_stage1", "ug1k Zero-Shot Stage-1", "Encoder CF"),
            ("ext_lb_stage2_strm", "ug1k STRM Stage-2", "Ext-LB + STRM"),
        ):
            if key in ug:
                m = ug[key]["metrics"]
                b = ug[key]["bits"]
                lines.append(
                    f"| {label} | {regime} | {_fmt(m.get('cold_ndcg@20'))} | {_fmt(m.get('roc_auc'))} | "
                    f"{_fmt(b['bits_per_play'])} | {_fmt(b['bits_saved_vs_uniform'])} | "
                    f"{_fmt(b.get('bits_saved_vs_pop'))} | {_fmt(b['tau'], 3)} |"
                )

    mpd = report.get("spotify_mpd")
    if mpd:
        for rkey, rval in mpd.get("regimes", {}).items():
            m = rval["stage2_strm_cap2"]
            b = rval["stage2_bits"]
            nd = m["cold_ndcg@20"]["mean"] if isinstance(m["cold_ndcg@20"], dict) else m["cold_ndcg@20"]
            lines.append(
                f"| Spotify MPD `{rkey}` (STRM cap=2) | {rval['cf_regime']} | {_fmt(nd)} | {_fmt(m.get('roc_auc'))} | "
                f"{_fmt(b['bits_per_play'])} | {_fmt(b['bits_saved_vs_uniform'])} | "
                f"{_fmt(b.get('bits_saved_vs_pop'))} | {_fmt(b['tau'], 3)} |"
            )

    pers = report.get("personal_library")
    if pers:
        pm = pers["metrics"]
        pb = pers.get("bits_unseen_artist")
        lines.append(
            f"| library.db (`mode=ro`) Unseen-Artist | Personal RO | {_fmt(pm.get('artist_local_ndcg@20'))} | "
            f"{_fmt(pm.get('artist_local_auc'))} | "
            f"{_fmt(pb['bits_per_play']) if pb else 'n/a'} | "
            f"{_fmt(pb['bits_saved_vs_uniform']) if pb else 'n/a'} | n/a | "
            f"{_fmt(pb['tau'], 3) if pb else 'n/a'} |"
        )

    mtt = report.get("mtt")
    if mtt and mtt.get("heads"):
        lines.extend(["", "## MagnaTagATune Official 12/1/3 Linear Probes", ""])
        lines.append("| Head | Official ROC-AUC | Official PR-AUC (AP) | Unseen-Artist ROC-AUC | Unseen-Artist PR-AUC |")
        lines.append("|---|---:|---:|---:|---:|")
        for hk, hv in mtt["heads"].items():
            roc_off = hv.get("test_macro_roc_auc", {}).get("mean") if isinstance(hv.get("test_macro_roc_auc"), dict) else hv.get("test_macro_roc_auc")
            pr_off = hv.get("test_macro_pr_auc", {}).get("mean") if isinstance(hv.get("test_macro_pr_auc"), dict) else hv.get("test_macro_pr_auc")
            un = hv.get("unseen_artist_test") or {}
            roc_un = un.get("macro_roc_auc", {}).get("mean") if isinstance(un.get("macro_roc_auc"), dict) else un.get("macro_roc_auc")
            pr_un = un.get("macro_pr_auc", {}).get("mean") if isinstance(un.get("macro_pr_auc"), dict) else un.get("macro_pr_auc")
            lines.append(f"| `{hk}` | {_fmt(roc_off)} | {_fmt(pr_off)} | {_fmt(roc_un)} | {_fmt(pr_un)} |")

    lines.append("")
    return "\n".join(lines)


def check_encoder_neural_health(
    model: EigenRhythmEncoderV1 | EncoderV2Base,
    *,
    device: str | torch.device = "cpu",
    seed: int = 7,
    max_dead_grad_frac: float = 0.05,
    ignore_param_names: Sequence[str] = (),
) -> dict[str, Any]:
    """Gate 4 neural health check using non-constant random unit-vector dot probes.

    Avoids the analytical zero-gradient bug of `F.normalize(z).pow(2).mean()` (which is
    identically `1/D` on unit-normed heads) so dead/zeroed heads actually fail Gate 4.
    """
    if str(device).startswith("cuda") and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    was_train = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    x_dbg = (torch.randn((2, 2, CHUNK_SAMPLES), generator=g, dtype=torch.float32) * 0.1).to(device)
    out_dbg = model(x_dbg, return_teacher=False)

    unit_norm_heads = ("cf_emb", "clap2_emb", "clap2_l_emb", "mulan_emb", "mert_emb", "stream_compact", "acoustic_mrl_emb")
    unnorm_heads = ("stem_active_logits", "dynamics_16", "trajectory")
    loss: torch.Tensor | None = None
    probed_heads: list[str] = []
    for hi, hname in enumerate(unit_norm_heads + unnorm_heads):
        if hname not in out_dbg:
            continue
        t = out_dbg[hname]
        if not isinstance(t, torch.Tensor) or not t.requires_grad:
            continue
        gp = torch.Generator(device="cpu").manual_seed(int(seed) + 101 + hi)
        probe = torch.randn(t.shape, generator=gp, dtype=torch.float32)
        if hname in unit_norm_heads:
            probe = torch.nn.functional.normalize(probe, dim=-1)
            term = (t.float() * probe.to(device=t.device)).sum(dim=-1).mean()
        else:
            term = (t.float() * probe.to(device=t.device)).mean()
        loss = term if loss is None else (loss + term)
        probed_heads.append(hname)

    if loss is None:
        raise RuntimeError("check_encoder_neural_health found zero differentiable serving heads")
    loss.backward()

    ignore = set(ignore_param_names)
    if isinstance(model, EncoderV2Base) and not model.trajectory_delta_enabled:
        ignore.update(n for n, _ in model.named_parameters() if n.startswith("trajectory_delta."))

    res = assert_neural_health(
        model,
        max_dead_grad_frac=max_dead_grad_frac,
        ignore_param_names=sorted(ignore),
    )
    res["probed_heads"] = probed_heads
    res["probe_type"] = "random_unit_dot_nonconstant"
    res["ignored_param_count"] = len(ignore)

    head_grad_norms: dict[str, float] = {}
    for prefix in (
        "cf_branch.",
        "mulan_head.",
        "clap2_head.",
        "mert_head.",
        "stream_projs.",
        "stem_gate_head.",
        "dynamics_head.",
        "trajectory_delta.",
        "acoustic_mrl_head.",
    ):
        sq = 0.0
        has_any = False
        for n, p in model.named_parameters():
            if n.startswith(prefix) and p.requires_grad and n not in ignore:
                has_any = True
                if p.grad is not None:
                    sq += float(p.grad.detach().float().pow(2).sum().item())
        if has_any:
            head_grad_norms[prefix.rstrip(".")] = round(math.sqrt(sq), 6)
    res["head_grad_norms"] = head_grad_norms

    model.zero_grad(set_to_none=True)
    if not was_train:
        model.eval()
    return res


def run_encoder_v2_eval_suite(
    data_root: Path,
    out_dir: Path,
    *,
    model_name: str = "encoder_eval",
    stage1_ckpt: Path | None = None,
    stage2_ckpt: Path | None = None,
    strict_non_forgetting: bool | None = None,
    use_ema: bool = True,
    strip_untrained_trajectory_delta: bool = True,
    p6_s2_emb_npz: Path | None = None,
    p6_s1_emb_npz: Path | None = None,
    ug1k_emb_npz: Path | None = None,
    mtt_emb_npz: Path | None = None,
    personal_emb_npz: Path | None = None,
    suites: Sequence[str] = ("bench_p6", "ug1k", "mtt", "spotify_mpd", "personal"),
    run_strm: bool = True,
    run_5fold: bool = True,
    n_boot: int = 200,
    device: str = "cpu",
    seed: int = 7,
    merge_existing: bool = False,
    emb_cache_dir: Path | None = None,
    use_emb_cache: bool = True,
) -> dict[str, Any]:
    """Run the unified honest evaluation suite and emit JSON + markdown reports."""
    if str(device).startswith("cuda") and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_emb_cache_dir = Path(emb_cache_dir) if emb_cache_dir is not None else default_shared_emb_cache_dir(data_root)
    t0 = time.perf_counter()
    json_path = out_dir / f"{model_name}_eval_suite.json"
    md_path = out_dir / f"{model_name}_eval_suite.md"
    report: dict[str, Any] = {}
    if merge_existing and json_path.is_file():
        report = json.loads(json_path.read_text(encoding="utf-8"))
    report.update({
        "model_name": str(model_name),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "family": report.get("family", "unknown"),
        "checkpoints": {
            "stage1": str(stage1_ckpt) if stage1_ckpt else report.get("checkpoints", {}).get("stage1"),
            "stage2": str(stage2_ckpt) if stage2_ckpt else report.get("checkpoints", {}).get("stage2"),
        },
        "eval_flags": {
            "use_ema": bool(use_ema),
            "strip_untrained_trajectory_delta": bool(strip_untrained_trajectory_delta),
            "use_emb_cache": bool(use_emb_cache),
            "emb_cache_dir": str(resolved_emb_cache_dir) if use_emb_cache else None,
        },
        "non_forgetting": report.get("non_forgetting"),
        "encoder_neural_health": report.get("encoder_neural_health"),
    })

    m1 = m2 = None
    meta1: dict[str, Any] | None = None
    meta2: dict[str, Any] | None = None
    if stage1_ckpt is not None:
        m1, meta1 = load_encoder_checkpoint(
            stage1_ckpt,
            device=device,
            with_teacher_heads=False,
            use_ema=use_ema,
            strip_untrained_trajectory_delta=strip_untrained_trajectory_delta,
        )
        report["family"] = meta1["family"]
        report["stage1_meta"] = meta1
    if stage2_ckpt is not None:
        m2, meta2 = load_encoder_checkpoint(
            stage2_ckpt,
            device=device,
            with_teacher_heads=False,
            use_ema=use_ema,
            strip_untrained_trajectory_delta=strip_untrained_trajectory_delta,
        )
        report["family"] = meta2["family"]
        report["stage2_meta"] = meta2

    if m1 is not None and m2 is not None:
        enforce = (report["family"] == "encoder_v2") if strict_non_forgetting is None else bool(strict_non_forgetting)
        s2_init_ema = bool(meta2 and meta2.get("stage2_init_from_ema", False))
        ema_mismatch = bool(meta1 and meta2 and meta1["loaded_from_ema"] != meta2["loaded_from_ema"])
        if s2_init_ema:
            if meta1 and meta1.get("loaded_from_ema", False):
                nf_rep = verify_stage1_vs_stage2_non_forgetting(
                    m1, m2, strict=enforce, device=device, seed=seed
                )
            elif stage1_ckpt is not None and stage2_ckpt is not None:
                nf_rep = verify_stage1_vs_stage2_non_forgetting(
                    stage1_ckpt, stage2_ckpt, strict=enforce, device=device, seed=seed, use_ema=True
                )
            else:
                nf_rep = verify_stage1_vs_stage2_non_forgetting(
                    m1, m2, strict=enforce, device=device, seed=seed
                )
            nf_rep["checked_on"] = "stage1_ema_vs_stage2_ema_init"
            report["non_forgetting"] = nf_rep
        elif ema_mismatch and stage1_ckpt is not None and stage2_ckpt is not None:
            nf_rep = verify_stage1_vs_stage2_non_forgetting(
                stage1_ckpt, stage2_ckpt, strict=enforce, device=device, seed=seed, use_ema=False
            )
            nf_rep["checked_on"] = "raw_model_state (stage1 has ema_state while stage2 has ema_state=None)"
            report["non_forgetting"] = nf_rep
        else:
            report["non_forgetting"] = verify_stage1_vs_stage2_non_forgetting(
                m1, m2, strict=enforce, device=device, seed=seed
            )

    # Neural health Gate 4 on primary checkpoint (fixed non-constant random unit probe)
    primary_m = m2 or m1
    if primary_m is not None:
        report["encoder_neural_health"] = check_encoder_neural_health(
            primary_m, device=device, seed=seed, max_dead_grad_frac=0.05
        )
    if m1 is not None and m2 is not None:
        report["stage1_neural_health"] = check_encoder_neural_health(
            m1, device=device, seed=seed + 1, max_dead_grad_frac=0.05
        )

    del m1, m2, primary_m
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    suite_set = {s.strip().lower() for s in suites}

    if "bench_p6" in suite_set and p6_s2_emb_npz is not None:
        log.info("Running bench_p6 suite...")
        report["bench_p6"] = evaluate_bench_p6_v2(
            data_root,
            s2_emb_npz=p6_s2_emb_npz,
            s1_emb_npz=p6_s1_emb_npz,
            seed=seed,
            run_strm=run_strm,
            run_5fold=run_5fold,
            n_boot=n_boot,
            device=device,
        )
        _atomic_write_json(json_path, report)
        gc.collect()
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "ug1k" in suite_set and ug1k_emb_npz is not None:
        log.info("Running ug1k suite...")
        report["ug1k"] = evaluate_ug1k_v2(
            data_root,
            emb_npz=ug1k_emb_npz,
            seed=seed,
            run_strm=run_strm,
            n_boot=n_boot,
            device=device,
        )
        _atomic_write_json(json_path, report)

    if "mtt" in suite_set and mtt_emb_npz is not None:
        log.info("Running MagnaTagATune probe suite...")
        report["mtt"] = evaluate_mtt_v2(
            data_root, mtt_emb_npz=mtt_emb_npz, device=device, n_boot=n_boot, seed=seed + 35
        )
        _atomic_write_json(json_path, report)

    if "spotify_mpd" in suite_set and (p6_s1_emb_npz is not None or p6_s2_emb_npz is not None):
        log.info("Running Spotify MPD suite (0%-CF vs LB-CF transfer)...")
        report["spotify_mpd"] = evaluate_spotify_mpd_v2(
            data_root,
            s1_emb_npz=p6_s1_emb_npz,
            s2_emb_npz=p6_s2_emb_npz,
            seed=seed + 35,
            n_boot=n_boot,
            device=device,
        )
        _atomic_write_json(json_path, report)

    if "personal" in suite_set and personal_emb_npz is not None:
        log.info("Running personal library.db (mode=ro) suite...")
        report["personal_library"] = evaluate_personal_library_v2(
            data_root, personal_emb_npz=personal_emb_npz, seed=seed
        )
        _atomic_write_json(json_path, report)

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, render_v2_suite_markdown(report))
    report["artifacts"] = {"json": str(json_path), "markdown": str(md_path)}
    return report


__all__ = [
    "ACOUSTIC_NON_FORGETTING_HEADS_V1",
    "ACOUSTIC_NON_FORGETTING_HEADS_V2",
    "MPD_REGIME_LB_CF_TRANSFER",
    "MPD_REGIME_LB_CF_TRANSFER_EXT_POP",
    "MPD_REGIME_PURE_AUDIO_0PCT_CF",
    "build_encoder_views",
    "check_encoder_neural_health",
    "compute_disjoint_bits_per_play",
    "evaluate_bench_p6_v2",
    "evaluate_mtt_v2",
    "evaluate_personal_library_v2",
    "evaluate_spotify_mpd_v2",
    "evaluate_ug1k_v2",
    "extract_catalog_embeddings_torch",
    "load_encoder_checkpoint",
    "render_v2_suite_markdown",
    "run_encoder_v2_eval_suite",
    "verify_stage1_vs_stage2_non_forgetting",
]
