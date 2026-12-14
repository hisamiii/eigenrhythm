#!/usr/bin/env python3
"""#580 Local 0-CU Radeon 8060S Iso-Wall-Time 4-Way Upper-Transformer Ablation on `hybrid_diffv2`.

Evaluates 4 parameter-matched (~22.5M serving params) upper-Transformer ablations on top of `#579`'s
promoted `hybrid_diffv2_drop45` backbone (`2x ConvNeXt1D` early stack + `PureRoPEDiffV2` upper stack):
  1. `hybrid_diffv2_drop45_qknorm` (anchor control: 45% drop + QK-Norm)
  2. `hybrid_diffv2_drop60_qknorm` (60% stratified AudioMAE drop + QK-Norm + 15% unmasked tail)
  3. `hybrid_diffv2_drop45_attnres_qknorm` (45% drop + Block AttnRes across upper stack + QK-Norm)
  4. `hybrid_diffv2_drop45_looped_upper_qknorm` (45% drop + T=2 looped middle upper blocks + QK-Norm)

Supports cleanly separated execution matching AGENTS.md venv boundaries:
  - `--mode train` (`.venv-rocm` GPU): trains all 4 candidates for exact matched `210.0s` GPU wall time
    on Radeon 8060S (`bf16`, AOTriton Flash SDPA, 0 Colab CUs), captures step-0 placebo, exact 4-way
    iso-step snapshots, and final iso-wall-time frozen embeddings, and verifies live GPU grad health.
  - `--mode eval` (`.venv` CPU): strictly reuses `eigenrhythm.encoder_v2.showdown_eval` (all 4 hard gates
    via `run_hard_gates(..., require_all=True)`, disjoint-val `bits_per_play` / `bits_saved_vs_pop`,
    `MTT`, `bench_p6`, `select_showdown_winner` returning `None` if all fail, ONNX FP32 + INT8 parity).
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset

from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE
from eigenrhythm.encoder_v2.backbone import (
    UPPER_ABLATION_CANDIDATES,
    EigenRhythmEncoderV2,
    EncoderV2Config,
    estimate_encoder_v2_step_flops,
)

# Primary-source Radeon 8060S (gfx1151, RDNA 3.5, 40 CUs @ 2900 MHz max sclk) specs:
RADEON_8060S_THEORETICAL_BF16_TFLOPS = 59.392
RADEON_8060S_EMPIRICAL_BF16_TFLOPS = 20.21

DEFAULT_DATA_ROOT = Path("/home/q/Development/Projects/music-discovery/data")
DEFAULT_WAVE2B_INPUTS = Path(
    "/home/q/.local/share/seimei/worktrees/bbae3f2c-eigenrhythm-wave2b/data/wave2b_inputs"
)
DEFAULT_REF_579_RESULTS = Path(
    "/home/q/.local/share/seimei/worktrees/82a2ee48-eigenrhythm-backbone-showdown/data/w3_backbone_showdown/results.json"
)

# Run slowest candidate (`looped_upper`, 12 effective upper layers) first so its step count
# locks `S_iso`, guaranteeing every faster candidate hits `step == S_iso` during its 210s run.
TRAIN_ORDER: tuple[str, ...] = (
    "hybrid_diffv2_drop45_looped_upper_qknorm",
    "hybrid_diffv2_drop45_attnres_qknorm",
    "hybrid_diffv2_drop45_qknorm",
    "hybrid_diffv2_drop60_qknorm",
)
BASELINE_CANDIDATE = "hybrid_diffv2_drop45_qknorm"


def _decode_audio_to_int16(
    src: Path | bytes,
    *,
    target_sr: int = SAMPLE_RATE,
    target_samples: int = CHUNK_SAMPLES,
) -> np.ndarray:
    if isinstance(src, (bytes, bytearray)):
        arr, sr = sf.read(io.BytesIO(src), dtype="float32", always_2d=True)
    else:
        arr, sr = sf.read(str(src), dtype="float32", always_2d=True)
    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        arr = resample_poly(arr, int(target_sr) // g, int(sr) // g, axis=0).astype(np.float32)
    wav = arr.T
    if wav.shape[0] > 2:
        wav = wav[:2]
    elif wav.shape[0] == 2 and np.allclose(wav[0], wav[1], atol=1e-5):
        wav = wav[:1]
    t = wav.shape[1]
    if t >= target_samples:
        wav = wav[:, :target_samples]
    else:
        pad = np.zeros((wav.shape[0], target_samples - t), dtype=np.float32)
        wav = np.concatenate([wav, pad], axis=1)
    wav = np.clip(wav, -1.0, 1.0)
    return np.rint(wav * 32767.0).astype(np.int16)


def _compute_waveform_trajectory_6(audio: torch.Tensor) -> torch.Tensor:
    mono = audio.mean(dim=1) if audio.ndim == 3 else audio
    b, t = mono.shape
    w = max(1, t // 6)
    segs = mono[:, : w * 6].reshape(b, 6, w)
    rms = torch.sqrt(segs.pow(2).mean(dim=-1) + 1e-8)
    return torch.log1p(rms * 10.0)


def _artist_disjoint_split(
    artist_ids: np.ndarray,
    *,
    val_frac: float = 0.15,
    min_val_tracks: int = 256,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(artist_ids)
    uniq_arts = np.unique(artist_ids)
    rng = np.random.default_rng(int(seed))
    perm_arts = rng.permutation(uniq_arts)
    target_val = min(max(int(min_val_tracks), int(round(val_frac * n))), max(1, n // 2))

    art_to_idx: dict[int, list[int]] = {}
    for idx, aid in enumerate(artist_ids.tolist()):
        art_to_idx.setdefault(int(aid), []).append(idx)

    val_idx: list[int] = []
    tr_idx: list[int] = []
    for aid in perm_arts.tolist():
        idxs = art_to_idx[int(aid)]
        if len(val_idx) < target_val:
            val_idx.extend(idxs)
        else:
            tr_idx.extend(idxs)

    tr_arr = np.asarray(sorted(tr_idx), dtype=np.int64)
    va_arr = np.asarray(sorted(val_idx), dtype=np.int64)
    overlap = set(artist_ids[tr_arr].tolist()) & set(artist_ids[va_arr].tolist())
    assert len(overlap) == 0, f"Artist leakage detected between train and val: {len(overlap)}"
    return tr_arr, va_arr


def _live_gpu_grad_health(model: torch.nn.Module, max_dead_grad_frac: float = 0.05) -> dict[str, Any]:
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    unconn: list[str] = []
    tot_e, dead_e = 0, 0
    for name, p in params:
        n_el = int(p.numel())
        tot_e += n_el
        if p.grad is None:
            dead_e += n_el
            unconn.append(name)
        elif not torch.all(torch.isfinite(p.grad)):
            raise RuntimeError(f"Non-finite gradient in '{name}'")
        else:
            dead_e += int((p.grad == 0.0).sum().item())
    unconn_frac = len(unconn) / float(max(len(params), 1))
    dead_e_frac = dead_e / float(max(tot_e, 1))
    worst = max(unconn_frac, dead_e_frac)
    if worst >= max_dead_grad_frac:
        raise RuntimeError(f"Dead grad gate FAILED: worst={worst:.4f} >= {max_dead_grad_frac} (unconn={unconn[:5]})")
    return {
        "passed": True,
        "unconnected_tensor_frac": round(unconn_frac, 5),
        "dead_elem_frac": round(dead_e_frac, 5),
        "n_params_checked": len(params),
    }


def _select_trained_serving_emb(out: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat(
        [
            F.normalize(out["mulan_emb"].float(), dim=-1),
            F.normalize(out["cf_emb"].float(), dim=-1),
            F.normalize(out["clap2_emb"].float(), dim=-1),
        ],
        dim=-1,
    )


class LocalPackRAMDataset(Dataset):
    """RAM-cached `phase7_v12/local_pack` distillation dataset (all 10 teacher targets)."""

    def __init__(
        self,
        indices: np.ndarray,
        audio_cache: list[np.ndarray],
        mulan: np.ndarray,
        clap2_512: np.ndarray,
        mert_330m: np.ndarray,
        stem_active: np.ndarray,
        dynamics: np.ndarray,
        omar_mix: np.ndarray,
        omar_stems: np.ndarray,
        cf_256: np.ndarray,
        cf_svd: np.ndarray,
        svd_mask: np.ndarray,
    ):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.audio_cache = audio_cache
        self.mulan = mulan
        self.clap2_512 = clap2_512
        self.mert_330m = mert_330m
        self.stem_active = stem_active
        self.dynamics = dynamics
        self.omar_mix = omar_mix
        self.omar_stems = omar_stems
        self.cf_256 = cf_256
        self.cf_svd = cf_svd
        self.svd_mask = svd_mask

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        idx = int(self.indices[i])
        q = self.audio_cache[idx]
        wav = torch.from_numpy(q).float() * (1.0 / 32767.0)
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)

        tgt: dict[str, torch.Tensor] = {
            "mulan": torch.from_numpy(np.asarray(self.mulan[idx, 0], dtype=np.float32)),
            "clap2": torch.from_numpy(np.asarray(self.clap2_512[idx], dtype=np.float32)),
            "mert_groups": torch.from_numpy(np.asarray(self.mert_330m[idx, 0], dtype=np.float32)),
            "stem_active": torch.from_numpy(np.asarray(self.stem_active[idx, 0], dtype=np.float32)),
            "dynamics": torch.from_numpy(np.asarray(self.dynamics[idx, 0], dtype=np.float32)),
            "omar_mix": torch.from_numpy(np.asarray(self.omar_mix[idx, 0], dtype=np.float32)),
            "omar_stems": torch.from_numpy(np.asarray(self.omar_stems[idx, 0], dtype=np.float32)),
            "cf": torch.from_numpy(np.asarray(self.cf_256[idx], dtype=np.float32)),
            "cf_svd": torch.from_numpy(np.asarray(self.cf_svd[idx], dtype=np.float32)),
            "svd_mask": torch.tensor(bool(self.svd_mask[idx]), dtype=torch.bool),
        }
        return wav, tgt


def _full_head_distill_loss(
    out: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    audio: torch.Tensor,
) -> torch.Tensor:
    total = torch.zeros((), device=audio.device, dtype=torch.float32)

    t_mulan = F.normalize(targets["mulan"].float(), dim=-1)
    total = total + (1.0 - (out["mulan_emb"].float() * t_mulan).sum(dim=-1)).mean()

    t_clap2 = F.normalize(targets["clap2"].float(), dim=-1)
    total = total + (1.0 - (out["clap2_emb"].float() * t_clap2).sum(dim=-1)).mean()

    cf_t = targets["cf"].float()
    cf_valid = cf_t.norm(dim=-1) > 1e-5
    if torch.any(cf_valid):
        cf_n = F.normalize(cf_t[cf_valid], dim=-1)
        total = total + (1.0 - (out["cf_emb"].float()[cf_valid] * cf_n).sum(dim=-1)).mean()
        if "cf_svd" in out:
            svd_n = F.normalize(targets["cf_svd"].float()[cf_valid], dim=-1)
            total = total + (1.0 - (out["cf_svd"].float()[cf_valid] * svd_n).sum(dim=-1)).mean()

    if "stream_teacher_groups" in out:
        st_grp = out["stream_teacher_groups"].float()
        st_mean = out["stream_teacher"].float()

        om_mix = targets["omar_mix"].float()
        if om_mix.ndim == 4:
            p_mix = F.normalize(st_grp[:, 0], dim=-1)
            t_mix = F.normalize(om_mix, dim=-1)
            total = total + (1.0 - (p_mix * t_mix).sum(dim=-1)).mean()
        elif om_mix.ndim == 3:
            p_mix = F.normalize(st_mean[:, 0], dim=-1)
            t_mix = F.normalize(om_mix, dim=-1)
            total = total + (1.0 - (p_mix * t_mix).sum(dim=-1)).mean()

        om_stems = targets["omar_stems"].float()
        if om_stems.ndim == 5:
            p_st = F.normalize(st_grp[:, 1:5], dim=-1)
            t_st = F.normalize(om_stems, dim=-1)
            total = total + (1.0 - (p_st * t_st).sum(dim=-1)).mean()
        elif om_stems.ndim == 4:
            if om_stems.shape[1] == 4 and om_stems.shape[2] == st_grp.shape[3]:
                p_st = F.normalize(st_grp[:, 1:5].mean(dim=2), dim=-1)
                t_st = F.normalize(om_stems, dim=-1)
            else:
                t_st = F.normalize(om_stems if om_stems.shape[1] == 4 else om_stems.transpose(1, 2), dim=-1)
                p_st = F.normalize(st_mean[:, 1:5], dim=-1)
            total = total + (1.0 - (p_st * t_st).sum(dim=-1)).mean()
        elif om_stems.ndim == 3:
            p_st = F.normalize(st_mean[:, 1:5].mean(dim=2), dim=-1)
            t_st = F.normalize(om_stems, dim=-1)
            total = total + (1.0 - (p_st * t_st).sum(dim=-1)).mean()

    if "mert_teacher_groups" in out:
        t_mert = F.normalize(targets["mert_groups"].float(), dim=-1)
        total = total + (1.0 - (out["mert_teacher_groups"].float() * t_mert).sum(dim=-1)).mean()

    sa_t = targets["stem_active"].float().clamp(0.0, 1.0)
    sa_logits = out["stem_active_logits"].float()
    if sa_t.ndim == 2:
        sa_t = sa_t.unsqueeze(1).expand_as(sa_logits)
    total = total + F.binary_cross_entropy_with_logits(sa_logits, sa_t)

    total = total + F.smooth_l1_loss(out["dynamics_16"].float(), targets["dynamics"].float())
    traj_t = _compute_waveform_trajectory_6(audio.float())
    total = total + F.smooth_l1_loss(out["trajectory"].float(), traj_t)
    return total


def load_local_pack_and_audio_cache(
    data_root: Path,
    *,
    p6_eval_artists: set[int] | None = None,
    max_tracks: int | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    lp_dir = data_root / "phase7_v12/local_pack"
    chunks_dir = data_root / "bench_p6/chunks"
    whitener_path = data_root / "phase7_v12/checkpoints/whiteners_v12.npz"

    manifest = json.loads((lp_dir / "bench_train_manifest.json").read_text())
    if max_tracks is not None:
        manifest = manifest[: int(max_tracks)]
    n = len(manifest)

    artist_ids = np.array([int(r["artist_id"]) for r in manifest], dtype=np.int64)
    if p6_eval_artists:
        overlap = set(artist_ids.tolist()) & set(p6_eval_artists)
        assert len(overlap) == 0, f"Leakage: {len(overlap)} local_pack artists overlap bench_p6 eval!"

    tc = np.load(lp_dir / "bench_teachers_core.npz", allow_pickle=False)
    mulan = np.asarray(tc["mulan"][:n])
    clap2_raw = np.asarray(tc["clap2_l"][:n, 0], dtype=np.float64)
    mert_330m = np.asarray(tc["mert_330m"][:n])
    stem_active = np.asarray(tc["stem_active"][:n])
    dynamics = np.asarray(tc["dynamics"][:n])

    with np.load(whitener_path, allow_pickle=False) as w:
        c_mean = w["clap2_mean"].astype(np.float64)
        c_comp = w["clap2_comp"].astype(np.float64)
        c_inv = w["clap2_inv"].astype(np.float64)
    clap2_512 = ((clap2_raw - c_mean) @ c_comp) * c_inv
    clap2_512 = (clap2_512 / np.maximum(np.linalg.norm(clap2_512, axis=1, keepdims=True), 1e-12)).astype(np.float16)

    omar_mix = np.load(lp_dir / "bench_omar_temporal.npy", mmap_mode="r")[:n]
    omar_stems = np.load(lp_dir / "bench_omar_stems_w.npy", mmap_mode="r")[:n]

    cf_npz = np.load(lp_dir / "stage2_cf_targets.npz", allow_pickle=False)
    cf_256 = np.asarray(cf_npz["svd_256"][:n], dtype=np.float32)
    cf_svd = np.asarray(cf_npz["svd_64"][:n], dtype=np.float32)
    svd_mask = np.asarray(cf_npz["svd_mask"][:n], dtype=bool)

    chunk_paths = [chunks_dir / r["chunks"][0] for r in manifest]
    t0 = time.perf_counter()
    n_workers = min(16, max(4, (os.cpu_count() or 8) // 2))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        audio_cache = list(pool.map(_decode_audio_to_int16, chunk_paths))
    decode_s = time.perf_counter() - t0
    ram_gb = sum(a.nbytes for a in audio_cache) / 1e9

    tr_idx, va_idx = _artist_disjoint_split(artist_ids, val_frac=0.15, min_val_tracks=min(256, n // 4), seed=seed)
    tr_ds = LocalPackRAMDataset(
        tr_idx, audio_cache, mulan, clap2_512, mert_330m, stem_active, dynamics,
        omar_mix, omar_stems, cf_256, cf_svd, svd_mask,
    )
    va_ds = LocalPackRAMDataset(
        va_idx, audio_cache, mulan, clap2_512, mert_330m, stem_active, dynamics,
        omar_mix, omar_stems, cf_256, cf_svd, svd_mask,
    )
    return {
        "train_ds": tr_ds,
        "val_ds": va_ds,
        "n_total": n,
        "n_train": len(tr_idx),
        "n_val": len(va_idx),
        "n_train_artists": len(set(artist_ids[tr_idx].tolist())),
        "n_val_artists": len(set(artist_ids[va_idx].tolist())),
        "decode_s": round(decode_s, 2),
        "audio_ram_gb": round(ram_gb, 3),
    }


def load_downstream_labels(wave2b_inputs_dir: Path, *, dry_run: bool = False) -> dict[str, Any]:
    labels_path = wave2b_inputs_dir / "a07_labels.npz"
    with np.load(labels_path, allow_pickle=False) as ld:
        mtt_keys = [str(k) for k in ld["mtt_keys"].tolist()]
        mtt_train_mask = ld["mtt_train_mask"].astype(bool)
        mtt_labels = ld["mtt_labels"].astype(np.float32)
        p6_keys = [str(k) for k in ld["p6_keys"].tolist()]
        p6_train_mask = ld["p6_train_mask"].astype(bool)
        p6_user_labels = ld["p6_user_labels"].astype(bool)
        p6_artist_id = ld["p6_artist_id"].astype(np.int64)

    if dry_run:
        m_tr = np.flatnonzero(mtt_train_mask)[:24]
        m_ev = np.flatnonzero(~mtt_train_mask)[:16]
        m_sel = np.concatenate([m_tr, m_ev])
        mtt_keys = [mtt_keys[i] for i in m_sel]
        mtt_train_mask = mtt_train_mask[m_sel]
        mtt_labels = mtt_labels[m_sel]

        p_tr = np.flatnonzero(p6_train_mask)[:40]
        p_ev = np.flatnonzero(~p6_train_mask)[:40]
        p_sel = np.concatenate([p_tr, p_ev])
        p6_keys = [p6_keys[i] for i in p_sel]
        p6_train_mask = p6_train_mask[p_sel]
        p6_user_labels = p6_user_labels[:, p_sel]
        p6_artist_id = p6_artist_id[p_sel]

    return {
        "mtt_keys": mtt_keys,
        "mtt_train_mask": mtt_train_mask,
        "mtt_labels": mtt_labels,
        "p6_keys": p6_keys,
        "p6_train_mask": p6_train_mask,
        "p6_user_labels": p6_user_labels,
        "p6_artist_id": p6_artist_id,
        "p6_eval_artists": set(p6_artist_id[~p6_train_mask].tolist()),
    }


def load_downstream_audio_caches(wave2b_inputs_dir: Path, *, dry_run: bool = False) -> dict[str, Any]:
    ds = load_downstream_labels(wave2b_inputs_dir, dry_run=dry_run)

    def _load_tar_bytes(tar_path: Path, wanted_stems: set[str]) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        with tarfile.open(tar_path, "r") as tf:
            for mem in tf.getmembers():
                if not mem.isfile():
                    continue
                stem = Path(mem.name).stem
                base = stem.rsplit("_", 1)[0] if "_" in stem else stem
                if stem in wanted_stems or base in wanted_stems:
                    f = tf.extractfile(mem)
                    if f is not None:
                        out[stem] = f.read()
        return out

    n_workers = min(16, max(4, (os.cpu_count() or 8) // 2))
    t0 = time.perf_counter()

    mtt_raw = _load_tar_bytes(wave2b_inputs_dir / "a07_mtt_audio.tar", set(ds["mtt_keys"]))
    mtt_bytes_list = [mtt_raw[k] for k in ds["mtt_keys"]]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        mtt_audio = list(pool.map(_decode_audio_to_int16, mtt_bytes_list))

    p6_raw = _load_tar_bytes(wave2b_inputs_dir / "a07_p6_audio.tar", set(ds["p6_keys"]))
    p6_bytes_list = [p6_raw[f"{k}_0"] if f"{k}_0" in p6_raw else p6_raw[k] for k in ds["p6_keys"]]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        p6_audio = list(pool.map(_decode_audio_to_int16, p6_bytes_list))

    ds["mtt_audio"] = mtt_audio
    ds["p6_audio"] = p6_audio
    ds["decode_s"] = round(time.perf_counter() - t0, 2)
    ds["ram_gb"] = round((sum(a.nbytes for a in mtt_audio) + sum(a.nbytes for a in p6_audio)) / 1e9, 3)
    return ds


@torch.no_grad()
def extract_val_predictions(
    model: EigenRhythmEncoderV2,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    was_training = model.training
    model.eval()
    preds_m, tgts_m = [], []
    preds_c, tgts_c = [], []
    preds_l, tgts_l = [], []
    val_embs = []
    use_amp = device.type == "cuda"

    for wav, tgt in val_loader:
        wav = wav.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(wav, return_teacher=False)
        preds_m.append(out["mulan_emb"].float().cpu().numpy())
        tgts_m.append(tgt["mulan"].float().numpy())
        preds_l.append(out["clap2_emb"].float().cpu().numpy())
        tgts_l.append(tgt["clap2"].float().numpy())
        cf_t = tgt["cf"].float().numpy()
        cf_valid = np.linalg.norm(cf_t, axis=1) > 1e-5
        if np.any(cf_valid):
            preds_c.append(out["cf_emb"].float().cpu().numpy()[cf_valid])
            tgts_c.append(cf_t[cf_valid])
        val_embs.append(_select_trained_serving_emb(out).cpu().numpy())

    if was_training:
        model.train()

    return {
        "pred_mulan": np.concatenate(preds_m, axis=0).astype(np.float32),
        "tgt_mulan": np.concatenate(tgts_m, axis=0).astype(np.float32),
        "pred_clap2": np.concatenate(preds_l, axis=0).astype(np.float32),
        "tgt_clap2": np.concatenate(tgts_l, axis=0).astype(np.float32),
        "pred_cf": np.concatenate(preds_c, axis=0).astype(np.float32) if preds_c else np.zeros((0, 256), dtype=np.float32),
        "tgt_cf": np.concatenate(tgts_c, axis=0).astype(np.float32) if tgts_c else np.zeros((0, 256), dtype=np.float32),
        "val_emb": np.concatenate(val_embs, axis=0).astype(np.float32),
    }


@torch.no_grad()
def extract_frozen_embeddings(
    model: EigenRhythmEncoderV2,
    audio_cache: list[np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 32,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    embs: list[np.ndarray] = []
    n = len(audio_cache)
    for start in range(0, n, batch_size):
        batch_np = []
        for q in audio_cache[start : start + batch_size]:
            w = q.astype(np.float32) * (1.0 / 32767.0)
            if w.shape[0] == 1:
                w = np.repeat(w, 2, axis=0)
            batch_np.append(w)
        x = torch.from_numpy(np.stack(batch_np, axis=0)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(x, return_teacher=False)
        embs.append(_select_trained_serving_emb(out).cpu().numpy())
    if was_training:
        model.train()
    return np.concatenate(embs, axis=0).astype(np.float32)


def _cosine_lr(progress: float, lr_max: float, lr_min: float, warmup_frac: float = 0.05) -> float:
    p = max(0.0, min(1.0, float(progress)))
    if p < warmup_frac:
        return lr_max * max(0.05, p / max(warmup_frac, 1e-6))
    cos_p = (p - warmup_frac) / max(1.0 - warmup_frac, 1e-6)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * cos_p))


def _quick_cos(p: np.ndarray, t: np.ndarray) -> float:
    pn = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    tn = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return float(np.mean(np.sum(pn * tn, axis=1)))


def _make_candidate_config(candidate_name: str, *, dry_run: bool) -> EncoderV2Config:
    cfg = EncoderV2Config.upper_ablation_preset(candidate_name, with_teacher_heads=True)
    if dry_run:
        cfg.d_model = 96
        cfg.n_heads = 4
        cfg.n_kv_heads = 4
        cfg.ffn_dim = 128
        cfg.early_ffn_dim = 128
        cfg.n_early_layers = 1
        cfg.stem_c2d = 12
        cfg.stem_c_aux = 32
        cfg.dropout = 0.0
        if cfg.loop_upper_repeats > 1:
            cfg.n_layers = 4
            cfg.loop_upper_entry = 1
            cfg.loop_upper_exit = 1
        else:
            cfg.n_layers = 4
            cfg.attnres_block_size = 2
    return cfg


def train_candidate_phase(
    candidate_name: str,
    pack: dict[str, Any],
    downstream: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    *,
    wall_budget_s: float,
    iso_step_target: int | None,
    batch_size: int,
    lr_max: float,
    lr_min: float,
    tail_frac: float,
    seed: int,
    dry_run: bool,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    cfg = _make_candidate_config(candidate_name, dry_run=dry_run)
    model = EigenRhythmEncoderV2(cfg).to(device)
    param_counts = model.count_parameters()
    base_drop_ratio = float(cfg.token_drop_ratio)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        pack["train_ds"],
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=gen,
    )
    val_loader = DataLoader(
        pack["val_ds"],
        batch_size=min(32, max(1, len(pack["val_ds"]))),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    placebo_val = extract_val_predictions(model, val_loader, device)
    placebo_mtt_emb = extract_frozen_embeddings(model, downstream["mtt_audio"], device)
    placebo_p6_emb = extract_frozen_embeddings(model, downstream["p6_audio"], device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.05)
    use_amp = device.type == "cuda"
    train_iter = iter(train_loader)

    def _next_batch():
        nonlocal train_iter
        try:
            return next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            return next(train_iter)

    # Warm up both dropped and full-sequence kernels before restoring untouched seed weights
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.train()
    model.set_token_drop_ratio(base_drop_ratio)
    w0, t0_b = _next_batch()
    w0 = w0.to(device, non_blocking=True)
    t0_dev = {k: v.to(device, non_blocking=True) for k, v in t0_b.items()}
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out0 = model(w0, return_teacher=True)
        loss0 = _full_head_distill_loss(out0, t0_dev, w0)
    loss0.backward()
    opt.zero_grad(set_to_none=True)
    if base_drop_ratio > 0.0:
        model.set_token_drop_ratio(0.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out0b = model(w0, return_teacher=True)
            loss0b = _full_head_distill_loss(out0b, t0_dev, w0)
        loss0b.backward()
        opt.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    model.load_state_dict(init_state)
    del init_state
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.05)
    gen.manual_seed(seed)
    train_iter = iter(train_loader)

    model.train()
    elapsed_train_s = 0.0
    step = 0
    step_times_drop: list[float] = []
    step_times_full: list[float] = []
    total_flops_est = 0.0
    dropped_phase_health: dict[str, Any] | None = None
    iso_step_meta: dict[str, Any] | None = None
    iso_arrays: dict[str, np.ndarray] = {}
    tail_switch_step: int | None = None
    last_loss = float("nan")

    tail_start_s = wall_budget_s * (1.0 - float(tail_frac))
    min_steps = 4 if dry_run else 10
    max_steps = 8 if dry_run else 100_000

    print(
        f"[{candidate_name}] start: serving={param_counts['serving']/1e6:.2f}M "
        f"total={param_counts['total']/1e6:.2f}M eff_upper={cfg.n_effective_upper_layers} "
        f"budget={wall_budget_s:.1f}s drop={base_drop_ratio:.2f} "
        f"attnres={cfg.use_block_attnres} loop_T={cfg.loop_upper_repeats}",
        flush=True,
    )

    while step < max_steps:
        if step >= min_steps and elapsed_train_s >= wall_budget_s:
            break

        in_tail = (elapsed_train_s >= tail_start_s) or (dry_run and step >= max_steps - 2)
        active_drop = 0.0 if in_tail else base_drop_ratio
        if base_drop_ratio > 0.0 and in_tail and tail_switch_step is None:
            tail_switch_step = step
            print(
                f"[{candidate_name}] entering final {tail_frac*100:.0f}% unmasked parity tail "
                f"at step={step} (elapsed={elapsed_train_s:.1f}s)",
                flush=True,
            )
        model.set_token_drop_ratio(active_drop)

        progress = (step / float(max_steps)) if dry_run else (elapsed_train_s / max(wall_budget_s, 1e-6))
        lr_cur = _cosine_lr(progress, lr_max=lr_max, lr_min=lr_min, warmup_frac=0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        wav, tgt = _next_batch()
        wav = wav.to(device, non_blocking=True)
        tgt_dev = {k: v.to(device, non_blocking=True) for k, v in tgt.items()}

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_step0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(wav, return_teacher=True)
            loss = _full_head_distill_loss(out, tgt_dev, wav)
        if not torch.isfinite(loss):
            raise RuntimeError(f"[{candidate_name}] non-finite loss at step {step}: {loss.item()}")
        loss.backward()

        if base_drop_ratio > 0.0 and active_drop > 0.0 and dropped_phase_health is None and step == (2 if dry_run else 50):
            dropped_phase_health = _live_gpu_grad_health(model, max_dead_grad_frac=0.05)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t_step0
        elapsed_train_s += dt
        step += 1
        last_loss = float(loss.detach().cpu().item())

        if active_drop > 0.0:
            step_times_drop.append(dt)
        else:
            step_times_full.append(dt)
        total_flops_est += estimate_encoder_v2_step_flops(cfg, batch_size, seq_len=240, active_drop_ratio=active_drop)

        if step % (2 if dry_run else 100) == 0:
            print(
                f"  [{candidate_name}] step={step:4d} elapsed={elapsed_train_s:6.1f}s "
                f"loss={last_loss:.4f} lr={lr_cur:.2e} drop={active_drop:.2f} dt={dt*1000:.1f}ms",
                flush=True,
            )

        if iso_step_target is not None and step == int(iso_step_target) and iso_step_meta is None:
            print(
                f"  [{candidate_name}] capturing iso-step snapshot at step={step} "
                f"(elapsed={elapsed_train_s:.1f}s, in_tail={in_tail})",
                flush=True,
            )
            iso_val = extract_val_predictions(model, val_loader, device)
            iso_mtt_emb = extract_frozen_embeddings(model, downstream["mtt_audio"], device)
            iso_p6_emb = extract_frozen_embeddings(model, downstream["p6_audio"], device)
            iso_step_meta = {
                "step": step,
                "elapsed_s": round(elapsed_train_s, 2),
                "in_unmasked_tail": bool(in_tail),
            }
            iso_arrays = {
                "iso_pred_mulan": iso_val["pred_mulan"],
                "iso_pred_clap2": iso_val["pred_clap2"],
                "iso_pred_cf": iso_val["pred_cf"],
                "iso_mtt_emb": iso_mtt_emb,
                "iso_p6_emb": iso_p6_emb,
            }

    # Final live GPU gradient health check (unmasked full sequence, 0 ignored params)
    model.train()
    model.set_token_drop_ratio(0.0)
    wav_h, tgt_h = _next_batch()
    wav_h = wav_h.to(device, non_blocking=True)
    tgt_h_dev = {k: v.to(device, non_blocking=True) for k, v in tgt_h.items()}
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out_h = model(wav_h, return_teacher=True)
        loss_h = _full_head_distill_loss(out_h, tgt_h_dev, wav_h)
    loss_h.backward()
    final_gpu_health = _live_gpu_grad_health(model, max_dead_grad_frac=0.05)

    final_val = extract_val_predictions(model, val_loader, device)
    final_mtt_emb = extract_frozen_embeddings(model, downstream["mtt_audio"], device)
    final_p6_emb = extract_frozen_embeddings(model, downstream["p6_audio"], device)

    ckpt_path = out_dir / f"ckpt_{candidate_name}.pt"
    torch.save(
        {"candidate_name": candidate_name, "cfg": cfg.to_dict(), "state_dict": model.cpu().state_dict()},
        ckpt_path,
    )
    art_path = out_dir / f"artifacts_{candidate_name}.npz"
    np.savez_compressed(
        art_path,
        placebo_pred_mulan=placebo_val["pred_mulan"],
        placebo_pred_clap2=placebo_val["pred_clap2"],
        placebo_pred_cf=placebo_val["pred_cf"],
        placebo_mtt_emb=placebo_mtt_emb,
        placebo_p6_emb=placebo_p6_emb,
        final_pred_mulan=final_val["pred_mulan"],
        final_tgt_mulan=final_val["tgt_mulan"],
        final_pred_clap2=final_val["pred_clap2"],
        final_tgt_clap2=final_val["tgt_clap2"],
        final_pred_cf=final_val["pred_cf"],
        final_tgt_cf=final_val["tgt_cf"],
        final_val_emb=final_val["val_emb"],
        final_mtt_emb=final_mtt_emb,
        final_p6_emb=final_p6_emb,
        **iso_arrays,
    )

    all_times = step_times_drop + step_times_full
    mean_ms = 1000.0 * elapsed_train_s / float(max(step, 1))
    median_ms = 1000.0 * float(np.median(all_times)) if all_times else mean_ms
    drop_ms = 1000.0 * float(np.median(step_times_drop)) if step_times_drop else None
    full_ms = 1000.0 * float(np.median(step_times_full)) if step_times_full else None
    tracks_per_sec = float(step * batch_size) / max(elapsed_train_s, 1e-6)
    achieved_tflops = (total_flops_est / max(elapsed_train_s, 1e-6)) / 1e12
    mfu_theo = 100.0 * achieved_tflops / RADEON_8060S_THEORETICAL_BF16_TFLOPS
    mfu_emp = 100.0 * achieved_tflops / RADEON_8060S_EMPIRICAL_BF16_TFLOPS
    peak_vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0

    q_m = _quick_cos(final_val["pred_mulan"], final_val["tgt_mulan"])
    q_l = _quick_cos(final_val["pred_clap2"], final_val["tgt_clap2"])
    q_c = _quick_cos(final_val["pred_cf"], final_val["tgt_cf"]) if len(final_val["pred_cf"]) > 0 else 0.0
    print(
        f"[{candidate_name}] TRAIN DONE: steps={step} ({tracks_per_sec:.1f} trk/s, {mean_ms:.1f} ms/step, "
        f"MFU={mfu_theo:.1f}% peak / {mfu_emp:.1f}% emp) | "
        f"quick_val_cos: mulan={q_m:.4f} clap2={q_l:.4f} cf={q_c:.4f} macro={(q_m+q_l+q_c)/3:.4f}",
        flush=True,
    )

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "candidate_name": candidate_name,
        "backbone_type": cfg.backbone_type,
        "config": cfg.to_dict(),
        "effective_upper_layers": cfg.n_effective_upper_layers,
        "total_backbone_layers": cfg.total_backbone_layers,
        "params": param_counts,
        "training": {
            "steps_completed": step,
            "tracks_seen": step * batch_size,
            "train_wall_s": round(elapsed_train_s, 2),
            "ms_per_step_mean": round(mean_ms, 2),
            "ms_per_step_median": round(median_ms, 2),
            "ms_per_step_drop_median": round(drop_ms, 2) if drop_ms is not None else None,
            "ms_per_step_full_median": round(full_ms, 2) if full_ms is not None else None,
            "tracks_per_sec": round(tracks_per_sec, 2),
            "achieved_tflops": round(achieved_tflops, 3),
            "mfu_pct_theoretical_59p4tf": round(mfu_theo, 2),
            "mfu_pct_empirical_20p2tf": round(mfu_emp, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "tail_switch_step": tail_switch_step,
            "n_drop_steps": len(step_times_drop),
            "n_full_steps": len(step_times_full),
            "final_train_loss": round(last_loss, 5),
        },
        "iso_step_meta": iso_step_meta,
        "gpu_grad_health": {
            "dropped_phase": dropped_phase_health,
            "final_unmasked": final_gpu_health,
        },
    }


def run_train_mode(args: argparse.Namespace) -> Path:
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"=== #580 Upper-Transformer Ablation TRAIN | device={device} ({gpu_name}) | "
        f"bf16={torch.cuda.is_bf16_supported() if device.type == 'cuda' else False} | "
        f"budget={args.wall_budget_s}s/cand | dry_run={args.dry_run} ===",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    downstream = load_downstream_audio_caches(args.wave2b_inputs, dry_run=args.dry_run)
    print(
        f"Loaded downstream caches in {downstream['decode_s']}s ({downstream['ram_gb']} GB RAM): "
        f"MTT={len(downstream['mtt_keys'])} clips, p6={len(downstream['p6_keys'])} clips "
        f"({len(downstream['p6_eval_artists'])} held-out eval artists)",
        flush=True,
    )

    pack = load_local_pack_and_audio_cache(
        args.data_root,
        p6_eval_artists=downstream["p6_eval_artists"],
        max_tracks=96 if args.dry_run else None,
        seed=args.seed,
    )
    print(
        f"Loaded local_pack in {pack['decode_s']}s ({pack['audio_ram_gb']} GB RAM): "
        f"train={pack['n_train']} ({pack['n_train_artists']} artists) / "
        f"val={pack['n_val']} ({pack['n_val_artists']} artists), 0 overlap with p6 eval",
        flush=True,
    )

    train_candidates: dict[str, Any] = {}
    iso_step_target: int | None = None
    t_all0 = time.perf_counter()

    for idx, cname in enumerate(TRAIN_ORDER):
        res = train_candidate_phase(
            cname,
            pack,
            downstream,
            device,
            args.out_dir,
            wall_budget_s=10.0 if args.dry_run else float(args.wall_budget_s),
            iso_step_target=iso_step_target,
            batch_size=8 if args.dry_run else int(args.batch_size),
            lr_max=float(args.lr_max),
            lr_min=float(args.lr_min),
            tail_frac=float(args.tail_frac),
            seed=int(args.seed),
            dry_run=bool(args.dry_run),
        )
        train_candidates[cname] = res
        if idx == 0:
            iso_step_target = int(res["training"]["steps_completed"])
            res["iso_step_meta"] = {
                "step": iso_step_target,
                "elapsed_s": res["training"]["train_wall_s"],
                "in_unmasked_tail": True,
                "same_as_final": True,
            }
            print(f"Locked 4-way iso-step reference S_iso = {iso_step_target} steps (from {cname})", flush=True)

    # Store candidates in canonical UPPER_ABLATION_CANDIDATES order
    ordered_candidates = {k: train_candidates[k] for k in UPPER_ABLATION_CANDIDATES}

    meta = {
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "rocm_aotriton_experimental": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
            "theoretical_bf16_tflops": RADEON_8060S_THEORETICAL_BF16_TFLOPS,
            "empirical_bf16_tflops": RADEON_8060S_EMPIRICAL_BF16_TFLOPS,
            "colab_cu_spent": 0.0,
        },
        "protocol": {
            "wall_budget_s": 10.0 if args.dry_run else float(args.wall_budget_s),
            "iso_step_target": iso_step_target,
            "iso_step_anchor_candidate": TRAIN_ORDER[0],
            "baseline_candidate": BASELINE_CANDIDATE,
            "train_order": list(TRAIN_ORDER),
            "batch_size": 8 if args.dry_run else int(args.batch_size),
            "lr_max": float(args.lr_max),
            "lr_min": float(args.lr_min),
            "tail_unmasked_frac": float(args.tail_frac),
            "seed": int(args.seed),
            "dry_run": bool(args.dry_run),
            "train_tracks": pack["n_train"],
            "val_tracks": pack["n_val"],
            "train_artists": pack["n_train_artists"],
            "val_artists": pack["n_val_artists"],
            "mtt_clips": len(downstream["mtt_keys"]),
            "p6_clips": len(downstream["p6_keys"]),
            "total_train_phase_wall_s": round(time.perf_counter() - t_all0, 2),
        },
        "candidates": ordered_candidates,
    }
    meta_path = args.out_dir / "train_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Saved train phase metadata to {meta_path}", flush=True)
    return meta_path


def select_showdown_winner(
    results: dict[str, dict[str, Any]],
    *,
    baseline_key: str = BASELINE_CANDIDATE,
) -> dict[str, Any]:
    """Rank candidates passing all 4 hard gates on held-out metrics; returns `winner=None` if all fail."""
    if baseline_key not in results:
        baseline_key = next(iter(results))
    base = results[baseline_key]
    base_val = float(base["iso_wall_time"]["val_cos_macro"])
    base_mtt = float(base["iso_wall_time"]["mtt"]["mtt_roc_auc"])
    base_p6 = float(base["iso_wall_time"]["bench_p6"]["p6_ndcg20"])
    base_bpp = float(base["iso_wall_time"]["bench_p6"]["bits_per_play"])
    base_tps = float(base["training"]["tracks_per_sec"])
    base_ms = float(base["training"].get("ms_per_step_mean", 1000.0 / max(base_tps, 1e-6)))
    base_serving = float(base.get("params", {}).get("serving", 1.0))

    ranking: list[dict[str, Any]] = []
    for cname, r in results.items():
        all_gates_pass = bool(
            r["hard_gates"]["unified_all_four"]["passed"]
            and r["iso_wall_time"]["mtt"]["gate1_zero_leakage"]["passed"]
            and r["iso_wall_time"]["mtt"]["gate3_beats_placebo_and_null"]["passed"]
            and r["iso_wall_time"]["bench_p6"]["gate1_tracks_zero_leakage"]["passed"]
            and r["iso_wall_time"]["bench_p6"]["gate1_users_zero_leakage"]["passed"]
            and r["iso_wall_time"]["bench_p6"]["gate2_depth_variance_flat"]["passed"]
            and r["iso_wall_time"]["bench_p6"]["gate3_beats_placebo_and_null"]["passed"]
        )
        iw = r["iso_wall_time"]
        val_c = float(iw["val_cos_macro"])
        mtt_a = float(iw["mtt"]["mtt_roc_auc"])
        p6_n = float(iw["bench_p6"]["p6_ndcg20"])
        bpp = float(iw["bench_p6"]["bits_per_play"])
        tps = float(r["training"]["tracks_per_sec"])
        ms = float(r["training"].get("ms_per_step_mean", 1000.0 / max(tps, 1e-6)))
        serving = float(r.get("params", {}).get("serving", base_serving))
        composite = (val_c - base_val) + (mtt_a - base_mtt) + (p6_n - base_p6) + 0.1 * (base_bpp - bpp)
        ranking.append({
            "candidate_name": cname,
            "all_gates_passed": all_gates_pass,
            "val_cos_delta": round(val_c - base_val, 5),
            "mtt_auc_delta": round(mtt_a - base_mtt, 5),
            "p6_ndcg20_delta": round(p6_n - base_p6, 5),
            "bits_per_play_delta": round(bpp - base_bpp, 5),
            "param_ratio": round(serving / max(base_serving, 1.0), 4),
            "wall_ratio": round(ms / max(base_ms, 1e-6), 4),
            "speedup_vs_baseline": round(tps / max(base_tps, 1e-6), 3),
            "composite_delta": round(composite, 5),
        })

    passing = [row for row in ranking if row["all_gates_passed"]]
    passing.sort(key=lambda r: (r["composite_delta"], r["val_cos_delta"], r["speedup_vs_baseline"]), reverse=True)
    winner: str | None = passing[0]["candidate_name"] if passing else None

    verdicts: dict[str, str] = {}
    for row in ranking:
        cname = row["candidate_name"]
        if not row["all_gates_passed"]:
            verdicts[cname] = "KILL (hard gate fail)"
        elif cname == winner:
            verdicts[cname] = "PROMOTE"
        else:
            verdicts[cname] = "KILL"

    return {"baseline": baseline_key, "winner": winner, "verdicts": verdicts, "ranking": ranking}


def _populate_cpu_grads_for_gate4(ckpt_path: Path, seed: int) -> EigenRhythmEncoderV2:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = EncoderV2Config(**{**ckpt["cfg"], "mrl_dims": tuple(ckpt["cfg"]["mrl_dims"])})
    model = EigenRhythmEncoderV2(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.train()
    model.set_token_drop_ratio(0.0)

    gen = torch.Generator().manual_seed(seed + 999)
    n_frames = 240  # 2.5s synthetic feature frame count (240 -> 40 tokens, fast on CPU)
    feats = torch.randn(2, int(model.frontend.out_channels), n_frames, generator=gen)
    aux = torch.randn(2, n_frames, 4, generator=gen)
    out = model.forward_features(feats, aux, return_teacher=True)
    loss = sum(v.float().pow(2).mean() for v in out.values())
    loss.backward()
    return model


def _load_ref_579_baseline(ref_path: Path) -> dict[str, Any] | None:
    if not ref_path.is_file():
        return None
    raw = json.loads(ref_path.read_text())
    cand = raw.get("candidates", {}).get("hybrid_diffv2_drop45")
    if cand is None:
        return None
    return {
        "source_path": str(ref_path),
        "use_qk_norm_in_579": bool(cand.get("config", {}).get("use_qk_norm", False)),
        "wall_budget_s": raw.get("protocol", {}).get("wall_budget_s"),
        "serving_params": cand.get("params", {}).get("serving"),
        "steps_completed": cand.get("training", {}).get("steps_completed"),
        "tracks_per_sec": cand.get("training", {}).get("tracks_per_sec"),
        "ms_per_step_mean": cand.get("training", {}).get("ms_per_step_mean"),
        "final_iso_wall": {
            "val_cos_macro": cand["iso_wall_time"]["val_cos_macro"],
            "val_cos_by_head": cand["iso_wall_time"]["val_cos_by_head"],
            "mtt_roc_auc": cand["iso_wall_time"]["mtt"]["mtt_roc_auc"],
            "p6_ndcg20": cand["iso_wall_time"]["bench_p6"]["p6_ndcg20"],
            "p6_ndcg20_eval_users": cand["iso_wall_time"]["bench_p6"]["p6_ndcg20_eval_users"],
            "bits_per_play": cand["iso_wall_time"]["bench_p6"]["bits_per_play"],
            "bits_saved_vs_pop": cand["iso_wall_time"]["bench_p6"]["bits_saved_vs_pop"],
        },
        "iso_step_632_ref": cand.get("iso_step_ref"),
    }


def run_eval_mode(args: argparse.Namespace) -> Path:
    from eigenrhythm.bench.eval_harness import HardGateViolation
    from eigenrhythm.encoder_v2.showdown_eval import (
        _score_p6_pure_audio_users,
        apply_whitener,
        compute_empirical_val_cosine_and_null,
        evaluate_mtt_frozen_probe,
        evaluate_p6_pure_audio_and_bits,
        export_and_verify_encoder_v2_onnx,
        fit_shrinkage_zca_whitener,
        verify_all_four_hard_gates,
    )

    meta = json.loads((args.out_dir / "train_meta.json").read_text())
    proto = meta["protocol"]
    seed = int(proto["seed"])
    dry_run = bool(proto["dry_run"])
    downstream = load_downstream_labels(args.wave2b_inputs, dry_run=dry_run)

    print(f"=== #580 Upper-Transformer Ablation EVAL (frozen eval_harness.py, dry_run={dry_run}) ===", flush=True)
    eval_results: dict[str, dict[str, Any]] = {}

    base_tinfo = meta["candidates"][BASELINE_CANDIDATE]
    base_serving = float(base_tinfo["params"]["serving"])
    base_ms_mean = float(base_tinfo["training"]["ms_per_step_mean"])

    for cname in UPPER_ABLATION_CANDIDATES:
        tinfo = meta["candidates"][cname]
        art = np.load(args.out_dir / f"artifacts_{cname}.npz", allow_pickle=False)

        def _val_cos_bundle(prefix: str) -> dict[str, Any]:
            pm = art[f"{prefix}_pred_mulan"]
            tm = art["final_tgt_mulan"]
            pl = art[f"{prefix}_pred_clap2"]
            tl = art["final_tgt_clap2"]
            pc = art[f"{prefix}_pred_cf"]
            tc = art["final_tgt_cf"]
            cm, nm = compute_empirical_val_cosine_and_null(pm, tm, seed=seed + 1)
            cl, nl = compute_empirical_val_cosine_and_null(pl, tl, seed=seed + 2)
            by_h = {"mulan": round(cm, 5), "clap2": round(cl, 5)}
            nulls = [nm, nl]
            if len(pc) > 0:
                cc, nc = compute_empirical_val_cosine_and_null(pc, tc, seed=seed + 3)
                by_h["cf"] = round(cc, 5)
                nulls.append(nc)
            return {
                "val_cos_macro": round(float(np.mean(list(by_h.values()))), 5),
                "val_cos_by_head": by_h,
                "val_null_cos": round(float(np.mean(nulls)), 5),
            }

        placebo_val = _val_cos_bundle("placebo")
        final_val = _val_cos_bundle("final")

        mtt_res = evaluate_mtt_frozen_probe(
            art["final_mtt_emb"],
            downstream["mtt_train_mask"],
            downstream["mtt_labels"],
            placebo_emb=art["placebo_mtt_emb"],
            seed=seed + 70,
            raise_on_gate3_fail=False,
        )
        p6_res = evaluate_p6_pure_audio_and_bits(
            art["final_p6_emb"],
            downstream["p6_train_mask"],
            downstream["p6_user_labels"],
            downstream["p6_artist_id"],
            placebo_emb=art["placebo_p6_emb"],
            seed=seed + 71,
            raise_on_gate3_fail=False,
        )

        p6_tr = downstream["p6_train_mask"]
        p6_ev = ~p6_tr
        p6_w = fit_shrinkage_zca_whitener(art["final_p6_emb"][p6_tr])
        p6_z = apply_whitener(art["final_p6_emb"], p6_w)
        p6_sc_ev, p6_vu = _score_p6_pure_audio_users(p6_z, p6_tr, downstream["p6_user_labels"])
        p6_act = p6_vu & (downstream["p6_user_labels"][:, p6_ev].sum(axis=1) > 0)

        cpu_grad_model = _populate_cpu_grads_for_gate4(args.out_dir / f"ckpt_{cname}.pt", seed=seed)
        try:
            unified_gates = verify_all_four_hard_gates(
                val_emb=art["final_val_emb"],
                val_targets=art["final_tgt_mulan"],
                val_cos=final_val["val_cos_macro"],
                val_placebo_cos=placebo_val["val_cos_macro"],
                val_null_cos=final_val["val_null_cos"],
                p6_scores_for_depth=p6_sc_ev[p6_act],
                p6_eval_artist_ids=downstream["p6_artist_id"][p6_ev],
                model_with_grads=cpu_grad_model,
                seed=seed + 80,
            )
        except HardGateViolation as exc:
            unified_gates = {"passed": False, "error": str(exc)}
        del cpu_grad_model

        # Iso-step reference metrics (exact same seed+70 / seed+71 split as final iso-wall!)
        iso_meta = tinfo.get("iso_step_meta")
        iso_ref: dict[str, Any] | None = None
        if iso_meta is not None:
            if iso_meta.get("same_as_final"):
                iso_ref = {
                    "step": iso_meta["step"],
                    "elapsed_s": iso_meta["elapsed_s"],
                    "in_unmasked_tail": True,
                    "val_cos_macro": final_val["val_cos_macro"],
                    "val_cos_by_head": final_val["val_cos_by_head"],
                    "mtt_roc_auc": mtt_res["mtt_roc_auc"],
                    "p6_ndcg20": p6_res["p6_ndcg20"],
                    "p6_ndcg20_eval_users": p6_res["p6_ndcg20_eval_users"],
                    "bits_per_play": p6_res["bits_per_play"],
                    "bits_saved_vs_pop": p6_res["bits_saved_vs_pop"],
                }
            elif "iso_mtt_emb" in art.files:
                iso_val = _val_cos_bundle("iso")
                iso_mtt = evaluate_mtt_frozen_probe(
                    art["iso_mtt_emb"],
                    downstream["mtt_train_mask"],
                    downstream["mtt_labels"],
                    placebo_emb=art["placebo_mtt_emb"],
                    seed=seed + 70,
                    raise_on_gate3_fail=False,
                )
                iso_p6 = evaluate_p6_pure_audio_and_bits(
                    art["iso_p6_emb"],
                    downstream["p6_train_mask"],
                    downstream["p6_user_labels"],
                    downstream["p6_artist_id"],
                    placebo_emb=art["placebo_p6_emb"],
                    seed=seed + 71,
                    raise_on_gate3_fail=False,
                )
                iso_ref = {
                    "step": iso_meta["step"],
                    "elapsed_s": iso_meta["elapsed_s"],
                    "in_unmasked_tail": iso_meta["in_unmasked_tail"],
                    "val_cos_macro": iso_val["val_cos_macro"],
                    "val_cos_by_head": iso_val["val_cos_by_head"],
                    "mtt_roc_auc": iso_mtt["mtt_roc_auc"],
                    "p6_ndcg20": iso_p6["p6_ndcg20"],
                    "p6_ndcg20_eval_users": iso_p6["p6_ndcg20_eval_users"],
                    "bits_per_play": iso_p6["bits_per_play"],
                    "bits_saved_vs_pop": iso_p6["bits_saved_vs_pop"],
                }

        param_ratio = round(float(tinfo["params"]["serving"]) / max(base_serving, 1.0), 4)
        wall_ratio = round(float(tinfo["training"]["ms_per_step_mean"]) / max(base_ms_mean, 1e-6), 4)

        eval_results[cname] = {
            "candidate_name": cname,
            "backbone_type": tinfo["backbone_type"],
            "config": tinfo["config"],
            "effective_upper_layers": tinfo["effective_upper_layers"],
            "total_backbone_layers": tinfo["total_backbone_layers"],
            "params": tinfo["params"],
            "param_ratio_vs_baseline": param_ratio,
            "wall_ratio_vs_baseline": wall_ratio,
            "training": tinfo["training"],
            "iso_wall_time": {
                "val_cos_macro": final_val["val_cos_macro"],
                "val_cos_by_head": final_val["val_cos_by_head"],
                "val_placebo_cos": placebo_val["val_cos_macro"],
                "val_null_cos": final_val["val_null_cos"],
                "mtt": mtt_res,
                "bench_p6": p6_res,
            },
            "iso_step_ref": iso_ref,
            "hard_gates": {
                "unified_all_four": unified_gates,
                "gpu_grad_health": tinfo["gpu_grad_health"],
            },
        }
        print(
            f"[{cname:40s}] val_cos={final_val['val_cos_macro']:.5f} {final_val['val_cos_by_head']} | "
            f"MTT={mtt_res['mtt_roc_auc']:.5f} | p6_NDCG20={p6_res['p6_ndcg20']:.5f} | "
            f"bpp={p6_res['bits_per_play']:.5f} (vs_pop={p6_res['bits_saved_vs_pop']:+.5f}) | "
            f"param={param_ratio:.3f}x wall={wall_ratio:.3f}x | "
            f"4_gates={'PASS' if unified_gates['passed'] else 'FAIL'}",
            flush=True,
        )

    decision = select_showdown_winner(eval_results, baseline_key=BASELINE_CANDIDATE)
    winner_name = decision["winner"]
    onnx_report: dict[str, Any] | None = None
    if not args.skip_onnx and winner_name is not None:
        print(f"Exporting winning candidate '{winner_name}' to FP32 + INT8 ONNX for parity verification...", flush=True)
        ckpt = torch.load(args.out_dir / f"ckpt_{winner_name}.pt", map_location="cpu", weights_only=False)
        win_cfg = EncoderV2Config(**{
            **ckpt["cfg"],
            "mrl_dims": tuple(ckpt["cfg"]["mrl_dims"]),
            "with_teacher_heads": False,
        })
        win_model = EigenRhythmEncoderV2(win_cfg)
        win_model.load_state_dict(ckpt["state_dict"], strict=False)
        onnx_report = export_and_verify_encoder_v2_onnx(
            win_model,
            args.out_dir / "onnx_winner",
            export_int8=not dry_run,
        )
        onnx_report["winner_candidate_name"] = winner_name
        print(
            f"ONNX parity ({winner_name}): fp32_min_cos={onnx_report['fp32_min_cosine']} "
            f"size={onnx_report['fp32_size_mb']}MB"
            + (
                f" | int8_min_cos={onnx_report['int8_min_cosine']} size={onnx_report['int8_size_mb']}MB"
                if "int8_min_cosine" in onnx_report
                else ""
            ),
            flush=True,
        )
    elif not args.skip_onnx:
        print("Skipping ONNX export: no candidate passed all hard gates.", flush=True)

    if not args.keep_intermediate:
        for cname in UPPER_ABLATION_CANDIDATES:
            if cname != winner_name:
                (args.out_dir / f"ckpt_{cname}.pt").unlink(missing_ok=True)
            (args.out_dir / f"artifacts_{cname}.npz").unlink(missing_ok=True)

    ref_579 = _load_ref_579_baseline(args.ref_579_results)
    payload = {
        "experiment": "w3_upper_ablation_580",
        "hardware": meta["hardware"],
        "protocol": proto,
        "ref_579_hybrid_diffv2_drop45": ref_579,
        "decision": decision,
        "onnx_winner_parity": onnx_report,
        "candidates": eval_results,
    }
    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete upper-ablation results to {out_json}", flush=True)
    print(f"WINNER: {winner_name} | verdicts={decision['verdicts']}", flush=True)
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="#580 Local Radeon 8060S Iso-Wall-Time Upper-Transformer Ablation")
    parser.add_argument("--mode", choices=("train", "eval", "all"), default="all")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--wave2b-inputs", type=Path, default=DEFAULT_WAVE2B_INPUTS)
    parser.add_argument("--ref-579-results", type=Path, default=DEFAULT_REF_579_RESULTS)
    parser.add_argument("--out-dir", type=Path, default=Path("data/w3_upper_ablation"))
    parser.add_argument("--wall-budget-s", type=float, default=210.0)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr-max", type=float, default=3e-4)
    parser.add_argument("--lr-min", type=float, default=3e-5)
    parser.add_argument("--tail-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-onnx", action="store_true")
    parser.add_argument("--keep-intermediate", action="store_true")
    args = parser.parse_args()

    if args.mode in ("train", "all"):
        run_train_mode(args)
    if args.mode in ("eval", "all"):
        run_eval_mode(args)


if __name__ == "__main__":
    main()
