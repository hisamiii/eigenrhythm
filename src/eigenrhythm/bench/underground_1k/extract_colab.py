"""Stage 2: Colab Locked-Teacher Extractor for `bench_underground_1k` (`-s eigenrhythm-ug1k`).

Extracts all 4 locked Phase 6f+CLAP2-L audio teachers (zero `CLAP-music`, zero `Audiobox`,
no HTDemucs 4-stems) on all `3x10s` `.opus` chunks in ONE single named Colab pass:
  1. `OpenMuQ/MuQ-MuLan-large`      -> `mulan.npy`          `(N, 3, 512)`     fp16
  2. `laion/clap2-large-audioxl-s1B`-> `clap2_l.npy`        `(N, 3, 960)`     fp16
  3. `m-a-p/MERT-v1-330M`           -> `mert_330m.npy`      `(N, 3, 3, 1024)` fp16
                                    -> `mert_330m_std.npy`  `(N, 3, 1024)`    fp16
  4. `mtg-upf/omar-rq-multifeature-25hz-fsq`
                                    -> `omar.npy`           `(N, 3, 3, 1024)` fp16
                                    -> `dynamics.npy`       `(N, 3, 8)`       fp16 (raw pre-norm mix dynamics)

Hard safety & hardware invariants:
  - Strictly `-16 dBFS` RMS normalization per chunk BEFORE all 4 encoders (loudness-invariant).
  - Raw `mix_db` saved in `dynamics[:, :, 0]` BEFORE normalization so embedding health audits check
    true loudness leakage.
  - Strict accelerator sniping order: `H100 -> G4 -> A100 -> V6E1` (ZERO `L4` / `T4` fallback!).
  - ONLY creates and stops its own explicitly named session (`-s eigenrhythm-ug1k`) via
    `stop_named_colab_session` inside `finally:` -- NEVER `--all`, NEVER touches foreign sessions.
  - Atomic checkpoint downloads every 1,000 tracks; verifies 0 NaNs/Infs before stopping Colab.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from eigenrhythm.audio.colab_bulk import (
    REMOTE,
    _colab,
    _exec_retry,
    colab_balance,
    stop_named_colab_session,
)
from eigenrhythm.bench.extract_colab import _pack_bench_shards
from eigenrhythm.bench.extract_teachers_p6f_probes import DEFAULT_ACCEL_ORDER, validate_accel_order
from eigenrhythm.bench.underground_1k import DEFAULT_BENCH_DIR
from eigenrhythm.config import load_config

log = logging.getLogger(__name__)

MULAN_MODEL_ID = "OpenMuQ/MuQ-MuLan-large"
CLAP2_MODEL_ID = "laion/clap2-large-audioxl-s1B"
MERT_MODEL_ID = "m-a-p/MERT-v1-330M"
OMAR_MODEL_ID = "mtg-upf/omar-rq-multifeature-25hz-fsq"

MIX_DYNAMICS_DIM = 8

REMOTE_WORKER_PY = r'''#!/usr/bin/env python3
"""Remote Colab worker: MuQ-MuLan + CLAP2-L + MERT-v1-330M + loudness-clean OMAR-RQ."""

import argparse
import gc
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, Wav2Vec2FeatureExtractor

TARGET_RMS_DB = -16.0
MERT_GROUPS = ((4, 9), (12, 17), (20, 25))
OMAR_GROUPS = ((0, 7), (8, 15), (16, 23))


def load_opus_mono_48k(path: Path, max_s: float = 10.0) -> np.ndarray:
    """Decode .opus to raw float32 mono at 48 kHz (exact 10.0s, un-normalized for raw dynamics)."""
    target_sr = 48000
    n_want = int(round(target_sr * max_s))
    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = wav[:, 0] if wav.shape[1] == 1 else wav.mean(axis=1)
        if sr != target_sr:
            mono = torchaudio.functional.resample(torch.from_numpy(mono).unsqueeze(0), sr, target_sr).squeeze(0).numpy()
    except Exception:
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
            "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "-",
        ]
        raw = subprocess.check_output(cmd)
        mono = np.frombuffer(raw, dtype=np.float32).copy()

    if len(mono) >= n_want:
        mono = mono[:n_want]
    elif len(mono) > 0:
        mono = np.pad(mono, (0, n_want - len(mono)), mode="constant")
    else:
        mono = np.zeros(n_want, dtype=np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def rms_normalize_tensor(wav: torch.Tensor, target_db: float = TARGET_RMS_DB, min_rms: float = 1e-4, knee: float = 0.85) -> torch.Tensor:
    """Exact -16 dBFS RMS normalization with smooth C1 soft-clipper."""
    x = wav.float()
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    target_rms = float(10.0 ** (target_db / 20.0))
    active = rms >= float(min_rms)
    gain = torch.where(active, target_rms / rms.clamp(min=float(min_rms)), torch.zeros_like(rms))
    y = x * gain
    headroom = max(1.0 - float(knee), 1e-4)
    ay = y.abs()
    clipped = torch.sign(y) * (float(knee) + headroom * torch.tanh((ay - float(knee)) / headroom))
    y = torch.where(ay > float(knee), clipped, y)
    return torch.where(active, y, torch.zeros_like(y))


@torch.no_grad()
def compute_mix_dynamics_24k(raw_24k: torch.Tensor, sr: int = 24000) -> np.ndarray:
    """Compute 8-dim raw mix loudness + spectral dynamics BEFORE RMS normalization.
    [0] mix_db (/60), [1] crest_db (/36), [2] flux_mean, [3] flux_peak,
    [4] centroid, [5] rolloff85, [6] flatness, [7] hf_share (>4kHz).
    """
    mix = raw_24k.float()
    eps = 1e-8
    rms = torch.sqrt(mix.pow(2).mean(dim=-1) + eps)
    mix_db = (20.0 * torch.log10(rms + eps)).clamp(-60.0, 0.0) / 60.0
    peak = mix.abs().amax(dim=-1)
    crest_db = (20.0 * torch.log10((peak + eps) / (rms + eps))).clamp(0.0, 36.0) / 36.0

    n_fft = 2048
    hop = 512
    win = torch.hann_window(n_fft, device=mix.device, dtype=mix.dtype)
    spec = torch.stft(mix, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
    mag = spec.abs()
    pwr = mag.pow(2) + eps

    log_mag = torch.log1p(mag * 10.0)
    diff = torch.relu(log_mag[:, :, 1:] - log_mag[:, :, :-1]).mean(dim=1)
    flux_mean = torch.log1p(diff.mean(dim=-1))
    flux_p90 = torch.quantile(diff, 0.90, dim=-1) if diff.shape[-1] > 0 else torch.zeros_like(flux_mean)
    flux_peak = (flux_p90 / (diff.mean(dim=-1) + 1e-5)).clamp(0.0, 10.0) / 10.0

    n_bins = mag.shape[1]
    freqs = torch.linspace(0.0, 1.0, n_bins, device=mix.device, dtype=mix.dtype).view(1, n_bins, 1)
    centroid = ((mag * freqs).sum(dim=1) / (mag.sum(dim=1) + eps)).mean(dim=-1)

    cum_p = torch.cumsum(pwr, dim=1)
    roll_mask = (cum_p >= 0.85 * (cum_p[:, -1:, :] + eps)).float()
    rolloff = (roll_mask.argmax(dim=1).float() / max(n_bins - 1, 1)).mean(dim=-1)

    flatness = (torch.exp(torch.log(pwr).mean(dim=1)) / (pwr.mean(dim=1) + eps)).clamp(0.0, 1.0).mean(dim=-1)
    hf_bin = int(round(4000.0 / (sr / 2.0) * (n_bins - 1)))
    hf_share = (pwr[:, hf_bin:, :].sum(dim=1) / pwr.sum(dim=1)).mean(dim=-1).clamp(0.0, 1.0)

    dyn = torch.stack([mix_db, crest_db, flux_mean, flux_peak, centroid, rolloff, flatness, hf_share], dim=-1)
    return dyn.cpu().numpy().astype(np.float32)


def decode_and_preprocess_batch(
    paths: list[Path],
    clap_preproc,
    mert_fe,
    pool: ThreadPoolExecutor,
    pad_to: int | None = None,
):
    """Decode once at 48 kHz -> raw dynamics (24k) + -16 dBFS normalized 24k & 32k tensors."""
    real_n = len(paths)
    wavs_48 = list(pool.map(load_opus_mono_48k, paths))
    if pad_to is not None and real_n < pad_to:
        wavs_48 = wavs_48 + [wavs_48[-1]] * (pad_to - real_n)

    t48 = torch.from_numpy(np.stack(wavs_48, axis=0))  # (B, 480000)
    raw_24 = torchaudio.functional.resample(t48, 48000, 24000)  # (B, 240000)
    dyn_np = compute_mix_dynamics_24k(raw_24)

    norm_24 = rms_normalize_tensor(raw_24, target_db=TARGET_RMS_DB)  # (B, 240000)
    norm_32 = rms_normalize_tensor(torchaudio.functional.resample(t48, 48000, 32000), target_db=TARGET_RMS_DB)  # (B, 320000)

    # Patchify CLAP2-L on CPU threadpool
    w32_list = [norm_32[i].numpy() for i in range(norm_32.shape[0])]
    def _patchify(w: np.ndarray):
        return clap_preproc((torch.from_numpy(w).unsqueeze(0), 32000))
    clap_items = list(pool.map(_patchify, w32_list))
    clap_batch = {k: pad_sequence([x[k] for x in clap_items], batch_first=True) for k in clap_items[0]}

    # MERT Wav2Vec2 feature standardization on -16 dBFS 24k waveforms
    w24_np = norm_24.numpy()
    mert_inp = mert_fe(list(w24_np), sampling_rate=24000, return_tensors="pt", padding=True)["input_values"]
    return norm_24, clap_batch, mert_inp, dyn_np, real_n


def _ac(device: torch.device, amp_dtype: torch.dtype | None, is_xla: bool):
    import contextlib
    if amp_dtype is None:
        return contextlib.nullcontext()
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    if is_xla:
        return torch.amp.autocast("xla", dtype=amp_dtype)
    return contextlib.nullcontext()


def _xla_sync(is_xla: bool):
    if is_xla:
        import torch_xla.core.xla_model as xm
        xm.mark_step()


@torch.no_grad()
def run_mulan(model, norm_24: torch.Tensor, device: torch.device, amp_dtype, is_xla: bool) -> np.ndarray:
    x = norm_24.to(device, non_blocking=(device.type == "cuda"))
    with _ac(device, amp_dtype, is_xla):
        out = model.mulan_module.get_audio_latents(x)
    _xla_sync(is_xla)
    return out.float().cpu().numpy()


@torch.no_grad()
def run_clap2(model, clap_batch: dict[str, torch.Tensor], device: torch.device, amp_dtype, is_xla: bool) -> np.ndarray:
    batch = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in clap_batch.items()}
    with _ac(device, amp_dtype, is_xla):
        out = model.encode_audio(batch, normalize=True)
    _xla_sync(is_xla)
    return out.float().cpu().numpy()


@torch.no_grad()
def run_mert(model, mert_inp: torch.Tensor, device: torch.device, amp_dtype, is_xla: bool) -> tuple[np.ndarray, np.ndarray]:
    pv = mert_inp.to(device, non_blocking=(device.type == "cuda"))
    with _ac(device, amp_dtype, is_xla):
        out = model(pv, output_hidden_states=True)
    hs = out.hidden_states
    g_means = []
    for lo, hi in MERT_GROUPS:
        stk = torch.stack([hs[i].float() for i in range(lo, min(hi, len(hs)))], dim=0).mean(dim=0)
        g_means.append(stk.mean(dim=1))
    mert_g = torch.stack(g_means, dim=1)  # (B, 3, 1024)
    late_t = torch.stack([hs[i].float() for i in range(12, len(hs))], dim=0).mean(dim=0)
    mert_std = late_t.std(dim=1)  # (B, 1024)
    _xla_sync(is_xla)
    return mert_g.cpu().numpy(), mert_std.cpu().numpy()


@torch.no_grad()
def run_omar(model, layers_set: set[int], lidx: dict[int, int], norm_24: torch.Tensor, device: torch.device, amp_dtype, is_xla: bool) -> np.ndarray:
    x = norm_24.to(device, non_blocking=(device.type == "cuda"))
    with _ac(device, amp_dtype, is_xla):
        h = model.extract_embeddings(x, layers=layers_set)
    hf = h.float().mean(dim=2)  # (L, B, C)
    out = torch.stack([hf[[lidx[l] for l in range(a, b + 1)]].mean(0) for a, b in OMAR_GROUPS], dim=1)  # (B, 3, C)
    _xla_sync(is_xla)
    return out.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--batch-chunks", type=int, default=48)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--amp", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--accel-kind", default="gpu", choices=("gpu", "tpu"))
    args = ap.parse_args()

    chunks_dir = Path(args.chunks)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(args.manifest).read_text())

    is_xla = False
    if args.accel_kind == "tpu":
        import torch_xla
        import torch_xla.core.xla_model as xm
        device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        is_xla = True
        amp_dtype = torch.bfloat16 if args.amp == "bf16" else None
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.amp]
        if device.type != "cuda":
            amp_dtype = None

    print(f"Loading 4 locked teachers on {device} (xla={is_xla}) amp={args.amp}", flush=True)
    t_load = time.time()

    from muq import MuQMuLan
    mulan_model = MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large").to(device).eval()

    import open_clip
    clap_model, clap_preproc_raw = open_clip.create_model_from_pretrained("hf-hub:laion/clap2-large-audioxl-s1B")
    try:
        clap_preproc = clap_preproc_raw()
    except TypeError:
        clap_preproc = clap_preproc_raw
    clap_model = clap_model.to(device).eval()

    mert_fe = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-330M", trust_remote_code=True)
    mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-330M", trust_remote_code=True).to(device).eval()

    from omar_rq import get_model as get_omar_model
    omar_model = get_omar_model(
        model_id="mtg-upf/omar-rq-multifeature-25hz-fsq",
        device="cpu" if is_xla else str(device),
    )
    if is_xla:
        omar_model = omar_model.to(device)
    omar_model = omar_model.eval()
    omar_layers = sorted({l for a, b in OMAR_GROUPS for l in range(a, b + 1)})
    omar_lidx = {l: i for i, l in enumerate(omar_layers)}
    omar_layers_set = set(omar_layers)

    print(f"Loaded all 4 teachers in {time.time() - t_load:.1f}s", flush=True)

    pool = ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 8)))
    bc = max(3, (args.batch_chunks // 3) * 3)
    pad_to = bc if is_xla else None

    def _cos(a, b):
        af = a.reshape(-1).astype(np.float64)
        bf = b.reshape(-1).astype(np.float64)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    # Smoke test: verify AMP vs FP32 parity for ALL 4 teachers!
    t_smoke = time.time()
    smoke_paths = [chunks_dir / f for it in items[:2] for f in it["chunks"]]
    sn24, sclap, smert, sdyn, sreal = decode_and_preprocess_batch(smoke_paths, clap_preproc, mert_fe, pool, pad_to=pad_to)

    mu_a = run_mulan(mulan_model, sn24, device, amp_dtype, is_xla)[:sreal]
    mu_f = run_mulan(mulan_model, sn24, device, None, is_xla)[:sreal]
    cos_mu = _cos(mu_a, mu_f)
    amp_mu = amp_dtype if cos_mu >= 0.990 else None

    c2_a = run_clap2(clap_model, sclap, device, amp_dtype, is_xla)[:sreal]
    c2_f = run_clap2(clap_model, sclap, device, None, is_xla)[:sreal]
    cos_c2 = _cos(c2_a, c2_f)
    amp_c2 = amp_dtype if cos_c2 >= 0.990 else None

    me_a, ms_a = run_mert(mert_model, smert, device, amp_dtype, is_xla)
    me_f, ms_f = run_mert(mert_model, smert, device, None, is_xla)
    me_a, ms_a = me_a[:sreal], ms_a[:sreal]
    me_f, ms_f = me_f[:sreal], ms_f[:sreal]
    cos_me = _cos(me_a, me_f)
    amp_me = amp_dtype if cos_me >= 0.990 else None

    om_a = run_omar(omar_model, omar_layers_set, omar_lidx, sn24, device, amp_dtype, is_xla)[:sreal]
    om_f = run_omar(omar_model, omar_layers_set, omar_lidx, sn24, device, None, is_xla)[:sreal]
    cos_om = _cos(om_a, om_f)
    amp_om = amp_dtype if cos_om >= 0.990 else None

    for nm, arr in (("mulan", mu_a), ("clap2", c2_a), ("mert", me_a), ("mstd", ms_a), ("omar", om_a), ("dyn", sdyn[:sreal])):
        assert np.isfinite(arr).all(), f"{nm} non-finite in smoke test!"

    print(
        f"SMOKE OK ({time.time() - t_smoke:.1f}s) | mulan={mu_a.shape} cos={cos_mu:.6f} | "
        f"clap2={c2_a.shape} cos={cos_c2:.6f} | mert={me_a.shape} cos={cos_me:.6f} | "
        f"omar={om_a.shape} cos={cos_om:.6f}",
        flush=True,
    )

    if is_xla:
        t_bench = time.time()
        n_test = min(len(items), max(bc // 3, 16))
        bp = [chunks_dir / f for it in items[:n_test] for f in it["chunks"]]
        for b0 in range(0, len(bp), bc):
            sub_p = bp[b0 : b0 + bc]
            bn24, bclap, bmert, _, _ = decode_and_preprocess_batch(sub_p, clap_preproc, mert_fe, pool, pad_to=bc)
            _ = run_mulan(mulan_model, bn24, device, amp_mu, True)
            _ = run_clap2(clap_model, bclap, device, amp_c2, True)
            _ = run_mert(mert_model, bmert, device, amp_me, True)
            _ = run_omar(omar_model, omar_layers_set, omar_lidx, bn24, device, amp_om, True)
        dt = time.time() - t_bench
        print(f"TPU SMOKE STEADY-STATE: {n_test} tracks in {dt:.1f}s ({n_test / max(dt, 1e-3):.1f} tracks/s)", flush=True)

    mu_dim = int(mu_a.shape[-1])
    c2_dim = int(c2_a.shape[-1])
    me_dim = int(me_a.shape[-1])
    om_dim = int(om_a.shape[-1])
    dyn_dim = int(sdyn.shape[-1])

    t0 = time.time()
    total = len(items)
    items_per_batch = bc // 3

    for start in range(0, total, args.ckpt_every):
        end = min(total, start + args.ckpt_every)
        slice_items = items[start:end]
        n_s = len(slice_items)
        keys_s = [it["key"] for it in slice_items]

        mu_arr = np.zeros((n_s, 3, mu_dim), dtype=np.float16)
        c2_arr = np.zeros((n_s, 3, c2_dim), dtype=np.float16)
        me_arr = np.zeros((n_s, 3, 3, me_dim), dtype=np.float16)
        ms_arr = np.zeros((n_s, 3, me_dim), dtype=np.float16)
        om_arr = np.zeros((n_s, 3, 3, om_dim), dtype=np.float16)
        dy_arr = np.zeros((n_s, 3, dyn_dim), dtype=np.float16)

        for b0 in range(0, n_s, items_per_batch):
            b1 = min(n_s, b0 + items_per_batch)
            b_items = slice_items[b0:b1]
            paths = [chunks_dir / f for it in b_items for f in it["chunks"]]
            bn24, bclap, bmert, bdyn, real_n = decode_and_preprocess_batch(paths, clap_preproc, mert_fe, pool, pad_to=pad_to)
            nb = b1 - b0
            mu_b = run_mulan(mulan_model, bn24, device, amp_mu, is_xla)[:real_n]
            c2_b = run_clap2(clap_model, bclap, device, amp_c2, is_xla)[:real_n]
            me_b, ms_b = run_mert(mert_model, bmert, device, amp_me, is_xla)
            me_b, ms_b = me_b[:real_n], ms_b[:real_n]
            om_b = run_omar(omar_model, omar_layers_set, omar_lidx, bn24, device, amp_om, is_xla)[:real_n]

            mu_arr[b0:b1] = mu_b.reshape(nb, 3, mu_dim).astype(np.float16)
            c2_arr[b0:b1] = c2_b.reshape(nb, 3, c2_dim).astype(np.float16)
            me_arr[b0:b1] = me_b.reshape(nb, 3, 3, me_dim).astype(np.float16)
            ms_arr[b0:b1] = ms_b.reshape(nb, 3, me_dim).astype(np.float16)
            om_arr[b0:b1] = om_b.reshape(nb, 3, 3, om_dim).astype(np.float16)
            dy_arr[b0:b1] = bdyn[:real_n].reshape(nb, 3, dyn_dim).astype(np.float16)

        for arr in (mu_arr, c2_arr, me_arr, ms_arr, om_arr, dy_arr):
            assert np.isfinite(arr).all(), f"non-finite output in slice {start}:{end}"

        ckpt_idx = start // args.ckpt_every
        ckpt_p = out_dir / f"ckpt_ug1k_{ckpt_idx:04d}.npz"
        tmp_p = out_dir / f".tmp_ckpt_ug1k_{ckpt_idx:04d}.npz"
        np.savez(
            tmp_p,
            keys=np.array(keys_s),
            mulan=mu_arr,
            clap2_l=c2_arr,
            mert_330m=me_arr,
            mert_330m_std=ms_arr,
            omar=om_arr,
            dynamics=dy_arr,
        )
        os.replace(tmp_p, ckpt_p)
        el = time.time() - t0
        rate = end / max(el, 1e-3)
        eta = (total - end) / max(rate, 1e-3)
        print(
            f"PROGRESS {end}/{total} ({100.0 * end / total:.1f}%) "
            f"rate={rate:.1f} tracks/s eta={eta / 60:.1f}m ckpt={ckpt_p.name}",
            flush=True,
        )
        gc.collect()

    pool.shutdown(wait=True)
    print(f"ALL DONE {total} tracks in {(time.time() - t0) / 60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
'''


def build_ug1k_manifest(bench_dir: Path) -> list[dict]:
    """Return ordered list of `{key, track_id, chunks}` for all verified `chunk_status='ok'` tracks."""
    con = sqlite3.connect(str(bench_dir / "corpus.sqlite"))
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT track_id FROM catalog_tracks WHERE chunk_status='ok' ORDER BY track_id ASC"
    ).fetchall()
    con.close()
    chunks_dir = bench_dir / "chunks"
    items: list[dict] = []
    for r in rows:
        tid = int(r["track_id"])
        ch = [f"u{tid:06d}_{k}.opus" for k in range(3)]
        if not all((chunks_dir / f).exists() for f in ch):
            raise FileNotFoundError(f"Missing chunk for track:{tid}: {ch}")
        items.append({"key": f"track:{tid}", "track_id": tid, "chunks": ch})
    return items


def _read_ug1k_ckpt(path: Path) -> dict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    req = {"keys", "mulan", "clap2_l", "mert_330m", "mert_330m_std", "omar", "dynamics"}
    try:
        with np.load(path, allow_pickle=False) as d:
            if not req.issubset(d.files):
                return None
            out = {k: (d[k].tolist() if k == "keys" else np.array(d[k])) for k in req}
        n = len(out["keys"])
        for k in ("mulan", "clap2_l", "mert_330m", "mert_330m_std", "omar", "dynamics"):
            if out[k].shape[0] != n or (n and not np.isfinite(out[k]).all()):
                return None
        return out
    except Exception as e:  # noqa: BLE001
        log.warning("could not read %s (%s); ignoring", path, e)
        return None


def _scan_done(v2_dir: Path, ckpt_dir: Path) -> set[str]:
    done: set[str] = set()
    req_files = ("keys.json", "mulan.npy", "clap2_l.npy", "mert_330m.npy", "mert_330m_std.npy", "omar.npy", "dynamics.npy")
    if all((v2_dir / f).exists() for f in req_files):
        try:
            keys = json.loads((v2_dir / "keys.json").read_text())
            ok = True
            for nm in req_files[1:]:
                arr = np.load(v2_dir / nm, mmap_mode="r")
                if arr.shape[0] != len(keys) or not bool(np.isfinite(arr).all()):
                    ok = False
                    break
            if ok:
                done.update(keys)
        except Exception as e:  # noqa: BLE001
            log.debug("scan_done read err: %s", e)
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("*.npz")):
            ck = _read_ug1k_ckpt(p)
            if ck:
                done.update(ck["keys"])
    return done


def assemble_ug1k_teachers(all_items: list[dict], v2_dir: Path, ckpt_dir: Path, meta: dict) -> dict:
    """Assemble all 4 locked teacher fp16 arrays + keys.json aligned row-for-row."""
    want_keys = [it["key"] for it in all_items]
    key_to_row = {k: i for i, k in enumerate(want_keys)}
    N = len(want_keys)

    sample = None
    for p in sorted(ckpt_dir.glob("*.npz")):
        sample = _read_ug1k_ckpt(p)
        if sample is not None:
            break
    if sample is None:
        if (v2_dir / "keys.json").exists() and (v2_dir / "clap2_l.npy").exists():
            return {"n_items": N, "already_assembled": True}
        raise RuntimeError("No valid ug1k teacher checkpoints found")

    mu_d = int(sample["mulan"].shape[-1])
    c2_d = int(sample["clap2_l"].shape[-1])
    me_d = int(sample["mert_330m"].shape[-1])
    om_d = int(sample["omar"].shape[-1])
    dy_d = int(sample["dynamics"].shape[-1])

    tmp_dir = v2_dir / ".assemble_ug1k_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    mms = {
        "mulan": np.lib.format.open_memmap(tmp_dir / "mulan.npy", mode="w+", dtype=np.float16, shape=(N, 3, mu_d)),
        "clap2_l": np.lib.format.open_memmap(tmp_dir / "clap2_l.npy", mode="w+", dtype=np.float16, shape=(N, 3, c2_d)),
        "mert_330m": np.lib.format.open_memmap(tmp_dir / "mert_330m.npy", mode="w+", dtype=np.float16, shape=(N, 3, 3, me_d)),
        "mert_330m_std": np.lib.format.open_memmap(tmp_dir / "mert_330m_std.npy", mode="w+", dtype=np.float16, shape=(N, 3, me_d)),
        "omar": np.lib.format.open_memmap(tmp_dir / "omar.npy", mode="w+", dtype=np.float16, shape=(N, 3, 3, om_d)),
        "dynamics": np.lib.format.open_memmap(tmp_dir / "dynamics.npy", mode="w+", dtype=np.float16, shape=(N, 3, dy_d)),
    }

    filled = np.zeros(N, dtype=bool)
    for p in sorted(ckpt_dir.glob("*.npz")):
        ck = _read_ug1k_ckpt(p)
        if not ck:
            continue
        for j, k in enumerate(ck["keys"]):
            row = key_to_row.get(k)
            if row is not None:
                for nm, mm in mms.items():
                    mm[row] = ck[nm][j].astype(np.float16)
                filled[row] = True

    missing = [want_keys[i] for i in range(N) if not filled[i]]
    if missing:
        raise RuntimeError(f"ug1k teacher assembly incomplete: missing {len(missing)}/{N} (e.g. {missing[:3]})")

    for nm, mm in mms.items():
        if not bool(np.isfinite(mm).all()):
            raise RuntimeError(f"assembled {nm}.npy contains NaN/Inf!")
        mm.flush()
    del mms

    for nm in ("mulan", "clap2_l", "mert_330m", "mert_330m_std", "omar", "dynamics"):
        os.replace(tmp_dir / f"{nm}.npy", v2_dir / f"{nm}.npy")
    (v2_dir / "keys.json").write_text(json.dumps(want_keys))
    (v2_dir / "meta.json").write_text(
        json.dumps(
            {
                **meta,
                "n_items": N,
                "mulan_model": MULAN_MODEL_ID,
                "clap2_model": CLAP2_MODEL_ID,
                "mert_model": MERT_MODEL_ID,
                "omar_model": OMAR_MODEL_ID,
                "rms_norm_dbfs": -16.0,
                "shapes": {
                    "mulan": [N, 3, mu_d],
                    "clap2_l": [N, 3, c2_d],
                    "mert_330m": [N, 3, 3, me_d],
                    "mert_330m_std": [N, 3, me_d],
                    "omar": [N, 3, 3, om_d],
                    "dynamics": [N, 3, dy_d],
                },
                "assembled_time": time.time(),
            },
            indent=2,
        )
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"n_items": N, "mulan_dim": mu_d, "clap2_dim": c2_d, "mert_dim": me_d, "omar_dim": om_d}


def run_ug1k_colab_extract(
    bench_dir: Path = DEFAULT_BENCH_DIR,
    *,
    session: str = "eigenrhythm-ug1k",
    accels: tuple[str, ...] = DEFAULT_ACCEL_ORDER,
    snipe_rounds: int = 6,
    round_backoff_s: int = 25,
    batch_chunks: int = 48,
    ckpt_every: int = 1000,
    amp: str = "bf16",
    max_hours: float = 2.5,
) -> dict:
    """Extract MuQ-MuLan + CLAP2-L + MERT-v1-330M + OMAR-RQ in ONE named Colab pass (`-s eigenrhythm-ug1k`)."""
    sess = (session or "").strip()
    if not sess or sess.startswith("-"):
        raise ValueError(f"invalid colab session name: {sess!r}")
    accel_plan = validate_accel_order(accels)

    cfg = load_config()
    v2_dir = bench_dir / "embeddings_v2"
    ckpt_dir = v2_dir / "ckpt_ug1k"
    stage = bench_dir / "colab_stage_ug1k"
    v2_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=True, exist_ok=True)

    all_items = build_ug1k_manifest(bench_dir)
    done = _scan_done(v2_dir, ckpt_dir)
    todo = [it for it in all_items if it["key"] not in done]
    log.info("ug1k teacher manifest: %d remaining / %d total", len(todo), len(all_items))

    if not todo:
        assembled = assemble_ug1k_teachers(all_items, v2_dir, ckpt_dir, {"resumed_complete": True})
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)
        return assembled

    shards = _pack_bench_shards(bench_dir / "chunks", todo, stage, shard_mb=64)
    (stage / "manifest.json").write_text(json.dumps(todo))
    (stage / "worker_ug1k.py").write_text(REMOTE_WORKER_PY)
    total_mb = sum(s.stat().st_size for s in shards) / 1e6

    bal0, _ = colab_balance(cfg)
    t0 = time.time()
    result: dict = {
        "session": sess,
        "items_total": len(all_items),
        "todo": len(todo),
        "upload_mb": round(total_mb, 1),
        "amp": amp,
        "accel_plan": [f"{k}:{v}" for k, v in accel_plan],
    }

    try:
        allocated = False
        last_err = None
        for r_idx in range(snipe_rounds):
            for kind, name in accel_plan:
                flag = "--gpu" if kind == "gpu" else "--tpu"
                try:
                    log.info("snipe round %d/%d: requesting %s %s (-s %s)", r_idx + 1, snipe_rounds, kind.upper(), name, sess)
                    _colab(cfg, "new", "-s", sess, flag, name, timeout=240)
                    result["accel_kind"] = kind
                    result["accel"] = name
                    result["snipe_round"] = r_idx + 1
                    allocated = True
                    break
                except RuntimeError as e:
                    last_err = e
                    log.warning("round %d %s %s unavailable: %s", r_idx + 1, kind.upper(), name, str(e)[-200:])
                    stop_named_colab_session(cfg, sess)
            if allocated:
                break
            if r_idx + 1 < snipe_rounds:
                log.info("snipe round %d/%d exhausted; backing off %ds", r_idx + 1, snipe_rounds, round_backoff_s)
                time.sleep(round_backoff_s)

        if not allocated:
            raise RuntimeError(f"no accelerator available from {accel_plan} after {snipe_rounds} rounds: {last_err}")

        accel_kind = result["accel_kind"]
        eff_bc = batch_chunks
        if result["accel"] in ("H100", "A100"):
            eff_bc = max(batch_chunks, 60)
        elif result["accel"] == "V6E1":
            eff_bc = 48
        result["batch_chunks"] = eff_bc

        hw_probe = (
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
            if accel_kind == "gpu"
            else "python -c 'import torch_xla; print(\"TPU device:\", torch_xla.device())'"
        )
        script = "\n".join([
            "#!/bin/bash",
            f"mkdir {REMOTE}/lock 2>/dev/null || exit 0",
            f"cd {REMOTE}",
            hw_probe,
            ("pip install -q muq 'omar-rq @ git+https://github.com/MTG/omar-rq' 'open_clip_torch>=4.2.1' "
            "einops soundfile tiktoken nnAudio > pip.log 2>&1 "
            "|| { tail -50 pip.log; echo FAILED > status; exit 1; }"),
            ("python -c 'import torch, torchaudio, muq, omar_rq, open_clip, soundfile, transformers; "
            "print(\"deps ok torch=\", torch.__version__, \"cuda=\", torch.cuda.is_available())' "
            "|| { echo FAILED > status; exit 1; }"),
            f"mkdir -p chunks out && cd chunks && for f in {REMOTE}/shard_*.tar; do [ -e \"$f\" ] && tar xf \"$f\" && rm \"$f\"; done && cd {REMOTE}",
            "echo chunks: $(ls chunks | wc -l)",
            (f"python {REMOTE}/worker_ug1k.py --chunks {REMOTE}/chunks --out {REMOTE}/out "
            f"--manifest {REMOTE}/manifest.json --batch-chunks {eff_bc} --ckpt-every {ckpt_every} "
            f"--amp {amp} --accel-kind {accel_kind} || {{ echo FAILED > status; exit 1; }}"),
            "echo OK > status",
        ]) + "\n"
        (stage / "run.sh").write_text(script)

        for f in ("manifest.json", "worker_ug1k.py", "run.sh"):
            _colab(cfg, "upload", "-s", sess, str(stage / f), f"{REMOTE}/{f}", timeout=600)

        def up(s: Path) -> str:
            for attempt in range(3):
                try:
                    _colab(cfg, "upload", "-s", sess, str(s), f"{REMOTE}/{s.name}", timeout=900)
                    return s.name
                except Exception as e:  # noqa: BLE001
                    log.warning("upload %s failed (%s), retry %d", s.name, e, attempt)
            raise RuntimeError(f"upload of {s.name} failed")

        tu = time.time()
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(up, shards))
        result["upload_seconds"] = round(time.time() - tu)
        log.info("uploaded %d shards (%.1f MB) in %ds", len(shards), total_mb, result["upload_seconds"])

        _exec_retry(
            cfg,
            sess,
            f"import subprocess; subprocess.Popen(['bash', '{REMOTE}/run.sh'], stdout=open('{REMOTE}/log.txt', 'w'), "
            f"stderr=subprocess.STDOUT, cwd='{REMOTE}', start_new_session=True); print('started')\n",
            timeout=90,
        )

        last = ""
        logf = stage / "remote_log.txt"
        downloaded: set[str] = set()
        seen_log = False
        log_miss = 0
        run_tag = f"r{int(t0)}"
        last_keepalive = time.time()

        def sync_outputs() -> None:
            out_ls = _colab(cfg, "ls", "-s", sess, f"{REMOTE}/out", check=False, timeout=120)
            clean_ls = re.sub(r"\x1b\[[0-9;]*m", "", out_ls)
            for fname in sorted(set(re.findall(r"(?<![.\w-])ckpt_ug1k_\d{4}\.npz\b", clean_ls))):
                if fname in downloaded:
                    continue
                dst = ckpt_dir / f"{run_tag}_{fname}"
                try:
                    _colab(cfg, "download", "-s", sess, f"{REMOTE}/out/{fname}", str(dst), timeout=900)
                    ck = _read_ug1k_ckpt(dst)
                    if ck is not None:
                        downloaded.add(fname)
                        log.info("downloaded & verified %s (%.1f MB)", fname, dst.stat().st_size / 1e6)
                    else:
                        log.warning("downloaded %s failed validation, will retry", fname)
                        dst.unlink(missing_ok=True)
                except Exception as e:  # noqa: BLE001
                    log.warning("download %s failed: %s", fname, str(e)[-200:])

        while True:
            time.sleep(20)
            if time.time() - last_keepalive >= 240:
                try:
                    _colab(cfg, "exec", "-s", sess, input="print('keepalive')\n", check=False, timeout=45)
                except Exception as e:  # noqa: BLE001
                    log.debug("colab keepalive err: %s", e)
                last_keepalive = time.time()
            try:
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/log.txt", str(logf), timeout=120)
                text = logf.read_text(errors="replace")
                seen_log = True
                log_miss = 0
            except Exception as e:  # noqa: BLE001
                log_miss += 1
                log.warning("log poll failed (%d): %s", log_miss, str(e)[-200:])
                text = ""
                if seen_log and log_miss >= 3:
                    root_ls = _colab(cfg, "ls", "-s", sess, REMOTE, check=False, timeout=120)
                    if "run.sh" not in root_ls:
                        raise RuntimeError("colab VM reset detected; checkpoints preserved locally")
            lines_ = [ln for ln in text.splitlines() if ln.strip()]
            tail = lines_[-1][-300:] if lines_ else ""
            if tail != last:
                log.info("remote: %s", tail)
                last = tail
            if "SMOKE OK" in text and "smoke" not in result:
                result["smoke"] = next((ln for ln in lines_ if ln.startswith("SMOKE OK")), None)
            sync_outputs()
            listing = _colab(cfg, "ls", "-s", sess, REMOTE, check=False, timeout=120)
            if "status" in listing.split():
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/status", str(stage / "status"), timeout=120)
                st = (stage / "status").read_text().strip()
                if st != "OK":
                    raise RuntimeError(f"remote ug1k job failed: {text[-3000:]}")
                sync_outputs()
                break
            if time.time() - t0 > max_hours * 3600:
                raise TimeoutError(f"colab ug1k extraction exceeded {max_hours:.1f} h")

        result["vm"] = lines_[0] if lines_ else None
        result["downloaded_ckpts"] = len(downloaded)
        result["remote_log_tail"] = last
        assembled = assemble_ug1k_teachers(
            all_items,
            v2_dir,
            ckpt_dir,
            {"accel": result.get("accel"), "accel_kind": result.get("accel_kind"), "amp": amp},
        )
        result.update(assembled)
        for nm in ("mulan.npy", "clap2_l.npy", "mert_330m.npy", "mert_330m_std.npy", "omar.npy", "dynamics.npy"):
            arr = np.load(v2_dir / nm, mmap_mode="r")
            assert arr.shape[0] == len(all_items) and bool(np.isfinite(arr).all()), f"{nm} failed NaN/Inf check!"
        result["verified_zero_nan_inf"] = True
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)
    finally:
        sessions_out, bal1, active = stop_named_colab_session(cfg, sess)
        result.update({
            "wall_seconds": round(time.time() - t0),
            "sessions_after": sessions_out.strip()[-200:],
            "active_assignments_after": active,
            "cu_before": bal0,
            "cu_after": bal1,
            "cu_spent": round(bal0 - bal1, 2) if bal0 is not None and bal1 is not None else None,
        })
        (v2_dir / "colab_ug1k_run.json").write_text(json.dumps(result, indent=2))
        log.info(
            "colab ug1k finalized: accel=%s cu_spent=%s sessions_after=%s",
            result.get("accel"), result.get("cu_spent"), result.get("sessions_after"),
        )
    return result


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Extract 4 locked teachers on Colab (-s eigenrhythm-ug1k)")
    ap.add_argument("--dir", default=str(DEFAULT_BENCH_DIR))
    ap.add_argument("--session", default="eigenrhythm-ug1k")
    ap.add_argument("--accels", default="H100,G4,A100,V6E1")
    ap.add_argument("--snipe-rounds", type=int, default=6)
    ap.add_argument("--round-backoff-s", type=int, default=25)
    ap.add_argument("--batch-chunks", type=int, default=48)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--amp", default="bf16", choices=("bf16", "fp16", "fp32"))
    args = ap.parse_args()
    accels = tuple(a.strip().upper() for a in args.accels.split(",") if a.strip())
    res = run_ug1k_colab_extract(
        Path(args.dir),
        session=args.session,
        accels=accels,
        snipe_rounds=args.snipe_rounds,
        round_backoff_s=args.round_backoff_s,
        batch_chunks=args.batch_chunks,
        ckpt_every=args.ckpt_every,
        amp=args.amp,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
