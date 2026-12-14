"""Phase 6f-Probes Colab teacher extractor (`CLAP2-L` + `Meta Audiobox Aesthetics`).

Extracts two orthogonal teacher probes on all `30,741` (`10,247 x 3`) benchmark `.opus` chunks
in `data/bench_p6/chunks/` in one explicitly named Colab session (`-s eigenrhythm-p6f-probes`):
  1. `laion/clap2-large-audioxl-s1B` (`open_clip_torch>=4.2.1`, NaFlex ViT, 32 kHz, 960-d)
     -> `data/bench_p6/embeddings_v2/clap2_l.npy` `(10247, 3, 960)` fp16
  2. `facebook/audiobox-aesthetics` (`audiobox_aesthetics`, WavLM, 16 kHz, 4 axes: CE, CU, PC, PQ)
     -> `data/bench_p6/embeddings_v2/audiobox_aesthetics.npy` `(10247, 3, 4)` fp32

Hard safety & hardware invariants:
  - Strictly `-16 dBFS` RMS loudness normalization per chunk before both models (loudness-invariant).
  - Strictly aligned row-for-row to `data/bench_p6/embeddings_v2/keys.json`.
  - Accelerator snipe priority strictly `H100 -> G4 -> A100 -> V6E1` (NO `L4` / `T4` fallback!).
  - ONLY creates and stops its own explicitly named session (`-s eigenrhythm-p6f-probes`) via
    `stop_named_colab_session` inside `finally:` — NEVER `--all`, NEVER touches foreign sessions.
  - Atomic checkpoint downloads every 500 tracks; verifies 0 NaNs/Infs before stopping Colab.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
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
from eigenrhythm.bench.extract_teachers_p6e import build_aligned_manifest
from eigenrhythm.config import load_config

log = logging.getLogger(__name__)

# Strict priority order: H100 -> G4 -> A100 -> V6E1 (NO L4 / T4 fallback!)
ALLOWED_ACCELS: dict[str, str] = {
    "H100": "gpu",
    "G4": "gpu",
    "A100": "gpu",
    "V6E1": "tpu",
}
DEFAULT_ACCEL_ORDER: tuple[str, ...] = ("H100", "G4", "A100", "V6E1")

CLAP2_MODEL_ID = "laion/clap2-large-audioxl-s1B"
AUDIOBOX_MODEL_ID = "facebook/audiobox-aesthetics"
AUDIOBOX_AXES = ("CE", "CU", "PC", "PQ")

# Self-contained remote worker script executed on Colab GPU or V6E1 TPU
REMOTE_WORKER_PY = r'''#!/usr/bin/env python3
"""Remote Colab worker for CLAP2-L + Meta Audiobox Aesthetics with -16 dBFS RMS norm."""

import argparse
import gc
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence

TARGET_RMS = 10.0 ** (-16.0 / 20.0)  # -16 dBFS exact loudness normalization
SOFT_CLIP_KNEE = 0.85
AES_AXES = ("CE", "CU", "PC", "PQ")


def _soft_clip_np(y: np.ndarray, knee: float = SOFT_CLIP_KNEE) -> np.ndarray:
    """Smooth C1 tanh soft-clipper above `knee` so transients saturate strictly inside (-1, 1)."""
    k = float(knee)
    headroom = max(1.0 - k, 1e-4)
    ay = np.abs(y)
    clipped = np.sign(y) * (k + headroom * np.tanh((ay - k) / headroom))
    return np.where(ay > k, clipped, y).astype(np.float32)


def load_opus_mono_32k(path: Path, max_s: float = 15.0) -> np.ndarray:
    """Decode .opus to float32 mono at 32 kHz (full 15.0s) with -16 dBFS RMS norm and soft-clipping."""
    target_sr = 32000
    n_want = int(round(target_sr * max_s))
    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if sr != target_sr:
            t = torch.from_numpy(mono).unsqueeze(0)
            mono = torchaudio.functional.resample(t, sr, target_sr).squeeze(0).numpy()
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

    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    if rms > 1e-5:
        gain = float(np.clip(TARGET_RMS / rms, 0.05, 20.0))
        mono = _soft_clip_np(mono * gain)
    return mono.astype(np.float32)


def decode_and_preprocess_batch(
    paths: list[Path],
    clap_preproc,
    pool: ThreadPoolExecutor,
    pad_to: int | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
    """Decode batch once at 32 kHz (-16 dBFS), patchify for CLAP2-L, and 2x-decimate to 16 kHz for Audiobox."""
    real_n = len(paths)
    wavs_32 = list(pool.map(load_opus_mono_32k, paths))
    if pad_to is not None and real_n < pad_to:
        # Static padded batch shape for XLA / TPU (zero recompilation!)
        wavs_32 = wavs_32 + [wavs_32[-1]] * (pad_to - real_n)

    # Patchify for CLAP2-L on CPU threadpool (input: (1, 320000) float32 tensor + sr=32000)
    def _patchify(w: np.ndarray) -> dict[str, torch.Tensor]:
        return clap_preproc((torch.from_numpy(w).unsqueeze(0), 32000))

    items = list(pool.map(_patchify, wavs_32))
    clap_batch = {k: pad_sequence([x[k] for x in items], batch_first=True) for k in items[0]}

    # Anti-aliased 32 kHz -> 16 kHz resample for Audiobox Aesthetics
    arr_32 = np.stack(wavs_32, axis=0)  # (B, 320000)
    t16 = torchaudio.functional.resample(torch.from_numpy(arr_32), 32000, 16000)  # (B, 160000)
    return clap_batch, t16, real_n


@torch.no_grad()
def extract_clap2_batch(
    model,
    batch_cpu: dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    is_xla: bool,
) -> np.ndarray:
    batch = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch_cpu.items()}
    if amp_dtype is not None and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model.encode_audio(batch, normalize=True)
    elif amp_dtype is not None and is_xla:
        with torch.amp.autocast("xla", dtype=amp_dtype):
            out = model.encode_audio(batch, normalize=True)
    else:
        out = model.encode_audio(batch, normalize=True)
    if is_xla:
        import torch_xla.core.xla_model as xm
        xm.mark_step()
    return out.float().cpu().numpy()


@torch.no_grad()
def extract_audiobox_batch(
    aes_pred,
    wavs_16_cpu: torch.Tensor,
    device: torch.device,
    is_xla: bool,
) -> np.ndarray:
    """Vectorized Audiobox Aesthetics forward in fp32 (exact parity with AesPredictor.forward)."""
    wavs = wavs_16_cpu.unsqueeze(1).to(device, non_blocking=(device.type == "cuda"))  # (B, 1, 160000)
    masks = torch.ones_like(wavs, dtype=torch.bool, device=device)
    preds = aes_pred.model({"wav": wavs, "mask": masks})
    cols = [aes_pred.target_transform[ax].inverse(preds[ax]).float() for ax in AES_AXES]
    out = torch.stack(cols, dim=-1)  # (B, 4)
    if is_xla:
        import torch_xla.core.xla_model as xm
        xm.mark_step()
    return out.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clap2-model", default="laion/clap2-large-audioxl-s1B")
    ap.add_argument("--batch-chunks", type=int, default=48)
    ap.add_argument("--ckpt-every", type=int, default=500)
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

    print(f"Loading CLAP2-L={args.clap2_model} + Audiobox Aesthetics on {device} (xla={is_xla}) amp={args.amp}", flush=True)
    t_load = time.time()

    import open_clip
    hub = f"hf-hub:{args.clap2_model}"
    clap_model, clap_preproc_raw = open_clip.create_model_from_pretrained(hub)
    try:
        clap_preproc = clap_preproc_raw()
    except TypeError:
        clap_preproc = clap_preproc_raw
    clap_model = clap_model.to(device).eval()

    from audiobox_aesthetics.infer import initialize_predictor
    aes_pred = initialize_predictor()
    aes_pred.device = device
    aes_pred.model = aes_pred.model.to(device).eval()
    print(f"Loaded both models in {time.time() - t_load:.1f}s", flush=True)

    pool = ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 8)))
    bc = max(3, (args.batch_chunks // 3) * 3)
    pad_to = bc if is_xla else None

    # Smoke test: verify CLAP2 AMP vs FP32 parity AND Audiobox vectorized vs AesPredictor.forward parity!
    t_smoke = time.time()
    smoke_paths = [chunks_dir / f for it in items[:2] for f in it["chunks"]]
    sb_clap, sb_w16, s_real = decode_and_preprocess_batch(smoke_paths, clap_preproc, pool, pad_to=pad_to)
    c_amp = extract_clap2_batch(clap_model, sb_clap, device, amp_dtype, is_xla)[:s_real]
    c_fp32 = extract_clap2_batch(clap_model, sb_clap, device, None, is_xla)[:s_real]

    def _cos(a, b):
        af = a.reshape(-1).astype(np.float64)
        bf = b.reshape(-1).astype(np.float64)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    cos_c = _cos(c_amp, c_fp32)
    assert np.isfinite(c_amp).all() and np.isfinite(c_fp32).all(), "CLAP2 non-finite in smoke test!"
    if cos_c < 0.990:
        print(f"WARN: CLAP2 amp parity {cos_c:.5f} < 0.990; falling back to fp32", flush=True)
        clap_amp = None
    else:
        clap_amp = amp_dtype

    a_vec = extract_audiobox_batch(aes_pred, sb_w16, device, is_xla)[:s_real]
    assert np.isfinite(a_vec).all(), "Audiobox non-finite in smoke test!"
    # Reference parity check on first 2 chunks via official AesPredictor.forward (if not XLA to avoid extra compile)
    if not is_xla:
        ref_in = [{"path": sb_w16[i : i + 1], "sample_rate": 16000} for i in range(2)]
        ref_out = aes_pred.forward(ref_in)
        ref_arr = np.array([[r[ax] for ax in AES_AXES] for r in ref_out], dtype=np.float32)
        aes_diff = float(np.max(np.abs(a_vec[:2] - ref_arr)))
        assert aes_diff < 1e-3, f"Audiobox parity mismatch: max_abs_diff={aes_diff}"
    else:
        aes_diff = 0.0

    smoke_s = time.time() - t_smoke
    print(
        f"SMOKE OK clap2={c_amp.shape} cos={cos_c:.6f} | aes={a_vec.shape} diff={aes_diff:.2e} "
        f"sample_aes={np.round(a_vec[0], 3).tolist()} smoke_s={smoke_s:.1f}s",
        flush=True,
    )

    # Extra 60s TPU steady-state throughput verification when on V6E1
    if is_xla:
        t_bench = time.time()
        n_test = min(len(items), max(bc // 3, 16))
        bp = [chunks_dir / f for it in items[:n_test] for f in it["chunks"]]
        for b0 in range(0, len(bp), bc):
            sub_p = bp[b0 : b0 + bc]
            bc_clap, bc_w16, _ = decode_and_preprocess_batch(sub_p, clap_preproc, pool, pad_to=bc)
            _ = extract_clap2_batch(clap_model, bc_clap, device, clap_amp, True)
            _ = extract_audiobox_batch(aes_pred, bc_w16, device, True)
        dt = time.time() - t_bench
        print(f"TPU SMOKE STEADY-STATE: {n_test} tracks in {dt:.1f}s ({n_test / max(dt, 1e-3):.1f} tracks/s)", flush=True)

    # Process in slices of `ckpt_every` items, saving atomic checkpoints
    t0 = time.time()
    total = len(items)
    items_per_batch = bc // 3
    clap_dim = int(c_amp.shape[-1])

    for start in range(0, total, args.ckpt_every):
        end = min(total, start + args.ckpt_every)
        slice_items = items[start:end]
        n_s = len(slice_items)
        keys_s = [it["key"] for it in slice_items]
        clap_arr = np.zeros((n_s, 3, clap_dim), dtype=np.float16)
        aes_arr = np.zeros((n_s, 3, 4), dtype=np.float32)

        for b0 in range(0, n_s, items_per_batch):
            b1 = min(n_s, b0 + items_per_batch)
            b_items = slice_items[b0:b1]
            paths = [chunks_dir / f for it in b_items for f in it["chunks"]]
            b_clap, b_w16, real_n = decode_and_preprocess_batch(paths, clap_preproc, pool, pad_to=pad_to)
            cb = extract_clap2_batch(clap_model, b_clap, device, clap_amp, is_xla)[:real_n]
            ab = extract_audiobox_batch(aes_pred, b_w16, device, is_xla)[:real_n]
            nb = b1 - b0
            clap_arr[b0:b1] = cb.reshape(nb, 3, clap_dim).astype(np.float16)
            aes_arr[b0:b1] = ab.reshape(nb, 3, 4).astype(np.float32)

        assert np.isfinite(clap_arr).all(), f"non-finite clap2 in slice {start}:{end}"
        assert np.isfinite(aes_arr).all(), f"non-finite audiobox in slice {start}:{end}"
        ckpt_idx = start // args.ckpt_every
        ckpt_p = out_dir / f"ckpt_p6f_probes_{ckpt_idx:04d}.npz"
        tmp_p = out_dir / f".tmp_ckpt_p6f_probes_{ckpt_idx:04d}.npz"
        np.savez(
            tmp_p,
            keys=np.array(keys_s),
            clap2_l=clap_arr,
            audiobox_aesthetics=aes_arr,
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


def _read_probe_ckpt(path: Path) -> dict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            req = {"keys", "clap2_l", "audiobox_aesthetics"}
            if not req.issubset(d.files):
                return None
            keys = d["keys"].tolist()
            c2 = np.array(d["clap2_l"])
            aes = np.array(d["audiobox_aesthetics"])
        if len(keys) != c2.shape[0] or len(keys) != aes.shape[0]:
            return None
        if c2.ndim != 3 or c2.shape[1] != 3 or aes.shape[1:] != (3, 4):
            return None
        if len(keys) and not (np.isfinite(c2).all() and np.isfinite(aes).all()):
            log.warning("non-finite values in %s; ignoring", path)
            return None
        return {"keys": keys, "clap2_l": c2, "audiobox_aesthetics": aes}
    except Exception as e:  # noqa: BLE001
        log.warning("could not read %s (%s); ignoring", path, e)
        return None


def _scan_done(v2_dir: Path, ckpt_dir: Path) -> set[str]:
    done: set[str] = set()
    c2_p = v2_dir / "clap2_l.npy"
    aes_p = v2_dir / "audiobox_aesthetics.npy"
    if c2_p.exists() and aes_p.exists():
        try:
            keys = json.loads((v2_dir / "keys.json").read_text())
            c2 = np.load(c2_p, mmap_mode="r")
            aes = np.load(aes_p, mmap_mode="r")
            if (
                c2.shape[0] == len(keys)
                and aes.shape == (len(keys), 3, 4)
                and bool(np.isfinite(c2).all())
                and bool(np.isfinite(aes).all())
            ):
                done.update(keys)
        except Exception:  # noqa: BLE001
            pass
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("*.npz")):
            ck = _read_probe_ckpt(p)
            if ck:
                done.update(ck["keys"])
    return done


def assemble_p6f_probes(all_items: list[dict], v2_dir: Path, ckpt_dir: Path, meta: dict) -> dict:
    """Assemble `clap2_l.npy` `(N, 3, D)` fp16 and `audiobox_aesthetics.npy` `(N, 3, 4)` fp32."""
    want_keys = [it["key"] for it in all_items]
    key_to_row = {k: i for i, k in enumerate(want_keys)}
    N = len(want_keys)

    sample_ck = None
    for p in sorted(ckpt_dir.glob("*.npz")):
        sample_ck = _read_probe_ckpt(p)
        if sample_ck is not None:
            break
    if sample_ck is None:
        if (v2_dir / "clap2_l.npy").exists() and (v2_dir / "audiobox_aesthetics.npy").exists():
            c2 = np.load(v2_dir / "clap2_l.npy", mmap_mode="r")
            aes = np.load(v2_dir / "audiobox_aesthetics.npy", mmap_mode="r")
            if c2.shape[0] == N and aes.shape == (N, 3, 4) and np.isfinite(c2).all() and np.isfinite(aes).all():
                return {"n_items": N, "clap2_dim": int(c2.shape[-1]), "already_assembled": True}
        raise RuntimeError("No valid Phase 6f-Probes checkpoints found")

    c2_dim = int(sample_ck["clap2_l"].shape[-1])
    tmp_dir = v2_dir / ".assemble_p6f_probes_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    mm_c2 = np.lib.format.open_memmap(tmp_dir / "clap2_l.npy", mode="w+", dtype=np.float16, shape=(N, 3, c2_dim))
    mm_aes = np.lib.format.open_memmap(tmp_dir / "audiobox_aesthetics.npy", mode="w+", dtype=np.float32, shape=(N, 3, 4))

    filled = np.zeros(N, dtype=bool)
    for p in sorted(ckpt_dir.glob("*.npz")):
        ck = _read_probe_ckpt(p)
        if not ck:
            continue
        for j, k in enumerate(ck["keys"]):
            row = key_to_row.get(k)
            if row is not None:
                mm_c2[row] = ck["clap2_l"][j].astype(np.float16)
                mm_aes[row] = ck["audiobox_aesthetics"][j].astype(np.float32)
                filled[row] = True

    missing = [want_keys[i] for i in range(N) if not filled[i]]
    if missing:
        raise RuntimeError(f"p6f-probes assembly incomplete: missing {len(missing)}/{N} (e.g. {missing[:3]})")

    if not (np.isfinite(mm_c2).all() and np.isfinite(mm_aes).all()):
        raise RuntimeError("assembled p6f-probes arrays contain NaN/Inf!")

    mm_c2.flush()
    mm_aes.flush()
    del mm_c2, mm_aes

    os.replace(tmp_dir / "clap2_l.npy", v2_dir / "clap2_l.npy")
    os.replace(tmp_dir / "audiobox_aesthetics.npy", v2_dir / "audiobox_aesthetics.npy")
    (v2_dir / "teachers_p6f_probes_meta.json").write_text(
        json.dumps(
            {
                **meta,
                "n_items": N,
                "clap2_model": CLAP2_MODEL_ID,
                "audiobox_model": AUDIOBOX_MODEL_ID,
                "audiobox_axes": list(AUDIOBOX_AXES),
                "clap2_shape": [N, 3, c2_dim],
                "audiobox_shape": [N, 3, 4],
                "rms_norm_dbfs": -16.0,
                "assembled_time": time.time(),
            },
            indent=2,
        )
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"n_items": N, "clap2_dim": c2_dim, "audiobox_dim": 4}


def validate_accel_order(accels: tuple[str, ...]) -> list[tuple[str, str]]:
    """Validate strict accelerator order; strictly rejects L4 / T4 fallback."""
    out: list[tuple[str, str]] = []
    for raw in accels:
        a = raw.strip().upper()
        if not a:
            continue
        if a not in ALLOWED_ACCELS:
            raise ValueError(
                f"disallowed accelerator {a!r}; strictly allowed: {tuple(ALLOWED_ACCELS.keys())} (NO L4/T4 fallback!)"
            )
        out.append((ALLOWED_ACCELS[a], a))
    if not out:
        raise ValueError("empty accelerator priority list")
    return out


def run_p6f_probes_extract(
    bench_dir: Path,
    *,
    session: str = "eigenrhythm-p6f-probes",
    accels: tuple[str, ...] = DEFAULT_ACCEL_ORDER,
    snipe_rounds: int = 5,
    round_backoff_s: int = 25,
    batch_chunks: int = 48,
    ckpt_every: int = 500,
    amp: str = "bf16",
    max_hours: float = 2.0,
) -> dict:
    """Extract CLAP2-L + Audiobox Aesthetics in one named Colab session (`-s eigenrhythm-p6f-probes`)."""
    sess = (session or "").strip()
    if not sess or sess.startswith("-"):
        raise ValueError(f"invalid colab session name: {sess!r}")
    accel_plan = validate_accel_order(accels)

    cfg = load_config()
    v2_dir = bench_dir / "embeddings_v2"
    ckpt_dir = v2_dir / "ckpt_p6f_probes"
    stage = bench_dir / "colab_stage_p6f_probes"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=True, exist_ok=True)

    all_items = build_aligned_manifest(bench_dir)
    done = _scan_done(v2_dir, ckpt_dir)
    todo = [it for it in all_items if it["key"] not in done]
    log.info("p6f-probes manifest: %d remaining / %d total", len(todo), len(all_items))

    if not todo:
        assembled = assemble_p6f_probes(all_items, v2_dir, ckpt_dir, {"resumed_complete": True})
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)
        return assembled

    shards = _pack_bench_shards(bench_dir / "chunks", todo, stage, shard_mb=64)
    (stage / "manifest.json").write_text(json.dumps(todo))
    (stage / "worker_p6f_probes.py").write_text(REMOTE_WORKER_PY)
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
            eff_bc = max(batch_chunks, 72)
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
            "pip install -q 'open_clip_torch>=4.2.1' audiobox_aesthetics soundfile tiktoken > pip.log 2>&1 "
            "|| { tail -50 pip.log; echo FAILED > status; exit 1; }",
            "python -c 'import torch, torchaudio, open_clip, soundfile; from audiobox_aesthetics.infer import initialize_predictor; "
            "print(\"deps ok torch=\", torch.__version__, \"open_clip=\", getattr(open_clip, \"__version__\", \"?\"), "
            "\"cuda=\", torch.cuda.is_available())' || { echo FAILED > status; exit 1; }",
            f"mkdir -p chunks out && cd chunks && for f in {REMOTE}/shard_*.tar; do [ -e \"$f\" ] && tar xf \"$f\" && rm \"$f\"; done && cd {REMOTE}",
            "echo chunks: $(ls chunks | wc -l)",
            f"python {REMOTE}/worker_p6f_probes.py --chunks {REMOTE}/chunks --out {REMOTE}/out "
            f"--manifest {REMOTE}/manifest.json --clap2-model {CLAP2_MODEL_ID} "
            f"--batch-chunks {eff_bc} --ckpt-every {ckpt_every} --amp {amp} --accel-kind {accel_kind} "
            "|| { echo FAILED > status; exit 1; }",
            "echo OK > status",
        ]) + "\n"
        (stage / "run.sh").write_text(script)

        for f in ("manifest.json", "worker_p6f_probes.py", "run.sh"):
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
            for fname in sorted(set(re.findall(r"(?<![.\w-])ckpt_p6f_probes_\d{4}\.npz\b", clean_ls))):
                if fname in downloaded:
                    continue
                dst = ckpt_dir / f"{run_tag}_{fname}"
                try:
                    _colab(cfg, "download", "-s", sess, f"{REMOTE}/out/{fname}", str(dst), timeout=900)
                    ck = _read_probe_ckpt(dst)
                    if ck is not None:
                        downloaded.add(fname)
                        log.info("downloaded & verified %s (%.1f MB)", fname, dst.stat().st_size / 1e6)
                    else:
                        log.warning("downloaded %s failed validation, will retry", fname)
                        dst.unlink(missing_ok=True)
                except Exception as e:  # noqa: BLE001
                    log.warning("download %s failed: %s", fname, str(e)[-200:])

        while True:
            time.sleep(15)
            if time.time() - last_keepalive >= 240:
                try:
                    _colab(cfg, "exec", "-s", sess, input="print('keepalive')\n", check=False, timeout=45)
                except Exception:  # noqa: BLE001
                    pass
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
                    raise RuntimeError(f"remote p6f-probes job failed: {text[-3000:]}")
                sync_outputs()
                break
            if time.time() - t0 > max_hours * 3600:
                raise TimeoutError(f"colab p6f-probes extraction exceeded {max_hours:.1f} h")

        result["vm"] = lines_[0] if lines_ else None
        result["downloaded_ckpts"] = len(downloaded)
        result["remote_log_tail"] = last
        assembled = assemble_p6f_probes(
            all_items,
            v2_dir,
            ckpt_dir,
            {"accel": result.get("accel"), "accel_kind": result.get("accel_kind"), "amp": amp},
        )
        result.update(assembled)
        # Final strict NaN/Inf verification before releasing Colab
        c2_chk = np.load(v2_dir / "clap2_l.npy", mmap_mode="r")
        aes_chk = np.load(v2_dir / "audiobox_aesthetics.npy", mmap_mode="r")
        assert c2_chk.shape[0] == len(all_items) and c2_chk.shape[1] == 3
        assert aes_chk.shape == (len(all_items), 3, 4)
        assert bool(np.isfinite(c2_chk).all()), "clap2_l.npy contains non-finite values!"
        assert bool(np.isfinite(aes_chk).all()), "audiobox_aesthetics.npy contains non-finite values!"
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
        (v2_dir / "colab_p6f_probes_run.json").write_text(json.dumps(result, indent=2))
        log.info(
            "colab p6f-probes finalized: accel=%s cu_spent=%s sessions_after=%s",
            result.get("accel"),
            result.get("cu_spent"),
            result.get("sessions_after"),
        )
    return result


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Extract CLAP2-L + Audiobox Aesthetics on Colab (-s eigenrhythm-p6f-probes)")
    ap.add_argument("--dir", default="data/bench_p6")
    ap.add_argument("--session", default="eigenrhythm-p6f-probes")
    ap.add_argument("--accels", default="H100,G4,A100,V6E1")
    ap.add_argument("--snipe-rounds", type=int, default=5)
    ap.add_argument("--round-backoff-s", type=int, default=25)
    ap.add_argument("--batch-chunks", type=int, default=48)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--amp", default="bf16", choices=("bf16", "fp16", "fp32"))
    args = ap.parse_args()
    accels = tuple(a.strip().upper() for a in args.accels.split(",") if a.strip())
    res = run_p6f_probes_extract(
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
