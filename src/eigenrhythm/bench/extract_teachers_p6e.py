"""Stage 2 Colab GPU teacher extractor for Phase 6e (`laion/larger_clap_music` + `m-a-p/MERT-v1-330M`).

Extracts two complementary open music foundation teachers on the existing `30,741` (`10,247 x 3`)
benchmark `.opus` chunks in `data/bench_p6/chunks/` in ONE single named Colab GPU pass:
  1. `laion/larger_clap_music` (HTSAT contrastive audio-text model, 48 kHz, 512-d) -> `clap_music.npy` `(N, 3, 512)` fp16
  2. `m-a-p/MERT-v1-330M` (24-layer RVQ/CQT music foundation model, 24 kHz, 3 layer groups `[4..8], [12..16], [20..24]`)
     -> `mert_330m.npy` `(N, 3, 3, 1024)` fp16 + `mert_330m_std.npy` `(N, 3, 1024)` fp16 (temporal std)

Hard safety invariants:
  - Strictly `-16 dBFS` RMS normalization per chunk before both encoders (loudness-invariant!).
  - Strictly aligned row-for-row to `data/bench_p6/embeddings_v2/keys.json`.
  - ONLY creates and stops its own explicitly named session (`-s eigenrhythm-p6e`) via
    `stop_named_colab_session` inside `finally:` -- NEVER `--all`, NEVER touches foreign sessions.
  - Atomic checkpoint downloads every 500 tracks so preemption never loses progress.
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
from eigenrhythm.config import load_config

log = logging.getLogger(__name__)

ALLOWED_GPUS = ("G4", "A100", "H100", "L4")
CLAP_MODEL_ID = "laion/larger_clap_music"
MERT_MODEL_ID = "m-a-p/MERT-v1-330M"

# Self-contained remote worker script executed on Colab GPU
REMOTE_WORKER_PY = r'''#!/usr/bin/env python3
"""Remote Colab GPU worker for CLAP-music + MERT-v1-330M extraction with -16 dBFS RMS norm."""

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
import torch.nn.functional as F
from transformers import AutoModel, ClapModel, ClapProcessor, Wav2Vec2FeatureExtractor

TARGET_RMS = 10.0 ** (-16.0 / 20.0)  # -16 dBFS exact loudness normalization
SOFT_CLIP_KNEE = 0.85
# Contiguous layer bands covering peak semantic layers 9-11 & 17-19 (preserving 3-group shape for cached .npy compat)
MERT_GROUPS = ((4, 11), (11, 18), (18, 25))  # early/timbre [4..10], mid/semantic [11..17], late [18..24]


def _soft_clip_np(y: np.ndarray, knee: float = SOFT_CLIP_KNEE) -> np.ndarray:
    """Smooth C1 tanh soft-clipper above `knee` so transients saturate strictly inside (-1, 1)."""
    k = float(knee)
    headroom = max(1.0 - k, 1e-4)
    ay = np.abs(y)
    clipped = np.sign(y) * (k + headroom * np.tanh((ay - k) / headroom))
    return np.where(ay > k, clipped, y).astype(np.float32)


def load_opus_mono(path: Path, target_sr: int, max_s: float = 15.0) -> np.ndarray:
    """Decode .opus via ffmpeg/soundfile directly to float32 mono at `target_sr` with -16 dBFS RMS norm."""
    n_want = int(round(target_sr * max_s))
    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if sr != target_sr:
            import torchaudio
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


def decode_batch_48k_24k(paths: list[Path], pool: ThreadPoolExecutor, max_s: float = 15.0) -> tuple[list[np.ndarray], np.ndarray]:
    """Decode full 15s chunks once at 48 kHz (-16 dBFS) and fast-decimate 2x -> 24 kHz for MERT."""
    wavs_48 = list(pool.map(lambda p: load_opus_mono(p, 48000, max_s), paths))
    arr_48 = np.stack(wavs_48, axis=0)  # (B, int(48000 * max_s))
    # Clean anti-aliased 2x resample via torchaudio on CPU/GPU or polyphase average
    t48 = torch.from_numpy(arr_48)
    import torchaudio
    t24 = torchaudio.functional.resample(t48, 48000, 24000)
    return wavs_48, t24.numpy().astype(np.float32)


@torch.no_grad()
def extract_clap_batch(
    model: ClapModel,
    proc: ClapProcessor,
    wavs_48: list[np.ndarray],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> np.ndarray:
    try:
        inp = proc(audios=wavs_48, sampling_rate=48000, return_tensors="pt", padding=True)
    except TypeError:
        inp = proc(audio=wavs_48, sampling_rate=48000, return_tensors="pt", padding=True)
    inp = {k: v.to(device, non_blocking=True) for k, v in inp.items()}
    if amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model.get_audio_features(**inp)
    else:
        out = model.get_audio_features(**inp)
    if not isinstance(out, torch.Tensor):
        out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
    return out.float().cpu().numpy()


@torch.no_grad()
def extract_mert_batch(
    model,
    fe: Wav2Vec2FeatureExtractor,
    wavs_24: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[np.ndarray, np.ndarray]:
    # Standardize each waveform per Wav2Vec2FeatureExtractor convention (zero mean, unit var)
    inp = fe(list(wavs_24), sampling_rate=24000, return_tensors="pt", padding=True)
    pv = inp["input_values"].to(device, non_blocking=True)
    if amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(pv, output_hidden_states=True)
    else:
        out = model(pv, output_hidden_states=True)
    hs = out.hidden_states  # tuple of 25 tensors, each (B, T, 1024)
    g_means = []
    for lo, hi in MERT_GROUPS:
        stk = torch.stack([hs[i].float() for i in range(lo, min(hi, len(hs)))], dim=0).mean(dim=0)  # (B, T, 1024)
        g_means.append(stk.mean(dim=1))  # (B, 1024)
    mert_g = torch.stack(g_means, dim=1).cpu().numpy()  # (B, 3, 1024)
    # Temporal std over mid-to-late layers (12..24) capturing dynamic musical progression
    late_t = torch.stack([hs[i].float() for i in range(12, len(hs))], dim=0).mean(dim=0)  # (B, T, 1024)
    mert_std = late_t.std(dim=1).cpu().numpy()  # (B, 1024)
    return mert_g, mert_std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clap-model", default="laion/larger_clap_music")
    ap.add_argument("--mert-model", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--batch-chunks", type=int, default=48)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--amp", default="bf16", choices=("bf16", "fp16", "fp32"))
    args = ap.parse_args()

    chunks_dir = Path(args.chunks)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(args.manifest).read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.amp]
    if device.type != "cuda":
        amp_dtype = None

    print(f"Loading CLAP={args.clap_model} and MERT={args.mert_model} on {device} amp={args.amp}", flush=True)
    t_load = time.time()
    clap_proc = ClapProcessor.from_pretrained(args.clap_model)
    clap_model = ClapModel.from_pretrained(args.clap_model).to(device).eval()

    mert_fe = Wav2Vec2FeatureExtractor.from_pretrained(args.mert_model, trust_remote_code=True)
    mert_model = AutoModel.from_pretrained(args.mert_model, trust_remote_code=True).to(device).eval()
    print(f"Loaded both teachers in {time.time() - t_load:.1f}s", flush=True)

    pool = ThreadPoolExecutor(max_workers=8)

    # Smoke parity test on first 2 items (6 chunks): AMP vs FP32!
    smoke_paths = [chunks_dir / f for it in items[:2] for f in it["chunks"]]
    sw48, sw24 = decode_batch_48k_24k(smoke_paths, pool)
    c_amp = extract_clap_batch(clap_model, clap_proc, sw48, device, amp_dtype)
    c_fp32 = extract_clap_batch(clap_model, clap_proc, sw48, device, None)
    m_amp, ms_amp = extract_mert_batch(mert_model, mert_fe, sw24, device, amp_dtype)
    m_fp32, ms_fp32 = extract_mert_batch(mert_model, mert_fe, sw24, device, None)

    def _cos(a, b):
        af = a.reshape(-1).astype(np.float64)
        bf = b.reshape(-1).astype(np.float64)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    cos_c = _cos(c_amp, c_fp32)
    cos_m = _cos(m_amp, m_fp32)
    assert np.isfinite(c_amp).all() and np.isfinite(m_amp).all() and np.isfinite(ms_amp).all()
    if cos_m < 0.990:
        print(f"WARN: MERT amp parity {cos_m:.5f} < 0.990; falling back to fp32 for MERT", flush=True)
        mert_amp = None
    else:
        mert_amp = amp_dtype
    if cos_c < 0.990:
        print(f"WARN: CLAP amp parity {cos_c:.5f} < 0.990; falling back to fp32 for CLAP", flush=True)
        clap_amp = None
    else:
        clap_amp = amp_dtype
    print(f"SMOKE OK clap={c_amp.shape} cos={cos_c:.6f} | mert={m_amp.shape} std={ms_amp.shape} cos={cos_m:.6f}", flush=True)

    # Process in slices of `ckpt_every` items, saving atomic checkpoints
    t0 = time.time()
    total = len(items)
    bc = max(3, (args.batch_chunks // 3) * 3)  # multiple of 3 chunks per track
    items_per_batch = bc // 3

    for start in range(0, total, args.ckpt_every):
        end = min(total, start + args.ckpt_every)
        slice_items = items[start:end]
        n_s = len(slice_items)
        keys_s = [it["key"] for it in slice_items]
        clap_arr = np.zeros((n_s, 3, c_amp.shape[-1]), dtype=np.float16)
        mert_arr = np.zeros((n_s, 3, 3, m_amp.shape[-1]), dtype=np.float16)
        mstd_arr = np.zeros((n_s, 3, ms_amp.shape[-1]), dtype=np.float16)

        for b0 in range(0, n_s, items_per_batch):
            b1 = min(n_s, b0 + items_per_batch)
            b_items = slice_items[b0:b1]
            paths = [chunks_dir / f for it in b_items for f in it["chunks"]]
            w48, w24 = decode_batch_48k_24k(paths, pool)
            cb = extract_clap_batch(clap_model, clap_proc, w48, device, clap_amp)
            mb, msb = extract_mert_batch(mert_model, mert_fe, w24, device, mert_amp)
            nb = b1 - b0
            clap_arr[b0:b1] = cb.reshape(nb, 3, -1).astype(np.float16)
            mert_arr[b0:b1] = mb.reshape(nb, 3, 3, -1).astype(np.float16)
            mstd_arr[b0:b1] = msb.reshape(nb, 3, -1).astype(np.float16)

        assert np.isfinite(clap_arr).all() and np.isfinite(mert_arr).all() and np.isfinite(mstd_arr).all()
        ckpt_idx = start // args.ckpt_every
        ckpt_p = out_dir / f"ckpt_p6e_{ckpt_idx:04d}.npz"
        tmp_p = out_dir / f".tmp_ckpt_p6e_{ckpt_idx:04d}.npz"
        np.savez(
            tmp_p,
            keys=np.array(keys_s),
            clap_music=clap_arr,
            mert_330m=mert_arr,
            mert_330m_std=mstd_arr,
        )
        os.replace(tmp_p, ckpt_p)
        el = time.time() - t0
        rate = end / max(el, 1e-3)
        eta = (total - end) / max(rate, 1e-3)
        print(f"PROGRESS {end}/{total} ({100.0*end/total:.1f}%) rate={rate:.1f} tracks/s eta={eta/60:.1f}m ckpt={ckpt_p.name}", flush=True)
        gc.collect()

    pool.shutdown(wait=True)
    print(f"ALL DONE {total} tracks in {(time.time() - t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
'''


def _read_p6e_ckpt(path: Path) -> dict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            req = {"keys", "clap_music", "mert_330m", "mert_330m_std"}
            if not req.issubset(d.files):
                return None
            keys = d["keys"].tolist()
            clap = np.array(d["clap_music"])
            mert = np.array(d["mert_330m"])
            mstd = np.array(d["mert_330m_std"])
        if len(keys) != clap.shape[0] or len(keys) != mert.shape[0] or len(keys) != mstd.shape[0]:
            return None
        if len(keys) and not (np.isfinite(clap).all() and np.isfinite(mert).all() and np.isfinite(mstd).all()):
            log.warning("non-finite values in %s; ignoring", path)
            return None
        return {"keys": keys, "clap_music": clap, "mert_330m": mert, "mert_330m_std": mstd}
    except Exception as e:  # noqa: BLE001
        log.warning("could not read %s (%s); ignoring", path, e)
        return None


def build_aligned_manifest(bench_dir: Path) -> list[dict]:
    """Build manifest aligned strictly to `embeddings_v2/keys.json` (10,247 tracks)."""
    v2_dir = bench_dir / "embeddings_v2"
    keys = json.loads((v2_dir / "keys.json").read_text())
    chunks_dir = bench_dir / "chunks"
    items: list[dict] = []
    for k in keys:
        tid = int(k.split(":")[1])
        ch = [f"b{tid:06d}_{c}.opus" for c in range(3)]
        if not all((chunks_dir / f).exists() for f in ch):
            raise FileNotFoundError(f"Missing chunk for {k}: {ch}")
        items.append({"key": k, "track_id": tid, "chunks": ch})
    return items


def _scan_done(v2_dir: Path, ckpt_dir: Path) -> set[str]:
    done: set[str] = set()
    if (
        (v2_dir / "clap_music.npy").exists()
        and (v2_dir / "mert_330m.npy").exists()
        and (v2_dir / "mert_330m_std.npy").exists()
    ):
        try:
            keys = json.loads((v2_dir / "keys.json").read_text())
            c = np.load(v2_dir / "clap_music.npy", mmap_mode="r")
            m = np.load(v2_dir / "mert_330m.npy", mmap_mode="r")
            if c.shape[0] == len(keys) and m.shape[0] == len(keys):
                done.update(keys)
        except Exception:  # noqa: BLE001
            pass
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("*.npz")):
            ck = _read_p6e_ckpt(p)
            if ck:
                done.update(ck["keys"])
    return done


def assemble_p6e_teachers(all_items: list[dict], v2_dir: Path, ckpt_dir: Path, meta: dict) -> dict:
    """Assemble `clap_music.npy`, `mert_330m.npy`, and `mert_330m_std.npy` aligned to `keys.json`."""
    want_keys = [it["key"] for it in all_items]
    key_to_row = {k: i for i, k in enumerate(want_keys)}
    N = len(want_keys)

    # Probe shapes from first valid checkpoint
    sample_ck = None
    for p in sorted(ckpt_dir.glob("*.npz")):
        sample_ck = _read_p6e_ckpt(p)
        if sample_ck is not None:
            break
    if sample_ck is None:
        if (v2_dir / "clap_music.npy").exists() and (v2_dir / "mert_330m.npy").exists():
            return {"n_items": N, "already_assembled": True}
        raise RuntimeError("No valid Phase 6e teacher checkpoints found")

    c_dim = sample_ck["clap_music"].shape[-1]
    m_dim = sample_ck["mert_330m"].shape[-1]

    tmp_dir = v2_dir / ".assemble_p6e_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    mm_c = np.lib.format.open_memmap(tmp_dir / "clap_music.npy", mode="w+", dtype=np.float16, shape=(N, 3, c_dim))
    mm_m = np.lib.format.open_memmap(tmp_dir / "mert_330m.npy", mode="w+", dtype=np.float16, shape=(N, 3, 3, m_dim))
    mm_s = np.lib.format.open_memmap(tmp_dir / "mert_330m_std.npy", mode="w+", dtype=np.float16, shape=(N, 3, m_dim))

    filled = np.zeros(N, dtype=bool)
    for p in sorted(ckpt_dir.glob("*.npz")):
        ck = _read_p6e_ckpt(p)
        if not ck:
            continue
        for j, k in enumerate(ck["keys"]):
            row = key_to_row.get(k)
            if row is not None:
                mm_c[row] = ck["clap_music"][j].astype(np.float16)
                mm_m[row] = ck["mert_330m"][j].astype(np.float16)
                mm_s[row] = ck["mert_330m_std"][j].astype(np.float16)
                filled[row] = True

    missing = [want_keys[i] for i in range(N) if not filled[i]]
    if missing:
        raise RuntimeError(f"p6e teacher assembly incomplete: missing {len(missing)}/{N} (e.g. {missing[:3]})")

    for mm in (mm_c, mm_m, mm_s):
        mm.flush()
    del mm_c, mm_m, mm_s

    for nm in ("clap_music.npy", "mert_330m.npy", "mert_330m_std.npy"):
        os.replace(tmp_dir / nm, v2_dir / nm)
    (v2_dir / "teachers_p6e_meta.json").write_text(
        json.dumps(
            {
                **meta,
                "n_items": N,
                "clap_model": CLAP_MODEL_ID,
                "mert_model": MERT_MODEL_ID,
                "clap_shape": [N, 3, int(c_dim)],
                "mert_shape": [N, 3, 3, int(m_dim)],
                "mert_std_shape": [N, 3, int(m_dim)],
                "rms_norm_dbfs": -16.0,
                "assembled_time": time.time(),
            },
            indent=2,
        )
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"n_items": N, "clap_dim": int(c_dim), "mert_dim": int(m_dim)}


def run_p6e_teacher_extract(
    bench_dir: Path,
    *,
    session: str = "eigenrhythm-p6e",
    gpus: tuple[str, ...] = ("G4", "A100", "H100", "L4"),
    batch_chunks: int = 48,
    ckpt_every: int = 500,
    amp: str = "bf16",
    max_hours: float = 2.0,
) -> dict:
    """Extract CLAP-music + MERT-v1-330M on a single named Colab session `-s eigenrhythm-p6e`."""
    sess = (session or "").strip()
    if not sess or sess.startswith("-"):
        raise ValueError(f"invalid colab session name: {sess!r}")
    req_gpus = [g for g in gpus if g in ALLOWED_GPUS]
    if not req_gpus:
        raise ValueError(f"gpus must be subset of {ALLOWED_GPUS}; got {gpus!r}")

    cfg = load_config()
    v2_dir = bench_dir / "embeddings_v2"
    ckpt_dir = v2_dir / "ckpt_p6e"
    stage = bench_dir / "colab_stage_p6e"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=True, exist_ok=True)

    all_items = build_aligned_manifest(bench_dir)
    done = _scan_done(v2_dir, ckpt_dir)
    todo = [it for it in all_items if it["key"] not in done]
    log.info("p6e teacher manifest: %d remaining / %d total", len(todo), len(all_items))

    if not todo:
        assembled = assemble_p6e_teachers(all_items, v2_dir, ckpt_dir, {"resumed_complete": True})
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)
        return assembled

    shards = _pack_bench_shards(bench_dir / "chunks", todo, stage, shard_mb=64)
    (stage / "manifest.json").write_text(json.dumps(todo))
    (stage / "worker_p6e.py").write_text(REMOTE_WORKER_PY)
    total_mb = sum(s.stat().st_size for s in shards) / 1e6

    bal0, _ = colab_balance(cfg)
    t0 = time.time()
    result: dict = {
        "session": sess,
        "items_total": len(all_items),
        "todo": len(todo),
        "upload_mb": round(total_mb, 1),
        "amp": amp,
    }

    try:
        allocated = False
        last_err = None
        fast_gpus = [g for g in req_gpus if g in ("G4", "A100", "H100")]
        fallback_gpus = [g for g in req_gpus if g not in ("G4", "A100", "H100")]
        for idx_g, g in enumerate(fast_gpus + fallback_gpus):
            try:
                _colab(cfg, "new", "-s", sess, "--gpu", g, timeout=240)
                result["gpu"] = g
                allocated = True
                break
            except RuntimeError as e:
                last_err = e
                log.warning("alloc try %d: could not allocate %s: %s", idx_g + 1, g, str(e)[-160:])
                stop_named_colab_session(cfg, sess)
        if not allocated:
            raise RuntimeError(f"no accelerator available from {req_gpus}: {last_err}")

        eff_bc = min(batch_chunks, 36) if result.get("gpu") == "L4" else batch_chunks
        result["batch_chunks"] = eff_bc

        script = "\n".join([
            "#!/bin/bash",
            f"mkdir {REMOTE}/lock 2>/dev/null || exit 0",
            f"cd {REMOTE}",
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
            "pip install -q 'transformers>=4.40,<5' nnAudio soundfile einops > pip.log 2>&1 || { tail -40 pip.log; echo FAILED > status; exit 1; }",
            "python -c 'import torch, torchaudio, transformers, nnAudio, soundfile; print(\"deps ok torch=\", torch.__version__, \"tf=\", transformers.__version__, \"cuda=\", torch.cuda.is_available())' || { echo FAILED > status; exit 1; }",
            f"mkdir -p chunks out && cd chunks && for f in {REMOTE}/shard_*.tar; do [ -e \"$f\" ] && tar xf \"$f\" && rm \"$f\"; done && cd {REMOTE}",
            "echo chunks: $(ls chunks | wc -l)",
            f"python {REMOTE}/worker_p6e.py --chunks {REMOTE}/chunks --out {REMOTE}/out --manifest {REMOTE}/manifest.json "
            f"--clap-model {CLAP_MODEL_ID} --mert-model {MERT_MODEL_ID} --batch-chunks {eff_bc} --ckpt-every {ckpt_every} --amp {amp} "
            "|| { echo FAILED > status; exit 1; }",
            "echo OK > status",
        ]) + "\n"
        (stage / "run.sh").write_text(script)

        for f in ("manifest.json", "worker_p6e.py", "run.sh"):
            _colab(cfg, "upload", "-s", sess, str(stage / f), f"{REMOTE}/{f}", timeout=600)

        def up(s: Path):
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
            for fname in sorted(set(re.findall(r"(?<![.\w-])ckpt_p6e_\d{4}\.npz\b", clean_ls))):
                if fname in downloaded:
                    continue
                dst = ckpt_dir / f"{run_tag}_{fname}"
                try:
                    _colab(cfg, "download", "-s", sess, f"{REMOTE}/out/{fname}", str(dst), timeout=900)
                    ck = _read_p6e_ckpt(dst)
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
                    raise RuntimeError(f"remote p6e teacher job failed: {text[-2500:]}")
                sync_outputs()
                break
            if time.time() - t0 > max_hours * 3600:
                raise TimeoutError(f"colab p6e teacher extraction exceeded {max_hours:.1f} h")

        result["vm"] = lines_[0] if lines_ else None
        result["downloaded_ckpts"] = len(downloaded)
        result["remote_log_tail"] = last
        assembled = assemble_p6e_teachers(all_items, v2_dir, ckpt_dir, {"gpu": result.get("gpu"), "amp": amp})
        result.update(assembled)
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
        (v2_dir / "colab_p6e_teachers_run.json").write_text(json.dumps(result, indent=2))
        log.info("colab p6e finalized: gpu=%s cu_spent=%s sessions_after=%s", result.get("gpu"), result.get("cu_spent"), result.get("sessions_after"))
    return result


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Extract CLAP-music + MERT-330M on Colab (-s eigenrhythm-p6e)")
    ap.add_argument("--dir", default="data/bench_p6")
    ap.add_argument("--session", default="eigenrhythm-p6e")
    ap.add_argument("--gpus", default="G4,A100,H100,L4")
    ap.add_argument("--batch-chunks", type=int, default=48)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--amp", default="bf16", choices=("bf16", "fp16", "fp32"))
    args = ap.parse_args()
    gpus = tuple(g.strip().upper() for g in args.gpus.split(",") if g.strip())
    res = run_p6e_teacher_extract(
        Path(args.dir),
        session=args.session,
        gpus=gpus,
        batch_chunks=args.batch_chunks,
        ckpt_every=args.ckpt_every,
        amp=args.amp,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
