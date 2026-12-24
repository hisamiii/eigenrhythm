#!/usr/bin/env python3
"""Stage-1 vocal-gated Qwen3-ASR-1.7B AuT encoder-only teacher extractor.

Produces static-shape teacher arrays matching `EncoderV3Config`:
  - `vocal_teacher_emb.npy`: `(N_items, teacher_dim)` fp16 (post-cast finiteness checked!)
  - `vocal_teacher_mask.npy`: `(N_items,)` bool (`True` iff continuous gate weight > 0 and finite)
  - `vocal_teacher_weight.npy`: `(N_items,)` float32 continuous `p_vocal` gate in `[0.0, 1.0]`
  - `aut_summary.json`: provenance + coverage + gate distribution stats

Uses a smooth continuous `p_vocal` ramp instead of a brittle binary threshold:
  - `p_vocal <= low`  -> weight `0.0` (instrumental / non-vocal; skip heavy AuT encoder forward!)
  - `p_vocal >= high` -> weight `1.0`
  - `low < p_vocal < high` -> linear ramp `(p_vocal - low) / (high - low)`

Designed with injectable `vad_fn` and `encoder_fn` seams so unit tests run deterministically on CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

DEFAULT_AUT_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_TEACHER_DIM = 1280
DEFAULT_P_VOCAL_LOW = 0.20
DEFAULT_P_VOCAL_HIGH = 0.70


def compute_continuous_vocal_gate(
    p_vocal: np.ndarray | float,
    *,
    low: float = DEFAULT_P_VOCAL_LOW,
    high: float = DEFAULT_P_VOCAL_HIGH,
) -> np.ndarray:
    """Map vocal probability `p_vocal in [0, 1]` to smooth continuous gate weight in `[0, 1]`.

    Fails closed on NaN/Inf or invalid bounds (`low < 0`, `high > 1`, `high <= low`).
    """
    if not (0.0 <= low < high <= 1.0):
        raise ValueError(f"FAIL-CLOSED: invalid vocal gate thresholds low={low}, high={high} (need 0 <= low < high <= 1)")
    arr = np.asarray(p_vocal, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("FAIL-CLOSED: non-finite p_vocal values encountered")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("FAIL-CLOSED: p_vocal values must lie in [0.0, 1.0]")
    w = (arr - float(low)) / float(high - low)
    return np.clip(w, 0.0, 1.0).astype(np.float32)


def safe_cast_fp16(arr: np.ndarray, *, label: str) -> np.ndarray:
    """Cast array to fp16 and verify finiteness AFTER the fp16 cast (fail closed on overflow)."""
    src = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(src).all():
        raise RuntimeError(f"FAIL-CLOSED: non-finite fp32 values in {label} before fp16 cast")
    out = src.astype(np.float16)
    if not np.isfinite(out).all():
        bad = int((~np.isfinite(out)).sum())
        raise RuntimeError(f"FAIL-CLOSED: fp16 overflow produced {bad} non-finite values in {label}")
    return out


def extract_aut_vocal_teachers(
    audio_items: list[tuple[int, np.ndarray]],
    *,
    n_items: int,
    out_dir: Path,
    vad_fn: Callable[[np.ndarray], float],
    encoder_fn: Callable[[list[np.ndarray]], np.ndarray],
    teacher_dim: int = DEFAULT_TEACHER_DIM,
    p_vocal_low: float = DEFAULT_P_VOCAL_LOW,
    p_vocal_high: float = DEFAULT_P_VOCAL_HIGH,
    batch_size: int = 16,
    model_id: str = DEFAULT_AUT_MODEL_ID,
) -> dict[str, Any]:
    """Run vocal-gated AuT extraction in bounded batches and write static-shape memmaps."""
    t0 = time.monotonic()
    if n_items <= 0:
        raise ValueError(f"n_items must be > 0, got {n_items}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "vocal_teacher_emb.npy"
    msk_path = out_dir / "vocal_teacher_mask.npy"
    wgt_path = out_dir / "vocal_teacher_weight.npy"

    emb_mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(n_items, teacher_dim))
    msk_mm = np.lib.format.open_memmap(msk_path, mode="w+", dtype=bool, shape=(n_items,))
    wgt_mm = np.lib.format.open_memmap(wgt_path, mode="w+", dtype=np.float32, shape=(n_items,))
    emb_mm[:] = 0
    msk_mm[:] = False
    wgt_mm[:] = 0.0

    pending_ids: list[int] = []
    pending_wavs: list[np.ndarray] = []
    pending_weights: list[float] = []
    n_gated_skip = 0
    n_extracted = 0

    def _flush() -> None:
        nonlocal n_extracted
        if not pending_ids:
            return
        raw_emb = np.asarray(encoder_fn(pending_wavs), dtype=np.float32)
        if raw_emb.shape != (len(pending_ids), teacher_dim):
            raise RuntimeError(
                f"FAIL-CLOSED: AuT encoder returned shape {raw_emb.shape}, expected {(len(pending_ids), teacher_dim)}"
            )
        # Unit-normalize before fp16 cast to preserve cosine distillation direction & avoid fp16 overflow
        norms = np.linalg.norm(raw_emb, axis=-1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms <= 1e-8):
            raise RuntimeError("FAIL-CLOSED: degenerate/zero-norm AuT teacher embedding detected")
        normed = raw_emb / norms
        emb_f16 = safe_cast_fp16(normed, label="vocal_teacher_emb")
        for j, iid in enumerate(pending_ids):
            emb_mm[iid] = emb_f16[j]
            wgt_mm[iid] = pending_weights[j]
            msk_mm[iid] = True
            n_extracted += 1
        pending_ids.clear()
        pending_wavs.clear()
        pending_weights.clear()

    seen_ids: set[int] = set()
    for iid, wav in audio_items:
        idx = int(iid)
        if not (0 <= idx < n_items):
            raise ValueError(f"FAIL-CLOSED: item id {idx} out of range [0, {n_items})")
        if idx in seen_ids:
            raise ValueError(f"FAIL-CLOSED: duplicate item id {idx}")
        seen_ids.add(idx)

        wav_f = np.asarray(wav, dtype=np.float32)
        if not np.isfinite(wav_f).all():
            raise RuntimeError(f"FAIL-CLOSED: non-finite audio waveform for item id {idx}")

        p_voc = float(vad_fn(wav_f))
        gate_w = float(compute_continuous_vocal_gate(p_voc, low=p_vocal_low, high=p_vocal_high))
        if gate_w <= 0.0:
            wgt_mm[idx] = 0.0
            msk_mm[idx] = False
            n_gated_skip += 1
            continue

        pending_ids.append(idx)
        pending_wavs.append(wav_f)
        pending_weights.append(gate_w)
        if len(pending_ids) >= batch_size:
            _flush()

    _flush()
    for mm in (emb_mm, msk_mm, wgt_mm):
        mm.flush()

    # Final readback finiteness check on stored fp16 arrays
    if not np.isfinite(emb_mm[:]).all():
        raise RuntimeError("FAIL-CLOSED: non-finite value detected in stored vocal_teacher_emb.npy")
    if not np.isfinite(wgt_mm[:]).all():
        raise RuntimeError("FAIL-CLOSED: non-finite value detected in stored vocal_teacher_weight.npy")

    active_w = np.asarray(wgt_mm[msk_mm[:]], dtype=np.float32)
    summary = {
        "status": "completed",
        "model_id": model_id,
        "teacher_dim": int(teacher_dim),
        "n_items": int(n_items),
        "n_seen": len(seen_ids),
        "n_extracted": int(n_extracted),
        "n_gated_skip": int(n_gated_skip),
        "p_vocal_low": float(p_vocal_low),
        "p_vocal_high": float(p_vocal_high),
        "active_weight_mean": float(active_w.mean()) if active_w.size else 0.0,
        "active_weight_min": float(active_w.min()) if active_w.size else 0.0,
        "active_weight_max": float(active_w.max()) if active_w.size else 0.0,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    (out_dir / "aut_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _build_qwen3_aut_encoder_fn(model_id: str, device: str) -> Callable[[list[np.ndarray]], np.ndarray]:
    """Load Qwen3-ASR-1.7B encoder-only hidden states (lazy import so CPU tests stay zero-dep)."""
    import torch
    from transformers import AutoModel, AutoProcessor

    dev = torch.device(device)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()
    enc = getattr(model, "audio_tower", None) or getattr(model, "encoder", None) or model

    def _encode(wavs: list[np.ndarray]) -> np.ndarray:
        mono = [w.mean(axis=0) if w.ndim == 2 else w for w in wavs]
        inputs = processor(audio=mono, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            out = enc(**inputs)
            hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            pooled = hs.float().mean(dim=1)
        return pooled.cpu().numpy()

    return _encode


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-1 vocal-gated Qwen3-ASR-1.7B AuT teacher extractor.")
    p.add_argument("--model-id", type=str, default=DEFAULT_AUT_MODEL_ID)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-items", type=int, default=0)
    p.add_argument("--teacher-dim", type=int, default=DEFAULT_TEACHER_DIM)
    p.add_argument("--p-vocal-low", type=float, default=DEFAULT_P_VOCAL_LOW)
    p.add_argument("--p-vocal-high", type=float, default=DEFAULT_P_VOCAL_HIGH)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--dry-run", action="store_true", help="Print config and exit without loading model.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run",
                    "model_id": args.model_id,
                    "teacher_dim": args.teacher_dim,
                    "p_vocal_low": args.p_vocal_low,
                    "p_vocal_high": args.p_vocal_high,
                    "device": args.device,
                    "out_dir": str(args.out_dir),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    if args.n_items <= 0:
        raise SystemExit("FAIL-CLOSED: --n-items must be > 0 (or pass --dry-run)")
    raise SystemExit(
        "FAIL-CLOSED: audio lake stream input required; wire extract_aut_vocal_teachers(...) with "
        "a decoded lake iterator and VAD scorer (no synthetic fallback allowed)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
