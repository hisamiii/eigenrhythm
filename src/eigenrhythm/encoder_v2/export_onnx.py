"""External-STFT ONNX Export (FP32 / FP16 / Dynamic INT8) & Parity Verification for `EncoderV2Base`.

Exports `EncoderV2Base` strictly in external-STFT serving mode:
  - **Zero learned frontend parameters** (asserted before export).
  - **Zero teacher heads** (only the 8 serving tensors: `stream_compact`, `stem_active`,
    `mulan_emb`, `clap2_emb`, `mert_emb`, `cf_emb`, `dynamics_16`, `trajectory`).
  - **Exact PocketFFT parity** against PyTorch `forward_serving`, including MRL `[64, 128, 256]`
    prefix parity on `cf_emb` across FP32, FP16-weight, and per-channel symmetric INT8 (`QInt8`).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.encoder_v1.export_onnx import (
    _cosine_similarity_np,
    _file_size_mb,
    _make_ort_session,
    convert_fp32_to_fp16_weights_onnx,
    quantize_dynamic_int8_onnx,
)
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, HOP_LENGTH, extract_stft_features_numpy
from eigenrhythm.encoder_v2.model import (
    MRL_CF_DIMS,
    ONNX_V22_OUTPUT_NAMES,
    ONNX_V2_INPUT_NAMES,
    ONNX_V2_OUTPUT_NAMES,
    EncoderV2Base,
    EncoderV2BaseServingWrapper,
)


def export_v2_fp32_onnx(
    model: EncoderV2Base,
    out_path: str | Path,
    *,
    chunk_samples: int = CHUNK_SAMPLES,
    n_frames: int | None = None,
    opset: int = 18,
    max_batch: int = 32,
) -> Path:
    """Export `EncoderV2Base` external-STFT serving graph to a single self-contained FP32 ONNX."""
    import onnx

    raw_model = getattr(model, "_orig_mod", model)
    n_frontend_params = sum(p.numel() for p in raw_model.frontend.parameters())
    if n_frontend_params != 0:
        raise AssertionError(f"Expected 0 learned frontend parameters, found {n_frontend_params}")

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Save original training/drop state and restore cleanly after export
    was_training = raw_model.training
    orig_drop = raw_model.drop_ratio
    raw_model.eval().cpu()
    raw_model.set_drop_ratio(0.0)
    wrapper = EncoderV2BaseServingWrapper(raw_model, external_stft=True).eval()

    if n_frames is None:
        hop = int(raw_model.cfg.hop_length) if hasattr(raw_model, "cfg") else HOP_LENGTH
        n_frames = int(chunk_samples) // hop
    n_channels = int(raw_model.frontend.out_channels)
    dummy_feats = torch.randn(1, n_channels, n_frames, dtype=torch.float32)
    dummy_aux = torch.randn(1, n_frames, 4, dtype=torch.float32)

    out_names = list(ONNX_V22_OUTPUT_NAMES if getattr(raw_model.cfg, "with_acoustic_mrl_head", False) else ONNX_V2_OUTPUT_NAMES)
    batch_dim = torch.export.Dim("batch", min=1, max=max(2, int(max_batch)))
    try:
        torch.onnx.export(
            wrapper,
            (dummy_feats, dummy_aux),
            str(p),
            opset_version=opset,
            input_names=list(ONNX_V2_INPUT_NAMES),
            output_names=out_names,
            dynamic_shapes={"x": {0: batch_dim}, "aux_stats": {0: batch_dim}},
            dynamo=True,
            external_data=False,
        )
    finally:
        raw_model.set_drop_ratio(orig_drop)
        if was_training:
            raw_model.train()

    sidecar = p.with_name(p.name + ".data")
    if sidecar.exists():
        proto = onnx.load(str(p), load_external_data=True)
        tmp = p.with_name(f".tmp_{p.name}")
        onnx.save_model(proto, str(tmp), save_as_external_data=False)
        os.replace(tmp, p)
        sidecar.unlink(missing_ok=True)
    return p


def convert_v2_fp16_onnx(
    fp32_path: str | Path,
    fp16_path: str | Path,
    *,
    min_elements: int = 1024,
) -> Path:
    """Convert large FP32 weight initializers to IEEE FP16 + Cast-to-FP32 nodes."""
    return convert_fp32_to_fp16_weights_onnx(fp32_path, fp16_path, min_elements=min_elements)


def quantize_v2_int8_onnx(
    fp32_path: str | Path,
    int8_path: str | Path,
    *,
    op_types: list[str] | None = None,
    per_channel: bool = True,
) -> Path:
    """Apply per-channel symmetric dynamic INT8 quantization (`QInt8`) to `MatMul`/`Gemm` ops."""
    return quantize_dynamic_int8_onnx(
        fp32_path,
        int8_path,
        op_types=op_types or ["MatMul", "Gemm"],
        per_channel=per_channel,
    )


def run_v2_external_stft_onnx(
    sess,
    audio: np.ndarray | torch.Tensor,
    *,
    contiguous_energy_bands: bool = False,
    fft_workers: int = 1,
) -> dict[str, np.ndarray]:
    """Run PocketFFT external-STFT feature extraction + ONNX Runtime inference for all serving heads."""
    feats, aux = extract_stft_features_numpy(
        audio, contiguous_energy_bands=contiguous_energy_bands, fft_workers=fft_workers
    )
    out_names = [o.name for o in sess.get_outputs()] or list(ONNX_V2_OUTPUT_NAMES)
    outs = sess.run(out_names, {"feats": feats, "aux_stats": aux})
    return dict(zip(out_names, outs))


def verify_v2_onnx_parity(
    model: EncoderV2Base,
    onnx_path: str | Path,
    *,
    test_audio: torch.Tensor | None = None,
    chunk_samples: int = CHUNK_SAMPLES,
    min_cosine: float = 0.999,
    mrl_dims: tuple[int, ...] = MRL_CF_DIMS,
    intra_threads: int | None = None,
) -> dict[str, dict]:
    """Compare PyTorch `forward_serving` vs PocketFFT External-STFT ONNX across all 8 serving outputs + MRL."""
    raw_model = getattr(model, "_orig_mod", model).eval().cpu()
    if test_audio is None:
        gen = torch.Generator().manual_seed(42)
        test_audio = torch.randn(1, 2, chunk_samples, generator=gen, dtype=torch.float32)

    out_names = list(ONNX_V22_OUTPUT_NAMES if getattr(raw_model.cfg, "with_acoustic_mrl_head", False) else ONNX_V2_OUTPUT_NAMES)
    with torch.no_grad():
        pt_outs = raw_model.forward_serving(test_audio)
    feats_np, aux_np = extract_stft_features_numpy(
        test_audio.numpy(),
        contiguous_energy_bands=bool(getattr(raw_model.cfg, "contiguous_energy_bands", False)),
    )
    sess = _make_ort_session(onnx_path, intra_threads=intra_threads)
    ort_outs = sess.run(out_names, {"feats": feats_np, "aux_stats": aux_np})

    report: dict[str, dict] = {}
    for name, pt_t, ort_a in zip(out_names, pt_outs, ort_outs):
        pt_a = pt_t.numpy()
        cos = _cosine_similarity_np(pt_a, ort_a)
        max_abs = float(np.max(np.abs(pt_a - ort_a)))
        mean_abs = float(np.mean(np.abs(pt_a - ort_a)))
        entry: dict = {
            "cosine": round(cos, 6),
            "max_abs_diff": round(max_abs, 6),
            "mean_abs_diff": round(mean_abs, 6),
        }
        if name in ("cf_emb", "acoustic_mrl_emb"):
            mrl_cos: dict[str, float] = {}
            for d in mrl_dims:
                di = int(d)
                if 0 < di <= pt_a.shape[-1]:
                    p_pre = pt_a[..., :di]
                    o_pre = ort_a[..., :di]
                    p_pre = p_pre / np.maximum(np.linalg.norm(p_pre, axis=-1, keepdims=True), 1e-8)
                    o_pre = o_pre / np.maximum(np.linalg.norm(o_pre, axis=-1, keepdims=True), 1e-8)
                    c_pre = _cosine_similarity_np(p_pre, o_pre)
                    mrl_cos[f"d{di}"] = round(c_pre, 6)
                    if c_pre < min_cosine:
                        raise AssertionError(
                            f"ONNX v2 MRL parity failed for cf_emb[:{di}] ({onnx_path}): {c_pre:.6f} < {min_cosine}"
                        )
            entry["mrl_cosines"] = mrl_cos
        report[name] = entry
        if cos < min_cosine:
            raise AssertionError(
                f"ONNX v2 parity failed for {name!r} ({onnx_path}): cosine={cos:.6f} < {min_cosine}"
            )
    return report


def export_v2_all_variants(
    model: EncoderV2Base,
    out_dir: str | Path,
    *,
    stem_name: str = "encoder_v2_base",
    chunk_samples: int = CHUNK_SAMPLES,
    export_fp16: bool = True,
    export_int8: bool = True,
    verify: bool = True,
    min_cosine_fp32: float = 0.9999,
    min_cosine_fp16: float = 0.999,
    min_cosine_int8: float = 0.995,
) -> dict[str, dict]:
    """Export FP32, optional FP16-weights, and optional dynamic INT8 ONNX with parity reports."""
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    fp32_p = export_v2_fp32_onnx(model, out_d / f"{stem_name}_fp32.onnx", chunk_samples=chunk_samples)
    summary["fp32"] = {
        "path": str(fp32_p),
        "size_mb": _file_size_mb(fp32_p),
        "parity": verify_v2_onnx_parity(model, fp32_p, chunk_samples=chunk_samples, min_cosine=min_cosine_fp32)
        if verify
        else {},
    }
    if export_fp16:
        fp16_p = convert_v2_fp16_onnx(fp32_p, out_d / f"{stem_name}_fp16.onnx")
        summary["fp16"] = {
            "path": str(fp16_p),
            "size_mb": _file_size_mb(fp16_p),
            "parity": verify_v2_onnx_parity(model, fp16_p, chunk_samples=chunk_samples, min_cosine=min_cosine_fp16)
            if verify
            else {},
        }
    if export_int8:
        int8_p = quantize_v2_int8_onnx(fp32_p, out_d / f"{stem_name}_int8.onnx")
        summary["int8"] = {
            "path": str(int8_p),
            "size_mb": _file_size_mb(int8_p),
            "parity": verify_v2_onnx_parity(model, int8_p, chunk_samples=chunk_samples, min_cosine=min_cosine_int8)
            if verify
            else {},
        }
    return summary


__all__ = [
    "ONNX_V2_INPUT_NAMES",
    "ONNX_V2_OUTPUT_NAMES",
    "convert_v2_fp16_onnx",
    "export_v2_all_variants",
    "export_v2_fp32_onnx",
    "quantize_v2_int8_onnx",
    "run_v2_external_stft_onnx",
    "verify_v2_onnx_parity",
]
