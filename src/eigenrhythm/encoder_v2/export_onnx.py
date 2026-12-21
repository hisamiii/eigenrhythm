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
    _align_audio_to_static_onnx_frames,
    _build_default_parity_audio_cases,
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
    # Use B=2 dummy input so Dynamo/torch.export never 0/1-specializes the batch dim to static 1
    export_batch = 2 if max(2, int(max_batch)) >= 2 else 1
    dummy_feats = torch.randn(export_batch, n_channels, n_frames, dtype=torch.float32)
    dummy_aux = torch.randn(export_batch, n_frames, 4, dtype=torch.float32)

    out_names = (
        list(raw_model.serving_output_names())
        if hasattr(raw_model, "serving_output_names")
        else list(
            ONNX_V22_OUTPUT_NAMES
            if getattr(raw_model.cfg, "with_acoustic_mrl_head", False)
            else ONNX_V2_OUTPUT_NAMES
        )
    )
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
    proto = onnx.load(str(p), load_external_data=sidecar.exists())
    meta_entries = {
        "contiguous_energy_bands": (
            "true" if bool(getattr(raw_model.cfg, "contiguous_energy_bands", False)) else "false"
        ),
        "arch_version": str(getattr(raw_model.cfg, "arch_version", "unknown")),
    }
    existing_props = {prop.key: prop for prop in proto.metadata_props}
    for mk, mv in meta_entries.items():
        if mk in existing_props:
            existing_props[mk].value = mv
        else:
            prop = proto.metadata_props.add()
            prop.key = mk
            prop.value = mv
    tmp = p.with_name(f".tmp_{p.name}")
    onnx.save_model(proto, str(tmp), save_as_external_data=False)
    os.replace(tmp, p)
    if sidecar.exists():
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


def infer_onnx_contiguous_energy_bands(sess) -> bool:
    """Infer whether an ONNX session expects `contiguous_energy_bands=True` (`v2.2`/`v2.3`) vs legacy bands."""
    try:
        meta = sess.get_modelmeta()
        cmap = getattr(meta, "custom_metadata_map", None) or {}
        if "contiguous_energy_bands" in cmap:
            raw = str(cmap["contiguous_energy_bands"]).strip().lower()
            if raw in ("1", "true", "yes"):
                return True
            if raw in ("0", "false", "no"):
                return False
    except Exception:
        pass
    try:
        out_names = {o.name for o in sess.get_outputs()}
        if "acoustic_mrl_emb" in out_names:
            return True
    except Exception:
        pass
    return False


def run_v2_external_stft_onnx(
    sess,
    audio: np.ndarray | torch.Tensor,
    *,
    contiguous_energy_bands: bool | None = None,
    fft_workers: int = 1,
) -> dict[str, np.ndarray]:
    """Run PocketFFT external-STFT feature extraction + ONNX Runtime inference for all serving heads."""
    use_contig = (
        bool(contiguous_energy_bands)
        if contiguous_energy_bands is not None
        else infer_onnx_contiguous_energy_bands(sess)
    )
    aligned = _align_audio_to_static_onnx_frames(sess, audio)
    feats, aux = extract_stft_features_numpy(
        aligned, contiguous_energy_bands=use_contig, fft_workers=fft_workers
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
    mrl_dims: tuple[int, ...] | None = None,
    intra_threads: int | None = None,
) -> dict[str, dict]:
    """Compare PyTorch `forward_serving` vs PocketFFT External-STFT ONNX across noise, silence, and zero-padded audio."""
    raw_model = getattr(model, "_orig_mod", model).eval().cpu()
    cases = {"custom": test_audio} if test_audio is not None else _build_default_parity_audio_cases(chunk_samples)
    out_names = (
        list(raw_model.serving_output_names())
        if hasattr(raw_model, "serving_output_names")
        else list(
            ONNX_V22_OUTPUT_NAMES
            if getattr(raw_model.cfg, "with_acoustic_mrl_head", False)
            else ONNX_V2_OUTPUT_NAMES
        )
    )
    contiguous_eb = bool(getattr(raw_model.cfg, "contiguous_energy_bands", False))
    sess = _make_ort_session(onnx_path, intra_threads=intra_threads)

    scenario_reports: dict[str, dict[str, dict]] = {}
    for case_name, audio_t in cases.items():
        with torch.no_grad():
            pt_outs = raw_model.forward_serving(audio_t)
        feats_np, aux_np = extract_stft_features_numpy(
            audio_t.numpy(),
            contiguous_energy_bands=contiguous_eb,
        )
        ort_outs = sess.run(out_names, {"feats": feats_np, "aux_stats": aux_np})

        case_rep: dict[str, dict] = {}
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
                if mrl_dims is not None:
                    eff_mrl_dims = tuple(int(d) for d in mrl_dims)
                elif name == "cf_emb":
                    eff_mrl_dims = tuple(int(d) for d in getattr(raw_model.cfg, "mrl_dims", MRL_CF_DIMS))
                else:
                    eff_mrl_dims = tuple(int(d) for d in getattr(raw_model.cfg, "acoustic_mrl_dims", MRL_CF_DIMS))
                mrl_cos: dict[str, float] = {}
                for d in eff_mrl_dims:
                    di = int(d)
                    if 0 < di <= pt_a.shape[-1]:
                        p_pre = pt_a[..., :di]
                        o_pre = ort_a[..., :di]
                        p_pre = p_pre / np.maximum(np.linalg.norm(p_pre, axis=-1, keepdims=True), 1e-8)
                        o_pre = o_pre / np.maximum(np.linalg.norm(o_pre, axis=-1, keepdims=True), 1e-8)
                        c_pre = _cosine_similarity_np(p_pre, o_pre)
                        mrl_cos[f"d{di}"] = round(c_pre, 6)
                        if not (np.isfinite(c_pre) and c_pre >= min_cosine):
                            raise AssertionError(
                                f"ONNX v2 MRL parity failed for {name}[:{di}] [{case_name}] ({onnx_path}): "
                                f"{c_pre:.6f} < {min_cosine}"
                            )
                entry["mrl_cosines"] = mrl_cos
            case_rep[name] = entry
            if not (np.isfinite(cos) and cos >= min_cosine):
                raise AssertionError(
                    f"ONNX v2 parity failed for {name!r} [{case_name}] ({onnx_path}): cosine={cos:.6f} < {min_cosine}"
                )
        scenario_reports[case_name] = case_rep

    report: dict[str, dict] = {}
    for name in out_names:
        worst_cos = min(sr[name]["cosine"] for sr in scenario_reports.values())
        worst_max = max(sr[name]["max_abs_diff"] for sr in scenario_reports.values())
        worst_mean = max(sr[name]["mean_abs_diff"] for sr in scenario_reports.values())
        agg: dict = {
            "cosine": worst_cos,
            "max_abs_diff": worst_max,
            "mean_abs_diff": worst_mean,
            "by_case": {cn: sr[name]["cosine"] for cn, sr in scenario_reports.items()},
        }
        if name in ("cf_emb", "acoustic_mrl_emb"):
            agg["mrl_cosines"] = {
                dk: min(sr[name]["mrl_cosines"][dk] for sr in scenario_reports.values())
                for dk in next(iter(scenario_reports.values()))[name].get("mrl_cosines", {})
            }
        report[name] = agg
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
    "infer_onnx_contiguous_energy_bands",
    "quantize_v2_int8_onnx",
    "run_v2_external_stft_onnx",
    "verify_v2_onnx_parity",
]
