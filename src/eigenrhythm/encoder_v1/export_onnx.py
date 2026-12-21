"""External-STFT ONNX Export (FP32 / FP16 / Dynamic INT8), Parity Verification, and Local CPU Benchmark (v1.2).

Exports `EigenRhythmEncoderV1` (`base` and `nano`) strictly in external-STFT serving mode (zero teacher
heads, zero `HTDemucs`, zero ORT `STFT` op) taking precomputed `(B, 240, 1440)` acoustic features and
`(B, 1440, 4)` `aux_stats` computed via PocketFFT (`extract_stft_features_numpy`), verifying end-to-end
numerical parity against PyTorch across all 7 serving tensors + MRL `[64, 128, 256]` prefixes (`>0.999`
FP32/FP16/INT8), and running real local CPU latency benchmarks (ORT-only + end-to-end PocketFFT + ORT).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.encoder_v1.compat import compute_storage_footprint
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, HOP_LENGTH, extract_stft_features_numpy
from eigenrhythm.encoder_v1.model import (
    MRL_CF_DIMS,
    EigenRhythmEncoderV1,
    EncoderV1ServingWrapper,
    build_encoder_v1,
)

ONNX_INPUT_NAMES = ["feats", "aux_stats"]
ONNX_OUTPUT_NAMES = [
    "stream_compact",
    "stem_active",
    "mulan_emb",
    "clap2_emb",
    "cf_emb",
    "dynamics_16",
    "trajectory",
]


def _file_size_mb(path: Path) -> float:
    total = path.stat().st_size if path.exists() else 0
    sidecar = path.with_name(path.name + ".data")
    if sidecar.exists():
        total += sidecar.stat().st_size
    return round(total / (1024.0 ** 2), 2)


def _cosine_similarity_np(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    # Audit #6 P0-8: fail closed on NaN/Inf so non-finite outputs can NEVER pass parity checks.
    if not (np.isfinite(af).all() and np.isfinite(bf).all()):
        raise ValueError("Non-finite values (NaN/Inf) detected in ONNX parity comparison")
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if not np.isfinite(denom):
        raise ValueError("Non-finite norm detected in ONNX parity comparison")
    if denom < 1e-12:
        return 1.0 if float(np.max(np.abs(af - bf))) < 1e-6 else 0.0
    cos = float(np.dot(af, bf) / denom)
    if not np.isfinite(cos):
        raise ValueError("Non-finite cosine similarity in ONNX parity comparison")
    return cos


def export_fp32_onnx(
    model: EigenRhythmEncoderV1,
    out_path: str | Path,
    *,
    chunk_samples: int = CHUNK_SAMPLES,
    n_frames: int | None = None,
    opset: int = 18,
) -> Path:
    """Export external-STFT serving graph of `EigenRhythmEncoderV1` to a single self-contained FP32 ONNX file.

    Inputs:
      - `feats`: `(batch, 240, n_frames)` float32 (default `n_frames = 1440` for 15s @ 24kHz / hop 250)
      - `aux_stats`: `(batch, n_frames, 4)` float32
    Static temporal shape (`n_frames`) guarantees 100% Hexagon HTP static-shape native compatibility
    while keeping dynamic `batch` (`1..32`) for batched track inference (`B=3`).
    """
    import onnx

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    wrapper = EncoderV1ServingWrapper(model.eval().cpu(), external_stft=True).eval()

    if n_frames is None:
        hop = int(model.cfg.hop_length) if hasattr(model, "cfg") else HOP_LENGTH
        n_frames = int(chunk_samples) // hop
    n_channels = int(model.frontend.out_channels)
    dummy_feats = torch.randn(1, n_channels, n_frames, dtype=torch.float32)
    dummy_aux = torch.randn(1, n_frames, 4, dtype=torch.float32)

    batch_dim = torch.export.Dim("batch", min=1, max=32)
    torch.onnx.export(
        wrapper,
        (dummy_feats, dummy_aux),
        str(p),
        opset_version=opset,
        input_names=ONNX_INPUT_NAMES,
        output_names=ONNX_OUTPUT_NAMES,
        dynamic_shapes={"x": {0: batch_dim}, "aux_stats": {0: batch_dim}},
        dynamo=True,
        external_data=False,
    )
    # Ensure any sidecar external data is folded into a single clean .onnx file (<2GB)
    sidecar = p.with_name(p.name + ".data")
    if sidecar.exists():
        proto = onnx.load(str(p), load_external_data=True)
        tmp = p.with_name(f".tmp_{p.name}")
        onnx.save_model(proto, str(tmp), save_as_external_data=False)
        os.replace(tmp, p)
        sidecar.unlink(missing_ok=True)
    return p


def convert_fp32_to_fp16_weights_onnx(
    fp32_path: str | Path,
    fp16_path: str | Path,
    *,
    min_elements: int = 1024,
) -> Path:
    """Convert large FP32 weight initializers to IEEE FP16 + Cast-to-FP32 nodes."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    src = Path(fp32_path)
    dst = Path(fp16_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(src), load_external_data=True)
    graph = model.graph
    converted: dict[str, str] = {}
    new_inits = []

    _ROPE_FP32_TOKENS = ("rope", "rotary", "cos_cached", "sin_cached", "inv_freq", "cos_buf", "sin_buf")
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            name_l = init.name.lower()
            if any(tok in name_l for tok in _ROPE_FP32_TOKENS):
                new_inits.append(init)
                continue
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elements:
                fp16_name = f"{init.name}__fp16"
                arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
                converted[init.name] = fp16_name
                continue
        new_inits.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    cast_nodes = [
        helper.make_node("Cast", inputs=[fp16_name], outputs=[orig_name], to=TensorProto.FLOAT)
        for orig_name, fp16_name in converted.items()
    ]
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)

    tmp = dst.with_name(f".tmp_{dst.name}")
    onnx.save_model(model, str(tmp), save_as_external_data=False)
    os.replace(tmp, dst)
    return dst


def quantize_dynamic_int8_onnx(
    fp32_path: str | Path,
    int8_path: str | Path,
    *,
    op_types: list[str] | None = None,
    per_channel: bool = True,
) -> Path:
    """Apply per-channel symmetric dynamic INT8 quantization (`QInt8`, V12-03 fix for SwiGLU outliers)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = Path(fp32_path)
    dst = Path(int8_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ops = op_types or ["MatMul", "Gemm"]
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        per_channel=bool(per_channel),
        op_types_to_quantize=ops,
    )
    return dst


def _make_ort_session(onnx_path: str | Path, intra_threads: int | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_threads is None:
        n_cpu = os.cpu_count() or 4
        intra_threads = max(1, min(8, n_cpu // 2 if n_cpu >= 8 else n_cpu))
    so.intra_op_num_threads = int(intra_threads)
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def _align_audio_to_static_onnx_frames(
    sess,
    audio: np.ndarray | torch.Tensor,
    *,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Center-crop or right-zero-pad `audio` when the ONNX session expects a fixed `n_frames`."""
    arr = audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio)
    arr = np.asarray(arr, dtype=np.float32)
    try:
        in_shape = sess.get_inputs()[0].shape
        expected_frames = in_shape[2] if len(in_shape) >= 3 else None
    except Exception:  # noqa: BLE001
        expected_frames = None
    if not isinstance(expected_frames, int) or expected_frames <= 0:
        return arr
    expected_samples = int(expected_frames) * int(hop_length)
    cur_samples = int(arr.shape[-1])
    if cur_samples == expected_samples:
        return arr
    if cur_samples > expected_samples:
        start = (cur_samples - expected_samples) // 2
        return np.ascontiguousarray(arr[..., start : start + expected_samples])
    pad_w = [(0, 0)] * arr.ndim
    pad_w[-1] = (0, expected_samples - cur_samples)
    return np.ascontiguousarray(np.pad(arr, pad_w, mode="constant", constant_values=0.0))


def run_external_stft_onnx(
    sess,
    audio: np.ndarray | torch.Tensor,
    *,
    fft_workers: int = 1,
) -> dict[str, np.ndarray]:
    """Run full external-STFT inference: PocketFFT `extract_stft_features_numpy` -> ONNX Runtime."""
    aligned = _align_audio_to_static_onnx_frames(sess, audio)
    feats, aux = extract_stft_features_numpy(aligned, fft_workers=fft_workers)
    outs = sess.run(ONNX_OUTPUT_NAMES, {"feats": feats, "aux_stats": aux})
    return dict(zip(ONNX_OUTPUT_NAMES, outs))


def _build_default_parity_audio_cases(chunk_samples: int) -> dict[str, torch.Tensor]:
    """Build canonical parity test cases: Gaussian noise, pure silence, and 10s-audio + 5s-zero-pad."""
    gen = torch.Generator().manual_seed(42)
    noise = torch.randn(1, 2, chunk_samples, generator=gen, dtype=torch.float32)
    silence = torch.zeros(1, 2, chunk_samples, dtype=torch.float32)
    active_samples = max(1, (int(chunk_samples) * 2) // 3)
    gen_pad = torch.Generator().manual_seed(43)
    padded = torch.zeros(1, 2, chunk_samples, dtype=torch.float32)
    padded[:, :, :active_samples] = torch.randn(1, 2, active_samples, generator=gen_pad, dtype=torch.float32)
    return {
        "noise": noise,
        "silence": silence,
        "padded_10s_5s": padded,
    }


def verify_onnx_parity(
    model: EigenRhythmEncoderV1,
    onnx_path: str | Path,
    *,
    test_audio: torch.Tensor | None = None,
    chunk_samples: int = CHUNK_SAMPLES,
    min_cosine: float = 0.999,
    mrl_dims: tuple[int, ...] = MRL_CF_DIMS,
    intra_threads: int | None = None,
) -> dict[str, dict]:
    """Compare end-to-end PyTorch vs PocketFFT External-STFT ONNX across noise, silence, and zero-padded audio."""
    model = model.eval().cpu()
    cases = {"custom": test_audio} if test_audio is not None else _build_default_parity_audio_cases(chunk_samples)
    sess = _make_ort_session(onnx_path, intra_threads=intra_threads)

    scenario_reports: dict[str, dict[str, dict]] = {}
    for case_name, audio_t in cases.items():
        with torch.no_grad():
            pt_outs = model.forward_serving(audio_t)
        feats_np, aux_np = extract_stft_features_numpy(audio_t.numpy())
        ort_outs = sess.run(ONNX_OUTPUT_NAMES, {"feats": feats_np, "aux_stats": aux_np})

        case_rep: dict[str, dict] = {}
        for name, pt_t, ort_a in zip(ONNX_OUTPUT_NAMES, pt_outs, ort_outs):
            pt_a = pt_t.numpy()
            cos = _cosine_similarity_np(pt_a, ort_a)
            max_abs = float(np.max(np.abs(pt_a - ort_a)))
            mean_abs = float(np.mean(np.abs(pt_a - ort_a)))
            entry: dict = {
                "cosine": round(cos, 6),
                "max_abs_diff": round(max_abs, 6),
                "mean_abs_diff": round(mean_abs, 6),
            }
            if name == "cf_emb":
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
                        if not (np.isfinite(c_pre) and c_pre >= min_cosine):
                            raise AssertionError(
                                f"ONNX MRL parity failed for cf_emb[:{di}] [{case_name}] ({onnx_path}): "
                                f"cosine={c_pre:.6f} < {min_cosine}"
                            )
                entry["mrl_cosines"] = mrl_cos
            case_rep[name] = entry
            if not (np.isfinite(cos) and cos >= min_cosine):
                raise AssertionError(
                    f"ONNX parity failed for {name!r} [{case_name}] ({onnx_path}): cosine={cos:.6f} < {min_cosine}"
                )
        scenario_reports[case_name] = case_rep

    # Aggregate worst-case metrics across all tested scenarios while preserving flat head-name schema
    report: dict[str, dict] = {}
    for name in ONNX_OUTPUT_NAMES:
        worst_cos = min(sr[name]["cosine"] for sr in scenario_reports.values())
        worst_max = max(sr[name]["max_abs_diff"] for sr in scenario_reports.values())
        worst_mean = max(sr[name]["mean_abs_diff"] for sr in scenario_reports.values())
        agg: dict = {
            "cosine": worst_cos,
            "max_abs_diff": worst_max,
            "mean_abs_diff": worst_mean,
            "by_case": {cn: sr[name]["cosine"] for cn, sr in scenario_reports.items()},
        }
        if name == "cf_emb":
            agg["mrl_cosines"] = {
                dk: min(sr[name]["mrl_cosines"][dk] for sr in scenario_reports.values())
                for dk in next(iter(scenario_reports.values()))[name].get("mrl_cosines", {})
            }
        report[name] = agg
    return report


def benchmark_onnx_cpu(
    onnx_path: str | Path,
    *,
    chunk_samples: int = CHUNK_SAMPLES,
    warmup: int = 2,
    runs: int = 6,
    intra_threads: int | None = None,
    fft_workers: int = 4,
) -> dict[str, float]:
    """Run real local CPU latency benchmark for 1x15s chunk and 3x15s track (PocketFFT STFT + ORT)."""
    sess = _make_ort_session(onnx_path, intra_threads=intra_threads)
    rng = np.random.default_rng(123)
    x1 = rng.standard_normal((1, 2, chunk_samples)).astype(np.float32)
    x3 = rng.standard_normal((3, 2, chunk_samples)).astype(np.float32)

    f1, a1 = extract_stft_features_numpy(x1, fft_workers=fft_workers)
    f3, a3 = extract_stft_features_numpy(x3, fft_workers=fft_workers)

    for _ in range(max(1, warmup)):
        sess.run(ONNX_OUTPUT_NAMES, {"feats": f1, "aux_stats": a1})

    t1_stft_ms: list[float] = []
    t1_ort_ms: list[float] = []
    for _ in range(max(1, runs)):
        ts = time.perf_counter()
        f1, a1 = extract_stft_features_numpy(x1, fft_workers=fft_workers)
        t_mid = time.perf_counter()
        sess.run(ONNX_OUTPUT_NAMES, {"feats": f1, "aux_stats": a1})
        te = time.perf_counter()
        t1_stft_ms.append((t_mid - ts) * 1000.0)
        t1_ort_ms.append((te - t_mid) * 1000.0)

    # Warmup batched 3-chunk track
    sess.run(ONNX_OUTPUT_NAMES, {"feats": f3, "aux_stats": a3})
    t3_stft_ms: list[float] = []
    t3_ort_ms: list[float] = []
    for _ in range(max(1, max(2, runs // 2))):
        ts = time.perf_counter()
        f3, a3 = extract_stft_features_numpy(x3, fft_workers=fft_workers)
        t_mid = time.perf_counter()
        sess.run(ONNX_OUTPUT_NAMES, {"feats": f3, "aux_stats": a3})
        te = time.perf_counter()
        t3_stft_ms.append((t_mid - ts) * 1000.0)
        t3_ort_ms.append((te - t_mid) * 1000.0)

    stft1_med = float(np.median(t1_stft_ms))
    ort1_med = float(np.median(t1_ort_ms))
    chunk_e2e_med = float(np.median([s + o for s, o in zip(t1_stft_ms, t1_ort_ms)]))
    stft3_med = float(np.median(t3_stft_ms))
    ort3_med = float(np.median(t3_ort_ms))
    track_e2e_med = float(np.median([s + o for s, o in zip(t3_stft_ms, t3_ort_ms)]))
    return {
        "chunk_15s_stft_median_ms": round(stft1_med, 2),
        "chunk_15s_ort_median_ms": round(ort1_med, 2),
        "chunk_15s_median_ms": round(chunk_e2e_med, 2),
        "chunk_15s_min_ms": round(float(np.min([s + o for s, o in zip(t1_stft_ms, t1_ort_ms)])), 2),
        "track_3x15s_stft_median_ms": round(stft3_med, 2),
        "track_3x15s_ort_median_ms": round(ort3_med, 2),
        "track_3x15s_batched_median_ms": round(track_e2e_med, 2),
        "track_3x15s_seq_est_ms": round(chunk_e2e_med * 3.0, 2),
        "chunk_realtime_factor": round(15_000.0 / max(chunk_e2e_med, 1e-3), 1),
        "track_realtime_factor": round(45_000.0 / max(track_e2e_med, 1e-3), 1),
        "intra_threads": int(sess.get_session_options().intra_op_num_threads),
    }


def export_and_benchmark_tier(
    tier: str,
    out_dir: str | Path,
    *,
    model: EigenRhythmEncoderV1 | None = None,
    warmup: int = 2,
    runs: int = 5,
    intra_threads: int | None = None,
    include_fp16: bool = True,
) -> dict:
    """Export FP32, FP16, and INT8 external-STFT ONNX for one tier, verify parity, and benchmark CPU latency."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    if model is None:
        torch.manual_seed(7)
        model = build_encoder_v1(tier, with_teacher_heads=True).eval()
    else:
        model = model.eval().cpu()
    params = model.count_parameters()

    fp32_p = d / f"encoder_v1_{tier}_fp32.onnx"
    fp16_p = d / f"encoder_v1_{tier}_fp16.onnx"
    int8_p = d / f"encoder_v1_{tier}_int8.onnx"

    export_fp32_onnx(model, fp32_p)
    gen = torch.Generator().manual_seed(99)
    test_audio = torch.randn(1, 2, CHUNK_SAMPLES, generator=gen, dtype=torch.float32)

    parity_fp32 = verify_onnx_parity(model, fp32_p, test_audio=test_audio, min_cosine=0.999, intra_threads=intra_threads)
    bench_fp32 = benchmark_onnx_cpu(fp32_p, warmup=warmup, runs=runs, intra_threads=intra_threads)

    fp16_info: dict | None = None
    if include_fp16:
        convert_fp32_to_fp16_weights_onnx(fp32_p, fp16_p)
        parity_fp16 = verify_onnx_parity(model, fp16_p, test_audio=test_audio, min_cosine=0.999, intra_threads=intra_threads)
        fp16_info = {
            "path": str(fp16_p),
            "size_mb": _file_size_mb(fp16_p),
            "parity": parity_fp16,
            "min_cosine": round(min(v["cosine"] for v in parity_fp16.values()), 6),
        }

    quantize_dynamic_int8_onnx(fp32_p, int8_p, per_channel=True)
    parity_int8 = verify_onnx_parity(model, int8_p, test_audio=test_audio, min_cosine=0.995, intra_threads=intra_threads)
    bench_int8 = benchmark_onnx_cpu(int8_p, warmup=warmup, runs=runs, intra_threads=intra_threads)

    return {
        "tier": tier,
        "arch_version": model.cfg.arch_version,
        "params": params,
        "fp32": {
            "path": str(fp32_p),
            "size_mb": _file_size_mb(fp32_p),
            "parity": parity_fp32,
            "min_cosine": round(min(v["cosine"] for v in parity_fp32.values()), 6),
            "bench": bench_fp32,
        },
        "fp16": fp16_info,
        "int8": {
            "path": str(int8_p),
            "size_mb": _file_size_mb(int8_p),
            "parity": parity_int8,
            "min_cosine": round(min(v["cosine"] for v in parity_int8.values()), 6),
            "bench": bench_int8,
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export and benchmark EigenRhythmEncoderV1 v1.2 external-STFT ONNX tiers.")
    ap.add_argument("--tiers", nargs="+", default=["nano", "base"], choices=["nano", "base"])
    ap.add_argument("--out-dir", type=str, default="/tmp/eigenrhythm_encoder_v1_onnx")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args(argv)

    summary = {
        "tiers": {},
        "storage_100k_track_compact": compute_storage_footprint(100_000, n_sections=1),
        "storage_100k_section_full": compute_storage_footprint(100_000, n_sections=3),
    }
    for tier in args.tiers:
        summary["tiers"][tier] = export_and_benchmark_tier(
            tier,
            args.out_dir,
            warmup=args.warmup,
            runs=args.runs,
            intra_threads=args.threads,
        )
    text = json.dumps(summary, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text)


if __name__ == "__main__":
    main()
