#!/usr/bin/env python3
"""cat3 local $0 CU: re-extract v3_init_from_622b.pt with the step-0 unit-norm residual scaling fix.

Reuses scripts/extract_731_v3_stores_v6e1.py::build_v3_init_ckpt + the step-0 cos gate.
Output: outputs/v3_731_v6e1_v3/v3_init_from_622b.pt + extract summary json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.append(str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.append(str(_REPO_ROOT / "scripts"))

from extract_731_v3_stores_v6e1 import (  # noqa: E402
    build_v3_init_ckpt,
    load_train_only_622b_heads_for_svd,
    sha256_file,
)

CKPT_622B = _REPO_ROOT / "outputs/step2_gradcache_cotrain_v2/encoder_cotrain_best.pt"
EMB_622B_DIR = _REPO_ROOT / "outputs/step2_gradcache_cotrain_v2/embeddings"
MEGA_SHARDS_DIR = _REPO_ROOT / "outputs/wave0_multi_source_mega/shards"
OUT_DIR = _REPO_ROOT / "outputs/v3_731_v6e1_v3"
OUT_CKPT = OUT_DIR / "v3_init_from_622b.pt"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[cat3] loading strictly train-only #622b heads from {EMB_622B_DIR} + {MEGA_SHARDS_DIR}", flush=True)
    heads_tr, fit_mask, svd_data_meta = load_train_only_622b_heads_for_svd(EMB_622B_DIR, MEGA_SHARDS_DIR)
    print(f"[cat3] svd_data_meta={svd_data_meta}", flush=True)

    print(f"[cat3] building v3_init from {CKPT_622B} (teacher_vocal_lyric_dim=2048 + train-only SVD seed)", flush=True)
    encoder, ws_info = build_v3_init_ckpt(
        CKPT_622B,
        OUT_CKPT,
        preset="base",
        pool_cf_temperature=3.0,
        seed=42,
        svd_seed_fit_heads=heads_tr,
        svd_seed_fit_mask=fit_mask,
        svd_whiten_eps=None,
    )
    del heads_tr, fit_mask
    if int(encoder.cfg.teacher_vocal_lyric_dim) != 2048:
        raise RuntimeError(
            f"FAIL-CLOSED: expected teacher_vocal_lyric_dim=2048, got {encoder.cfg.teacher_vocal_lyric_dim}"
        )
    saved_meta = torch.load(OUT_CKPT, map_location="cpu", weights_only=False)
    svd_seed_info = saved_meta.get("svd_seed_info")
    del saved_meta
    if not isinstance(svd_seed_info, dict) or not svd_seed_info.get("fitted_aspects"):
        raise RuntimeError(f"FAIL-CLOSED: expected non-empty svd_seed_info in {OUT_CKPT}, got {svd_seed_info!r}")
    print(
        f"[cat3] ws_info: loaded_tensors={ws_info.get('loaded_tensors')} "
        f"source_key={ws_info.get('source_key')} svd_n_fit={svd_seed_info.get('n_fit')} "
        f"teacher_vocal_lyric_dim={encoder.cfg.teacher_vocal_lyric_dim}",
        flush=True,
    )
    if int(ws_info.get("loaded_tensors", 0)) < 450:
        raise RuntimeError(f"FAIL-CLOSED: expected ~460 loaded tensors, got {ws_info}")

    # Step-0 unit-norm fidelity gate: cos(#622b cf_emb[:256], v3_init v_taste_direct) >= 0.995
    with torch.no_grad():
        g_probe = torch.Generator().manual_seed(42 + 731)
        p_wf = torch.randn((4, 2, 240, 1440), generator=g_probe, dtype=torch.float32) * 0.1
        p_wa = torch.randn((4, 2, 1440, 4), generator=g_probe, dtype=torch.float32) * 0.1
        p_wm = torch.ones((4, 2), dtype=torch.bool)
        p_out = encoder.forward_windows(p_wf, p_wa, p_wm, include_cf=True)
        v_td = torch.nn.functional.normalize(p_out["aspects"][:, 7, :].float(), dim=-1)
        cf_ref = torch.nn.functional.normalize(p_out["cf_emb"].float()[:, : encoder.cfg.d_aspect], dim=-1)
        step0_td_cos = float((v_td * cf_ref).sum(dim=-1).mean().item())
    print(f"[cat3] step0_taste_direct_cos=# {step0_td_cos:.6f}", flush=True)

    # Also verify on GPU (rocm) for parity with the extraction script's device path
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_gpu = encoder.to(dev).eval()
    with torch.no_grad():
        p_wf_g = p_wf.to(dev)
        p_wa_g = p_wa.to(dev)
        p_wm_g = p_wm.to(dev)
        if dev.type == "cuda":
            p_wf_g = p_wf_g.to(dtype=torch.bfloat16)
            p_wa_g = p_wa_g.to(dtype=torch.bfloat16)
            ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            ctx = torch.no_grad()
        with ctx:
            p_out_g = encoder_gpu.forward_windows(p_wf_g, p_wa_g, p_wm_g, include_cf=True)
        v_td_g = torch.nn.functional.normalize(p_out_g["aspects"][:, 7, :].float(), dim=-1)
        cf_ref_g = torch.nn.functional.normalize(p_out_g["cf_emb"].float()[:, : encoder.cfg.d_aspect], dim=-1)
        step0_td_cos_gpu = float((v_td_g * cf_ref_g).sum(dim=-1).mean().item())
    print(f"[cat3] step0_taste_direct_cos (device={dev})=# {step0_td_cos_gpu:.6f}", flush=True)

    sha = sha256_file(OUT_CKPT)
    summary = {
        "status": "completed" if step0_td_cos >= 0.995 else "FAIL_CLOSED",
        "v3_init_ckpt": str(OUT_CKPT),
        "v3_init_sha256": sha,
        "source_622b": str(CKPT_622B),
        "source_622b_sha256": sha256_file(CKPT_622B),
        "loaded_tensors": int(ws_info.get("loaded_tensors", 0)),
        "teacher_vocal_lyric_dim": int(encoder.cfg.teacher_vocal_lyric_dim),
        "aspect_seed_layout": str(encoder.cfg.aspect_seed_layout),
        "svd_seed_info": svd_seed_info,
        "svd_data_meta": svd_data_meta,
        "step0_taste_direct_cos_cpu": round(step0_td_cos, 6),
        "step0_taste_direct_cos_device": round(step0_td_cos_gpu, 6),
        "device": str(dev),
        "cos_gate_threshold": 0.995,
        "cos_gate_pass": bool(step0_td_cos >= 0.995 and step0_td_cos_gpu >= 0.995),
    }
    summary_path = OUT_DIR / "extract_v3_init_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    if not summary["cos_gate_pass"]:
        raise RuntimeError(f"FAIL-CLOSED: step-0 cos {step0_td_cos:.6f} < 0.995")
    print(f"[cat3] PASS cos={step0_td_cos:.6f} >= 0.995, sha256={sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
