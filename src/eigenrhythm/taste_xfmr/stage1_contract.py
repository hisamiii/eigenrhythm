"""Shared serialized fp32 Stage-1 scoring contract for TasteXfmr H2 train & eval (0.00 drift).

Single source of truth guaranteeing:
  1. Train (`scripts/train_tastexfmr_causal22k.py`) and eval (`src/eigenrhythm/taste_xfmr/eval_bridge.py`)
     invoke the exact same fp32 scoring function (`score_user_candidates_fp32`).
  2. Serialized fp32 Stage-1 score matrices carry deterministic top-K selection + SHA-256 content
     and config fingerprints (`serialize_stage1_scores` / `load_stage1_scores`) for zero-drift
     Stage-2 H2 reranker training and evaluation.
  3. Checkpoint config extraction (`extract_checkpoint_model_cfg`) supports both `"model_cfg"` and
     `"config"` keys and fails closed on missing or conflicting keys.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch


def extract_checkpoint_model_cfg(ckpt: Mapping[str, Any]) -> dict[str, Any]:
    """Extract TasteXfmr config dict from either `model_cfg` or `config`, failing closed on conflict."""
    has_mcfg = isinstance(ckpt.get("model_cfg"), Mapping)
    has_cfg = isinstance(ckpt.get("config"), Mapping)
    if has_mcfg and has_cfg:
        m_d = dict(ckpt["model_cfg"])
        c_d = dict(ckpt["config"])
        if m_d != c_d:
            raise ValueError(
                "FAIL-CLOSED: checkpoint contains both 'model_cfg' and 'config' with conflicting values"
            )
        return m_d
    if has_mcfg:
        return dict(ckpt["model_cfg"])
    if has_cfg:
        return dict(ckpt["config"])
    raise KeyError("FAIL-CLOSED: checkpoint missing both 'model_cfg' and 'config' keys")


def score_user_candidates_fp32(
    model: Any,
    user_state: dict[str, torch.Tensor],
    cand_sections: torch.Tensor,
    *,
    cand_aspects: torch.Tensor | None = None,
    apply_temperature: bool = True,
) -> dict[str, torch.Tensor]:
    """Single-source-of-truth fp32 Stage-1 scorer shared by train and eval (0.00 drift)."""
    raw_model = getattr(model, "_orig_mod", model)
    dev_type = cand_sections.device.type
    amp_dev = dev_type if dev_type in ("cuda", "cpu", "xla", "tpu") else "cpu"
    with torch.amp.autocast(device_type=amp_dev, enabled=False):
        us_f32 = {
            k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            for k, v in user_state.items()
        }
        sec_f32 = cand_sections.float()
        asp_f32 = cand_aspects.float() if cand_aspects is not None else None
        out = raw_model.score_candidate_sections(
            us_f32,
            sec_f32,
            cand_aspects=asp_f32,
            apply_temperature=bool(apply_temperature),
        )
        out["logits"] = out["logits"].float()
    return out


def compute_stage1_fingerprint(scores_fp32: np.ndarray, config_dict: Mapping[str, Any]) -> tuple[str, str]:
    """Return `(score_sha256, config_sha256)` for deterministic Stage-1 contract verification."""
    arr = np.ascontiguousarray(scores_fp32, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("FAIL-CLOSED: Stage-1 fp32 score matrix contains non-finite values")
    score_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    cfg_bytes = json.dumps(dict(config_dict), sort_keys=True, separators=(",", ":")).encode("utf-8")
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    return score_sha, cfg_sha


def select_top_k_candidates_fp32(
    scores_fp32: np.ndarray,
    *,
    top_k: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic top-K selector with exact ascending item-ID tie-breaking."""
    arr = np.asarray(scores_fp32, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (N_users, N_items) scores, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("FAIL-CLOSED: scores_fp32 contains non-finite values")
    n_users, n_items = arr.shape
    k = max(1, min(int(top_k), n_items))
    idx_out = np.empty((n_users, k), dtype=np.int64)
    val_out = np.empty((n_users, k), dtype=np.float32)
    item_ids = np.arange(n_items, dtype=np.int64)
    for u in range(n_users):
        order = np.lexsort((item_ids, -arr[u].astype(np.float64)))[:k]
        idx_out[u] = order
        val_out[u] = arr[u, order]
    return idx_out, val_out


def serialize_stage1_scores(
    path: str | Path,
    scores_fp32: np.ndarray,
    *,
    config_dict: Mapping[str, Any],
    top_k: int = 200,
) -> dict[str, Any]:
    """Serialize fp32 Stage-1 score matrix + top-K indices/scores + SHA-256 fingerprints."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(scores_fp32, dtype=np.float32)
    score_sha, cfg_sha = compute_stage1_fingerprint(arr, config_dict)
    top_idx, top_scores = select_top_k_candidates_fp32(arr, top_k=top_k)
    tmp = out_p.with_name(f".tmp_{out_p.name}")
    np.savez(
        tmp,
        scores_fp32=arr,
        top_k_indices=top_idx,
        top_k_scores=top_scores,
        score_sha256=np.asarray(score_sha),
        config_sha256=np.asarray(cfg_sha),
        config_json=np.asarray(json.dumps(dict(config_dict), sort_keys=True)),
        top_k=np.asarray(int(top_idx.shape[1]), dtype=np.int64),
    )
    tmp.replace(out_p)
    return {
        "path": str(out_p),
        "shape": list(arr.shape),
        "top_k": int(top_idx.shape[1]),
        "score_sha256": score_sha,
        "config_sha256": cfg_sha,
    }


def load_stage1_scores(
    path: str | Path,
    *,
    expected_score_sha256: str | None = None,
    expected_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Load serialized fp32 Stage-1 score contract and fail-closed on fingerprint mismatch."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage-1 score contract not found: {p}")
    with np.load(p, allow_pickle=False) as z:
        scores = np.ascontiguousarray(z["scores_fp32"], dtype=np.float32)
        top_idx = np.asarray(z["top_k_indices"], dtype=np.int64)
        top_scores = np.asarray(z["top_k_scores"], dtype=np.float32)
        stored_score_sha = str(np.asarray(z["score_sha256"]).item())
        stored_cfg_sha = str(np.asarray(z["config_sha256"]).item())
        cfg_dict = json.loads(str(np.asarray(z["config_json"]).item()))

    actual_score_sha, actual_cfg_sha = compute_stage1_fingerprint(scores, cfg_dict)
    if actual_score_sha != stored_score_sha:
        raise ValueError(
            f"FAIL-CLOSED: Stage-1 score_sha256 mismatch (stored={stored_score_sha[:12]} != actual={actual_score_sha[:12]})"
        )
    if actual_cfg_sha != stored_cfg_sha:
        raise ValueError(
            f"FAIL-CLOSED: Stage-1 config_sha256 mismatch (stored={stored_cfg_sha[:12]} != actual={actual_cfg_sha[:12]})"
        )
    if expected_score_sha256 is not None and actual_score_sha != str(expected_score_sha256).strip().lower():
        raise ValueError(
            f"FAIL-CLOSED: Stage-1 score_sha256 != expected ({actual_score_sha[:12]} != {str(expected_score_sha256)[:12]})"
        )
    if expected_config_sha256 is not None and actual_cfg_sha != str(expected_config_sha256).strip().lower():
        raise ValueError(
            f"FAIL-CLOSED: Stage-1 config_sha256 != expected ({actual_cfg_sha[:12]} != {str(expected_config_sha256)[:12]})"
        )
    return {
        "scores_fp32": scores,
        "top_k_indices": top_idx,
        "top_k_scores": top_scores,
        "score_sha256": actual_score_sha,
        "config_sha256": actual_cfg_sha,
        "config": cfg_dict,
    }
