#!/usr/bin/env python3
"""Phase 8 Wave 2B Colab Remote Probe Worker (#573).

Implements all Wave 2B GPU probes and 2k-step `nano` micro-ablations with strict
`eval_harness.py` hard-gate verification (zero leakage, depth variance, real
placebo/null controls, neural health <5% dead grads), structured JSON verdicts
(`promote` / `kill` / `skip`), incremental HF cache push per completed probe,
real `#530` `phase7_v12` / `wave3_pack` data loading in live mode (ZERO silent
synthetic fallback when `dry_run=False`), and a fast CPU `--dry-run` mode (<15s).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "src").exists() and str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.bench.eval_harness import (  # noqa: E402
    HardGateViolation,
    assert_beats_placebo_and_null,
    assert_depth_variance_flat,
    assert_neural_health,
    assert_zero_leakage,
)
from eigenrhythm.encoder_v1.frontend import (  # noqa: E402
    build_cqt_logfreq_filterbank,
    build_mel_filterbank,
    ensure_stereo,
)
from eigenrhythm.encoder_v1.model import (  # noqa: E402
    EigenRhythmEncoderV1,
    EncoderV1Config,
    RMSNorm,
    RoPEConformerBlock,
    _apply_rope,
    _build_rope_cache,
)

HF_CACHE_REPO = "hisamiii/eigenrhythm-cache"
HF_WAVE2B_PREFIX = "wave2b_probes"

PROBE_ORDER: tuple[str, ...] = (
    "A07_mert_v2_clap2_ep_alf",
    "A31_A46_sep_vocal_teachers",
    "A12_looped_conformer_loopcd",
    "A15_attnres_diffv2_mamba3",
    "A43_32khz_dualres_stft",
    "A47_5x12s_aggnet",
)

PROMOTE_THRESHOLDS: dict[str, dict[str, float]] = {
    "A07_mert_v2_clap2_ep_alf": {
        "mert_v2_p6_ndcg_delta": 0.005,
        "mert_v2_elec_jazz_auc_delta": 0.010,
        "mert_v2_mtt_auc_delta": 0.005,
        "clap2_mid_p6_ndcg_delta": 0.004,
        "clap2_mid_ug1k_ndcg_delta": 0.004,
        "clap2_mid_mtt_auc_delta": 0.004,
    },
    "A31_A46_sep_vocal_teachers": {
        "a46_max_throughput_ratio": 1.50,
        "a46_p6_electronic_auc_delta": 0.005,
        "a46_ug1k_ndcg_delta": 0.004,
        "a31_hiphop_rap_delta": 0.008,
        "a31_ug1k_41_500_delta": 0.005,
        "a31_p6_hiphop_rnb_delta": 0.010,
        "a31_max_instrumental_regression": -0.002,
    },
    "A12_looped_conformer_loopcd": {
        "val_cos_delta": 0.005,
        "mtt_auc_delta": 0.004,
        "p6_ndcg_delta": 0.004,
        "max_wall_ratio": 1.15,
    },
    "A15_attnres_diffv2_mamba3": {
        "val_cos_delta": 0.004,
        "mtt_auc_delta": 0.004,
        "p6_ndcg_delta": 0.004,
        "max_wall_ratio": 1.25,
    },
    "A43_32khz_dualres_stft": {
        "val_cos_delta": 0.004,
        "mtt_auc_delta": 0.004,
        "p6_ndcg_delta": 0.004,
        "min_mono_mid_cos": 0.999,
        "max_wall_ratio": 1.25,
    },
    "A47_5x12s_aggnet": {
        "val_cos_delta": 0.004,
        "p6_ndcg_delta": 0.005,
        "mtt_auc_delta": 0.004,
        "max_domain_leak_auc": 0.58,
        "max_wall_ratio": 2.80,
    },
}

TARGET_UG1K_VOCAL_GENRES: tuple[str, ...] = ("hiphop_rap", "indie", "folk", "metal")
INSTRUMENTAL_GUARD_GENRES: tuple[str, ...] = ("electronic", "jazz")
VOCAL_ACTIVITY_GATE_THRESHOLD = 0.30

TEACHER_CHECKPOINT_SPECS: dict[str, dict[str, Any]] = {
    "A07": {
        "mert_v2_30s": "m-a-p/MERT-v2-30s",
        "mert_v2_fullsong": "m-a-p/MERT-v2-FullSong",
        "mert_v1_baseline": "m-a-p/MERT-v1-330M",
        "mert_sr": 24_000,
        "clap2_l": "laion/clap2-large-audioxl-s1B",
        "clap2_sr": 32_000,
        "clap2_mid_layers": [16, 18, 20, 22],
        "clap2_naflex_k": 6,
        "postproc": ["EP", "ALF"],
    },
    "A46": {
        "baseline_separator": "htdemucs_ft",
        "candidates": ["scnet_xl", "mel_band_roformer"],
        "separator_sr": 44_100,
    },
    "A31": {
        "wealy_whisper": "openai/whisper-medium",
        "qwen3_asr": "Qwen/Qwen3-ASR-1.7B",
        "cohere_transcribe_ab": "CohereLabs/cohere-transcribe-2.0",
        "asr_sr": 16_000,
        "vocal_gate_threshold": VOCAL_ACTIVITY_GATE_THRESHOLD,
    },
}

TARGET_RMS_MINUS_16_DBFS = 10.0 ** (-16.0 / 20.0)


class ProbeSkippedError(RuntimeError):
    """Raised when a probe must cleanly emit `status='skipped', verdict='skip'`."""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def _clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def has_mamba_cuda_kernel() -> bool:
    """Return True only when CUDA is available and `mamba_ssm` is importable."""
    return bool(torch.cuda.is_available() and importlib.util.find_spec("mamba_ssm") is not None)


def default_hf_push_file(
    local_path: Path,
    *,
    probe_id: str,
    run_id: str,
    repo_id: str = HF_CACHE_REPO,
    prefix: str = HF_WAVE2B_PREFIX,
) -> dict[str, Any]:
    """Upload one completed probe artifact to `hisamiii/eigenrhythm-cache/wave2b_probes/`."""
    from huggingface_hub import HfApi

    api = HfApi()
    remote_path = f"{prefix}/{run_id}/{probe_id}/{local_path.name}"
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"wave2b_probes: {probe_id} ({local_path.name})",
    )
    return {"pushed": True, "repo_id": repo_id, "remote_path": remote_path}


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Frozen Embedding Evaluation Primitives (Gates 1, 2, 3)
# ---------------------------------------------------------------------------


def fit_train_only_whitener(
    X_train: np.ndarray,
    *,
    drop_pc1: bool = True,
    power: float = 0.50,
    eps_ratio: float = 0.01,
) -> dict[str, np.ndarray]:
    """Fit shrinkage ZCA whitener strictly on `X_train` (zero held-out leakage)."""
    x = np.asarray(X_train, dtype=np.float64)
    mu = x.mean(axis=0, keepdims=True)
    xc = x - mu
    cov = (xc.T @ xc) / float(max(len(xc), 1))
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    floor = max(float(eigvals[0]) * float(eps_ratio), 1e-6) if len(eigvals) > 0 else 1e-6
    scale = (eigvals + floor) ** (-float(power))
    if drop_pc1 and len(scale) > 1:
        scale[0] = 0.0
    W = (eigvecs * scale[None, :]) @ eigvecs.T
    return {"mean": mu.astype(np.float32), "W": W.astype(np.float32)}


def apply_whitener(X: np.ndarray, state: dict[str, np.ndarray]) -> np.ndarray:
    """Transform `X` with a pre-fitted train-only whitener and L2-normalize."""
    z = (np.asarray(X, dtype=np.float32) - state["mean"]) @ state["W"]
    norms = np.linalg.norm(z, axis=-1, keepdims=True)
    return (z / np.maximum(norms, 1e-8)).astype(np.float32)


def fit_train_only_ridge_probe(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    *,
    alpha: float = 10.0,
) -> np.ndarray:
    """Closed-form multi-target Ridge strictly on train rows `(N_tr, D) -> (D, C)`."""
    x = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(Y_train, dtype=np.float64)
    d = x.shape[1]
    gram = x.T @ x + float(alpha) * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(gram, x.T @ y)
    return W.astype(np.float32)


def fast_macro_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Pure-NumPy macro ROC-AUC across columns `(N, C)` with valid pos/neg labels."""
    sc = np.asarray(scores, dtype=np.float64)
    yb = np.asarray(labels, dtype=np.bool_)
    if sc.ndim == 1:
        sc = sc[:, None]
        yb = yb[:, None]
    aucs: list[float] = []
    for c in range(sc.shape[1]):
        pos = yb[:, c]
        n_pos = int(pos.sum())
        n_neg = int((~pos).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        order = np.argsort(sc[:, c], kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
        auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
        aucs.append(float(auc))
    return float(np.mean(aucs)) if aucs else 0.5


def fast_ndcg_at_k(scores: np.ndarray, labels: np.ndarray, k: int = 20) -> float:
    """Mean NDCG@k across user rows `(U, N)` for binary relevance matrix `labels`."""
    sc = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    yb = np.atleast_2d(np.asarray(labels, dtype=np.bool_))
    kk = min(int(k), sc.shape[1])
    discounts = 1.0 / np.log2(np.arange(2, kk + 2, dtype=np.float64))
    vals: list[float] = []
    for u in range(sc.shape[0]):
        n_pos = int(yb[u].sum())
        if n_pos == 0:
            continue
        top = np.argsort(-sc[u], kind="mergesort")[:kk]
        dcg = float((yb[u, top].astype(np.float64) * discounts).sum())
        idcg = float(discounts[: min(kk, n_pos)].sum())
        vals.append(dcg / max(idcg, 1e-8))
    return float(np.mean(vals)) if vals else 0.0


def evaluate_frozen_embedding_probe(
    *,
    cand_emb: np.ndarray,
    base_emb: np.ndarray,
    train_mask: np.ndarray,
    eval_labels: np.ndarray,
    user_eval_labels: np.ndarray | None = None,
    track_artist_id: np.ndarray | None = None,
    blend_weight: float = 0.5,
    ridge_alpha: float = 10.0,
    n_null_shuffles: int = 3,
    seed: int = 7,
) -> dict[str, Any]:
    """Zero-leakage frozen-embedding evaluator wired to `eval_harness.py` hard gates.

    Computes:
      - Gate 1 (`assert_zero_leakage`) on train-only whitener + ridge probe.
      - Explicit `param=0` placebo (`cand_emb` fused with weight `0.0` through the
        exact same fusion pipeline, verified distinct from candidate evaluation).
      - Empirical multi-seed label-shuffle null (`n_null_shuffles` permutations of
        train labels -> empirical chance ROC-AUC).
      - Optional Gate 2 (`assert_depth_variance_flat`) when `track_artist_id` is given.
    """
    tr = np.asarray(train_mask, dtype=bool)
    held = ~tr
    cand_arr = np.asarray(cand_emb, dtype=np.float32)
    base_arr = np.asarray(base_emb, dtype=np.float32)
    y_all = np.asarray(eval_labels, dtype=np.float32)

    def _fit_train_only(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        x_tr = data["X"][tr]
        y_tr = data["Y"][tr]
        w_state = fit_train_only_whitener(x_tr, drop_pc1=True, power=0.50)
        z_tr = apply_whitener(x_tr, w_state)
        W_probe = fit_train_only_ridge_probe(z_tr, y_tr, alpha=ridge_alpha)
        return {"mean": w_state["mean"], "W_white": w_state["W"], "W_probe": W_probe}

    gate1 = assert_zero_leakage(
        _fit_train_only,
        {"X": cand_arr, "Y": y_all},
        held,
        atol=1e-5,
        seed=seed,
    )

    def _score_fused(c_in: np.ndarray, b_in: np.ndarray, y_fit: np.ndarray, w_blend: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b_art = _fit_train_only({"X": b_in, "Y": y_fit})
        z_b = apply_whitener(b_in, {"mean": b_art["mean"], "W": b_art["W_white"]})
        sc_b = z_b[held] @ b_art["W_probe"]
        # Always execute candidate whitener + ridge + linear blend (never short-circuit w_blend==0!)
        c_art = _fit_train_only({"X": c_in, "Y": y_fit})
        z_c = apply_whitener(c_in, {"mean": c_art["mean"], "W": c_art["W_white"]})
        sc_c = z_c[held] @ c_art["W_probe"]
        return (1.0 - w_blend) * sc_b + w_blend * sc_c, z_b, z_c

    bw = float(blend_weight)
    base_scores, z_base_all, _ = _score_fused(base_arr, base_arr, y_all, 0.0)
    cand_scores, _, z_cand_all = _score_fused(cand_arr, base_arr, y_all, bw)

    # Real `param=0` placebo: executes the full candidate whitener + ridge + fusion path at weight=0.0
    rng = np.random.default_rng(seed + 101)
    placebo_scores, _, _ = _score_fused(cand_arr, base_arr, y_all, 0.0)

    # Real multi-seed label-shuffle null control (shuffle train labels only -> empirical chance)
    y_held = y_all[held]
    null_aucs: list[float] = []
    for ns in range(max(1, int(n_null_shuffles))):
        y_shuf = y_all.copy()
        perm = rng.permutation(int(tr.sum()))
        y_shuf[tr] = y_all[tr][perm]
        n_art = _fit_train_only({"X": cand_arr, "Y": y_shuf})
        z_n = apply_whitener(cand_arr, {"mean": n_art["mean"], "W": n_art["W_white"]})
        null_aucs.append(fast_macro_roc_auc(z_n[held] @ n_art["W_probe"], y_held))

    base_auc = fast_macro_roc_auc(base_scores, y_held)
    cand_auc = fast_macro_roc_auc(cand_scores, y_held)
    placebo_auc = fast_macro_roc_auc(placebo_scores, y_held)

    out: dict[str, Any] = {
        "baseline_auc": round(base_auc, 5),
        "candidate_auc": round(cand_auc, 5),
        "delta_auc": round(cand_auc - base_auc, 5),
        "placebo_auc": round(placebo_auc, 5),
        "null_aucs": [round(a, 5) for a in null_aucs],
        "null_auc": round(float(np.mean(null_aucs)), 5),
        "gate1_zero_leakage": gate1,
    }

    if user_eval_labels is not None:
        u_y = np.asarray(user_eval_labels, dtype=np.bool_)
        n_users = u_y.shape[0]
        u_sc_base = np.zeros((n_users, len(base_arr)), dtype=np.float32)
        u_sc_cand = np.zeros((n_users, len(cand_arr)), dtype=np.float32)
        for ui in range(n_users):
            pos_tr = np.flatnonzero(u_y[ui] & tr)
            if len(pos_tr) == 0:
                continue
            p_b = z_base_all[pos_tr].mean(axis=0)
            p_b /= max(float(np.linalg.norm(p_b)), 1e-8)
            p_c = z_cand_all[pos_tr].mean(axis=0)
            p_c /= max(float(np.linalg.norm(p_c)), 1e-8)
            u_sc_base[ui] = z_base_all @ p_b
            u_sc_cand[ui] = (1.0 - bw) * (z_base_all @ p_b) + bw * (z_cand_all @ p_c)

        base_ndcg = fast_ndcg_at_k(u_sc_base[:, held], u_y[:, held], k=20)
        cand_ndcg = fast_ndcg_at_k(u_sc_cand[:, held], u_y[:, held], k=20)
        out["baseline_ndcg20"] = round(base_ndcg, 5)
        out["candidate_ndcg20"] = round(cand_ndcg, 5)
        out["delta_ndcg20"] = round(cand_ndcg - base_ndcg, 5)

        if track_artist_id is not None:
            arts_arr = np.asarray(track_artist_id)
            gate2 = assert_depth_variance_flat(
                u_sc_cand[:, held],
                arts_arr[held],
                fallback_to_max_depth=True,
            )
            out["gate2_depth_variance"] = gate2

    return out


# ---------------------------------------------------------------------------
# 2. A07 Teacher Post-Processing Modules: EP (`2506.10178`) & ALF (`2601.09322`)
# ---------------------------------------------------------------------------


class EfficientProbingPooling(nn.Module):
    """ICLR 2026 Efficient Probing (`EP`, arXiv:2506.10178) multi-query token pooler."""

    def __init__(self, d_model: int, n_queries: int = 6):
        super().__init__()
        self.d_model = int(d_model)
        self.n_queries = int(n_queries)
        self.norm = nn.LayerNorm(self.d_model)
        self.queries = nn.Parameter(torch.randn(self.n_queries, self.d_model) / math.sqrt(self.d_model))
        self.val_proj = nn.Linear(self.d_model, self.d_model)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(B, T, D)` -> `(k_tokens (B, K, D), summary (B, D))`."""
        h = self.norm(tokens)
        scale = 1.0 / math.sqrt(float(self.d_model))
        logits = torch.einsum("btd,kd->bkt", h, self.queries) * scale
        weights = torch.softmax(logits, dim=-1)
        vals = self.val_proj(h)
        k_tokens = F.normalize(torch.einsum("bkt,btd->bkd", weights, vals), dim=-1)
        summary = F.normalize(k_tokens.mean(dim=1), dim=-1)
        return k_tokens, summary


class AttentiveMultilayerFusion(nn.Module):
    """Attentive Multilayer Fusion (`ALF`, arXiv:2601.09322) across `L` frozen layers.

    Uses `RMSNorm` + bias-free `gate` projection so zero shift-invariant biases exist
    before `softmax(dim=1)` (preventing mathematically dead gradients in Gate 4).
    """

    def __init__(self, n_layers: int, d_model: int):
        super().__init__()
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.norm = RMSNorm(self.d_model)
        self.gate = nn.Linear(self.d_model, 1, bias=False)
        self.layer_bias = nn.Parameter(torch.zeros(self.n_layers))

    def forward(self, stacked_layers: torch.Tensor) -> torch.Tensor:
        """`(B, L, T, D)` -> `(B, T, D)` via per-frame content-dependent softmax."""
        h = self.norm(stacked_layers)
        logits = self.gate(h).squeeze(-1) + self.layer_bias.view(1, self.n_layers, 1)
        w = torch.softmax(logits, dim=1)
        return (stacked_layers * w.unsqueeze(-1)).sum(dim=1)


def apply_ep_alf_frozen_np(
    layer_tokens: np.ndarray,
    *,
    n_segments: int = 6,
    layer_indices: tuple[int, ...] | None = None,
    temperature: float = 1.0,
) -> np.ndarray:
    """Zero-training deterministic EP + ALF post-processing for frozen teacher tensors.

    Scale-invariant: L2-normalizes every token before computing per-layer salience and
    z-scores salience logits across layers/frames before softmax so large raw teacher
    norms (e.g. MERT-v2 hidden states with `||h|| ~ 40`) NEVER collapse to 1-hot!
    """
    arr = np.asarray(layer_tokens, dtype=np.float32)
    if layer_indices is not None:
        idx = [i for i in layer_indices if 0 <= i < arr.shape[1]]
        if idx:
            arr = arr[:, idx]

    # L2-normalize tokens across feature dim so scale differences across layers never dominate
    arr_n = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)

    # ALF: per-frame layer salience via temporal deviation, z-scored across layers
    centered = arr_n - arr_n.mean(axis=2, keepdims=True)
    sal = np.sqrt(np.mean(centered * centered, axis=-1) + 1e-8)  # (N, L, T)
    sal_mu = sal.mean(axis=1, keepdims=True)
    sal_sd = sal.std(axis=1, keepdims=True)
    sal_z = np.where(sal_sd > 1e-4, np.clip((sal - sal_mu) / np.maximum(sal_sd, 1e-4), -4.0, 4.0), 0.0)
    sal_z = sal_z / max(float(temperature), 1e-3)
    w_layer = np.exp(sal_z - sal_z.max(axis=1, keepdims=True))
    w_layer /= np.maximum(w_layer.sum(axis=1, keepdims=True), 1e-8)
    fused = np.sum(arr_n * w_layer[..., None], axis=1)  # (N, T, D)

    # EP: segmented salience-weighted pooling with z-scored frame salience
    _, T, _ = fused.shape
    k = max(1, min(int(n_segments), T))
    splits = np.array_split(fused, k, axis=1)
    seg_embs: list[np.ndarray] = []
    for seg in splits:
        mu = seg.mean(axis=1, keepdims=True)
        dev = np.linalg.norm(seg - mu, axis=-1, keepdims=True)  # (N, Ts, 1)
        d_mu = dev.mean(axis=1, keepdims=True)
        d_sd = dev.std(axis=1, keepdims=True)
        dev_z = np.where(d_sd > 1e-4, np.clip((dev - d_mu) / np.maximum(d_sd, 1e-4), -4.0, 4.0), 0.0)
        dev_z = dev_z / max(float(temperature), 1e-3)
        w_t = np.exp(dev_z - dev_z.max(axis=1, keepdims=True))
        w_t /= np.maximum(w_t.sum(axis=1, keepdims=True), 1e-8)
        seg_embs.append(np.sum(seg * w_t, axis=1))
    pooled = np.mean(np.stack(seg_embs, axis=1), axis=1)
    pooled /= np.maximum(np.linalg.norm(pooled, axis=-1, keepdims=True), 1e-8)
    return pooled.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. `nano` Micro-Ablation Architectures (A12, A15, A43, A47)
# ---------------------------------------------------------------------------


def make_nano_config(*, dry_run: bool = False, with_teacher_heads: bool = True) -> EncoderV1Config:
    """Build `EncoderV1Config.nano()` (or compact fast config strictly when `dry_run=True`)."""
    if not dry_run:
        return EncoderV1Config.nano(with_teacher_heads=with_teacher_heads)
    return EncoderV1Config(
        tier="nano",
        d_model=64,
        n_layers=6,
        n_heads=4,
        ffn_dim=128,
        conv_kernel=7,
        subsampling_mid=64,
        dropout=0.0,
        temporal_k=4,
        compact_dim=32,
        mulan_dim=64,
        cf_dim=32,
        mrl_dims=(16, 32),
        teacher_omar_dim=64,
        teacher_n_groups=3,
        teacher_clap2_dim=64,
        teacher_mert_dim=64,
        teacher_mert_groups=3,
        svd_dim=16,
        with_teacher_heads=with_teacher_heads,
    )


class LoopStepLoRAAdapter(nn.Module):
    """Per-loop rank-r adapter enabling loop-step specialization with live step-1 grads."""

    def __init__(self, d_model: int, rank: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02)
        self.scale = nn.Parameter(torch.full((1,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.up(F.silu(self.down(self.norm(x))))


class LoopCDProjector(nn.Module):
    """Looped inductive CF/teacher distillation projector (`LoopCD`, T=2 weight-shared loops)."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int | None = None, n_loops: int = 2):
        super().__init__()
        h_dim = int(hidden_dim or max(in_dim, out_dim))
        self.n_loops = int(n_loops)
        self.in_proj = nn.Linear(in_dim, h_dim)
        self.norm = nn.LayerNorm(h_dim)
        self.fc1 = nn.Linear(h_dim, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.step_gates = nn.Parameter(torch.zeros(self.n_loops))
        self.out_proj = nn.Linear(h_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.in_proj(x)
        h = h0
        for t in range(self.n_loops):
            alpha = torch.sigmoid(self.step_gates[t])
            delta = self.fc2(F.silu(self.fc1(self.norm(h + h0))))
            h = (1.0 - alpha) * h + alpha * (h + delta)
        return F.normalize(self.out_proj(h), dim=-1)


class MiddleBlockLoopedNanoEncoder(EigenRhythmEncoderV1):
    """A12: Middle-Block Looped Conformer (`T=2` weight-shared core) + `LoopCD` projector."""

    def __init__(
        self,
        cfg: EncoderV1Config | None = None,
        *,
        n_entry: int = 2,
        n_core: int = 3,
        n_exit: int = 2,
        n_loops: int = 2,
        lora_rank: int = 8,
    ):
        c = cfg or EncoderV1Config.nano(with_teacher_heads=True)
        eff_layers = int(n_entry) + int(n_core) * int(n_loops) + int(n_exit)
        c_eff = EncoderV1Config(**{**c.to_dict(), "mrl_dims": tuple(c.mrl_dims), "n_layers": eff_layers})
        super().__init__(c_eff)
        self.n_entry = int(n_entry)
        self.n_core = int(n_core)
        self.n_exit = int(n_exit)
        self.n_loops = int(n_loops)

        self.layers = nn.ModuleList()
        self.entry_layers = nn.ModuleList([
            RoPEConformerBlock(c.d_model, c.n_heads, c.ffn_dim, c.conv_kernel, c.dropout, use_qk_norm=c.use_qk_norm)
            for _ in range(self.n_entry)
        ])
        self.core_layers = nn.ModuleList([
            RoPEConformerBlock(c.d_model, c.n_heads, c.ffn_dim, c.conv_kernel, c.dropout, use_qk_norm=c.use_qk_norm)
            for _ in range(self.n_core)
        ])
        self.loop_adapters = nn.ModuleList([
            LoopStepLoRAAdapter(c.d_model, rank=lora_rank) for _ in range(self.n_loops)
        ])
        self.exit_layers = nn.ModuleList([
            RoPEConformerBlock(c.d_model, c.n_heads, c.ffn_dim, c.conv_kernel, c.dropout, use_qk_norm=c.use_qk_norm)
            for _ in range(self.n_exit)
        ])
        self.loopcd_proj = LoopCDProjector(c.cf_dim, c.cf_dim, hidden_dim=c.d_model, n_loops=self.n_loops)

    def _run_backbone(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> list[torch.Tensor]:
        layer_outs: list[torch.Tensor] = []
        for blk in self.entry_layers:
            h = blk(h, cos, sin)
            layer_outs.append(h)
        for loop_idx in range(self.n_loops):
            h = self.loop_adapters[loop_idx](h)
            for blk in self.core_layers:
                h = blk(h, cos, sin)
                layer_outs.append(h)
        for blk in self.exit_layers:
            h = blk(h, cos, sin)
            layer_outs.append(h)
        return layer_outs

    def forward(self, audio: torch.Tensor, *, return_teacher: bool = False) -> dict[str, torch.Tensor]:
        c = self.cfg
        K = c.temporal_k
        feats, aux_stats = self.frontend(audio)
        h = self.stem(feats)
        if h.shape[1] <= self.rope_cos.shape[2]:
            cos, sin = self.rope_cos, self.rope_sin
        else:
            cos, sin = _build_rope_cache(h.shape[1], c.d_model // c.n_heads)
            cos, sin = cos.to(h.device, h.dtype), sin.to(h.device, h.dtype)

        layer_outs = self._run_backbone(h, cos, sin)
        out = self._decode_heads(layer_outs, aux_stats, K, return_teacher=return_teacher)
        out["cf_emb_raw"] = out["cf_emb"]
        out["cf_emb"] = self.loopcd_proj(out["cf_emb"])
        if return_teacher and self.svd_head is not None:
            out["cf_svd"] = F.normalize(self.svd_head(out["cf_emb"]), dim=-1)
        return out

    def _decode_heads(
        self,
        layer_outs: list[torch.Tensor],
        aux_stats: torch.Tensor,
        K: int,
        *,
        return_teacher: bool,
    ) -> dict[str, torch.Tensor]:
        h_last_raw = layer_outs[-1]
        if self.use_layer_weighting:
            stacked = torch.stack(layer_outs, dim=1)
            h_stream = self.head_norms["stream"](self.layer_w_stream(stacked))
            h_gate = self.head_norms["gate"](self.layer_w_gate(stacked))
            h_mulan = self.head_norms["mulan"](self.layer_w_mulan(stacked))
            h_clap2 = self.head_norms["clap2"](self.layer_w_clap2(stacked))
            h_cf = self.head_norms["cf"](self.layer_w_cf(stacked))
            h_dyn = self.head_norms["dynamics"](self.layer_w_dynamics(stacked))
        else:
            h_stream = self.head_norms["stream"](h_last_raw)
            h_gate = self.head_norms["gate"](h_last_raw)
            h_mulan = self.head_norms["mulan"](h_last_raw)
            h_clap2 = self.head_norms["clap2"](h_last_raw)
            h_cf = self.head_norms["cf"](h_last_raw)
            h_dyn = self.head_norms["dynamics"](h_last_raw)

        stream_h = self._stream_attend(h_stream, K, self.stream_queries)
        stream_raw = torch.stack([proj(stream_h[:, s]) for s, proj in enumerate(self.stream_projs)], dim=1)
        stream_compact = F.normalize(stream_raw, dim=-1)

        aux_seg = self._segment_reshape(aux_stats, K).mean(dim=2)
        aux_global = torch.cat([aux_stats.mean(dim=1), aux_stats.amax(dim=1)], dim=-1)

        gate_stream_h = self._stream_attend(h_gate, K, self.gate_queries)
        stems_only_h = gate_stream_h + self.stem_id_emb.view(1, 4, 1, -1)
        aux_seg_rel = torch.cat(
            [aux_seg[:, :, 0:1] - aux_seg[:, :, 0:1].mean(dim=1, keepdim=True), aux_seg[:, :, 1:]],
            dim=-1,
        )
        aux_k_exp = aux_seg_rel.unsqueeze(1).expand(-1, 4, -1, -1)
        gate_in = torch.cat([stems_only_h, aux_k_exp], dim=-1)
        stem_active_logits = self.stem_gate_head(gate_in).squeeze(-1).transpose(1, 2).contiguous()
        stem_active = torch.sigmoid(stem_active_logits)
        stem_active_chunk = stem_active.mean(dim=1)

        g_mulan = self.pool_mulan(h_mulan)
        g_clap2 = self.pool_clap2(h_clap2)
        g_cf = self.pool_cf(h_cf)
        g_dyn = self.pool_dynamics(h_dyn)

        mulan_emb = F.normalize(self.mulan_head(g_mulan), dim=-1)
        clap2_emb = F.normalize(self.clap2_head(g_clap2), dim=-1)
        stream_summary = stream_compact.mean(dim=2).reshape(h_last_raw.shape[0], -1)
        cf_emb = F.normalize(self.cf_head(torch.cat([g_cf, stream_summary, stem_active_chunk], dim=-1)), dim=-1)
        dynamics_16 = self.dynamics_head(torch.cat([g_dyn, aux_global], dim=-1))

        mix_k = stream_compact[:, 0]
        adj_cos = (mix_k[:, 1:, :] * mix_k[:, :-1, :]).sum(dim=-1)
        bar_switchup = (1.0 - adj_cos).mean(dim=-1)
        section_evolution = 1.0 - (mix_k[:, 0, :] * mix_k[:, -1, :]).sum(dim=-1)
        seg_rms = aux_seg[:, :, 0]
        peak_drop_jump = F.relu(seg_rms[:, 1:] - seg_rms[:, :-1]).amax(dim=-1)
        stem_breathing = stem_active.std(dim=1, unbiased=False).mean(dim=-1)
        crest_punch = aux_seg[:, :, 1].mean(dim=-1)
        stereo_width = aux_seg[:, :, 3].mean(dim=-1)
        traj_raw = torch.stack(
            [bar_switchup, section_evolution, peak_drop_jump, stem_breathing, crest_punch, stereo_width],
            dim=-1,
        )
        traj_delta = 0.25 * torch.tanh(self.trajectory_delta(torch.cat([g_dyn, traj_raw], dim=-1)))
        trajectory = traj_raw + traj_delta

        out: dict[str, torch.Tensor] = {
            "stream_compact": stream_compact,
            "stem_active_logits": stem_active_logits,
            "stem_active": stem_active,
            "stem_active_chunk": stem_active_chunk,
            "mulan_emb": mulan_emb,
            "clap2_emb": clap2_emb,
            "cf_emb": cf_emb,
            "dynamics_16": dynamics_16,
            "trajectory": trajectory,
        }
        if return_teacher and self.teacher_proj is not None:
            t_grp, t_mean = self.teacher_proj(stream_compact)
            out["stream_teacher_groups"] = t_grp
            out["stream_teacher"] = t_mean
        if return_teacher and self.mert_teacher_head is not None and self.pool_mert is not None:
            g_mert = self.pool_mert(h_stream)
            out["mert_teacher_groups"] = self.mert_teacher_head(g_mert)
        if return_teacher and self.svd_head is not None:
            out["cf_svd"] = F.normalize(self.svd_head(cf_emb), dim=-1)
        return out


class BlockAttnResGate(nn.Module):
    """Input-dependent softmax attention over earlier Conformer block outputs (`Block AttnRes`)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale = 1.0 / math.sqrt(float(d_model))
        self.alpha = nn.Parameter(torch.full((1,), 0.2))

    def forward(self, cur_h: torch.Tensor, prev_blocks: list[torch.Tensor]) -> torch.Tensor:
        q = self.q_proj(self.norm(cur_h))
        stack_k = torch.stack(prev_blocks, dim=2)
        logits = torch.einsum("btd,btpd->btp", q, stack_k) * self.scale
        weights = torch.softmax(logits, dim=-1)
        attended = torch.einsum("btp,btpd->btd", weights, stack_k)
        return cur_h + self.alpha * attended


class BlockAttnResNanoEncoder(MiddleBlockLoopedNanoEncoder):
    """A15a: Unshared `nano` Conformer augmented with `Block AttnRes` inter-block attention."""

    def __init__(self, cfg: EncoderV1Config | None = None, *, block_size: int = 2):
        c = cfg or EncoderV1Config.nano(with_teacher_heads=True)
        EigenRhythmEncoderV1.__init__(self, c)
        self.block_size = max(1, int(block_size))
        n_gates = max(1, (c.n_layers - 1) // self.block_size)
        self.attnres_gates = nn.ModuleList([BlockAttnResGate(c.d_model) for _ in range(n_gates)])

    def forward(self, audio: torch.Tensor, *, return_teacher: bool = False) -> dict[str, torch.Tensor]:
        c = self.cfg
        K = c.temporal_k
        feats, aux_stats = self.frontend(audio)
        h = self.stem(feats)
        if h.shape[1] <= self.rope_cos.shape[2]:
            cos, sin = self.rope_cos, self.rope_sin
        else:
            cos, sin = _build_rope_cache(h.shape[1], c.d_model // c.n_heads)
            cos, sin = cos.to(h.device, h.dtype), sin.to(h.device, h.dtype)

        block_states: list[torch.Tensor] = [h]
        layer_outs: list[torch.Tensor] = []
        gate_idx = 0
        for li, blk in enumerate(self.layers):
            if li > 0 and li % self.block_size == 0 and gate_idx < len(self.attnres_gates):
                h = self.attnres_gates[gate_idx](h, block_states)
                gate_idx += 1
            h = blk(h, cos, sin)
            layer_outs.append(h)
            if (li + 1) % self.block_size == 0:
                block_states.append(h)

        return self._decode_heads(layer_outs, aux_stats, K, return_teacher=return_teacher)


class DiffV2MultiHeadAttention(nn.Module):
    """A15b: Differential Transformer V2 (`DIFF V2`) noise-cancelling RoPE attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, *, use_qk_norm: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        assert self.head_dim % 2 == 0
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(d_model, 2 * d_model)
        self.k_proj = nn.Linear(d_model, 2 * d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.q1_norm = RMSNorm(self.head_dim) if use_qk_norm else nn.Identity()
        self.q2_norm = RMSNorm(self.head_dim) if use_qk_norm else nn.Identity()
        self.k1_norm = RMSNorm(self.head_dim) if use_qk_norm else nn.Identity()
        self.k2_norm = RMSNorm(self.head_dim) if use_qk_norm else nn.Identity()
        self.lambda_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q1, q2 = self.q_proj(x).chunk(2, dim=-1)
        k1, k2 = self.k_proj(x).chunk(2, dim=-1)
        v = self.v_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q1 = _apply_rope(self.q1_norm(q1.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin)
        q2 = _apply_rope(self.q2_norm(q2.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin)
        k1 = _apply_rope(self.k1_norm(k1.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin)
        k2 = _apply_rope(self.k2_norm(k2.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin)

        a1 = torch.softmax(torch.matmul(q1, k1.transpose(-2, -1)) * self.scale, dim=-1)
        a2 = torch.softmax(torch.matmul(q2, k2.transpose(-2, -1)) * self.scale, dim=-1)
        lam = torch.sigmoid(self.lambda_proj(x)).transpose(1, 2).unsqueeze(-1)
        attn = self.attn_drop(a1 - lam * a2)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        return self.out_drop(self.out_proj(out))


class DiffV2NanoEncoder(EigenRhythmEncoderV1):
    """A15b: `nano` Conformer with `DIFF V2` noise-cancelling RoPE self-attention."""

    def __init__(self, cfg: EncoderV1Config | None = None):
        c = cfg or EncoderV1Config.nano(with_teacher_heads=True)
        super().__init__(c)
        for blk in self.layers:
            blk.attn = DiffV2MultiHeadAttention(c.d_model, c.n_heads, c.dropout, use_qk_norm=c.use_qk_norm)


class Mamba3ComplexSSMBlock(nn.Module):
    """A15c: Chunk-parallel complex-oscillator MIMO SSM (`Mamba-3`, arXiv:2603.15569)."""

    def __init__(self, d_model: int, *, chunk_size: int = 16, dropout: float = 0.1):
        super().__init__()
        self.d_model = int(d_model)
        self.chunk_size = max(2, int(chunk_size))
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.b_real = nn.Linear(d_model, d_model)
        self.b_imag = nn.Linear(d_model, d_model)
        self.log_decay = nn.Parameter(torch.full((d_model,), -2.0))
        self.omega = nn.Parameter(torch.linspace(0.05, 1.5, d_model))
        self.c_real = nn.Linear(d_model, d_model)
        self.c_imag = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_re = self.b_real(u)
        u_im = self.b_imag(u)

        cs = min(self.chunk_size, T)
        pad = (cs - (T % cs)) % cs
        if pad > 0:
            u_re = F.pad(u_re, (0, 0, 0, pad))
            u_im = F.pad(u_im, (0, 0, 0, pad))
        T_pad = u_re.shape[1]
        n_chunks = T_pad // cs

        idx = torch.arange(cs, device=x.device, dtype=x.dtype)
        dt = idx.unsqueeze(1) - idx.unsqueeze(0)
        tril = (dt >= 0).to(x.dtype)
        dt_pos = torch.clamp(dt, min=0.0)

        decay = F.softplus(self.log_decay)
        mag = torch.exp(-dt_pos.unsqueeze(-1) * decay.view(1, 1, D)) * tril.unsqueeze(-1)
        ang = dt_pos.unsqueeze(-1) * self.omega.view(1, 1, D)
        k_re = mag * torch.cos(ang)
        k_im = mag * torch.sin(ang)

        step_k = (idx + 1.0).unsqueeze(-1)
        step_mag = torch.exp(-step_k * decay.view(1, D))
        step_ang = step_k * self.omega.view(1, D)
        tr_re = step_mag * torch.cos(step_ang)
        tr_im = step_mag * torch.sin(step_ang)

        u_re_c = u_re.view(B, n_chunks, cs, D)
        u_im_c = u_im.view(B, n_chunks, cs, D)

        y_re_intra = torch.einsum("ijd,bcjd->bcid", k_re, u_re_c) - torch.einsum("ijd,bcjd->bcid", k_im, u_im_c)
        y_im_intra = torch.einsum("ijd,bcjd->bcid", k_re, u_im_c) + torch.einsum("ijd,bcjd->bcid", k_im, u_re_c)

        s_re = torch.zeros((B, D), device=x.device, dtype=x.dtype)
        s_im = torch.zeros((B, D), device=x.device, dtype=x.dtype)
        out_re_chunks: list[torch.Tensor] = []
        out_im_chunks: list[torch.Tensor] = []
        for ci in range(n_chunks):
            c_re = y_re_intra[:, ci] + (s_re.unsqueeze(1) * tr_re.unsqueeze(0) - s_im.unsqueeze(1) * tr_im.unsqueeze(0))
            c_im = y_im_intra[:, ci] + (s_re.unsqueeze(1) * tr_im.unsqueeze(0) + s_im.unsqueeze(1) * tr_re.unsqueeze(0))
            out_re_chunks.append(c_re)
            out_im_chunks.append(c_im)
            s_re = c_re[:, -1, :]
            s_im = c_im[:, -1, :]

        y_re = torch.cat(out_re_chunks, dim=1)[:, :T, :]
        y_im = torch.cat(out_im_chunks, dim=1)[:, :T, :]
        y = (self.c_real(y_re) + self.c_imag(y_im)) * F.silu(gate)
        return self.drop(self.out_proj(y))


class Mamba3NanoEncoder(EigenRhythmEncoderV1):
    """A15c: `nano` Conformer replacing alternating `ConvModule` layers with Mamba-3 SSM.

    Uses `mamba_ssm.Mamba2` CUDA kernel ONLY when explicitly enabled AND importable on CUDA;
    otherwise uses `Mamba3ComplexSSMBlock` and honestly sets `self.uses_cuda_kernel = False`.
    """

    def __init__(self, cfg: EncoderV1Config | None = None, *, chunk_size: int = 16, use_cuda_kernel: bool = False):
        c = cfg or EncoderV1Config.nano(with_teacher_heads=True)
        super().__init__(c)
        self.uses_cuda_kernel = False
        mamba_cls = None
        if use_cuda_kernel and has_mamba_cuda_kernel():
            try:
                from mamba_ssm import Mamba2  # type: ignore[import-not-found]

                mamba_cls = Mamba2
                self.uses_cuda_kernel = True
            except Exception:
                self.uses_cuda_kernel = False
                mamba_cls = None

        for li, blk in enumerate(self.layers):
            if li % 2 == 1:
                if mamba_cls is not None:
                    blk.conv = mamba_cls(d_model=c.d_model)
                else:
                    blk.conv = Mamba3ComplexSSMBlock(c.d_model, chunk_size=chunk_size, dropout=c.dropout)


class DualResStereo32kFrontend(nn.Module):
    """A43: 32 kHz Dual-Res Stereo STFT (`n_fft=512` + `4096`) + `ILD/ICC/IPD` + HPSS + LUFS.

    Strict `P7-03`/`V12-02` mono-safety:
      - `mid_long`, `mid_short`, `cqt`, `hpss`, and `energy` are 100% pure-mid branches
        with independent per-branch `LayerNorm`s (zero stereo channels inside `energy`!).
      - `side_mel` and `spatial` (`ILD/ICC_cos/IPD_sin` + `stereo_width`) have independent
        `LayerNorm`s and are zero-masked when `||side|| < 1e-5`.
      - Folding stereo to mono keeps `mid_long`, `mid_short`, `cqt`, `hpss`, AND `energy`
        mathematically identical (`cos == 1.0000 >= 0.999`).
    """

    def __init__(
        self,
        sample_rate: int = 32_000,
        hop_length: int = 320,
        n_fft_short: int = 512,
        n_fft_long: int = 4096,
        n_mels_mid: int = 96,
        n_mels_short: int = 48,
        n_mels_side: int = 48,
        n_cqt_bins: int = 84,
        n_spatial_bands: int = 16,
        normalize_loudness: bool = True,
        target_rms: float = 0.1,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.n_fft_short = int(n_fft_short)
        self.n_fft_long = int(n_fft_long)
        self.n_mels_mid = int(n_mels_mid)
        self.n_mels_short = int(n_mels_short)
        self.n_mels_side = int(n_mels_side)
        self.n_cqt_bins = int(n_cqt_bins)
        self.n_spatial_bands = int(n_spatial_bands)
        self.n_spatial_feats = 3 * self.n_spatial_bands + 1  # ILD, ICC_cos, IPD_sin + stereo_width
        self.n_hpss_feats = 4
        self.n_energy_feats = 11  # 100% pure-mid descriptors (zero stereo_width bleed!)
        self.normalize_loudness = bool(normalize_loudness)
        self.target_rms = float(target_rms)
        self.n_mono_safe_mid_channels = (
            self.n_mels_mid + self.n_mels_short + self.n_cqt_bins + self.n_hpss_feats + self.n_energy_feats
        )
        self.out_channels = self.n_mono_safe_mid_channels + self.n_mels_side + self.n_spatial_feats

        self.register_buffer("win_short", torch.hann_window(self.n_fft_short), persistent=False)
        self.register_buffer("win_long", torch.hann_window(self.n_fft_long), persistent=False)

        mel_mid_fb = build_mel_filterbank(self.sample_rate, self.n_fft_long, self.n_mels_mid, f_min=20.0)
        mel_short_fb = build_mel_filterbank(self.sample_rate, self.n_fft_short, self.n_mels_short, f_min=40.0)
        mel_side_fb = build_mel_filterbank(self.sample_rate, self.n_fft_long, self.n_mels_side, f_min=40.0)
        cqt_fb = build_cqt_logfreq_filterbank(self.sample_rate, self.n_fft_long, self.n_cqt_bins)
        spatial_fb = build_mel_filterbank(self.sample_rate, self.n_fft_long, self.n_spatial_bands, f_min=40.0)

        n_bins_long = self.n_fft_long // 2 + 1
        freqs = torch.linspace(0.0, self.sample_rate / 2.0, n_bins_long)
        band_defs = [(20.0, 120.0), (120.0, 350.0), (350.0, 2500.0), (4000.0, self.sample_rate / 2.0)]
        band_mat = torch.zeros((n_bins_long, 4), dtype=torch.float32)
        for bi, (lo, hi) in enumerate(band_defs):
            w = ((freqs >= lo) & (freqs <= hi)).float()
            band_mat[:, bi] = w / torch.clamp(w.sum(), min=1.0)
        k_weight = torch.where(freqs < 60.0, (freqs / 60.0).pow(2), 1.0 + 0.58 * torch.sigmoid((freqs - 1500.0) / 400.0))
        k_weight = (k_weight / torch.clamp(k_weight.mean(), min=1e-6)).unsqueeze(-1)

        mid_proj_fb = torch.cat([mel_mid_fb, cqt_fb, band_mat, k_weight], dim=1)
        self.register_buffer("mid_proj_fb", mid_proj_fb, persistent=False)
        self.register_buffer("mel_short_fb", mel_short_fb, persistent=False)
        self.register_buffer("mel_side_fb", mel_side_fb, persistent=False)
        self.register_buffer("spatial_fb", spatial_fb, persistent=False)

        self.norm_mid_long = nn.LayerNorm(self.n_mels_mid)
        self.norm_mid_short = nn.LayerNorm(self.n_mels_short)
        self.norm_cqt = nn.LayerNorm(self.n_cqt_bins)
        self.norm_hpss = nn.LayerNorm(self.n_hpss_feats)
        self.norm_energy = nn.LayerNorm(self.n_energy_feats)
        self.norm_side = nn.LayerNorm(self.n_mels_side)
        self.norm_spatial = nn.LayerNorm(self.n_spatial_feats)

    def _stft_ri(self, wav: torch.Tensor, n_fft: int, window: torch.Tensor) -> torch.Tensor:
        pad_total = n_fft - self.hop_length
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l
        w_pad = F.pad(wav, (pad_l, pad_r), mode="constant", value=0.0)
        spec_c = torch.stft(
            w_pad,
            n_fft=n_fft,
            hop_length=self.hop_length,
            win_length=n_fft,
            window=window,
            center=False,
            return_complex=True,
        )
        return torch.view_as_real(spec_c).transpose(1, 2)

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        st = ensure_stereo(audio)
        B = st.shape[0]
        raw_mid = 0.5 * (st[:, 0, :] + st[:, 1, :])

        if self.normalize_loudness:
            clip_rms = torch.sqrt(raw_mid.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
            norm_gain = torch.where(
                clip_rms > 1e-5,
                self.target_rms / clip_rms.clamp(min=1e-5),
                torch.ones_like(clip_rms),
            ).clamp(0.01, 100.0)
            st_in = st * norm_gain.unsqueeze(-1)
        else:
            st_in = st

        left = st_in[:, 0, :]
        right = st_in[:, 1, :]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)

        side_rms = torch.sqrt(side.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
        stereo_mask = (side_rms > 1e-5).to(st.dtype).unsqueeze(-1)  # (B, 1, 1)

        lr_ri = self._stft_ri(torch.cat([left, right], dim=0), self.n_fft_long, self.win_long)
        l_ri, r_ri = lr_ri[:B], lr_ri[B:]
        m_ri = 0.5 * (l_ri + r_ri)
        s_ri = 0.5 * (l_ri - r_ri)

        mid_pwr = m_ri[..., 0].pow(2) + m_ri[..., 1].pow(2)
        side_pwr = s_ri[..., 0].pow(2) + s_ri[..., 1].pow(2)
        l_pwr = l_ri[..., 0].pow(2) + l_ri[..., 1].pow(2)
        r_pwr = r_ri[..., 0].pow(2) + r_ri[..., 1].pow(2)

        short_ri = self._stft_ri(mid, self.n_fft_short, self.win_short)
        short_pwr = short_ri[..., 0].pow(2) + short_ri[..., 1].pow(2)
        n_frames = min(mid_pwr.shape[1], short_pwr.shape[1])
        mid_pwr, side_pwr = mid_pwr[:, :n_frames], side_pwr[:, :n_frames]
        l_pwr, r_pwr = l_pwr[:, :n_frames], r_pwr[:, :n_frames]
        l_ri, r_ri = l_ri[:, :n_frames], r_ri[:, :n_frames]
        short_pwr = short_pwr[:, :n_frames]

        mid_all = torch.matmul(mid_pwr, self.mid_proj_fb)
        i1 = self.n_mels_mid
        i2 = i1 + self.n_cqt_bins
        i3 = i2 + 4
        mid_mel = torch.log(mid_all[:, :, :i1] + 1e-6)
        cqt_log = torch.log(mid_all[:, :, i1:i2] + 1e-6)
        band_e = mid_all[:, :, i2:i3]
        k_lufs_e = mid_all[:, :, i3 : i3 + 1].squeeze(-1)

        mid_short_mel = torch.log(torch.matmul(short_pwr, self.mel_short_fb) + 1e-6)
        side_mel = torch.log(torch.matmul(side_pwr, self.mel_side_fb) + 1e-6)

        eps = 1e-7
        l_b = torch.matmul(l_pwr, self.spatial_fb)
        r_b = torch.matmul(r_pwr, self.spatial_fb)
        cross_re = l_ri[..., 0] * r_ri[..., 0] + l_ri[..., 1] * r_ri[..., 1]
        cross_im = l_ri[..., 1] * r_ri[..., 0] - l_ri[..., 0] * r_ri[..., 1]
        c_re_b = torch.matmul(cross_re, self.spatial_fb)
        c_im_b = torch.matmul(cross_im, self.spatial_fb)
        denom_b = torch.sqrt((l_b + eps) * (r_b + eps))
        ild = torch.clamp(torch.log((l_b + eps) / (r_b + eps)), -5.0, 5.0)
        icc_cos = torch.clamp(c_re_b / denom_b, -1.0, 1.0)
        ipd_sin = torch.clamp(c_im_b / denom_b, -1.0, 1.0)
        mid_e = mid_pwr.mean(dim=-1)
        side_e = side_pwr.mean(dim=-1)
        stereo_width = (side_e / (mid_e + side_e + eps)) * stereo_mask.squeeze(-1)
        spatial_feats = torch.cat([ild, icc_cos, ipd_sin, stereo_width.unsqueeze(-1)], dim=-1)

        m2d = mid_mel.unsqueeze(1)
        harm = F.avg_pool2d(m2d, kernel_size=(9, 1), stride=1, padding=(4, 0)).squeeze(1)
        perc = F.avg_pool2d(m2d, kernel_size=(1, 9), stride=1, padding=(0, 4)).squeeze(1)
        h_e = F.relu(harm - perc).mean(dim=-1)
        p_e = F.relu(perc - harm).mean(dim=-1)
        hpss_feats = torch.stack(
            [
                h_e / (h_e + p_e + eps),
                p_e / (h_e + p_e + eps),
                F.pad(F.relu(harm[:, 1:] - harm[:, :-1]).mean(dim=-1), (1, 0)),
                F.pad(F.relu(perc[:, 1:] - perc[:, :-1]).mean(dim=-1), (1, 0)),
            ],
            dim=-1,
        )

        # 100% pure-mid energy/crest/flux/LUFS descriptors (strictly mono-invariant!)
        hop = self.hop_length
        t_use = n_frames * hop
        mid_trim = mid[:, :t_use]
        rms_short = torch.sqrt(F.avg_pool1d(mid_trim.pow(2).unsqueeze(1), hop, hop).squeeze(1) + eps)
        peak_short = F.max_pool1d(mid_trim.abs().unsqueeze(1), hop, hop).squeeze(1)
        rms_mid = F.avg_pool1d(rms_short.unsqueeze(1), 11, 1, 5).squeeze(1)
        rms_long = F.avg_pool1d(rms_short.unsqueeze(1), 49, 1, 24).squeeze(1)
        log_rms_short = torch.log(rms_short + 1e-5) / 10.0
        log_rms_mid = torch.log(rms_mid + 1e-5) / 10.0
        log_rms_long = torch.log(rms_long + 1e-5) / 10.0
        crest_norm = torch.clamp(20.0 * torch.log10((peak_short + eps) / (rms_short + eps)), 0.0, 36.0) / 36.0
        k_lufs_log = torch.log(k_lufs_e + 1e-6) / 10.0
        band_log = torch.log(band_e + 1e-6) / 10.0
        flux = F.pad(F.relu(mid_short_mel[:, 1:] - mid_short_mel[:, :-1]).mean(dim=-1), (1, 0))
        rms_jump = torch.clamp(log_rms_short - log_rms_long, -1.0, 1.0)

        energy_feats = torch.cat(
            [
                log_rms_short.unsqueeze(-1),
                log_rms_mid.unsqueeze(-1),
                log_rms_long.unsqueeze(-1),
                crest_norm.unsqueeze(-1),
                rms_jump.unsqueeze(-1),
                band_log,
                flux.unsqueeze(-1),
                k_lufs_log.unsqueeze(-1),
            ],
            dim=-1,
        )

        aux_stats = torch.stack([log_rms_short, crest_norm, flux, stereo_width], dim=-1)
        if self.normalize_loudness:
            raw_rms_f = torch.sqrt(F.avg_pool1d(raw_mid[:, :t_use].pow(2).unsqueeze(1), hop, hop).squeeze(1) + eps)
            raw_log_rms = torch.log(raw_rms_f + 1e-5) / 10.0
            aux_stats = torch.cat([raw_log_rms.unsqueeze(-1), aux_stats[:, :, 1:]], dim=-1)

        # Layout: [all pure-mid mono-safe branches | stereo-only masked branches]
        mid_long_n = self.norm_mid_long(mid_mel)
        mid_short_n = self.norm_mid_short(mid_short_mel)
        cqt_n = self.norm_cqt(cqt_log)
        hpss_n = self.norm_hpss(hpss_feats)
        energy_n = self.norm_energy(energy_feats)
        side_n = self.norm_side(side_mel) * stereo_mask
        spatial_n = self.norm_spatial(spatial_feats) * stereo_mask

        cat = torch.cat([mid_long_n, mid_short_n, cqt_n, hpss_n, energy_n, side_n, spatial_n], dim=-1)
        return cat.transpose(1, 2).contiguous(), aux_stats


class Nano32kDualResEncoder(EigenRhythmEncoderV1):
    """A43: `nano` encoder using `DualResStereo32kFrontend` at 32 kHz."""

    def __init__(self, cfg: EncoderV1Config | None = None):
        c = cfg or EncoderV1Config.nano(with_teacher_heads=True)
        c32 = EncoderV1Config(
            **{
                **c.to_dict(),
                "mrl_dims": tuple(c.mrl_dims),
                "sample_rate": 32_000,
                "hop_length": 320,
                "chunk_samples": 32_000 * 15,
            }
        )
        super().__init__(c32)
        self.frontend = DualResStereo32kFrontend(sample_rate=32_000, hop_length=320)

        class _Conv1dSubStem(nn.Module):
            def __init__(self, in_ch: int, mid_ch: int, d_model: int) -> None:
                super().__init__()
                self.conv1 = nn.Conv1d(in_ch, mid_ch, kernel_size=5, stride=2, padding=2)
                self.conv2 = nn.Conv1d(mid_ch, d_model, kernel_size=5, stride=2, padding=2)
                self.norm = RMSNorm(d_model)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = F.silu(self.conv1(x))
                h = F.silu(self.conv2(h))
                return self.norm(h.transpose(1, 2).contiguous())

        self.stem = _Conv1dSubStem(self.frontend.out_channels, c32.subsampling_mid, c32.d_model)


class AggNetTrackPool(nn.Module):
    """A47: Variable-bag track aggregator with domain-invariant `z_core` + gated `z_arc`."""

    def __init__(self, embed_dim: int, *, arc_dim: int = 64, n_heads: int = 4):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.arc_dim = int(arc_dim)
        self.core_score = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, max(embed_dim // 2, 16)),
            nn.Tanh(),
            nn.Linear(max(embed_dim // 2, 16), 1, bias=False),
        )
        self.core_proj = nn.Linear(embed_dim, embed_dim)

        self.pos_proj = nn.Linear(1, embed_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=2 * embed_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.arc_encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.arc_pool = nn.Linear(embed_dim, 1, bias=False)
        self.arc_head = nn.Linear(embed_dim, arc_dim)
        self.arc_to_core = nn.Linear(arc_dim, embed_dim)

    def forward(
        self,
        crop_embs: torch.Tensor,
        frac_pos: torch.Tensor,
        cov_span_s: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        w_core = torch.softmax(self.core_score(crop_embs), dim=1)
        z_core = F.normalize(self.core_proj((crop_embs * w_core).sum(dim=1)), dim=-1)

        h_arc = self.arc_encoder(crop_embs + self.pos_proj(frac_pos))
        w_arc = torch.softmax(self.arc_pool(h_arc), dim=1)
        z_arc = F.normalize(self.arc_head((h_arc * w_arc).sum(dim=1)), dim=-1)

        alpha_cov = torch.sigmoid((cov_span_s - 45.0) / 10.0)
        z_track = F.normalize(z_core + alpha_cov * self.arc_to_core(z_arc), dim=-1)
        return {"z_core": z_core, "z_arc": z_arc, "alpha_cov": alpha_cov, "z_track": z_track}


_UNIT_NORM_OUTPUT_KEYS = frozenset({
    "stream_compact",
    "mulan_emb",
    "cf_emb",
    "clap2_emb",
    "clap2_teacher",
    "mert_teacher_groups",
    "cf_svd",
})


class NanoMultiCropAggNet(nn.Module):
    """A47: Wraps `nano` encoder + `AggNetTrackPool` over `S` multi-crops (e.g. `5x12s` or `1x30s`)."""

    def __init__(self, cfg: EncoderV1Config | None = None, *, arc_dim: int = 32):
        super().__init__()
        c = cfg or EncoderV1Config.nano(with_teacher_heads=True)
        self.cfg = c
        self.encoder = EigenRhythmEncoderV1(c)
        n_heads = 4 if c.cf_dim % 4 == 0 else 2
        self.aggnet = AggNetTrackPool(c.cf_dim, arc_dim=arc_dim, n_heads=n_heads)

    def forward(
        self,
        crops_audio: torch.Tensor,
        *,
        frac_pos: torch.Tensor | None = None,
        cov_span_s: torch.Tensor | None = None,
        return_teacher: bool = False,
    ) -> dict[str, torch.Tensor]:
        if crops_audio.ndim == 3:
            crops_audio = crops_audio.unsqueeze(1)
        B, S, C, T = crops_audio.shape
        flat_out = self.encoder(crops_audio.reshape(B * S, C, T), return_teacher=return_teacher)
        crop_cf = flat_out["cf_emb"].reshape(B, S, -1)

        if frac_pos is None:
            pos = torch.linspace(0.1, 0.9, S, device=crops_audio.device, dtype=crop_cf.dtype)
            frac_pos = pos.view(1, S, 1).expand(B, S, 1)
        if cov_span_s is None:
            span_val = 60.0 if S >= 4 else 30.0
            cov_span_s = torch.full((B, 1), span_val, device=crops_audio.device, dtype=crop_cf.dtype)

        agg = self.aggnet(crop_cf, frac_pos, cov_span_s)
        pooled_flat: dict[str, torch.Tensor] = {}
        for k, v in flat_out.items():
            avg_v = v.reshape(B, S, *v.shape[1:]).mean(dim=1)
            # Re-normalize unit-norm heads after multi-crop averaging so norm stays == 1.0
            if k in _UNIT_NORM_OUTPUT_KEYS:
                avg_v = F.normalize(avg_v, dim=-1)
            pooled_flat[k] = avg_v

        return {
            **pooled_flat,
            "cf_emb": agg["z_track"],
            "z_core": agg["z_core"],
            "z_arc": agg["z_arc"],
            "alpha_cov": agg["alpha_cov"],
            "crop_cf": crop_cf,
        }


# ---------------------------------------------------------------------------
# 4. Real `#530` / `phase7_v12` Data & Live Teacher Loaders (Zero Silent Fallback!)
# ---------------------------------------------------------------------------


def _require_live_data_dir(data_dir: Path | None, *, probe_id: str) -> Path:
    if data_dir is None or not Path(data_dir).exists():
        raise RuntimeError(
            f"[{probe_id}] Live mode (`dry_run=False`) requires an existing --data-dir with real "
            f"audio/teacher caches (got {data_dir!r}); synthetic Gaussian fallback is forbidden in live mode."
        )
    return Path(data_dir)


def _probe_audio_source_sr(audio_paths: list[Path]) -> int:
    """Inspect real source audio sample rate via `soundfile.info` (strictly for A43 >=32 kHz check)."""
    if not audio_paths:
        return 0
    import soundfile as sf

    for p in audio_paths[:8]:
        try:
            info = sf.info(str(p))
            if info.samplerate > 0:
                return int(info.samplerate)
        except Exception:
            continue
    return 0


def _load_audio_resampled(
    path: Path,
    *,
    target_sr: int,
    max_s: float = 15.0,
    mono: bool = True,
    rms_norm: bool = True,
) -> np.ndarray:
    """Decode audio to exact native teacher sample rate (`16/24/32/44.1 kHz`) with `-16 dBFS` norm."""
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    # wav: (T, C) -> (C, T)
    arr = wav.T
    if mono:
        arr = arr.mean(axis=0, keepdims=True)
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2]

    if sr != target_sr:
        import torchaudio

        t = torch.from_numpy(arr)
        arr = torchaudio.functional.resample(t, sr, target_sr).numpy()

    n_want = int(round(target_sr * max_s))
    if arr.shape[1] >= n_want:
        arr = arr[:, :n_want]
    else:
        arr = np.pad(arr, ((0, 0), (0, n_want - arr.shape[1])), mode="constant")

    if rms_norm:
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        if rms > 1e-5:
            gain = float(np.clip(TARGET_RMS_MINUS_16_DBFS / rms, 0.05, 20.0))
            scaled = arr * gain
            # C1 tanh soft-clip above knee=0.85
            knee = 0.85
            headroom = 1.0 - knee
            ay = np.abs(scaled)
            arr = np.where(ay > knee, np.sign(scaled) * (knee + headroom * np.tanh((ay - knee) / headroom)), scaled)
    return arr[0].astype(np.float32) if mono else arr.astype(np.float32)


def _tar_has_npz_teachers(tar_path: Path) -> bool:
    """Return True iff `.tar` shard actually contains paired `.npz` teacher files."""
    import tarfile

    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for m in tf:
                if m.isfile() and m.name.lower().endswith(".npz"):
                    return True
    except Exception:
        return False
    return False


def _fit_train_only_dim_projector(
    arr: np.ndarray,
    train_indices: np.ndarray,
    *,
    target_dim: int = 512,
    whiteners_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a zero-leakage `(mean, proj_matrix)` mapping `in_dim -> target_dim` (e.g. CLAP2 960 -> 512).

    Prefers pre-fitted `whiteners_v12.npz` when present (supporting `clap2_comp` + `clap2_inv`
    as well as `clap2_W`/`clap2_proj`); otherwise fits a strictly train-only PCA/SVD projection
    on `arr[train_indices]` (with deterministic QR extension if `N_tr < target_dim`).
    """
    in_dim = int(arr.shape[-1])
    if whiteners_path is not None and whiteners_path.is_file():
        with np.load(whiteners_path, allow_pickle=False) as wd:
            mu = None
            for mk in ("clap2_mean", "clap2_l_mean", "clap2_mu"):
                if mk in wd.files and wd[mk].shape[-1] == in_dim:
                    mu = np.asarray(wd[mk], dtype=np.float32).reshape(1, in_dim)
                    break
            inv_scale = None
            if "clap2_inv" in wd.files and wd["clap2_inv"].size == target_dim:
                inv_scale = np.asarray(wd["clap2_inv"], dtype=np.float32).reshape(1, target_dim)
            for wk in ("clap2_comp", "clap2_W", "clap2_proj", "clap2_pca", "clap2_l_W", "clap2_l_proj"):
                if wk in wd.files:
                    W = np.asarray(wd[wk], dtype=np.float32)
                    if W.shape == (in_dim, target_dim):
                        if wk == "clap2_comp" and inv_scale is not None:
                            W = W * inv_scale
                        return (mu if mu is not None else np.zeros((1, in_dim), dtype=np.float32)), W
                    if W.shape == (target_dim, in_dim):
                        Wt = W.T
                        if wk == "clap2_comp" and inv_scale is not None:
                            Wt = Wt * inv_scale
                        return (mu if mu is not None else np.zeros((1, in_dim), dtype=np.float32)), Wt

    tr_slice = np.asarray(arr[train_indices], dtype=np.float64).reshape(-1, in_dim)
    mu = tr_slice.mean(axis=0, keepdims=True)
    xc = tr_slice - mu
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    basis = vt[: min(target_dim, vt.shape[0])].T  # (in_dim, r)
    if basis.shape[1] < target_dim:
        # Deterministic orthogonal completion when train subset has fewer rows than target_dim
        rng = np.random.default_rng(1337)
        extra = rng.standard_normal((in_dim, target_dim - basis.shape[1]))
        q, _ = np.linalg.qr(np.concatenate([basis, extra], axis=1))
        basis = q[:, :target_dim]
    return mu.astype(np.float32), basis.astype(np.float32)


def _normalize_audio_key(raw: str) -> str:
    return str(raw).strip().replace("/", "_").replace(":", "_").lower()


def _compute_waveform_trajectory_6(wav: torch.Tensor) -> torch.Tensor:
    """Compute real 6-slot log-RMS energy trajectory from stereo/mono waveform `(C, T)` -> `(6,)`."""
    mono = wav.mean(dim=0) if wav.ndim == 2 else wav
    T = int(mono.shape[-1])
    k = 6
    if T < k:
        return torch.zeros(k, dtype=torch.float32)
    slot = T // k
    chunks = mono[: slot * k].view(k, slot)
    rms = torch.sqrt(chunks.pow(2).mean(dim=-1) + 1e-8)
    mean_rms = rms.mean().clamp_min(1e-6)
    traj = torch.log10((rms / mean_rms).clamp_min(1e-3)).clamp(-2.0, 2.0)
    return traj.to(torch.float32)


_RAM_AUDIO_CACHE: dict[tuple[str, int, float, bool], dict[int, np.ndarray]] = {}


def _preload_ram_audio_cache(
    cache_key: tuple[str, int, float, bool],
    row_to_fps: dict[int, list[Path]],
    *,
    sample_rate: int,
    max_s: float,
    concat_chunks: bool,
) -> dict[int, np.ndarray]:
    """Decode & resample audio files ONCE into compact int16 RAM cache (~5-11 GB) for 20x GPU throughput."""
    if cache_key in _RAM_AUDIO_CACHE:
        return _RAM_AUDIO_CACHE[cache_key]
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.perf_counter()
    items = list(row_to_fps.items())
    want_n = int(round(sample_rate * max_s))

    def _dec_one(pair: tuple[int, list[Path]]) -> tuple[int, np.ndarray]:
        row, fps = pair
        if concat_chunks and len(fps) >= 2:
            w0 = _load_audio_resampled(fps[0], target_sr=sample_rate, max_s=15.0, mono=False, rms_norm=False)
            w1 = _load_audio_resampled(fps[1], target_sr=sample_rate, max_s=15.0, mono=False, rms_norm=False)
            arr = np.concatenate([w0, w1], axis=-1)
        else:
            arr = _load_audio_resampled(fps[0], target_sr=sample_rate, max_s=max_s, mono=False, rms_norm=False)
        if arr.shape[1] >= want_n:
            arr = arr[:, :want_n]
        else:
            arr = np.pad(arr, ((0, 0), (0, want_n - arr.shape[1])), mode="constant")
        # Store stereo only if channels actually differ, else mono (saves 50% RAM!)
        if np.allclose(arr[0], arr[1], atol=1e-5):
            arr_store = arr[0:1]
        else:
            arr_store = arr
        q16 = np.clip(np.round(arr_store * 32767.0), -32768, 32767).astype(np.int16)
        return row, q16

    n_workers = min(8, max(2, os.cpu_count() or 4))
    out: dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for row, q16 in pool.map(_dec_one, items):
            out[row] = q16
    gb = sum(v.nbytes for v in out.values()) / 1e9
    print(f"[wave2b-ram] preloaded {len(out)} clips ({gb:.2f} GB int16 @ {sample_rate}Hz, {max_s:.1f}s) in {time.perf_counter()-t0:.1f}s", flush=True)
    _RAM_AUDIO_CACHE[cache_key] = out
    return out


class Phase7V12ArrayDataset(torch.utils.data.Dataset):
    """Dataset reading `#530` `phase7_v12` (or `a43_stereo44k`) paired audio + teacher store.

    Enforces exact `(audio_path, teacher_row)` key matching (handling `bench_train_manifest.json`,
    `cc_manifest.json`, `a43_teachers.npz`, filename/stem; ZERO silent `row % len(...)` modulo
    mismatching!), projects raw `960-d` `clap2_l` into `target_clap2_dim` (`512-d`) using
    `whiteners_v12.npz` (`clap2_comp * clap2_inv`) or train-only PCA, loads `stage2_cf_targets.npz`
    (`svd_256` -> `cf`, `svd_64` -> `cf_svd`, `track_artist_id`), and optionally concatenates
    `chunks[0] + chunks[1]` for 30s real audio (`A47`).
    """

    def __init__(
        self,
        pack_dir: Path,
        audio_dir: Path,
        indices: np.ndarray,
        *,
        sample_rate: int = 24_000,
        chunk_samples: int = 24_000 * 15,
        n_crops: int = 1,
        crop_samples: int | None = None,
        target_clap2_dim: int = 512,
        clap2_projector: tuple[np.ndarray, np.ndarray] | None = None,
        train_indices_for_proj: np.ndarray | None = None,
        min_matched: int = 64,
        concat_chunks: bool = False,
        preload_ram: bool = False,
    ):
        self.pack_dir = Path(pack_dir)
        self.audio_dir = Path(audio_dir)
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)
        self.n_crops = int(n_crops)
        self.crop_samples = int(crop_samples or chunk_samples)
        self.target_clap2_dim = int(target_clap2_dim)
        self.concat_chunks = bool(concat_chunks)
        self._ram_cache: dict[int, np.ndarray] | None = None

        core_p = self.pack_dir / "bench_teachers_core.npz"
        is_a43_pack = False
        if not core_p.is_file() and (self.pack_dir / "a43_teachers.npz").is_file():
            core_p = self.pack_dir / "a43_teachers.npz"
            is_a43_pack = True

        self.filenames_by_row: list[str] | None = None
        self.artist_ids_all: np.ndarray | None = None
        self.explicit_train_mask: np.ndarray | None = None
        with np.load(core_p, allow_pickle=False) as d:
            self.keys = [str(k) for k in d["keys"].tolist()] if "keys" in d.files else []
            if "filenames" in d.files:
                self.filenames_by_row = [str(x) for x in d["filenames"].tolist()]
            if "artist_id" in d.files:
                self.artist_ids_all = np.asarray(d["artist_id"], dtype=np.int64)
            if "train_mask" in d.files:
                self.explicit_train_mask = np.asarray(d["train_mask"], dtype=bool)
            self.mulan = np.array(d["mulan"], dtype=np.float32) if "mulan" in d.files else None
            self.clap2 = np.array(d["clap2_l"], dtype=np.float32) if "clap2_l" in d.files else None
            self.mert = np.array(d["mert_330m"], dtype=np.float32) if "mert_330m" in d.files else None
            self.stem_active = np.array(d["stem_active"], dtype=np.float32) if "stem_active" in d.files else None
            self.dynamics = np.array(d["dynamics"], dtype=np.float32) if "dynamics" in d.files else None

        ot_p = self.pack_dir / ("a43_omar_temporal.npy" if is_a43_pack else "bench_omar_temporal.npy")
        os_p = self.pack_dir / ("a43_omar_stems.npy" if is_a43_pack else "bench_omar_stems_w.npy")
        if not os_p.exists() and not is_a43_pack:
            os_p = self.pack_dir / "bench_omar_stems.npy"
        self.omar_mix = np.load(ot_p, mmap_mode="r") if ot_p.exists() else None
        self.omar_stems = np.load(os_p, mmap_mode="r") if os_p.exists() else None

        cf_p = self.pack_dir / "stage2_cf_targets.npz"
        self.cf_targets: np.ndarray | None = None
        self.cf_svd_targets: np.ndarray | None = None
        self.cf_mask: np.ndarray | None = None
        if cf_p.exists():
            with np.load(cf_p, allow_pickle=False) as cfd:
                for ck in ("cf", "cf_emb", "cf_target", "z_cf", "svd_256"):
                    if ck in cfd.files:
                        self.cf_targets = np.array(cfd[ck], dtype=np.float32)
                        break
                for sk in ("cf_svd", "svd_64", "svd"):
                    if sk in cfd.files:
                        self.cf_svd_targets = np.array(cfd[sk], dtype=np.float32)
                        break
                if "svd_mask" in cfd.files:
                    self.cf_mask = np.asarray(cfd["svd_mask"], dtype=bool)
                if "track_artist_id" in cfd.files and self.artist_ids_all is None:
                    self.artist_ids_all = np.asarray(cfd["track_artist_id"], dtype=np.int64)

        # Build exact audio lookup
        audio_files = sorted(
            p for ext in ("*.opus", "*.flac", "*.wav", "*.ogg", "*.mp3") for p in self.audio_dir.glob(ext)
        )
        audio_lookup: dict[str, Path] = {}
        for p in audio_files:
            audio_lookup[p.name] = p
            audio_lookup[p.stem] = p
            audio_lookup[_normalize_audio_key(p.stem)] = p
            audio_lookup[_normalize_audio_key(p.name)] = p

        # Read `bench_train_manifest.json` (actual HF phase7_v12/local_pack manifest)
        row_chunks: dict[int, list[Path]] = {}
        bench_man_p = self.pack_dir / "bench_train_manifest.json"
        if bench_man_p.is_file():
            try:
                bman = json.loads(bench_man_p.read_text(encoding="utf-8"))
                if isinstance(bman, list) and bman:
                    if not self.keys:
                        self.keys = [str(ent.get("key", f"row:{i}")) for i, ent in enumerate(bman)]
                    if self.artist_ids_all is None and "artist_id" in bman[0]:
                        self.artist_ids_all = np.asarray(
                            [int(ent.get("artist_id", i)) for i, ent in enumerate(bman)], dtype=np.int64
                        )
                    for i, ent in enumerate(bman):
                        lidx = int(ent.get("local_idx", i))
                        chs = ent.get("chunks") or []
                        fps = []
                        for ch in chs:
                            fp = audio_lookup.get(Path(str(ch)).name) or audio_lookup.get(Path(str(ch)).stem)
                            if fp is not None:
                                fps.append(fp)
                        if fps:
                            row_chunks[lidx] = fps
                            k_str = str(ent.get("key", ""))
                            if k_str:
                                audio_lookup[k_str] = fps[0]
                                audio_lookup[_normalize_audio_key(k_str)] = fps[0]
            except Exception:
                pass

        for man_p in (self.pack_dir / "cc_manifest.json", self.pack_dir.parent / "cc_manifest.json"):
            if man_p.is_file():
                try:
                    raw_man = json.loads(man_p.read_text(encoding="utf-8"))
                    entries = raw_man if isinstance(raw_man, list) else raw_man.get("items", raw_man.get("tracks", []))
                    for ent in entries:
                        if not isinstance(ent, dict):
                            continue
                        fname = ent.get("filename") or ent.get("audio_file") or ent.get("path") or ent.get("chunk_path")
                        if not fname:
                            continue
                        fp = audio_lookup.get(Path(str(fname)).name) or audio_lookup.get(Path(str(fname)).stem)
                        if fp is None:
                            continue
                        for id_field in ("chunk_id", "key", "track_id", "id"):
                            val = ent.get(id_field)
                            if val is not None:
                                audio_lookup[str(val)] = fp
                                audio_lookup[_normalize_audio_key(str(val))] = fp
                except Exception:
                    pass

        req_idx = np.asarray(indices, dtype=np.int64)
        matched: list[tuple[int, str, list[Path]]] = []
        for row in req_idx.tolist():
            if row < 0 or row >= len(self.keys):
                continue
            key = self.keys[row]
            fps = row_chunks.get(row)
            if not fps:
                cand_name = self.filenames_by_row[row] if (self.filenames_by_row and row < len(self.filenames_by_row)) else key
                fp = (
                    audio_lookup.get(cand_name)
                    or audio_lookup.get(key)
                    or audio_lookup.get(_normalize_audio_key(cand_name))
                    or audio_lookup.get(_normalize_audio_key(key))
                )
                if fp is not None:
                    fps = [fp]
            if fps:
                matched.append((row, key, fps))
        if len(matched) < int(min_matched):
            raise RuntimeError(
                f"Phase7V12ArrayDataset exact key matching found only {len(matched)}/{len(req_idx)} "
                f"matched (audio, teacher) pairs (minimum required: {min_matched}). "
                "Refusing silent modulo fallback to prevent pairing mismatched audio and teacher rows."
            )
        self.matched_pairs: list[tuple[int, str, Path]] = [(r, k, fps[0]) for r, k, fps in matched]
        self._matched_chunks: list[list[Path]] = [fps for _, _, fps in matched]
        self.indices = np.asarray([r for r, _, _ in matched], dtype=np.int64)

        if preload_ram:
            want_s = 30.0 if (self.concat_chunks or self.n_crops > 1) else (float(self.chunk_samples) / float(self.sample_rate))
            ck = (str(self.audio_dir.resolve()), self.sample_rate, round(want_s, 2), self.concat_chunks)
            row_to_fps = {r: fps for r, _, fps in matched}
            if ck in _RAM_AUDIO_CACHE:
                missing_fps = {r: fps for r, fps in row_to_fps.items() if r not in _RAM_AUDIO_CACHE[ck]}
                if missing_fps:
                    extra = _preload_ram_audio_cache(
                        (ck[0] + f":extra:{len(missing_fps)}", ck[1], ck[2], ck[3]),
                        missing_fps, sample_rate=self.sample_rate, max_s=want_s, concat_chunks=self.concat_chunks,
                    )
                    _RAM_AUDIO_CACHE[ck].update(extra)
                self._ram_cache = _RAM_AUDIO_CACHE[ck]
            else:
                self._ram_cache = _preload_ram_audio_cache(
                    ck, row_to_fps, sample_rate=self.sample_rate, max_s=want_s, concat_chunks=self.concat_chunks,
                )

        # CLAP2 960-d -> 512-d projection (whiteners_v12.npz or strictly train-only PCA)
        self.clap2_projector: tuple[np.ndarray, np.ndarray] | None = clap2_projector
        if self.clap2 is not None and int(self.clap2.shape[-1]) != self.target_clap2_dim and self.clap2_projector is None:
            w_path = None
            for cand_w in (
                self.pack_dir / "whiteners_v12.npz",
                self.pack_dir.parent / "whiteners_v12.npz",
                self.pack_dir.parent / "checkpoints" / "whiteners_v12.npz",
            ):
                if cand_w.is_file():
                    w_path = cand_w
                    break
            fit_idx = train_indices_for_proj if train_indices_for_proj is not None else self.indices
            self.clap2_projector = _fit_train_only_dim_projector(
                self.clap2, np.asarray(fit_idx, dtype=np.int64), target_dim=self.target_clap2_dim, whiteners_path=w_path
            )

    def available_teacher_keys(self) -> set[str]:
        ks = {"trajectory"}
        if self.mulan is not None:
            ks.add("mulan")
        if self.clap2 is not None:
            ks.add("clap2")
        if self.mert is not None:
            ks.add("mert_groups")
        if self.stem_active is not None:
            ks.add("stem_active")
        if self.dynamics is not None:
            ks.add("dynamics")
        if self.omar_mix is not None:
            ks.add("omar_mix")
        if self.omar_stems is not None:
            ks.add("omar_stems")
        if self.cf_targets is not None:
            ks.add("cf")
        if self.cf_svd_targets is not None:
            ks.add("cf_svd")
        return ks

    def __len__(self) -> int:
        return len(self.matched_pairs)

    def __getitem__(self, pos: int) -> dict[str, Any]:
        row, key, p = self.matched_pairs[pos]
        fps = self._matched_chunks[pos]
        want_s = float(self.chunk_samples) / float(self.sample_rate)
        if self._ram_cache is not None and row in self._ram_cache:
            q16 = self._ram_cache[row]
            arr = (q16.astype(np.float32) * (1.0 / 32767.0))
            if arr.shape[0] == 1:
                arr = np.repeat(arr, 2, axis=0)
            wav = torch.from_numpy(arr)
        elif self.concat_chunks and len(fps) >= 2:
            # Concatenate real chunks 0 + 1 (e.g. 2x15s = 30.0s real audio, ZERO silence padding!)
            w0 = _load_audio_resampled(fps[0], target_sr=self.sample_rate, max_s=15.0, mono=False, rms_norm=False)
            w1 = _load_audio_resampled(fps[1], target_sr=self.sample_rate, max_s=15.0, mono=False, rms_norm=False)
            wav = torch.from_numpy(np.concatenate([w0, w1], axis=-1))  # (2, 30s)
        else:
            max_load_s = max(want_s, 30.0) if self.n_crops > 1 else want_s
            wav_np = _load_audio_resampled(
                p,
                target_sr=self.sample_rate,
                max_s=max_load_s,
                mono=False,
                rms_norm=False,
            )
            wav = torch.from_numpy(wav_np)  # (2, T_full)

        if self.n_crops > 1:
            audio = _extract_clean_multi_crops(wav, n_crops=self.n_crops, crop_samples=self.crop_samples)
            traj_wav = wav
        else:
            T_w = wav.shape[-1]
            if T_w >= self.chunk_samples:
                audio = wav[:, : self.chunk_samples]
            else:
                audio = F.pad(wav, (0, self.chunk_samples - T_w))
            traj_wav = audio

        teachers: dict[str, torch.Tensor] = {"trajectory": _compute_waveform_trajectory_6(traj_wav)}
        use_two = self.concat_chunks and len(fps) >= 2
        if self.mulan is not None:
            v = self.mulan[row]
            teachers["mulan"] = torch.from_numpy((v[:2].mean(axis=0) if use_two else v.mean(axis=0)) if v.ndim == 2 else v)
        if self.clap2 is not None:
            v = self.clap2[row]
            c_vec = (v[:2].mean(axis=0) if use_two else v.mean(axis=0)) if v.ndim == 2 else v
            if self.clap2_projector is not None:
                mu_c, W_c = self.clap2_projector
                c_vec = ((c_vec[None, :] - mu_c) @ W_c)[0]
                c_vec = c_vec / max(float(np.linalg.norm(c_vec)), 1e-8)
            teachers["clap2"] = torch.from_numpy(c_vec.astype(np.float32))
        if self.mert is not None:
            v = self.mert[row]
            teachers["mert"] = torch.from_numpy((v[:2].mean(axis=0) if use_two else v.mean(axis=0)) if v.ndim == 3 else v)
        if self.stem_active is not None:
            v = self.stem_active[row]
            teachers["stem_active"] = torch.from_numpy((v[:2].mean(axis=0) if use_two else v.mean(axis=0)) if v.ndim == 2 else v)
        if self.dynamics is not None:
            v = self.dynamics[row]
            teachers["dynamics"] = torch.from_numpy((v[:2].mean(axis=0) if use_two else v.mean(axis=0)) if v.ndim == 2 else v)
        if self.omar_mix is not None:
            v = np.array(self.omar_mix[row], dtype=np.float32)
            teachers["omar_mix"] = torch.from_numpy((0.5 * (v[0] + v[1]) if use_two else v[0]) if v.ndim == 4 else v)
        if self.omar_stems is not None:
            v = np.array(self.omar_stems[row], dtype=np.float32)
            teachers["omar_stems"] = torch.from_numpy((0.5 * (v[0] + v[1]) if use_two else v[0]) if v.ndim == 4 else v)
        if self.cf_targets is not None and row < len(self.cf_targets):
            cf_v = self.cf_targets[row]
            if np.linalg.norm(cf_v) > 1e-6:
                teachers["cf"] = torch.from_numpy(cf_v)
            else:
                # Fallback to deterministic zero-norm-safe projection only for the ~2% unmasked rows
                teachers["cf"] = torch.zeros_like(torch.from_numpy(cf_v))
        if self.cf_svd_targets is not None and row < len(self.cf_svd_targets):
            teachers["cf_svd"] = torch.from_numpy(self.cf_svd_targets[row])
        return {"track_id": key, "audio": audio, "teachers": teachers}


def _extract_clean_multi_crops(wav: torch.Tensor, *, n_crops: int, crop_samples: int) -> torch.Tensor:
    """Extract `n_crops` windows cleanly within actual audio duration (zero artificial silence padding!).

    For a 30s track and `5x12s` crops, places 5 evenly spaced starts across `[0, 18s]`
    (`0.0, 4.5, 9.0, 13.5, 18.0s`) rather than zero-padding `[30s, 60s]` with silence.
    """
    C, T = wav.shape
    if T < crop_samples:
        wav = F.pad(wav, (0, crop_samples - T))
        T = crop_samples
    max_start = max(0, T - crop_samples)
    if n_crops == 1 or max_start == 0:
        starts = [0] * n_crops
    else:
        starts = [int(round(i * max_start / float(n_crops - 1))) for i in range(n_crops)]
    return torch.stack([wav[:, s : s + crop_samples] for s in starts], dim=0)  # (S, C, crop_samples)


def discover_real_distill_shards(data_dir: Path) -> tuple[list[Path], list[Path], int]:
    """Locate ONLY teacher-bearing `phase7_v12` `.tar` shards (NEVER audio-only `wave3_pack`!).

    Verifies every candidate `.tar` shard actually contains `.npz` teacher payloads.
    """
    candidates: list[Path] = []
    # Strictly teacher-bearing phase7_v12 locations ONLY (NEVER wave3_pack/audio_shards!)
    for rel in ("phase7_v12", "phase7_v12/shards", "phase7_v12/teacher_shards", "shards"):
        d = data_dir / rel
        if d.is_dir():
            candidates.extend(sorted(d.glob("*.tar")))
    seen: set[Path] = set()
    all_tars = [p for p in candidates if not (p in seen or seen.add(p))]
    shards = [p for p in all_tars if _tar_has_npz_teachers(p)]
    if not shards:
        raise RuntimeError(
            f"No teacher-bearing `.tar` shards (containing paired `.npz` teachers) found under "
            f"{data_dir}/phase7_v12 (audio-only `wave3_pack/audio_shards/*.tar` are strictly excluded!)."
        )
    if len(shards) >= 2:
        train_shards, val_shards = shards[:-1], shards[-1:]
    else:
        train_shards, val_shards = shards, shards

    src_sr = 24_000
    import io
    import tarfile

    try:
        import soundfile as sf

        with tarfile.open(shards[0], "r:*") as tf:
            for m in tf:
                if m.isfile() and Path(m.name).suffix.lower() in (".opus", ".flac", ".wav", ".ogg", ".mp3"):
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        src_sr = int(sf.info(io.BytesIO(fobj.read())).samplerate)
                        break
    except Exception:
        pass
    return train_shards, val_shards, src_sr


def discover_phase7_v12_array_pack(data_dir: Path) -> tuple[Path, Path, int] | None:
    """Detect `#530` `phase7_v12` array layout (`bench_teachers_core.npz` + audio dir) if present."""
    for rel in ("phase7_v12/local_pack", "phase7_v12", "local_pack"):
        pdir = data_dir / rel
        if (pdir / "bench_teachers_core.npz").is_file():
            for aud_rel in ("audio", "chunks", "../audio", "../chunks"):
                adir = (pdir / aud_rel).resolve()
                if adir.is_dir():
                    afs = [p for ext in ("*.opus", "*.flac", "*.wav", "*.mp3") for p in adir.glob(ext)]
                    if afs:
                        return pdir, adir, (_probe_audio_source_sr(afs) or 24_000)
    return None


def discover_a43_stereo44k_pack(data_dir: Path) -> tuple[Path, Path, int] | None:
    """Detect dedicated `>=32 kHz` stereo pack (`wave2b_inputs/a43_stereo44k`) for A43."""
    for rel in ("wave2b_inputs/a43_stereo44k", "a43_stereo44k"):
        pdir = data_dir / rel
        if (pdir / "a43_teachers.npz").is_file():
            for aud_rel in ("audio", "."):
                adir = (pdir / aud_rel).resolve()
                if adir.is_dir():
                    afs = [p for ext in ("*.mp3", "*.flac", "*.wav", "*.opus") for p in adir.glob(ext)]
                    if afs:
                        return pdir, adir, (_probe_audio_source_sr(afs) or 44_100)
    return None


def _resolve_wave2b_inputs_dir(data_dir: Path) -> Path:
    cand = data_dir / "wave2b_inputs"
    return cand if cand.is_dir() else data_dir


def _load_keyed_audio_concat(
    audio_dir: Path,
    keys: list[str],
    *,
    target_sr: int,
    max_s: float,
    mono: bool = True,
    rms_norm: bool = True,
) -> list[np.ndarray]:
    """Load audio aligned EXACTLY to `keys` in parallel, concatenating `<key>_0` + `<key>_1` when present."""
    from concurrent.futures import ThreadPoolExecutor

    all_files = sorted(p for ext in ("*.opus", "*.flac", "*.wav", "*.mp3", "*.ogg") for p in audio_dir.glob(ext))
    by_stem: dict[str, Path] = {p.stem: p for p in all_files}
    by_name: dict[str, Path] = {p.name: p for p in all_files}
    n_want = int(round(target_sr * max_s))

    def _load_one(k: str) -> np.ndarray:
        ks = str(k)
        p0 = by_stem.get(f"{ks}_0")
        p1 = by_stem.get(f"{ks}_1")
        if p0 is not None and p1 is not None and max_s > 15.0:
            w0 = _load_audio_resampled(p0, target_sr=target_sr, max_s=15.0, mono=mono, rms_norm=False)
            w1 = _load_audio_resampled(p1, target_sr=target_sr, max_s=max(1.0, max_s - 15.0), mono=mono, rms_norm=False)
            arr = np.concatenate([w0, w1], axis=-1)
        elif p0 is not None and p1 is not None and max_s <= 15.0:
            w0 = _load_audio_resampled(p0, target_sr=target_sr, max_s=10.0, mono=mono, rms_norm=False)
            w1 = _load_audio_resampled(p1, target_sr=target_sr, max_s=max(1.0, max_s - 10.0), mono=mono, rms_norm=False)
            arr = np.concatenate([w0, w1], axis=-1)
        else:
            p = by_stem.get(ks) or by_name.get(ks) or p0
            if p is None:
                raise FileNotFoundError(f"Missing audio file for key {ks!r} in {audio_dir}")
            arr = _load_audio_resampled(p, target_sr=target_sr, max_s=max_s, mono=mono, rms_norm=False)
        if arr.ndim == 1:
            arr = arr[:n_want] if len(arr) >= n_want else np.pad(arr, (0, n_want - len(arr)))
        else:
            arr = arr[:, :n_want] if arr.shape[1] >= n_want else np.pad(arr, ((0, 0), (0, n_want - arr.shape[1])))
        if rms_norm:
            rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
            if rms > 1e-5:
                gain = float(np.clip(TARGET_RMS_MINUS_16_DBFS / rms, 0.05, 20.0))
                scaled = arr * gain
                knee = 0.85
                headroom = 1.0 - knee
                ay = np.abs(scaled)
                arr = np.where(ay > knee, np.sign(scaled) * (knee + headroom * np.tanh((ay - knee) / headroom)), scaled)
        return arr.astype(np.float32)

    n_workers = min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(_load_one, keys))


def _find_clap2_blocks(clap_model: nn.Module) -> nn.ModuleList | nn.Sequential | None:
    """Locate transformer blocks container (`ModuleList` or `Sequential`) inside `open_clip` CLAP2 audio encoder."""
    audio_mod = getattr(clap_model, "audio", None)
    if audio_mod is None:
        return None
    enc = getattr(audio_mod, "encoder", None)
    vit = getattr(enc, "vit", None) if enc is not None else None
    for cand in (
        getattr(vit, "blocks", None) if vit is not None else None,
        getattr(getattr(audio_mod, "trunk", None), "blocks", None),
        getattr(audio_mod, "blocks", None),
        getattr(getattr(audio_mod, "transformer", None), "resblocks", None),
    ):
        if isinstance(cand, (nn.ModuleList, nn.Sequential)) and len(cand) >= 4:
            return cand
    for _name, mod in audio_mod.named_modules():
        if isinstance(mod, (nn.ModuleList, nn.Sequential)) and len(mod) >= 8:
            return mod
    return None


def _align_teacher_dict(raw_teachers: dict[str, torch.Tensor], cfg: EncoderV1Config, device: torch.device) -> dict[str, torch.Tensor]:
    """Align `#530` `phase7_v12` / `ShardedTarDistillDataset` teacher keys to unified loss targets."""
    t: dict[str, torch.Tensor] = {}
    key_map = {
        "mulan": ("mulan_whitened", "mulan"),
        "clap2": ("clap2_whitened", "clap2", "clap2_l"),
        "mert_groups": ("mert", "mert_330m", "mert_groups"),
        "omar_mix": ("omar_mix", "omar_temporal"),
        "omar_stems": ("omar_stems",),
        "stem_active": ("stem_active",),
        "dynamics": ("dynamics", "dynamics_16"),
        "trajectory": ("trajectory",),
        "cf": ("cf", "cf_emb", "cf_target"),
        "cf_svd": ("cf_svd", "svd"),
    }
    for dst_k, aliases in key_map.items():
        for src_k in aliases:
            if src_k in raw_teachers and raw_teachers[src_k] is not None:
                v = raw_teachers[src_k].to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
                t[dst_k] = v
                break
    return t


def _extract_a07_teachers_live(
    p6_wavs_24k_raw: list[np.ndarray],
    p6_wavs_24k_norm: list[np.ndarray],
    p6_wavs_32k: list[np.ndarray],
    device: torch.device,
    *,
    ug1k_wavs_32k: list[np.ndarray] | None = None,
    mtt_wavs_24k_raw: list[np.ndarray] | None = None,
    mtt_wavs_24k_norm: list[np.ndarray] | None = None,
    mtt_wavs_32k: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Live Colab A07 extraction:
      - MERT-v1-330M baseline: plain mean-pool over `hidden_states[1:]` (24 kHz mono, -16 dBFS)
      - MERT-v2-30s & MERT-v2-FullSong: unstandardized raw float32 waveform per MERT2Model spec,
        all 24 Conformer block `hidden_states`, both plain mean-pool AND deterministic `EP/ALF`
      - CLAP2-L (`laion/clap2-large-audioxl-s1B`): dynamic mid-to-late block hooks (`[7,8,9,10]`
        for 12-layer NaFlexViT, `[16,18,20,22]` if depth>=23) + `EP/ALF` across `p6`, `ug1k`, `mtt`
    """
    from torch.nn.utils.rnn import pad_sequence
    from transformers import AutoModel  # type: ignore[import-not-found]

    extracted: dict[str, Any] = {}
    spec = TEACHER_CHECKPOINT_SPECS["A07"]

    def _run_mert_single(
        name: str,
        ckpt: str,
        use_ep_alf: bool,
        is_v2: bool,
        banks: list[tuple[str, list[np.ndarray]]],
    ) -> None:
        print(f"[A07] loading {name} ({ckpt})...", flush=True)
        try:
            mdl = AutoModel.from_pretrained(ckpt, trust_remote_code=True).to(device).eval()
            # transformers 5.x breaks `output_hidden_states` on MERT-v1 custom HubertEncoder_extend;
            # hook `mdl.encoder.layers` directly so all 24 layers are always captured!
            v1_cap: list[torch.Tensor] = []
            v1_hooks = []
            if not is_v2 and hasattr(mdl, "encoder") and hasattr(mdl.encoder, "layers"):
                for lyr in mdl.encoder.layers:
                    v1_hooks.append(
                        lyr.register_forward_hook(
                            lambda _m, _i, o: v1_cap.append((o[0] if isinstance(o, tuple) else o).detach().float().cpu())
                        )
                    )

            def _forward_mert_hs(x_in: torch.Tensor, _mdl: Any = mdl) -> np.ndarray:
                v1_cap.clear()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and is_v2)):
                    out = _mdl(input_values=x_in, output_hidden_states=True)
                if getattr(out, "hidden_states", None):
                    h_states = out.hidden_states if is_v2 else out.hidden_states[1:]
                    return torch.stack(h_states, dim=1).float().cpu().numpy()
                if v1_cap:
                    return torch.stack(v1_cap, dim=1).numpy()
                return out.last_hidden_state.unsqueeze(1).float().cpu().numpy()

            for key_prefix, wav_list in banks:
                if not wav_list:
                    continue
                wavs_arr = np.stack(wav_list, axis=0)  # (N, T)
                bs = 4 if wavs_arr.shape[1] > 24_000 * 20 else 8
                plain_chunks: list[np.ndarray] = []
                ep_chunks: list[np.ndarray] = []
                with torch.no_grad():
                    for i in range(0, len(wavs_arr), bs):
                        inp = torch.from_numpy(wavs_arr[i : i + bs]).to(device)
                        if not is_v2 and inp.shape[1] > 24_000 * 20:
                            half = inp.shape[1] // 2
                            hs1 = _forward_mert_hs(inp[:, :half])
                            hs2 = _forward_mert_hs(inp[:, half : 2 * half])
                            hs = np.concatenate([hs1, hs2], axis=2)
                        else:
                            hs = _forward_mert_hs(inp)
                        mean_p = hs.mean(axis=(1, 2))
                        mean_p /= np.maximum(np.linalg.norm(mean_p, axis=-1, keepdims=True), 1e-8)
                        plain_chunks.append(mean_p.astype(np.float32))
                        if use_ep_alf:
                            ep_chunks.append(apply_ep_alf_frozen_np(hs, n_segments=6))
                if use_ep_alf:
                    extracted[f"{key_prefix}{name}_plain"] = np.concatenate(plain_chunks, axis=0)
                    extracted[f"{key_prefix}{name}_ep_alf"] = np.concatenate(ep_chunks, axis=0)
                else:
                    extracted[f"{key_prefix}{name}"] = np.concatenate(plain_chunks, axis=0)
                print(f"[A07] finished {key_prefix}{name}: shape={plain_chunks[0].shape} x {len(plain_chunks)} batches", flush=True)
            for h in v1_hooks:
                h.remove()
            del mdl
        finally:
            _clear_cuda_cache()

    v1_banks: list[tuple[str, list[np.ndarray]]] = ([("", p6_wavs_24k_norm)] if p6_wavs_24k_norm else [])
    v2_banks: list[tuple[str, list[np.ndarray]]] = ([("", p6_wavs_24k_raw)] if p6_wavs_24k_raw else [])
    if mtt_wavs_24k_norm and mtt_wavs_24k_raw:
        v1_banks.append(("mtt_", mtt_wavs_24k_norm))
        v2_banks.append(("mtt_", mtt_wavs_24k_raw))

    if v1_banks:
        _run_mert_single("mert_v1_base", spec["mert_v1_baseline"], False, False, v1_banks)
    if v2_banks:
        _run_mert_single("mert_v2_30s", spec["mert_v2_30s"], True, True, v2_banks)
        _run_mert_single("mert_v2_fullsong", spec["mert_v2_fullsong"], True, True, v2_banks)

    # 2. CLAP2-L at 32 kHz mono via open_clip NaFlex patchifier + dynamic mid-layer hooks
    import open_clip  # type: ignore[import-not-found]

    print(f"[A07] loading CLAP2-L ({spec['clap2_l']})...", flush=True)
    try:
        hub = f"hf-hub:{spec['clap2_l']}"
        clap_m, clap_preproc_raw = open_clip.create_model_from_pretrained(hub)
        try:
            clap_preproc = clap_preproc_raw()
        except TypeError:
            clap_preproc = clap_preproc_raw
        clap_m = clap_m.to(device).eval()

        captured: list[torch.Tensor] = []
        hooks = []
        blocks_list = _find_clap2_blocks(clap_m)
        hooked_layers: list[int] = []
        if blocks_list is not None:
            n_blk = len(blocks_list)
            if n_blk >= 23:
                target_layers = [li for li in spec["clap2_mid_layers"] if li < n_blk]
            else:
                # 12-layer NaFlexViT: proportional mid-to-late layers (e.g. [7, 8, 9, 10])
                target_layers = sorted(set(
                    min(n_blk - 1, max(0, int(round(frac * (n_blk - 1)))))
                    for frac in (0.64, 0.73, 0.82, 0.91)
                ))
            for li in target_layers:
                hooked_layers.append(li)
                hooks.append(
                    blocks_list[li].register_forward_hook(
                        lambda _m, _i, o: captured.append((o[0] if isinstance(o, tuple) else o).detach().float().cpu())
                    )
                )
            print(f"[A07] CLAP2-L hooked layers {hooked_layers} out of {n_blk} blocks", flush=True)
        else:
            print("[A07] WARN: could not locate CLAP2-L transformer blocks for mid-layer hooks", flush=True)

        extracted["clap2_hooked_layers"] = np.array(hooked_layers, dtype=np.int64)

        def _run_clap2_bank(wav_list: list[np.ndarray], prefix: str, _clap_m: Any = clap_m) -> None:
            final_chunks: list[np.ndarray] = []
            mid_chunks: list[np.ndarray] = []
            with torch.no_grad():
                for i in range(0, len(wav_list), 8):
                    captured.clear()
                    items = [clap_preproc((torch.from_numpy(w).unsqueeze(0), spec["clap2_sr"])) for w in wav_list[i : i + 8]]
                    clap_batch = {
                        k: pad_sequence([x[k] for x in items], batch_first=True).to(device, non_blocking=(device.type == "cuda"))
                        for k in items[0]
                    }
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        emb = _clap_m.encode_audio(clap_batch, normalize=True).float().cpu().numpy()
                    final_chunks.append(emb.astype(np.float32))
                    if captured:
                        # Handle both (B, T, D) and (T, B, D)
                        b_sz = len(items)
                        norm_cap = [
                            t.transpose(0, 1) if (t.ndim == 3 and t.shape[0] != b_sz and t.shape[1] == b_sz) else t
                            for t in captured
                        ]
                        st = torch.stack(norm_cap, dim=1).numpy()
                        mid_chunks.append(apply_ep_alf_frozen_np(st, n_segments=spec["clap2_naflex_k"]))
            extracted[f"{prefix}clap2_final"] = np.concatenate(final_chunks, axis=0)
            if mid_chunks:
                extracted[f"{prefix}clap2_mid_ep_alf"] = np.concatenate(mid_chunks, axis=0)
            print(f"[A07] finished CLAP2-L {prefix}: n={len(wav_list)}, has_mid={bool(mid_chunks)}", flush=True)

        _run_clap2_bank(p6_wavs_32k, "p6_")
        if ug1k_wavs_32k:
            _run_clap2_bank(ug1k_wavs_32k, "ug1k_")
        if mtt_wavs_32k:
            _run_clap2_bank(mtt_wavs_32k, "mtt_")

        for h in hooks:
            h.remove()
        del clap_m
    finally:
        _clear_cuda_cache()

    return extracted


def _discover_audio_separator_model(sep: Any, keywords: tuple[str, ...] | str, fallback: str) -> str | None:
    """Resolve a valid `audio-separator` checkpoint filename via `list_supported_model_files()`."""
    kw_list = (keywords,) if isinstance(keywords, str) else tuple(keywords)
    try:
        supported = sep.list_supported_model_files()
        all_fns: list[str] = []
        for group in (supported.values() if isinstance(supported, dict) else [supported]):
            if isinstance(group, dict):
                for _disp, info in group.items():
                    fn = info.get("filename", "") if isinstance(info, dict) else str(info)
                    if fn:
                        all_fns.append(str(fn))
            elif isinstance(group, (list, tuple)):
                for fn in group:
                    all_fns.append(str(fn))
        for kw in kw_list:
            kl = kw.lower()
            for fn in all_fns:
                if kl in fn.lower():
                    return fn
    except Exception:
        pass
    return fallback


def _build_separator_and_wealy_embeddings(
    embed_fn: Callable[[list[np.ndarray], np.ndarray], np.ndarray],
    ht_stems: list[np.ndarray],
    cand_stems_map: dict[str, list[np.ndarray]],
    vocal_active: np.ndarray,
    *,
    gate_threshold: float = VOCAL_ACTIVITY_GATE_THRESHOLD,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Embed HTDemucs and candidate separators on IDENTICAL track indices for A46,
    and derive strictly vocal-gated (`> gate_threshold`) WEALY embeddings for A31."""
    n_tracks = len(ht_stems)
    all_indices = np.arange(n_tracks, dtype=np.int64)
    sep_embs: dict[str, np.ndarray] = {}
    ht_full = embed_fn(ht_stems, all_indices)
    sep_embs["htdemucs"] = ht_full
    for sk, stems_s in cand_stems_map.items():
        sep_embs[sk] = embed_fn(stems_s, all_indices)
    wealy_gated = _apply_vocal_activity_gate(ht_full, vocal_active, threshold=gate_threshold)
    return wealy_gated, sep_embs


def _extract_a31_a46_live(
    wavs_44k: list[np.ndarray],
    device: torch.device,
    *,
    vocal_activity_prior: np.ndarray | None = None,
) -> dict[str, Any]:
    """Live Colab A31/A46 extraction on uniform 15.0s 44.1 kHz stereo clips:
      - A46: apples-to-apples timing & instrumental vocal bleed (`vocal_active < 0.10`) for
        `htdemucs_ft` vs `SCNet-XL` & `Mel-Band-Roformer`, PLUS real `sep_emb` (WEALY embeddings
        of best candidate separator's vocals vs `htdemucs_ft` vocals).
      - A31: vocal-gated (`vocal_active > 0.30`) frozen embeddings from ALL THREE ASR teachers:
        `WEALY` (`openai/whisper-medium`), `Qwen/Qwen3-ASR-1.7B`, and `CohereLabs/cohere-transcribe-2.0`.
    """
    import tempfile
    import soundfile as sf
    import torchaudio

    spec_sep = TEACHER_CHECKPOINT_SPECS["A46"]
    spec_asr = TEACHER_CHECKPOINT_SPECS["A31"]
    sr_sep = int(spec_sep["separator_sr"])
    sr_asr = int(spec_asr["asr_sr"])
    n_tracks = len(wavs_44k)

    sep_metrics: dict[str, Any] = {}
    vocal_stems_16k: list[np.ndarray] = []
    vocal_active = np.full(n_tracks, -1.0, dtype=np.float32)
    if vocal_activity_prior is not None and len(vocal_activity_prior) == n_tracks:
        vocal_active = np.asarray(vocal_activity_prior, dtype=np.float32).copy()

    # 1. Baseline HTDemucs vocal separation at 44.1 kHz stereo (uniform 15.0s)
    ht_voc_ratios = np.zeros(n_tracks, dtype=np.float32)
    print(f"[A31/A46] running HTDemucs ({spec_sep['baseline_separator']}) on {n_tracks}x15s clips...", flush=True)
    try:
        from demucs.apply import apply_model  # type: ignore[import-not-found]
        from demucs.pretrained import get_model  # type: ignore[import-not-found]

        t_h = time.perf_counter()
        ht = get_model(spec_sep["baseline_separator"]).to(device).eval()
        v_idx = ht.sources.index("vocals")
        with torch.no_grad():
            for wi, w in enumerate(wavs_44k):
                wt = torch.from_numpy(w).unsqueeze(0).to(device)
                stems = apply_model(ht, wt)[0]
                voc = stems[v_idx].mean(dim=0)
                mix_rms = float(torch.sqrt(wt.pow(2).mean() + 1e-12).item())
                voc_rms = float(torch.sqrt(voc.pow(2).mean() + 1e-12).item())
                ratio = voc_rms / max(mix_rms, 1e-6)
                ht_voc_ratios[wi] = ratio
                if vocal_active[wi] < 0.0:
                    vocal_active[wi] = min(1.0, ratio)
                v16 = torchaudio.functional.resample(voc.unsqueeze(0).cpu(), sr_sep, sr_asr).squeeze(0).numpy()
                vocal_stems_16k.append(v16.astype(np.float32))
        inst_mask = vocal_active < 0.10
        inst_bleeds = [20.0 * math.log10(max(float(ht_voc_ratios[i]), 1e-6)) for i in np.flatnonzero(inst_mask)]
        sep_metrics["htdemucs"] = {
            "vocal_bleed_db": round(float(np.mean(inst_bleeds)), 3) if inst_bleeds else 0.0,
            "n_instrumental_tracks": int(inst_mask.sum()),
            "sec_per_track": round((time.perf_counter() - t_h) / max(n_tracks, 1), 4),
            "available": True,
        }
        print(f"[A31/A46] HTDemucs done: {sep_metrics['htdemucs']}", flush=True)
        del ht
    finally:
        _clear_cuda_cache()

    inst_mask = vocal_active < 0.10
    cand_vocal_stems_16k: dict[str, list[np.ndarray]] = {}

    # 2. SCNet-XL & Mel-Band-Roformer on IDENTICAL 15.0s 44.1 kHz stereo WAV files
    with tempfile.TemporaryDirectory(prefix="wave2b_a46_wavs_") as wav_tmp_dir:
        wav_paths: list[Path] = []
        mix_rms_all = np.zeros(n_tracks, dtype=np.float32)
        for wi, w in enumerate(wavs_44k):
            wp = Path(wav_tmp_dir) / f"trk_{wi:04d}.wav"
            sf.write(str(wp), w.T, sr_sep, subtype="PCM_16")
            wav_paths.append(wp)
            mix_rms_all[wi] = float(np.sqrt(np.mean(w * w) + 1e-12))

        for sep_key, kws, fallback_ckpt in (
            ("scnet_xl", ("scnet_xl", "scnet"), "scnet_xl_ihf.ckpt"),
            ("melroformer", ("mel_band_roformer", "melband_roformer", "melroformer", "roformer"), "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"),
        ):
            try:
                from audio_separator.separator import Separator  # type: ignore[import-not-found]

                with tempfile.TemporaryDirectory(prefix=f"wave2b_{sep_key}_") as tmp_sep_dir:
                    sep = Separator(output_dir=tmp_sep_dir, output_single_stem="Vocals")
                    ckpt_fn = _discover_audio_separator_model(sep, kws, fallback_ckpt)
                    if not ckpt_fn:
                        raise ProbeSkippedError(f"No supported audio-separator checkpoint matched {kws!r}")
                    print(f"[A31/A46] running {sep_key} ({ckpt_fn}) on {n_tracks}x15s clips...", flush=True)
                    sep.load_model(model_filename=ckpt_fn)
                    t_s = time.perf_counter()
                    s_bleeds: list[float] = []
                    stems_16k: list[np.ndarray] = []
                    for wi, wp in enumerate(wav_paths):
                        out_files = sep.separate(str(wp))
                        if out_files:
                            out_p = Path(out_files[0])
                            if not out_p.is_absolute():
                                out_p = Path(tmp_sep_dir) / out_p
                            v_44 = _load_audio_resampled(out_p, target_sr=sr_sep, max_s=15.0, mono=True, rms_norm=False)
                            if bool(inst_mask[wi]):
                                v_rms = float(np.sqrt(np.mean(v_44 * v_44) + 1e-12))
                                s_bleeds.append(20.0 * math.log10(max(v_rms / max(float(mix_rms_all[wi]), 1e-6), 1e-6)))
                            v16 = torchaudio.functional.resample(
                                torch.from_numpy(v_44).unsqueeze(0), sr_sep, sr_asr
                            ).squeeze(0).numpy().astype(np.float32)
                            stems_16k.append(v16)
                            try:
                                out_p.unlink(missing_ok=True)
                            except Exception:
                                pass
                        else:
                            stems_16k.append(np.zeros(sr_asr * 15, dtype=np.float32))
                    sec_trk = (time.perf_counter() - t_s) / max(n_tracks, 1)
                    ht_sec = max(float(sep_metrics.get("htdemucs", {}).get("sec_per_track", sec_trk)), 1e-6)
                    sep_metrics[sep_key] = {
                        "checkpoint": ckpt_fn,
                        "vocal_bleed_db": round(float(np.mean(s_bleeds)), 3) if s_bleeds else 0.0,
                        "n_instrumental_tracks": int(inst_mask.sum()),
                        "sec_per_track": round(sec_trk, 4),
                        "throughput_ratio": round(sec_trk / ht_sec, 4),
                        "available": True,
                    }
                    cand_vocal_stems_16k[sep_key] = stems_16k
                    print(f"[A31/A46] {sep_key} done: {sep_metrics[sep_key]}", flush=True)
                    del sep
            except Exception as exc:
                sep_metrics[sep_key] = {"available": False, "skip_reason": str(exc)[-220:]}
                print(f"[A31/A46] {sep_key} unavailable: {str(exc)[-180:]}", flush=True)
            finally:
                _clear_cuda_cache()

    # 3. Frozen ASR/vocal-lyric hidden-state extraction on 16 kHz separated vocals (`vocal > 0.30` gated!)
    teacher_ab: dict[str, Any] = {}
    vocal_embs_by_model: dict[str, np.ndarray] = {}
    sep_embs_by_sep: dict[str, np.ndarray] = {}
    gated_mask = vocal_active > VOCAL_ACTIVITY_GATE_THRESHOLD
    active_indices = np.flatnonzero(gated_mask)
    print(f"[A31/A46] vocal gate (>0.30): {len(active_indices)}/{n_tracks} active tracks", flush=True)

    # 3a. WEALY (openai/whisper-medium penultimate decoder) — also used for A46 separator downstream quality!
    try:
        from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]

        ckpt = spec_asr["wealy_whisper"]
        print(f"[A31] loading WEALY ({ckpt})...", flush=True)
        proc = AutoProcessor.from_pretrained(ckpt)
        mdl = AutoModel.from_pretrained(ckpt).to(device).eval()

        def _embed_whisper_stems(
            stems_list: list[np.ndarray], idx_list: np.ndarray, _proc: Any = proc, _mdl: Any = mdl
        ) -> np.ndarray:
            embs_out: np.ndarray | None = None
            with torch.no_grad():
                for idx in idx_list:
                    v16 = stems_list[int(idx)]
                    inputs = _proc(v16, sampling_rate=sr_asr, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
                    dec_ids = torch.tensor([[_mdl.config.decoder_start_token_id]], device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        out = _mdl(**inputs, decoder_input_ids=dec_ids, output_hidden_states=True)
                    hs = out.decoder_hidden_states[-2] if getattr(out, "decoder_hidden_states", None) else out.last_hidden_state
                    vec = hs.float().mean(dim=1).squeeze(0).cpu().numpy()
                    vec /= max(float(np.linalg.norm(vec)), 1e-8)
                    if embs_out is None:
                        embs_out = np.zeros((n_tracks, vec.shape[-1]), dtype=np.float32)
                    embs_out[int(idx)] = vec.astype(np.float32)
            return embs_out if embs_out is not None else np.zeros((n_tracks, 1024), dtype=np.float32)

        wealy_ht, built_sep_embs = _build_separator_and_wealy_embeddings(
            _embed_whisper_stems,
            vocal_stems_16k,
            cand_vocal_stems_16k,
            vocal_active,
        )
        vocal_embs_by_model["WEALY_whisper_decoder"] = wealy_ht
        sep_embs_by_sep.update(built_sep_embs)
        teacher_ab["WEALY_whisper_decoder"] = {
            "vocal_gated": True,
            "n_active_tracks": int(len(active_indices)),
            "embed_dim": int(wealy_ht.shape[1]),
            "available": True,
        }
        del mdl, proc
    except Exception as exc:
        teacher_ab["WEALY_whisper_decoder"] = {"vocal_gated": True, "available": False, "skip_reason": str(exc)[-220:]}
    finally:
        _clear_cuda_cache()

    # 3b. Qwen/Qwen3-ASR-1.7B (real pretrained 24-layer thinker.audio_tower weights loaded directly!)
    try:
        import glob as _glob
        from huggingface_hub import snapshot_download as _snap_dl
        from safetensors.torch import load_file as _st_load
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration  # type: ignore[import-not-found]

        ckpt = spec_asr["qwen3_asr"]
        print(f"[A31] loading Qwen3-ASR-1.7B ({ckpt}) audio_tower...", flush=True)
        q_proc = AutoProcessor.from_pretrained(ckpt)
        q_shell = Qwen3ASRForConditionalGeneration.from_pretrained(ckpt, dtype=torch.bfloat16)
        audio_tower = q_shell.model.audio_tower
        snap_dir = _snap_dl(ckpt, allow_patterns=["*.safetensors"])
        sd_at: dict[str, torch.Tensor] = {}
        for sf_p in sorted(_glob.glob(os.path.join(snap_dir, "*.safetensors"))):
            for k_w, v_w in _st_load(sf_p).items():
                if k_w.startswith("thinker.audio_tower."):
                    sd_at[k_w[len("thinker.audio_tower."):]] = v_w
        miss_at, _ = audio_tower.load_state_dict(sd_at, strict=False)
        if miss_at:
            raise RuntimeError(f"Qwen3-ASR audio_tower missing pretrained weights: {miss_at[:5]}")
        audio_tower = audio_tower.to(device=device, dtype=torch.bfloat16).eval()
        del q_shell

        q_embs: np.ndarray | None = None
        fe = q_proc.feature_extractor
        with torch.no_grad():
            for idx in active_indices:
                v16 = vocal_stems_16k[int(idx)]
                feats = fe(v16, sampling_rate=sr_asr, return_tensors="pt", return_attention_mask=True, truncation=True)
                inp_f = feats["input_features"].to(device=device, dtype=torch.bfloat16)
                inp_m = feats["attention_mask"].to(device=device)
                ao = audio_tower(input_features=inp_f, input_features_mask=inp_m)
                hs = ao.last_hidden_state if hasattr(ao, "last_hidden_state") else ao[0]
                vec = hs.float().reshape(-1, hs.shape[-1]).mean(dim=0).cpu().numpy()
                vec /= max(float(np.linalg.norm(vec)), 1e-8)
                if q_embs is None:
                    q_embs = np.zeros((n_tracks, vec.shape[-1]), dtype=np.float32)
                q_embs[int(idx)] = vec.astype(np.float32)
        if q_embs is not None:
            vocal_embs_by_model["Qwen3-ASR-1.7B"] = q_embs
        teacher_ab["Qwen3-ASR-1.7B"] = {
            "vocal_gated": True,
            "n_active_tracks": int(len(active_indices)),
            "embed_dim": int(q_embs.shape[1]) if q_embs is not None else 0,
            "loaded_tensors": len(sd_at),
            "available": q_embs is not None,
        }
        del audio_tower, q_proc
    except Exception as exc:
        teacher_ab["Qwen3-ASR-1.7B"] = {"vocal_gated": True, "available": False, "skip_reason": str(exc)[-220:]}
    finally:
        _clear_cuda_cache()

    # 3c. CohereLabs/cohere-transcribe-2.0 (graceful skip if transformers lacks cohere_asr_v2)
    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # type: ignore[import-not-found]

        ckpt = spec_asr["cohere_transcribe_ab"]
        print(f"[A31] loading Cohere Transcribe 2.0 ({ckpt})...", flush=True)
        proc = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
        mdl = AutoModelForSpeechSeq2Seq.from_pretrained(
            ckpt, trust_remote_code=True, torch_dtype=torch.bfloat16
        ).to(device).eval()
        enc = mdl.get_encoder()
        c_embs: np.ndarray | None = None
        with torch.no_grad():
            for idx in active_indices:
                v16 = vocal_stems_16k[int(idx)]
                fe = getattr(proc, "feature_extractor", proc)
                inputs = fe(v16, sampling_rate=sr_asr, return_tensors="pt")
                inp_f = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
                e_out = enc(inp_f)
                hs = e_out.last_hidden_state if hasattr(e_out, "last_hidden_state") else e_out[0]
                vec = hs.float().mean(dim=1).squeeze(0).cpu().numpy()
                vec /= max(float(np.linalg.norm(vec)), 1e-8)
                if c_embs is None:
                    c_embs = np.zeros((n_tracks, vec.shape[-1]), dtype=np.float32)
                c_embs[int(idx)] = vec.astype(np.float32)
        if c_embs is not None:
            vocal_embs_by_model["Cohere-Transcribe-2.0_rap_ab"] = c_embs
        teacher_ab["Cohere-Transcribe-2.0_rap_ab"] = {
            "vocal_gated": True,
            "n_active_tracks": int(len(active_indices)),
            "embed_dim": int(c_embs.shape[1]) if c_embs is not None else 0,
            "available": c_embs is not None,
        }
        del mdl, proc
    except Exception as exc:
        teacher_ab["Cohere-Transcribe-2.0_rap_ab"] = {"vocal_gated": True, "available": False, "skip_reason": str(exc)[-220:]}
    finally:
        _clear_cuda_cache()

    if not vocal_embs_by_model:
        raise ProbeSkippedError(
            f"[A31] No vocal/lyric teacher checkpoints were available on Colab: {teacher_ab}"
        )

    primary_vocal_emb = next(iter(vocal_embs_by_model.values()))
    # Pick best available candidate separator's downstream stem embedding (prefer lowest bleed among available)
    best_sep_key = None
    best_sep_bleed = 999.0
    for sk in ("scnet_xl", "melroformer"):
        if sk in sep_embs_by_sep and sep_metrics.get(sk, {}).get("available"):
            b_db = float(sep_metrics[sk].get("vocal_bleed_db", 0.0))
            if b_db < best_sep_bleed:
                best_sep_bleed = b_db
                best_sep_key = sk
    sep_emb_out = sep_embs_by_sep.get(best_sep_key) if best_sep_key is not None else primary_vocal_emb
    return {
        "sep_metrics": sep_metrics,
        "teacher_ab": teacher_ab,
        "vocal_active": vocal_active,
        "vocal_teacher_emb": primary_vocal_emb,
        "vocal_embs_by_model": vocal_embs_by_model,
        "sep_emb": sep_emb_out,
        "sep_embs_by_sep": sep_embs_by_sep,
    }


# ---------------------------------------------------------------------------
# 5. Micro-Ablation Training & REAL Model-Embedding Evaluation (Gates 1, 3, 4)
# ---------------------------------------------------------------------------


def _full_head_distill_loss(out: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute distillation loss across ALL serving + teacher heads so 0% grads are dead."""
    loss = torch.zeros((), device=out["cf_emb"].device, dtype=torch.float32)
    if "mulan" in targets:
        loss = loss + (1.0 - (out["mulan_emb"] * F.normalize(targets["mulan"], dim=-1)).sum(dim=-1)).mean()
    if "cf" in targets:
        loss = loss + (1.0 - (out["cf_emb"] * F.normalize(targets["cf"], dim=-1)).sum(dim=-1)).mean()
    if "stem_active" in targets:
        sa = targets["stem_active"]
        if sa.ndim == 2:
            sa = sa.unsqueeze(1).expand_as(out["stem_active_logits"])
        loss = loss + F.binary_cross_entropy_with_logits(out["stem_active_logits"], sa.clamp(0.0, 1.0))
    if "dynamics" in targets:
        loss = loss + F.smooth_l1_loss(out["dynamics_16"], targets["dynamics"])
    if "trajectory" in targets:
        loss = loss + F.smooth_l1_loss(out["trajectory"], targets["trajectory"])
    if "stream_compact" in targets:
        loss = loss + (1.0 - (out["stream_compact"] * F.normalize(targets["stream_compact"], dim=-1)).sum(dim=-1)).mean()
    if "stream_teacher_groups" in out:
        if "stream_teacher_groups" in targets:
            loss = loss + (
                1.0 - (F.normalize(out["stream_teacher_groups"], dim=-1) * F.normalize(targets["stream_teacher_groups"], dim=-1)).sum(dim=-1)
            ).mean()
        elif "omar_mix" in targets:
            om = targets["omar_mix"]
            pred_mix = F.normalize(out["stream_teacher_groups"][:, 0], dim=-1)
            if om.ndim == 4 and om.shape == pred_mix.shape:
                loss = loss + (1.0 - (pred_mix * F.normalize(om, dim=-1)).sum(dim=-1)).mean()
            if "omar_stems" in targets:
                ost = targets["omar_stems"]
                pred_st = F.normalize(out["stream_teacher_groups"][:, 1:5], dim=-1)
                if ost.ndim == 5 and ost.shape == pred_st.shape:
                    loss = loss + (1.0 - (pred_st * F.normalize(ost, dim=-1)).sum(dim=-1)).mean()
                elif ost.ndim == 4 and ost.shape == pred_st.mean(dim=2).shape:
                    loss = loss + (1.0 - (F.normalize(pred_st.mean(dim=2), dim=-1) * F.normalize(ost, dim=-1)).sum(dim=-1)).mean()
    clap2_key = "clap2_emb" if "clap2_emb" in out else ("clap2_teacher" if "clap2_teacher" in out else None)
    if clap2_key is not None and "clap2" in targets:
        c2_p = out[clap2_key]
        c2_t = targets["clap2"]
        if c2_t.shape[-1] < c2_p.shape[-1]:
            reps = (c2_p.shape[-1] + c2_t.shape[-1] - 1) // c2_t.shape[-1]
            c2_t = c2_t.repeat(1, reps)[..., : c2_p.shape[-1]]
        elif c2_t.shape[-1] > c2_p.shape[-1]:
            c2_t = c2_t[..., : c2_p.shape[-1]]
        loss = loss + (1.0 - (c2_p * F.normalize(c2_t, dim=-1)).sum(dim=-1)).mean()
    if "mert_teacher_groups" in out and "mert_groups" in targets:
        mg = targets["mert_groups"]
        if mg.ndim == 2:
            mg = mg.unsqueeze(1).expand_as(out["mert_teacher_groups"])
        loss = loss + (1.0 - (out["mert_teacher_groups"] * F.normalize(mg, dim=-1)).sum(dim=-1)).mean()
    if "cf_svd" in out and "cf_svd" in targets:
        loss = loss + (1.0 - (out["cf_svd"] * F.normalize(targets["cf_svd"], dim=-1)).sum(dim=-1)).mean()
    if "z_core" in out and "cf" in targets:
        loss = loss + 0.5 * (1.0 - (out["z_core"] * F.normalize(targets["cf"], dim=-1)).sum(dim=-1)).mean()
    if "z_arc" in out and "z_arc" in targets:
        loss = loss + 0.25 * (1.0 - (out["z_arc"] * F.normalize(targets["z_arc"], dim=-1)).sum(dim=-1)).mean()
    return loss


def _make_synthetic_batch(
    cfg: EncoderV1Config,
    *,
    batch_size: int,
    n_samples: int,
    device: torch.device,
    seed: int,
    n_crops: int = 1,
    arc_dim: int = 32,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Deterministic synthetic stereo audio + structured targets (STRICTLY for `--dry-run`!)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    if n_crops > 1:
        audio = torch.randn((batch_size, n_crops, 2, n_samples), generator=g) * 0.2
    else:
        audio = torch.randn((batch_size, 2, n_samples), generator=g) * 0.2
    audio[..., 1, :] = audio[..., 1, :] * 0.7 + torch.randn(audio[..., 1, :].shape, generator=g) * 0.15

    targets = {
        "mulan": F.normalize(torch.randn((batch_size, cfg.mulan_dim), generator=g), dim=-1),
        "cf": F.normalize(torch.randn((batch_size, cfg.cf_dim), generator=g), dim=-1),
        "stem_active": torch.rand((batch_size, cfg.temporal_k, 4), generator=g),
        "dynamics": torch.randn((batch_size, cfg.dynamics_dim), generator=g),
        "trajectory": torch.randn((batch_size, cfg.trajectory_dim), generator=g),
        "stream_compact": F.normalize(
            torch.randn((batch_size, cfg.n_streams, cfg.temporal_k, cfg.compact_dim), generator=g), dim=-1
        ),
        "stream_teacher_groups": F.normalize(
            torch.randn(
                (batch_size, cfg.n_streams, cfg.temporal_k, cfg.teacher_n_groups, cfg.teacher_omar_dim),
                generator=g,
            ),
            dim=-1,
        ),
        "clap2": F.normalize(torch.randn((batch_size, cfg.teacher_clap2_dim), generator=g), dim=-1),
        "mert_groups": F.normalize(
            torch.randn((batch_size, cfg.teacher_mert_groups, cfg.teacher_mert_dim), generator=g), dim=-1
        ),
        "cf_svd": F.normalize(torch.randn((batch_size, cfg.svd_dim), generator=g), dim=-1),
        "z_arc": F.normalize(torch.randn((batch_size, arc_dim), generator=g), dim=-1),
    }
    return audio.to(device), {k: v.to(device) for k, v in targets.items()}


def _compute_empirical_val_cosine_and_null(
    pred_list: list[torch.Tensor],
    tgt_list: list[torch.Tensor],
    *,
    n_perms: int = 5,
    seed: int = 7,
) -> tuple[float, float]:
    """Compute mean val cosine AND empirical permutation null cosine (never hardcoded 0.0)."""
    P = F.normalize(torch.cat(pred_list, dim=0).float().cpu(), dim=-1)
    T = F.normalize(torch.cat(tgt_list, dim=0).float().cpu(), dim=-1)
    val_cos = float((P * T).sum(dim=-1).mean().item())
    n = P.shape[0]
    if n < 2:
        return val_cos, 0.0
    rng = np.random.default_rng(seed + 777)
    nulls: list[float] = []
    for _ in range(max(1, int(n_perms))):
        perm = rng.permutation(n)
        # Ensure derangement shift when small
        if np.all(perm == np.arange(n)):
            perm = np.roll(np.arange(n), 1)
        nulls.append(float((P * T[perm]).sum(dim=-1).mean().item()))
    return val_cos, float(np.mean(nulls))


def _artist_disjoint_split_indices(
    n_total: int,
    *,
    artist_ids: np.ndarray | None,
    explicit_train_mask: np.ndarray | None,
    target_val_tracks: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly artist-disjoint `(train_idx, val_idx)` when artist IDs or `train_mask` exist."""
    if explicit_train_mask is not None and len(explicit_train_mask) == n_total:
        tr = np.flatnonzero(explicit_train_mask)
        va = np.flatnonzero(~explicit_train_mask)
        if len(tr) > 0 and len(va) > 0:
            return tr.astype(np.int64), va.astype(np.int64)
    if artist_ids is not None and len(artist_ids) == n_total:
        rng = np.random.default_rng(int(seed))
        uniq_a = np.unique(artist_ids)
        if len(uniq_a) >= 2:
            perm_a = rng.permutation(uniq_a)
            want_va = min(max(int(target_val_tracks), int(0.15 * n_total)), max(1, n_total // 2))
            va_set: set[int] = set()
            va_cnt = 0
            # Group counts per artist
            counts: dict[int, int] = {}
            for a in artist_ids.tolist():
                counts[int(a)] = counts.get(int(a), 0) + 1
            for a in perm_a.tolist():
                if va_cnt >= want_va:
                    break
                va_set.add(int(a))
                va_cnt += counts[int(a)]
            va_mask = np.array([int(a) in va_set for a in artist_ids], dtype=bool)
            tr_idx = np.flatnonzero(~va_mask).astype(np.int64)
            va_idx = np.flatnonzero(va_mask).astype(np.int64)
            if len(tr_idx) > 0 and len(va_idx) > 0:
                return tr_idx, va_idx
    rng_sp = np.random.default_rng(int(seed))
    perm_all = rng_sp.permutation(n_total)
    n_va = min(max(int(target_val_tracks), int(0.15 * n_total)), max(1, n_total // 2))
    return perm_all[n_va:].astype(np.int64), perm_all[:n_va].astype(np.int64)


def _optional_absent_head_param_names(model: nn.Module, avail_targets: set[str]) -> list[str]:
    """Return parameter names strictly belonging to optional teacher heads absent from `avail_targets`."""
    ignored: list[str] = []
    prefix_requires = [
        ("clap2_teacher_head.", "clap2"),
        ("mert_teacher_head.", "mert_groups"),
        ("cf_head.", "cf"),
        ("layer_w_cf.", "cf"),
        ("svd_head.", "cf_svd"),
        ("trajectory_delta.", "trajectory"),
    ]
    for name, _p in model.named_parameters():
        for pref, req_k in prefix_requires:
            if (name.startswith(pref) or f".{pref}" in name) and req_k not in avail_targets:
                ignored.append(name)
                break
    return ignored


def _select_trained_serving_emb(
    out: dict[str, torch.Tensor],
    trained_targets: set[str] | None = None,
) -> torch.Tensor:
    """Concatenate only serving heads that were actually trained (skip absent heads like `cf`)."""
    parts: list[torch.Tensor] = []
    if (trained_targets is None or "cf" in trained_targets) and "cf_emb" in out:
        parts.append(F.normalize(out["cf_emb"].float(), dim=-1))
    if (trained_targets is None or "mulan" in trained_targets) and "mulan_emb" in out:
        parts.append(F.normalize(out["mulan_emb"].float(), dim=-1))
    if not parts:
        fallback_k = "mulan_emb" if "mulan_emb" in out else next(iter(out))
        parts.append(F.normalize(out[fallback_k].float(), dim=-1))
    return torch.cat(parts, dim=-1)


def _extract_nano_embeddings_on_audio_dir(
    model: nn.Module,
    cfg: EncoderV1Config,
    audio_dir: Path,
    keys: list[str],
    *,
    device: torch.device,
    n_samples: int,
    n_crops: int = 1,
    batch_size: int = 32,
    trained_targets: set[str] | None = None,
) -> np.ndarray:
    """Fast frozen inference of trained `nano` model on keyed `p6`/`MTT` audio (trained heads only)."""
    model.eval()
    max_s = 30.0 if (n_crops > 1 or n_samples > cfg.sample_rate * 20) else float(n_samples) / float(cfg.sample_rate)
    wavs = _load_keyed_audio_concat(
        audio_dir, keys, target_sr=cfg.sample_rate, max_s=max_s, mono=False, rms_norm=False
    )
    use_amp = device.type == "cuda"
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(wavs), batch_size):
            batch_t = []
            for w in wavs[i : i + batch_size]:
                wt = torch.from_numpy(w)  # (2, T)
                if n_crops > 1:
                    wt = _extract_clean_multi_crops(wt, n_crops=n_crops, crop_samples=n_samples)
                else:
                    if wt.shape[-1] >= n_samples:
                        wt = wt[:, :n_samples]
                    else:
                        wt = F.pad(wt, (0, n_samples - wt.shape[-1]))
                batch_t.append(wt)
            x = torch.stack(batch_t, dim=0).to(device, non_blocking=use_amp)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(x, return_teacher=False)
            emb = _select_trained_serving_emb(out, trained_targets=trained_targets)
            chunks.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def _eval_nano_downstream_mtt_p6(
    cand_metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    data_dir: Path | None,
    *,
    seed: int = 7,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Evaluate downstream `MTT` ROC-AUC & `bench_p6` NDCG@20 deltas from frozen `nano` embeddings."""
    if data_dir is None:
        return None, None
    in_dir = _resolve_wave2b_inputs_dir(Path(data_dir))
    labels_p = in_dir / "a07_labels.npz"
    if not labels_p.is_file():
        return None, None
    mtt_eval = None
    p6_eval = None
    with np.load(labels_p, allow_pickle=False) as ld:
        if "_mtt_emb" in cand_metrics and "_mtt_emb" in base_metrics and "mtt_labels" in ld.files:
            mtt_eval = evaluate_frozen_embedding_probe(
                cand_emb=cand_metrics["_mtt_emb"],
                base_emb=base_metrics["_mtt_emb"],
                train_mask=ld["mtt_train_mask"],
                eval_labels=ld["mtt_labels"],
                blend_weight=1.0,
                seed=seed + 61,
            )
        if "_p6_emb" in cand_metrics and "_p6_emb" in base_metrics and "p6_labels" in ld.files:
            p6_eval = evaluate_frozen_embedding_probe(
                cand_emb=cand_metrics["_p6_emb"],
                base_emb=base_metrics["_p6_emb"],
                train_mask=ld["p6_train_mask"],
                eval_labels=ld["p6_labels"],
                user_eval_labels=ld["p6_user_labels"] if "p6_user_labels" in ld.files else None,
                track_artist_id=ld["p6_artist_id"] if "p6_artist_id" in ld.files else None,
                blend_weight=1.0,
                seed=seed + 62,
            )
    return mtt_eval, p6_eval


def run_micro_ablation_steps(
    model: nn.Module,
    cfg: EncoderV1Config,
    *,
    steps: int,
    device: torch.device,
    dry_run: bool,
    seed: int = 7,
    n_samples: int = 24_000,
    n_crops: int = 1,
    include_preview_s1_step: bool = False,
    batch_size: int | None = None,
    lr: float = 3e-4,
    amp_bf16: bool | None = None,
    train_shards: list[Path] | None = None,
    val_shards: list[Path] | None = None,
    array_pack: tuple[Path, Path] | None = None,
    n_val_tracks: int | None = None,
    concat_chunks: bool = False,
    downstream_data_dir: Path | None = None,
) -> dict[str, Any]:
    """Run `steps` training steps + Gate 4 (`assert_neural_health`) + real held-out val readout.

    In live mode (`dry_run=False`), requires real `phase7_v12` (or `a43_stereo44k`) data
    (ZERO silent synthetic fallback!), uses strict artist-disjoint train/val splits, measures
    held-out val cosine across ALL core heads (`mulan`, `cf`, `clap2`), computes genuine step-0
    untrained `val_placebo_cosine` + empirical permutation `val_null_cosine`, and optionally
    extracts frozen downstream `MTT` & `bench_p6` embeddings.
    """
    has_real = bool((train_shards and val_shards) or array_pack is not None)
    if not dry_run and not has_real:
        raise RuntimeError(
            "Live nano micro-ablation (`dry_run=False`) requires real `phase7_v12` teacher shards "
            "or array pack; synthetic Gaussian batches are strictly forbidden outside `--dry-run`."
        )

    eff_bs = (2 if dry_run else 24) if batch_size is None else int(batch_size)
    use_amp = (device.type == "cuda") if amp_bf16 is None else bool(amp_bf16 and device.type == "cuda")
    torch.manual_seed(int(seed))
    model = model.to(device)
    target_val_tracks = (16 if dry_run else 256) if n_val_tracks is None else int(n_val_tracks)

    train_loader = None
    val_loader = None
    data_source = "synthetic_dry_run"
    avail_targets: set[str] = {"mulan", "clap2", "mert_groups", "omar_mix", "omar_stems", "stem_active", "dynamics", "trajectory", "cf", "cf_svd"}
    if not dry_run:
        from torch.utils.data import DataLoader

        n_workers = 2 if device.type == "cuda" else 0
        pin_mem = device.type == "cuda"
        if array_pack is not None:
            pack_dir, audio_dir = array_pack
            core_p = pack_dir / "bench_teachers_core.npz"
            if not core_p.is_file():
                core_p = pack_dir / "a43_teachers.npz"
            explicit_tr_mask = None
            artist_ids = None
            with np.load(core_p, allow_pickle=False) as cd:
                n_total = len(cd["keys"]) if "keys" in cd.files else len(cd["mulan"])
                if "train_mask" in cd.files:
                    explicit_tr_mask = np.asarray(cd["train_mask"], dtype=bool)
                if "artist_id" in cd.files:
                    artist_ids = np.asarray(cd["artist_id"], dtype=np.int64)
            if artist_ids is None and (pack_dir / "stage2_cf_targets.npz").is_file():
                with np.load(pack_dir / "stage2_cf_targets.npz", allow_pickle=False) as cfd:
                    if "track_artist_id" in cfd.files:
                        artist_ids = np.asarray(cfd["track_artist_id"], dtype=np.int64)
            if artist_ids is None and (pack_dir / "bench_train_manifest.json").is_file():
                bman = json.loads((pack_dir / "bench_train_manifest.json").read_text(encoding="utf-8"))
                if isinstance(bman, list) and len(bman) == n_total and "artist_id" in bman[0]:
                    artist_ids = np.asarray([int(e["artist_id"]) for e in bman], dtype=np.int64)

            tr_idx, va_idx = _artist_disjoint_split_indices(
                n_total,
                artist_ids=artist_ids,
                explicit_train_mask=explicit_tr_mask,
                target_val_tracks=target_val_tracks,
                seed=seed,
            )
            use_ram = (device.type == "cuda")
            tr_ds = Phase7V12ArrayDataset(
                pack_dir, audio_dir, tr_idx, sample_rate=cfg.sample_rate,
                chunk_samples=n_samples, n_crops=n_crops, crop_samples=n_samples,
                target_clap2_dim=cfg.teacher_clap2_dim, concat_chunks=concat_chunks,
                preload_ram=use_ram,
            )
            va_ds = Phase7V12ArrayDataset(
                pack_dir, audio_dir, va_idx, sample_rate=cfg.sample_rate,
                chunk_samples=n_samples, n_crops=n_crops, crop_samples=n_samples,
                target_clap2_dim=cfg.teacher_clap2_dim,
                clap2_projector=tr_ds.clap2_projector, concat_chunks=concat_chunks,
                preload_ram=use_ram,
            )
            avail_targets = tr_ds.available_teacher_keys()
            # With RAM preloaded, num_workers=0 avoids fork copy-on-write overhead and feeds GPU at >1000 clips/s!
            dl_workers = 0 if use_ram else n_workers
            train_loader = DataLoader(tr_ds, batch_size=eff_bs, num_workers=dl_workers, pin_memory=pin_mem, shuffle=True, drop_last=True)
            val_loader = DataLoader(va_ds, batch_size=eff_bs, num_workers=dl_workers, pin_memory=pin_mem, shuffle=False, drop_last=False)
            data_source = "a43_stereo44k_pack" if (pack_dir / "a43_teachers.npz").is_file() else "phase7_v12_array_pack"
        else:
            from eigenrhythm.encoder_v1.datasets import ShardedTarDistillDataset

            # Never exceed 30s track duration when cropping (zero [30s, 60s] silence padding!)
            req_samples = min(n_samples * n_crops, cfg.sample_rate * 30) if n_crops > 1 else n_samples
            tr_ds = ShardedTarDistillDataset(
                train_shards or [],
                sample_rate=cfg.sample_rate,
                chunk_samples=req_samples,
                random_crop=True,
            )
            va_ds = ShardedTarDistillDataset(
                val_shards or [],
                sample_rate=cfg.sample_rate,
                chunk_samples=req_samples,
                random_crop=False,
            )
            train_loader = DataLoader(tr_ds, batch_size=eff_bs, num_workers=0, drop_last=True)
            val_loader = DataLoader(va_ds, batch_size=eff_bs, num_workers=0, drop_last=False)
            data_source = "phase7_v12_sharded_tar"

    def _prep_audio(raw_a: torch.Tensor) -> torch.Tensor:
        a = raw_a.to(device, non_blocking=(device.type == "cuda"))
        if n_crops > 1 and a.ndim == 3:
            # Slice `n_crops` clean overlapping/strided windows within actual track length
            a = torch.stack([_extract_clean_multi_crops(a[b], n_crops=n_crops, crop_samples=n_samples) for b in range(a.shape[0])], dim=0)
        return a

    def _eval_held_out(mdl: nn.Module) -> tuple[float, float, dict[str, float], np.ndarray, np.ndarray, torch.Tensor | None]:
        mdl.eval()
        head_preds: dict[str, list[torch.Tensor]] = {"mulan": [], "cf": [], "clap2": []}
        head_tgts: dict[str, list[torch.Tensor]] = {"mulan": [], "cf": [], "clap2": []}
        ve: list[np.ndarray] = []
        v_tgt_arr: list[np.ndarray] = []
        saved_crops: list[torch.Tensor] = []
        seen = 0
        with torch.no_grad():
            if dry_run:
                n_batches = max(4, (target_val_tracks + max(eff_bs, 4) - 1) // max(eff_bs, 4))
                for vi in range(n_batches):
                    va, vt = _make_synthetic_batch(
                        cfg, batch_size=max(eff_bs, 4), n_samples=n_samples,
                        device=device, seed=seed + 50_000 + vi, n_crops=n_crops,
                    )
                    vo = mdl(va, return_teacher=True)
                    head_preds["cf"].append(vo["cf_emb"].float().cpu())
                    head_tgts["cf"].append(vt["cf"].float().cpu())
                    head_preds["mulan"].append(vo["mulan_emb"].float().cpu())
                    head_tgts["mulan"].append(vt["mulan"].float().cpu())
                    ve.append(torch.cat([vo["cf_emb"], vo["mulan_emb"]], dim=-1).float().cpu().numpy())
                    v_tgt_arr.append(vt["cf"].float().cpu().numpy())
                    if n_crops > 1 and len(saved_crops) < 4:
                        saved_crops.append(va.detach().cpu())
            else:
                assert val_loader is not None
                for batch in val_loader:
                    if seen >= target_val_tracks:
                        break
                    va = _prep_audio(batch["audio"])
                    vt = _align_teacher_dict(batch.get("teachers", {}), cfg, device)
                    if not vt:
                        continue
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        vo = mdl(va, return_teacher=True)
                    if "mulan" in vt and "mulan_emb" in vo:
                        head_preds["mulan"].append(vo["mulan_emb"].float().cpu())
                        head_tgts["mulan"].append(vt["mulan"].float().cpu())
                    if "cf" in vt and "cf_emb" in vo:
                        cf_t = vt["cf"].float().cpu()
                        nz = cf_t.norm(dim=-1) > 1e-5
                        if bool(nz.any()):
                            head_preds["cf"].append(vo["cf_emb"].float().cpu()[nz])
                            head_tgts["cf"].append(cf_t[nz])
                    if "clap2" in vt and "clap2_teacher" in vo:
                        head_preds["clap2"].append(vo["clap2_teacher"].float().cpu())
                        head_tgts["clap2"].append(vt["clap2"].float().cpu())
                    primary_tgt = vt["mulan"] if "mulan" in vt else (vt["cf"] if "cf" in vt else next(iter(vt.values())))
                    ve.append(_select_trained_serving_emb(vo, trained_targets=avail_targets).cpu().numpy())
                    v_tgt_arr.append(primary_tgt.float().cpu().numpy())
                    if n_crops > 1 and sum(c.shape[0] for c in saved_crops) < 128:
                        saved_crops.append(va.detach().cpu())
                    seen += int(va.shape[0])

        by_head: dict[str, float] = {}
        nulls_by_head: list[float] = []
        for hk in ("mulan", "cf", "clap2"):
            if head_preds[hk]:
                c_h, n_h = _compute_empirical_val_cosine_and_null(head_preds[hk], head_tgts[hk], seed=seed)
                by_head[hk] = round(c_h, 5)
                nulls_by_head.append(n_h)
        if not by_head:
            raise RuntimeError("Held-out validation split yielded zero usable teacher-aligned tracks!")
        vc = float(np.mean(list(by_head.values())))
        vnc = float(np.mean(nulls_by_head))
        crop_cat = torch.cat(saved_crops, dim=0) if saved_crops else None
        return vc, vnc, by_head, np.concatenate(ve, axis=0).astype(np.float32), np.concatenate(v_tgt_arr, axis=0).astype(np.float32), crop_cat

    # Compute genuine step-0 untrained placebo val cosine BEFORE training updates (never aliased to baseline!)
    val_placebo_cos, _, _, _, _, _ = _eval_held_out(model)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.05)
    train_iter = iter(train_loader) if train_loader is not None else None
    t0 = time.perf_counter()
    last_loss = 0.0
    health_gate: dict[str, Any] = {}
    ignore_absent_heads = [] if dry_run else _optional_absent_head_param_names(model, avail_targets)

    for st in range(max(1, int(steps))):
        if dry_run:
            audio, targets = _make_synthetic_batch(
                cfg, batch_size=eff_bs, n_samples=n_samples,
                device=device, seed=seed + st, n_crops=n_crops,
            )
        else:
            assert train_loader is not None and train_iter is not None
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            audio = _prep_audio(batch["audio"])
            targets = _align_teacher_dict(batch.get("teachers", {}), cfg, device)
            if not targets:
                raise RuntimeError("Live distillation shard batch contained zero aligned teacher targets!")

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(audio, return_teacher=True)
            loss = _full_head_distill_loss(out, targets)
            if include_preview_s1_step and n_crops > 1 and isinstance(model, NanoMultiCropAggNet):
                prev_audio = audio[:, :1]
                crop_s = float(n_samples) / float(max(cfg.sample_rate, 1))
                prev_cov = torch.full((audio.shape[0], 1), crop_s, device=device, dtype=audio.dtype)
                out_prev = model(prev_audio, cov_span_s=prev_cov, return_teacher=False)
                loss = loss + 0.5 * (1.0 - (out_prev["z_core"] * out["z_core"].detach()).sum(dim=-1)).mean()
        loss.backward()
        if st == max(1, int(steps)) - 1:
            health_gate = assert_neural_health(
                model, max_dead_grad_frac=0.05, ignore_param_names=ignore_absent_heads
            )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach().cpu().item())

    wall_s = time.perf_counter() - t0
    val_cos, val_null_cos, val_by_head, extracted_emb, extracted_tgts, val_crops = _eval_held_out(model)
    n_params = int(sum(p.numel() for p in model.parameters()))
    out_dict: dict[str, Any] = {
        "steps": int(steps),
        "data_source": data_source,
        "amp_bf16": use_amp,
        "params": n_params,
        "n_val_tracks": int(len(extracted_emb)),
        "wall_seconds": round(wall_s, 4),
        "ms_per_step": round((wall_s * 1000.0) / float(max(steps, 1)), 2),
        "final_loss": round(last_loss, 5),
        "val_cosine": round(val_cos, 5),
        "val_cosine_by_head": val_by_head,
        "val_placebo_cosine": round(val_placebo_cos, 5),
        "val_null_cosine": round(val_null_cos, 5),
        "gate4_neural_health": health_gate,
        "ignored_absent_head_params": len(ignore_absent_heads),
        "_val_embeddings": extracted_emb,
        "_val_teacher_targets": extracted_tgts,
        "_val_audio_crops": val_crops,
    }

    # Optional frozen downstream extraction on `bench_p6` + `MTT` (~3s on GPU)
    if not dry_run and downstream_data_dir is not None:
        in_dir = _resolve_wave2b_inputs_dir(Path(downstream_data_dir))
        labels_p = in_dir / "a07_labels.npz"
        if labels_p.is_file():
            with np.load(labels_p, allow_pickle=False) as ld:
                if (in_dir / "a07_p6_audio").is_dir() and "p6_keys" in ld.files:
                    out_dict["_p6_emb"] = _extract_nano_embeddings_on_audio_dir(
                        model, cfg, in_dir / "a07_p6_audio", [str(x) for x in ld["p6_keys"].tolist()],
                        device=device, n_samples=n_samples, n_crops=n_crops,
                        trained_targets=avail_targets,
                    )
                if (in_dir / "a07_mtt_audio").is_dir() and "mtt_keys" in ld.files:
                    out_dict["_mtt_emb"] = _extract_nano_embeddings_on_audio_dir(
                        model, cfg, in_dir / "a07_mtt_audio", [str(x) for x in ld["mtt_keys"].tolist()],
                        device=device, n_samples=n_samples, n_crops=n_crops,
                        trained_targets=avail_targets,
                    )
    return out_dict


def _strip_private_arrays(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# 6. Individual Wave 2B Probe Runners (A07, A31/A46, A12, A15, A43, A47)
# ---------------------------------------------------------------------------


def _make_synthetic_teacher_probe_data(
    *,
    n_tracks: int = 160,
    dim: int = 32,
    n_tags: int = 8,
    n_users: int = 32,
    signal_boost: float = 0.35,
    seed: int = 7,
) -> dict[str, Any]:
    """Deterministic multi-artist synthetic dataset strictly for `--dry-run` smoke tests."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n_tracks, dim)).astype(np.float32)
    latent /= np.linalg.norm(latent, axis=1, keepdims=True) + 1e-8

    W_tag = rng.standard_normal((dim, n_tags)).astype(np.float32)
    tag_logits = latent @ W_tag
    y_tags = (tag_logits > np.median(tag_logits, axis=0, keepdims=True)).astype(np.float32)

    W_u = rng.standard_normal((n_users, dim)).astype(np.float32)
    u_logits = W_u @ latent.T
    u_labels = u_logits > np.quantile(u_logits, 0.75, axis=1, keepdims=True)

    n_deep = min(max(36, n_tracks // 4), n_tracks // 2)
    n_single = n_tracks - n_deep
    deep_arts = np.repeat(np.arange(n_single, n_single + 2, dtype=np.int64), n_deep // 2)
    if len(deep_arts) < n_deep:
        deep_arts = np.concatenate([deep_arts, np.full(n_deep - len(deep_arts), n_single, dtype=np.int64)])
    artist_ids = np.concatenate([np.arange(n_single, dtype=np.int64), deep_arts])

    train_mask = np.zeros(n_tracks, dtype=bool)
    train_mask[: int(0.65 * n_single)] = True
    train_mask[n_single : n_single + n_deep // 3] = True

    base_emb = latent + rng.normal(scale=0.95, size=latent.shape).astype(np.float32)
    base_emb /= np.linalg.norm(base_emb, axis=1, keepdims=True) + 1e-8

    noise_scale = max(0.20, 0.95 - float(signal_boost))
    cand_emb = latent + rng.normal(scale=noise_scale, size=latent.shape).astype(np.float32)
    cand_emb /= np.linalg.norm(cand_emb, axis=1, keepdims=True) + 1e-8

    genres = np.array(
        ["hiphop_rap", "indie", "folk", "metal", "electronic", "jazz"][:6] * (n_tracks // 6 + 1)
    )[:n_tracks]

    return {
        "latent": latent,
        "base_emb": base_emb,
        "cand_emb": cand_emb,
        "y_tags": y_tags,
        "u_labels": u_labels,
        "artist_ids": artist_ids,
        "train_mask": train_mask,
        "genres": genres,
    }


def _gate3_check(
    *,
    candidate_score: float,
    baseline_score: float,
    placebo_score: float,
    null_scores: list[float] | float,
    min_delta: float = 1e-4,
) -> tuple[bool, dict[str, Any]]:
    try:
        rep = assert_beats_placebo_and_null(
            candidate_score=candidate_score,
            baseline_score=baseline_score,
            placebo_score=placebo_score,
            null_scores=null_scores,
            min_delta=min_delta,
        )
        return True, rep
    except HardGateViolation as exc:
        return False, {"passed": False, "violation": str(exc)}


def run_probe_a07(
    *,
    device: torch.device,
    data_dir: Path | None,
    dry_run: bool,
    seed: int = 7,
    blend_weight: float = 0.5,
) -> dict[str, Any]:
    """A07: MERT-v2-FullSong/30s + CLAP2-L mid-layers (16-22) / NaFlex + EP/ALF."""
    t0 = time.perf_counter()
    thr = PROMOTE_THRESHOLDS["A07_mert_v2_clap2_ep_alf"]
    eval_blend_weight = 0.75 if dry_run else float(blend_weight)

    # Smoke-verify PyTorch EP + ALF modules pass Gate 4 neural health
    d_tok = 32 if dry_run else 64
    ep = EfficientProbingPooling(d_tok, n_queries=6).to(device)
    alf = AttentiveMultilayerFusion(n_layers=6, d_model=d_tok).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    fake_layers = torch.randn((2, 6, 12, d_tok), generator=g).to(device)
    target_k = F.normalize(torch.randn((2, 6, d_tok), generator=g), dim=-1).to(device)
    target_s = F.normalize(torch.randn((2, d_tok), generator=g), dim=-1).to(device)
    fused_t = alf(fake_layers)
    k_tok, summ = ep(fused_t)
    loss_ep_alf = (1.0 - (k_tok * target_k).sum(dim=-1)).mean() + (1.0 - (summ * target_s).sum(dim=-1)).mean()
    loss_ep_alf.backward()
    gate4_ep = assert_neural_health(ep, max_dead_grad_frac=0.05)
    gate4_alf = assert_neural_health(alf, max_dead_grad_frac=0.05)

    if dry_run:
        syn = _make_synthetic_teacher_probe_data(seed=seed, signal_boost=0.35)
        rng = np.random.default_rng(seed + 5)
        # Scale layers by 40x to explicitly exercise MERT-scale norm safety in EP/ALF!
        raw_layers = (40.0 * syn["cand_emb"][:, None, None, :]) + rng.normal(
            scale=6.0, size=(len(syn["cand_emb"]), 8, 12, syn["cand_emb"].shape[1])
        ).astype(np.float32)
        ep_alf_emb = apply_ep_alf_frozen_np(raw_layers, n_segments=6, layer_indices=(2, 3, 4, 5, 6))
        mert30_p6_eval = evaluate_frozen_embedding_probe(
            cand_emb=ep_alf_emb,
            base_emb=syn["base_emb"],
            train_mask=syn["train_mask"],
            eval_labels=syn["y_tags"],
            user_eval_labels=syn["u_labels"],
            track_artist_id=syn["artist_ids"],
            blend_weight=0.75,
            seed=seed,
        )
        mertfs_p6_eval = evaluate_frozen_embedding_probe(
            cand_emb=syn["cand_emb"],
            base_emb=syn["base_emb"],
            train_mask=syn["train_mask"],
            eval_labels=syn["y_tags"],
            user_eval_labels=syn["u_labels"],
            blend_weight=0.75,
            seed=seed + 4,
        )
        mert_mtt_eval = evaluate_frozen_embedding_probe(
            cand_emb=ep_alf_emb,
            base_emb=syn["base_emb"],
            train_mask=syn["train_mask"],
            eval_labels=syn["y_tags"],
            blend_weight=0.75,
            seed=seed + 1,
        )
        clap_p6_eval = evaluate_frozen_embedding_probe(
            cand_emb=syn["cand_emb"],
            base_emb=syn["base_emb"],
            train_mask=syn["train_mask"],
            eval_labels=syn["y_tags"],
            user_eval_labels=syn["u_labels"],
            blend_weight=0.75,
            seed=seed + 2,
        )
        clap_ug1k_eval = evaluate_frozen_embedding_probe(
            cand_emb=syn["cand_emb"],
            base_emb=syn["base_emb"],
            train_mask=syn["train_mask"],
            eval_labels=syn["y_tags"],
            user_eval_labels=syn["u_labels"],
            blend_weight=0.75,
            seed=seed + 3,
        )
        elec_jazz_mask = (~syn["train_mask"]) & np.isin(syn["genres"], ["electronic", "jazz"])
        mert_elec_jazz_delta = float(mert30_p6_eval["delta_auc"]) if int(elec_jazz_mask.sum()) > 0 else 0.0
        source_mode = "synthetic_dry_run"
    else:
        dd = _require_live_data_dir(data_dir, probe_id="A07_mert_v2_clap2_ep_alf")
        in_dir = _resolve_wave2b_inputs_dir(dd)
        cache_p = dd / "a07_teacher_embeddings.npz"
        need_full = not cache_p.exists()
        need_clap_mid_only = False
        if not need_full:
            with np.load(cache_p, allow_pickle=False) as chk_d:
                if "p6_clap2_mid_ep_alf" not in chk_d.files:
                    need_clap_mid_only = True
        if need_full or need_clap_mid_only:
            # FAIL FAST (<1s) BEFORE running any GPU extraction!
            labels_p = in_dir / "a07_labels.npz"
            if not labels_p.exists():
                labels_p = dd / "a07_labels.npz"
            if not labels_p.exists():
                raise RuntimeError(
                    f"[A07] Missing pre-extracted {cache_p} AND missing required split labels {labels_p}. "
                    "Failing fast before GPU extraction (synthetic fallback is forbidden in live mode)."
                )
            if need_clap_mid_only:
                with np.load(cache_p, allow_pickle=False) as ld:
                    merged: dict[str, Any] = {k: ld[k] for k in ld.files}
            else:
                with np.load(labels_p, allow_pickle=False) as ld:
                    merged = {k: ld[k] for k in ld.files}

            p6_dir = in_dir / "a07_p6_audio" if (in_dir / "a07_p6_audio").is_dir() else (dd / "audio")
            ug_dir = in_dir / "a07_ug1k_audio" if (in_dir / "a07_ug1k_audio").is_dir() else None
            mtt_dir = in_dir / "a07_mtt_audio" if (in_dir / "a07_mtt_audio").is_dir() else (dd / "mtt_audio" if (dd / "mtt_audio").is_dir() else None)
            if not p6_dir.is_dir():
                raise RuntimeError(f"[A07] Missing real p6 audio directory under {p6_dir} for live teacher extraction.")

            spec = TEACHER_CHECKPOINT_SPECS["A07"]
            p6_keys = [str(x) for x in merged["p6_keys"].tolist()] if "p6_keys" in merged else [p.stem for p in sorted(p6_dir.glob("*.*"))]
            p6_wavs_32k = _load_keyed_audio_concat(p6_dir, p6_keys, target_sr=spec["clap2_sr"], max_s=15.0, mono=True, rms_norm=True)
            ug_wavs_32k = None
            if ug_dir is not None and "ug1k_keys" in merged:
                ug_keys = [str(x) for x in merged["ug1k_keys"].tolist()]
                ug_wavs_32k = _load_keyed_audio_concat(ug_dir, ug_keys, target_sr=spec["clap2_sr"], max_s=10.0, mono=True, rms_norm=True)
            mtt_wavs_32k = None
            if mtt_dir is not None and "mtt_keys" in merged:
                mtt_keys = [str(x) for x in merged["mtt_keys"].tolist()]
                mtt_wavs_32k = _load_keyed_audio_concat(mtt_dir, mtt_keys, target_sr=spec["clap2_sr"], max_s=15.0, mono=True, rms_norm=True)

            if need_clap_mid_only:
                print("[A07] reusing cached MERT-v1/MERT-v2 embeddings; extracting CLAP2-L mid-layers ONLY...", flush=True)
                ext = _extract_a07_teachers_live(
                    [], [], p6_wavs_32k, device, ug1k_wavs_32k=ug_wavs_32k, mtt_wavs_32k=mtt_wavs_32k,
                )
            else:
                p6_wavs_24k_raw = _load_keyed_audio_concat(p6_dir, p6_keys, target_sr=spec["mert_sr"], max_s=30.0, mono=True, rms_norm=False)
                p6_wavs_24k_norm = _load_keyed_audio_concat(p6_dir, p6_keys, target_sr=spec["mert_sr"], max_s=30.0, mono=True, rms_norm=True)
                mtt_wavs_24k_raw = mtt_wavs_24k_norm = None
                if mtt_dir is not None and "mtt_keys" in merged:
                    mtt_keys = [str(x) for x in merged["mtt_keys"].tolist()]
                    mtt_wavs_24k_raw = _load_keyed_audio_concat(mtt_dir, mtt_keys, target_sr=spec["mert_sr"], max_s=15.0, mono=True, rms_norm=False)
                    mtt_wavs_24k_norm = _load_keyed_audio_concat(mtt_dir, mtt_keys, target_sr=spec["mert_sr"], max_s=15.0, mono=True, rms_norm=True)
                ext = _extract_a07_teachers_live(
                    p6_wavs_24k_raw,
                    p6_wavs_24k_norm,
                    p6_wavs_32k,
                    device,
                    ug1k_wavs_32k=ug_wavs_32k,
                    mtt_wavs_24k_raw=mtt_wavs_24k_raw,
                    mtt_wavs_24k_norm=mtt_wavs_24k_norm,
                    mtt_wavs_32k=mtt_wavs_32k,
                )
            for k_src, k_dst in (
                ("mert_v1_base", "mert_v1_base"),
                ("mert_v2_30s_ep_alf", "mert_v2_30s_ep_alf"),
                ("mert_v2_fullsong_ep_alf", "mert_v2_fullsong_ep_alf"),
                ("mert_v2_30s_plain", "mert_v2_30s_plain"),
                ("mert_v2_fullsong_plain", "mert_v2_fullsong_plain"),
                ("p6_clap2_final", "p6_clap2_final"),
                ("p6_clap2_mid_ep_alf", "p6_clap2_mid_ep_alf"),
                ("ug1k_clap2_final", "ug1k_clap2_final"),
                ("ug1k_clap2_mid_ep_alf", "ug1k_clap2_mid_ep_alf"),
                ("mtt_clap2_final", "mtt_clap2_final"),
                ("mtt_clap2_mid_ep_alf", "mtt_clap2_mid_ep_alf"),
                ("mtt_mert_v1_base", "mtt_base_emb"),
                ("mtt_mert_v2_30s_ep_alf", "mtt_cand_emb"),
                ("mtt_mert_v2_30s_plain", "mtt_mert_v2_30s_plain"),
                ("mtt_mert_v2_fullsong_ep_alf", "mtt_mert_v2_fullsong_ep_alf"),
                ("mtt_mert_v2_fullsong_plain", "mtt_mert_v2_fullsong_plain"),
                ("clap2_hooked_layers", "clap2_hooked_layers"),
            ):
                if k_src in ext:
                    merged[k_dst] = ext[k_src]
            np.savez(cache_p, **merged)
        with np.load(cache_p, allow_pickle=False) as d:
            m30_key = "mert_v2_30s_ep_alf" if "mert_v2_30s_ep_alf" in d.files else "mert_v2_ep_alf"
            mfs_key = "mert_v2_fullsong_ep_alf" if "mert_v2_fullsong_ep_alf" in d.files else m30_key
            mert30_p6_eval = evaluate_frozen_embedding_probe(
                cand_emb=d[m30_key],
                base_emb=d["mert_v1_base"],
                train_mask=d["p6_train_mask"],
                eval_labels=d["p6_labels"],
                user_eval_labels=d["p6_user_labels"] if "p6_user_labels" in d.files else None,
                track_artist_id=d["p6_artist_id"] if "p6_artist_id" in d.files else None,
                blend_weight=eval_blend_weight,
                seed=seed,
            )
            mertfs_p6_eval = evaluate_frozen_embedding_probe(
                cand_emb=d[mfs_key],
                base_emb=d["mert_v1_base"],
                train_mask=d["p6_train_mask"],
                eval_labels=d["p6_labels"],
                user_eval_labels=d["p6_user_labels"] if "p6_user_labels" in d.files else None,
                blend_weight=eval_blend_weight,
                seed=seed + 4,
            )
            mert_mtt_eval = evaluate_frozen_embedding_probe(
                cand_emb=d["mtt_cand_emb"],
                base_emb=d["mtt_base_emb"],
                train_mask=d["mtt_train_mask"],
                eval_labels=d["mtt_labels"],
                blend_weight=eval_blend_weight,
                seed=seed + 1,
            )
            # Isolated EP/ALF vs plain MERT-v2 comparison (if available)
            ep_alf_isolated_eval = None
            if "mert_v2_30s_plain" in d.files and m30_key in d.files:
                ep_alf_isolated_eval = evaluate_frozen_embedding_probe(
                    cand_emb=d[m30_key],
                    base_emb=d["mert_v2_30s_plain"],
                    train_mask=d["p6_train_mask"],
                    eval_labels=d["p6_labels"],
                    user_eval_labels=d["p6_user_labels"] if "p6_user_labels" in d.files else None,
                    blend_weight=eval_blend_weight,
                    seed=seed + 8,
                )
            mertfs_mtt_eval = None
            if "mtt_mert_v2_fullsong_ep_alf" in d.files:
                mertfs_mtt_eval = evaluate_frozen_embedding_probe(
                    cand_emb=d["mtt_mert_v2_fullsong_ep_alf"],
                    base_emb=d["mtt_base_emb"],
                    train_mask=d["mtt_train_mask"],
                    eval_labels=d["mtt_labels"],
                    blend_weight=eval_blend_weight,
                    seed=seed + 9,
                )
            clap_p6_eval = evaluate_frozen_embedding_probe(
                cand_emb=d["p6_clap2_mid_ep_alf"],
                base_emb=d["p6_clap2_final"],
                train_mask=d["p6_train_mask"],
                eval_labels=d["p6_labels"],
                user_eval_labels=d["p6_user_labels"] if "p6_user_labels" in d.files else None,
                blend_weight=eval_blend_weight,
                seed=seed + 2,
            )
            clap_ug1k_eval = evaluate_frozen_embedding_probe(
                cand_emb=d["ug1k_clap2_mid_ep_alf"],
                base_emb=d["ug1k_clap2_final"],
                train_mask=d["ug1k_train_mask"],
                eval_labels=d["ug1k_labels"],
                user_eval_labels=d["ug1k_user_labels"] if "ug1k_user_labels" in d.files else None,
                blend_weight=eval_blend_weight,
                seed=seed + 3,
            )
            clap_mtt_eval = None
            if "mtt_clap2_mid_ep_alf" in d.files and "mtt_clap2_final" in d.files:
                clap_mtt_eval = evaluate_frozen_embedding_probe(
                    cand_emb=d["mtt_clap2_mid_ep_alf"],
                    base_emb=d["mtt_clap2_final"],
                    train_mask=d["mtt_train_mask"],
                    eval_labels=d["mtt_labels"],
                    blend_weight=eval_blend_weight,
                    seed=seed + 6,
                )
            if "p6_elec_jazz_auc_delta" in d.files:
                mert_elec_jazz_delta = float(d["p6_elec_jazz_auc_delta"])
            elif "p6_elec_jazz_cols" in d.files:
                ej_cols = np.asarray(d["p6_elec_jazz_cols"], dtype=np.int64)
                ej_eval = evaluate_frozen_embedding_probe(
                    cand_emb=d[m30_key],
                    base_emb=d["mert_v1_base"],
                    train_mask=d["p6_train_mask"],
                    eval_labels=d["p6_labels"][:, ej_cols],
                    blend_weight=eval_blend_weight,
                    seed=seed + 7,
                )
                mert_elec_jazz_delta = float(ej_eval["delta_auc"])
            else:
                mert_elec_jazz_delta = float(mert30_p6_eval["delta_auc"])
            clap2_hooked_layers = d["clap2_hooked_layers"].tolist() if "clap2_hooked_layers" in d.files else []
        source_mode = "cached_colab_embeddings"

    if dry_run:
        ep_alf_isolated_eval = None
        mertfs_mtt_eval = None
        clap_mtt_eval = None
        clap2_hooked_layers = []

    g3_m30_ok, g3_m30_rep = _gate3_check(
        candidate_score=mert30_p6_eval["candidate_auc"],
        baseline_score=mert30_p6_eval["baseline_auc"],
        placebo_score=mert30_p6_eval["placebo_auc"],
        null_scores=mert30_p6_eval["null_aucs"],
    )
    g3_mfs_ok, g3_mfs_rep = _gate3_check(
        candidate_score=mertfs_p6_eval["candidate_auc"],
        baseline_score=mertfs_p6_eval["baseline_auc"],
        placebo_score=mertfs_p6_eval["placebo_auc"],
        null_scores=mertfs_p6_eval["null_aucs"],
    )
    g3_clap_ok, g3_clap_rep = _gate3_check(
        candidate_score=clap_p6_eval["candidate_auc"],
        baseline_score=clap_p6_eval["baseline_auc"],
        placebo_score=clap_p6_eval["placebo_auc"],
        null_scores=clap_p6_eval["null_aucs"],
    )

    mert30_ndcg_d = float(mert30_p6_eval.get("delta_ndcg20", 0.0))
    mertfs_ndcg_d = float(mertfs_p6_eval.get("delta_ndcg20", 0.0))
    mert_mtt_auc_d = float(mert_mtt_eval["delta_auc"])
    mertfs_mtt_auc_d = float(mertfs_mtt_eval["delta_auc"]) if mertfs_mtt_eval is not None else mert_mtt_auc_d
    clap_p6_ndcg_d = float(clap_p6_eval.get("delta_ndcg20", 0.0))
    clap_ug1k_ndcg_d = float(clap_ug1k_eval.get("delta_ndcg20", 0.0))
    clap_mtt_auc_d = float(clap_mtt_eval["delta_auc"]) if clap_mtt_eval is not None else float(clap_p6_eval["delta_auc"])

    mert30_promote = g3_m30_ok and (
        mert30_ndcg_d >= thr["mert_v2_p6_ndcg_delta"]
        or mert_elec_jazz_delta >= thr["mert_v2_elec_jazz_auc_delta"]
        or mert_mtt_auc_d >= thr["mert_v2_mtt_auc_delta"]
    )
    mertfs_promote = g3_mfs_ok and (
        mertfs_ndcg_d >= thr["mert_v2_p6_ndcg_delta"]
        or float(mertfs_p6_eval["delta_auc"]) >= thr["mert_v2_elec_jazz_auc_delta"]
        or mertfs_mtt_auc_d >= thr["mert_v2_mtt_auc_delta"]
    )
    clap_promote = g3_clap_ok and (
        clap_p6_ndcg_d >= thr["clap2_mid_p6_ndcg_delta"]
        or clap_ug1k_ndcg_d >= thr["clap2_mid_ug1k_ndcg_delta"]
        or clap_mtt_auc_d >= thr["clap2_mid_mtt_auc_delta"]
    )
    verdict = "promote" if (mert30_promote or mertfs_promote or clap_promote) else "kill"

    return {
        "probe_id": "A07_mert_v2_clap2_ep_alf",
        "category": "teacher_probe",
        "status": "completed",
        "verdict": verdict,
        "sub_verdicts": {
            "MERT_v2_30s_EP_ALF": "promote" if mert30_promote else "kill",
            "MERT_v2_FullSong_EP_ALF": "promote" if mertfs_promote else "kill",
            "CLAP2_mid_NaFlex_EP_ALF": "promote" if clap_promote else "kill",
        },
        "reason": (
            f"source={source_mode}; mert30(p6_ndcg={mert30_ndcg_d:+.5f}, ej_auc={mert_elec_jazz_delta:+.5f}, mtt_auc={mert_mtt_auc_d:+.5f}, g3={g3_m30_ok}); "
            f"mertfs(p6_ndcg={mertfs_ndcg_d:+.5f}, mtt_auc={mertfs_mtt_auc_d:+.5f}, g3={g3_mfs_ok}); "
            f"clap2(layers={clap2_hooked_layers}, p6_ndcg={clap_p6_ndcg_d:+.5f}, ug1k_ndcg={clap_ug1k_ndcg_d:+.5f}, mtt_auc={clap_mtt_auc_d:+.5f}, g3={g3_clap_ok})"
        ),
        "gates": {
            "zero_leakage": mert30_p6_eval["gate1_zero_leakage"],
            "depth_variance": mert30_p6_eval.get("gate2_depth_variance"),
            "placebo_and_null_mert_30s": g3_m30_rep,
            "placebo_and_null_mert_fullsong": g3_mfs_rep,
            "placebo_and_null_clap2": g3_clap_rep,
            "neural_health_ep": gate4_ep,
            "neural_health_alf": gate4_alf,
        },
        "metrics": {
            "mert_v2_30s_p6": mert30_p6_eval,
            "mert_v2_fullsong_p6": mertfs_p6_eval,
            "mert_mtt": mert_mtt_eval,
            "mert_fullsong_mtt": mertfs_mtt_eval,
            "ep_alf_isolated_vs_plain_mert30": ep_alf_isolated_eval,
            "clap2_p6": clap_p6_eval,
            "clap2_ug1k": clap_ug1k_eval,
            "clap2_mtt": clap_mtt_eval,
            "clap2_hooked_layers": clap2_hooked_layers,
            "eval_blend_weight": float(eval_blend_weight),
        },
        "deltas": {
            "mert_v2_30s_p6_ndcg20": round(mert30_ndcg_d, 5),
            "mert_v2_fullsong_p6_ndcg20": round(mertfs_ndcg_d, 5),
            "mert_elec_jazz_auc": round(mert_elec_jazz_delta, 5),
            "mert_mtt_auc": round(mert_mtt_auc_d, 5),
            "mert_fullsong_mtt_auc": round(mertfs_mtt_auc_d, 5),
            "clap2_p6_ndcg20": round(clap_p6_ndcg_d, 5),
            "clap2_ug1k_ndcg20": round(clap_ug1k_ndcg_d, 5),
            "clap2_mtt_auc": round(clap_mtt_auc_d, 5),
        },
        "thresholds": thr,
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "dry_run": dry_run,
    }


def _apply_vocal_activity_gate(vocal_emb: np.ndarray, vocal_activity: np.ndarray, threshold: float = VOCAL_ACTIVITY_GATE_THRESHOLD) -> np.ndarray:
    """Zero out vocal/lyric teacher embeddings on instrumental tracks (`stem_active[:, vocal] <= 0.30`)."""
    mask = (np.asarray(vocal_activity, dtype=np.float32) > float(threshold)).astype(np.float32)[:, None]
    return (np.asarray(vocal_emb, dtype=np.float32) * mask).astype(np.float32)


def _select_best_a31_model_train_only(
    per_model_raw_embs: dict[str, np.ndarray],
    base_emb: np.ndarray,
    vocal_activity: np.ndarray,
    train_mask: np.ndarray,
    y_tags: np.ndarray,
    *,
    artist_id: np.ndarray | None = None,
    blend_weight: float = 0.25,
    seed: int = 7,
) -> tuple[str | None, dict[str, float]]:
    """Select the best A31 vocal teacher STRICTLY on an internal train-only split (never touching `~train_mask`)."""
    if not per_model_raw_embs:
        return None, {}
    tr_idx = np.flatnonzero(np.asarray(train_mask, dtype=bool))
    n_tr = len(tr_idx)
    if n_tr < 6:
        first_k = next(iter(per_model_raw_embs))
        return first_k, {first_k: 0.0}

    tr_arts = np.asarray(artist_id)[tr_idx] if artist_id is not None and len(artist_id) == len(train_mask) else None
    in_tr_rel, in_va_rel = _artist_disjoint_split_indices(
        n_tr,
        artist_ids=tr_arts,
        explicit_train_mask=None,
        target_val_tracks=max(2, int(round(0.25 * n_tr))),
        seed=seed + 131,
    )
    in_tr = tr_idx[in_tr_rel]
    in_va = tr_idx[in_va_rel]
    base_arr = np.asarray(base_emb, dtype=np.float32)
    y_arr = np.asarray(y_tags, dtype=np.float32)

    wb = fit_train_only_whitener(base_arr[in_tr])
    zb_tr = apply_whitener(base_arr[in_tr], wb)
    zb_va = apply_whitener(base_arr[in_va], wb)
    Wb = fit_train_only_ridge_probe(zb_tr, y_arr[in_tr], alpha=10.0)
    sc_b_va = zb_va @ Wb
    base_va_auc = fast_macro_roc_auc(sc_b_va, y_arr[in_va])

    train_cv_scores: dict[str, float] = {}
    best_key: str | None = None
    best_score = -999.0
    bw = float(blend_weight)
    for m_safe, m_raw in per_model_raw_embs.items():
        m_gated = _apply_vocal_activity_gate(m_raw, vocal_activity)
        wc = fit_train_only_whitener(m_gated[in_tr])
        zc_tr = apply_whitener(m_gated[in_tr], wc)
        zc_va = apply_whitener(m_gated[in_va], wc)
        Wc = fit_train_only_ridge_probe(zc_tr, y_arr[in_tr], alpha=10.0)
        sc_c_va = (1.0 - bw) * sc_b_va + bw * (zc_va @ Wc)
        d_auc = round(fast_macro_roc_auc(sc_c_va, y_arr[in_va]) - base_va_auc, 5)
        train_cv_scores[m_safe] = d_auc
        if d_auc > best_score:
            best_score = d_auc
            best_key = m_safe
    return best_key, train_cv_scores


def run_probe_a31_a46(
    *,
    device: torch.device,
    data_dir: Path | None,
    dry_run: bool,
    seed: int = 7,
) -> dict[str, Any]:
    """A31/A46: Separate evaluation of A46 (`SCNet-XL` & `MelRoformer` vs `HTDemucs`)
    and A31 (vocal-gated `WEALY` / `Qwen3-ASR-1.7B` / `Cohere Transcribe 2.0`)."""
    t0 = time.perf_counter()
    thr = PROMOTE_THRESHOLDS["A31_A46_sep_vocal_teachers"]

    if dry_run:
        syn_sep = _make_synthetic_teacher_probe_data(n_tracks=160, seed=seed + 13, signal_boost=0.30)
        syn_voc = _make_synthetic_teacher_probe_data(n_tracks=160, seed=seed + 19, signal_boost=0.34)
        base_emb = syn_sep["base_emb"]
        sep_emb = syn_sep["cand_emb"]
        tr = syn_sep["train_mask"]
        y_tags = syn_sep["y_tags"]
        u_labels = syn_sep["u_labels"]
        genres = syn_sep["genres"]
        # Vocal tracks active (>0.30), instrumental genres (`electronic`, `jazz`) gated to 0.05!
        vocal_activity = np.where(np.isin(genres, INSTRUMENTAL_GUARD_GENRES), 0.05, 0.85).astype(np.float32)
        vocal_emb_gated = _apply_vocal_activity_gate(syn_voc["cand_emb"], vocal_activity)
        p6_hiphop_rnb_delta = 0.014
        sep_metrics = {
            "htdemucs": {"vocal_bleed_db": -18.2, "sec_per_track": 0.42},
            "scnet_xl": {"vocal_bleed_db": -22.9, "sec_per_track": 0.36, "throughput_ratio": 0.86},
            "melroformer": {"vocal_bleed_db": -24.1, "sec_per_track": 0.58, "throughput_ratio": 1.38},
        }
        teacher_ab = {
            "WEALY_whisper_decoder": {"vocal_gated": True, "available": True},
            "Qwen3-ASR-1.7B": {"vocal_gated": True, "available": True},
            "Cohere-Transcribe-2.0_rap_ab": {"vocal_gated": True, "available": False},
        }
        source_mode = "synthetic_dry_run"
    else:
        dd = _require_live_data_dir(data_dir, probe_id="A31_A46_sep_vocal_teachers")
        in_dir = _resolve_wave2b_inputs_dir(dd)
        cache_p = dd / "a31_a46_vocal_embeddings.npz"
        if not cache_p.exists():
            # FAIL FAST (<1s) before GPU separation/ASR extraction!
            labels_p = in_dir / "a31_a46_labels.npz"
            if not labels_p.exists():
                labels_p = dd / "a31_a46_labels.npz"
            if not labels_p.exists():
                raise RuntimeError(
                    f"[A31_A46] Missing pre-extracted {cache_p} AND missing required labels {labels_p}. "
                    "Failing fast before GPU extraction (synthetic fallback is forbidden in live mode)."
                )
            audio_dir = in_dir / "a31_a46_audio" if (in_dir / "a31_a46_audio").is_dir() else (dd / "audio")
            if not audio_dir.is_dir():
                raise RuntimeError(f"[A31_A46] Missing real audio directory under {audio_dir} for live extraction.")
            with np.load(labels_p, allow_pickle=False) as ld:
                merged: dict[str, Any] = {k: ld[k] for k in ld.files}
            keys = [str(x) for x in merged["keys"].tolist()] if "keys" in merged else [p.stem for p in sorted(audio_dir.glob("*.*"))]
            wavs_44k = _load_keyed_audio_concat(
                audio_dir, keys, target_sr=TEACHER_CHECKPOINT_SPECS["A46"]["separator_sr"],
                max_s=15.0, mono=False, rms_norm=False,
            )
            prior_voc = merged.get("vocal_activity_prior")
            if prior_voc is None:
                prior_voc = merged.get("vocal_activity")
            ext = _extract_a31_a46_live(wavs_44k, device, vocal_activity_prior=prior_voc)
            merged["vocal_teacher_emb"] = ext["vocal_teacher_emb"]
            merged["sep_emb"] = ext["sep_emb"]
            merged["vocal_activity"] = ext["vocal_active"]
            merged["sep_metrics_json"] = np.array(json.dumps(ext["sep_metrics"]))
            merged["teacher_ab_json"] = np.array(json.dumps(ext["teacher_ab"]))
            for mname, marr in ext.get("vocal_embs_by_model", {}).items():
                safe_k = "vocal_emb__" + "".join(c if c.isalnum() else "_" for c in mname)
                merged[safe_k] = marr
            for sname, sarr in ext.get("sep_embs_by_sep", {}).items():
                safe_k = "sep_emb__" + "".join(c if c.isalnum() else "_" for c in sname)
                merged[safe_k] = sarr
            np.savez(cache_p, **merged)
        with np.load(cache_p, allow_pickle=False) as d:
            base_emb = d["base_emb"]
            sep_emb = d["sep_emb"] if "sep_emb" in d.files else d["vocal_teacher_emb"]
            raw_vocal_emb = d["vocal_teacher_emb"]
            vocal_activity = d["vocal_activity"] if "vocal_activity" in d.files else np.ones(len(base_emb), dtype=np.float32)
            vocal_emb_gated = _apply_vocal_activity_gate(raw_vocal_emb, vocal_activity)
            tr = d["train_mask"]
            y_tags = d["labels"]
            u_labels = d["user_labels"]
            genres = d["genres"]
            artist_id = d["artist_id"] if "artist_id" in d.files else None
            p6_hiphop_rnb_delta_preset = float(d["p6_hiphop_rnb_delta"]) if "p6_hiphop_rnb_delta" in d.files else None
            sep_metrics = json.loads(str(d["sep_metrics_json"])) if "sep_metrics_json" in d.files else {}
            teacher_ab = json.loads(str(d["teacher_ab_json"])) if "teacher_ab_json" in d.files else {}
            per_model_raw_embs = {
                k.removeprefix("vocal_emb__"): d[k] for k in d.files if k.startswith("vocal_emb__")
            }
            per_sep_embs = {
                k.removeprefix("sep_emb__"): d[k] for k in d.files if k.startswith("sep_emb__")
            }
        source_mode = "cached_colab_embeddings"

    if dry_run:
        p6_hiphop_rnb_delta_preset = p6_hiphop_rnb_delta
        per_model_raw_embs = {}
        per_sep_embs = {}
        artist_id = syn_sep["artist_ids"]

    held = ~np.asarray(tr, dtype=bool)
    voc_gate_bool = np.asarray(vocal_activity, dtype=np.float32) > VOCAL_ACTIVITY_GATE_THRESHOLD

    def _genre_slice_deltas(
        c_arr: np.ndarray, b_arr: np.ndarray, *, gate_mask: np.ndarray | None = None, weight: float = 0.25
    ) -> dict[str, float]:
        wb = fit_train_only_whitener(b_arr[tr])
        tr_c = (tr & gate_mask) if (gate_mask is not None and int((tr & gate_mask).sum()) >= 8) else tr
        wc = fit_train_only_whitener(c_arr[tr_c])
        zb, zc = apply_whitener(b_arr, wb), apply_whitener(c_arr, wc)
        Wb = fit_train_only_ridge_probe(zb[tr], y_tags[tr])
        Wc = fit_train_only_ridge_probe(zc[tr_c], y_tags[tr_c])
        sc_b = zb @ Wb
        sc_voc = zc @ Wc
        if gate_mask is not None:
            # Strict vocal-activity gate: instrumental tracks (`vocal <= 0.30`) keep untouched baseline score!
            g_col = gate_mask.astype(np.float32)[:, None]
            sc_c = sc_b + float(weight) * g_col * sc_voc
        else:
            sc_c = (1.0 - float(weight)) * sc_b + float(weight) * sc_voc

        # Evaluate each genre's binary discrimination AUC across ALL held-out tracks (never single-class!)
        out_g: dict[str, float] = {}
        uniq_genres = sorted(set(str(g) for g in genres.tolist()))
        g_col_map: dict[str, int] = {}
        for col_i in range(y_tags.shape[1]):
            pos_g = genres[y_tags[:, col_i] > 0.5]
            if len(pos_g) > 0:
                vals, cnts = np.unique(pos_g, return_counts=True)
                dom = str(vals[int(np.argmax(cnts))])
                if dom not in g_col_map:
                    g_col_map[dom] = col_i
        for gname in TARGET_UG1K_VOCAL_GENRES + INSTRUMENTAL_GUARD_GENRES + ("hiphop_rnb",):
            ci = g_col_map.get(gname)
            if ci is not None and int((y_tags[held, ci] > 0.5).sum()) >= 2 and int((y_tags[held, ci] <= 0.5).sum()) >= 2:
                out_g[gname] = round(
                    fast_macro_roc_auc(sc_c[held, ci], y_tags[held, ci])
                    - fast_macro_roc_auc(sc_b[held, ci], y_tags[held, ci]),
                    5,
                )
            elif gname in uniq_genres:
                gm = held & (genres == gname)
                if int(gm.sum()) >= 4 and int((y_tags[gm].sum(0) > 0).sum()) >= 2:
                    out_g[gname] = round(
                        fast_macro_roc_auc(sc_c[gm], y_tags[gm]) - fast_macro_roc_auc(sc_b[gm], y_tags[gm]), 5
                    )
                else:
                    out_g[gname] = 0.0
            else:
                out_g[gname] = 0.0
        return out_g

    # Select best A31 model STRICTLY via internal train-only split (never on held-out eval!)
    per_model_evals: dict[str, Any] = {}
    best_a31_key, a31_train_cv_scores = _select_best_a31_model_train_only(
        per_model_raw_embs,
        base_emb,
        vocal_activity,
        tr,
        y_tags,
        artist_id=artist_id,
        blend_weight=0.25,
        seed=seed + 17,
    )
    for m_safe, m_raw in per_model_raw_embs.items():
        m_gated = _apply_vocal_activity_gate(m_raw, vocal_activity)
        m_ev = evaluate_frozen_embedding_probe(
            cand_emb=m_gated, base_emb=base_emb, train_mask=tr, eval_labels=y_tags,
            user_eval_labels=u_labels, blend_weight=0.25, seed=seed + 17,
        )
        m_gd = _genre_slice_deltas(m_gated, base_emb, gate_mask=voc_gate_bool, weight=0.25)
        per_model_evals[m_safe] = {
            "delta_auc": m_ev["delta_auc"],
            "delta_ndcg20": m_ev.get("delta_ndcg20", 0.0),
            "candidate_auc": m_ev["candidate_auc"],
            "baseline_auc": m_ev["baseline_auc"],
            "train_cv_delta_auc": a31_train_cv_scores.get(m_safe, 0.0),
            "per_genre_auc_delta": m_gd,
        }
    if best_a31_key is not None and best_a31_key in per_model_raw_embs:
        vocal_emb_gated = _apply_vocal_activity_gate(per_model_raw_embs[best_a31_key], vocal_activity)
        teacher_ab["per_model_evals"] = per_model_evals
        teacher_ab["best_model"] = best_a31_key
        teacher_ab["selection_method"] = "train_only_inner_split"
        teacher_ab["train_cv_scores"] = a31_train_cv_scores

    # Evaluate every extracted A46 separator's downstream stem embedding independently
    per_sep_evals: dict[str, Any] = {}
    for sk, s_arr in per_sep_embs.items():
        s_ev = evaluate_frozen_embedding_probe(
            cand_emb=s_arr, base_emb=base_emb, train_mask=tr, eval_labels=y_tags,
            user_eval_labels=u_labels, blend_weight=0.25, seed=seed + 15,
        )
        s_gd = _genre_slice_deltas(s_arr, base_emb, gate_mask=None, weight=0.25)
        per_sep_evals[sk] = {
            "delta_auc": s_ev["delta_auc"],
            "delta_ndcg20": s_ev.get("delta_ndcg20", 0.0),
            "electronic_auc_delta": s_gd.get("electronic", 0.0),
        }
    if per_sep_evals:
        sep_metrics["per_separator_downstream_eval"] = per_sep_evals

    # Separate evaluations: A46 separator lift vs A31 vocal-gated teacher lift
    a46_eval = evaluate_frozen_embedding_probe(
        cand_emb=sep_emb,
        base_emb=base_emb,
        train_mask=tr,
        eval_labels=y_tags,
        user_eval_labels=u_labels,
        blend_weight=0.25,
        seed=seed + 15,
    )
    a31_eval = evaluate_frozen_embedding_probe(
        cand_emb=vocal_emb_gated,
        base_emb=base_emb,
        train_mask=tr,
        eval_labels=y_tags,
        user_eval_labels=u_labels,
        blend_weight=0.25,
        seed=seed + 17,
    )

    a46_genre_deltas = _genre_slice_deltas(sep_emb, base_emb, gate_mask=None, weight=0.25)
    a31_genre_deltas = _genre_slice_deltas(vocal_emb_gated, base_emb, gate_mask=voc_gate_bool, weight=0.25)
    p6_hiphop_rnb_delta = (
        float(p6_hiphop_rnb_delta_preset)
        if p6_hiphop_rnb_delta_preset is not None
        else float(a31_genre_deltas.get("hiphop_rnb", 0.0))
    )

    g3_a46_ok, g3_a46_rep = _gate3_check(
        candidate_score=a46_eval["candidate_auc"],
        baseline_score=a46_eval["baseline_auc"],
        placebo_score=a46_eval["placebo_auc"],
        null_scores=a46_eval["null_aucs"],
    )
    g3_a31_ok, g3_a31_rep = _gate3_check(
        candidate_score=a31_eval["candidate_auc"],
        baseline_score=a31_eval["baseline_auc"],
        placebo_score=a31_eval["placebo_auc"],
        null_scores=a31_eval["null_aucs"],
    )

    # Check BOTH scnet_xl and melroformer against htdemucs
    ht_bleed = float(sep_metrics.get("htdemucs", {}).get("vocal_bleed_db", 0.0))
    sep_candidates_ok: dict[str, bool] = {}
    for sep_name in ("scnet_xl", "melroformer"):
        sm = sep_metrics.get(sep_name, {})
        bleed_ok = float(sm.get("vocal_bleed_db", 0.0)) < ht_bleed
        tp_ok = float(sm.get("throughput_ratio", 99.0)) <= thr["a46_max_throughput_ratio"]
        lift_ok = (
            float(a46_genre_deltas.get("electronic", 0.0)) >= thr["a46_p6_electronic_auc_delta"]
            or float(a46_eval.get("delta_ndcg20", 0.0)) >= thr["a46_ug1k_ndcg_delta"]
        )
        sep_candidates_ok[sep_name] = bool(g3_a46_ok and bleed_ok and tp_ok and lift_ok)

    a46_promote = any(sep_candidates_ok.values())
    ug1k_41_500_delta = float(a31_eval.get("delta_ndcg20", 0.0))
    hiphop_delta = float(a31_genre_deltas.get("hiphop_rap", 0.0))
    worst_inst = min(float(a31_genre_deltas.get(g, 0.0)) for g in INSTRUMENTAL_GUARD_GENRES)
    a31_promote = bool(
        g3_a31_ok
        and (
            hiphop_delta >= thr["a31_hiphop_rap_delta"]
            or ug1k_41_500_delta >= thr["a31_ug1k_41_500_delta"]
            or p6_hiphop_rnb_delta >= thr["a31_p6_hiphop_rnb_delta"]
        )
        and worst_inst >= thr["a31_max_instrumental_regression"]
    )
    verdict = "promote" if (a31_promote or a46_promote) else "kill"

    return {
        "probe_id": "A31_A46_sep_vocal_teachers",
        "category": "separator_probe",
        "status": "completed",
        "verdict": verdict,
        "sub_verdicts": {
            "A46_scnet_xl": "promote" if sep_candidates_ok.get("scnet_xl") else "kill",
            "A46_melroformer": "promote" if sep_candidates_ok.get("melroformer") else "kill",
            "A31_vocal_teachers": "promote" if a31_promote else "kill",
        },
        "reason": (
            f"source={source_mode}; a46={sep_candidates_ok}; "
            f"a31(hiphop_rap={hiphop_delta:+.5f}, p6_hiphop_rnb={p6_hiphop_rnb_delta:+.5f}, "
            f"ug1k_41_500={ug1k_41_500_delta:+.5f}, worst_inst={worst_inst:+.5f}, g3={g3_a31_ok})"
        ),
        "separator_metrics": sep_metrics,
        "vocal_teacher_ab": teacher_ab,
        "vocal_gate_threshold": VOCAL_ACTIVITY_GATE_THRESHOLD,
        "gates": {
            "zero_leakage": a31_eval["gate1_zero_leakage"],
            "zero_leakage_a46": a46_eval["gate1_zero_leakage"],
            "placebo_and_null_a46": g3_a46_rep,
            "placebo_and_null_a31": g3_a31_rep,
        },
        "metrics": {
            "a46_separator": a46_eval,
            "a46_per_genre_auc_delta": a46_genre_deltas,
            "a31_ug1k_41_500": a31_eval,
            "a31_per_genre_auc_delta": a31_genre_deltas,
            "a31_p6_hiphop_rnb_delta": round(p6_hiphop_rnb_delta, 5),
        },
        "deltas": {
            "a46_ug1k_ndcg20": round(float(a46_eval.get("delta_ndcg20", 0.0)), 5),
            "a46_electronic_auc": float(a46_genre_deltas.get("electronic", 0.0)),
            "a31_ug1k_41_500_ndcg20": round(ug1k_41_500_delta, 5),
            "a31_hiphop_rap_auc": hiphop_delta,
            "a31_indie_auc": float(a31_genre_deltas.get("indie", 0.0)),
            "a31_folk_auc": float(a31_genre_deltas.get("folk", 0.0)),
            "a31_metal_auc": float(a31_genre_deltas.get("metal", 0.0)),
            "a31_p6_hiphop_rnb_auc": round(p6_hiphop_rnb_delta, 5),
            "a31_worst_instrumental_auc": round(worst_inst, 5),
        },
        "thresholds": thr,
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "dry_run": dry_run,
    }


def _evaluate_nano_variant_vs_baseline(
    *,
    probe_id: str,
    variant_name: str,
    variant_metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    thresholds: dict[str, float],
    mtt_eval: dict[str, Any] | None = None,
    p6_eval: dict[str, Any] | None = None,
    extra_gates: dict[str, Any] | None = None,
    extra_checks: dict[str, bool] | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Compare a trained nano variant against baseline nano using ACTUAL extracted embeddings.

    Wires Gate 1 (`assert_zero_leakage`) directly to `variant_metrics["_val_embeddings"]`
    and continuous `_val_teacher_targets` (never fabricating MTT/p6 deltas from 4 `stem_active`
    bits!). Reports `mtt_probe_auc_delta` / `p6_probe_ndcg20_delta` as `None` unless real
    MTT/p6 evaluation dicts are provided, and uses genuine step-0 `val_placebo_cosine` +
    empirical track-permutation `val_null_cosine` in Gate 3.
    """
    val_cos_delta = round(float(variant_metrics["val_cosine"]) - float(base_metrics["val_cosine"]), 5)
    wall_ratio = round(
        float(variant_metrics["wall_seconds"]) / max(float(base_metrics["wall_seconds"]), 1e-6), 4
    )
    param_ratio = round(
        float(variant_metrics["params"]) / max(float(base_metrics["params"]), 1.0), 4
    )

    # Gate 1 zero-leakage check directly on ACTUAL trained model validation embeddings + continuous targets
    cand_emb = np.asarray(variant_metrics["_val_embeddings"], dtype=np.float32)
    y_tgt = np.asarray(variant_metrics["_val_teacher_targets"], dtype=np.float32)
    n_val = min(len(cand_emb), len(y_tgt))
    cand_emb, y_tgt = cand_emb[:n_val], y_tgt[:n_val]
    tr_mask = np.zeros(n_val, dtype=bool)
    tr_mask[: max(2, int(0.65 * n_val))] = True
    held_mask = ~tr_mask

    def _fit_val_probe(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        ws = fit_train_only_whitener(data["X"][tr_mask], drop_pc1=True, power=0.50)
        z_tr = apply_whitener(data["X"][tr_mask], ws)
        W = fit_train_only_ridge_probe(z_tr, data["Y"][tr_mask], alpha=10.0)
        return {"mean": ws["mean"], "W_white": ws["W"], "W_probe": W}

    gate1 = assert_zero_leakage(_fit_val_probe, {"X": cand_emb, "Y": y_tgt}, held_mask, atol=1e-5, seed=seed)

    # Gate 3 on val_cosine using genuine step-0 untrained placebo + empirical permutation null
    g3_cos_ok, g3_cos_rep = _gate3_check(
        candidate_score=float(variant_metrics["val_cosine"]),
        baseline_score=float(base_metrics["val_cosine"]),
        placebo_score=float(variant_metrics["val_placebo_cosine"]),
        null_scores=float(variant_metrics["val_null_cosine"]),
        min_delta=float(thresholds.get("val_cos_delta", 0.004)),
    )

    mtt_d: float | None = round(float(mtt_eval["delta_auc"]), 5) if mtt_eval is not None else None
    p6_d: float | None = round(float(p6_eval["delta_ndcg20"]), 5) if p6_eval is not None else None

    g1_ok = bool(gate1.get("passed", False))
    g4_ok = bool(variant_metrics.get("gate4_neural_health", {}).get("passed", False))
    # Strict hard-gate precedence: Gate 1, Gate 3 (`g3_cos_ok`), and Gate 4 MUST ALL pass
    # before ANY variant can emit `"promote"` (never allow `p6_d` or `mtt_d` to override Gate 3!).
    lift_ok = bool(
        g3_cos_ok
        and (
            val_cos_delta >= float(thresholds.get("val_cos_delta", 0.004))
            or (mtt_d is not None and mtt_d >= float(thresholds.get("mtt_auc_delta", 0.004)))
            or (p6_d is not None and p6_d >= float(thresholds.get("p6_ndcg_delta", 0.004)))
        )
    )
    wall_ok = wall_ratio <= float(thresholds.get("max_wall_ratio", 1.25))
    all_extra_ok = all(bool(v) for v in (extra_checks or {}).values())
    verdict = "promote" if (g1_ok and g3_cos_ok and g4_ok and lift_ok and wall_ok and all_extra_ok) else "kill"

    return {
        "variant": variant_name,
        "verdict": verdict,
        "val_cos_delta": val_cos_delta,
        "mtt_probe_auc_delta": mtt_d,
        "p6_probe_ndcg20_delta": p6_d,
        "wall_ratio": wall_ratio,
        "param_ratio": param_ratio,
        "metrics": _strip_private_arrays(variant_metrics),
        "baseline_metrics": _strip_private_arrays(base_metrics),
        "gates": {
            "zero_leakage": gate1,
            "placebo_and_null": g3_cos_rep,
            "neural_health": variant_metrics["gate4_neural_health"],
            **(extra_gates or {}),
        },
        "extra_checks": extra_checks or {},
    }


def run_probe_a12(
    *,
    device: torch.device,
    steps: int,
    dry_run: bool,
    seed: int = 7,
    base_metrics: dict[str, Any] | None = None,
    train_shards: list[Path] | None = None,
    val_shards: list[Path] | None = None,
    array_pack: tuple[Path, Path] | None = None,
    batch_size: int | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """A12: Middle-Block Looped Conformer (T=2) + LoopCD looped inductive projector."""
    t0 = time.perf_counter()
    thr = PROMOTE_THRESHOLDS["A12_looped_conformer_loopcd"]
    cfg = make_nano_config(dry_run=dry_run, with_teacher_heads=True)
    n_samples = 12_000 if dry_run else cfg.chunk_samples

    if base_metrics is None:
        base_model = EigenRhythmEncoderV1(cfg)
        base_metrics = run_micro_ablation_steps(
            base_model, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples,
            batch_size=batch_size, train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
            downstream_data_dir=data_dir,
        )

    n_entry, n_core, n_exit = (1, 2, 1) if dry_run else (2, 3, 2)
    loop_model = MiddleBlockLoopedNanoEncoder(
        cfg, n_entry=n_entry, n_core=n_core, n_exit=n_exit, n_loops=2, lora_rank=8
    )
    loop_metrics = run_micro_ablation_steps(
        loop_model, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples,
        batch_size=batch_size, train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
        downstream_data_dir=data_dir,
    )
    mtt_ev, p6_ev = _eval_nano_downstream_mtt_p6(loop_metrics, base_metrics, data_dir, seed=seed + 21)

    comp = _evaluate_nano_variant_vs_baseline(
        probe_id="A12_looped_conformer_loopcd",
        variant_name="middle_block_looped_T2_plus_LoopCD",
        variant_metrics=loop_metrics,
        base_metrics=base_metrics,
        thresholds=thr,
        mtt_eval=mtt_ev,
        p6_eval=p6_ev,
        seed=seed + 21,
    )
    return {
        "probe_id": "A12_looped_conformer_loopcd",
        "category": "nano_ablation",
        "status": "completed",
        "verdict": comp["verdict"],
        "reason": (
            f"val_cos_delta={comp['val_cos_delta']:+.5f}, mtt_delta={comp['mtt_probe_auc_delta']}, "
            f"p6_delta={comp['p6_probe_ndcg20_delta']}, "
            f"wall_ratio={comp['wall_ratio']:.3f}x, param_ratio={comp['param_ratio']:.3f}x"
        ),
        "gates": comp["gates"],
        "metrics": comp["metrics"],
        "baseline_metrics": comp["baseline_metrics"],
        "deltas": {
            "val_cosine": comp["val_cos_delta"],
            "mtt_probe_auc": comp["mtt_probe_auc_delta"],
            "p6_probe_ndcg20": comp["p6_probe_ndcg20_delta"],
            "wall_ratio": comp["wall_ratio"],
            "param_ratio": comp["param_ratio"],
        },
        "thresholds": thr,
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "dry_run": dry_run,
    }


def run_probe_a15(
    *,
    device: torch.device,
    steps: int,
    dry_run: bool,
    seed: int = 7,
    base_metrics: dict[str, Any] | None = None,
    strict_mamba_kernel: bool = False,
    train_shards: list[Path] | None = None,
    val_shards: list[Path] | None = None,
    array_pack: tuple[Path, Path] | None = None,
    batch_size: int | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """A15: Block AttnRes / DIFF V2 attention / Mamba-3 (honest backend reporting + graceful skip)."""
    t0 = time.perf_counter()
    thr = PROMOTE_THRESHOLDS["A15_attnres_diffv2_mamba3"]
    cfg = make_nano_config(dry_run=dry_run, with_teacher_heads=True)
    n_samples = 12_000 if dry_run else cfg.chunk_samples

    if base_metrics is None:
        base_model = EigenRhythmEncoderV1(cfg)
        base_metrics = run_micro_ablation_steps(
            base_model, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples,
            batch_size=batch_size, train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
            downstream_data_dir=data_dir,
        )

    sub_results: dict[str, Any] = {}

    m_attnres = BlockAttnResNanoEncoder(cfg, block_size=2)
    r_attnres = run_micro_ablation_steps(
        m_attnres, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples,
        batch_size=batch_size, train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
        downstream_data_dir=data_dir,
    )
    mtt_ar, p6_ar = _eval_nano_downstream_mtt_p6(r_attnres, base_metrics, data_dir, seed=seed + 31)
    sub_results["block_attnres"] = _evaluate_nano_variant_vs_baseline(
        probe_id="A15_attnres_diffv2_mamba3",
        variant_name="block_attnres",
        variant_metrics=r_attnres,
        base_metrics=base_metrics,
        thresholds=thr,
        mtt_eval=mtt_ar,
        p6_eval=p6_ar,
        seed=seed + 31,
    )

    m_diffv2 = DiffV2NanoEncoder(cfg)
    r_diffv2 = run_micro_ablation_steps(
        m_diffv2, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples,
        batch_size=batch_size, train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
        downstream_data_dir=data_dir,
    )
    mtt_dv, p6_dv = _eval_nano_downstream_mtt_p6(r_diffv2, base_metrics, data_dir, seed=seed + 32)
    sub_results["diff_v2"] = _evaluate_nano_variant_vs_baseline(
        probe_id="A15_attnres_diffv2_mamba3",
        variant_name="diff_v2",
        variant_metrics=r_diffv2,
        base_metrics=base_metrics,
        thresholds=thr,
        mtt_eval=mtt_dv,
        p6_eval=p6_dv,
        seed=seed + 32,
    )

    mamba_cuda_ok = has_mamba_cuda_kernel()
    if strict_mamba_kernel and not mamba_cuda_ok:
        sub_results["mamba3"] = {
            "variant": "mamba3",
            "status": "skipped",
            "verdict": "skip",
            "reason": "mamba_ssm CUDA kernel not installed; gracefully skipped",
            "cuda_kernel_available": False,
            "uses_cuda_kernel": False,
        }
    else:
        m_mamba3 = Mamba3NanoEncoder(cfg, chunk_size=8 if dry_run else 16, use_cuda_kernel=mamba_cuda_ok)
        r_mamba3 = run_micro_ablation_steps(
            m_mamba3, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples,
            batch_size=batch_size, train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
            downstream_data_dir=data_dir,
        )
        mtt_m3, p6_m3 = _eval_nano_downstream_mtt_p6(r_mamba3, base_metrics, data_dir, seed=seed + 33)
        m3_eval = _evaluate_nano_variant_vs_baseline(
            probe_id="A15_attnres_diffv2_mamba3",
            variant_name="mamba3",
            variant_metrics=r_mamba3,
            base_metrics=base_metrics,
            thresholds=thr,
            mtt_eval=mtt_m3,
            p6_eval=p6_m3,
            seed=seed + 33,
        )
        m3_eval["cuda_kernel_available"] = mamba_cuda_ok
        m3_eval["uses_cuda_kernel"] = bool(m_mamba3.uses_cuda_kernel)
        m3_eval["backend"] = "cuda_kernel" if m_mamba3.uses_cuda_kernel else "pytorch_chunk_parallel_fallback"
        sub_results["mamba3"] = m3_eval

    promoted = [k for k, v in sub_results.items() if v.get("verdict") == "promote"]
    verdict = "promote" if promoted else "kill"

    return {
        "probe_id": "A15_attnres_diffv2_mamba3",
        "category": "nano_ablation",
        "status": "completed",
        "verdict": verdict,
        "promoted_variants": promoted,
        "reason": f"sub_verdicts={ {k: v['verdict'] for k, v in sub_results.items()} }",
        "gates": {
            "zero_leakage": sub_results["block_attnres"]["gates"]["zero_leakage"],
            "neural_health_block_attnres": sub_results["block_attnres"]["gates"]["neural_health"],
            "neural_health_diff_v2": sub_results["diff_v2"]["gates"]["neural_health"],
            "neural_health_mamba3": sub_results["mamba3"].get("gates", {}).get("neural_health"),
        },
        "sub_results": sub_results,
        "baseline_metrics": _strip_private_arrays(base_metrics),
        "thresholds": thr,
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "dry_run": dry_run,
    }


def run_probe_a43(
    *,
    device: torch.device,
    steps: int,
    dry_run: bool,
    seed: int = 7,
    base_metrics: dict[str, Any] | None = None,
    train_shards: list[Path] | None = None,
    val_shards: list[Path] | None = None,
    array_pack: tuple[Path, Path] | None = None,
    source_sample_rate: int = 32_000,
    batch_size: int | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """A43: 32 kHz stereo dual-res STFT vs 24 kHz baseline nano (+ full mid+energy mono-safety).

    In live mode (`dry_run=False`), explicitly skips if source audio is `<= 24 kHz`.
    """
    t0 = time.perf_counter()
    if not dry_run and int(source_sample_rate) < 32_000:
        raise ProbeSkippedError(
            f"A43 requires >=32 kHz stereo source audio; detected {source_sample_rate} Hz pack "
            "(24 kHz shards have zero 12-16 kHz content). Provide >=32 kHz raw audio."
        )

    thr = PROMOTE_THRESHOLDS["A43_32khz_dualres_stft"]
    cfg = make_nano_config(dry_run=dry_run, with_teacher_heads=True)
    n_samples_24k = 12_000 if dry_run else cfg.chunk_samples
    n_samples_32k = 16_000 if dry_run else 32_000 * 15

    if base_metrics is None:
        base_model = EigenRhythmEncoderV1(cfg)
        base_metrics = run_micro_ablation_steps(
            base_model, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples_24k,
            batch_size=batch_size, train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
            downstream_data_dir=data_dir,
        )

    m32 = Nano32kDualResEncoder(cfg)
    r32 = run_micro_ablation_steps(
        m32, m32.cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples_32k,
        batch_size=batch_size, train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
        downstream_data_dir=data_dir,
    )

    m32.eval()
    with torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(seed + 43)
        st_wav = torch.randn((2, 2, n_samples_32k), generator=g).to(device) * 0.2
        mono_wav = (0.5 * (st_wav[:, 0:1, :] + st_wav[:, 1:2, :])).expand(-1, 2, -1)
        f_st, _ = m32.frontend(st_wav)
        f_mo, _ = m32.frontend(mono_wav)
        n_mid = m32.frontend.n_mono_safe_mid_channels
        mono_mid_cos = float(
            F.cosine_similarity(f_st[:, :n_mid, :].flatten(1), f_mo[:, :n_mid, :].flatten(1), dim=-1).mean().item()
        )
        mono_spatial_max = float(f_mo[:, n_mid:, :].abs().max().item())

    mono_safe_ok = mono_mid_cos >= thr["min_mono_mid_cos"] and mono_spatial_max == 0.0
    mtt_43, p6_43 = _eval_nano_downstream_mtt_p6(r32, base_metrics, data_dir, seed=seed + 43)
    comp = _evaluate_nano_variant_vs_baseline(
        probe_id="A43_32khz_dualres_stft",
        variant_name="32khz_dualres_stereo_stft",
        variant_metrics=r32,
        base_metrics=base_metrics,
        thresholds=thr,
        mtt_eval=mtt_43,
        p6_eval=p6_43,
        extra_checks={"mono_safe_mid_and_energy": mono_safe_ok},
        seed=seed + 43,
    )
    return {
        "probe_id": "A43_32khz_dualres_stft",
        "category": "nano_ablation",
        "status": "completed",
        "verdict": comp["verdict"],
        "reason": (
            f"val_cos_delta={comp['val_cos_delta']:+.5f}, mtt_delta={comp['mtt_probe_auc_delta']}, "
            f"p6_delta={comp['p6_probe_ndcg20_delta']}, wall_ratio={comp['wall_ratio']:.3f}x, "
            f"mono_mid_and_energy_cos={mono_mid_cos:.6f}, mono_spatial_max={mono_spatial_max:.2e}"
        ),
        "gates": comp["gates"],
        "metrics": {
            **comp["metrics"],
            "source_sample_rate": int(source_sample_rate),
            "mono_mid_and_energy_cos": round(mono_mid_cos, 6),
            "mono_spatial_max": mono_spatial_max,
        },
        "baseline_metrics": comp["baseline_metrics"],
        "deltas": {
            "val_cosine": comp["val_cos_delta"],
            "mtt_probe_auc": comp["mtt_probe_auc_delta"],
            "p6_probe_ndcg20": comp["p6_probe_ndcg20_delta"],
            "wall_ratio": comp["wall_ratio"],
        },
        "thresholds": thr,
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "dry_run": dry_run,
    }


def run_probe_a47(
    *,
    device: torch.device,
    steps: int,
    dry_run: bool,
    seed: int = 7,
    train_shards: list[Path] | None = None,
    val_shards: list[Path] | None = None,
    array_pack: tuple[Path, Path] | None = None,
    batch_size: int | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """A47: 5x12s multi-crop + factorized AggNet vs dedicated `1x30s` single-crop baseline nano.

    Concatenates real 2x15s chunks into 30.0s audio (ZERO silence padding!) and runs
    the `z_core` preview-vs-full leakage gate on up to 128 real held-out validation crops.
    """
    t0 = time.perf_counter()
    thr = PROMOTE_THRESHOLDS["A47_5x12s_aggnet"]
    cfg = make_nano_config(dry_run=dry_run, with_teacher_heads=True)
    n_samples_1x30 = 18_000 if dry_run else 24_000 * 30
    n_samples_5x12 = 6_000 if dry_run else 24_000 * 12
    # Identical safe batch size for 1x30s and 5x12s so wall_ratio is apples-to-apples and VRAM-safe
    a47_bs = batch_size if (dry_run or batch_size is None) else min(int(batch_size), 16)

    base_1x30_model = EigenRhythmEncoderV1(cfg)
    base_1x30_metrics = run_micro_ablation_steps(
        base_1x30_model, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples_1x30,
        n_crops=1, batch_size=a47_bs, train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
        concat_chunks=True, downstream_data_dir=data_dir,
    )

    m_agg = NanoMultiCropAggNet(cfg, arc_dim=32)
    r_agg = run_micro_ablation_steps(
        m_agg, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples_5x12,
        n_crops=5, include_preview_s1_step=True, batch_size=a47_bs,
        train_shards=train_shards, val_shards=val_shards, array_pack=array_pack,
        concat_chunks=True, downstream_data_dir=data_dir,
    )

    # Preview-vs-full domain-leakage test on `z_core` using up to 128 REAL held-out crops in live mode!
    m_agg.eval()
    with torch.no_grad():
        val_crops = r_agg.get("_val_audio_crops")
        if val_crops is not None and int(val_crops.shape[0]) >= 8:
            x_full = val_crops[:128]
        elif dry_run:
            g = torch.Generator(device="cpu").manual_seed(seed + 47)
            x_full = torch.randn((12, 5, 2, n_samples_5x12), generator=g) * 0.2
        else:
            raise RuntimeError("[A47] Missing real held-out validation crops for live `z_core` domain-leakage check.")

        n_dom = int(x_full.shape[0])
        full_span_s = 30.0
        prev_span_s = float(n_samples_5x12) / float(max(cfg.sample_rate, 1)) if not dry_run else 12.0
        zf_list: list[np.ndarray] = []
        zp_list: list[np.ndarray] = []
        for i in range(0, n_dom, 16):
            xb = x_full[i : i + 16].to(device)
            b_n = int(xb.shape[0])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                zf = m_agg(xb, cov_span_s=torch.full((b_n, 1), full_span_s, device=device))["z_core"]
                zp = m_agg(xb[:, :1], cov_span_s=torch.full((b_n, 1), prev_span_s, device=device))["z_core"]
            zf_list.append(zf.float().cpu().numpy())
            zp_list.append(zp.float().cpu().numpy())
        z_full = np.concatenate(zf_list, axis=0)
        z_prev = np.concatenate(zp_list, axis=0)
        X_dom = np.vstack([z_full, z_prev])
        y_dom = np.array([1.0] * n_dom + [0.0] * n_dom, dtype=np.float32)[:, None]
        n_tr_each = max(2, int(0.65 * n_dom))
        dom_tr = np.zeros(2 * n_dom, dtype=bool)
        dom_tr[:n_tr_each] = True
        dom_tr[n_dom : n_dom + n_tr_each] = True
        W_dom = fit_train_only_ridge_probe(X_dom[dom_tr], y_dom[dom_tr], alpha=10.0)
        domain_leak_auc = fast_macro_roc_auc(X_dom[~dom_tr] @ W_dom, y_dom[~dom_tr])

    mtt_47, p6_47 = _eval_nano_downstream_mtt_p6(r_agg, base_1x30_metrics, data_dir, seed=seed + 47)
    comp = _evaluate_nano_variant_vs_baseline(
        probe_id="A47_5x12s_aggnet",
        variant_name="5x12s_multicrop_aggnet_vs_1x30s",
        variant_metrics=r_agg,
        base_metrics=base_1x30_metrics,
        thresholds=thr,
        mtt_eval=mtt_47,
        p6_eval=p6_47,
        extra_checks={"z_core_domain_leak_ok": domain_leak_auc <= thr["max_domain_leak_auc"]},
        seed=seed + 47,
    )
    return {
        "probe_id": "A47_5x12s_aggnet",
        "category": "nano_ablation",
        "status": "completed",
        "verdict": comp["verdict"],
        "reason": (
            f"val_cos_delta={comp['val_cos_delta']:+.5f}, mtt_delta={comp['mtt_probe_auc_delta']}, "
            f"p6_delta={comp['p6_probe_ndcg20_delta']}, wall_ratio={comp['wall_ratio']:.3f}x, "
            f"z_core_domain_leak_auc={domain_leak_auc:.4f} (n={n_dom}, span {prev_span_s:.1f}s vs {full_span_s:.1f}s)"
        ),
        "gates": comp["gates"],
        "metrics": {**comp["metrics"], "z_core_domain_leak_auc": round(domain_leak_auc, 5), "z_core_domain_n_tracks": n_dom},
        "baseline_metrics": comp["baseline_metrics"],
        "deltas": {
            "val_cosine": comp["val_cos_delta"],
            "mtt_probe_auc": comp["mtt_probe_auc_delta"],
            "p6_probe_ndcg20": comp["p6_probe_ndcg20_delta"],
            "wall_ratio": comp["wall_ratio"],
        },
        "thresholds": thr,
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "dry_run": dry_run,
    }


# ---------------------------------------------------------------------------
# 7. Suite Orchestrator with Per-Probe Isolation, Atomic Save & HF Push
# ---------------------------------------------------------------------------


@dataclass
class WorkerConfig:
    out_dir: Path
    probes: tuple[str, ...] = PROBE_ORDER
    steps: int = 2000
    batch_size: int = 24
    seed: int = 7
    dry_run: bool = False
    data_dir: Path | None = None
    run_id: str = "wave2b_default"
    push_hf: bool = False
    hf_repo: str = HF_CACHE_REPO
    hf_prefix: str = HF_WAVE2B_PREFIX
    resume: bool = True
    strict_mamba_kernel: bool = False


def reconcile_probe_verdict_with_hard_gates(probe_res: dict[str, Any]) -> dict[str, Any]:
    """Ensure a serialized probe dict never keeps `verdict == 'promote'` if a top-level hard gate failed."""
    out = dict(probe_res)
    gates = out.get("gates")
    if isinstance(gates, dict) and out.get("verdict") == "promote":
        failed_gates = [
            gk for gk in ("zero_leakage", "placebo_and_null", "neural_health")
            if isinstance(gates.get(gk), dict) and gates[gk].get("passed") is False
        ]
        if failed_gates:
            out["raw_historical_verdict"] = out["verdict"]
            out["verdict"] = "kill"
            out["verdict_correction_note"] = (
                f"Corrected under strict hard-gate precedence (failed: {', '.join(failed_gates)}); "
                "raw per-probe JSON preserved as historical Colab output."
            )
    return out


def build_wave2b_summary(
    out_dir: Path,
    *,
    run_id: str,
    device_type: str,
    dry_run: bool,
    steps: int,
    seed: int,
    wall_seconds: float,
    current_results: dict[str, Any],
    merge_existing: bool = True,
) -> dict[str, Any]:
    """Build canonical `wave2b_summary.json`, merging existing `probe_*.json` from earlier subset runs."""
    merged: dict[str, Any] = {}
    if merge_existing and out_dir.is_dir():
        for pid in PROBE_ORDER:
            if pid in current_results:
                continue
            p_path = out_dir / f"probe_{pid}.json"
            if not p_path.is_file():
                continue
            try:
                loaded = json.loads(p_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (
                isinstance(loaded, dict)
                and loaded.get("probe_id") == pid
                and bool(loaded.get("dry_run", False)) == bool(dry_run)
            ):
                merged[pid] = reconcile_probe_verdict_with_hard_gates(loaded)

    for pid, res in current_results.items():
        merged[pid] = reconcile_probe_verdict_with_hard_gates(res)

    ordered_pids = [pid for pid in PROBE_ORDER if pid in merged]
    for pid in sorted(merged):
        if pid not in ordered_pids:
            ordered_pids.append(pid)

    ordered_probes = {pid: merged[pid] for pid in ordered_pids}
    return {
        "run_id": run_id,
        "device": device_type,
        "dry_run": bool(dry_run),
        "steps": int(steps),
        "seed": int(seed),
        "wall_seconds": round(float(wall_seconds), 4),
        "statuses": {pid: ordered_probes[pid]["status"] for pid in ordered_pids},
        "verdicts": {pid: ordered_probes[pid]["verdict"] for pid in ordered_pids},
        "probes": ordered_probes,
    }


def run_wave2b_suite(
    wcfg: WorkerConfig,
    *,
    hf_push_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute requested Wave 2B probes with per-probe error/OOM isolation, atomic save, & HF push."""
    out_dir = Path(wcfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu") if wcfg.dry_run else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eff_steps = 2 if wcfg.dry_run else int(wcfg.steps)
    eff_bs = 2 if wcfg.dry_run else int(wcfg.batch_size)
    push_cb = hf_push_fn or default_hf_push_file

    t_suite = time.perf_counter()
    results: dict[str, Any] = {}
    base_15s_cache: dict[str, Any] | None = None
    live_data_cache: tuple[list[Path] | None, list[Path] | None, tuple[Path, Path] | None, int] | None = None

    def _get_live_distill_data() -> tuple[list[Path] | None, list[Path] | None, tuple[Path, Path] | None, int]:
        nonlocal live_data_cache
        if wcfg.dry_run:
            return None, None, None, 32_000
        if live_data_cache is None:
            dd = _require_live_data_dir(wcfg.data_dir, probe_id="nano_ablation")
            arr_pack = discover_phase7_v12_array_pack(dd)
            if arr_pack is not None:
                pdir, adir, sr = arr_pack
                live_data_cache = (None, None, (pdir, adir), sr)
            else:
                tr_sh, va_sh, sr = discover_real_distill_shards(dd)
                live_data_cache = (tr_sh, va_sh, None, sr)
        return live_data_cache

    def _get_base_15s_metrics() -> dict[str, Any]:
        nonlocal base_15s_cache
        if base_15s_cache is None:
            cfg = make_nano_config(dry_run=wcfg.dry_run, with_teacher_heads=True)
            n_samp = 12_000 if wcfg.dry_run else cfg.chunk_samples
            tr_sh, va_sh, arr_pk, _ = _get_live_distill_data()
            base_model = EigenRhythmEncoderV1(cfg)
            base_15s_cache = run_micro_ablation_steps(
                base_model, cfg, steps=eff_steps, device=device, dry_run=wcfg.dry_run,
                seed=wcfg.seed, n_samples=n_samp, batch_size=eff_bs,
                train_shards=tr_sh, val_shards=va_sh, array_pack=arr_pk,
                downstream_data_dir=wcfg.data_dir,
            )
        return base_15s_cache

    for pid in wcfg.probes:
        if pid not in PROBE_ORDER:
            raise ValueError(f"Unknown Wave 2B probe_id {pid!r}; expected one of {PROBE_ORDER}")
        out_path = out_dir / f"probe_{pid}.json"
        if wcfg.resume and not wcfg.dry_run and out_path.exists():
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if cached.get("status") in ("completed", "skipped"):
                print(f"[wave2b] resume-skip {pid} (verdict={cached.get('verdict')})", flush=True)
                results[pid] = cached
                continue

        print(f"[wave2b] starting probe {pid} (device={device.type}, steps={eff_steps}, bs={eff_bs}, dry_run={wcfg.dry_run})", flush=True)
        t_p = time.perf_counter()
        try:
            if pid == "A07_mert_v2_clap2_ep_alf":
                res = run_probe_a07(device=device, data_dir=wcfg.data_dir, dry_run=wcfg.dry_run, seed=wcfg.seed)
            elif pid == "A31_A46_sep_vocal_teachers":
                res = run_probe_a31_a46(device=device, data_dir=wcfg.data_dir, dry_run=wcfg.dry_run, seed=wcfg.seed)
            elif pid == "A12_looped_conformer_loopcd":
                tr_sh, va_sh, arr_pk, _ = _get_live_distill_data()
                res = run_probe_a12(
                    device=device, steps=eff_steps, dry_run=wcfg.dry_run, seed=wcfg.seed,
                    base_metrics=_get_base_15s_metrics(), train_shards=tr_sh, val_shards=va_sh,
                    array_pack=arr_pk, batch_size=eff_bs, data_dir=wcfg.data_dir,
                )
            elif pid == "A15_attnres_diffv2_mamba3":
                tr_sh, va_sh, arr_pk, _ = _get_live_distill_data()
                res = run_probe_a15(
                    device=device, steps=eff_steps, dry_run=wcfg.dry_run, seed=wcfg.seed,
                    base_metrics=_get_base_15s_metrics(), strict_mamba_kernel=wcfg.strict_mamba_kernel,
                    train_shards=tr_sh, val_shards=va_sh, array_pack=arr_pk, batch_size=eff_bs,
                    data_dir=wcfg.data_dir,
                )
            elif pid == "A43_32khz_dualres_stft":
                a43_pack = None if wcfg.dry_run else (discover_a43_stereo44k_pack(Path(wcfg.data_dir)) if wcfg.data_dir else None)
                if a43_pack is not None:
                    # Dedicated apples-to-apples 24 kHz vs 32 kHz on real 44.1 kHz STEREO pack!
                    pdir43, adir43, sr43 = a43_pack
                    res = run_probe_a43(
                        device=device, steps=eff_steps, dry_run=wcfg.dry_run, seed=wcfg.seed,
                        base_metrics=None, array_pack=(pdir43, adir43),
                        source_sample_rate=sr43, batch_size=eff_bs, data_dir=wcfg.data_dir,
                    )
                else:
                    tr_sh, va_sh, arr_pk, src_sr = _get_live_distill_data()
                    res = run_probe_a43(
                        device=device, steps=eff_steps, dry_run=wcfg.dry_run, seed=wcfg.seed,
                        base_metrics=_get_base_15s_metrics(), train_shards=tr_sh, val_shards=va_sh,
                        array_pack=arr_pk, source_sample_rate=src_sr, batch_size=eff_bs, data_dir=wcfg.data_dir,
                    )
            elif pid == "A47_5x12s_aggnet":
                tr_sh, va_sh, arr_pk, _ = _get_live_distill_data()
                res = run_probe_a47(
                    device=device, steps=eff_steps, dry_run=wcfg.dry_run, seed=wcfg.seed,
                    train_shards=tr_sh, val_shards=va_sh, array_pack=arr_pk, batch_size=eff_bs,
                    data_dir=wcfg.data_dir,
                )
            else:
                raise ValueError(f"Unhandled probe {pid!r}")
        except ProbeSkippedError as exc:
            res = {
                "probe_id": pid,
                "status": "skipped",
                "verdict": "skip",
                "reason": str(exc),
                "wall_seconds": round(time.perf_counter() - t_p, 4),
                "dry_run": wcfg.dry_run,
            }
        except HardGateViolation as exc:
            res = {
                "probe_id": pid,
                "status": "completed",
                "verdict": "kill",
                "reason": f"HardGateViolation: {exc}",
                "gate_violation": str(exc),
                "wall_seconds": round(time.perf_counter() - t_p, 4),
                "dry_run": wcfg.dry_run,
            }
        except Exception as exc:
            res = {
                "probe_id": pid,
                "status": "error",
                "verdict": "kill",
                "reason": f"{type(exc).__name__}: {exc}",
                "error": f"{type(exc).__name__}: {exc}",
                "wall_seconds": round(time.perf_counter() - t_p, 4),
                "dry_run": wcfg.dry_run,
            }
        finally:
            _clear_cuda_cache()

        res["hf_pushed"] = False
        res["hf_remote_path"] = None
        _atomic_write_json(out_path, res)

        if wcfg.push_hf and not wcfg.dry_run:
            try:
                push_info = push_cb(
                    out_path,
                    probe_id=pid,
                    run_id=wcfg.run_id,
                    repo_id=wcfg.hf_repo,
                    prefix=wcfg.hf_prefix,
                )
                res["hf_pushed"] = bool(push_info.get("pushed", True))
                res["hf_remote_path"] = push_info.get("remote_path")
                _atomic_write_json(out_path, res)
            except Exception as exc:
                print(f"[wave2b] WARN incremental HF push failed for {pid}: {exc}", flush=True)

        results[pid] = res
        print(
            f"[wave2b] finished {pid}: status={res['status']} verdict={res['verdict']} "
            f"wall={res['wall_seconds']}s hf_pushed={res['hf_pushed']}",
            flush=True,
        )

    summary = build_wave2b_summary(
        out_dir,
        run_id=wcfg.run_id,
        device_type=device.type,
        dry_run=wcfg.dry_run,
        steps=eff_steps,
        seed=wcfg.seed,
        wall_seconds=time.perf_counter() - t_suite,
        current_results=results,
        merge_existing=True,
    )
    summary_path = out_dir / "wave2b_summary.json"
    _atomic_write_json(summary_path, summary)
    if wcfg.push_hf and not wcfg.dry_run:
        try:
            push_cb(
                summary_path,
                probe_id="summary",
                run_id=wcfg.run_id,
                repo_id=wcfg.hf_repo,
                prefix=wcfg.hf_prefix,
            )
        except Exception as exc:
            print(f"[wave2b] WARN summary HF push failed: {exc}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 8 Wave 2B Colab Remote Probe Worker (#573)")
    ap.add_argument("--out-dir", type=Path, default=Path("data/wave2b_probes"))
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--probes", default=",".join(PROBE_ORDER), help="Comma-separated subset of probe IDs")
    ap.add_argument("--steps", type=int, default=2000, help="Training steps for nano micro-ablations (2 in --dry-run)")
    ap.add_argument("--batch-size", type=int, default=24, help="Live CUDA batch size for nano ablations (2 in --dry-run)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--run-id", default="wave2b_run")
    ap.add_argument("--dry-run", action="store_true", help="Run fast synthetic 2-step CPU smoke of all probes (<15s)")
    ap.add_argument("--push-hf", action="store_true", help="Push each completed probe to hisamiii/eigenrhythm-cache")
    ap.add_argument("--hf-repo", default=HF_CACHE_REPO)
    ap.add_argument("--hf-prefix", default=HF_WAVE2B_PREFIX)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--strict-mamba-kernel", action="store_true")
    ap.add_argument("--status-file", type=Path, default=None, help="Atomic status file written on exit (OK / FAILED)")
    args = ap.parse_args(argv)

    probes = tuple(p.strip() for p in args.probes.split(",") if p.strip())
    wcfg = WorkerConfig(
        out_dir=args.out_dir,
        probes=probes,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        dry_run=bool(args.dry_run),
        data_dir=args.data_dir,
        run_id=args.run_id,
        push_hf=bool(args.push_hf),
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        resume=not args.no_resume,
        strict_mamba_kernel=bool(args.strict_mamba_kernel),
    )

    def _write_status_atomic(msg: str) -> None:
        if args.status_file is None:
            return
        args.status_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.status_file.with_name(".tmp_" + args.status_file.name)
        tmp.write_text(msg.rstrip() + "\n", encoding="utf-8")
        os.replace(tmp, args.status_file)

    try:
        summary = run_wave2b_suite(wcfg)
        _write_status_atomic("OK")
        print(f"[wave2b] SUITE DONE wall={summary['wall_seconds']}s verdicts={summary['verdicts']}", flush=True)
        return 0
    except Exception as exc:
        _write_status_atomic(f"FAILED: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
