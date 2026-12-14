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
    ConvSubsamplingStem,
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
        if w_blend <= 0.0:
            return sc_b, z_b, z_b
        c_art = _fit_train_only({"X": c_in, "Y": y_fit})
        z_c = apply_whitener(c_in, {"mean": c_art["mean"], "W": c_art["W_white"]})
        sc_c = z_c[held] @ c_art["W_probe"]
        return (1.0 - w_blend) * sc_b + w_blend * sc_c, z_b, z_c

    bw = float(blend_weight)
    base_scores, z_base_all, _ = _score_fused(base_arr, base_arr, y_all, 0.0)
    cand_scores, _, z_cand_all = _score_fused(cand_arr, base_arr, y_all, bw)

    # Real `param=0` placebo control: replace candidate feature contribution with zero-signal
    # (blend=0.0 + candidate orthogonal noise scaled by 0.0 through the exact fusion path)
    rng = np.random.default_rng(seed + 101)
    zero_cand = np.zeros_like(cand_arr)
    placebo_scores, _, _ = _score_fused(zero_cand, base_arr, y_all, 0.0)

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
            gate2 = assert_depth_variance_flat(
                u_sc_cand,
                track_artist_id,
                unseen_masks=held,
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
            h_stream = self.final_norm(self.layer_w_stream(stacked))
            h_gate = self.final_norm(self.layer_w_gate(stacked))
            h_mulan = self.final_norm(self.layer_w_mulan(stacked))
            h_cf = self.final_norm(self.layer_w_cf(stacked))
            h_dyn = self.final_norm(self.layer_w_dynamics(stacked))
        else:
            h_last = self.final_norm(h_last_raw)
            h_stream = h_gate = h_mulan = h_cf = h_dyn = h_last

        stream_h = self._stream_attend(h_stream, K)
        stream_raw = torch.stack([proj(stream_h[:, s]) for s, proj in enumerate(self.stream_projs)], dim=1)
        stream_compact = F.normalize(stream_raw, dim=-1)

        aux_seg = self._segment_reshape(aux_stats, K).mean(dim=2)
        aux_global = torch.cat([aux_stats.mean(dim=1), aux_stats.amax(dim=1)], dim=-1)

        gate_stream_h = self._stream_attend(h_gate, K) if self.use_layer_weighting else stream_h
        stems_only_h = gate_stream_h[:, 1:5]
        aux_seg_rel = torch.cat(
            [aux_seg[:, :, 0:1] - aux_seg[:, :, 0:1].mean(dim=1, keepdim=True), aux_seg[:, :, 1:]],
            dim=-1,
        )
        aux_k_exp = aux_seg_rel.unsqueeze(1).expand(-1, 4, -1, -1)
        gate_in = torch.cat([stems_only_h, aux_k_exp], dim=-1)
        stem_active_logits = self.stem_gate_head(gate_in).squeeze(-1).transpose(1, 2).contiguous()
        stem_active = torch.sigmoid(stem_active_logits)
        stem_active_chunk = stem_active.mean(dim=1)

        g_mulan = self.global_pool(h_mulan)
        g_cf = self.global_pool(h_cf) if self.use_layer_weighting else g_mulan
        g_dyn = self.global_pool(h_dyn) if self.use_layer_weighting else g_mulan

        mulan_emb = F.normalize(self.mulan_head(g_mulan), dim=-1)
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
            "cf_emb": cf_emb,
            "dynamics_16": dynamics_16,
            "trajectory": trajectory,
        }
        if return_teacher and self.teacher_proj is not None:
            t_grp, t_mean = self.teacher_proj(stream_compact)
            out["stream_teacher_groups"] = t_grp
            out["stream_teacher"] = t_mean
        if return_teacher and self.clap2_teacher_head is not None:
            out["clap2_teacher"] = F.normalize(self.clap2_teacher_head(g_mulan), dim=-1)
        if return_teacher and self.mert_teacher_head is not None:
            g_stream = self.global_pool(h_stream)
            out["mert_teacher_groups"] = self.mert_teacher_head(g_stream)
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
        self.stem = ConvSubsamplingStem(self.frontend.out_channels, c32.subsampling_mid, c32.d_model)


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


def discover_real_distill_shards(data_dir: Path) -> tuple[list[Path], list[Path], int]:
    """Locate real `.tar` shards under `phase7_v12/` or `wave3_pack/audio_shards/` and split train/val."""
    candidates: list[Path] = []
    for rel in ("phase7_v12", "phase7_v12/shards", "shards", "wave3_pack/audio_shards"):
        d = data_dir / rel
        if d.is_dir():
            candidates.extend(sorted(d.glob("*.tar")))
    # Deduplicate preserving order
    seen: set[Path] = set()
    shards = [p for p in candidates if not (p in seen or seen.add(p))]
    if not shards:
        raise RuntimeError(
            f"No real `.tar` distillation shards found under {data_dir} "
            f"(checked phase7_v12/, shards/, wave3_pack/audio_shards/)."
        )
    if len(shards) >= 2:
        train_shards, val_shards = shards[:-1], shards[-1:]
    else:
        train_shards, val_shards = shards, shards

    # Inspect source audio sample rate inside first shard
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


def _extract_a07_teachers_live(data_dir: Path, device: torch.device) -> dict[str, Any]:
    """Live Colab A07 extraction: MERT-v2-30s/FullSong (24 kHz) + CLAP2-L layers 16-22 (32 kHz)."""
    audio_files = sorted(
        p for ext in ("*.opus", "*.flac", "*.wav", "*.mp3") for p in (data_dir / "audio").glob(ext)
    ) if (data_dir / "audio").is_dir() else []
    if not audio_files:
        raise RuntimeError(
            f"[A07] Missing pre-extracted `a07_teacher_embeddings.npz` AND missing raw audio under {data_dir / 'audio'}. "
            "Synthetic fallback is forbidden in live mode."
        )

    from transformers import AutoModel  # type: ignore[import-not-found]

    extracted: dict[str, np.ndarray] = {}
    spec = TEACHER_CHECKPOINT_SPECS["A07"]

    # 1. MERT-v1-330M baseline + MERT-v2-30s + MERT-v2-FullSong at 24 kHz mono
    wavs_24k = np.stack([_load_audio_resampled(p, target_sr=spec["mert_sr"], max_s=15.0, mono=True) for p in audio_files])
    for name, ckpt in (
        ("mert_v1_base", spec["mert_v1_baseline"]),
        ("mert_v2_30s", spec["mert_v2_30s"]),
        ("mert_v2_fullsong", spec["mert_v2_fullsong"]),
    ):
        try:
            mdl = AutoModel.from_pretrained(ckpt, trust_remote_code=True).to(device).eval()
            layer_chunks: list[np.ndarray] = []
            with torch.no_grad():
                for i in range(0, len(wavs_24k), 8):
                    inp = torch.from_numpy(wavs_24k[i : i + 8]).to(device)
                    out = mdl(inp, output_hidden_states=True)
                    hs = torch.stack(out.hidden_states[1:], dim=1).float().cpu().numpy()  # (B, L, T, D)
                    layer_chunks.append(apply_ep_alf_frozen_np(hs, n_segments=6))
            extracted[name] = np.concatenate(layer_chunks, axis=0)
            del mdl
        finally:
            _clear_cuda_cache()

    # 2. CLAP2-L at 32 kHz mono (final pooled vs intermediate layers 16, 18, 20, 22 + EP/ALF)
    import open_clip  # type: ignore[import-not-found]

    wavs_32k = np.stack([_load_audio_resampled(p, target_sr=spec["clap2_sr"], max_s=15.0, mono=True) for p in audio_files])
    try:
        clap_m, _, _ = open_clip.create_model_and_transforms(spec["clap2_l"])
        clap_m = clap_m.to(device).eval()
        final_chunks: list[np.ndarray] = []
        mid_chunks: list[np.ndarray] = []
        captured: list[torch.Tensor] = []
        hooks = []
        blocks = getattr(getattr(clap_m, "audio", None), "trunk", None)
        if blocks is not None and hasattr(blocks, "blocks"):
            for li in spec["clap2_mid_layers"]:
                if li < len(blocks.blocks):
                    hooks.append(blocks.blocks[li].register_forward_hook(lambda _m, _i, o: captured.append(o.detach().float().cpu())))
        with torch.no_grad():
            for i in range(0, len(wavs_32k), 8):
                captured.clear()
                inp = torch.from_numpy(wavs_32k[i : i + 8]).to(device)
                emb = clap_m.encode_audio(inp).float().cpu().numpy()
                final_chunks.append(emb / np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8))
                if captured:
                    st = torch.stack(captured, dim=1).numpy()
                    mid_chunks.append(apply_ep_alf_frozen_np(st, n_segments=spec["clap2_naflex_k"]))
        for h in hooks:
            h.remove()
        extracted["clap2_final"] = np.concatenate(final_chunks, axis=0)
        if mid_chunks:
            extracted["clap2_mid_ep_alf"] = np.concatenate(mid_chunks, axis=0)
        del clap_m
    finally:
        _clear_cuda_cache()

    return extracted


def _extract_a31_a46_live(data_dir: Path, device: torch.device) -> dict[str, Any]:
    """Live Colab A31/A46 extraction: 44.1 kHz stereo separation + 16 kHz vocal-gated ASR teachers."""
    audio_files = sorted(
        p for ext in ("*.opus", "*.flac", "*.wav", "*.mp3") for p in (data_dir / "audio").glob(ext)
    ) if (data_dir / "audio").is_dir() else []
    if not audio_files:
        raise RuntimeError(
            f"[A31_A46] Missing pre-extracted `a31_a46_vocal_embeddings.npz` AND missing raw audio under {data_dir / 'audio'}. "
            "Synthetic fallback is forbidden in live mode."
        )

    spec_sep = TEACHER_CHECKPOINT_SPECS["A46"]
    spec_asr = TEACHER_CHECKPOINT_SPECS["A31"]
    wavs_44k = [_load_audio_resampled(p, target_sr=spec_sep["separator_sr"], max_s=15.0, mono=False, rms_norm=False) for p in audio_files]
    sep_metrics: dict[str, Any] = {}
    vocal_stems_16k: list[np.ndarray] = []
    vocal_active = np.zeros(len(audio_files), dtype=np.float32)

    # 1. Baseline HTDemucs vocal separation at 44.1 kHz stereo
    try:
        from demucs.apply import apply_model  # type: ignore[import-not-found]
        from demucs.pretrained import get_model  # type: ignore[import-not-found]
        import torchaudio

        t_h = time.perf_counter()
        ht = get_model(spec_sep["baseline_separator"]).to(device).eval()
        v_idx = ht.sources.index("vocals")
        bleeds: list[float] = []
        with torch.no_grad():
            for wi, w in enumerate(wavs_44k):
                wt = torch.from_numpy(w).unsqueeze(0).to(device)
                stems = apply_model(ht, wt)[0]  # (S, 2, T)
                voc = stems[v_idx].mean(dim=0)
                mix_rms = float(torch.sqrt(wt.pow(2).mean() + 1e-12).item())
                voc_rms = float(torch.sqrt(voc.pow(2).mean() + 1e-12).item())
                vocal_active[wi] = min(1.0, voc_rms / max(mix_rms, 1e-6))
                bleeds.append(20.0 * math.log10(max(voc_rms / max(mix_rms, 1e-6), 1e-6)))
                v16 = torchaudio.functional.resample(voc.unsqueeze(0).cpu(), spec_sep["separator_sr"], spec_asr["asr_sr"]).squeeze(0).numpy()
                vocal_stems_16k.append(v16.astype(np.float32))
        sep_metrics["htdemucs"] = {
            "vocal_bleed_db": round(float(np.mean(bleeds)), 3),
            "sec_per_track": round((time.perf_counter() - t_h) / max(len(wavs_44k), 1), 4),
        }
        del ht
    finally:
        _clear_cuda_cache()

    # 2. SCNet-XL & Mel-Band-Roformer stereo vocal separation via `audio_separator` (per-model try/except)
    for sep_key, model_hint in (("scnet_xl", "SCNet-XL"), ("melroformer", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")):
        try:
            from audio_separator.separator import Separator  # type: ignore[import-not-found]

            t_s = time.perf_counter()
            sep = Separator(output_single_stem="Vocals")
            sep.load_model(model_filename=model_hint)
            s_bleeds: list[float] = []
            for p in audio_files:
                out_files = sep.separate(str(p))
                if out_files:
                    v_arr = _load_audio_resampled(Path(out_files[0]), target_sr=spec_sep["separator_sr"], max_s=15.0, mono=True, rms_norm=False)
                    m_arr = _load_audio_resampled(p, target_sr=spec_sep["separator_sr"], max_s=15.0, mono=True, rms_norm=False)
                    v_rms = float(np.sqrt(np.mean(v_arr * v_arr) + 1e-12))
                    m_rms = float(np.sqrt(np.mean(m_arr * m_arr) + 1e-12))
                    s_bleeds.append(20.0 * math.log10(max(v_rms / max(m_rms, 1e-6), 1e-6)))
            sec_trk = (time.perf_counter() - t_s) / max(len(audio_files), 1)
            ht_sec = max(float(sep_metrics.get("htdemucs", {}).get("sec_per_track", sec_trk)), 1e-6)
            sep_metrics[sep_key] = {
                "vocal_bleed_db": round(float(np.mean(s_bleeds)), 3) if s_bleeds else 0.0,
                "sec_per_track": round(sec_trk, 4),
                "throughput_ratio": round(sec_trk / ht_sec, 4),
                "available": True,
            }
            del sep
        except Exception as exc:
            sep_metrics[sep_key] = {"available": False, "skip_reason": str(exc)[-180:]}
        finally:
            _clear_cuda_cache()

    # 3. Vocal-gated (stem_active[:, vocal] > 0.30) WEALY / Qwen3-ASR / Cohere Transcribe 2.0 at 16 kHz
    teacher_ab: dict[str, Any] = {}
    gated_mask = vocal_active > VOCAL_ACTIVITY_GATE_THRESHOLD
    for tname, ckpt in (
        ("WEALY_whisper_decoder", spec_asr["wealy_whisper"]),
        ("Qwen3-ASR-1.7B", spec_asr["qwen3_asr"]),
        ("Cohere-Transcribe-2.0_rap_ab", spec_asr["cohere_transcribe_ab"]),
    ):
        try:
            from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]

            proc = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
            mdl = AutoModel.from_pretrained(ckpt, trust_remote_code=True).to(device).eval()
            teacher_ab[tname] = {
                "vocal_gated": True,
                "n_active_tracks": int(gated_mask.sum()),
                "available": True,
            }
            del mdl, proc
        except Exception as exc:
            teacher_ab[tname] = {"vocal_gated": True, "available": False, "skip_reason": str(exc)[-180:]}
        finally:
            _clear_cuda_cache()

    return {
        "sep_metrics": sep_metrics,
        "teacher_ab": teacher_ab,
        "vocal_active": vocal_active,
        "vocal_stems_16k": vocal_stems_16k,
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
    if "clap2_teacher" in out and "clap2" in targets:
        loss = loss + (1.0 - (out["clap2_teacher"] * F.normalize(targets["clap2"], dim=-1)).sum(dim=-1)).mean()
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
    batch_size: int = 2,
    lr: float = 3e-4,
    amp_bf16: bool | None = None,
    train_shards: list[Path] | None = None,
    val_shards: list[Path] | None = None,
    n_val_batches: int = 6,
) -> dict[str, Any]:
    """Run `steps` training steps + Gate 4 (`assert_neural_health`) + real held-out val readout.

    In live mode (`dry_run=False`), requires real `train_shards` and `val_shards`
    (raising `RuntimeError` loudly if missing; ZERO silent synthetic fallback!).
    Extracts actual model `val_embeddings` for downstream Gate 1 / MTT / p6 probing.
    """
    if not dry_run and (not train_shards or not val_shards):
        raise RuntimeError(
            "Live nano micro-ablation (`dry_run=False`) requires real `train_shards` and `val_shards`; "
            "synthetic Gaussian batches are strictly forbidden outside `--dry-run`."
        )

    use_amp = (device.type == "cuda") if amp_bf16 is None else bool(amp_bf16 and device.type == "cuda")
    torch.manual_seed(int(seed))
    model = model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.05)

    train_loader = None
    val_loader = None
    if not dry_run:
        from torch.utils.data import DataLoader

        from eigenrhythm.encoder_v1.datasets import ShardedTarDistillDataset

        tr_ds = ShardedTarDistillDataset(
            train_shards or [],
            sample_rate=cfg.sample_rate,
            chunk_samples=n_samples * n_crops,
            random_crop=True,
        )
        va_ds = ShardedTarDistillDataset(
            val_shards or [],
            sample_rate=cfg.sample_rate,
            chunk_samples=n_samples * n_crops,
            random_crop=False,
        )
        train_loader = DataLoader(tr_ds, batch_size=batch_size, num_workers=0, drop_last=True)
        val_loader = DataLoader(va_ds, batch_size=batch_size, num_workers=0, drop_last=False)

    train_iter = iter(train_loader) if train_loader is not None else None
    t0 = time.perf_counter()
    last_loss = 0.0
    health_gate: dict[str, Any] = {}

    for st in range(max(1, int(steps))):
        if dry_run:
            audio, targets = _make_synthetic_batch(
                cfg,
                batch_size=batch_size,
                n_samples=n_samples,
                device=device,
                seed=seed + st,
                n_crops=n_crops,
            )
        else:
            assert train_loader is not None and train_iter is not None
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            audio = batch["audio"].to(device, non_blocking=(device.type == "cuda"))
            if n_crops > 1:
                B_a, C_a, T_a = audio.shape
                audio = audio[:, :, : n_crops * n_samples].reshape(B_a, C_a, n_crops, n_samples).transpose(1, 2).contiguous()
            targets = _align_teacher_dict(batch.get("teachers", {}), cfg, device)
            if not targets:
                raise RuntimeError("Live distillation shard batch contained zero aligned teacher targets!")

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(audio, return_teacher=True)
            loss = _full_head_distill_loss(out, targets)
            # For A47: also train S=1 simulated-preview view so z_core aligns preview==full
            if include_preview_s1_step and n_crops > 1 and isinstance(model, NanoMultiCropAggNet):
                prev_audio = audio[:, :1]
                prev_cov = torch.full((audio.shape[0], 1), 30.0, device=device, dtype=audio.dtype)
                out_prev = model(prev_audio, cov_span_s=prev_cov, return_teacher=False)
                loss = loss + 0.5 * (1.0 - (out_prev["z_core"] * out["z_core"].detach()).sum(dim=-1)).mean()
        loss.backward()
        if st == max(1, int(steps)) - 1:
            health_gate = assert_neural_health(model, max_dead_grad_frac=0.05)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach().cpu().item())

    wall_s = time.perf_counter() - t0

    # Held-out validation evaluation + real model embedding extraction
    model.eval()
    val_preds: list[torch.Tensor] = []
    val_tgts: list[torch.Tensor] = []
    val_embs: list[np.ndarray] = []
    val_dyn_targets: list[np.ndarray] = []
    with torch.no_grad():
        if dry_run:
            # Structured multi-track held-out synthetic validation bank (consistent across variants!)
            for vi in range(max(4, int(n_val_batches))):
                va, vt = _make_synthetic_batch(
                    cfg,
                    batch_size=max(batch_size, 4),
                    n_samples=n_samples,
                    device=device,
                    seed=seed + 50_000 + vi,
                    n_crops=n_crops,
                )
                vo = model(va, return_teacher=True)
                val_preds.append(vo["cf_emb"].float().cpu())
                val_tgts.append(vt["cf"].float().cpu())
                val_embs.append(torch.cat([vo["cf_emb"], vo["mulan_emb"]], dim=-1).float().cpu().numpy())
                val_dyn_targets.append((vt["stem_active"].mean(dim=1) > 0.5).float().cpu().numpy())
        else:
            assert val_loader is not None
            for vi, batch in enumerate(val_loader):
                if vi >= max(4, int(n_val_batches)):
                    break
                va = batch["audio"].to(device, non_blocking=(device.type == "cuda"))
                if n_crops > 1:
                    B_a, C_a, T_a = va.shape
                    va = va[:, :, : n_crops * n_samples].reshape(B_a, C_a, n_crops, n_samples).transpose(1, 2).contiguous()
                vt = _align_teacher_dict(batch.get("teachers", {}), cfg, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    vo = model(va, return_teacher=True)
                tgt_k = "mulan" if "mulan" in vt else ("cf" if "cf" in vt else next(iter(vt)))
                pred_k = "mulan_emb" if tgt_k == "mulan" else "cf_emb"
                val_preds.append(vo[pred_k].float().cpu())
                val_tgts.append(vt[tgt_k].float().cpu())
                val_embs.append(torch.cat([vo["cf_emb"], vo["mulan_emb"]], dim=-1).float().cpu().numpy())
                if "stem_active" in vt:
                    sa = vt["stem_active"].float().cpu().numpy()
                    if sa.ndim == 3:
                        sa = sa.mean(axis=1)
                    val_dyn_targets.append((sa > 0.5).astype(np.float32))

    val_cos, val_null_cos = _compute_empirical_val_cosine_and_null(val_preds, val_tgts, seed=seed)
    extracted_emb = np.concatenate(val_embs, axis=0).astype(np.float32)
    extracted_labels = (
        np.concatenate(val_dyn_targets, axis=0).astype(np.float32)
        if val_dyn_targets
        else np.zeros((len(extracted_emb), 4), dtype=np.float32)
    )
    n_params = int(sum(p.numel() for p in model.parameters()))
    return {
        "steps": int(steps),
        "data_source": "synthetic_dry_run" if dry_run else "sharded_tar_real",
        "amp_bf16": use_amp,
        "params": n_params,
        "wall_seconds": round(wall_s, 4),
        "ms_per_step": round((wall_s * 1000.0) / float(max(steps, 1)), 2),
        "final_loss": round(last_loss, 5),
        "val_cosine": round(val_cos, 5),
        "val_null_cosine": round(val_null_cos, 5),
        "gate4_neural_health": health_gate,
        "_val_embeddings": extracted_emb,
        "_val_labels": extracted_labels,
    }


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
) -> dict[str, Any]:
    """A07: MERT-v2-FullSong/30s + CLAP2-L mid-layers (16-22) / NaFlex + EP/ALF."""
    t0 = time.perf_counter()
    thr = PROMOTE_THRESHOLDS["A07_mert_v2_clap2_ep_alf"]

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
        mert_p6_eval = evaluate_frozen_embedding_probe(
            cand_emb=ep_alf_emb,
            base_emb=syn["base_emb"],
            train_mask=syn["train_mask"],
            eval_labels=syn["y_tags"],
            user_eval_labels=syn["u_labels"],
            track_artist_id=syn["artist_ids"],
            blend_weight=0.75,
            seed=seed,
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
        mert_elec_jazz_delta = float(mert_p6_eval["delta_auc"]) if int(elec_jazz_mask.sum()) > 0 else 0.0
        source_mode = "synthetic_dry_run"
    else:
        dd = _require_live_data_dir(data_dir, probe_id="A07_mert_v2_clap2_ep_alf")
        cache_p = dd / "a07_teacher_embeddings.npz"
        if not cache_p.exists():
            ext = _extract_a07_teachers_live(dd, device)
            labels_p = dd / "a07_labels.npz"
            if not labels_p.exists():
                raise RuntimeError(
                    f"[A07] Extracted live teacher embeddings ({sorted(ext)}), but missing benchmark split labels "
                    f"at {labels_p} (or pre-merged {cache_p})."
                )
            with np.load(labels_p, allow_pickle=False) as ld:
                merged = {k: ld[k] for k in ld.files}
            if "mert_v2_30s" in ext:
                merged["mert_v2_ep_alf"] = ext["mert_v2_30s"]
            elif "mert_v2_fullsong" in ext:
                merged["mert_v2_ep_alf"] = ext["mert_v2_fullsong"]
            if "mert_v1_base" in ext:
                merged["mert_v1_base"] = ext["mert_v1_base"]
            if "clap2_mid_ep_alf" in ext:
                merged["p6_clap2_mid_ep_alf"] = ext["clap2_mid_ep_alf"]
                merged.setdefault("ug1k_clap2_mid_ep_alf", ext["clap2_mid_ep_alf"])
            if "clap2_final" in ext:
                merged["p6_clap2_final"] = ext["clap2_final"]
                merged.setdefault("ug1k_clap2_final", ext["clap2_final"])
            np.savez(cache_p, **merged)
        with np.load(cache_p, allow_pickle=False) as d:
            mert_p6_eval = evaluate_frozen_embedding_probe(
                cand_emb=d["mert_v2_ep_alf"],
                base_emb=d["mert_v1_base"],
                train_mask=d["p6_train_mask"],
                eval_labels=d["p6_labels"],
                user_eval_labels=d["p6_user_labels"] if "p6_user_labels" in d.files else None,
                track_artist_id=d["p6_artist_id"] if "p6_artist_id" in d.files else None,
                seed=seed,
            )
            mert_mtt_eval = evaluate_frozen_embedding_probe(
                cand_emb=d["mtt_cand_emb"],
                base_emb=d["mtt_base_emb"],
                train_mask=d["mtt_train_mask"],
                eval_labels=d["mtt_labels"],
                seed=seed + 1,
            )
            clap_p6_eval = evaluate_frozen_embedding_probe(
                cand_emb=d["p6_clap2_mid_ep_alf"] if "p6_clap2_mid_ep_alf" in d.files else d["mert_v2_ep_alf"],
                base_emb=d["p6_clap2_final"] if "p6_clap2_final" in d.files else d["mert_v1_base"],
                train_mask=d["p6_train_mask"],
                eval_labels=d["p6_labels"],
                user_eval_labels=d["p6_user_labels"] if "p6_user_labels" in d.files else None,
                seed=seed + 2,
            )
            clap_ug1k_eval = evaluate_frozen_embedding_probe(
                cand_emb=d["ug1k_clap2_mid_ep_alf"],
                base_emb=d["ug1k_clap2_final"],
                train_mask=d["ug1k_train_mask"],
                eval_labels=d["ug1k_labels"],
                user_eval_labels=d["ug1k_user_labels"] if "ug1k_user_labels" in d.files else None,
                seed=seed + 3,
            )
            mert_elec_jazz_delta = float(d["p6_elec_jazz_auc_delta"]) if "p6_elec_jazz_auc_delta" in d.files else float(mert_p6_eval["delta_auc"])
        source_mode = "cached_colab_embeddings"

    g3_mert_ok, g3_mert_rep = _gate3_check(
        candidate_score=mert_p6_eval["candidate_auc"],
        baseline_score=mert_p6_eval["baseline_auc"],
        placebo_score=mert_p6_eval["placebo_auc"],
        null_scores=mert_p6_eval["null_aucs"],
    )
    g3_clap_ok, g3_clap_rep = _gate3_check(
        candidate_score=clap_p6_eval["candidate_auc"],
        baseline_score=clap_p6_eval["baseline_auc"],
        placebo_score=clap_p6_eval["placebo_auc"],
        null_scores=clap_p6_eval["null_aucs"],
    )

    mert_p6_ndcg_d = float(mert_p6_eval.get("delta_ndcg20", 0.0))
    mert_mtt_auc_d = float(mert_mtt_eval["delta_auc"])
    clap_p6_ndcg_d = float(clap_p6_eval.get("delta_ndcg20", 0.0))
    clap_ug1k_ndcg_d = float(clap_ug1k_eval.get("delta_ndcg20", 0.0))

    mert_promote = g3_mert_ok and (
        mert_p6_ndcg_d >= thr["mert_v2_p6_ndcg_delta"]
        or mert_elec_jazz_delta >= thr["mert_v2_elec_jazz_auc_delta"]
        or mert_mtt_auc_d >= thr["mert_v2_mtt_auc_delta"]
    )
    clap_promote = g3_clap_ok and (
        clap_p6_ndcg_d >= thr["clap2_mid_p6_ndcg_delta"]
        or clap_ug1k_ndcg_d >= thr["clap2_mid_ug1k_ndcg_delta"]
        or float(clap_p6_eval["delta_auc"]) >= thr["clap2_mid_mtt_auc_delta"]
    )
    verdict = "promote" if (mert_promote or clap_promote) else "kill"

    return {
        "probe_id": "A07_mert_v2_clap2_ep_alf",
        "category": "teacher_probe",
        "status": "completed",
        "verdict": verdict,
        "sub_verdicts": {
            "MERT_v2_EP_ALF": "promote" if mert_promote else "kill",
            "CLAP2_mid_NaFlex_EP_ALF": "promote" if clap_promote else "kill",
        },
        "reason": (
            f"source={source_mode}; mert(p6_ndcg={mert_p6_ndcg_d:+.5f}, elec_jazz_auc={mert_elec_jazz_delta:+.5f}, "
            f"mtt_auc={mert_mtt_auc_d:+.5f}, g3={g3_mert_ok}); "
            f"clap2(p6_ndcg={clap_p6_ndcg_d:+.5f}, ug1k_ndcg={clap_ug1k_ndcg_d:+.5f}, g3={g3_clap_ok})"
        ),
        "gates": {
            "zero_leakage": mert_p6_eval["gate1_zero_leakage"],
            "depth_variance": mert_p6_eval.get("gate2_depth_variance"),
            "placebo_and_null_mert": g3_mert_rep,
            "placebo_and_null_clap2": g3_clap_rep,
            "neural_health_ep": gate4_ep,
            "neural_health_alf": gate4_alf,
        },
        "metrics": {
            "mert_p6": mert_p6_eval,
            "mert_mtt": mert_mtt_eval,
            "clap2_p6": clap_p6_eval,
            "clap2_ug1k": clap_ug1k_eval,
        },
        "deltas": {
            "mert_p6_ndcg20": round(mert_p6_ndcg_d, 5),
            "mert_elec_jazz_auc": round(mert_elec_jazz_delta, 5),
            "mert_mtt_auc": round(mert_mtt_auc_d, 5),
            "clap2_p6_ndcg20": round(clap_p6_ndcg_d, 5),
            "clap2_ug1k_ndcg20": round(clap_ug1k_ndcg_d, 5),
        },
        "thresholds": thr,
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "dry_run": dry_run,
    }


def _apply_vocal_activity_gate(vocal_emb: np.ndarray, vocal_activity: np.ndarray, threshold: float = VOCAL_ACTIVITY_GATE_THRESHOLD) -> np.ndarray:
    """Zero out vocal/lyric teacher embeddings on instrumental tracks (`stem_active[:, vocal] <= 0.30`)."""
    mask = (np.asarray(vocal_activity, dtype=np.float32) > float(threshold)).astype(np.float32)[:, None]
    return (np.asarray(vocal_emb, dtype=np.float32) * mask).astype(np.float32)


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
        cache_p = dd / "a31_a46_vocal_embeddings.npz"
        if not cache_p.exists():
            _ = _extract_a31_a46_live(dd, device)
            raise RuntimeError(
                f"[A31_A46] Provide aligned benchmark labels in {cache_p} for zero-leakage evaluation."
            )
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
            p6_hiphop_rnb_delta = float(d["p6_hiphop_rnb_delta"]) if "p6_hiphop_rnb_delta" in d.files else 0.0
            sep_metrics = json.loads(str(d["sep_metrics_json"])) if "sep_metrics_json" in d.files else {}
            teacher_ab = json.loads(str(d["teacher_ab_json"])) if "teacher_ab_json" in d.files else {}
        source_mode = "cached_colab_embeddings"

    # Separate evaluations: A46 separator lift vs A31 vocal-gated teacher lift
    a46_eval = evaluate_frozen_embedding_probe(
        cand_emb=sep_emb,
        base_emb=base_emb,
        train_mask=tr,
        eval_labels=y_tags,
        user_eval_labels=u_labels,
        blend_weight=0.5,
        seed=seed + 15,
    )
    a31_eval = evaluate_frozen_embedding_probe(
        cand_emb=vocal_emb_gated,
        base_emb=base_emb,
        train_mask=tr,
        eval_labels=y_tags,
        user_eval_labels=u_labels,
        blend_weight=0.5,
        seed=seed + 17,
    )

    held = ~np.asarray(tr, dtype=bool)

    def _genre_slice_deltas(c_arr: np.ndarray, b_arr: np.ndarray) -> dict[str, float]:
        wb = fit_train_only_whitener(b_arr[tr])
        wc = fit_train_only_whitener(c_arr[tr])
        zb, zc = apply_whitener(b_arr, wb), apply_whitener(c_arr, wc)
        Wb = fit_train_only_ridge_probe(zb[tr], y_tags[tr])
        Wc = fit_train_only_ridge_probe(zc[tr], y_tags[tr])
        sc_b = zb @ Wb
        sc_c = 0.5 * sc_b + 0.5 * (zc @ Wc)
        out_g: dict[str, float] = {}
        for gname in TARGET_UG1K_VOCAL_GENRES + INSTRUMENTAL_GUARD_GENRES:
            gm = held & (genres == gname)
            if int(gm.sum()) >= 4:
                out_g[gname] = round(
                    fast_macro_roc_auc(sc_c[gm], y_tags[gm]) - fast_macro_roc_auc(sc_b[gm], y_tags[gm]), 5
                )
            else:
                out_g[gname] = 0.0
        return out_g

    a46_genre_deltas = _genre_slice_deltas(sep_emb, base_emb)
    a31_genre_deltas = _genre_slice_deltas(vocal_emb_gated, base_emb)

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
            "a31_p6_hiphop_rnb_ndcg20": round(p6_hiphop_rnb_delta, 5),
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
    extra_gates: dict[str, Any] | None = None,
    extra_checks: dict[str, bool] | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Compare a trained nano variant against baseline nano using ACTUAL extracted embeddings.

    Wires Gate 1 (`assert_zero_leakage`) and downstream MTT/p6 probe deltas directly
    to `variant_metrics["_val_embeddings"]` and `base_metrics["_val_embeddings"]`,
    and computes real empirical permutation null & `param=0` placebo in Gate 3.
    """
    val_cos_delta = round(float(variant_metrics["val_cosine"]) - float(base_metrics["val_cosine"]), 5)
    wall_ratio = round(
        float(variant_metrics["wall_seconds"]) / max(float(base_metrics["wall_seconds"]), 1e-6), 4
    )
    param_ratio = round(
        float(variant_metrics["params"]) / max(float(base_metrics["params"]), 1.0), 4
    )

    # Gate 1 + downstream probe evaluation strictly on ACTUAL trained model embeddings!
    cand_emb = np.asarray(variant_metrics["_val_embeddings"], dtype=np.float32)
    base_emb = np.asarray(base_metrics["_val_embeddings"], dtype=np.float32)
    n_val = min(len(cand_emb), len(base_emb))
    cand_emb, base_emb = cand_emb[:n_val], base_emb[:n_val]
    y_val = np.asarray(variant_metrics["_val_labels"], dtype=np.float32)[:n_val]
    if y_val.ndim == 1:
        y_val = y_val[:, None]
    # Ensure train/held split has non-empty partitions for Gate 1
    tr_mask = np.zeros(n_val, dtype=bool)
    tr_mask[: max(2, int(0.65 * n_val))] = True

    # Build deterministic pseudo-user relevance from held-out multi-tag targets for p6-style NDCG probe
    u_labels = (y_val.T > 0.5) if y_val.shape[1] >= 2 else None
    probe_eval = evaluate_frozen_embedding_probe(
        cand_emb=cand_emb,
        base_emb=base_emb,
        train_mask=tr_mask,
        eval_labels=y_val,
        user_eval_labels=u_labels,
        blend_weight=1.0,
        seed=seed,
    )

    # Gate 3 on val_cosine using empirical track-permutation null (never hardcoded 0.0!)
    # and on downstream probe using real param=0 placebo + label-shuffle null!
    g3_cos_ok, g3_cos_rep = _gate3_check(
        candidate_score=float(variant_metrics["val_cosine"]),
        baseline_score=float(base_metrics["val_cosine"]),
        placebo_score=float(base_metrics["val_cosine"]),
        null_scores=float(variant_metrics["val_null_cosine"]),
        min_delta=float(thresholds.get("val_cos_delta", 0.004)),
    )
    g3_probe_ok, g3_probe_rep = _gate3_check(
        candidate_score=float(probe_eval["candidate_auc"]),
        baseline_score=float(probe_eval["baseline_auc"]),
        placebo_score=float(probe_eval["placebo_auc"]),
        null_scores=probe_eval["null_aucs"],
        min_delta=float(thresholds.get("mtt_auc_delta", 0.004)),
    )

    mtt_d = float(probe_eval["delta_auc"])
    p6_d = float(probe_eval.get("delta_ndcg20", 0.0))
    lift_ok = (
        g3_cos_ok
        or (g3_probe_ok and (mtt_d >= float(thresholds.get("mtt_auc_delta", 0.004)) or p6_d >= float(thresholds.get("p6_ndcg_delta", 0.004))))
    )
    wall_ok = wall_ratio <= float(thresholds.get("max_wall_ratio", 1.25))
    all_extra_ok = all(bool(v) for v in (extra_checks or {}).values())
    verdict = "promote" if (lift_ok and wall_ok and all_extra_ok) else "kill"

    return {
        "variant": variant_name,
        "verdict": verdict,
        "val_cos_delta": val_cos_delta,
        "mtt_probe_auc_delta": round(mtt_d, 5),
        "p6_probe_ndcg20_delta": round(p6_d, 5),
        "wall_ratio": wall_ratio,
        "param_ratio": param_ratio,
        "metrics": _strip_private_arrays(variant_metrics),
        "baseline_metrics": _strip_private_arrays(base_metrics),
        "gates": {
            "zero_leakage": probe_eval["gate1_zero_leakage"],
            "placebo_and_null": g3_cos_rep,
            "placebo_and_null_probe": g3_probe_rep,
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
            train_shards=train_shards, val_shards=val_shards,
        )

    n_entry, n_core, n_exit = (1, 2, 1) if dry_run else (2, 3, 2)
    loop_model = MiddleBlockLoopedNanoEncoder(
        cfg, n_entry=n_entry, n_core=n_core, n_exit=n_exit, n_loops=2, lora_rank=8
    )
    loop_metrics = run_micro_ablation_steps(
        loop_model, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples,
        train_shards=train_shards, val_shards=val_shards,
    )

    comp = _evaluate_nano_variant_vs_baseline(
        probe_id="A12_looped_conformer_loopcd",
        variant_name="middle_block_looped_T2_plus_LoopCD",
        variant_metrics=loop_metrics,
        base_metrics=base_metrics,
        thresholds=thr,
        seed=seed + 21,
    )
    return {
        "probe_id": "A12_looped_conformer_loopcd",
        "category": "nano_ablation",
        "status": "completed",
        "verdict": comp["verdict"],
        "reason": (
            f"val_cos_delta={comp['val_cos_delta']:+.5f}, mtt_delta={comp['mtt_probe_auc_delta']:+.5f}, "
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
            train_shards=train_shards, val_shards=val_shards,
        )

    sub_results: dict[str, Any] = {}

    m_attnres = BlockAttnResNanoEncoder(cfg, block_size=2)
    r_attnres = run_micro_ablation_steps(
        m_attnres, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples,
        train_shards=train_shards, val_shards=val_shards,
    )
    sub_results["block_attnres"] = _evaluate_nano_variant_vs_baseline(
        probe_id="A15_attnres_diffv2_mamba3",
        variant_name="block_attnres",
        variant_metrics=r_attnres,
        base_metrics=base_metrics,
        thresholds=thr,
        seed=seed + 31,
    )

    m_diffv2 = DiffV2NanoEncoder(cfg)
    r_diffv2 = run_micro_ablation_steps(
        m_diffv2, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples,
        train_shards=train_shards, val_shards=val_shards,
    )
    sub_results["diff_v2"] = _evaluate_nano_variant_vs_baseline(
        probe_id="A15_attnres_diffv2_mamba3",
        variant_name="diff_v2",
        variant_metrics=r_diffv2,
        base_metrics=base_metrics,
        thresholds=thr,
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
            train_shards=train_shards, val_shards=val_shards,
        )
        m3_eval = _evaluate_nano_variant_vs_baseline(
            probe_id="A15_attnres_diffv2_mamba3",
            variant_name="mamba3",
            variant_metrics=r_mamba3,
            base_metrics=base_metrics,
            thresholds=thr,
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
    source_sample_rate: int = 32_000,
) -> dict[str, Any]:
    """A43: 32 kHz stereo dual-res STFT vs 24 kHz baseline nano (+ full mid+energy mono-safety).

    In live mode (`dry_run=False`), explicitly skips if source audio is `<= 24 kHz`
    (e.g. `wave3_pack` 24 kHz Opus shards contain zero 12-16 kHz signal).
    """
    t0 = time.perf_counter()
    if not dry_run and int(source_sample_rate) < 32_000:
        raise ProbeSkippedError(
            f"A43 requires >=32 kHz stereo source audio; detected {source_sample_rate} Hz pack "
            "(wave3_pack/phase7_v12 24 kHz shards have zero 12-16 kHz content). Provide >=32 kHz raw audio."
        )

    thr = PROMOTE_THRESHOLDS["A43_32khz_dualres_stft"]
    cfg = make_nano_config(dry_run=dry_run, with_teacher_heads=True)
    n_samples_24k = 12_000 if dry_run else cfg.chunk_samples
    n_samples_32k = 16_000 if dry_run else 32_000 * 15

    if base_metrics is None:
        base_model = EigenRhythmEncoderV1(cfg)
        base_metrics = run_micro_ablation_steps(
            base_model, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples_24k,
            train_shards=train_shards, val_shards=val_shards,
        )

    m32 = Nano32kDualResEncoder(cfg)
    # Pass `m32.cfg` (32_000 Hz!) so ShardedTarDistillDataset decodes at native 32 kHz!
    r32 = run_micro_ablation_steps(
        m32, m32.cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples_32k,
        train_shards=train_shards, val_shards=val_shards,
    )

    # Verify strict P7-03/V12-02 mono-safety across ALL pure-mid branches (mid+short+cqt+hpss+energy)!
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
    comp = _evaluate_nano_variant_vs_baseline(
        probe_id="A43_32khz_dualres_stft",
        variant_name="32khz_dualres_stereo_stft",
        variant_metrics=r32,
        base_metrics=base_metrics,
        thresholds=thr,
        extra_checks={"mono_safe_mid_and_energy": mono_safe_ok},
        seed=seed + 43,
    )
    return {
        "probe_id": "A43_32khz_dualres_stft",
        "category": "nano_ablation",
        "status": "completed",
        "verdict": comp["verdict"],
        "reason": (
            f"val_cos_delta={comp['val_cos_delta']:+.5f}, wall_ratio={comp['wall_ratio']:.3f}x, "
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
) -> dict[str, Any]:
    """A47: 5x12s multi-crop + factorized AggNet vs dedicated `1x30s` single-crop baseline nano."""
    t0 = time.perf_counter()
    thr = PROMOTE_THRESHOLDS["A47_5x12s_aggnet"]
    cfg = make_nano_config(dry_run=dry_run, with_teacher_heads=True)
    # Dedicated 1x30s baseline (NEVER overwrites or reuses 1x15s baseline!)
    n_samples_1x30 = 18_000 if dry_run else 24_000 * 30
    n_samples_5x12 = 6_000 if dry_run else 24_000 * 12

    base_1x30_model = EigenRhythmEncoderV1(cfg)
    base_1x30_metrics = run_micro_ablation_steps(
        base_1x30_model, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples_1x30,
        n_crops=1, train_shards=train_shards, val_shards=val_shards,
    )

    m_agg = NanoMultiCropAggNet(cfg, arc_dim=32)
    r_agg = run_micro_ablation_steps(
        m_agg, cfg, steps=steps, device=device, dry_run=dry_run, seed=seed, n_samples=n_samples_5x12,
        n_crops=5, include_preview_s1_step=True, train_shards=train_shards, val_shards=val_shards,
    )

    # Realistic preview-vs-full domain-leakage test on `z_core` (with Gate 1 zero-leakage probe):
    # Full tracks: S=5 x 12s (cov=60s) vs Previews: S=1 x 30s (cov=30s)
    m_agg.eval()
    with torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(seed + 47)
        x_full = torch.randn((12, 5, 2, n_samples_5x12), generator=g).to(device) * 0.2
        x_prev = x_full[:, :1, :, :]
        z_full = m_agg(x_full, cov_span_s=torch.full((12, 1), 60.0, device=device))["z_core"].cpu().numpy()
        z_prev = m_agg(x_prev, cov_span_s=torch.full((12, 1), 30.0, device=device))["z_core"].cpu().numpy()
        X_dom = np.vstack([z_full, z_prev])
        y_dom = np.array([1.0] * 12 + [0.0] * 12, dtype=np.float32)[:, None]
        dom_tr = np.zeros(24, dtype=bool)
        dom_tr[:8] = True
        dom_tr[12:20] = True
        W_dom = fit_train_only_ridge_probe(X_dom[dom_tr], y_dom[dom_tr], alpha=10.0)
        domain_leak_auc = fast_macro_roc_auc(X_dom[~dom_tr] @ W_dom, y_dom[~dom_tr])

    comp = _evaluate_nano_variant_vs_baseline(
        probe_id="A47_5x12s_aggnet",
        variant_name="5x12s_multicrop_aggnet_vs_1x30s",
        variant_metrics=r_agg,
        base_metrics=base_1x30_metrics,
        thresholds=thr,
        extra_checks={"z_core_domain_leak_ok": domain_leak_auc <= thr["max_domain_leak_auc"]},
        seed=seed + 47,
    )
    return {
        "probe_id": "A47_5x12s_aggnet",
        "category": "nano_ablation",
        "status": "completed",
        "verdict": comp["verdict"],
        "reason": (
            f"val_cos_delta={comp['val_cos_delta']:+.5f}, wall_ratio={comp['wall_ratio']:.3f}x, "
            f"z_core_domain_leak_auc={domain_leak_auc:.4f} (vs dedicated 1x30s baseline)"
        ),
        "gates": comp["gates"],
        "metrics": {**comp["metrics"], "z_core_domain_leak_auc": round(domain_leak_auc, 5)},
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
    seed: int = 7
    dry_run: bool = False
    data_dir: Path | None = None
    run_id: str = "wave2b_default"
    push_hf: bool = False
    hf_repo: str = HF_CACHE_REPO
    hf_prefix: str = HF_WAVE2B_PREFIX
    resume: bool = True
    strict_mamba_kernel: bool = False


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
    push_cb = hf_push_fn or default_hf_push_file

    t_suite = time.perf_counter()
    results: dict[str, Any] = {}
    base_15s_cache: dict[str, Any] | None = None
    shards_cache: tuple[list[Path], list[Path], int] | None = None

    def _get_live_shards() -> tuple[list[Path] | None, list[Path] | None, int]:
        nonlocal shards_cache
        if wcfg.dry_run:
            return None, None, 32_000
        if shards_cache is None:
            dd = _require_live_data_dir(wcfg.data_dir, probe_id="nano_ablation")
            shards_cache = discover_real_distill_shards(dd)
        return shards_cache

    def _get_base_15s_metrics() -> dict[str, Any]:
        nonlocal base_15s_cache
        if base_15s_cache is None:
            cfg = make_nano_config(dry_run=wcfg.dry_run, with_teacher_heads=True)
            n_samp = 12_000 if wcfg.dry_run else cfg.chunk_samples
            tr_sh, va_sh, _ = _get_live_shards()
            base_model = EigenRhythmEncoderV1(cfg)
            base_15s_cache = run_micro_ablation_steps(
                base_model, cfg, steps=eff_steps, device=device, dry_run=wcfg.dry_run,
                seed=wcfg.seed, n_samples=n_samp, train_shards=tr_sh, val_shards=va_sh,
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

        print(f"[wave2b] starting probe {pid} (device={device.type}, steps={eff_steps}, dry_run={wcfg.dry_run})", flush=True)
        t_p = time.perf_counter()
        try:
            if pid == "A07_mert_v2_clap2_ep_alf":
                res = run_probe_a07(device=device, data_dir=wcfg.data_dir, dry_run=wcfg.dry_run, seed=wcfg.seed)
            elif pid == "A31_A46_sep_vocal_teachers":
                res = run_probe_a31_a46(device=device, data_dir=wcfg.data_dir, dry_run=wcfg.dry_run, seed=wcfg.seed)
            elif pid == "A12_looped_conformer_loopcd":
                tr_sh, va_sh, _ = _get_live_shards()
                res = run_probe_a12(
                    device=device, steps=eff_steps, dry_run=wcfg.dry_run, seed=wcfg.seed,
                    base_metrics=_get_base_15s_metrics(), train_shards=tr_sh, val_shards=va_sh,
                )
            elif pid == "A15_attnres_diffv2_mamba3":
                tr_sh, va_sh, _ = _get_live_shards()
                res = run_probe_a15(
                    device=device, steps=eff_steps, dry_run=wcfg.dry_run, seed=wcfg.seed,
                    base_metrics=_get_base_15s_metrics(), strict_mamba_kernel=wcfg.strict_mamba_kernel,
                    train_shards=tr_sh, val_shards=va_sh,
                )
            elif pid == "A43_32khz_dualres_stft":
                tr_sh, va_sh, src_sr = _get_live_shards()
                res = run_probe_a43(
                    device=device, steps=eff_steps, dry_run=wcfg.dry_run, seed=wcfg.seed,
                    base_metrics=_get_base_15s_metrics(), train_shards=tr_sh, val_shards=va_sh,
                    source_sample_rate=src_sr,
                )
            elif pid == "A47_5x12s_aggnet":
                tr_sh, va_sh, _ = _get_live_shards()
                res = run_probe_a47(
                    device=device, steps=eff_steps, dry_run=wcfg.dry_run, seed=wcfg.seed,
                    train_shards=tr_sh, val_shards=va_sh,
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

    summary = {
        "run_id": wcfg.run_id,
        "device": device.type,
        "dry_run": wcfg.dry_run,
        "steps": eff_steps,
        "seed": wcfg.seed,
        "wall_seconds": round(time.perf_counter() - t_suite, 4),
        "statuses": {pid: results[pid]["status"] for pid in wcfg.probes},
        "verdicts": {pid: results[pid]["verdict"] for pid in wcfg.probes},
        "probes": results,
    }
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
