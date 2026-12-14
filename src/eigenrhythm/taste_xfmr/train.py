"""Phase 9 (`#581`) User-Taste Transformer Losses, High-MFU Trainer, Preflight Gate & Eval Harness Wiring.

Includes:
  - `TasteXfmrLoss`: listwise / sampled-softmax cross-entropy + top-K hard-negative InfoNCE +
    explicit skip-veto ranking margin loss + multi-query non-collapse diversity regularizer.
  - `TasteXfmrRankerPlugin` & `evaluate_taste_xfmr_bits`: exact `eval_harness.py` integration for
    disjoint-val temperature calibration, `bits_per_play`, `bits_saved_vs_pop`, and `run_hard_gates`.
  - `run_taste_preflight_gate`: `#550`-grade fail-closed 30s MFU / NaN / dead-grad / deterministic
    checkpoint-resume / zero-leakage preflight gate prior to any long GPU run.
  - CLI worker entrypoint (`python3 -m eigenrhythm.taste_xfmr.train`) for Colab / local execution.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import tempfile
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.bench.eval_harness import (
    assert_neural_health,
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
    measure_latency_ms,
    run_hard_gates,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)

_INV_LN2: float = 1.0 / math.log(2.0)

# Peak BF16 TFLOPS lookup aligned with `scripts/w3_train_worker.py` (`#550`)
GPU_PEAK_BF16_TFLOPS: dict[str, float] = {
    "H200": 989.0,
    "H100": 989.0,
    "RTX PRO 6000": 500.0,
    "G4": 500.0,
    "L40S": 362.0,
    "A100": 312.0,
    "L4": 121.0,
}


class TastePreflightError(RuntimeError):
    """Raised fail-closed whenever the 30s MFU / NaN / resume / leakage preflight gate fails."""


def get_gpu_peak_bf16_tflops(gpu_name: str, override: float | None = None) -> float:
    if override is not None and float(override) > 0.0:
        return float(override)
    upper = str(gpu_name).upper()
    for key in sorted(GPU_PEAK_BF16_TFLOPS.keys(), key=len, reverse=True):
        if key in upper:
            return float(GPU_PEAK_BF16_TFLOPS[key])
    return 312.0  # conservative A100 fallback


# ---------------------------------------------------------------------------
# Multi-Objective Taste Loss
# ---------------------------------------------------------------------------


@dataclass
class TasteLossConfig:
    """Weights and margins for listwise / sampled-softmax + hard-neg InfoNCE + skip-veto loss."""

    w_listwise: float = 1.0
    w_hard_neg: float = 0.35
    hard_neg_k: int = 16
    w_skip_veto: float = 0.50
    skip_veto_margin: float = 0.50
    skip_score_margin: float = 0.75
    w_pos_veto_anchor: float = 0.10
    w_query_diversity: float = 0.05
    query_div_target_cos: float = 0.25


class TasteXfmrLoss(nn.Module):
    """Composite loss directly optimizing calibrated `bits_per_play`, hard-neg ranking, and skip vetoes."""

    def __init__(self, cfg: TasteLossConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else TasteLossConfig()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        pos_mask: torch.Tensor,
        *,
        cand_valid_mask: torch.Tensor | None = None,
        log_q_correction: torch.Tensor | None = None,
        skip_cand_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total loss and scalar diagnostics.

        Args:
          outputs: Dict returned by `UserTasteTransformer.forward(...)`.
          pos_mask: `(B, C)` boolean/float mask of positive target candidates.
          cand_valid_mask: Optional `(B, C)` boolean mask of valid candidate slots.
          log_q_correction: Optional `(B, C)` log sampling probabilities subtracted for exact
            sampled-softmax calibration (`logits - log_q_correction`).
          skip_cand_mask: Optional `(B, C)` boolean mask of skipped / skip-matching candidates
            for explicit skip-veto margin supervision.
        """
        c = self.cfg
        logits = outputs["logits"].float()
        raw_scores = outputs["raw_scores"].float()
        veto_penalty = outputs["veto_penalty"].float()
        B, C = logits.shape

        pm = pos_mask.to(device=logits.device, dtype=torch.bool)
        if cand_valid_mask is not None:
            vm = cand_valid_mask.to(device=logits.device, dtype=torch.bool)
            pm = pm & vm
        else:
            vm = torch.ones((B, C), device=logits.device, dtype=torch.bool)

        pos_cnt = pm.sum(dim=-1)  # (B,)
        active_rows = pos_cnt > 0
        if not active_rows.any():
            raise ValueError("pos_mask contains zero valid positive targets in batch")

        # 1. Listwise / Sampled-Softmax Cross-Entropy (optimizes exact bits_per_play)
        adj_logits = logits - log_q_correction.float() if log_q_correction is not None else logits
        masked_logits = adj_logits.masked_fill(~vm, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        pos_w = pm.float() / pos_cnt.clamp(min=1).float().unsqueeze(-1)
        row_nll = -(pos_w * log_probs.masked_fill(~pm, 0.0)).sum(dim=-1)
        loss_listwise = row_nll[active_rows].mean()
        bits_per_play_train = float(loss_listwise.detach().item() * _INV_LN2)

        # 2. Hard-Negative InfoNCE over top-K highest-scoring negatives per user
        neg_mask = vm & (~pm)
        if skip_cand_mask is not None:
            # Skipped items are valid hard negatives too
            neg_mask = neg_mask | (skip_cand_mask.to(device=logits.device, dtype=torch.bool) & vm & (~pm))

        has_negs = neg_mask.any(dim=-1) & active_rows
        if c.w_hard_neg > 0.0 and has_negs.any():
            k_hard = min(int(c.hard_neg_k), max(1, C - 1))
            neg_scores_for_pick = adj_logits.detach().masked_fill(~neg_mask, -1e9)
            hard_idx = torch.topk(neg_scores_for_pick, k=k_hard, dim=-1).indices  # (B, K_hard)
            hard_valid = torch.gather(neg_mask, 1, hard_idx)  # (B, K_hard)
            hard_logits = torch.gather(adj_logits, 1, hard_idx).masked_fill(~hard_valid, -1e9)

            # Positive representative logit (mean over valid positives per row)
            pos_logit_mean = (
                (adj_logits * pm.float()).sum(dim=-1, keepdim=True)
                / pos_cnt.clamp(min=1).float().unsqueeze(-1)
            )
            hn_cat = torch.cat([pos_logit_mean, hard_logits], dim=-1)  # (B, 1 + K_hard)
            hn_logp = F.log_softmax(hn_cat, dim=-1)[:, 0]
            loss_hard_neg = (-hn_logp[has_negs]).mean()
        else:
            loss_hard_neg = logits.new_zeros(())

        # 3. Explicit Skip-Veto Ranking Margin Loss
        has_skips = outputs["has_skips"].to(device=logits.device, dtype=torch.bool)
        if c.w_skip_veto > 0.0 and skip_cand_mask is not None:
            sm = skip_cand_mask.to(device=logits.device, dtype=torch.bool) & vm & (~pm)
            skip_rows = has_skips & active_rows & sm.any(dim=-1)
            if skip_rows.any():
                sm_cnt = sm.sum(dim=-1).clamp(min=1).float()
                veto_pos = (veto_penalty * pm.float()).sum(dim=-1) / pos_cnt.clamp(min=1).float()
                veto_skip = (veto_penalty * sm.float()).sum(dim=-1) / sm_cnt
                # Both veto_pos and veto_skip are <= 0; enforce veto_skip <= veto_pos - margin
                veto_margin_loss = F.relu(float(c.skip_veto_margin) + veto_skip - veto_pos)
                # Anchor positives against false veto (-veto_pos >= 0)
                pos_anchor = -veto_pos

                raw_pos = (raw_scores * pm.float()).sum(dim=-1) / pos_cnt.clamp(min=1).float()
                raw_skip = (raw_scores * sm.float()).sum(dim=-1) / sm_cnt
                score_margin_loss = F.relu(float(c.skip_score_margin) + raw_skip - raw_pos)

                loss_skip_veto = (
                    veto_margin_loss[skip_rows].mean()
                    + float(c.w_pos_veto_anchor) * pos_anchor[skip_rows].mean()
                    + 0.5 * score_margin_loss[skip_rows].mean()
                )
            else:
                loss_skip_veto = logits.new_zeros(())
        else:
            loss_skip_veto = logits.new_zeros(())

        # 4. Multi-Query Non-Collapse Diversity Regularizer
        if c.w_query_diversity > 0.0 and "user_pos_queries" in outputs:
            q = outputs["user_pos_queries"].float()  # (B, M, D)
            M = q.shape[1]
            if M > 1:
                gram = torch.bmm(q, q.transpose(1, 2))  # (B, M, M)
                eye = torch.eye(M, device=q.device, dtype=torch.bool).unsqueeze(0)
                off = gram.masked_select(~eye)
                loss_div = F.relu(off.abs() - float(c.query_div_target_cos)).pow(2).mean()
            else:
                loss_div = logits.new_zeros(())
        else:
            loss_div = logits.new_zeros(())

        total = (
            float(c.w_listwise) * loss_listwise
            + float(c.w_hard_neg) * loss_hard_neg
            + float(c.w_skip_veto) * loss_skip_veto
            + float(c.w_query_diversity) * loss_div
        )
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_listwise": float(loss_listwise.detach().item()),
            "loss_hard_neg": float(loss_hard_neg.detach().item()),
            "loss_skip_veto": float(loss_skip_veto.detach().item()),
            "loss_query_div": float(loss_div.detach().item()),
            "bits_per_play_train": bits_per_play_train,
            "temperature": float(outputs["temperature"].detach().item()),
            "mean_veto_penalty": float(veto_penalty.detach().mean().item()),
        }
        return total, metrics


# ---------------------------------------------------------------------------
# Eval Harness Integration (`RankerPlugin` + Disjoint-Val Bits-per-Play)
# ---------------------------------------------------------------------------


class TasteXfmrRankerPlugin:
    """`eval_harness.RankerPlugin` adapter for `UserTasteTransformer` (`fit` / `score` / `latency_ms`)."""

    def __init__(
        self,
        name: str,
        model: UserTasteTransformer,
        *,
        device: str = "cpu",
        batch_size: int = 64,
        fit_fn: Callable[[UserTasteTransformer, dict[str, Any]], Any] | None = None,
    ):
        self.name = str(name)
        self.model = model
        self.device = str(device)
        self.batch_size = max(1, int(batch_size))
        self._fit_fn = fit_fn
        self.fit_info: dict[str, Any] = {}

    def fit(self, train_ctx: dict[str, Any]) -> Any:
        if self._fit_fn is not None:
            self.fit_info = self._fit_fn(self.model, train_ctx)
        return self.fit_info

    @torch.no_grad()
    def score(self, eval_ctx: dict[str, Any]) -> np.ndarray:
        """Score `(U, C)` candidates from `eval_ctx` strictly without mutating model weights."""
        self.model.eval()
        dev = torch.device(self.device)
        param_dtype = next(self.model.parameters()).dtype

        hist_audio: TrackAudioFeatures = eval_ctx["hist_audio"]
        hist_eng: ImplicitEngagement = eval_ctx["hist_engagement"]
        hist_mask: torch.Tensor = eval_ctx["hist_mask"]
        n_users = int(hist_mask.shape[0])

        # Pre-encode shared catalog once if provided
        shared_cand_sec: torch.Tensor | None = None
        if "cand_sections" in eval_ctx and eval_ctx["cand_sections"] is not None:
            shared_cand_sec = eval_ctx["cand_sections"].to(device=dev, dtype=param_dtype)
        elif "catalog_audio" in eval_ctx and eval_ctx["catalog_audio"] is not None:
            cat_audio: TrackAudioFeatures = eval_ctx["catalog_audio"]
            n_cat = int(cat_audio.stream_compact.shape[0])
            chunks: list[torch.Tensor] = []
            for start in range(0, n_cat, 512):
                end = min(start + 512, n_cat)
                sub = TrackAudioFeatures(
                    stream_compact=cat_audio.stream_compact[start:end],
                    trajectory=cat_audio.trajectory[start:end],
                    dynamics_16=cat_audio.dynamics_16[start:end],
                    stem_active=cat_audio.stem_active[start:end],
                    global_acoustic=(
                        cat_audio.global_acoustic[start:end]
                        if cat_audio.global_acoustic is not None
                        else None
                    ),
                ).to(device=dev, dtype=param_dtype)
                chunks.append(self.model.encode_candidates(sub))
            shared_cand_sec = torch.cat(chunks, dim=0)

        per_user_cand: TrackAudioFeatures | None = eval_ctx.get("cand_audio")
        if shared_cand_sec is None and per_user_cand is None:
            raise ValueError("eval_ctx must provide `catalog_audio`, `cand_sections`, or `cand_audio`")

        out_rows: list[np.ndarray] = []
        for start in range(0, n_users, self.batch_size):
            end = min(start + self.batch_size, n_users)
            ha = TrackAudioFeatures(
                stream_compact=hist_audio.stream_compact[start:end],
                trajectory=hist_audio.trajectory[start:end],
                dynamics_16=hist_audio.dynamics_16[start:end],
                stem_active=hist_audio.stem_active[start:end],
                global_acoustic=(
                    hist_audio.global_acoustic[start:end]
                    if hist_audio.global_acoustic is not None
                    else None
                ),
            ).to(device=dev, dtype=param_dtype)
            he = ImplicitEngagement(
                completion_ratio=hist_eng.completion_ratio[start:end],
                play_count=hist_eng.play_count[start:end],
                recency_sec=hist_eng.recency_sec[start:end],
                delta_prev_sec=hist_eng.delta_prev_sec[start:end],
                session_boundary=hist_eng.session_boundary[start:end],
            ).to(device=dev, dtype=param_dtype)
            hm = hist_mask[start:end].to(device=dev)

            if shared_cand_sec is not None:
                res = self.model(ha, he, hm, cand_sections=shared_cand_sec)
            else:
                assert per_user_cand is not None
                ca = TrackAudioFeatures(
                    stream_compact=per_user_cand.stream_compact[start:end],
                    trajectory=per_user_cand.trajectory[start:end],
                    dynamics_16=per_user_cand.dynamics_16[start:end],
                    stem_active=per_user_cand.stem_active[start:end],
                    global_acoustic=(
                        per_user_cand.global_acoustic[start:end]
                        if per_user_cand.global_acoustic is not None
                        else None
                    ),
                ).to(device=dev, dtype=param_dtype)
                res = self.model(ha, he, hm, cand_audio=ca)
            out_rows.append(res["logits"].float().cpu().numpy())

        return np.concatenate(out_rows, axis=0).astype(np.float32)

    def latency_ms(self, eval_ctx: dict[str, Any]) -> float:
        n_u = int(eval_ctx["hist_mask"].shape[0])
        n_sub = min(n_u, 16)
        sub_ctx = dict(eval_ctx)
        ha: TrackAudioFeatures = eval_ctx["hist_audio"]
        he: ImplicitEngagement = eval_ctx["hist_engagement"]
        sub_ctx["hist_audio"] = TrackAudioFeatures(
            stream_compact=ha.stream_compact[:n_sub],
            trajectory=ha.trajectory[:n_sub],
            dynamics_16=ha.dynamics_16[:n_sub],
            stem_active=ha.stem_active[:n_sub],
            global_acoustic=ha.global_acoustic[:n_sub] if ha.global_acoustic is not None else None,
        )
        sub_ctx["hist_engagement"] = ImplicitEngagement(
            completion_ratio=he.completion_ratio[:n_sub],
            play_count=he.play_count[:n_sub],
            recency_sec=he.recency_sec[:n_sub],
            delta_prev_sec=he.delta_prev_sec[:n_sub],
            session_boundary=he.session_boundary[:n_sub],
        )
        sub_ctx["hist_mask"] = eval_ctx["hist_mask"][:n_sub]
        if eval_ctx.get("cand_audio") is not None:
            ca: TrackAudioFeatures = eval_ctx["cand_audio"]
            sub_ctx["cand_audio"] = TrackAudioFeatures(
                stream_compact=ca.stream_compact[:n_sub],
                trajectory=ca.trajectory[:n_sub],
                dynamics_16=ca.dynamics_16[:n_sub],
                stem_active=ca.stem_active[:n_sub],
                global_acoustic=ca.global_acoustic[:n_sub] if ca.global_acoustic is not None else None,
            )
        return measure_latency_ms(self.score, sub_ctx, n_users=n_sub, n_repeats=3)


def evaluate_taste_xfmr_bits(
    plugin: TasteXfmrRankerPlugin,
    val_ctx: dict[str, Any],
    test_ctx: dict[str, Any],
    *,
    pop_prior: np.ndarray | None = None,
    gate_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Zero-leakage `eval_harness.py` bits-per-play evaluation with disjoint-val temperature calibration.

    1. Scores disjoint `val_ctx` and calibrates scalar softmax temperature `tau > 0` via
       `calibrate_softmax_temperature(...)` (never touches test scores).
    2. Evaluates `test_ctx` using the frozen `tau` via `compute_bits_per_play_metrics(...)` to
       compute exact `bits_per_play`, `bits_saved_vs_uniform`, and `bits_saved_vs_pop`.
    3. Optionally enforces `run_hard_gates(...)` when `gate_kwargs` is supplied.
    """
    val_scores = plugin.score(val_ctx)
    val_cal = calibrate_softmax_temperature(
        val_scores,
        val_ctx["pos_mask"],
        val_ctx.get("candidate_mask"),
    )
    tau = float(val_cal["tau"])

    test_scores = plugin.score(test_ctx)
    test_metrics = compute_bits_per_play_metrics(
        test_scores,
        test_ctx["pos_mask"],
        test_ctx.get("candidate_mask"),
        tau=tau,
        pop_prior=pop_prior,
    )
    out: dict[str, Any] = {
        "model_name": plugin.name,
        "val_calibration": val_cal,
        "test_bits": test_metrics,
    }
    if gate_kwargs is not None:
        out["hard_gates"] = run_hard_gates(**gate_kwargs)
    return out


# ---------------------------------------------------------------------------
# High-MFU Training Config, FLOP Estimator, Checkpoints & 30s Preflight Gate
# ---------------------------------------------------------------------------


@dataclass
class TasteTrainConfig:
    """Training hyperparameters for 10M-50M User-Taste Transformer."""

    preset: str = "base"
    batch_size: int = 256
    hist_len: int = 64
    n_candidates: int = 128
    steps: int = 20_000
    warmup_steps: int = 500
    lr: float = 6e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    use_bf16: bool = True
    use_compile: bool = False
    seed: int = 42
    ckpt_every: int = 1_000
    log_every: int = 50


@dataclass
class TastePreflightConfig:
    """Fail-closed preflight gate configuration (mirrors `#550` zero-waste discipline)."""

    preflight_seconds: float = 30.0
    min_mfu_pct: float = 35.0
    max_dead_grad_frac: float = 0.05
    min_measured_steps: int = 3
    warmup_steps: int = 2
    peak_tflops_override: float | None = None
    verify_zero_leakage: bool = True
    verify_checkpoint_resume: bool = True
    enforce_mfu_on_cpu: bool = False


def estimate_taste_xfmr_step_flops(
    cfg: TasteXfmrConfig,
    *,
    batch_size: int,
    hist_len: int,
    n_candidates: int,
    n_params: int | None = None,
) -> float:
    """Analytical forward+backward FLOP estimate per optimizer step for MFU accounting.

    Accounts for:
      - Audio section tokenizer over `B * (T + C) * K` sections (2 * 3 = 6 FLOPs/param-token).
      - Causal history Transformer over `B * T` tokens + exact causal attention `2 * B * L * H * T^2 * Dh * 2 (DIFF V2) * 3`.
      - Positive & negative cross-attention over `(M_pos, T)` and `(M_neg, T * K)` tokens.
      - Multi-token `MaxSim` + `SkipVeto` pairwise contractions `B * C * (M_pos + M_neg) * K * d_section`.
    """
    B = int(batch_size)
    T = int(hist_len)
    C = int(n_candidates)
    K = int(cfg.temporal_k)
    D = int(cfg.d_model)
    Ds = int(cfg.d_section)
    H = int(cfg.n_heads)
    Dh = D // H

    raw_sec_dim = (
        cfg.n_streams * cfg.compact_dim
        + cfg.n_stems_gate
        + cfg.trajectory_dim
        + 1
        + cfg.dynamics_dim
        + cfg.global_acoustic_dim
    )
    tok_params = raw_sec_dim * D + D * D + D * Ds
    tok_flops = 6.0 * float(B * (T + C) * K) * float(tok_params)

    # Causal DIFF V2 history blocks (2x Q/K projections + 2x SDPA)
    block_proj_params = (4 * D * D + 2 * D * D) + 3 * D * cfg.ffn_dim
    hist_proj_flops = 6.0 * float(cfg.n_layers) * float(B * T) * float(block_proj_params)
    # Two SDPA calls in DIFF V2 (forward + backward ~3x)
    hist_attn_flops = 3.0 * float(cfg.n_layers) * 2.0 * (4.0 * float(B * H * T * T * Dh))

    # Cross-attention blocks (pos + neg)
    pos_cross_flops = (
        6.0 * float(cfg.n_pos_cross_layers) * float(B * (cfg.n_pos_queries + T)) * float(block_proj_params // 2)
        + 3.0 * float(cfg.n_pos_cross_layers) * 2.0 * (4.0 * float(B * H * cfg.n_pos_queries * T * Dh))
    )
    neg_cross_flops = (
        6.0 * float(cfg.n_neg_cross_layers) * float(B * (cfg.n_neg_queries + T * K)) * float(block_proj_params // 2)
        + 3.0 * float(cfg.n_neg_cross_layers) * 2.0 * (4.0 * float(B * H * cfg.n_neg_queries * T * K * Dh))
    )

    # MaxSim + SkipVeto late interaction (forward + backward = 6 FLOPs/MAC)
    late_flops = 6.0 * float(B * C * (cfg.n_pos_queries + cfg.n_neg_queries) * K * Ds)

    total = tok_flops + hist_proj_flops + hist_attn_flops + pos_cross_flops + neg_cross_flops + late_flops
    if n_params is not None:
        # Sanity floor so total never underestimates standard dense 6*N*T_eff
        total = max(total, 6.0 * float(n_params) * float(B * max(T, 1)))
    return float(total)


def save_taste_checkpoint(
    path: str | Path,
    *,
    model: UserTasteTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    step: int = 0,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save deterministic checkpoint with model config, weights, optimizer, scheduler, and RNG states."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    payload: dict[str, Any] = {
        "schema_version": "taste_xfmr_ckpt_v1",
        "step": int(step),
        "model_cfg": raw_model.cfg.to_dict(),
        "model_state": raw_model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "extra": dict(extra or {}),
    }
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    torch.save(payload, tmp_p)
    tmp_p.replace(out_p)
    return out_p


def load_taste_checkpoint(
    path: str | Path,
    *,
    model: UserTasteTransformer,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load deterministic checkpoint and optionally restore Python/NumPy/Torch/CUDA RNG states."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if restore_rng:
        if ckpt.get("rng_python") is not None:
            random.setstate(ckpt["rng_python"])
        if ckpt.get("rng_numpy") is not None:
            np.random.set_state(ckpt["rng_numpy"])
        if ckpt.get("rng_torch") is not None:
            torch.set_rng_state(ckpt["rng_torch"].cpu())
        if torch.cuda.is_available() and ckpt.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
    return ckpt


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    w = max(1, int(warmup_steps))
    tot = max(w + 1, int(total_steps))
    floor = float(min_lr_ratio)

    def _lr_lambda(step: int) -> float:
        if step < w:
            return float(step + 1) / float(w)
        prog = min(1.0, float(step - w) / float(tot - w))
        return floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def make_synthetic_taste_batch(
    cfg: TasteXfmrConfig,
    *,
    batch_size: int = 8,
    hist_len: int = 16,
    n_candidates: int = 16,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> dict[str, Any]:
    """Deterministic synthetic batch generator for unit tests, dry-run validation, and preflight checks."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    B, T, C, K = int(batch_size), int(hist_len), int(n_candidates), int(cfg.temporal_k)
    dev = torch.device(device)

    def _randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)

    def _rand(*shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)

    hist_audio = TrackAudioFeatures(
        stream_compact=F.normalize(_randn(B, T, cfg.n_streams, K, cfg.compact_dim), dim=-1),
        trajectory=_randn(B, T, cfg.trajectory_dim) * 0.5,
        dynamics_16=_randn(B, T, cfg.dynamics_dim) * 0.5,
        stem_active=_rand(B, T, K, cfg.n_stems_gate),
    )
    cand_audio = TrackAudioFeatures(
        stream_compact=F.normalize(_randn(B, C, cfg.n_streams, K, cfg.compact_dim), dim=-1),
        trajectory=_randn(B, C, cfg.trajectory_dim) * 0.5,
        dynamics_16=_randn(B, C, cfg.dynamics_dim) * 0.5,
        stem_active=_rand(B, C, K, cfg.n_stems_gate),
    )

    comp = _rand(B, T).clamp(0.05, 1.0)
    # Guarantee every user has at least 1 skip event & 1 session boundary so every head gets live grads
    comp[:, 0] = 0.08
    comp[:, -1] = 0.95
    sess = torch.zeros((B, T), device=dev, dtype=dtype)
    sess[:, 0] = 1.0
    if T > 3:
        sess[:, T // 2] = 1.0

    hist_eng = ImplicitEngagement(
        completion_ratio=comp,
        play_count=(1.0 + 4.0 * _rand(B, T)),
        recency_sec=torch.linspace(86400.0, 60.0, T, dtype=torch.float32)
        .unsqueeze(0)
        .expand(B, T)
        .to(device=dev, dtype=dtype),
        delta_prev_sec=(30.0 + 600.0 * _rand(B, T)),
        session_boundary=sess,
    )
    hist_mask = torch.ones((B, T), device=dev, dtype=torch.bool)

    pos_mask = torch.zeros((B, C), device=dev, dtype=torch.bool)
    pos_mask[:, 0] = True
    skip_cand_mask = torch.zeros((B, C), device=dev, dtype=torch.bool)
    if C >= 2:
        skip_cand_mask[:, 1] = True

    return {
        "hist_audio": hist_audio,
        "hist_engagement": hist_eng,
        "hist_mask": hist_mask,
        "cand_audio": cand_audio,
        "pos_mask": pos_mask,
        "skip_cand_mask": skip_cand_mask,
    }


def run_taste_preflight_gate(
    *,
    model: UserTasteTransformer,
    criterion: TasteXfmrLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    step_fn: Callable[[], dict[str, float]],
    batch_size: int,
    hist_len: int,
    n_candidates: int,
    gpu_name: str = "CPU",
    preflight_cfg: TastePreflightConfig | None = None,
    manifest_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed `#550`-style 30s preflight gate: zero-leakage, NaN/dead-grad, resume parity & MFU."""
    pfc = preflight_cfg or TastePreflightConfig()
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.assert_no_item_id_tables()

    failures: list[str] = []
    report: dict[str, Any] = {
        "schema_version": "taste_xfmr_preflight_v1",
        "preset": raw_model.cfg.preset,
        "n_params": raw_model.param_count(),
        "gpu_name": gpu_name,
        "batch_size": int(batch_size),
        "hist_len": int(hist_len),
        "n_candidates": int(n_candidates),
        "min_mfu_pct": float(pfc.min_mfu_pct),
        "preflight_seconds": float(pfc.preflight_seconds),
    }

    with tempfile.TemporaryDirectory(prefix="taste_preflight_") as tmp_dir:
        tmp = Path(tmp_dir)
        init_ckpt = save_taste_checkpoint(
            tmp / "init_snapshot.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=0,
        )

        try:
            # 1. Zero-leakage manifest audit (fail-closed when manifest provided)
            if pfc.verify_zero_leakage and manifest_path is not None:
                mp = Path(manifest_path)
                if not mp.is_file():
                    failures.append(f"zero_leakage: missing packer manifest {mp}")
                else:
                    man = json.loads(mp.read_text(encoding="utf-8"))
                    audit = man.get("leakage_audit", {})
                    ok = (
                        bool(audit.get("zero_overlap_verified", False))
                        and int(audit.get("overlap_eval_users", -1)) == 0
                        and int(audit.get("overlap_eval_tracks", -1)) == 0
                    )
                    report["zero_leakage"] = {"passed": ok, "audit": audit}
                    if not ok:
                        failures.append(f"zero_leakage: manifest failed audit ({audit})")

            # 2. Warmup steps + finite loss + Gate 4 neural health (<5% dead grads)
            warm_losses: list[float] = []
            for _ in range(max(1, int(pfc.warmup_steps))):
                metrics = step_fn()
                lv = float(metrics.get("loss_total", float("nan")))
                if not math.isfinite(lv):
                    failures.append(f"nan_check: non-finite loss {lv}")
                    break
                warm_losses.append(lv)

            try:
                nh = assert_neural_health(
                    raw_model,
                    max_dead_grad_frac=float(pfc.max_dead_grad_frac),
                )
                report["neural_health"] = nh
            except Exception as exc:
                report["neural_health"] = {"passed": False, "error": str(exc)}
                failures.append(f"neural_health: {exc}")

            # 3. Deterministic checkpoint save + reload parity check
            if pfc.verify_checkpoint_resume and not failures:
                res_ckpt = save_taste_checkpoint(
                    tmp / "resume_probe.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=1,
                )
                ref_params = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
                step_a = step_fn()
                loss_a = float(step_a["loss_total"])

                load_taste_checkpoint(
                    res_ckpt,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    restore_rng=True,
                    map_location=next(raw_model.parameters()).device,
                )
                max_p_diff = max(
                    float((v.detach() - ref_params[k]).abs().max().item())
                    for k, v in raw_model.state_dict().items()
                )
                step_b = step_fn()
                loss_b = float(step_b["loss_total"])
                loss_diff = abs(loss_a - loss_b)
                resume_ok = (max_p_diff == 0.0) and (loss_diff <= 1e-4)
                report["checkpoint_resume"] = {
                    "passed": resume_ok,
                    "max_param_diff": max_p_diff,
                    "loss_a": loss_a,
                    "loss_b": loss_b,
                    "loss_diff": loss_diff,
                }
                if not resume_ok:
                    failures.append(
                        f"checkpoint_resume: max_param_diff={max_p_diff:.3e}, loss_diff={loss_diff:.3e}"
                    )

            # 4. Sustained MFU timing window
            is_cuda = next(raw_model.parameters()).is_cuda
            flops_per_step = estimate_taste_xfmr_step_flops(
                raw_model.cfg,
                batch_size=batch_size,
                hist_len=hist_len,
                n_candidates=n_candidates,
                n_params=raw_model.param_count(),
            )
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            measured = 0
            while measured < max(1, int(pfc.min_measured_steps)) or (
                is_cuda and (time.perf_counter() - t0) < float(pfc.preflight_seconds)
            ):
                m_out = step_fn()
                if not math.isfinite(float(m_out.get("loss_total", float("nan")))):
                    failures.append("mfu_window: non-finite loss during timing window")
                    break
                measured += 1
            if is_cuda:
                torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - t0, 1e-6)
            step_s = elapsed / float(max(measured, 1))
            achieved_tflops = (flops_per_step / step_s) / 1e12
            peak_tflops = get_gpu_peak_bf16_tflops(gpu_name, override=pfc.peak_tflops_override)
            mfu_pct = 100.0 * achieved_tflops / max(peak_tflops, 1e-6)
            enforce_mfu = is_cuda or bool(pfc.enforce_mfu_on_cpu)
            mfu_ok = (mfu_pct >= float(pfc.min_mfu_pct)) if enforce_mfu else True
            report["mfu"] = {
                "passed": mfu_ok,
                "enforced": enforce_mfu,
                "measured_steps": measured,
                "elapsed_s": round(elapsed, 4),
                "step_ms": round(step_s * 1000.0, 3),
                "flops_per_step": flops_per_step,
                "achieved_tflops": round(achieved_tflops, 4),
                "peak_tflops": peak_tflops,
                "mfu_pct": round(mfu_pct, 2),
            }
            if not mfu_ok:
                failures.append(
                    f"mfu_gate: achieved {mfu_pct:.2f}% < min_mfu_pct {pfc.min_mfu_pct:.2f}% on {gpu_name}"
                )
        finally:
            # Always restore pristine initial state before actual training begins
            load_taste_checkpoint(
                init_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                restore_rng=True,
                map_location=next(raw_model.parameters()).device,
            )

    report["passed"] = len(failures) == 0
    report["failures"] = failures
    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if failures:
        raise TastePreflightError("TasteXfmr preflight gate FAILED: " + " | ".join(failures))
    return report


def run_single_train_step(
    model: UserTasteTransformer,
    criterion: TasteXfmrLoss,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, Any],
    *,
    use_bf16: bool = True,
    grad_clip: float = 1.0,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> dict[str, float]:
    """Execute one clean forward/backward/step on a TasteXfmr batch."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    dev = next(model.parameters()).device
    amp_ctx = (
        torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
        if use_bf16 and dev.type in ("cuda", "cpu")
        else nullcontext()
    )
    with amp_ctx:
        out = model(
            batch["hist_audio"],
            batch["hist_engagement"],
            batch["hist_mask"],
            cand_audio=batch.get("cand_audio"),
            cand_sections=batch.get("cand_sections"),
        )
        loss, metrics = criterion(
            out,
            batch["pos_mask"],
            cand_valid_mask=batch.get("cand_valid_mask"),
            log_q_correction=batch.get("log_q_correction"),
            skip_cand_mask=batch.get("skip_cand_mask"),
        )
    loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return metrics


# ---------------------------------------------------------------------------
# Worker CLI (`python3 -m eigenrhythm.taste_xfmr.train`)
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Phase 9 Raw-Embedding User-Taste Transformer (#581).")
    p.add_argument("--preset", choices=("tiny", "base", "large"), default="base")
    p.add_argument("--shard-dir", type=str, default=None, help="Packed zero-leakage sequence shard directory.")
    p.add_argument("--work-dir", type=str, default="data/phase9_taste_xfmr")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hist-len", type=int, default=64)
    p.add_argument("--n-candidates", type=int, default=128)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--preflight-seconds", type=float, default=30.0)
    p.add_argument("--min-mfu-pct", type=float, default=35.0)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--hf-repo", type=str, default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-ckpt-prefix", type=str, default="phase9_taste_xfmr_checkpoints")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dry-run", action="store_true", help="CPU-only preflight + schema validation (0 CU).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mcfg = TasteXfmrConfig.from_preset(args.preset)
    model = UserTasteTransformer(mcfg)
    model.assert_no_item_id_tables()

    if args.dry_run:
        # Strictly CPU-only dry-run validation (never touches CUDA/ROCm or Colab)
        tiny_or_sel = copy.deepcopy(mcfg)
        b_sz = min(int(args.batch_size), 4)
        h_len = min(int(args.hist_len), 8)
        n_c = min(int(args.n_candidates), 8)
        opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=0.05)
        crit = TasteXfmrLoss()
        sched = build_cosine_warmup_scheduler(opt, warmup_steps=2, total_steps=10)
        batch = make_synthetic_taste_batch(
            tiny_or_sel, batch_size=b_sz, hist_len=h_len, n_candidates=n_c, device="cpu", seed=7
        )
        preflight = run_taste_preflight_gate(
            model=model,
            criterion=crit,
            optimizer=opt,
            scheduler=sched,
            step_fn=lambda: run_single_train_step(
                model, crit, opt, batch, use_bf16=True, grad_clip=1.0, scheduler=sched
            ),
            batch_size=b_sz,
            hist_len=h_len,
            n_candidates=n_c,
            gpu_name="CPU",
            preflight_cfg=TastePreflightConfig(
                preflight_seconds=0.5,
                min_measured_steps=2,
                warmup_steps=1,
                enforce_mfu_on_cpu=False,
                verify_zero_leakage=(args.shard_dir is not None),
            ),
            manifest_path=(Path(args.shard_dir) / "manifest.json") if args.shard_dir else None,
        )
        summary = {
            "dry_run": True,
            "preset": args.preset,
            "n_params": model.param_count(),
            "preflight_passed": preflight["passed"],
            "preflight": preflight,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    model = model.to(dev)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=0.05,
        fused=(dev.type == "cuda"),
    )
    sched = build_cosine_warmup_scheduler(opt, warmup_steps=int(args.warmup_steps), total_steps=int(args.steps))
    crit = TasteXfmrLoss()
    start_step = 0
    if args.resume_from:
        ck = load_taste_checkpoint(
            args.resume_from, model=model, optimizer=opt, scheduler=sched, restore_rng=True, map_location=dev
        )
        start_step = int(ck.get("step", 0))

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    # Fail-closed preflight before full training
    probe_batch = make_synthetic_taste_batch(
        mcfg,
        batch_size=int(args.batch_size),
        hist_len=int(args.hist_len),
        n_candidates=int(args.n_candidates),
        device=dev,
        seed=42,
    )
    run_taste_preflight_gate(
        model=model,
        criterion=crit,
        optimizer=opt,
        scheduler=sched,
        step_fn=lambda: run_single_train_step(
            model, crit, opt, probe_batch, use_bf16=(dev.type == "cuda"), grad_clip=1.0, scheduler=sched
        ),
        batch_size=int(args.batch_size),
        hist_len=int(args.hist_len),
        n_candidates=int(args.n_candidates),
        gpu_name=gpu_name,
        preflight_cfg=TastePreflightConfig(
            preflight_seconds=float(args.preflight_seconds),
            min_mfu_pct=float(args.min_mfu_pct),
            verify_zero_leakage=(args.shard_dir is not None),
        ),
        manifest_path=(Path(args.shard_dir) / "manifest.json") if args.shard_dir else None,
        report_path=work_dir / "preflight_report.json",
    )
    print(f"Preflight passed on {gpu_name}; ready from step {start_step}/{args.steps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
