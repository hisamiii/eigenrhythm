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
import os
import posixpath
import random
import tempfile
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from eigenrhythm.bench.eval_harness import (
    assert_neural_health,
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
    measure_latency_ms,
    run_hard_gates,
)
from eigenrhythm.device import (
    amp_device_type,
    is_tpu_device,
    is_xla_device,
    resolve_torch_device,
    tpu_available,
    tpu_hardware_info,
    tpu_sync,
    xla_sync,
)
from eigenrhythm.taste_xfmr.data_packer import (
    CATALOG_NAME_TO_ID,
    SPLIT_TRAIN,
    SPLIT_VAL,
    MemmapSequenceShardReader,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
    _sanitize_completion_ratio,
    catalog_table_from_buffers,
    register_catalog_table_buffers,
)

_INV_LN2: float = 1.0 / math.log(2.0)
DEFAULT_ON_DEVICE_CATALOG_MAX_BYTES: int = 8 * (1024 ** 3)

# Peak BF16 TFLOPS lookup aligned with `scripts/w3_train_worker.py` (`#550` / `#606`)
GPU_PEAK_BF16_TFLOPS: dict[str, float] = {
    "MI300X": 1307.4,
    "GFX942": 1307.4,
    "H200": 989.0,
    "H100": 989.0,
    "V6E-1": 918.0,
    "V6E1": 918.0,
    "V6E": 918.0,
    "TRILLIUM": 918.0,
    "RTX PRO 6000": 500.0,
    "G4": 500.0,
    "V5P": 459.0,
    "L40S": 362.0,
    "A100": 312.0,
    "V5E-1": 197.0,
    "V5E1": 197.0,
    "V5E": 197.0,
    "TPU": 197.0,
    "L4": 121.0,
    "RADEON 8060S": 59.4,
    "8060S": 59.4,
}


def _device_sync(device: torch.device | str) -> None:
    """Synchronize accelerator cleanly across CUDA, TorchTPU (`PrivateUse1`), and XLA."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif is_tpu_device(dev):
        tpu_sync(wait=True)
    elif is_xla_device(dev):
        xla_sync(wait=True)


def _amp_autocast_ctx(device: torch.device | str, use_bf16: bool):
    """Return BF16 autocast context supporting CUDA, TorchTPU (`tpu`), XLA, and CPU."""
    dev = torch.device(device)
    if bool(use_bf16) and dev.type in ("cuda", "tpu", "xla", "cpu"):
        return torch.amp.autocast(device_type=amp_device_type(dev), dtype=torch.bfloat16)
    return nullcontext()


def _resolve_accelerator_name(device: torch.device | str) -> str:
    dev = torch.device(device)
    if dev.type == "cuda":
        return torch.cuda.get_device_name(0)
    if is_tpu_device(dev) or is_xla_device(dev):
        return tpu_hardware_info(dev)[0]
    return "CPU"


def _is_accelerator_device(device: torch.device | str) -> bool:
    dev = torch.device(device)
    return dev.type in ("cuda", "tpu", "xla")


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
    """Composite loss directly optimizing calibrated `bits_per_play`, hard-neg ranking, and skip vetoes.

    When `return_metrics=False`, runs 100% branchless with zero `.item()` syncs and zero
    `torch._dynamo` graph breaks.
    """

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
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total loss and optional scalar diagnostics.

        Args:
          outputs: Dict returned by `UserTasteTransformer.forward(...)`.
          pos_mask: `(B, C)` boolean/float mask of positive target candidates.
          cand_valid_mask: Optional `(B, C)` boolean mask of valid candidate slots.
          log_q_correction: Optional `(B, C)` log sampling probabilities subtracted for exact
            sampled-softmax calibration (`logits - log_q_correction`).
          skip_cand_mask: Optional `(B, C)` boolean mask of skipped / skip-matching candidates
            for explicit skip-veto margin supervision.
          return_metrics: When `False`, skips `.item()` scalar extraction for zero-sync compiled steps.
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
        if return_metrics and not bool(active_rows.any().item()):
            raise ValueError("pos_mask contains zero valid positive targets in batch")

        # 1. Listwise / Sampled-Softmax Cross-Entropy (optimizes exact bits_per_play)
        # #727 / arXiv:2507.09331: LogQ correction applies strictly to NEGATIVE logits only,
        # never subtracting log_q from positive targets.
        adj_logits = (
            torch.where(pm, logits, logits - log_q_correction.float())
            if log_q_correction is not None
            else logits
        )
        masked_logits = adj_logits.masked_fill(~vm, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        pos_w = pm.float() / pos_cnt.clamp(min=1).float().unsqueeze(-1)
        row_nll = -(pos_w * log_probs.masked_fill(~pm, 0.0)).sum(dim=-1)
        active_f = active_rows.float()
        loss_listwise = (row_nll * active_f).sum() / active_f.sum().clamp(min=1.0)

        # 2. Hard-Negative InfoNCE over top-K highest-scoring negatives per user (branchless)
        neg_mask = vm & (~pm)
        if skip_cand_mask is not None:
            neg_mask = neg_mask | (skip_cand_mask.to(device=logits.device, dtype=torch.bool) & vm & (~pm))

        has_negs = neg_mask.any(dim=-1) & active_rows
        if c.w_hard_neg > 0.0 and C > 1:
            # P1-8: Mine hard negatives & compute 16-way hard-neg InfoNCE on unshifted `logits`
            # (not `adj_logits`), so explicit skips aren't penalized by -7.07 and the 16-way
            # softmax denominator isn't distorted by full-catalog importance weights.
            k_hard = min(int(c.hard_neg_k), max(1, C - 1))
            neg_scores_for_pick = logits.detach().masked_fill(~neg_mask, -1e9)
            hard_idx = torch.topk(neg_scores_for_pick, k=k_hard, dim=-1).indices  # (B, K_hard)
            hard_valid = torch.gather(neg_mask, 1, hard_idx)  # (B, K_hard)
            hard_logits = torch.gather(logits, 1, hard_idx).masked_fill(~hard_valid, -1e9)

            pos_logit_mean = (
                (logits * pm.float()).sum(dim=-1, keepdim=True)
                / pos_cnt.clamp(min=1).float().unsqueeze(-1)
            )
            hn_cat = torch.cat([pos_logit_mean, hard_logits], dim=-1)  # (B, 1 + K_hard)
            hn_logp = F.log_softmax(hn_cat, dim=-1)[:, 0]
            has_negs_f = has_negs.float()
            loss_hard_neg = ((-hn_logp) * has_negs_f).sum() / has_negs_f.sum().clamp(min=1.0)
        else:
            loss_hard_neg = logits.new_zeros(())

        # 3. Explicit Skip-Veto Ranking Margin Loss (branchless)
        has_skips = outputs["has_skips"].to(device=logits.device, dtype=torch.bool)
        if c.w_skip_veto > 0.0 and skip_cand_mask is not None:
            sm = skip_cand_mask.to(device=logits.device, dtype=torch.bool) & vm & (~pm)
            skip_rows = has_skips & active_rows & sm.any(dim=-1)
            skip_rows_f = skip_rows.float()
            sm_cnt = sm.sum(dim=-1).clamp(min=1).float()
            veto_pos = (veto_penalty * pm.float()).sum(dim=-1) / pos_cnt.clamp(min=1).float()
            veto_skip = (veto_penalty * sm.float()).sum(dim=-1) / sm_cnt
            veto_margin_loss = F.relu(float(c.skip_veto_margin) + veto_skip - veto_pos)
            pos_anchor = -veto_pos

            raw_pos = (raw_scores * pm.float()).sum(dim=-1) / pos_cnt.clamp(min=1).float()
            raw_skip = (raw_scores * sm.float()).sum(dim=-1) / sm_cnt
            score_margin_loss = F.relu(float(c.skip_score_margin) + raw_skip - raw_pos)

            skip_denom = skip_rows_f.sum().clamp(min=1.0)
            loss_skip_veto = (
                (
                    (
                        veto_margin_loss
                        + float(c.w_pos_veto_anchor) * pos_anchor
                        + 0.5 * score_margin_loss
                    )
                    * skip_rows_f
                ).sum()
                / skip_denom
            )
        else:
            loss_skip_veto = logits.new_zeros(())

        # 4. Multi-Query Non-Collapse Diversity Regularizer (branchless, no masked_select)
        # Audit2 P1-1: Also regularize Wave-0 `user_aspect_queries` `(B, M_pos, M_a, D_a)` per aspect!
        loss_div = logits.new_zeros(())
        if c.w_query_diversity > 0.0:
            div_terms: list[torch.Tensor] = []
            if "user_pos_queries" in outputs:
                q = outputs["user_pos_queries"].float()  # (B, M, D)
                M = q.shape[1]
                if M > 1:
                    gram = torch.bmm(q, q.transpose(1, 2))  # (B, M, M)
                    eye = torch.eye(M, device=q.device, dtype=torch.bool).unsqueeze(0)
                    off_pen = F.relu(gram.abs() - float(c.query_div_target_cos)).pow(2).masked_fill(eye, 0.0)
                    div_terms.append(off_pen.sum() / float(B * M * (M - 1)))
            if "user_aspect_queries" in outputs:
                qa = outputs["user_aspect_queries"].float()  # (B, M_pos, M_a, D_a)
                M_pos = int(qa.shape[1])
                M_a = int(qa.shape[2])
                if M_pos > 1 and M_a > 0:
                    qa_t = qa.transpose(1, 2).reshape(B * M_a, M_pos, -1)  # (B*M_a, M_pos, D_a)
                    gram_a = torch.bmm(qa_t, qa_t.transpose(1, 2))  # (B*M_a, M_pos, M_pos)
                    eye_a = torch.eye(M_pos, device=qa.device, dtype=torch.bool).unsqueeze(0)
                    off_pen_a = F.relu(gram_a.abs() - float(c.query_div_target_cos)).pow(2).masked_fill(eye_a, 0.0)
                    div_terms.append(off_pen_a.sum() / float(B * M_a * M_pos * (M_pos - 1)))
            if div_terms:
                loss_div = sum(div_terms) / float(len(div_terms))

        total = (
            float(c.w_listwise) * loss_listwise
            + float(c.w_hard_neg) * loss_hard_neg
            + float(c.w_skip_veto) * loss_skip_veto
            + float(c.w_query_diversity) * loss_div
        )
        if not return_metrics:
            return total, {}

        bits_per_play_train = float(loss_listwise.detach().item() * _INV_LN2)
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
        if "monotone_p_slope" in outputs:
            metrics["min_monotone_p_slope"] = float(outputs["monotone_p_slope"].detach().float().min().item())
        if "island_scores" in outputs:
            metrics["mean_island_score"] = float(outputs["island_scores"].detach().float().mean().item())
        if "hub_penalty" in outputs:
            metrics["mean_hub_penalty"] = float(outputs["hub_penalty"].detach().float().mean().item())
        return total, metrics


class TasteForwardLossModule(nn.Module):
    """Single-graph fused forward + `TasteXfmrLoss` wrapper for zero-sync `torch.compile(mode='default')`."""

    def __init__(self, model: UserTasteTransformer, criterion: TasteXfmrLoss):
        super().__init__()
        self.model = model
        self.criterion = criterion

    def forward(
        self,
        hist_stream_compact: torch.Tensor,
        hist_trajectory: torch.Tensor,
        hist_dynamics_16: torch.Tensor,
        hist_stem_active: torch.Tensor,
        cand_stream_compact: torch.Tensor,
        cand_trajectory: torch.Tensor,
        cand_dynamics_16: torch.Tensor,
        cand_stem_active: torch.Tensor,
        completion_ratio: torch.Tensor,
        play_count: torch.Tensor,
        recency_sec: torch.Tensor,
        delta_prev_sec: torch.Tensor,
        session_boundary: torch.Tensor,
        hist_mask: torch.Tensor,
        pos_mask: torch.Tensor,
        *,
        cand_valid_mask: torch.Tensor | None = None,
        log_q_correction: torch.Tensor | None = None,
        skip_cand_mask: torch.Tensor | None = None,
        hist_global_acoustic: torch.Tensor | None = None,
        cand_global_acoustic: torch.Tensor | None = None,
        hist_acoustic_mrl_emb: torch.Tensor | None = None,
        cand_acoustic_mrl_emb: torch.Tensor | None = None,
        hist_cf_emb: torch.Tensor | None = None,
        cand_cf_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hist_audio = TrackAudioFeatures(
            stream_compact=hist_stream_compact,
            trajectory=hist_trajectory,
            dynamics_16=hist_dynamics_16,
            stem_active=hist_stem_active,
            global_acoustic=hist_global_acoustic,
            acoustic_mrl_emb=hist_acoustic_mrl_emb,
            cf_emb=hist_cf_emb,
        )
        cand_audio = TrackAudioFeatures(
            stream_compact=cand_stream_compact,
            trajectory=cand_trajectory,
            dynamics_16=cand_dynamics_16,
            stem_active=cand_stem_active,
            global_acoustic=cand_global_acoustic,
            acoustic_mrl_emb=cand_acoustic_mrl_emb,
            cf_emb=cand_cf_emb,
        )
        hist_eng = ImplicitEngagement(
            completion_ratio=completion_ratio,
            play_count=play_count,
            recency_sec=recency_sec,
            delta_prev_sec=delta_prev_sec,
            session_boundary=session_boundary,
        )
        out = self.model(hist_audio, hist_eng, hist_mask, cand_audio=cand_audio)
        loss, _ = self.criterion(
            out,
            pos_mask,
            cand_valid_mask=cand_valid_mask,
            log_q_correction=log_q_correction,
            skip_cand_mask=skip_cand_mask,
            return_metrics=False,
        )
        return loss


class TasteIndexedForwardLossModule(nn.Module):
    """Single-graph fused in-HBM catalog gather + forward + `TasteXfmrLoss` wrapper.

    Holds frozen catalog embedding tables as `persistent=False` buffers (outside
    `UserTasteTransformer`, strictly `requires_grad=False`, excluded from checkpoints)
    so each step transfers only lightweight `int32`/`int64` index tensors over PCIe H2D
    and gathers audio features inside the compiled TPU/GPU graph with zero graph breaks.
    """

    uses_device_catalog: bool = True

    def __init__(
        self,
        model: UserTasteTransformer,
        criterion: TasteXfmrLoss,
        device_catalog: TrackAudioFeatures,
    ):
        super().__init__()
        self.model = model
        self.criterion = criterion
        register_catalog_table_buffers(self, device_catalog)

    def forward(
        self,
        hist_item_idx: torch.Tensor,
        cand_item_idx: torch.Tensor,
        completion_ratio: torch.Tensor,
        play_count: torch.Tensor,
        recency_sec: torch.Tensor,
        delta_prev_sec: torch.Tensor,
        session_boundary: torch.Tensor,
        hist_mask: torch.Tensor,
        pos_mask: torch.Tensor,
        *,
        cand_valid_mask: torch.Tensor | None = None,
        log_q_correction: torch.Tensor | None = None,
        skip_cand_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cat = catalog_table_from_buffers(self)
        hist_audio = cat.gather_leading(hist_item_idx)
        cand_audio = cat.gather_leading(cand_item_idx)
        hist_eng = ImplicitEngagement(
            completion_ratio=completion_ratio,
            play_count=play_count,
            recency_sec=recency_sec,
            delta_prev_sec=delta_prev_sec,
            session_boundary=session_boundary,
        )
        out = self.model(hist_audio, hist_eng, hist_mask, cand_audio=cand_audio)
        loss, _ = self.criterion(
            out,
            pos_mask,
            cand_valid_mask=cand_valid_mask,
            log_q_correction=log_q_correction,
            skip_cand_mask=skip_cand_mask,
            return_metrics=False,
        )
        return loss


def call_taste_forward_loss_module(
    step_mod: nn.Module,
    batch: dict[str, Any],
) -> torch.Tensor:
    """Invoke a raw or `torch.compile`-wrapped `TasteForwardLossModule` or `TasteIndexedForwardLossModule`."""
    raw_mod = getattr(step_mod, "_orig_mod", step_mod)
    eng: ImplicitEngagement = batch["hist_engagement"]
    if bool(getattr(raw_mod, "uses_device_catalog", False)):
        return step_mod(
            batch["hist_item_idx"],
            batch["cand_item_idx"],
            eng.completion_ratio,
            eng.play_count,
            eng.recency_sec,
            eng.delta_prev_sec,
            eng.session_boundary,
            batch["hist_mask"],
            batch["pos_mask"],
            cand_valid_mask=batch.get("cand_valid_mask"),
            log_q_correction=batch.get("log_q_correction"),
            skip_cand_mask=batch.get("skip_cand_mask"),
        )
    ha: TrackAudioFeatures = batch["hist_audio"]
    ca: TrackAudioFeatures = batch["cand_audio"]
    return step_mod(
        ha.stream_compact,
        ha.trajectory,
        ha.dynamics_16,
        ha.stem_active,
        ca.stream_compact,
        ca.trajectory,
        ca.dynamics_16,
        ca.stem_active,
        eng.completion_ratio,
        eng.play_count,
        eng.recency_sec,
        eng.delta_prev_sec,
        eng.session_boundary,
        batch["hist_mask"],
        batch["pos_mask"],
        cand_valid_mask=batch.get("cand_valid_mask"),
        log_q_correction=batch.get("log_q_correction"),
        skip_cand_mask=batch.get("skip_cand_mask"),
        hist_global_acoustic=ha.global_acoustic,
        cand_global_acoustic=ca.global_acoustic,
        hist_acoustic_mrl_emb=ha.acoustic_mrl_emb,
        cand_acoustic_mrl_emb=ca.acoustic_mrl_emb,
        hist_cf_emb=ha.cf_emb,
        cand_cf_emb=ca.cf_emb,
    )


def maybe_compile_taste_module(
    module: nn.Module,
    *,
    enable_compile: bool = True,
    compile_mode: str = "default",
    fullgraph: bool = False,
    backend: str | None = None,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Compile a TasteXfmr module with TorchTPU (`backend='tpu'`) or Inductor (`dynamic=False`)."""
    if not enable_compile or not hasattr(torch, "compile"):
        return module
    dev = torch.device(device) if device is not None else None
    if dev is not None and is_xla_device(dev):
        return module
    eff_backend = backend
    if eff_backend is None and dev is not None and is_tpu_device(dev):
        eff_backend = "tpu"
    if eff_backend is not None:
        return torch.compile(module, backend=str(eff_backend), dynamic=False, fullgraph=bool(fullgraph))
    return torch.compile(module, mode=str(compile_mode), dynamic=False, fullgraph=bool(fullgraph))


# ---------------------------------------------------------------------------
# Eval Harness Integration (`RankerPlugin` + Disjoint-Val Bits-per-Play)
# ---------------------------------------------------------------------------


def _slice_track_audio_leading(audio: TrackAudioFeatures, start: int, end: int) -> TrackAudioFeatures:
    """Slice leading batch/catalog dimension `[start:end]` preserving all `encoder_v2.2` heads + `cf_emb`."""
    return TrackAudioFeatures(
        stream_compact=audio.stream_compact[start:end],
        trajectory=audio.trajectory[start:end],
        dynamics_16=audio.dynamics_16[start:end],
        stem_active=audio.stem_active[start:end],
        global_acoustic=(
            audio.global_acoustic[start:end] if audio.global_acoustic is not None else None
        ),
        acoustic_mrl_emb=(
            audio.acoustic_mrl_emb[start:end] if audio.acoustic_mrl_emb is not None else None
        ),
        cf_emb=(audio.cf_emb[start:end] if audio.cf_emb is not None else None),
    )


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
                sub = _slice_track_audio_leading(cat_audio, start, end).to(device=dev, dtype=param_dtype)
                chunks.append(self.model.encode_candidates(sub))
            shared_cand_sec = torch.cat(chunks, dim=0)

        per_user_cand: TrackAudioFeatures | None = eval_ctx.get("cand_audio")
        if shared_cand_sec is None and per_user_cand is None:
            raise ValueError("eval_ctx must provide `catalog_audio`, `cand_sections`, or `cand_audio`")

        out_rows: list[np.ndarray] = []
        for start in range(0, n_users, self.batch_size):
            end = min(start + self.batch_size, n_users)
            ha = _slice_track_audio_leading(hist_audio, start, end).to(device=dev, dtype=param_dtype)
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
                ca = _slice_track_audio_leading(per_user_cand, start, end).to(device=dev, dtype=param_dtype)
                res = self.model(ha, he, hm, cand_audio=ca)
            out_rows.append(res["logits"].float().cpu().numpy())

        return np.concatenate(out_rows, axis=0).astype(np.float32)

    def latency_ms(self, eval_ctx: dict[str, Any]) -> float:
        n_u = int(eval_ctx["hist_mask"].shape[0])
        n_sub = min(n_u, 16)
        sub_ctx = dict(eval_ctx)
        ha: TrackAudioFeatures = eval_ctx["hist_audio"]
        he: ImplicitEngagement = eval_ctx["hist_engagement"]
        sub_ctx["hist_audio"] = _slice_track_audio_leading(ha, 0, n_sub)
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
            sub_ctx["cand_audio"] = _slice_track_audio_leading(ca, 0, n_sub)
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


DEFAULT_P9_HF_CKPT_PREFIX = "p9_tastexfmr_checkpoints"
_FORBIDDEN_P9_HF_PREFIXES: tuple[str, ...] = (
    "wave3_v2_checkpoints",
    "wave3_v22_checkpoints",
    "wave3_pack",
    "wave3_hygiene",
    "wave3_v2_teachers",
    "wave3_vocal_boost",
)


def validate_p9_hf_ckpt_prefix(hf_ckpt_prefix: str | None) -> str:
    """Enforce Phase 9 HF namespace isolation (rejects path traversal and reserved wave3 prefixes)."""
    raw = str(hf_ckpt_prefix or "").strip()
    if not raw or "\\" in raw:
        raise ValueError(f"hf_ckpt_prefix must be a clean non-empty POSIX path prefix, got {hf_ckpt_prefix!r}")
    norm = raw.strip("/")
    if not norm:
        raise ValueError("hf_ckpt_prefix must be a non-empty path prefix")
    raw_segments = norm.split("/")
    if any(seg in ("", ".", "..") for seg in raw_segments) or ".." in PurePosixPath(norm).parts:
        raise ValueError(
            f"Refusing path traversal or non-canonical segment in hf_ckpt_prefix={hf_ckpt_prefix!r}"
        )
    canonical = posixpath.normpath(norm)
    if canonical in (".", "..") or canonical.startswith("../") or canonical != norm:
        raise ValueError(
            f"Refusing non-canonical hf_ckpt_prefix={hf_ckpt_prefix!r} (normalized={canonical!r})"
        )
    low = canonical.lower()
    for bad in _FORBIDDEN_P9_HF_PREFIXES:
        if low == bad or low.startswith(f"{bad}/"):
            raise ValueError(
                f"Refusing to write Phase 9 TasteXfmr checkpoints to reserved prefix {canonical!r} "
                f"(collides with {bad!r}); use {DEFAULT_P9_HF_CKPT_PREFIX!r}."
            )
    return canonical


def assert_state_dict_finite(
    state_dict: dict[str, Any],
    *,
    label: str = "model_state",
) -> None:
    """Fail-closed check asserting every floating-point tensor in `state_dict` is strictly finite."""
    for name, val in state_dict.items():
        if isinstance(val, torch.Tensor) and val.is_floating_point():
            if not bool(torch.isfinite(val).all().item()):
                raise RuntimeError(
                    f"Fail-closed NaN/Inf guard triggered on {label}[{name!r}]: non-finite weights detected"
                )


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
    compile_mode: str = "default"
    compile_backend: str | None = None
    nan_check_every: int = 50
    seed: int = 42
    ema_decay: float = 0.999
    eval_every: int = 500
    eval_max_batches: int = 32
    ckpt_every: int = 1_000
    log_every: int = 50
    push_hf: bool = False
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_ckpt_prefix: str = DEFAULT_P9_HF_CKPT_PREFIX
    num_workers: int = 0
    catalog_on_device: bool | None = None
    catalog_on_device_max_gib: float = 8.0


# ---------------------------------------------------------------------------
# Catalog Audio Store, Packed-Shard Dataset & DataLoader
# ---------------------------------------------------------------------------


def _resample_chunks_chronological(arr: np.ndarray, target_k: int) -> np.ndarray:
    """Resample `(N, C, ...)` chronological chunk array to `(N, target_k, ...)` monotonically."""
    c_in = int(arr.shape[1])
    k = int(target_k)
    if c_in == k:
        return arr
    if c_in <= 1:
        reps = (1, k) + (1,) * (arr.ndim - 2)
        return np.tile(arr[:, :1], reps)
    pos = np.linspace(0.0, float(c_in - 1), num=k, dtype=np.float64)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, c_in - 1)
    alpha = (pos - lo).astype(np.float32)
    a_shape = (1, k) + (1,) * (arr.ndim - 2)
    alpha = alpha.reshape(a_shape)
    out = (1.0 - alpha) * arr[:, lo].astype(np.float32) + alpha * arr[:, hi].astype(np.float32)
    return out.astype(np.float32)


def _mean_l2_normalize_chunks(arr: np.ndarray) -> np.ndarray:
    """Mean-pool `(N, C, D)` (or pass `(N, D)`) and L2-normalize in fp32."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 3:
        x = x.mean(axis=1)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(norms > 1e-8, x / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


def validate_catalog_index_bounds(
    indices: np.ndarray | torch.Tensor,
    n_items: int,
    *,
    label: str = "indices",
) -> None:
    """Fail-closed CPU bounds check asserting every index lies in `[0, n_items)` (zero silent clamping)."""
    n_cap = int(n_items)
    if n_cap <= 0:
        raise ValueError(f"Fail-closed catalog bounds violation ({label}): n_items must be > 0, got {n_cap}")
    if isinstance(indices, torch.Tensor):
        if indices.numel() == 0:
            return
        if indices.device.type != "cpu":
            raise ValueError(
                f"validate_catalog_index_bounds({label}) must run on CPU before H2D transfer to avoid device sync"
            )
        min_v = int(indices.min().item())
        max_v = int(indices.max().item())
    else:
        arr = np.asarray(indices)
        if arr.size == 0:
            return
        min_v = int(arr.min())
        max_v = int(arr.max())
    if min_v < 0 or max_v >= n_cap:
        raise ValueError(
            f"Fail-closed catalog bounds violation ({label}): index out of range [0, {n_cap}) "
            f"(min={min_v}, max={max_v}). Increase --max-catalog-size or repack shards for this catalog."
        )


def resolve_batch_audio(
    batch: Mapping[str, Any],
    device_catalog: TrackAudioFeatures | None = None,
) -> tuple[TrackAudioFeatures, TrackAudioFeatures | None]:
    """Return `(hist_audio, cand_audio)` from a dense batch or gather on-device from `device_catalog`."""
    if "hist_audio" in batch:
        return batch["hist_audio"], batch.get("cand_audio")
    if device_catalog is None:
        raise ValueError(
            "Batch is index-only (missing 'hist_audio') but no on-device catalog table was provided"
        )
    if "hist_item_idx" not in batch:
        raise ValueError("Index-only batch is missing required 'hist_item_idx'")
    hist_audio = device_catalog.gather_leading(batch["hist_item_idx"])
    cand_audio = (
        device_catalog.gather_leading(batch["cand_item_idx"])
        if "cand_item_idx" in batch
        else None
    )
    return hist_audio, cand_audio


def should_use_catalog_on_device(
    store: CatalogAudioStore,
    device: torch.device | str,
    *,
    requested: bool | None = None,
    dtype: torch.dtype | None = None,
    max_gib: float = 8.0,
    include_cf: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Decide whether to keep `store` resident in TPU/GPU HBM and report exact byte footprint.

    Policy:
      - `requested=True` (`--catalog-on-device`): always enable.
      - `requested=False` (`--no-catalog-on-device`): always disable.
      - `requested=None` (auto): enable on TPU/XLA when estimated catalog bytes `< max_gib` GiB.
    """
    eff_dtype = store.gather_dtype if dtype is None else dtype
    est_bytes = store.estimate_bytes(dtype=eff_dtype, include_cf=include_cf)
    max_bytes = int(max(0.0, float(max_gib)) * float(1024 ** 3))
    is_tpu_like = is_tpu_device(device) or is_xla_device(device)
    if requested is False:
        enabled = False
        reason = "explicit_disabled"
    elif requested is True:
        enabled = True
        reason = "explicit_enabled" if est_bytes < max_bytes else "explicit_enabled_over_auto_limit"
    else:
        enabled = bool(is_tpu_like and est_bytes < max_bytes)
        if not is_tpu_like:
            reason = "auto_off_non_tpu"
        elif enabled:
            reason = "auto_tpu_under_limit"
        else:
            reason = "auto_tpu_over_limit"
    info = {
        "enabled": enabled,
        "reason": reason,
        "n_items": int(store.n_items),
        "dtype": str(eff_dtype).replace("torch.", ""),
        "estimated_bytes": int(est_bytes),
        "estimated_gib": round(float(est_bytes) / float(1024 ** 3), 4),
        "max_auto_gib": float(max_gib),
    }
    return enabled, info


class CatalogAudioStore:
    """Zero-copy/memmap-backed store of raw `encoder_v2` / `encoder_v2.2` item embeddings.

    Supports loading from:
      - A native `.npz` archive (`stream_compact`, `trajectory`, `dynamics_16`, `stem_active`,
        optional `global_acoustic`, `acoustic_mrl_emb`, `cf_emb`), OR
      - A `v2_suite` catalog `.npz` (`stream_mix`, `stream_stems`, `stem_active`, `dynamics`,
        `trajectory`, `mulan_emb`, `clap2_emb`, `mert_emb`, optional `acoustic_mrl_emb`, `cf_emb`), OR
      - A directory of `.npy` memmaps with native base names, OR
      - An in-memory `TrackAudioFeatures` bundle.
    """

    def __init__(
        self,
        *,
        stream_compact: np.ndarray | torch.Tensor,
        trajectory: np.ndarray | torch.Tensor,
        dynamics_16: np.ndarray | torch.Tensor,
        stem_active: np.ndarray | torch.Tensor,
        global_acoustic: np.ndarray | torch.Tensor | None = None,
        acoustic_mrl_emb: np.ndarray | torch.Tensor | None = None,
        clap2_l_emb: np.ndarray | torch.Tensor | None = None,
        cf_emb: np.ndarray | torch.Tensor | None = None,
        max_catalog_size: int | None = None,
        gather_dtype: torch.dtype = torch.float32,
    ):
        self.stream_compact = (
            stream_compact.detach().cpu().numpy() if isinstance(stream_compact, torch.Tensor) else stream_compact
        )
        self.trajectory = trajectory.detach().cpu().numpy() if isinstance(trajectory, torch.Tensor) else trajectory
        self.dynamics_16 = dynamics_16.detach().cpu().numpy() if isinstance(dynamics_16, torch.Tensor) else dynamics_16
        self.stem_active = stem_active.detach().cpu().numpy() if isinstance(stem_active, torch.Tensor) else stem_active
        self.global_acoustic = (
            global_acoustic.detach().cpu().numpy()
            if isinstance(global_acoustic, torch.Tensor)
            else global_acoustic
        )
        self.acoustic_mrl_emb = (
            acoustic_mrl_emb.detach().cpu().numpy()
            if isinstance(acoustic_mrl_emb, torch.Tensor)
            else acoustic_mrl_emb
        )
        self.clap2_l_emb = (
            clap2_l_emb.detach().cpu().numpy()
            if isinstance(clap2_l_emb, torch.Tensor)
            else clap2_l_emb
        )
        self.cf_emb = cf_emb.detach().cpu().numpy() if isinstance(cf_emb, torch.Tensor) else cf_emb
        self.gather_dtype = gather_dtype

        raw_n = int(self.stream_compact.shape[0])
        if (
            int(self.trajectory.shape[0]) != raw_n
            or int(self.dynamics_16.shape[0]) != raw_n
            or int(self.stem_active.shape[0]) != raw_n
        ):
            raise ValueError("CatalogAudioStore arrays must share identical leading item count N")

        if max_catalog_size is not None:
            cap = int(max_catalog_size)
            if cap <= 0:
                raise ValueError(f"max_catalog_size must be positive, got {cap}")
            if cap < raw_n:
                self.stream_compact = self.stream_compact[:cap]
                self.trajectory = self.trajectory[:cap]
                self.dynamics_16 = self.dynamics_16[:cap]
                self.stem_active = self.stem_active[:cap]
                if self.global_acoustic is not None:
                    self.global_acoustic = self.global_acoustic[:cap]
                if self.acoustic_mrl_emb is not None:
                    self.acoustic_mrl_emb = self.acoustic_mrl_emb[:cap]
                if self.clap2_l_emb is not None:
                    self.clap2_l_emb = self.clap2_l_emb[:cap]
                if self.cf_emb is not None:
                    self.cf_emb = self.cf_emb[:cap]
        self.n_items = int(self.stream_compact.shape[0])

    @classmethod
    def from_v2_npz(
        cls,
        path: str | Path,
        *,
        temporal_k: int = 6,
        include_global_heads: bool = True,
        include_acoustic_mrl: bool = True,
        include_cf: bool = True,
        max_catalog_size: int | None = None,
        gather_dtype: torch.dtype = torch.float32,
    ) -> CatalogAudioStore:
        """Load an `encoder_v2` / `encoder_v2.2` / `v2.3` catalog `.npz` into `CatalogAudioStore`."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"v2 catalog npz not found: {p}")
        cap = int(max_catalog_size) if max_catalog_size is not None else None
        if cap is not None and cap <= 0:
            raise ValueError(f"max_catalog_size must be positive, got {cap}")
        sl = slice(0, cap) if cap is not None else slice(None)
        with np.load(p, allow_pickle=False) as z:
            if "stream_compact" in z:
                return cls(
                    stream_compact=z["stream_compact"][sl].copy(),
                    trajectory=z["trajectory"][sl].copy(),
                    dynamics_16=z["dynamics_16"][sl].copy(),
                    stem_active=z["stem_active"][sl].copy(),
                    global_acoustic=z["global_acoustic"][sl].copy() if (include_global_heads and "global_acoustic" in z) else None,
                    acoustic_mrl_emb=z["acoustic_mrl_emb"][sl].copy() if (include_acoustic_mrl and "acoustic_mrl_emb" in z) else None,
                    clap2_l_emb=z["clap2_l_emb"][sl].copy() if "clap2_l_emb" in z else None,
                    cf_emb=z["cf_emb"][sl].copy() if (include_cf and "cf_emb" in z) else None,
                    gather_dtype=gather_dtype,
                )

            smix = np.asarray(z["stream_mix"][sl], dtype=np.float32)  # (N, C, 256)
            sstems = np.asarray(z["stream_stems"][sl], dtype=np.float32)  # (N, C, 4, 256)
            # Combine to (N, C, 5, 256) -> resample C -> K -> transpose to (N, 5, K, 256)
            combined = np.concatenate([smix[:, :, None, :], sstems], axis=2)  # (N, C, 5, 256)
            resampled = _resample_chunks_chronological(combined, temporal_k)  # (N, K, 5, 256)
            stream_compact = np.transpose(resampled, (0, 2, 1, 3)).astype(np.float16)  # (N, 5, K, 256)

            sa_raw = np.asarray(z["stem_active"][sl], dtype=np.float32)  # (N, C, 4)
            stem_active = _resample_chunks_chronological(sa_raw, temporal_k).astype(np.float16)  # (N, K, 4)

            dyn_raw = np.asarray(z["dynamics"][sl], dtype=np.float32)  # (N, C, 16) or (N, 16)
            dynamics_16 = (dyn_raw.mean(axis=1) if dyn_raw.ndim == 3 else dyn_raw).astype(np.float16)

            traj_raw = np.asarray(z["trajectory"][sl], dtype=np.float32)  # (N, C, 6) or (N, 6)
            trajectory = (traj_raw.mean(axis=1) if traj_raw.ndim == 3 else traj_raw).astype(np.float16)

            glob: np.ndarray | None = None
            if include_global_heads:
                parts = [_mean_l2_normalize_chunks(z[k][sl]) for k in ("mulan_emb", "clap2_emb", "mert_emb") if k in z]
                if parts:
                    glob = np.concatenate(parts, axis=-1).astype(np.float16)

            mrl: np.ndarray | None = None
            if include_acoustic_mrl and "acoustic_mrl_emb" in z:
                mrl = _mean_l2_normalize_chunks(z["acoustic_mrl_emb"][sl]).astype(np.float16)

            c2l: np.ndarray | None = None
            if "clap2_l_emb" in z:
                c2l = _mean_l2_normalize_chunks(z["clap2_l_emb"][sl]).astype(np.float16)

            cf: np.ndarray | None = None
            if include_cf and "cf_emb" in z:
                cf = _mean_l2_normalize_chunks(z["cf_emb"][sl]).astype(np.float16)

            return cls(
                stream_compact=stream_compact,
                trajectory=trajectory,
                dynamics_16=dynamics_16,
                stem_active=stem_active,
                global_acoustic=glob,
                acoustic_mrl_emb=mrl,
                clap2_l_emb=c2l,
                cf_emb=cf,
                gather_dtype=gather_dtype,
            )

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        temporal_k: int = 6,
        include_global_heads: bool = True,
        include_acoustic_mrl: bool = True,
        include_cf: bool = True,
        max_catalog_size: int | None = None,
        gather_dtype: torch.dtype = torch.float32,
    ) -> CatalogAudioStore:
        p = Path(path)
        if p.is_dir():
            glob_p = p / "global_acoustic.npy"
            mrl_p = p / "acoustic_mrl_emb.npy"
            c2l_p = p / "clap2_l_emb.npy"
            cf_p = p / "cf_emb.npy"
            return cls(
                stream_compact=np.load(p / "stream_compact.npy", mmap_mode="r"),
                trajectory=np.load(p / "trajectory.npy", mmap_mode="r"),
                dynamics_16=np.load(p / "dynamics_16.npy", mmap_mode="r"),
                stem_active=np.load(p / "stem_active.npy", mmap_mode="r"),
                global_acoustic=np.load(glob_p, mmap_mode="r") if (include_global_heads and glob_p.is_file()) else None,
                acoustic_mrl_emb=np.load(mrl_p, mmap_mode="r") if (include_acoustic_mrl and mrl_p.is_file()) else None,
                clap2_l_emb=np.load(c2l_p, mmap_mode="r") if c2l_p.is_file() else None,
                cf_emb=np.load(cf_p, mmap_mode="r") if (include_cf and cf_p.is_file()) else None,
                max_catalog_size=max_catalog_size,
                gather_dtype=gather_dtype,
            )
        if p.is_file():
            with np.load(p, allow_pickle=False) as z:
                if "stream_compact" not in z and "stream_mix" in z:
                    return cls.from_v2_npz(
                        p,
                        temporal_k=temporal_k,
                        include_global_heads=include_global_heads,
                        include_acoustic_mrl=include_acoustic_mrl,
                        include_cf=include_cf,
                        max_catalog_size=max_catalog_size,
                        gather_dtype=gather_dtype,
                    )
                cap = int(max_catalog_size) if max_catalog_size is not None else None
                if cap is not None and cap <= 0:
                    raise ValueError(f"max_catalog_size must be positive, got {cap}")
                sl = slice(0, cap) if cap is not None else slice(None)
                return cls(
                    stream_compact=z["stream_compact"][sl].copy(),
                    trajectory=z["trajectory"][sl].copy(),
                    dynamics_16=z["dynamics_16"][sl].copy(),
                    stem_active=z["stem_active"][sl].copy(),
                    global_acoustic=z["global_acoustic"][sl].copy() if (include_global_heads and "global_acoustic" in z) else None,
                    acoustic_mrl_emb=z["acoustic_mrl_emb"][sl].copy() if (include_acoustic_mrl and "acoustic_mrl_emb" in z) else None,
                    clap2_l_emb=z["clap2_l_emb"][sl].copy() if "clap2_l_emb" in z else None,
                    cf_emb=z["cf_emb"][sl].copy() if (include_cf and "cf_emb" in z) else None,
                    gather_dtype=gather_dtype,
                )
        raise FileNotFoundError(f"CatalogAudioStore path not found: {p}")

    @classmethod
    def from_track_audio_features(
        cls,
        audio: TrackAudioFeatures,
        *,
        max_catalog_size: int | None = None,
        gather_dtype: torch.dtype = torch.float32,
    ) -> CatalogAudioStore:
        return cls(
            stream_compact=audio.stream_compact,
            trajectory=audio.trajectory,
            dynamics_16=audio.dynamics_16,
            stem_active=audio.stem_active,
            global_acoustic=audio.global_acoustic,
            acoustic_mrl_emb=audio.acoustic_mrl_emb,
            clap2_l_emb=audio.clap2_l_emb,
            cf_emb=audio.cf_emb,
            max_catalog_size=max_catalog_size,
            gather_dtype=gather_dtype,
        )

    def estimate_bytes(
        self,
        dtype: torch.dtype | None = None,
        *,
        include_cf: bool = True,
    ) -> int:
        """Return exact byte footprint of all active catalog arrays when stored in `dtype`."""
        out_dt = self.gather_dtype if dtype is None else dtype
        elem_bytes = int(torch.empty((), dtype=out_dt).element_size())
        total_elems = (
            int(self.stream_compact.size)
            + int(self.trajectory.size)
            + int(self.dynamics_16.size)
            + int(self.stem_active.size)
        )
        if self.global_acoustic is not None:
            total_elems += int(self.global_acoustic.size)
        if self.acoustic_mrl_emb is not None:
            total_elems += int(self.acoustic_mrl_emb.size)
        if self.clap2_l_emb is not None:
            total_elems += int(self.clap2_l_emb.size)
        if include_cf and self.cf_emb is not None:
            total_elems += int(self.cf_emb.size)
        return int(total_elems * elem_bytes)

    def to_device_table(
        self,
        device: torch.device | str,
        *,
        dtype: torch.dtype | None = None,
        include_cf: bool = True,
        chunk_rows: int = 16_384,
    ) -> TrackAudioFeatures:
        """Stage the full catalog table onto `device` (e.g. TPU/GPU HBM) as non-trainable tensors.

        Converts in row chunks on CPU to avoid large fp32 peak allocations and read-only memmap
        warnings, then performs a single contiguous H2D copy per tensor onto `device`.
        """
        dev = torch.device(device) if isinstance(device, str) else device
        out_dt = self.gather_dtype if dtype is None else dtype
        step = max(1, int(chunk_rows))

        def _stage(arr: np.ndarray) -> torch.Tensor:
            n = int(arr.shape[0])
            out_shape = tuple(int(s) for s in arr.shape)
            if n <= step:
                buf = torch.from_numpy(np.array(arr, copy=True)).to(dtype=out_dt)
            else:
                buf = torch.empty(out_shape, dtype=out_dt)
                for s in range(0, n, step):
                    e = min(s + step, n)
                    buf[s:e].copy_(torch.from_numpy(np.array(arr[s:e], copy=True)).to(dtype=out_dt))
            return buf.to(device=dev, dtype=out_dt).detach().requires_grad_(False)

        return TrackAudioFeatures(
            stream_compact=_stage(self.stream_compact),
            trajectory=_stage(self.trajectory),
            dynamics_16=_stage(self.dynamics_16),
            stem_active=_stage(self.stem_active),
            global_acoustic=_stage(self.global_acoustic) if self.global_acoustic is not None else None,
            acoustic_mrl_emb=_stage(self.acoustic_mrl_emb) if self.acoustic_mrl_emb is not None else None,
            clap2_l_emb=_stage(self.clap2_l_emb) if self.clap2_l_emb is not None else None,
            cf_emb=_stage(self.cf_emb) if (include_cf and self.cf_emb is not None) else None,
        )

    def gather(
        self,
        indices: np.ndarray | torch.Tensor,
        *,
        include_cf: bool = True,
        dtype: torch.dtype | None = None,
    ) -> TrackAudioFeatures:
        idx = np.asarray(indices, dtype=np.int64)
        validate_catalog_index_bounds(idx, self.n_items, label="CatalogAudioStore.gather")
        out_dt = self.gather_dtype if dtype is None else dtype

        def _take(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.asarray(arr[idx], dtype=np.float32))
            return t.to(dtype=out_dt) if out_dt != torch.float32 else t

        return TrackAudioFeatures(
            stream_compact=_take(self.stream_compact),
            trajectory=_take(self.trajectory),
            dynamics_16=_take(self.dynamics_16),
            stem_active=_take(self.stem_active),
            global_acoustic=_take(self.global_acoustic) if self.global_acoustic is not None else None,
            acoustic_mrl_emb=_take(self.acoustic_mrl_emb) if self.acoustic_mrl_emb is not None else None,
            clap2_l_emb=_take(self.clap2_l_emb) if self.clap2_l_emb is not None else None,
            cf_emb=_take(self.cf_emb) if (include_cf and self.cf_emb is not None) else None,
        )


def save_catalog_audio_npz(path: str | Path, audio: TrackAudioFeatures, *, fp16: bool = True) -> Path:
    """Save raw `encoder_v2` / `encoder_v2.2` item catalog features to an `.npz` file."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    dt = np.float16 if fp16 else np.float32
    arrays: dict[str, np.ndarray] = {
        "stream_compact": audio.stream_compact.detach().cpu().numpy().astype(dt),
        "trajectory": audio.trajectory.detach().cpu().numpy().astype(dt),
        "dynamics_16": audio.dynamics_16.detach().cpu().numpy().astype(dt),
        "stem_active": audio.stem_active.detach().cpu().numpy().astype(dt),
    }
    if audio.global_acoustic is not None:
        arrays["global_acoustic"] = audio.global_acoustic.detach().cpu().numpy().astype(dt)
    if audio.acoustic_mrl_emb is not None:
        arrays["acoustic_mrl_emb"] = audio.acoustic_mrl_emb.detach().cpu().numpy().astype(dt)
    if audio.cf_emb is not None:
        arrays["cf_emb"] = audio.cf_emb.detach().cpu().numpy().astype(dt)
    tmp_p = out_p.with_suffix(".tmp.npz")
    np.savez(tmp_p, **arrays)
    tmp_p.replace(out_p)
    return out_p


class PackedTasteSequenceDataset(Dataset):
    """Zero-copy memmap PyTorch Dataset over packed zero-leakage user sequence shards."""

    def __init__(
        self,
        shard_dir: str | Path,
        catalog_store: CatalogAudioStore,
        *,
        split_id: int = SPLIT_TRAIN,
        hist_len: int = 64,
        n_candidates: int = 128,
        skip_threshold: float = 0.30,
        skip_dt_ratio: float = 0.40,
        default_track_dur_sec: float = 210.0,
        track_durations_sec: np.ndarray | None = None,
        blocked_track_indices: set[int] | None = None,
        catalog_name: str | None = None,
        seed: int = 42,
        index_only: bool = False,
    ):
        self.shard_root = Path(shard_dir)
        self.manifest_path = self.shard_root / "manifest.json"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Packed shard manifest.json missing at {self.manifest_path}")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        audit = self.manifest.get("leakage_audit", {})
        if not bool(audit.get("zero_overlap_verified", False)):
            raise TastePreflightError(f"Refusing to load unverified/leaked shard manifest: {audit}")

        active_catalogs = [str(c) for c in (self.manifest.get("active_catalogs") or [])]
        cat_name_to_id = {
            str(k): int(v)
            for k, v in (self.manifest.get("catalog_name_to_id") or CATALOG_NAME_TO_ID).items()
        }
        if len(active_catalogs) > 1 and catalog_name is None:
            raise ValueError(
                f"Multi-catalog shard manifest (active_catalogs={active_catalogs}) requires explicit "
                "catalog_name=... so track indices from distinct catalogs never collide against one CatalogAudioStore."
            )
        self.catalog_name: str | None = str(catalog_name) if catalog_name is not None else (
            active_catalogs[0] if len(active_catalogs) == 1 else None
        )
        self._target_catalog_id: int | None = None
        if catalog_name is not None:
            if active_catalogs and str(catalog_name) not in active_catalogs:
                raise ValueError(
                    f"Requested catalog_name={catalog_name!r} is not in manifest active_catalogs={active_catalogs}"
                )
            if str(catalog_name) not in cat_name_to_id:
                raise ValueError(
                    f"Requested catalog_name={catalog_name!r} missing from catalog_name_to_id={cat_name_to_id}"
                )
            self._target_catalog_id = int(cat_name_to_id[str(catalog_name)])

        self.index_only = bool(index_only)
        self.n_catalog_items = int(catalog_store.n_items)
        # Drop CatalogAudioStore reference in index_only mode so DataLoader workers never
        # pickle or pin the multi-GiB host catalog under spawn/fork.
        self.catalog: CatalogAudioStore | None = None if self.index_only else catalog_store
        self.split_id = int(split_id)
        self.hist_len = int(hist_len)
        self.n_candidates = int(n_candidates)
        self.skip_threshold = float(skip_threshold)
        self.skip_dt_ratio = float(skip_dt_ratio)
        self.default_track_dur_sec = float(default_track_dur_sec)
        self.track_durations_sec = (
            np.asarray(track_durations_sec, dtype=np.float32)
            if track_durations_sec is not None
            else None
        )
        self.seed = int(seed)
        self.epoch = 0

        self.readers: list[MemmapSequenceShardReader] = []
        self.index_map: list[tuple[int, int]] = []
        for s_idx, sm in enumerate(self.manifest.get("shards", [])):
            rd = MemmapSequenceShardReader(self.shard_root / "shards" / sm["shard_name"])
            self.readers.append(rd)
            splits = np.asarray(rd.user_split)
            if self._target_catalog_id is not None:
                if rd.user_catalog is None:
                    if len(active_catalogs) > 1:
                        raise ValueError(
                            f"Shard {sm['shard_name']} is missing user_catalog.npy required for multi-catalog filtering"
                        )
                    cat_ok = np.ones_like(splits, dtype=bool)
                else:
                    cat_ok = np.asarray(rd.user_catalog) == int(self._target_catalog_id)
                eligible_users = np.flatnonzero((splits == self.split_id) & cat_ok)
            else:
                eligible_users = np.flatnonzero(splits == self.split_id)
            u_ptr = rd.user_ptr
            h_idx_arr = rd.hist_item_idx
            t_ptr = rd.target_ptr
            t_idx_arr = rd.target_item_idx
            for u_idx in eligible_users:
                ui = int(u_idx)
                hs, he = int(u_ptr[ui]), int(u_ptr[ui + 1])
                if he > hs:
                    h_slice = np.asarray(h_idx_arr[hs:he], dtype=np.int64)
                    if np.any((h_slice < 0) | (h_slice >= self._catalog_n_items)):
                        raise ValueError(
                            f"Fail-closed catalog bounds violation in shard {sm['shard_name']} user={ui}: "
                            f"non-padding history item_idx out of range [0, {self._catalog_n_items}) "
                            f"(min={int(h_slice.min())}, max={int(h_slice.max())}). "
                            "Increase --max-catalog-size or repack shards for this catalog."
                        )
                ts, te = int(t_ptr[ui]), int(t_ptr[ui + 1])
                if te <= ts:
                    continue
                t_slice = np.asarray(t_idx_arr[ts:te], dtype=np.int64)
                if not np.any((t_slice >= 0) & (t_slice < self._catalog_n_items)):
                    continue
                self.index_map.append((s_idx, ui))

        # Build pool of valid non-blocked candidate track indices for negative sampling
        blocked = set(int(i) for i in (blocked_track_indices or set()))
        blocked_by_cat = self.manifest.get("blocked_catalog_track_indices_by_catalog")
        if self.catalog_name is not None and isinstance(blocked_by_cat, dict) and self.catalog_name in blocked_by_cat:
            blocked.update(int(i) for i in blocked_by_cat[self.catalog_name])
        else:
            manifest_blocked = self.manifest.get("blocked_catalog_track_indices")
            if manifest_blocked:
                blocked.update(int(i) for i in manifest_blocked)
        self.valid_neg_pool = np.asarray(
            [i for i in range(self._catalog_n_items) if i not in blocked],
            dtype=np.int64,
        )
        if self.valid_neg_pool.size == 0:
            raise ValueError("No valid non-blocked items available for candidate sampling")
        self._valid_neg_pool_set: set[int] = set(self.valid_neg_pool.tolist())

    @property
    def _catalog_n_items(self) -> int:
        return int(self.catalog.n_items) if self.catalog is not None else int(self.n_catalog_items)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def compute_train_pop_prior(self) -> np.ndarray:
        """Compute train-split item popularity counts strictly from `SPLIT_TRAIN` shards."""
        n_cat = self._catalog_n_items
        counts = np.ones(n_cat, dtype=np.float64)  # Laplace smoothing >= 1
        for rd in self.readers:
            splits = np.asarray(rd.user_split)
            if self._target_catalog_id is not None and rd.user_catalog is not None:
                user_rows = np.flatnonzero(
                    (splits == SPLIT_TRAIN) & (np.asarray(rd.user_catalog) == int(self._target_catalog_id))
                )
            else:
                user_rows = np.flatnonzero(splits == SPLIT_TRAIN)
            for u_idx in user_rows:
                hs, he = int(rd.user_ptr[u_idx]), int(rd.user_ptr[u_idx + 1])
                ts, te = int(rd.target_ptr[u_idx]), int(rd.target_ptr[u_idx + 1])
                h_it = np.asarray(rd.hist_item_idx[hs:he], dtype=np.int64)
                t_it = np.asarray(rd.target_item_idx[ts:te], dtype=np.int64)
                for arr in (h_it, t_it):
                    ok = (arr >= 0) & (arr < n_cat)
                    if np.any(ok):
                        np.add.at(counts, arr[ok], 1.0)
        return counts / float(counts.sum())

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s_idx, u_idx = self.index_map[idx]
        u = self.readers[s_idx].get_user(u_idx)

        # Take most recent `hist_len` causal history events and left-align with boolean `hist_mask`
        h_items_raw = u["hist_item_idx"][-self.hist_len :]
        h_comp_raw = u["hist_completion"][-self.hist_len :]
        h_plays_raw = u["hist_play_count"][-self.hist_len :]
        h_rec_raw = u["hist_recency_sec"][-self.hist_len :]
        h_dt_raw = u["hist_delta_prev_sec"][-self.hist_len :]
        h_sb_raw = u["hist_session_boundary"][-self.hist_len :]
        n_h = len(h_items_raw)

        T = self.hist_len
        h_items = np.zeros(T, dtype=np.int64)
        h_comp = np.zeros(T, dtype=np.float32)
        h_plays = np.zeros(T, dtype=np.float32)
        h_rec = np.zeros(T, dtype=np.float32)
        h_dt = np.zeros(T, dtype=np.float32)
        h_sb = np.zeros(T, dtype=np.float32)
        h_dur_prev = np.zeros(T, dtype=np.float32)
        h_mask = np.zeros(T, dtype=np.bool_)
        has_real_ts = bool(u.get("has_real_ts", False))
        n_cat = self._catalog_n_items
        if n_h > 0:
            if np.any((h_items_raw < 0) | (h_items_raw >= n_cat)):
                raise ValueError(
                    f"Fail-closed catalog bounds violation: history item_idx out of range [0, {n_cat}) "
                    f"(min={int(h_items_raw.min())}, max={int(h_items_raw.max())})"
                )
            h_items[:n_h] = h_items_raw
            h_comp[:n_h] = h_comp_raw
            h_plays[:n_h] = h_plays_raw
            h_rec[:n_h] = h_rec_raw
            h_dt[:n_h] = h_dt_raw
            h_sb[:n_h] = h_sb_raw.astype(np.float32)
            h_mask[:n_h] = True
            # Populate previous-track duration strictly for real-timestamp intra-session
            # transitions with dt > 0 (t >= 1); leaves t=0 and timestamp-free sequences at 0.0
            # so is_implicit_skip never triggers on synthetic/timestamp-free histories.
            if has_real_ts and n_h >= 2:
                for t_pos in range(1, n_h):
                    if float(h_dt[t_pos]) > 0.0 and float(h_sb[t_pos]) < 0.5:
                        prev_it = int(h_items[t_pos - 1])
                        if self.track_durations_sec is not None and 0 <= prev_it < len(self.track_durations_sec):
                            dur_v = float(self.track_durations_sec[prev_it])
                        else:
                            dur_v = float(self.default_track_dur_sec)
                        if math.isfinite(dur_v) and dur_v > 0.0:
                            h_dur_prev[t_pos] = dur_v

        # Assemble candidate pool: positives + explicit skip-veto negatives + sampled negatives
        C = self.n_candidates
        tgt_items = [int(i) for i in u["target_item_idx"] if 0 <= int(i) < n_cat]
        all_tgt_set = set(tgt_items)
        # Never fabricate a fake positive when tgt_items is empty; leave pos_list empty so loss masks the row
        if tgt_items:
            max_pos = max(1, min(len(tgt_items), max(1, C // 4)))
            pos_list = list(dict.fromkeys(tgt_items[:max_pos]))
        else:
            pos_list = []

        # Full set of items seen in the user's complete or truncated causal history
        seen_hist_set = {
            int(it) for it in u["hist_item_idx"] if 0 <= int(it) < n_cat
        } | {int(it) for it in h_items[:n_h]}

        # Any skipped track in history provides direct skip-veto candidate supervision
        skipped_hist = [
            int(it)
            for it, comp in zip(h_items[:n_h], h_comp[:n_h])
            if float(comp) < self.skip_threshold and int(it) not in all_tgt_set
        ]
        skip_list = list(dict.fromkeys(skipped_hist))[: max(0, min(2, C - len(pos_list)))]

        # Implicitly skipped history items (real-timestamp transitions 0 < dt[t] < skip_dt_ratio * dur_prev[t],
        # attributed to t-1) are also surfaced as non-positive candidates so DPO's is_implicit_skip
        # miner sees them on real batches without polluting SFT skip_cand_mask.
        imp_skip_hist: list[int] = []
        if has_real_ts and n_h >= 2:
            skip_set_cur = set(skip_list)
            for t_pos in range(1, n_h):
                dur_v = float(h_dur_prev[t_pos])
                dt_v = float(h_dt[t_pos])
                if dur_v > 0.0 and 0.0 < dt_v < self.skip_dt_ratio * dur_v:
                    prev_it = int(h_items[t_pos - 1])
                    if prev_it not in all_tgt_set and prev_it not in skip_set_cur:
                        imp_skip_hist.append(prev_it)
        imp_skip_list = list(dict.fromkeys(imp_skip_hist))[
            : max(0, min(2, C - len(pos_list) - len(skip_list)))
        ]

        # Exclude ALL user targets (including overflow beyond max_pos), ALL history items, and skips
        # so sampled negatives never produce false negatives.
        base_excluded = all_tgt_set | seen_hist_set | set(skip_list) | set(imp_skip_list)
        used = set(base_excluded)

        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 97 + self.split_id * 17)
        n_needed = max(0, C - len(pos_list) - len(skip_list) - len(imp_skip_list))
        neg_list: list[int] = []
        if n_needed > 0:
            # Sample quickly without replacement where possible
            pool = self.valid_neg_pool
            draw_n = min(len(pool), n_needed + len(used) + 8)
            if draw_n > 0:
                draw = rng.choice(pool, size=draw_n, replace=False)
                for d in draw:
                    di = int(d)
                    if di not in used:
                        used.add(di)
                        neg_list.append(di)
                        if len(neg_list) >= n_needed:
                            break
            if len(neg_list) < n_needed:
                # Exact fallback strictly over eligible non-excluded items (never hist/tgt false negatives)
                excl_arr = np.fromiter(used, dtype=np.int64, count=len(used)) if used else np.empty(0, dtype=np.int64)
                rem_pool = pool[~np.isin(pool, excl_arr)] if excl_arr.size > 0 else pool
                if rem_pool.size > 0:
                    take = min(n_needed - len(neg_list), int(rem_pool.size))
                    extra = rng.choice(rem_pool, size=take, replace=False)
                    for d in extra:
                        di = int(d)
                        used.add(di)
                        neg_list.append(di)

        # Initialize candidate padding slots with a valid non-blocked index (masked out by cand_valid_mask=False)
        # so blocked catalog track 0 is never referenced or gathered even in padded slots.
        pad_cand_idx = int(self.valid_neg_pool[0])
        cand_items = np.full(C, pad_cand_idx, dtype=np.int64)
        pos_mask = np.zeros(C, dtype=np.bool_)
        skip_cand_mask = np.zeros(C, dtype=np.bool_)
        cand_valid_mask = np.zeros(C, dtype=np.bool_)
        log_q_corr = np.zeros(C, dtype=np.float32)

        cur = 0
        for it in pos_list:
            cand_items[cur] = it
            pos_mask[cur] = True
            cand_valid_mask[cur] = True
            log_q_corr[cur] = 0.0  # deterministic inclusion (q = 1)
            cur += 1
        for it in skip_list:
            cand_items[cur] = it
            skip_cand_mask[cur] = True
            cand_valid_mask[cur] = True
            log_q_corr[cur] = 0.0  # deterministic inclusion (q = 1)
            cur += 1
        for it in imp_skip_list:
            cand_items[cur] = it
            cand_valid_mask[cur] = True
            log_q_corr[cur] = 0.0  # deterministic inclusion (q = 1)
            cur += 1
        n_neg_actual = min(len(neg_list), C - cur)
        if n_neg_actual > 0:
            n_excl_in_pool = sum(1 for it in base_excluded if it in self._valid_neg_pool_set)
            m_elig = max(n_neg_actual, int(self.valid_neg_pool.size) - n_excl_in_pool)
            neg_log_q = float(math.log(float(n_neg_actual) / float(m_elig)))
            for it in neg_list[:n_neg_actual]:
                cand_items[cur] = it
                cand_valid_mask[cur] = True
                log_q_corr[cur] = neg_log_q
                cur += 1

        # Mark any candidate track already seen in the user's full or truncated causal history
        seen_cand_mask = np.asarray(
            [bool(cand_valid_mask[j] and int(cand_items[j]) in seen_hist_set) for j in range(C)],
            dtype=np.bool_,
        )

        # Fail-closed CPU bounds check on both history and candidate indices before gather/H2D
        validate_catalog_index_bounds(h_items, n_cat, label="hist_item_idx")
        validate_catalog_index_bounds(cand_items, n_cat, label="cand_item_idx")

        if self.index_only:
            idx_np_dtype = np.int32 if n_cat <= (2**31 - 1) else np.int64
            h_idx_t = torch.from_numpy(h_items.astype(idx_np_dtype, copy=False))
            c_idx_t = torch.from_numpy(cand_items.astype(idx_np_dtype, copy=False))
        else:
            h_idx_t = torch.from_numpy(h_items)
            c_idx_t = torch.from_numpy(cand_items)

        sample: dict[str, Any] = {
            "hist_item_idx": h_idx_t,
            "hist_engagement": ImplicitEngagement(
                completion_ratio=torch.from_numpy(h_comp),
                play_count=torch.from_numpy(h_plays),
                recency_sec=torch.from_numpy(h_rec),
                delta_prev_sec=torch.from_numpy(h_dt),
                session_boundary=torch.from_numpy(h_sb),
            ),
            "hist_mask": torch.from_numpy(h_mask),
            "hist_dt_sec": torch.from_numpy(h_dt),
            "hist_dur_prev_sec": torch.from_numpy(h_dur_prev),
            "cand_item_idx": c_idx_t,
            "pos_mask": torch.from_numpy(pos_mask),
            "cand_valid_mask": torch.from_numpy(cand_valid_mask),
            "skip_cand_mask": torch.from_numpy(skip_cand_mask),
            "seen_cand_mask": torch.from_numpy(seen_cand_mask),
            "log_q_correction": torch.from_numpy(log_q_corr),
        }
        if not self.index_only:
            assert self.catalog is not None
            sample["hist_audio"] = self.catalog.gather(h_items)
            sample["cand_audio"] = self.catalog.gather(cand_items)
        return sample


def collate_taste_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate per-user `PackedTasteSequenceDataset` samples (dense audio or index-only) into a batch dict."""
    def _stack_audio(key: str) -> TrackAudioFeatures:
        items = [s[key] for s in samples]
        has_g = items[0].global_acoustic is not None
        has_mrl = items[0].acoustic_mrl_emb is not None
        has_cf = items[0].cf_emb is not None
        return TrackAudioFeatures(
            stream_compact=torch.stack([a.stream_compact for a in items], dim=0),
            trajectory=torch.stack([a.trajectory for a in items], dim=0),
            dynamics_16=torch.stack([a.dynamics_16 for a in items], dim=0),
            stem_active=torch.stack([a.stem_active for a in items], dim=0),
            global_acoustic=torch.stack([a.global_acoustic for a in items], dim=0) if has_g else None,
            acoustic_mrl_emb=torch.stack([a.acoustic_mrl_emb for a in items], dim=0) if has_mrl else None,
            cf_emb=torch.stack([a.cf_emb for a in items], dim=0) if has_cf else None,
        )

    engs = [s["hist_engagement"] for s in samples]
    out: dict[str, Any] = {
        "hist_engagement": ImplicitEngagement(
            completion_ratio=torch.stack([e.completion_ratio for e in engs], dim=0),
            play_count=torch.stack([e.play_count for e in engs], dim=0),
            recency_sec=torch.stack([e.recency_sec for e in engs], dim=0),
            delta_prev_sec=torch.stack([e.delta_prev_sec for e in engs], dim=0),
            session_boundary=torch.stack([e.session_boundary for e in engs], dim=0),
        ),
        "hist_mask": torch.stack([s["hist_mask"] for s in samples], dim=0),
        "cand_item_idx": torch.stack([s["cand_item_idx"] for s in samples], dim=0),
        "pos_mask": torch.stack([s["pos_mask"] for s in samples], dim=0),
        "cand_valid_mask": torch.stack([s["cand_valid_mask"] for s in samples], dim=0),
        "skip_cand_mask": torch.stack([s["skip_cand_mask"] for s in samples], dim=0),
    }
    if "hist_audio" in samples[0]:
        out["hist_audio"] = _stack_audio("hist_audio")
    if "cand_audio" in samples[0]:
        out["cand_audio"] = _stack_audio("cand_audio")
    if "hist_item_idx" in samples[0]:
        out["hist_item_idx"] = torch.stack([s["hist_item_idx"] for s in samples], dim=0)
    if "hist_dt_sec" in samples[0]:
        out["hist_dt_sec"] = torch.stack([s["hist_dt_sec"] for s in samples], dim=0)
    if "hist_dur_prev_sec" in samples[0]:
        out["hist_dur_prev_sec"] = torch.stack([s["hist_dur_prev_sec"] for s in samples], dim=0)
    if "seen_cand_mask" in samples[0]:
        out["seen_cand_mask"] = torch.stack([s["seen_cand_mask"] for s in samples], dim=0)
    if "log_q_correction" in samples[0]:
        out["log_q_correction"] = torch.stack([s["log_q_correction"] for s in samples], dim=0)
    return out


def _move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
    *,
    catalog_n_items: int | None = None,
) -> dict[str, Any]:
    if catalog_n_items is not None:
        if "hist_item_idx" in batch and isinstance(batch["hist_item_idx"], torch.Tensor):
            if batch["hist_item_idx"].device.type == "cpu":
                validate_catalog_index_bounds(
                    batch["hist_item_idx"], catalog_n_items, label="hist_item_idx"
                )
        if "cand_item_idx" in batch and isinstance(batch["cand_item_idx"], torch.Tensor):
            if batch["cand_item_idx"].device.type == "cpu":
                validate_catalog_index_bounds(
                    batch["cand_item_idx"], catalog_n_items, label="cand_item_idx"
                )
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, (TrackAudioFeatures, ImplicitEngagement)):
            out[k] = v.to(device=device)
        elif isinstance(v, torch.Tensor):
            out[k] = v.to(device=device, non_blocking=(device.type == "cuda"))
        else:
            out[k] = v
    return out


def build_taste_dataloaders(
    shard_dir: str | Path,
    catalog_store: CatalogAudioStore,
    *,
    batch_size: int = 256,
    hist_len: int = 64,
    n_candidates: int = 128,
    skip_threshold: float = 0.30,
    blocked_track_indices: set[int] | None = None,
    catalog_name: str | None = None,
    num_workers: int = 0,
    seed: int = 42,
    drop_last_train: bool = False,
    index_only: bool = False,
) -> tuple[DataLoader, DataLoader | None, np.ndarray, dict[str, Any]]:
    """Build train & disjoint-val DataLoaders plus train-only item popularity prior."""
    train_ds = PackedTasteSequenceDataset(
        shard_dir,
        catalog_store,
        split_id=SPLIT_TRAIN,
        hist_len=hist_len,
        n_candidates=n_candidates,
        skip_threshold=skip_threshold,
        blocked_track_indices=blocked_track_indices,
        catalog_name=catalog_name,
        seed=seed,
        index_only=bool(index_only),
    )
    if len(train_ds) == 0:
        raise ValueError(f"Zero SPLIT_TRAIN users found in shard_dir={shard_dir}")
    val_ds = PackedTasteSequenceDataset(
        shard_dir,
        catalog_store,
        split_id=SPLIT_VAL,
        hist_len=hist_len,
        n_candidates=n_candidates,
        skip_threshold=skip_threshold,
        blocked_track_indices=blocked_track_indices,
        catalog_name=catalog_name,
        seed=seed + 10_000,
        index_only=bool(index_only),
    )
    pop_prior = train_ds.compute_train_pop_prior()

    eff_batch = min(int(batch_size), len(train_ds))
    train_loader = DataLoader(
        train_ds,
        batch_size=eff_batch,
        shuffle=True,
        drop_last=bool(drop_last_train and len(train_ds) >= eff_batch),
        num_workers=int(num_workers),
        collate_fn=collate_taste_batch,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=min(int(batch_size), len(val_ds)),
            shuffle=False,
            drop_last=False,
            num_workers=0,  # Never fork extra workers mid-training after CUDA/ROCm context init
            collate_fn=collate_taste_batch,
        )
        if len(val_ds) > 0
        else None
    )
    return train_loader, val_loader, pop_prior, train_ds.manifest


# ---------------------------------------------------------------------------
# Exponential Moving Average (`TasteModelEMA`) & Optional HF Checkpoint Push
# ---------------------------------------------------------------------------


class TasteModelEMA:
    """Unwrapped FP32 Exponential Moving Average using vectorized `_foreach_lerp_`."""

    def __init__(self, model: UserTasteTransformer, decay: float = 0.999):
        self.decay = float(decay)
        raw = getattr(model, "_orig_mod", model)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in raw.state_dict().items()
        }
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: UserTasteTransformer) -> None:
        self.num_updates += 1
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        weight = 1.0 - float(eff_decay)
        raw = getattr(model, "_orig_mod", model)

        groups: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        nonfloat: list[tuple[str, torch.Tensor]] = []
        for k, v in raw.state_dict().items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().float().clone() if v.is_floating_point() else v.detach().clone()
                continue
            dst = self.shadow[k]
            if not v.is_floating_point():
                nonfloat.append((k, v.detach()))
                continue
            src = v.detach().to(device=dst.device, dtype=dst.dtype)
            gk = (dst.device, dst.dtype)
            if gk not in groups:
                groups[gk] = ([], [])
            groups[gk][0].append(dst)
            groups[gk][1].append(src)

        for (g_dev, _g_dt), (dsts, srcs) in groups.items():
            if not dsts:
                continue
            if g_dev.type in ("tpu", "xla"):
                for dst_t, src_t in zip(dsts, srcs):
                    dst_t.lerp_(src_t, weight)
            else:
                torch._foreach_lerp_(dsts, srcs, weight)
        for k, src in nonfloat:
            self.shadow[k].copy_(src.to(device=self.shadow[k].device))

    @contextmanager
    def apply_to(self, model: UserTasteTransformer):
        raw = getattr(model, "_orig_mod", model)
        backup = {k: v.detach().clone() for k, v in raw.state_dict().items()}
        try:
            raw.load_state_dict({k: v.to(device=backup[k].device, dtype=backup[k].dtype) for k, v in self.shadow.items()})
            yield raw
        finally:
            raw.load_state_dict(backup)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        self.shadow = {k: v.detach().clone() for k, v in state["shadow"].items()}


def push_checkpoint_to_hf(
    ckpt_path: str | Path,
    *,
    hf_repo: str,
    hf_ckpt_prefix: str,
    filename: str | None = None,
) -> str | None:
    """Incrementally push an atomic checkpoint file to HF dataset repo when `HF_TOKEN` is present."""
    clean_prefix = validate_p9_hf_ckpt_prefix(hf_ckpt_prefix)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        return None
    from huggingface_hub import HfApi

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found before HF upload: {p}")
    rel_name = filename or p.name
    path_in_repo = f"{clean_prefix}/{rel_name}"
    HfApi(token=token).upload_file(
        path_or_fileobj=str(p),
        path_in_repo=path_in_repo,
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return path_in_repo


@dataclass
class TastePreflightConfig:
    """Fail-closed preflight gate configuration (mirrors `#550` zero-waste discipline)."""

    preflight_seconds: float = 30.0
    min_mfu_pct: float = 35.0
    max_dead_grad_frac: float = 0.05
    min_measured_steps: int = 3
    warmup_steps: int = 2
    sync_every_steps: int = 8
    max_measured_steps: int = 64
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
        + cfg.acoustic_mrl_dim
        + cfg.cf_dim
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


def _state_to_cpu_for_save(obj: Any) -> Any:
    """Recursively detach and move tensors to CPU so TPU/XLA checkpoints are device-portable."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _state_to_cpu_for_save(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_state_to_cpu_for_save(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_state_to_cpu_for_save(v) for v in obj)
    return obj


def _get_tpu_rng_state() -> torch.Tensor | None:
    if not tpu_available():
        return None
    try:
        acc_rng = getattr(getattr(torch, "accelerator", None), "random", None)
        if acc_rng is not None and hasattr(acc_rng, "get_rng_state"):
            return acc_rng.get_rng_state().detach().cpu()
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "get_rng_state"):
            return tpu_mod.get_rng_state().detach().cpu()
    except Exception:
        return None
    return None


def _set_tpu_rng_state(state: Any) -> None:
    if state is None or not tpu_available():
        return
    try:
        st = state.detach().cpu() if isinstance(state, torch.Tensor) else state
        acc_rng = getattr(getattr(torch, "accelerator", None), "random", None)
        if acc_rng is not None and hasattr(acc_rng, "set_rng_state"):
            acc_rng.set_rng_state(st)
            return
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "set_rng_state"):
            tpu_mod.set_rng_state(st)
    except Exception:
        pass


def save_taste_checkpoint(
    path: str | Path,
    *,
    model: UserTasteTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ema: TasteModelEMA | None = None,
    step: int = 0,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save deterministic atomic checkpoint with fail-closed NaN/Inf guard on model & EMA weights."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    dev = next(raw_model.parameters()).device
    _device_sync(dev)
    model_state = raw_model.state_dict()
    assert_state_dict_finite(model_state, label="model_state")
    ema_state = ema.state_dict() if ema is not None else None
    if ema_state is not None and isinstance(ema_state.get("shadow"), dict):
        assert_state_dict_finite(ema_state["shadow"], label="ema_state.shadow")
    on_tpu_or_xla = is_tpu_device(dev) or is_xla_device(dev)
    payload: dict[str, Any] = {
        "schema_version": "taste_xfmr_ckpt_v1",
        "step": int(step),
        "model_cfg": raw_model.cfg.to_dict(),
        "model_state": _state_to_cpu_for_save(model_state) if on_tpu_or_xla else model_state,
        "ema_state": _state_to_cpu_for_save(ema_state) if (on_tpu_or_xla and ema_state is not None) else ema_state,
        "optimizer_state": _state_to_cpu_for_save(optimizer.state_dict()) if on_tpu_or_xla else optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_tpu": _get_tpu_rng_state(),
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
    ema: TasteModelEMA | None = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load deterministic checkpoint and optionally restore EMA and Python/NumPy/Torch/CUDA/TPU RNG states."""
    target_dev = torch.device(map_location) if isinstance(map_location, (str, torch.device)) else torch.device("cpu")
    load_loc: str | torch.device = "cpu" if target_dev.type in ("tpu", "xla") else map_location
    ckpt = torch.load(Path(path), map_location=load_loc, weights_only=False)
    raw_model = getattr(model, "_orig_mod", model)
    model_dev = next(raw_model.parameters()).device
    raw_model.load_state_dict(ckpt["model_state"])
    if ema is not None and ckpt.get("ema_state") is not None:
        ema.load_state_dict(ckpt["ema_state"])
        if model_dev.type != "cpu":
            ema.shadow = {k: v.to(device=model_dev) for k, v in ema.shadow.items()}
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if model_dev.type in ("tpu", "xla"):
            for st in optimizer.state.values():
                if isinstance(st, dict):
                    for sk, sv in st.items():
                        if isinstance(sv, torch.Tensor) and sk != "step":
                            st[sk] = sv.to(device=model_dev)
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    _device_sync(model_dev)
    if restore_rng:
        if ckpt.get("rng_python") is not None:
            random.setstate(ckpt["rng_python"])
        if ckpt.get("rng_numpy") is not None:
            np.random.set_state(ckpt["rng_numpy"])
        if ckpt.get("rng_torch") is not None:
            torch.set_rng_state(ckpt["rng_torch"].cpu())
        if torch.cuda.is_available() and ckpt.get("rng_cuda") is not None:
            cuda_states = [s.detach().cpu().to(dtype=torch.uint8) for s in ckpt["rng_cuda"]]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
            elif cuda_states:
                torch.cuda.set_rng_state(cuda_states[0])
        if ckpt.get("rng_tpu") is not None:
            _set_tpu_rng_state(ckpt["rng_tpu"])
    return ckpt


def build_taste_optimizer_param_groups(
    model: nn.Module,
    *,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Partition trainable parameters into standard AdamW decay (>=2D weights) vs no_decay (1D/0D norms, biases, scalars)."""
    raw = getattr(model, "_orig_mod", model)
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    no_decay_tokens = ("bias", "norm", "emb", "queries", "prototypes")
    for name, param in raw.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if param.ndim < 2 or any(tok in lname for tok in no_decay_tokens):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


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
        global_acoustic=(
            F.normalize(_randn(B, T, cfg.global_acoustic_dim), dim=-1)
            if int(cfg.global_acoustic_dim) > 0
            else None
        ),
        acoustic_mrl_emb=(
            F.normalize(_randn(B, T, cfg.acoustic_mrl_dim), dim=-1)
            if int(cfg.acoustic_mrl_dim) > 0
            else None
        ),
        cf_emb=(
            F.normalize(_randn(B, T, cfg.cf_dim), dim=-1)
            if int(cfg.cf_dim) > 0
            else None
        ),
    )
    cand_audio = TrackAudioFeatures(
        stream_compact=F.normalize(_randn(B, C, cfg.n_streams, K, cfg.compact_dim), dim=-1),
        trajectory=_randn(B, C, cfg.trajectory_dim) * 0.5,
        dynamics_16=_randn(B, C, cfg.dynamics_dim) * 0.5,
        stem_active=_rand(B, C, K, cfg.n_stems_gate),
        global_acoustic=(
            F.normalize(_randn(B, C, cfg.global_acoustic_dim), dim=-1)
            if int(cfg.global_acoustic_dim) > 0
            else None
        ),
        acoustic_mrl_emb=(
            F.normalize(_randn(B, C, cfg.acoustic_mrl_dim), dim=-1)
            if int(cfg.acoustic_mrl_dim) > 0
            else None
        ),
        cf_emb=(
            F.normalize(_randn(B, C, cfg.cf_dim), dim=-1)
            if int(cfg.cf_dim) > 0
            else None
        ),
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


def batch_has_skip_supervision(batch: Mapping[str, Any], skip_threshold: float) -> bool:
    """Return True iff at least one valid history event in `batch` triggers `SkipVetoHead` (`comp < skip_threshold`)."""
    eng = batch.get("hist_engagement")
    hm = batch.get("hist_mask")
    if eng is None or hm is None:
        return True
    comp_clean = _sanitize_completion_ratio(eng.completion_ratio)
    skip_mask = hm.to(device=comp_clean.device, dtype=torch.bool) & (comp_clean < float(skip_threshold))
    return bool(skip_mask.any().item())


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
    has_skip_supervision: bool | None = None,
    timed_step_fn: Callable[[], Any] | None = None,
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
            manifest_data: dict[str, Any] | None = None
            if manifest_path is not None and Path(manifest_path).is_file():
                manifest_data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            if pfc.verify_zero_leakage and manifest_path is not None:
                mp = Path(manifest_path)
                if manifest_data is None:
                    failures.append(f"zero_leakage: missing packer manifest {mp}")
                else:
                    audit = manifest_data.get("leakage_audit", {})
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

            eff_has_skip_sup = has_skip_supervision
            if eff_has_skip_sup is None and manifest_data is not None:
                counts = manifest_data.get("counts", {})
                if "total_real_skips" in counts or "total_synthetic_skips" in counts:
                    eff_has_skip_sup = (
                        int(counts.get("total_real_skips", 0)) + int(counts.get("total_synthetic_skips", 0))
                    ) > 0
            if eff_has_skip_sup is None:
                eff_has_skip_sup = True

            ignore_param_names: list[str] = []
            if not eff_has_skip_sup:
                ignore_param_names = [
                    name
                    for name, p in raw_model.named_parameters()
                    if p.requires_grad and name.startswith("skip_veto_head.")
                ]

            try:
                nh = assert_neural_health(
                    raw_model,
                    max_dead_grad_frac=float(pfc.max_dead_grad_frac),
                    ignore_param_names=ignore_param_names,
                )
                nh = dict(nh)
                nh["has_skip_supervision"] = bool(eff_has_skip_sup)
                nh["ignored_skip_veto_param_count"] = len(ignore_param_names)
                report["neural_health"] = nh
            except Exception as exc:
                report["neural_health"] = {
                    "passed": False,
                    "has_skip_supervision": bool(eff_has_skip_sup),
                    "ignored_skip_veto_param_count": len(ignore_param_names),
                    "error": str(exc),
                }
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

            # 4. Sustained MFU timing window (uses compiled zero-sync timed_step_fn when provided).
            # Properly brackets warmup + every async chunk with `_device_sync(dev)` (calling
            # `tpu_sync(wait=True)` on TorchTPU) so host dispatch never races ahead of device
            # execution and `elapsed` measures true steady-state device step wall-clock.
            dev = next(raw_model.parameters()).device
            is_accel = _is_accelerator_device(dev)
            bench_fn = timed_step_fn if timed_step_fn is not None else step_fn
            flops_per_step = estimate_taste_xfmr_step_flops(
                raw_model.cfg,
                batch_size=batch_size,
                hist_len=hist_len,
                n_candidates=n_candidates,
                n_params=raw_model.param_count(),
            )
            warmup_nonfinite = False
            if is_accel:
                _device_sync(dev)
            if timed_step_fn is not None:
                # Warm up once outside the timing window and sync before starting timed chunks
                # so XLA/TorchTPU/Inductor compilation + warmup step never bleed into MFU.
                _warm_out = bench_fn()
                if is_accel:
                    _device_sync(dev)
                if isinstance(_warm_out, torch.Tensor):
                    if not bool(torch.isfinite(_warm_out).item()):
                        warmup_nonfinite = True
                elif isinstance(_warm_out, Mapping) and "loss_tensor" in _warm_out:
                    if not bool(torch.isfinite(_warm_out["loss_tensor"]).item()):
                        warmup_nonfinite = True
                elif isinstance(_warm_out, Mapping) and "loss_total" in _warm_out:
                    if not math.isfinite(float(_warm_out["loss_total"])):
                        warmup_nonfinite = True
                if warmup_nonfinite:
                    failures.append("mfu_window: non-finite loss during compiled warmup")

            min_steps = max(1, int(pfc.min_measured_steps))
            max_steps = max(min_steps, int(pfc.max_measured_steps))
            sync_every = max(1, int(pfc.sync_every_steps))
            target_seconds = max(0.0, float(pfc.preflight_seconds))

            measured = 0
            sync_chunks = 0
            elapsed_raw = 0.0
            window_nonfinite = False
            if not warmup_nonfinite:
                while measured < max_steps and (
                    measured < min_steps or (is_accel and elapsed_raw < target_seconds)
                ):
                    chunk_steps = (
                        min(sync_every, max_steps - measured)
                        if is_accel
                        else max(1, min_steps - measured)
                    )
                    chunk_loss_accum: torch.Tensor | None = None
                    t_chunk0 = time.perf_counter()
                    for _ in range(chunk_steps):
                        m_out = bench_fn()
                        measured += 1
                        if isinstance(m_out, torch.Tensor):
                            lt = m_out.detach().float()
                            chunk_loss_accum = lt if chunk_loss_accum is None else (chunk_loss_accum + lt)
                        elif isinstance(m_out, Mapping) and "loss_tensor" in m_out and "loss_total" not in m_out:
                            lt = m_out["loss_tensor"].detach().float()
                            chunk_loss_accum = lt if chunk_loss_accum is None else (chunk_loss_accum + lt)
                        else:
                            if not math.isfinite(float(m_out.get("loss_total", float("nan")))):
                                failures.append("mfu_window: non-finite loss during timing window")
                                window_nonfinite = True
                                break
                    if is_accel:
                        _device_sync(dev)
                    dt_chunk = time.perf_counter() - t_chunk0
                    if not math.isfinite(dt_chunk) or dt_chunk < 0.0:
                        elapsed_raw = float("nan")
                        window_nonfinite = True
                        failures.append("mfu_gate: non-finite or negative timing interval")
                        break
                    elapsed_raw += dt_chunk
                    sync_chunks += 1
                    # Perform host finiteness check outside the timed bracket so `.item()` never
                    # skews steady-state step wall-clock, and reset accumulator per chunk.
                    if chunk_loss_accum is not None and not bool(torch.isfinite(chunk_loss_accum).item()):
                        failures.append("mfu_window: non-finite accumulated loss during zero-sync timing window")
                        window_nonfinite = True
                    if window_nonfinite:
                        break

            peak_tflops = get_gpu_peak_bf16_tflops(gpu_name, override=pfc.peak_tflops_override)
            enforce_mfu = is_accel or bool(pfc.enforce_mfu_on_cpu)
            if warmup_nonfinite or window_nonfinite or measured <= 0:
                elapsed = float(elapsed_raw) if math.isfinite(elapsed_raw) else float("nan")
                step_s = float("nan")
                achieved_tflops = 0.0
                mfu_pct = 0.0
                steps_per_sec = 0.0
                samples_per_sec = 0.0
                mfu_ok = False
            else:
                elapsed = max(float(elapsed_raw), 1e-6)
                step_s = elapsed / float(measured)
                achieved_tflops = (flops_per_step / step_s) / 1e12
                mfu_pct = 100.0 * achieved_tflops / max(peak_tflops, 1e-6)
                steps_per_sec = 1.0 / step_s
                samples_per_sec = float(batch_size) / step_s
                metrics_finite = (
                    math.isfinite(step_s)
                    and step_s > 0.0
                    and math.isfinite(achieved_tflops)
                    and math.isfinite(mfu_pct)
                )
                if not metrics_finite:
                    failures.append("mfu_gate: non-finite throughput/MFU measurement")
                    mfu_ok = False
                else:
                    mfu_ok = (mfu_pct >= float(pfc.min_mfu_pct)) if enforce_mfu else True
                    if not mfu_ok:
                        failures.append(
                            f"mfu_gate: achieved {mfu_pct:.2f}% < min_mfu_pct {pfc.min_mfu_pct:.2f}% on {gpu_name}"
                        )
            report["mfu"] = {
                "passed": mfu_ok,
                "enforced": enforce_mfu,
                "used_compiled_zero_sync": bool(timed_step_fn is not None),
                "measured_steps": measured,
                "sync_every_steps": sync_every,
                "max_measured_steps": max_steps,
                "sync_chunks": sync_chunks,
                "elapsed_s": round(elapsed, 4) if math.isfinite(elapsed) else None,
                "step_ms": round(step_s * 1000.0, 3) if math.isfinite(step_s) else None,
                "steps_per_sec": round(steps_per_sec, 3),
                "samples_per_sec": round(samples_per_sec, 2),
                "flops_per_step": flops_per_step,
                "achieved_tflops": round(achieved_tflops, 4),
                "peak_tflops": peak_tflops,
                "mfu_pct": round(mfu_pct, 2),
                "nonfinite_window": bool(warmup_nonfinite or window_nonfinite),
            }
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
    compiled_step_module: nn.Module | None = None,
    return_metrics: bool = True,
    device_catalog: TrackAudioFeatures | None = None,
) -> dict[str, Any]:
    """Execute one clean forward/backward/step on a TasteXfmr batch (zero `.item()` syncs when `return_metrics=False`)."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    dev = next(model.parameters()).device
    amp_ctx = _amp_autocast_ctx(dev, use_bf16)
    metrics: dict[str, Any] = {}
    raw_compiled = getattr(compiled_step_module, "_orig_mod", compiled_step_module) if compiled_step_module is not None else None
    can_use_compiled = (
        (not return_metrics)
        and (compiled_step_module is not None)
        and (
            (bool(getattr(raw_compiled, "uses_device_catalog", False)) and ("cand_item_idx" in batch))
            or ((not bool(getattr(raw_compiled, "uses_device_catalog", False))) and (batch.get("cand_audio") is not None))
        )
    )
    with amp_ctx:
        if can_use_compiled:
            assert compiled_step_module is not None
            loss = call_taste_forward_loss_module(compiled_step_module, batch)
        else:
            hist_audio, cand_audio = resolve_batch_audio(batch, device_catalog)
            out = model(
                hist_audio,
                batch["hist_engagement"],
                batch["hist_mask"],
                cand_audio=cand_audio,
                cand_sections=batch.get("cand_sections"),
            )
            loss, metrics = criterion(
                out,
                batch["pos_mask"],
                cand_valid_mask=batch.get("cand_valid_mask"),
                log_q_correction=batch.get("log_q_correction"),
                skip_cand_mask=batch.get("skip_cand_mask"),
                return_metrics=bool(return_metrics),
            )
    loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            float(grad_clip),
            foreach=(dev.type == "cuda"),
        )
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    if not return_metrics:
        return {"loss_tensor": loss.detach()}
    return metrics


def compute_null_safe_ranking_metrics(
    scores: np.ndarray,
    pos_mask: np.ndarray,
    cand_mask: np.ndarray | None = None,
    *,
    k_ndcg: int = 20,
    k_hit: int = 20,
    k_recall: int = 100,
) -> dict[str, Any]:
    """Null-sanity ranking metrics (`NDCG@20`, `Hit@20`, `Recall@100`, `MRR`, `ROC-AUC`).

    Enforces two critical anti-inflation invariants:
      1. **Fail-closed NaN/Inf guard**: if any valid candidate score is non-finite, returns
         `nonfinite_logits=True` with `ndcg@20=0.0, hit@20=0.0, recall@100=0.0, mrr=0.0, roc_auc=0.5`
         (a broken/NaN model can NEVER score `1.0`).
      2. **Exact midpoint / tie-group expectation**: equal scores (including constant/collapsed
         zero predictions where positives sit at index 0) receive exact midpoint ROC-AUC (`0.5000`)
         and exact uniform-random tie-group expected `NDCG@K`, `Hit@K`, `Recall@K`, and `MRR`,
         matching standard metrics identically whenever scores are untied.
    """
    sc = np.asarray(scores, dtype=np.float64)
    pm = np.asarray(pos_mask, dtype=bool)
    vm = np.ones_like(pm, dtype=bool) if cand_mask is None else np.asarray(cand_mask, dtype=bool)
    if sc.ndim != 2 or pm.shape != sc.shape or vm.shape != sc.shape:
        raise ValueError("scores, pos_mask, and cand_mask must share 2D shape (N_users, C)")

    n_users = sc.shape[0]
    if n_users == 0:
        return {
            "ndcg@20": 0.0,
            "hit@20": 0.0,
            "recall@100": 0.0,
            "mrr": 0.0,
            "roc_auc": 0.5,
            "nonfinite_logits": False,
            "n_eval_users": 0,
        }

    # Fail-closed NaN/Inf check across valid candidate slots
    valid_vals = sc[vm]
    if valid_vals.size > 0 and not bool(np.all(np.isfinite(valid_vals))):
        return {
            "ndcg@20": 0.0,
            "hit@20": 0.0,
            "recall@100": 0.0,
            "mrr": 0.0,
            "roc_auc": 0.5,
            "nonfinite_logits": True,
            "n_eval_users": int(n_users),
        }

    ndcg_list: list[float] = []
    hit_list: list[float] = []
    rec_list: list[float] = []
    mrr_list: list[float] = []
    auc_list: list[float] = []

    def _expected_hit_prob(m: int, p: int, slots: int) -> float:
        """Hypergeometric P(at least 1 of p positives falls in `slots` draws out of m)."""
        if slots <= 0 or p <= 0 or m <= 0:
            return 0.0
        if slots >= m:
            return 1.0
        if p > m - slots:
            return 1.0
        # P(0 hits) = prod_{j=0}^{slots-1} (m - p - j) / (m - j)
        p_zero = 1.0
        for j in range(slots):
            p_zero *= float(m - p - j) / float(m - j)
        return float(max(0.0, min(1.0, 1.0 - p_zero)))

    def _expected_first_pos_rr(start_rank: int, m: int, p: int) -> float:
        """Exact E[1 / (1 + R_first)] for p positives placed uniformly in positions [start_rank, start_rank + m)."""
        if p <= 0 or m <= 0:
            return 0.0
        # P(first positive is at local offset j) = (p / (m - j)) * prod_{t=0}^{j-1} (m - p - t)/(m - t)
        surv = 1.0
        exp_rr = 0.0
        max_j = m - p
        for j in range(max_j + 1):
            prob_here = surv * (float(p) / float(m - j))
            exp_rr += prob_here / float(start_rank + j + 1)
            surv *= float(m - p - j) / float(m - j)
            if surv <= 0.0:
                break
        return float(exp_rr)

    for u in range(n_users):
        v_idx = np.flatnonzero(vm[u])
        if v_idx.size == 0:
            continue
        u_sc = sc[u, v_idx]
        u_pos = pm[u, v_idx]
        n_cand = int(v_idx.size)
        n_pos = int(u_pos.sum())
        if n_pos <= 0:
            continue
        n_neg = n_cand - n_pos

        order = np.argsort(-u_sc, kind="mergesort")
        s_sorted = u_sc[order]
        y_sorted = u_pos[order]

        # Partition sorted scores into exact tie groups [a, b)
        breaks = np.flatnonzero(np.diff(s_sorted) != 0.0) + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [n_cand]))

        # Exact expected DCG@k_ndcg, Hit@k_hit, Recall@k_recall, MRR, and midpoint ROC-AUC
        dcg = 0.0
        exp_hits_recall = 0.0
        prob_no_hit_before_k = 1.0
        prob_no_pos_before_mrr = 1.0
        mrr_u = 0.0
        rank_sum_pos_asc = 0.0

        for a, b in zip(starts.tolist(), ends.tolist()):
            m = b - a
            p = int(y_sorted[a:b].sum())
            if p > 0:
                # Midpoint ascending rank for exact tie-safe ROC-AUC
                avg_asc_rank = float(n_cand) + 0.5 - 0.5 * float(a + b)
                rank_sum_pos_asc += float(p) * avg_asc_rank

                # Expected DCG@k_ndcg contribution
                if a < k_ndcg:
                    hi_d = min(b, k_ndcg)
                    disc_sum = float(np.sum(1.0 / np.log2(np.arange(a, hi_d, dtype=np.float64) + 2.0)))
                    dcg += (float(p) / float(m)) * disc_sum

                # Expected Recall@k_recall contribution
                if a < k_recall:
                    hi_r = min(b, k_recall)
                    exp_hits_recall += (float(p) / float(m)) * float(hi_r - a)

                # Exact Hit@k_hit probability
                if a < k_hit:
                    slots = min(b, k_hit) - a
                    p_hit_grp = _expected_hit_prob(m, p, slots)
                    prob_no_hit_before_k *= (1.0 - p_hit_grp)

                # Exact expected MRR contribution (only matters if no earlier group had a positive)
                if prob_no_pos_before_mrr > 0.0:
                    mrr_u += prob_no_pos_before_mrr * _expected_first_pos_rr(a, m, p)
                    prob_no_pos_before_mrr = 0.0

        ideal_k = min(n_pos, k_ndcg)
        idcg = float(np.sum(1.0 / np.log2(np.arange(ideal_k, dtype=np.float64) + 2.0)))
        ndcg_list.append(dcg / idcg if idcg > 0.0 else 0.0)
        hit_list.append(1.0 - prob_no_hit_before_k)
        rec_list.append(exp_hits_recall / float(n_pos))
        mrr_list.append(mrr_u)
        if n_neg > 0:
            auc = (rank_sum_pos_asc - 0.5 * float(n_pos) * float(n_pos + 1)) / (float(n_pos) * float(n_neg))
            auc_list.append(float(auc))

    return {
        "ndcg@20": float(np.mean(ndcg_list)) if ndcg_list else 0.0,
        "hit@20": float(np.mean(hit_list)) if hit_list else 0.0,
        "recall@100": float(np.mean(rec_list)) if rec_list else 0.0,
        "mrr": float(np.mean(mrr_list)) if mrr_list else 0.0,
        "roc_auc": float(np.mean(auc_list)) if auc_list else 0.5,
        "nonfinite_logits": False,
        "n_eval_users": len(ndcg_list),
    }


@torch.no_grad()
def evaluate_val_loader_bits(
    model: UserTasteTransformer,
    val_loader: DataLoader,
    *,
    pop_prior: np.ndarray | None = None,
    device: torch.device | str = "cpu",
    use_bf16: bool = False,
    max_batches: int = 32,
    device_catalog: TrackAudioFeatures | None = None,
) -> dict[str, Any]:
    """Evaluate disjoint validation loader `bits_per_play` + null-safe ranking metrics (`NDCG@20`, `Hit@20`, `MRR`)."""
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.eval()
    dev = torch.device(device)
    catalog_n_items = int(device_catalog.stream_compact.shape[0]) if device_catalog is not None else None
    scores_list: list[np.ndarray] = []
    pos_list: list[np.ndarray] = []
    cand_valid_list: list[np.ndarray] = []
    pop_list: list[np.ndarray] = []

    amp_ctx = _amp_autocast_ctx(dev, use_bf16)
    for b_idx, batch in enumerate(val_loader):
        if b_idx >= int(max_batches):
            break
        b_dev = _move_batch_to_device(batch, dev, catalog_n_items=catalog_n_items)
        with amp_ctx:
            hist_audio, cand_audio = resolve_batch_audio(b_dev, device_catalog)
            out = raw_model(
                hist_audio,
                b_dev["hist_engagement"],
                b_dev["hist_mask"],
                cand_audio=cand_audio,
            )
        scores_list.append(out["logits"].float().cpu().numpy())
        pos_list.append(batch["pos_mask"].numpy().astype(bool))
        cand_valid_list.append(batch["cand_valid_mask"].numpy().astype(bool))
        if pop_prior is not None and "cand_item_idx" in batch:
            c_idx = batch["cand_item_idx"].numpy().astype(np.int64, copy=False)
            validate_catalog_index_bounds(c_idx, len(pop_prior), label="val_pop_prior_idx")
            pop_list.append(pop_prior[c_idx])
    _device_sync(dev)

    scores = np.concatenate(scores_list, axis=0)
    pos_mask = np.concatenate(pos_list, axis=0)
    cand_mask = np.concatenate(cand_valid_list, axis=0)
    pop_mat = np.concatenate(pop_list, axis=0) if pop_list else None

    # Fail-closed NaN/Inf guard before calibration/scoring
    valid_vals = scores[cand_mask]
    if valid_vals.size > 0 and not bool(np.all(np.isfinite(valid_vals))):
        return {
            "bits_per_play": float("inf"),
            "bits_per_play_micro": float("inf"),
            "bits_saved_vs_uniform": float("-inf"),
            "bits_saved_vs_pop": float("-inf"),
            "val_tau": float("nan"),
            "ndcg@20": 0.0,
            "hit@20": 0.0,
            "recall@100": 0.0,
            "mrr": 0.0,
            "roc_auc": 0.5,
            "nonfinite_logits": True,
        }

    # Calibrate tau on the first half of disjoint val users, evaluate on second half when >= 4 users
    n_u = scores.shape[0]
    if n_u >= 4:
        mid = n_u // 2
        cal = calibrate_softmax_temperature(scores[:mid], pos_mask[:mid], cand_mask[:mid])
        tau = float(cal["tau"])
        eval_sc, eval_pm, eval_cm = scores[mid:], pos_mask[mid:], cand_mask[mid:]
        eval_pop = pop_mat[mid:] if pop_mat is not None else None
    else:
        tau = 1.0
        eval_sc, eval_pm, eval_cm, eval_pop = scores, pos_mask, cand_mask, pop_mat

    metrics = compute_bits_per_play_metrics(
        eval_sc,
        eval_pm,
        eval_cm,
        tau=tau,
        pop_prior=eval_pop,
    )
    rank_m = compute_null_safe_ranking_metrics(eval_sc, eval_pm, eval_cm)
    metrics["val_tau"] = tau
    metrics.update(rank_m)
    return metrics


def maybe_fit_catalog_mean_from_loader(
    model: UserTasteTransformer,
    train_loader: DataLoader,
    *,
    max_tracks: int = 4096,
    batch_size: int = 512,
    seed: int = 42,
    device_catalog: TrackAudioFeatures | None = None,
) -> bool:
    """Fit `model.catalog_mean` strictly from non-blocked train-catalog tracks in `train_loader`.

    No-op returning `False` when `use_catalog_mean_center` is disabled or `train_loader.dataset`
    does not expose `catalog` and `valid_neg_pool` (e.g., synthetic in-memory DataLoaders).
    Zero leakage: uses exclusively `valid_neg_pool` which excludes all manifest/eval blocked tracks.
    """
    raw = getattr(model, "_orig_mod", model)
    if not bool(raw.cfg.use_catalog_mean_center) or raw.catalog_mean is None:
        return False
    ds = getattr(train_loader, "dataset", None)
    if ds is None or not hasattr(ds, "valid_neg_pool"):
        return False
    if device_catalog is None and getattr(ds, "catalog", None) is None:
        return False
    pool = np.asarray(ds.valid_neg_pool, dtype=np.int64)
    if pool.size == 0:
        return False
    cap = max(1, int(max_tracks))
    if pool.size > cap:
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(pool, size=cap, replace=False))
    else:
        idx = pool
    if device_catalog is not None:
        n_cat = int(device_catalog.stream_compact.shape[0])
        validate_catalog_index_bounds(idx, n_cat, label="catalog_mean_idx")
        idx_t = torch.from_numpy(idx.astype(np.int32 if n_cat <= (2**31 - 1) else np.int64))
        cat_audio = device_catalog.gather_leading(idx_t.to(device=device_catalog.stream_compact.device))
    else:
        cat_audio = ds.catalog.gather(idx)
    raw.fit_catalog_mean(cat_audio, batch_size=int(batch_size))
    return True


def train_taste_xfmr(
    model: UserTasteTransformer,
    train_loader: DataLoader,
    *,
    val_loader: DataLoader | None = None,
    pop_prior: np.ndarray | None = None,
    tcfg: TasteTrainConfig | None = None,
    loss_cfg: TasteLossConfig | None = None,
    preflight_cfg: TastePreflightConfig | None = None,
    work_dir: str | Path = "data/phase9_taste_xfmr",
    manifest_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    device: str | torch.device = "cpu",
    run_preflight: bool = True,
    device_catalog: TrackAudioFeatures | None = None,
) -> dict[str, Any]:
    """Full zero-sync `torch.compile`-capable training loop (`bf16`, fused `AdamW`, `_foreach_lerp_` EMA, fail-closed NaN guards)."""
    cfg = tcfg or TasteTrainConfig(preset=model.cfg.preset)
    if cfg.push_hf:
        cfg.hf_ckpt_prefix = validate_p9_hf_ckpt_prefix(cfg.hf_ckpt_prefix)
    dev = resolve_torch_device(device) if isinstance(device, str) else torch.device(device)
    gpu_name = _resolve_accelerator_name(dev)
    use_bf16 = bool(cfg.use_bf16) and dev.type in ("cuda", "tpu", "xla", "cpu")

    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))

    model = model.to(dev)
    model.assert_no_item_id_tables()
    if device_catalog is not None and device_catalog.stream_compact.device != dev:
        device_catalog = device_catalog.to(device=dev)
    catalog_n_items = int(device_catalog.stream_compact.shape[0]) if device_catalog is not None else None
    catalog_on_device_bytes = 0
    if device_catalog is not None:
        for _t in (
            device_catalog.stream_compact,
            device_catalog.trajectory,
            device_catalog.dynamics_16,
            device_catalog.stem_active,
            device_catalog.global_acoustic,
            device_catalog.acoustic_mrl_emb,
            device_catalog.cf_emb,
        ):
            if _t is not None:
                catalog_on_device_bytes += int(_t.numel() * _t.element_size())

    if (
        resume_from is None
        and model.cfg.use_catalog_mean_center
        and model.catalog_mean is not None
        and float(model.catalog_mean.abs().max().item()) == 0.0
    ):
        maybe_fit_catalog_mean_from_loader(
            model, train_loader, seed=int(cfg.seed), device_catalog=device_catalog
        )
    crit = TasteXfmrLoss(loss_cfg)
    opt = torch.optim.AdamW(
        build_taste_optimizer_param_groups(model, weight_decay=float(cfg.weight_decay)),
        lr=float(cfg.lr),
        fused=(dev.type == "cuda"),
    )
    sched = build_cosine_warmup_scheduler(
        opt,
        warmup_steps=int(cfg.warmup_steps),
        total_steps=int(cfg.steps),
        min_lr_ratio=float(cfg.min_lr_ratio),
    )
    ema = TasteModelEMA(model, decay=float(cfg.ema_decay))

    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    best_val_bpp = float("inf")
    if resume_from is not None:
        ck = load_taste_checkpoint(
            resume_from,
            model=model,
            optimizer=opt,
            scheduler=sched,
            ema=ema,
            restore_rng=True,
            map_location=dev,
        )
        start_step = int(ck.get("step", 0))
        best_val_bpp = float(ck.get("extra", {}).get("best_val_bits_per_play", float("inf")))
        if (
            model.cfg.use_catalog_mean_center
            and model.catalog_mean is not None
            and float(model.catalog_mean.abs().max().item()) == 0.0
        ):
            if maybe_fit_catalog_mean_from_loader(
                model, train_loader, seed=int(cfg.seed) + start_step, device_catalog=device_catalog
            ):
                if "catalog_mean" in ema.shadow:
                    ema.shadow["catalog_mean"].copy_(
                        model.catalog_mean.detach().to(
                            device=ema.shadow["catalog_mean"].device,
                            dtype=ema.shadow["catalog_mean"].dtype,
                        )
                    )

    # Optional compiled single-graph fused forward+loss step module (0 graph breaks, 0 per-step .item() syncs).
    # When `device_catalog` is resident in HBM, gather happens inside the compiled graph via index_select.
    step_module: nn.Module = (
        TasteIndexedForwardLossModule(model, crit, device_catalog)
        if device_catalog is not None
        else TasteForwardLossModule(model, crit)
    )
    compiled_step_module: nn.Module | None = None
    if bool(cfg.use_compile):
        compiled_step_module = maybe_compile_taste_module(
            step_module,
            enable_compile=True,
            compile_mode=str(cfg.compile_mode),
            backend=cfg.compile_backend,
            device=dev,
            fullgraph=False,
        )

    # Grab one real batch for fail-closed preflight gate before committing training steps
    preflight_report: dict[str, Any] | None = None
    if run_preflight:
        probe_batch = _move_batch_to_device(
            next(iter(train_loader)), dev, catalog_n_items=catalog_n_items
        )
        p_b = int(probe_batch["hist_mask"].shape[0])
        p_t = int(probe_batch["hist_mask"].shape[1])
        p_c = int(probe_batch["pos_mask"].shape[1])
        probe_has_skips = batch_has_skip_supervision(probe_batch, float(model.cfg.skip_threshold))
        preflight_report = run_taste_preflight_gate(
            model=model,
            criterion=crit,
            optimizer=opt,
            scheduler=sched,
            step_fn=lambda: run_single_train_step(
                model,
                crit,
                opt,
                probe_batch,
                use_bf16=use_bf16,
                grad_clip=float(cfg.grad_clip),
                scheduler=sched,
                device_catalog=device_catalog,
            ),
            timed_step_fn=lambda: run_single_train_step(
                model,
                crit,
                opt,
                probe_batch,
                use_bf16=use_bf16,
                grad_clip=float(cfg.grad_clip),
                scheduler=sched,
                compiled_step_module=compiled_step_module,
                return_metrics=False,
                device_catalog=device_catalog,
            ),
            batch_size=p_b,
            hist_len=p_t,
            n_candidates=p_c,
            gpu_name=gpu_name,
            preflight_cfg=preflight_cfg or TastePreflightConfig(),
            manifest_path=manifest_path,
            report_path=out_dir / "preflight_report.json",
            has_skip_supervision=probe_has_skips,
        )

    epoch = 0
    if hasattr(train_loader.dataset, "set_epoch"):
        train_loader.dataset.set_epoch(epoch)
    data_iter = iter(train_loader)

    def _next_batch() -> dict[str, Any]:
        nonlocal epoch, data_iter
        try:
            return next(data_iter)
        except StopIteration:
            epoch += 1
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch)
            data_iter = iter(train_loader)
            return next(data_iter)

    grad_accum = max(1, int(cfg.grad_accum_steps))
    nan_check_every = max(1, int(cfg.nan_check_every))
    log_every = max(1, int(cfg.log_every))
    loss_history: list[dict[str, float]] = []
    eval_history: list[dict[str, Any]] = []
    ckpt_latest: Path | None = None
    ckpt_best: Path | None = None
    pushed_hf_paths: list[str] = []

    amp_ctx_factory = lambda: _amp_autocast_ctx(dev, use_bf16)
    loss_accum_tensor: torch.Tensor | None = None
    grad_norm_accum_tensor: torch.Tensor | None = None
    loss_accum_count = 0

    def _flush_finite_check(cur_step: int) -> None:
        nonlocal loss_accum_tensor, grad_norm_accum_tensor, loss_accum_count
        if loss_accum_tensor is not None or grad_norm_accum_tensor is not None:
            finite_t: torch.Tensor | None = None
            if loss_accum_tensor is not None:
                finite_t = torch.isfinite(loss_accum_tensor)
            if grad_norm_accum_tensor is not None:
                gn_ok = torch.isfinite(grad_norm_accum_tensor)
                finite_t = gn_ok if finite_t is None else (finite_t & gn_ok)
            assert finite_t is not None
            _device_sync(dev)
            ok = bool(finite_t.item())
            if not ok:
                opt.zero_grad(set_to_none=True)
                raise RuntimeError(
                    f"Fail-closed NaN/Inf guard triggered at step {cur_step}: "
                    "accumulated loss or grad_norm is non-finite"
                )
            loss_accum_tensor = None
            grad_norm_accum_tensor = None
            loss_accum_count = 0

    for step in range(start_step + 1, int(cfg.steps) + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        is_log_step = (step == 1) or (step % log_every == 0) or (step == int(cfg.steps))
        is_eval_step = (
            val_loader is not None
            and int(cfg.eval_every) > 0
            and (step % int(cfg.eval_every) == 0 or step == int(cfg.steps))
        )
        is_ckpt_step = (
            int(cfg.ckpt_every) > 0
            and (step % int(cfg.ckpt_every) == 0 or step == int(cfg.steps))
        )
        use_fused_zero_sync = (compiled_step_module is not None) and (not is_log_step)

        step_metrics: dict[str, float] = {}
        step_loss_tensor: torch.Tensor | None = None
        for _acc in range(grad_accum):
            batch = _move_batch_to_device(_next_batch(), dev, catalog_n_items=catalog_n_items)
            with amp_ctx_factory():
                can_fused = use_fused_zero_sync and (
                    (device_catalog is not None and "cand_item_idx" in batch)
                    or (device_catalog is None and batch.get("cand_audio") is not None)
                )
                if can_fused:
                    assert compiled_step_module is not None
                    loss = call_taste_forward_loss_module(compiled_step_module, batch)
                else:
                    hist_audio, cand_audio = resolve_batch_audio(batch, device_catalog)
                    out = model(
                        hist_audio,
                        batch["hist_engagement"],
                        batch["hist_mask"],
                        cand_audio=cand_audio,
                        cand_sections=batch.get("cand_sections"),
                    )
                    loss, m = crit(
                        out,
                        batch["pos_mask"],
                        cand_valid_mask=batch.get("cand_valid_mask"),
                        log_q_correction=batch.get("log_q_correction"),
                        skip_cand_mask=batch.get("skip_cand_mask"),
                        return_metrics=is_log_step,
                    )
                    if is_log_step:
                        step_metrics = m
            (loss / float(grad_accum)).backward()
            step_loss_tensor = loss.detach() if step_loss_tensor is None else (step_loss_tensor + loss.detach())

        grad_norm_t: torch.Tensor | None = None
        if float(cfg.grad_clip) > 0.0:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(cfg.grad_clip),
                foreach=(dev.type == "cuda"),
            )

        if step_loss_tensor is not None:
            loss_f = step_loss_tensor.float()
            loss_accum_tensor = loss_f if loss_accum_tensor is None else (loss_accum_tensor + loss_f)
            loss_accum_count += 1
        if grad_norm_t is not None:
            gn_f = grad_norm_t.detach().float()
            grad_norm_accum_tensor = (
                gn_f if grad_norm_accum_tensor is None else (grad_norm_accum_tensor + gn_f)
            )

        if is_log_step:
            lv = float(step_metrics.get("loss_total", float("nan")))
            gn = float(grad_norm_t.detach().item()) if grad_norm_t is not None else 0.0
            if not (math.isfinite(lv) and math.isfinite(gn)):
                opt.zero_grad(set_to_none=True)
                raise RuntimeError(
                    f"Fail-closed NaN/Inf guard triggered at step {step}: loss={lv}, grad_norm={gn}"
                )
            step_metrics["grad_norm"] = gn

        # Flush deferred on-device loss + grad_norm finiteness check BEFORE opt.step() on
        # nan_check_every / log / eval / ckpt boundaries (zero per-step .item() syncs on TPU).
        if (loss_accum_count >= nan_check_every) or is_log_step or is_eval_step or is_ckpt_step:
            _flush_finite_check(step)

        opt.step()
        sched.step()
        ema.update(model)

        if is_log_step:
            step_metrics["step"] = float(step)
            step_metrics["lr"] = float(opt.param_groups[0]["lr"])
            loss_history.append(step_metrics)

        # Periodic disjoint-val evaluation using EMA weights
        if is_eval_step and val_loader is not None:
            with ema.apply_to(model):
                if maybe_fit_catalog_mean_from_loader(
                    model, train_loader, seed=int(cfg.seed) + step, device_catalog=device_catalog
                ):
                    if "catalog_mean" in ema.shadow and model.catalog_mean is not None:
                        ema.shadow["catalog_mean"].copy_(
                            model.catalog_mean.detach().to(
                                device=ema.shadow["catalog_mean"].device,
                                dtype=ema.shadow["catalog_mean"].dtype,
                            )
                        )
                val_bits = evaluate_val_loader_bits(
                    model,
                    val_loader,
                    pop_prior=pop_prior,
                    device=dev,
                    use_bf16=use_bf16,
                    max_batches=int(cfg.eval_max_batches),
                    device_catalog=device_catalog,
                )
            if bool(val_bits.get("nonfinite_logits", False)):
                raise RuntimeError(f"Fail-closed NaN/Inf guard triggered during val eval at step {step}")
            val_bits["step"] = step
            eval_history.append(val_bits)
            val_bpp = float(val_bits["bits_per_play"])
            if math.isfinite(val_bpp) and val_bpp < best_val_bpp:
                best_val_bpp = val_bpp
                ckpt_best = save_taste_checkpoint(
                    out_dir / "ckpt_best.pt",
                    model=model,
                    optimizer=opt,
                    scheduler=sched,
                    ema=ema,
                    step=step,
                    extra={"best_val_bits_per_play": best_val_bpp, "val_bits": val_bits},
                )
                if cfg.push_hf:
                    pushed = push_checkpoint_to_hf(
                        ckpt_best, hf_repo=cfg.hf_repo, hf_ckpt_prefix=cfg.hf_ckpt_prefix, filename="ckpt_best.pt"
                    )
                    if pushed:
                        pushed_hf_paths.append(pushed)

        # Periodic atomic checkpoint save + optional incremental HF push
        if is_ckpt_step:
            maybe_fit_catalog_mean_from_loader(
                model, train_loader, seed=int(cfg.seed) + step, device_catalog=device_catalog
            )
            ckpt_latest = save_taste_checkpoint(
                out_dir / "ckpt_latest.pt",
                model=model,
                optimizer=opt,
                scheduler=sched,
                ema=ema,
                step=step,
                extra={"best_val_bits_per_play": best_val_bpp, "last_metrics": step_metrics},
            )
            step_ckpt = save_taste_checkpoint(
                out_dir / f"ckpt_step_{step:07d}.pt",
                model=model,
                optimizer=opt,
                scheduler=sched,
                ema=ema,
                step=step,
                extra={"best_val_bits_per_play": best_val_bpp, "last_metrics": step_metrics},
            )
            if cfg.push_hf:
                for cp, fn in ((ckpt_latest, "ckpt_latest.pt"), (step_ckpt, step_ckpt.name)):
                    pushed = push_checkpoint_to_hf(
                        cp, hf_repo=cfg.hf_repo, hf_ckpt_prefix=cfg.hf_ckpt_prefix, filename=fn
                    )
                    if pushed:
                        pushed_hf_paths.append(pushed)

    _flush_finite_check(int(cfg.steps))
    _device_sync(dev)

    summary = {
        "schema_version": "taste_xfmr_train_summary_v1",
        "preset": model.cfg.preset,
        "n_params": model.param_count(),
        "gpu_name": gpu_name,
        "use_compile": bool(cfg.use_compile),
        "compile_mode": str(cfg.compile_mode),
        "catalog_on_device": bool(device_catalog is not None),
        "catalog_on_device_bytes": int(catalog_on_device_bytes),
        "start_step": start_step,
        "steps_completed": int(cfg.steps),
        "epochs_cycled": epoch + 1,
        "final_loss": loss_history[-1]["loss_total"] if loss_history else None,
        "best_val_bits_per_play": best_val_bpp if math.isfinite(best_val_bpp) else None,
        "ckpt_latest": str(ckpt_latest) if ckpt_latest else None,
        "ckpt_best": str(ckpt_best) if ckpt_best else None,
        "pushed_hf_paths": pushed_hf_paths,
        "eval_history": eval_history,
        "preflight": preflight_report,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Worker CLI (`python3 -m eigenrhythm.taste_xfmr.train`)
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Phase 9 Raw-Embedding User-Taste Transformer (#581).")
    p.add_argument("--preset", choices=("tiny", "small", "base", "medium", "large"), default="base")
    p.add_argument("--shard-dir", type=str, default=None, help="Packed zero-leakage sequence shard directory.")
    p.add_argument("--catalog-audio-path", type=str, default=None, help="Path to raw encoder_v2_base catalog embeddings (.npz or .npy dir).")
    p.add_argument("--catalog-name", type=str, default=None, help="Optional catalog selector (e.g. 'p6' or 'ug1k') required for multi-catalog shards.")
    p.add_argument("--work-dir", type=str, default="data/phase9_taste_xfmr")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hist-len", type=int, default=64)
    p.add_argument("--n-candidates", type=int, default=128)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--ckpt-every", type=int, default=1_000)
    p.add_argument("--preflight-seconds", type=float, default=30.0)
    p.add_argument("--min-mfu-pct", type=float, default=35.0)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--hf-repo", type=str, default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-ckpt-prefix", type=str, default=DEFAULT_P9_HF_CKPT_PREFIX)
    p.add_argument("--push-hf", action="store_true", default=False)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument(
        "--catalog-on-device",
        dest="catalog_on_device",
        action="store_true",
        default=None,
        help="Keep catalog embedding tables resident in TPU/GPU HBM and ship index-only batches (auto on TPU when < 8 GiB).",
    )
    p.add_argument("--no-catalog-on-device", dest="catalog_on_device", action="store_false")
    p.add_argument("--catalog-on-device-max-gib", type=float, default=8.0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dry-run", action="store_true", help="CPU-only preflight + schema validation (0 CU).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mcfg = TasteXfmrConfig.from_preset(args.preset)
    model = UserTasteTransformer(mcfg)
    model.assert_no_item_id_tables()

    if args.dry_run:
        # Strictly CPU-only dry-run validation (fast, never touches CUDA/ROCm or Colab)
        tiny_or_sel = copy.deepcopy(mcfg)
        b_sz = min(int(args.batch_size), 4)
        h_len = min(int(args.hist_len), 8)
        n_c = min(int(args.n_candidates), 8)
        opt = torch.optim.AdamW(
            build_taste_optimizer_param_groups(model, weight_decay=0.05),
            lr=float(args.lr),
        )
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

    if not args.shard_dir:
        raise ValueError("--shard-dir is required for non-dry-run training")
    shard_dir = Path(args.shard_dir)
    cat_path = (
        Path(args.catalog_audio_path)
        if args.catalog_audio_path
        else (shard_dir / "catalog_audio.npz")
    )
    dev = resolve_torch_device(args.device)
    use_bf16 = dev.type in ("cuda", "tpu", "xla")
    cat_dtype = torch.bfloat16 if use_bf16 else torch.float32
    catalog_store = CatalogAudioStore.from_path(cat_path, gather_dtype=cat_dtype)
    use_cat_on_device, _cat_info = should_use_catalog_on_device(
        catalog_store,
        dev,
        requested=args.catalog_on_device,
        dtype=cat_dtype,
        max_gib=float(args.catalog_on_device_max_gib),
    )
    device_catalog = (
        catalog_store.to_device_table(dev, dtype=cat_dtype) if use_cat_on_device else None
    )
    train_loader, val_loader, pop_prior, _ = build_taste_dataloaders(
        shard_dir,
        catalog_store,
        batch_size=int(args.batch_size),
        hist_len=int(args.hist_len),
        n_candidates=int(args.n_candidates),
        skip_threshold=float(mcfg.skip_threshold),
        catalog_name=args.catalog_name,
        num_workers=int(args.num_workers),
        drop_last_train=bool(is_tpu_device(dev) or is_xla_device(dev)),
        index_only=use_cat_on_device,
    )
    if use_cat_on_device:
        del catalog_store

    tcfg = TasteTrainConfig(
        preset=args.preset,
        batch_size=int(args.batch_size),
        hist_len=int(args.hist_len),
        n_candidates=int(args.n_candidates),
        steps=int(args.steps),
        warmup_steps=int(args.warmup_steps),
        lr=float(args.lr),
        grad_accum_steps=int(args.grad_accum_steps),
        ema_decay=float(args.ema_decay),
        eval_every=int(args.eval_every),
        ckpt_every=int(args.ckpt_every),
        push_hf=bool(args.push_hf),
        hf_repo=args.hf_repo,
        hf_ckpt_prefix=args.hf_ckpt_prefix,
        num_workers=int(args.num_workers),
        use_bf16=use_bf16,
        catalog_on_device=use_cat_on_device,
        catalog_on_device_max_gib=float(args.catalog_on_device_max_gib),
    )
    pfc = TastePreflightConfig(
        preflight_seconds=float(args.preflight_seconds),
        min_mfu_pct=float(args.min_mfu_pct),
        verify_zero_leakage=True,
    )
    summary = train_taste_xfmr(
        model,
        train_loader,
        val_loader=val_loader,
        pop_prior=pop_prior,
        tcfg=tcfg,
        preflight_cfg=pfc,
        work_dir=args.work_dir,
        manifest_path=shard_dir / "manifest.json",
        resume_from=args.resume_from,
        device=dev,
        run_preflight=True,
        device_catalog=device_catalog,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
