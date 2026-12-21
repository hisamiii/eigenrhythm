#!/usr/bin/env python3
"""Local flowz13 Radeon 8060S (gfx1151, $0 compute) Phase 3 v2 TasteXfmr data-multiplier stack (#652).

Reuses shared loaders, leakage guards, and primitives from `run_phase3_local_sweep.py` and
`eigenrhythm.taste_xfmr.*` with zero copy-pasted splits or eval math.

Arms (all 1x equal-wall-clock 240s each, shared cosine LR decay + WD=0.05 + dropout=0.15 + EMA):
  1. `v2_base_cos_reg`             : InfoNCE + cosine decay + tuned WD/dropout + EMA (fixes #650 overfit).
  2. `hybrid_infonce_siglip_dwell` : InfoNCE + 0.5*SigLIPPairwiseLoss + dwell_weights.
  3. `hybrid_k5_multistep`         : + K=5 future-track supervision per user (time-decayed, overlap=0).
  4. `hybrid_k5_live_hn`           : + live 141.8k catalog index hard-neg mining (refresh every 150 steps).
  5. `hybrid_k5_live_hn_pe3_normuon`: + 3-step Polar Express + NorMuon hybrid optimizer.

Modes:
  --mode selftest : fast unit + adversarial mutant checks (zero leakage, K=5 prefix isolation,
                    live HN masking, PE3 orthogonality, EMA parity, noise mutant).
  --mode pilot    : short throughput/memory/loss/refresh check on 8060S.
  --mode sweep    : full 1x (240s x 5) + 3x confirm (720s x 2) + single untouched final_test audit.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from run_phase3_local_sweep import (  # noqa: E402
    RADEON_8060S_EMP_BF16_TFLOPS,
    RADEON_8060S_THEO_BF16_TFLOPS,
    WideArtistDisjointData,
    _load_v231_catalog,
    _mem_snapshot,
    _rss_gib,
    _seed_all,
    _to_engagement,
    evaluate_split,
)

from eigenrhythm.taste_xfmr.model import (  # noqa: E402
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.multiplier_search import (  # noqa: E402
    STRICT_MFU_FLOOR,
    SigLIPPairwiseLoss,
    _atomic_write_json,
    _hash_config,
    _is_no_decay_param,
    build_muon_param_groups,
    compute_dwell_time_weights,
    estimate_phase3_step_flops,
    Phase3MultiplierConfig,
)
from eigenrhythm.taste_xfmr.train import TasteLossConfig, TasteXfmrLoss  # noqa: E402

# LP-Remez minimax 3-step Polar Express coefficients on [l=0.05, u=1.0] (max rel error 0.0066).
# Follows Amsel et al. 2025 (arXiv:2505.16932) odd-quintic recursion with 1.01 input safety factor.
POLAR_EXPRESS_3_COEFFS: tuple[tuple[float, float, float], ...] = (
    (4.0565, -11.0250, 7.9686),
    (3.4691, -7.1011, 4.6320),
    (2.3466, -2.3597, 1.0196),
)


@dataclass(frozen=True)
class Phase3V2ArmConfig:
    name: str
    lr: float = 6e-4
    min_lr_ratio: float = 0.05
    lr_warmup_steps: int = 20
    weight_decay: float = 0.05
    dropout: float = 0.15
    cf_dropout_prob: float = 0.25
    ema_decay: float = 0.995
    use_ema: bool = True
    w_infonce: float = 1.0
    w_siglip: float = 0.0
    use_dwell_weighting: bool = False
    w_query_diversity: float = 0.05
    siglip_logit_scale_init: float = math.log(10.0)
    siglip_logit_bias_init: float = -5.0
    # K=5 multi-step future targets
    k_multistep: int = 1
    k_time_decay: float = 0.70
    # Live 141.8k catalog index hard-negative mining
    use_live_hn: bool = False
    hn_refresh_interval: int = 150
    hn_pool_size: int = 64
    hn_skip_top: int = 4
    hn_n_hard: int = 16
    hn_mask_same_artist: bool = True
    # Fast 3-step Polar Express + NorMuon
    use_polar_normuon: bool = False
    muon_lr_mult: float = 1.0
    muon_momentum: float = 0.95
    normuon_beta2: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def zeropower_via_polar_express3(
    G: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """3-step LP-Remez minimax Polar Express orthogonalization (bf16/fp32 safe, zero host sync)."""
    if G.ndim != 2:
        raise ValueError(f"expected 2D tensor, got {tuple(G.shape)}")
    orig_dtype = G.dtype
    compute_dtype = torch.bfloat16 if orig_dtype in (torch.bfloat16, torch.float16) else torch.float32
    X = G.to(dtype=compute_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.transpose(0, 1)
    norm = X.norm(p="fro").clamp_min(eps) * 1.01
    X = X / norm
    for a, b, c in POLAR_EXPRESS_3_COEFFS:
        A = X @ X.transpose(0, 1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(0, 1)
    return X.to(dtype=orig_dtype)


class PolarNorMuonHybrid(torch.optim.Optimizer):
    """3-step Polar Express + NorMuon (neuron-wise variance reduction) on 2D matrices + AdamW else."""

    def __init__(
        self,
        params: Any,
        *,
        lr: float = 6e-4,
        muon_lr_mult: float = 1.0,
        momentum: float = 0.95,
        normuon_beta2: float = 0.95,
        nesterov: bool = True,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        aspect_scale: bool = True,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "muon_lr_mult": float(muon_lr_mult),
            "momentum": float(momentum),
            "normuon_beta2": float(normuon_beta2),
            "nesterov": bool(nesterov),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "aspect_scale": bool(aspect_scale),
            "use_muon": True,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            muon_lr_mult = float(group["muon_lr_mult"])
            momentum = float(group["momentum"])
            beta2_nm = float(group["normuon_beta2"])
            nesterov = bool(group["nesterov"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            aspect_scale = bool(group["aspect_scale"])
            group_use_muon = bool(group.get("use_muon", True))
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                use_muon = group_use_muon and (p.ndim == 2) and (min(p.size(0), p.size(1)) >= 2)
                if use_muon:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                        rdim = -1 if p.size(0) >= p.size(1) else -2
                        vshape = (p.size(0), 1) if rdim == -1 else (1, p.size(1))
                        state["nm_var"] = torch.zeros(vshape, device=p.device, dtype=torch.float32)
                        state["nm_step"] = torch.zeros((), device=p.device, dtype=torch.float32)
                    buf = state["momentum_buffer"]
                    g_cast = grad.to(dtype=buf.dtype)
                    buf.mul_(momentum).add_(g_cast)
                    upd = g_cast.add(buf, alpha=momentum) if nesterov else buf
                    orth = zeropower_via_polar_express3(upd).float()
                    # NorMuon neuron-wise second-moment variance reduction with norm preservation
                    rdim = -1 if p.size(0) >= p.size(1) else -2
                    nm_var = state["nm_var"]
                    nm_step = state["nm_step"]
                    nm_step.add_(1.0)
                    row_ms = orth.pow(2).mean(dim=rdim, keepdim=True)
                    nm_var.mul_(beta2_nm).add_(row_ms, alpha=1.0 - beta2_nm)
                    bc_nm = 1.0 - torch.pow(nm_step.new_full((), beta2_nm), nm_step)
                    denom_nm = (nm_var / bc_nm).sqrt().clamp_min(1e-6)
                    orth_norm = orth.norm(p="fro")
                    scaled = orth / denom_nm
                    scaled_norm = scaled.norm(p="fro").clamp_min(1e-6)
                    orth = scaled * (orth_norm / scaled_norm)
                    scale = math.sqrt(max(1.0, float(p.size(0)) / float(p.size(1)))) if aspect_scale else 1.0
                    if wd != 0.0:
                        p.mul_(1.0 - lr * muon_lr_mult * wd)
                    p.add_(orth.to(dtype=p.dtype), alpha=-lr * muon_lr_mult * scale)
                else:
                    if "step" not in state:
                        state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    step_t = state["step"]
                    step_t.add_(1.0)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    g_f = grad.float()
                    exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                    bc1 = 1.0 - torch.pow(step_t.new_full((), beta1), step_t)
                    bc2 = 1.0 - torch.pow(step_t.new_full((), beta2), step_t)
                    denom = (exp_avg_sq.sqrt() / bc2.sqrt()).add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(((exp_avg / denom) * (lr / bc1)).to(dtype=p.dtype), alpha=-1.0)
        return loss


def build_v2_optimizer(module: nn.Module, cfg: Phase3V2ArmConfig) -> torch.optim.Optimizer:
    if cfg.use_polar_normuon:
        groups = build_muon_param_groups(
            module, lr=cfg.lr, weight_decay=cfg.weight_decay, muon_lr_mult=cfg.muon_lr_mult
        )
        return PolarNorMuonHybrid(
            groups,
            lr=cfg.lr,
            muon_lr_mult=cfg.muon_lr_mult,
            momentum=cfg.muon_momentum,
            normuon_beta2=cfg.normuon_beta2,
            weight_decay=cfg.weight_decay,
        )
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if _is_no_decay_param(name, p):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": cfg.lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


class ModelEMA:
    """FP32-shadow EMA weight averaging with bias-corrected warmup ramp."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in model.state_dict().items()
        }
        self._backup: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + float(step)) / (10.0 + float(step)))
        msd = model.state_dict()
        for k, v in msd.items():
            if not v.is_floating_point():
                self.shadow[k].copy_(v)
            else:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        msd = model.state_dict()
        for k, v in msd.items():
            v.copy_(self.shadow[k].to(dtype=v.dtype, device=v.device))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        if self._backup is None:
            return
        msd = model.state_dict()
        for k, v in msd.items():
            v.copy_(self._backup[k])
        self._backup = None

    @torch.no_grad()
    def cpu_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        msd = model.state_dict()
        return {k: self.shadow[k].to(dtype=msd[k].dtype).cpu().clone() for k in msd}


def build_track_artist_array(wave34_manifest_path: Path, n_tracks: int) -> np.ndarray:
    """Return int64 array mapping catalog track index -> artist_id (-1 if unmapped)."""
    arr = np.full(n_tracks, -1, dtype=np.int64)
    w34 = json.loads(wave34_manifest_path.read_text(encoding="utf-8"))
    for r in w34:
        oi = int(r["orig_idx"])
        if 0 <= oi < n_tracks:
            arr[oi] = int(r["artist_id"])
    return arr


def _get_clean_user_history(
    data: WideArtistDisjointData, u: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return full eval-target-scrubbed history for training user `u` (oldest-first)."""
    cleaned = data.train_hist_clean.get(u)
    if cleaned is not None:
        return cleaned
    s, e = int(data.u_ptr[u]), int(data.u_ptr[u + 1])
    return (
        data.h_idx[s:e],
        data.h_comp[s:e],
        data.h_play[s:e],
        data.h_rec[s:e],
        data.h_dp[s:e],
        data.h_sb[s:e],
    )


def sample_train_batch_k5_np(
    data: WideArtistDisjointData,
    batch_users: np.ndarray,
    *,
    k_max: int = 5,
    min_prefix: int = 3,
) -> dict[str, np.ndarray]:
    """Sample training batch with up to K distinct future targets strictly after prefix (overlap=0).

    Slot 0 is always the user's held-out target `t_idx[u]`; slots 1..K-1 are the most recent
    distinct tracks before `t_idx[u]` from the eval-scrubbed training history. The prefix window
    is truncated strictly before the earliest chosen auxiliary target index so no auxiliary target
    appears inside the prefix window.
    """
    B = len(batch_users)
    T = data.hist_len
    K = max(1, int(k_max))
    h_idx = np.zeros((B, T), dtype=np.int64)
    h_comp = np.zeros((B, T), dtype=np.float32)
    h_play = np.zeros((B, T), dtype=np.float32)
    h_rec = np.zeros((B, T), dtype=np.float32)
    h_dp = np.zeros((B, T), dtype=np.float32)
    h_sb = np.zeros((B, T), dtype=np.float32)
    h_mask = np.zeros((B, T), dtype=bool)
    tgt_idx = np.zeros((B, K), dtype=np.int64)
    tgt_comp = np.full((B, K), 0.76, dtype=np.float32)
    tgt_valid = np.zeros((B, K), dtype=bool)
    t_artist = np.empty((B,), dtype=np.int64)

    for i, u_np in enumerate(batch_users):
        u = int(u_np)
        hi, hc, hp, hr, hd, hs = _get_clean_user_history(data, u)
        t_u = int(data.t_idx[u])
        t_artist[i] = int(data.t_artist[u])
        tgt_idx[i, 0] = t_u
        tgt_comp[i, 0] = float(data.t_comp[u])
        tgt_valid[i, 0] = True
        cut = len(hi)
        if K > 1 and len(hi) > min_prefix:
            seen = {t_u}
            slot = 1
            for j in range(len(hi) - 1, -1, -1):
                if slot >= K or j < min_prefix:
                    break
                cand = int(hi[j])
                if cand not in seen:
                    seen.add(cand)
                    tgt_idx[i, slot] = cand
                    tgt_comp[i, slot] = float(hc[j])
                    tgt_valid[i, slot] = True
                    slot += 1
                    cut = j
        st = max(0, cut - T)
        p_hi = hi[st:cut]
        L = len(p_hi)
        h_idx[i, :L] = p_hi
        h_comp[i, :L] = hc[st:cut]
        h_play[i, :L] = hp[st:cut]
        h_rec[i, :L] = hr[st:cut]
        h_dp[i, :L] = hd[st:cut]
        h_sb[i, :L] = hs[st:cut]
        h_mask[i, :L] = True
        # Ensure auxiliary future targets (slots 1..K-1) are never repeat-listens present in prefix
        if K > 1 and L > 0:
            pref_set = set(p_hi.tolist())
            for kk in range(1, K):
                if tgt_valid[i, kk] and int(tgt_idx[i, kk]) in pref_set:
                    tgt_valid[i, kk] = False

    return {
        "h_idx": h_idx,
        "h_comp": h_comp,
        "h_play": h_play,
        "h_rec": h_rec,
        "h_dp": h_dp,
        "h_sb": h_sb,
        "h_mask": h_mask,
        "tgt_idx": tgt_idx,
        "tgt_comp": tgt_comp,
        "tgt_valid": tgt_valid,
        "t_artist": t_artist,
    }


@torch.no_grad()
def build_live_catalog_index(
    model: UserTasteTransformer,
    catalog: TrackAudioFeatures,
    device: torch.device,
    *,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Encode all catalog tracks into unit-norm fp16 pooled index vectors `(N_cat, d_section)`."""
    was_training = model.training
    model.eval()
    n_cat = int(catalog.stream_compact.shape[0])
    d_sec = int(model.cfg.d_section)
    index = torch.empty((n_cat, d_sec), device=device, dtype=torch.float16)
    for start in range(0, n_cat, chunk_size):
        end = min(n_cat, start + chunk_size)
        sub = TrackAudioFeatures(
            stream_compact=catalog.stream_compact[start:end],
            trajectory=catalog.trajectory[start:end],
            dynamics_16=catalog.dynamics_16[start:end],
            stem_active=catalog.stem_active[start:end],
            global_acoustic=(catalog.global_acoustic[start:end] if catalog.global_acoustic is not None else None),
            acoustic_mrl_emb=(catalog.acoustic_mrl_emb[start:end] if catalog.acoustic_mrl_emb is not None else None),
            cf_emb=(catalog.cf_emb[start:end] if catalog.cf_emb is not None else None),
        )
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            sec_tok = model.encode_candidates(sub)
        pooled = F.normalize(sec_tok.float().mean(dim=1), dim=-1).to(torch.float16)
        index[start:end].copy_(pooled)
    if was_training:
        model.train()
    return index


@torch.no_grad()
def mine_live_hard_negatives(
    user_pos_queries: torch.Tensor,
    live_index: torch.Tensor,
    allowed_catalog_mask: torch.Tensor,
    h_idx_t: torch.Tensor,
    h_mask_t: torch.Tensor,
    tgt_idx_k: torch.Tensor,
    tgt_valid_k: torch.Tensor,
    *,
    pool_size: int = 64,
    skip_top: int = 4,
    n_hard: int = 16,
    t_artist_t: torch.Tensor | None = None,
    track_artist_t: torch.Tensor | None = None,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Mine `(B, n_hard)` hard negatives strictly excluding eval targets, history, positives, and optional same artist."""
    B = int(user_pos_queries.shape[0])
    dev = user_pos_queries.device
    q_u = F.normalize(user_pos_queries.detach().float().mean(dim=1), dim=-1).to(live_index.dtype)
    # (B, N_cat) matmul in fp16/bf16
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        sim = (q_u @ live_index.T).float()
    # Global eval-target exclusion (never retrieve val/test targets)
    sim.masked_fill_(~allowed_catalog_mask.unsqueeze(0), -1e4)
    # Per-user history exclusion
    h_safe = h_idx_t.masked_fill(~h_mask_t, 0)
    row_neg = torch.full_like(h_idx_t, -1e4, dtype=sim.dtype)
    existing_h = sim.gather(1, h_safe)
    sim.scatter_(1, h_safe, torch.where(h_mask_t, row_neg, existing_h))
    # Per-user valid positive target exclusion (all K slots)
    t_safe = tgt_idx_k.masked_fill(~tgt_valid_k, 0)
    existing_t = sim.gather(1, t_safe)
    t_neg = torch.full_like(tgt_idx_k, -1e4, dtype=sim.dtype)
    sim.scatter_(1, t_safe, torch.where(tgt_valid_k, t_neg, existing_t))
    # Optional same-target-artist exclusion (fast vectorized band mask on top candidates)
    fetch_k = min(int(pool_size) + (32 if (t_artist_t is not None and track_artist_t is not None) else 0), int(sim.shape[1]))
    top_idx = torch.topk(sim, fetch_k, dim=-1).indices  # (B, fetch_k)
    if t_artist_t is not None and track_artist_t is not None:
        cand_art = track_artist_t[top_idx]  # (B, fetch_k)
        bad_art = (cand_art == t_artist_t.unsqueeze(1)) & (cand_art >= 0)
        # Re-rank so same-artist candidates fall to the end of top_idx
        keep_order = torch.argsort(bad_art.to(torch.int8), dim=-1, stable=True)
        top_idx = top_idx.gather(1, keep_order)
    band_end = min(int(pool_size), int(top_idx.shape[1]))
    band_start = min(int(skip_top), max(0, band_end - n_hard))
    band = top_idx[:, band_start:band_end]
    band_w = int(band.shape[1])
    if band_w <= n_hard:
        picked = band[:, :n_hard]
    else:
        rand_scores = torch.rand((B, band_w), device=dev, generator=gen)
        sel = torch.topk(rand_scores, n_hard, dim=-1).indices
        picked = band.gather(1, sel)
    # Fail-closed runtime assertion: zero eval-target leakage in mined negatives
    if not bool(allowed_catalog_mask[picked].all().item()):
        raise RuntimeError("LEAKAGE: live hard-negative mining selected a forbidden eval-target track!")
    return picked


def _query_diversity_loss(q: torch.Tensor) -> torch.Tensor:
    qf = q.float()
    B, M, _ = qf.shape
    if M <= 1:
        return qf.new_zeros(())
    gram = torch.bmm(qf, qf.transpose(1, 2))
    meye = torch.eye(M, device=qf.device, dtype=torch.bool).unsqueeze(0)
    return F.relu(gram.abs() - 0.25).pow(2).masked_fill(meye, 0.0).sum() / float(B * M * (M - 1))


def _compute_v2_loss(
    cfg: Phase3V2ArmConfig,
    user_state: dict[str, torch.Tensor],
    model: UserTasteTransformer,
    catalog: TrackAudioFeatures,
    tgt_idx_k: torch.Tensor,
    tgt_comp_k: torch.Tensor,
    tgt_valid_k: torch.Tensor,
    cf_keep_mask: torch.Tensor | None,
    infonce_crit: TasteXfmrLoss,
    siglip_crit: SigLIPPairwiseLoss | None,
    *,
    hn_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    """Compute v2 loss: single or K=5 multi-step, InfoNCE or hybrid InfoNCE+SigLIP+dwell, optional live HN."""
    B, K = tgt_idx_k.shape
    dev = tgt_idx_k.device
    eye = torch.eye(B, device=dev, dtype=torch.bool)
    # Optional pre-encoded hard negatives (B, n_hard) used on primary step k=0
    hn_logits: torch.Tensor | None = None
    hn_raw: torch.Tensor | None = None
    if hn_idx is not None:
        n_hard = int(hn_idx.shape[1])
        hn_audio = catalog.gather_leading(hn_idx)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            hn_sec = model.encode_candidates(hn_audio, cf_keep_mask=cf_keep_mask)
            hn_scored = model.score_candidate_sections(user_state, hn_sec, apply_temperature=True)
        hn_logits = hn_scored["logits"].float()  # (B, n_hard)
        hn_raw = hn_scored["raw_scores"].float()  # (B, n_hard)
        assert hn_logits.shape == (B, n_hard)

    # All valid targets per user (used for cross-step false-negative masking)
    total_w = tgt_comp_k.new_zeros(())
    total_loss = tgt_comp_k.new_zeros(())
    infonce_acc = 0.0
    siglip_acc = 0.0
    w_sum_f = 0.0

    for k in range(K):
        v_k = tgt_valid_k[:, k]
        if not bool(v_k.any().item()):
            continue
        tk = tgt_idx_k[:, k]  # (B,)
        ck = tgt_comp_k[:, k]  # (B,)
        c_audio = catalog.gather_leading(tk)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            if cf_keep_mask is not None:
                c_with_cf = model.encode_candidates(c_audio, cf_keep_mask=torch.ones((B,), device=dev, dtype=torch.bool))
                c_no_cf = model.encode_candidates(c_audio, cf_keep_mask=torch.zeros((B,), device=dev, dtype=torch.bool))
                c_sec = torch.where(cf_keep_mask[:, None, None, None], c_with_cf.unsqueeze(0), c_no_cf.unsqueeze(0))
            else:
                c_sec = model.encode_candidates(c_audio)
            scored = model.score_candidate_sections(user_state, c_sec, apply_temperature=True)

        logits_ib = scored["logits"].float()  # (B, B)
        raw_ib = scored["raw_scores"].float()  # (B, B)

        # False-negative mask: exclude j != i if tk[j] matches ANY valid target of user i
        # (B, B, K) -> reduce any -> (B, B)
        match_any = (tk.view(1, B, 1) == tgt_idx_k.view(B, 1, K)) & tgt_valid_k.view(B, 1, K)
        is_fn = match_any.any(dim=-1)
        valid_ib = eye | (~is_fn)

        # Time-decayed per-step weight * optional dwell weight * row validity
        step_gamma = float(cfg.k_time_decay) ** float(k)
        if cfg.use_dwell_weighting:
            dwell_sec = ck.clamp(0.0, 1.0) * 210.0
            dw = compute_dwell_time_weights(dwell_sec)
        else:
            dw = torch.ones((B,), device=dev, dtype=torch.float32)
        row_w = dw * v_k.float() * step_gamma
        row_w_sum = row_w.sum().clamp_min(1e-6)

        if k == 0 and hn_logits is not None and hn_raw is not None:
            logits = torch.cat([logits_ib, hn_logits], dim=-1)
            raw = torch.cat([raw_ib, hn_raw], dim=-1)
            valid_mask = torch.cat([valid_ib, torch.ones((B, hn_logits.shape[1]), device=dev, dtype=torch.bool)], dim=-1)
            targets_sl = torch.cat([eye.float(), torch.zeros((B, hn_logits.shape[1]), device=dev, dtype=torch.float32)], dim=-1)
        else:
            logits = logits_ib
            raw = raw_ib
            valid_mask = valid_ib
            targets_sl = eye.float()

        # InfoNCE listwise CE
        if cfg.w_infonce > 0.0:
            if k == 0 and hn_logits is None and not cfg.use_dwell_weighting and cfg.w_siglip == 0.0 and K == 1:
                out_wrap = {**scored, **user_state}
                l_ce, _ = infonce_crit(out_wrap, eye, cand_valid_mask=valid_ib, return_metrics=False)
                # Subtract query div so we add it once uniformly below
                l_ce_only = l_ce - 0.05 * _query_diversity_loss(user_state["user_pos_queries"])
            else:
                masked_lg = logits.masked_fill(~valid_mask, -1e9)
                lp = F.log_softmax(masked_lg, dim=-1)
                row_nll = -torch.diag(lp[:, :B])
                l_ce_only = (row_nll * row_w).sum() / row_w_sum
            total_loss = total_loss + step_gamma * cfg.w_infonce * l_ce_only
            infonce_acc += step_gamma * float(l_ce_only.detach().item())

        # SigLIP pairwise BCE
        if cfg.w_siglip > 0.0:
            assert siglip_crit is not None
            scale = siglip_crit.logit_scale.exp().clamp(1e-2, 100.0)
            sl_logits = raw * (scale / 8.0) + siglip_crit.logit_bias
            per_pair = F.binary_cross_entropy_with_logits(sl_logits, targets_sl, reduction="none")
            per_pair = per_pair * valid_mask.float()
            # Weight rows by row_w (normalized so sum matches B)
            norm_rw = row_w * (float(B) / row_w_sum)
            l_sl = (per_pair * norm_rw.unsqueeze(1)).sum() / float(B)
            total_loss = total_loss + step_gamma * cfg.w_siglip * l_sl
            siglip_acc += step_gamma * float(l_sl.detach().item())

        total_w = total_w + step_gamma
        w_sum_f += step_gamma

    loss_main = total_loss / total_w.clamp_min(1e-6)
    loss_div = _query_diversity_loss(user_state["user_pos_queries"])
    loss = loss_main + cfg.w_query_diversity * loss_div
    stats = {
        "infonce": infonce_acc / max(w_sum_f, 1e-6),
        "siglip": siglip_acc / max(w_sum_f, 1e-6),
        "div": float(loss_div.detach().item()),
    }
    return loss, float(loss.detach().item()), stats


def _estimate_v2_step_flops(
    mcfg: TasteXfmrConfig,
    cfg: Phase3V2ArmConfig,
    *,
    batch_size: int,
    hist_len: int,
    model: nn.Module,
) -> int:
    base_pcfg = Phase3MultiplierConfig(
        name=cfg.name,
        loss_type="siglip" if cfg.w_siglip > 0 else "infonce",
        use_muon=cfg.use_polar_normuon,
        muon_ns_steps=3 if cfg.use_polar_normuon else 5,
        use_dwell_weighting=cfg.use_dwell_weighting,
    )
    f = estimate_phase3_step_flops(
        mcfg, base_pcfg, batch_size=batch_size, hist_len=hist_len, n_candidates=batch_size, model=model
    )
    # Approximate honest extra candidate-encode + scoring FLOPs for K>1 and live HN
    extra_cands = max(0, cfg.k_multistep - 1) * batch_size + (cfg.hn_n_hard * batch_size if cfg.use_live_hn else 0)
    if extra_cands > 0:
        tok_d = int(mcfg.d_model)
        # audio tokenizer ~6 * d_sec * (glob + mrl + cf + stream) * extra_cands (fwd+bwd ~3x)
        in_d = int(
            mcfg.global_acoustic_dim
            + mcfg.acoustic_mrl_dim
            + mcfg.cf_dim
            + mcfg.n_streams * mcfg.compact_dim
        )
        f += 6 * in_d * tok_d * extra_cands
    return int(f)


def _cosine_lr_mult(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine


def build_v2_model(
    preset: str,
    cat_info: dict[str, Any],
    device: torch.device,
    *,
    dropout: float,
    cf_dropout_prob: float,
    seed: int,
) -> tuple[UserTasteTransformer, TasteXfmrConfig]:
    _seed_all(seed)
    mcfg = TasteXfmrConfig.with_v22_heads(
        preset,
        include_cf=True,
        cf_dim=int(cat_info["cf_dim"]),
        cf_dropout_prob=cf_dropout_prob,
        global_acoustic_dim=int(cat_info["global_acoustic_dim"]),
        acoustic_mrl_dim=int(cat_info["acoustic_mrl_dim"]),
        dropout=dropout,
    )
    model = UserTasteTransformer(mcfg).to(device=device)
    model.assert_no_item_id_tables()
    return model, mcfg


def run_v2_arm(
    cfg: Phase3V2ArmConfig,
    *,
    preset: str,
    catalog: TrackAudioFeatures,
    cat_info: dict[str, Any],
    data: WideArtistDisjointData,
    allowed_catalog_mask: torch.Tensor,
    track_artist_t: torch.Tensor | None,
    device: torch.device,
    wall_clock_s: float,
    batch_size: int,
    seed: int,
    save_ckpt_path: Path | None = None,
    max_rss_gib: float = 17.5,
    eval_interval_s: float = 60.0,
    run_noise_mutant: bool = True,
) -> dict[str, Any]:
    model, mcfg = build_v2_model(
        preset, cat_info, device, dropout=cfg.dropout, cf_dropout_prob=cfg.cf_dropout_prob, seed=seed
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    siglip_crit: SigLIPPairwiseLoss | None = None
    if cfg.w_siglip > 0.0:
        siglip_crit = SigLIPPairwiseLoss(
            logit_scale_init=cfg.siglip_logit_scale_init,
            logit_bias_init=cfg.siglip_logit_bias_init,
        ).to(device=device)
        wrapper: nn.Module = nn.ModuleDict({"model": model, "siglip": siglip_crit})
    else:
        wrapper = model

    optimizer = build_v2_optimizer(wrapper, cfg)
    infonce_crit = TasteXfmrLoss(TasteLossConfig(w_listwise=1.0, w_hard_neg=0.0, w_skip_veto=0.0, w_query_diversity=0.05))
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.use_ema else None
    flops_per_step = _estimate_v2_step_flops(mcfg, cfg, batch_size=batch_size, hist_len=data.hist_len, model=model)

    rng = np.random.default_rng(seed)
    hn_gen = torch.Generator(device=device)
    hn_gen.manual_seed(seed + 555)
    train_u = data.train_users
    n_tr = len(train_u)
    perm = rng.permutation(n_tr)
    cursor = 0

    def _next_batch() -> dict[str, np.ndarray]:
        nonlocal perm, cursor
        if cursor + batch_size > n_tr:
            perm = rng.permutation(n_tr)
            cursor = 0
        bu = train_u[perm[cursor : cursor + batch_size]]
        cursor += batch_size
        return sample_train_batch_k5_np(data, bu, k_max=cfg.k_multistep)

    def _run_step(
        b: dict[str, np.ndarray],
        live_index: torch.Tensor | None,
        *,
        _model: UserTasteTransformer = model,
        _opt: torch.optim.Optimizer = optimizer,
        _siglip: SigLIPPairwiseLoss | None = siglip_crit,
    ) -> tuple[float, dict[str, float]]:
        _opt.zero_grad(set_to_none=True)
        h_idx_t = torch.from_numpy(b["h_idx"]).to(device=device, dtype=torch.long)
        tgt_idx_k = torch.from_numpy(b["tgt_idx"]).to(device=device, dtype=torch.long)
        tgt_comp_k = torch.from_numpy(b["tgt_comp"]).to(device=device, dtype=torch.float32)
        tgt_valid_k = torch.from_numpy(b["tgt_valid"]).to(device=device, dtype=torch.bool)
        t_artist_t = torch.from_numpy(b["t_artist"]).to(device=device, dtype=torch.long)
        h_mask_t = torch.from_numpy(b["h_mask"]).to(device=device, dtype=torch.bool)
        eng = _to_engagement(b, device)
        h_audio = catalog.gather_leading(h_idx_t)

        cf_keep_mask: torch.Tensor | None = None
        if _model.training and mcfg.cf_dim > 0 and mcfg.cf_dropout_prob > 0.0:
            cf_keep_mask = torch.rand((batch_size,), device=device, dtype=torch.float32) >= float(mcfg.cf_dropout_prob)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            user_state = _model.encode_user_state(h_audio, eng, h_mask_t, cf_keep_mask=cf_keep_mask)

        hn_idx: torch.Tensor | None = None
        if live_index is not None:
            hn_idx = mine_live_hard_negatives(
                user_state["user_pos_queries"],
                live_index,
                allowed_catalog_mask,
                h_idx_t,
                h_mask_t,
                tgt_idx_k,
                tgt_valid_k,
                pool_size=cfg.hn_pool_size,
                skip_top=cfg.hn_skip_top,
                n_hard=cfg.hn_n_hard,
                t_artist_t=t_artist_t if cfg.hn_mask_same_artist else None,
                track_artist_t=track_artist_t if cfg.hn_mask_same_artist else None,
                gen=hn_gen,
            )

        loss, lv, st = _compute_v2_loss(
            cfg, user_state, _model, catalog, tgt_idx_k, tgt_comp_k, tgt_valid_k, cf_keep_mask,
            infonce_crit, _siglip, hn_idx=hn_idx,
        )
        if not math.isfinite(lv):
            raise RuntimeError(f"[{cfg.name}] non-finite loss: {lv}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
        _opt.step()
        return lv, st

    # Warmup (4 steps, excluded from wall-clock timing & FLOPs)
    model.train()
    live_index: torch.Tensor | None = None
    refresh_times_s: list[float] = []
    if cfg.use_live_hn:
        t_r0 = time.perf_counter()
        live_index = build_live_catalog_index(model, catalog, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        refresh_times_s.append(time.perf_counter() - t_r0)

    t_warm_0 = time.perf_counter()
    for wi in range(4):
        b = _next_batch()
        _run_step(b, live_index)
        if wi == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_warm_0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    warm_step_s = max(1e-3, (time.perf_counter() - t_warm_0) / 3.0)
    # Include amortized index-refresh cost in est_total_steps so cosine schedule finishes near wall_clock_s
    amort_refresh_s = (refresh_times_s[0] / float(max(1, cfg.hn_refresh_interval))) if (cfg.use_live_hn and refresh_times_s) else 0.0
    est_total_steps = max(40, int(round(wall_clock_s / (warm_step_s + amort_refresh_s))))
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

    # Timed training loop (refresh time IS honestly included inside wall_clock_s!)
    step = 0
    loss_hist: list[float] = []
    infonce_hist: list[float] = []
    siglip_hist: list[float] = []
    curve: list[dict[str, Any]] = []
    best_probe_ndcg = -1.0
    best_probe_step = 0
    best_ema_cpu: dict[str, torch.Tensor] | None = None
    t_train_start = time.perf_counter()
    next_eval_at = eval_interval_s

    while True:
        now = time.perf_counter()
        if step > 0 and (now - t_train_start) >= wall_clock_s:
            break
        if cfg.use_live_hn and step > 0 and (step % cfg.hn_refresh_interval == 0):
            t_r0 = time.perf_counter()
            del live_index
            live_index = build_live_catalog_index(model, catalog, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            refresh_times_s.append(time.perf_counter() - t_r0)

        lr_mult = _cosine_lr_mult(step, cfg.lr_warmup_steps, est_total_steps, cfg.min_lr_ratio)
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * lr_mult

        b = _next_batch()
        lv, st = _run_step(b, live_index)
        step += 1
        if ema is not None:
            ema.update(model, step)
        loss_hist.append(lv)
        infonce_hist.append(st["infonce"])
        siglip_hist.append(st["siglip"])

        if step % 50 == 0:
            rss = _rss_gib()
            if rss > max_rss_gib:
                raise MemoryError(f"[{cfg.name}] RSS {rss:.2f} GiB > {max_rss_gib:.2f} GiB")

        elapsed_now = time.perf_counter() - t_train_start
        if eval_interval_s > 0.0 and elapsed_now >= next_eval_at and elapsed_now < wall_clock_s - 8.0:
            t_ev0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if ema is not None:
                ema.apply_to(model)
            probe_m = evaluate_split(
                model, catalog, data, data.micro_val_users[:1024], data.val_cands[:1024], device, batch_size=64
            )
            if probe_m["ndcg_at_10"] > best_probe_ndcg:
                best_probe_ndcg = probe_m["ndcg_at_10"]
                best_probe_step = step
                best_ema_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ema is not None:
                ema.restore(model)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ev_dt = time.perf_counter() - t_ev0
            t_train_start += ev_dt
            cur_t = time.perf_counter() - t_train_start
            curve.append({
                "train_s": round(cur_t, 2),
                "step": step,
                "lr": round(base_lrs[0] * lr_mult, 6),
                "loss": round(float(np.mean(loss_hist[-20:])), 4),
                "infonce": round(float(np.mean(infonce_hist[-20:])), 4),
                "siglip": round(float(np.mean(siglip_hist[-20:])), 4),
                **probe_m,
            })
            print(
                f"  [{cfg.name}] t={cur_t:.1f}s step={step} lr={curve[-1]['lr']:.2e} "
                f"loss={curve[-1]['loss']:.4f} val1k_ndcg10={probe_m['ndcg_at_10']:.4f} "
                f"mrr={probe_m['mrr']:.4f} auc={probe_m['roc_auc']:.4f} bpp={probe_m['bits_per_play']:.3f}",
                flush=True,
            )
            next_eval_at = cur_t + eval_interval_s

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_elapsed = time.perf_counter() - t_train_start

    # Final full micro_val evals: final_raw, final_ema, and best_probe_ema (if tracked)
    t_eval = time.perf_counter()
    raw_val_metrics = evaluate_split(
        model, catalog, data, data.micro_val_users, data.val_cands, device, batch_size=64
    )
    final_ema_metrics = raw_val_metrics
    selected_source = "final_raw"
    selected_step = step
    selected_metrics = raw_val_metrics
    selected_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if ema is not None:
        ema.apply_to(model)
        final_ema_metrics = evaluate_split(
            model, catalog, data, data.micro_val_users, data.val_cands, device, batch_size=64
        )
        selected_source = "final_ema"
        selected_step = step
        selected_metrics = final_ema_metrics
        selected_state_cpu = ema.cpu_state_dict(model)
        ema.restore(model)

    best_probe_full_metrics = None
    if best_ema_cpu is not None and best_probe_step != step:
        cur_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_ema_cpu)
        best_probe_full_metrics = evaluate_split(
            model, catalog, data, data.micro_val_users, data.val_cands, device, batch_size=64
        )
        if best_probe_full_metrics["ndcg_at_10"] > selected_metrics["ndcg_at_10"]:
            selected_source = f"best_ema@step{best_probe_step}"
            selected_step = best_probe_step
            selected_metrics = best_probe_full_metrics
            selected_state_cpu = best_ema_cpu
        model.load_state_dict(cur_backup)
        del cur_backup
    eval_s = time.perf_counter() - t_eval

    mutant_metrics = None
    if run_noise_mutant:
        if ema is not None:
            model.load_state_dict(selected_state_cpu)
        mutant_metrics = evaluate_split(
            model, catalog, data, data.micro_val_users[:512], data.val_cands[:512], device,
            batch_size=64, noise_mutant=True, mutant_seed=seed + 777,
        )

    # Active-head dead gradient check (exclude unused skip_veto/neg_*)
    n_zero_grads = n_grad_elems = n_zero_active = n_active_elems = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            ne = p.grad.numel()
            nz = int((p.grad == 0).sum().item())
            n_grad_elems += ne
            n_zero_grads += nz
            if ("skip_veto" not in name) and ("neg_" not in name):
                n_active_elems += ne
                n_zero_active += nz
    dead_grad_frac = n_zero_grads / max(1, n_grad_elems)
    dead_grad_frac_active = n_zero_active / max(1, n_active_elems)

    total_flops = float(flops_per_step) * float(step)
    achieved_tflops = (total_flops / max(train_elapsed, 1e-6)) / 1e12
    mfu_theo = achieved_tflops / RADEON_8060S_THEO_BF16_TFLOPS
    mfu_emp = achieved_tflops / RADEON_8060S_EMP_BF16_TFLOPS
    mem = _mem_snapshot(device)

    ckpt_str = ""
    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(mcfg),
                "arm_config": cfg.to_dict(),
                "model_state": selected_state_cpu,
                "selected_source": selected_source,
                "selected_step": selected_step,
                "total_steps": step,
                "val_metrics": selected_metrics,
                "final_ema_metrics": final_ema_metrics,
                "raw_val_metrics": raw_val_metrics,
                "train_elapsed_s": train_elapsed,
            },
            save_ckpt_path,
        )
        ckpt_str = str(save_ckpt_path)

    rec = {
        "name": cfg.name,
        "config": cfg.to_dict(),
        "config_hash": _hash_config(cfg.to_dict()),
        "n_params": n_params,
        "steps": step,
        "est_total_steps": est_total_steps,
        "train_elapsed_s": round(train_elapsed, 2),
        "eval_s": round(eval_s, 2),
        "steps_per_sec": round(step / max(train_elapsed, 1e-6), 3),
        "ms_per_step": round(1000.0 * train_elapsed / max(step, 1), 2),
        "flops_per_step_gflop": round(flops_per_step / 1e9, 3),
        "total_flops": total_flops,
        "achieved_tflops": round(achieved_tflops, 4),
        "mfu_theo_pct": round(100.0 * mfu_theo, 2),
        "mfu_emp_pct": round(100.0 * mfu_emp, 2),
        "strict_mfu_30_pass": bool(mfu_theo >= STRICT_MFU_FLOOR),
        "loss_first": round(loss_hist[0], 5),
        "tail_loss": round(float(np.mean(loss_hist[-min(50, len(loss_hist)):])), 5),
        "selected_source": selected_source,
        "selected_step": selected_step,
        "val_metrics": selected_metrics,
        "final_ema_metrics": final_ema_metrics,
        "raw_val_metrics": raw_val_metrics,
        "best_probe_full_metrics": best_probe_full_metrics,
        "mutant_metrics": mutant_metrics,
        "curve": curve,
        "hn_refresh_count": len(refresh_times_s),
        "hn_refresh_mean_s": round(float(np.mean(refresh_times_s)), 3) if refresh_times_s else 0.0,
        "dead_grad_frac": round(dead_grad_frac, 6),
        "dead_grad_frac_active_heads": round(dead_grad_frac_active, 6),
        "mem": mem,
        "artifact_path": ckpt_str,
        "leakage_guard": data.leakage_guard.to_dict(),
    }

    del model, optimizer, siglip_crit, ema, live_index, best_ema_cpu, selected_state_cpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def _default_v2_arms(lr: float) -> list[Phase3V2ArmConfig]:
    return [
        Phase3V2ArmConfig(
            name="v2_base_cos_reg",
            lr=lr,
            weight_decay=0.05,
            dropout=0.15,
            w_infonce=1.0,
            w_siglip=0.0,
            use_dwell_weighting=False,
        ),
        Phase3V2ArmConfig(
            name="hybrid_infonce_siglip_dwell",
            lr=lr,
            weight_decay=0.05,
            dropout=0.15,
            w_infonce=1.0,
            w_siglip=0.5,
            use_dwell_weighting=True,
        ),
        Phase3V2ArmConfig(
            name="hybrid_k5_multistep",
            lr=lr,
            weight_decay=0.05,
            dropout=0.15,
            w_infonce=1.0,
            w_siglip=0.5,
            use_dwell_weighting=True,
            k_multistep=5,
            k_time_decay=0.70,
        ),
        Phase3V2ArmConfig(
            name="hybrid_k5_live_hn",
            lr=lr,
            weight_decay=0.05,
            dropout=0.15,
            w_infonce=1.0,
            w_siglip=0.5,
            use_dwell_weighting=True,
            k_multistep=5,
            k_time_decay=0.70,
            use_live_hn=True,
            hn_refresh_interval=150,
            hn_pool_size=64,
            hn_skip_top=4,
            hn_n_hard=16,
            hn_mask_same_artist=True,
        ),
        Phase3V2ArmConfig(
            name="hybrid_k5_live_hn_pe3_normuon",
            lr=lr,
            weight_decay=0.05,
            dropout=0.15,
            w_infonce=1.0,
            w_siglip=0.5,
            use_dwell_weighting=True,
            k_multistep=5,
            k_time_decay=0.70,
            use_live_hn=True,
            hn_refresh_interval=150,
            hn_pool_size=64,
            hn_skip_top=4,
            hn_n_hard=16,
            hn_mask_same_artist=True,
            use_polar_normuon=True,
            muon_lr_mult=1.0,
        ),
    ]


def _run_selftest(args: argparse.Namespace) -> int:
    """Fast adversarial mutant + real-data read-only invariants check."""
    print("[selftest] 1. Polar Express 3-step orthogonality check...", flush=True)
    g = torch.randn(64, 32)
    q = zeropower_via_polar_express3(g.to(torch.float32))
    sv = torch.linalg.svdvals(q)
    assert torch.isfinite(q).all()
    assert float(sv.max().item()) < 1.05, f"PE3 max sv too high: {sv.max().item()}"
    assert float(sv.min().item()) > 0.85, f"PE3 min sv too low: {sv.min().item()}"
    print(f"  PASS sv=[{sv.min().item():.4f}, {sv.max().item():.4f}]", flush=True)

    print("[selftest] 2. Real-data K=5 prefix/target/eval disjointness check...", flush=True)
    t_ids = [str(x) for x in json.loads((Path(args.emb_dir) / "manifest.json").read_text(encoding="utf-8"))["track_ids"]]
    data = WideArtistDisjointData(
        Path(args.shards_dir), Path(args.wave34_manifest), t_ids, hist_len=args.hist_len, seed=args.seed
    )
    bu = data.train_users[:512]
    b = sample_train_batch_k5_np(data, bu, k_max=5)
    valid_h = b["h_idx"][b["h_mask"]]
    valid_t = b["tgt_idx"][b["tgt_valid"]]
    assert not data.eval_target_tracks_arr[valid_h].any(), "eval target leaked into K=5 history!"
    assert not data.eval_target_tracks_arr[valid_t].any(), "eval target leaked into K=5 targets!"
    # Auxiliary future targets (slots 1..4) must NEVER appear inside that user's prefix
    for i in range(len(bu)):
        pref = set(b["h_idx"][i][b["h_mask"][i]].tolist())
        for k in range(1, 5):
            if b["tgt_valid"][i, k]:
                assert int(b["tgt_idx"][i, k]) not in pref, f"aux target slot {k} leaked into prefix for row {i}!"
    mean_k = float(b["tgt_valid"].sum(axis=1).mean())
    print(f"  PASS overlap=0, aux-in-prefix=0, mean_valid_targets={mean_k:.3f}", flush=True)

    print("[selftest] 3. Live HN masking mutant (forbidden eval targets + history + positives)...", flush=True)
    n_cat = len(t_ids)
    allowed = torch.from_numpy(~data.eval_target_tracks_arr)
    rng_t = torch.Generator().manual_seed(123)
    fake_idx = F.normalize(torch.randn(n_cat, 32, generator=rng_t), dim=-1)
    # Plant poison: make eval targets have huge similarity to query 0
    fake_q = F.normalize(torch.randn(8, 2, 32, generator=rng_t), dim=-1)
    eval_ids = np.where(data.eval_target_tracks_arr)[0][:10]
    fake_idx[eval_ids] = fake_q[0, 0] * 10.0
    picked = mine_live_hard_negatives(
        fake_q,
        fake_idx,
        allowed,
        torch.from_numpy(b["h_idx"][:8]),
        torch.from_numpy(b["h_mask"][:8]),
        torch.from_numpy(b["tgt_idx"][:8]),
        torch.from_numpy(b["tgt_valid"][:8]),
        pool_size=32, skip_top=2, n_hard=8,
    )
    assert bool(allowed[picked].all().item()), "poisoned eval target leaked into mined HNs!"
    for i in range(8):
        pset = set(picked[i].tolist())
        hset = set(b["h_idx"][i][b["h_mask"][i]].tolist())
        tset = set(b["tgt_idx"][i][b["tgt_valid"][i]].tolist())
        assert pset.isdisjoint(hset), "history leaked into mined HNs!"
        assert pset.isdisjoint(tset), "positive target leaked into mined HNs!"
    print("  PASS poisoned eval targets, history, and positives 100% masked", flush=True)

    print("[selftest] 4. NorMuon optimizer step + finite update + EMA apply/restore...", flush=True)
    lin = nn.Linear(32, 16)
    opt = PolarNorMuonHybrid(build_muon_param_groups(lin, lr=1e-2, weight_decay=0.05), lr=1e-2, weight_decay=0.05)
    ema = ModelEMA(lin, decay=0.9)
    x = torch.randn(4, 32)
    loss = lin(x).pow(2).mean()
    loss.backward()
    opt.step()
    ema.update(lin, 1)
    w_raw = lin.weight.detach().clone()
    ema.apply_to(lin)
    assert torch.isfinite(lin.weight).all()
    assert not torch.allclose(lin.weight, w_raw), "EMA shadow should differ from raw after step"
    ema.restore(lin)
    assert torch.allclose(lin.weight, w_raw), "EMA restore mismatch"
    print("  PASS PolarNorMuonHybrid + ModelEMA finite and reversible", flush=True)
    print("[selftest] ALL CHECKS PASSED", flush=True)
    return 0


def _write_summary_md(
    out_dir: Path,
    *,
    gpu_name: str,
    cat_info: dict[str, Any],
    data_summary: dict[str, Any],
    arms_1x: list[dict[str, Any]],
    confirm_base: dict[str, Any] | None,
    confirm_win: dict[str, Any] | None,
    final_audit: dict[str, Any] | None,
) -> None:
    base_1x = arms_1x[0]
    b_ndcg = base_1x["val_metrics"]["ndcg_at_10"]
    b_auc = base_1x["val_metrics"]["roc_auc"]
    lines = [
        "# Phase 3 v2 Local Radeon 8060S (`gfx1151`) Data-Multiplier Stack (#652)",
        "",
        f"- **hardware / runtime:** {gpu_name} (`hip={getattr(torch.version, 'hip', None)}`, `torch={torch.__version__}`), eager ROCm (`--no-compile`, `ROCFFT_RTC_PROCESS=0`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, no `expandable_segments`, no `rocprofv3`), `$0` local compute.",
        f"- **catalog:** `v2.3.1-polish` {cat_info['n_tracks']:,} tracks fp16 (`{cat_info['catalog_gib']} GiB`, `global_acoustic_dim={cat_info['global_acoustic_dim']}`, `cf_dim={cat_info['cf_dim']}`, `ckpt_sha256={cat_info['ckpt_sha256'][:16]}...`).",
        f"- **zero-leakage split (`{data_summary['leakage_guard']['split_id']}`):** {data_summary['n_train_users']:,} train / {data_summary['n_micro_val_users']:,} `micro_val` / {data_summary['n_final_test_users']:,} `final_test` ({data_summary['n_val_artists']} val / {data_summary['n_test_artists']} test unseen artists, `0` track/artist overlap, {data_summary['train_hist_eval_track_events_scrubbed']:,} eval-target events scrubbed).",
        "- **shared v2 regularization:** cosine LR decay (20-step warmup -> `0.05x`), `weight_decay=0.05`, `dropout=0.15`, `cf_dropout_prob=0.25`, `ModelEMA(decay=0.995)` with best-val checkpoint tracking.",
        "",
        "## 1x Equal-Wall-Clock Sweep (`240s` each, full `micro_val`: 5,868 users)",
        "",
        "| arm | selected | `ndcg@10` | d_ndcg vs v2_base | `mrr` | `r@10` | `r@1` | `roc_auc` | d_auc | `bpp` | `final_ema` ndcg | steps | TFLOPS | mfu (theo/emp) | active dead grad |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in arms_1x:
        m = r["val_metrics"]
        fe = r["final_ema_metrics"]
        lines.append(
            f"| `{r['name']}` | `{r['selected_source']}` | **{m['ndcg_at_10']:.5f}** | {m['ndcg_at_10']-b_ndcg:+.5f} | "
            f"{m['mrr']:.5f} | {m['recall_at_10']:.5f} | {m['recall_at_1']:.5f} | {m['roc_auc']:.5f} | "
            f"{m['roc_auc']-b_auc:+.5f} | {m['bits_per_play']:.4f} | {fe['ndcg_at_10']:.5f} | {r['steps']} | "
            f"{r['achieved_tflops']:.3f} | {r['mfu_theo_pct']:.2f}% / {r['mfu_emp_pct']:.2f}% | {r['dead_grad_frac_active_heads']:.6f} |"
        )
    if confirm_base is not None:
        lines += [
            "",
            "## 3x Scale-Transfer Confirmation (`720s` each, full `micro_val`)",
            "",
            "| arm | selected | `ndcg@10` | `mrr` | `r@10` | `r@1` | `roc_auc` | `bpp` | `final_ema` ndcg | steps | TFLOPS | mfu (theo/emp) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in [x for x in (confirm_base, confirm_win) if x is not None]:
            m = r["val_metrics"]
            fe = r["final_ema_metrics"]
            lines.append(
                f"| `{r['name']}` | `{r['selected_source']}` | **{m['ndcg_at_10']:.5f}** | {m['mrr']:.5f} | "
                f"{m['recall_at_10']:.5f} | {m['recall_at_1']:.5f} | {m['roc_auc']:.5f} | {m['bits_per_play']:.4f} | "
                f"{fe['ndcg_at_10']:.5f} | {r['steps']} | {r['achieved_tflops']:.3f} | {r['mfu_theo_pct']:.2f}% / {r['mfu_emp_pct']:.2f}% |"
            )
    if final_audit is not None:
        p = final_audit["promoted"]["with_cf"]
        pz = final_audit["promoted"]["zero_cf_audio_only"]
        pm = final_audit["promoted"]["noise_mutant"]
        b = final_audit["baseline_3x"]["with_cf"]
        bz = final_audit["baseline_3x"]["zero_cf_audio_only"]
        lines += [
            "",
            f"## Sealed Untouched `final_test` Audit (`{final_audit['split_id']}`, 6,054 users, 755 unseen artists)",
            "",
            "| model | regime | `ndcg@10` | `mrr` | `r@10` | `r@1` | `roc_auc` | `bpp` |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            f"| `{final_audit['promoted_name']}` | `with_cf` | **{p['ndcg_at_10']:.5f}** | {p['mrr']:.5f} | {p['recall_at_10']:.5f} | {p['recall_at_1']:.5f} | {p['roc_auc']:.5f} | {p['bits_per_play']:.4f} |",
            f"| `{final_audit['promoted_name']}` | `zero_cf` | {pz['ndcg_at_10']:.5f} | {pz['mrr']:.5f} | {pz['recall_at_10']:.5f} | {pz['recall_at_1']:.5f} | {pz['roc_auc']:.5f} | {pz['bits_per_play']:.4f} |",
            f"| `{final_audit['promoted_name']}` | `noise_mutant` | {pm['ndcg_at_10']:.5f} | {pm['mrr']:.5f} | {pm['recall_at_10']:.5f} | {pm['recall_at_1']:.5f} | {pm['roc_auc']:.5f} | {pm['bits_per_play']:.4f} |",
            f"| `v2_base_cos_reg` (3x) | `with_cf` | {b['ndcg_at_10']:.5f} | {b['mrr']:.5f} | {b['recall_at_10']:.5f} | {b['recall_at_1']:.5f} | {b['roc_auc']:.5f} | {b['bits_per_play']:.4f} |",
            f"| `v2_base_cos_reg` (3x) | `zero_cf` | {bz['ndcg_at_10']:.5f} | {bz['mrr']:.5f} | {bz['recall_at_10']:.5f} | {bz['recall_at_1']:.5f} | {bz['roc_auc']:.5f} | {bz['bits_per_play']:.4f} |",
        ]
    else:
        lines += ["", "- **`final_test` remains strictly sealed and untouched** (winner did not cleanly beat `v2_base_cos_reg` on both ranking and calibration at 3x)."]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("selftest", "pilot", "sweep", "confirm-only"), default="sweep")
    ap.add_argument("--emb-dir", default="data/wave4_v231_polish_embeddings")
    ap.add_argument("--shards-dir", default="outputs/lb_user_scale/taste_shards_100k_wide")
    ap.add_argument("--wave34-manifest", default="outputs/lb_user_scale/stage2_wide_pairs/wave34_train_manifest.json")
    ap.add_argument("--out-dir", default="outputs/phase3_v2_local")
    ap.add_argument("--preset", default="base", choices=("small", "base", "medium", "large"))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--hist-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wall-clock-s", type=float, default=240.0)
    ap.add_argument("--scale-factor", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-rss-gib", type=float, default=17.5)
    ap.add_argument("--pilot-s", type=float, default=20.0)
    ap.add_argument("--arm-filter", default="", help="Optional comma-separated arm names to run in pilot/sweep")
    ap.add_argument("--skip-pe3", action="store_true")
    args = ap.parse_args(argv)

    if os.environ.get("PYTORCH_HIP_ALLOC_CONF", "").find("expandable_segments") >= 0:
        raise RuntimeError("Refusing to run with expandable_segments in PYTORCH_HIP_ALLOC_CONF")

    if args.mode == "selftest":
        return _run_selftest(args)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device unavailable; use .venv-rocm")
    device = torch.device("cuda")
    if getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[phase3-v2] device={gpu_name} hip={getattr(torch.version, 'hip', None)} torch={torch.__version__}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    catalog, track_ids, cat_info = _load_v231_catalog(Path(args.emb_dir), device, include_clap2_l=True)
    print(f"[phase3-v2] catalog: {json.dumps(cat_info)} mem={_mem_snapshot(device)}", flush=True)

    data = WideArtistDisjointData(
        Path(args.shards_dir), Path(args.wave34_manifest), track_ids, hist_len=args.hist_len, seed=args.seed
    )
    print(f"[phase3-v2] split: {json.dumps(data.summary)}", flush=True)

    allowed_catalog_mask = torch.from_numpy(~data.eval_target_tracks_arr).to(device=device, dtype=torch.bool)
    track_artist_np = build_track_artist_array(Path(args.wave34_manifest), len(track_ids))
    track_artist_t = torch.from_numpy(track_artist_np).to(device=device, dtype=torch.long)

    arms = _default_v2_arms(args.lr)
    if args.skip_pe3:
        arms = [a for a in arms if not a.use_polar_normuon]
    if args.arm_filter.strip():
        want = {x.strip() for x in args.arm_filter.split(",") if x.strip()}
        arms = [a for a in arms if a.name in want]

    if args.mode == "pilot":
        for cfg in arms:
            print(f"\n=== [PILOT {args.pilot_s:.0f}s] {cfg.name} ===", flush=True)
            rec = run_v2_arm(
                cfg, preset=args.preset, catalog=catalog, cat_info=cat_info, data=data,
                allowed_catalog_mask=allowed_catalog_mask, track_artist_t=track_artist_t,
                device=device, wall_clock_s=args.pilot_s, batch_size=args.batch_size,
                seed=args.seed, eval_interval_s=0.0, run_noise_mutant=False,
            )
            print(
                f"  PILOT {cfg.name}: steps={rec['steps']} ({rec['ms_per_step']} ms/step) "
                f"loss={rec['loss_first']:.3f}->{rec['tail_loss']:.3f} "
                f"ndcg10={rec['val_metrics']['ndcg_at_10']:.4f} auc={rec['val_metrics']['roc_auc']:.4f} "
                f"hn_ref={rec['hn_refresh_count']}x{rec['hn_refresh_mean_s']:.2f}s "
                f"vram_peak={rec['mem'].get('vram_peak_gib',0):.2f}G rss={rec['mem']['rss_gib']:.2f}G",
                flush=True,
            )
        return 0

    ledger_path = out_dir / "experiments.jsonl"
    if args.mode == "sweep" and ledger_path.exists():
        ledger_path.unlink()

    def _append(entry: dict[str, Any]) -> None:
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    arms_1x: list[dict[str, Any]] = []
    if args.mode == "sweep":
        for cfg in arms:
            print(f"\n=== [1x {args.wall_clock_s:.0f}s] {cfg.name} ===", flush=True)
            ckpt_p = ckpt_dir / f"{cfg.name}_1x.pt"
            rec = run_v2_arm(
                cfg, preset=args.preset, catalog=catalog, cat_info=cat_info, data=data,
                allowed_catalog_mask=allowed_catalog_mask, track_artist_t=track_artist_t,
                device=device, wall_clock_s=args.wall_clock_s, batch_size=args.batch_size,
                seed=args.seed, save_ckpt_path=ckpt_p, max_rss_gib=args.max_rss_gib,
                eval_interval_s=60.0, run_noise_mutant=True,
            )
            rec["role"] = "baseline" if cfg.name == "v2_base_cos_reg" else "candidate"
            rec["scale_factor"] = 1.0
            rec["run_id"] = f"{cfg.name}_s1_{uuid.uuid4().hex[:8]}"
            _append(rec)
            arms_1x.append(rec)
            m = rec["val_metrics"]
            print(
                f"  DONE {cfg.name}_1x ({rec['selected_source']}): ndcg@10={m['ndcg_at_10']:.5f} "
                f"mrr={m['mrr']:.5f} r@10={m['recall_at_10']:.5f} auc={m['roc_auc']:.5f} "
                f"bpp={m['bits_per_play']:.4f} steps={rec['steps']} "
                f"tflops={rec['achieved_tflops']:.3f} mfu={rec['mfu_theo_pct']:.2f}%/{rec['mfu_emp_pct']:.2f}%",
                flush=True,
            )
            _write_summary_md(
                out_dir, gpu_name=gpu_name, cat_info=cat_info, data_summary=data.summary,
                arms_1x=arms_1x, confirm_base=None, confirm_win=None, final_audit=None,
            )
    else:
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("scale_factor") == 1.0:
                arms_1x.append(r)

    # Pick top 1x winner among non-baseline arms (preferring combined ranking + calibration gain)
    base_1x = next(r for r in arms_1x if r["name"] == "v2_base_cos_reg")
    cands_1x = [r for r in arms_1x if r["name"] != "v2_base_cos_reg"]
    def _rank_key(r: dict[str, Any]) -> tuple[float, float, float]:
        m = r["val_metrics"]
        bm = base_1x["val_metrics"]
        # Require positive ndcg or clear composite improvement (ndcg + 0.5*auc_gain)
        comp = (m["ndcg_at_10"] - bm["ndcg_at_10"]) + 0.5 * (m["roc_auc"] - bm["roc_auc"])
        return (m["ndcg_at_10"], comp, m["roc_auc"])

    cands_1x.sort(key=_rank_key, reverse=True)
    # Pick candidate with highest composite if it also beats or ties base on ndcg; else highest ndcg
    beats_both = [
        r for r in cands_1x
        if r["val_metrics"]["ndcg_at_10"] > base_1x["val_metrics"]["ndcg_at_10"]
        and r["val_metrics"]["roc_auc"] > base_1x["val_metrics"]["roc_auc"]
    ]
    winner_1x = max(beats_both, key=lambda r: r["val_metrics"]["ndcg_at_10"]) if beats_both else cands_1x[0]
    base_cfg = Phase3V2ArmConfig(**base_1x["config"])
    win_cfg = Phase3V2ArmConfig(**winner_1x["config"])
    print(
        f"\n[phase3-v2] selected 1x winner for 3x confirm: {win_cfg.name} "
        f"(ndcg@10={winner_1x['val_metrics']['ndcg_at_10']:.5f} vs base={base_1x['val_metrics']['ndcg_at_10']:.5f}, "
        f"auc={winner_1x['val_metrics']['roc_auc']:.5f} vs base={base_1x['val_metrics']['roc_auc']:.5f})",
        flush=True,
    )

    scale_wall_s = args.wall_clock_s * args.scale_factor
    print(f"\n=== [3x {scale_wall_s:.0f}s] {base_cfg.name} ===", flush=True)
    base_3x_ckpt = ckpt_dir / f"{base_cfg.name}_3x.pt"
    confirm_base = run_v2_arm(
        base_cfg, preset=args.preset, catalog=catalog, cat_info=cat_info, data=data,
        allowed_catalog_mask=allowed_catalog_mask, track_artist_t=track_artist_t,
        device=device, wall_clock_s=scale_wall_s, batch_size=args.batch_size,
        seed=args.seed, save_ckpt_path=base_3x_ckpt, max_rss_gib=args.max_rss_gib,
        eval_interval_s=120.0, run_noise_mutant=True,
    )
    confirm_base["role"] = "baseline"
    confirm_base["scale_factor"] = args.scale_factor
    confirm_base["run_id"] = f"{base_cfg.name}_s{args.scale_factor:g}_{uuid.uuid4().hex[:8]}"
    _append(confirm_base)
    bm3 = confirm_base["val_metrics"]
    print(
        f"  DONE {base_cfg.name}_3x ({confirm_base['selected_source']}): ndcg@10={bm3['ndcg_at_10']:.5f} "
        f"mrr={bm3['mrr']:.5f} r@10={bm3['recall_at_10']:.5f} auc={bm3['roc_auc']:.5f} "
        f"bpp={bm3['bits_per_play']:.4f} steps={confirm_base['steps']}",
        flush=True,
    )

    print(f"\n=== [3x {scale_wall_s:.0f}s] {win_cfg.name} ===", flush=True)
    win_3x_ckpt = ckpt_dir / f"{win_cfg.name}_3x.pt"
    confirm_win = run_v2_arm(
        win_cfg, preset=args.preset, catalog=catalog, cat_info=cat_info, data=data,
        allowed_catalog_mask=allowed_catalog_mask, track_artist_t=track_artist_t,
        device=device, wall_clock_s=scale_wall_s, batch_size=args.batch_size,
        seed=args.seed, save_ckpt_path=win_3x_ckpt, max_rss_gib=args.max_rss_gib,
        eval_interval_s=120.0, run_noise_mutant=True,
    )
    confirm_win["role"] = "scale_transfer"
    confirm_win["scale_factor"] = args.scale_factor
    confirm_win["run_id"] = f"{win_cfg.name}_s{args.scale_factor:g}_{uuid.uuid4().hex[:8]}"
    _append(confirm_win)
    wm3 = confirm_win["val_metrics"]
    print(
        f"  DONE {win_cfg.name}_3x ({confirm_win['selected_source']}): ndcg@10={wm3['ndcg_at_10']:.5f} "
        f"mrr={wm3['mrr']:.5f} r@10={wm3['recall_at_10']:.5f} auc={wm3['roc_auc']:.5f} "
        f"bpp={wm3['bits_per_play']:.4f} steps={confirm_win['steps']}",
        flush=True,
    )

    cleanly_wins = (
        math.isfinite(wm3["ndcg_at_10"]) and math.isfinite(wm3["roc_auc"])
        and wm3["ndcg_at_10"] > bm3["ndcg_at_10"]
        and wm3["mrr"] > bm3["mrr"]
        and wm3["roc_auc"] > bm3["roc_auc"]
        and wm3["bits_per_play"] < bm3["bits_per_play"]
    )
    print(
        f"\n[phase3-v2] 3x gate check (win vs base): "
        f"d_ndcg={wm3['ndcg_at_10']-bm3['ndcg_at_10']:+.5f} "
        f"d_mrr={wm3['mrr']-bm3['mrr']:+.5f} "
        f"d_auc={wm3['roc_auc']-bm3['roc_auc']:+.5f} "
        f"d_bpp={wm3['bits_per_play']-bm3['bits_per_play']:+.4f} -> cleanly_wins={cleanly_wins}",
        flush=True,
    )

    final_audit: dict[str, Any] | None = None
    promoted_name = base_cfg.name
    promoted_rec = confirm_base
    if cleanly_wins:
        promoted_name = win_cfg.name
        promoted_rec = confirm_win
        assert not data.final_test_guard.is_unlocked, "final_test prematurely unlocked!"
        unlocked = data.final_test_guard.unlock_for_final_audit(
            reason=f"post-3x-confirm single audit for promoted={promoted_name}"
        )
        te_users = np.array([u for u, _ in unlocked], dtype=np.int64)
        te_cands = np.stack([c for _, c in unlocked], axis=0)

        def _eval_ckpt(ckpt_path: Path) -> dict[str, Any]:
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            mcfg = TasteXfmrConfig(**sd["config"])
            m = UserTasteTransformer(mcfg).to(device=device)
            m.load_state_dict(sd["model_state"])
            full = evaluate_split(m, catalog, data, te_users, te_cands, device, batch_size=64, zero_cf=False)
            zcf = evaluate_split(m, catalog, data, te_users, te_cands, device, batch_size=64, zero_cf=True)
            mut = evaluate_split(m, catalog, data, te_users[:512], te_cands[:512], device, batch_size=64, noise_mutant=True, mutant_seed=args.seed + 999)
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return {"with_cf": full, "zero_cf_audio_only": zcf, "noise_mutant": mut}

        print(f"\n=== [FINAL TEST - UNTOUCHED] promoted={promoted_name} vs {base_cfg.name} ===", flush=True)
        ft_win = _eval_ckpt(win_3x_ckpt)
        ft_base = _eval_ckpt(base_3x_ckpt)
        final_audit = {
            "split_id": data.final_test_guard.split_id,
            "promoted_name": promoted_name,
            "promoted": ft_win,
            "baseline_3x": ft_base,
            "delta_with_cf_ndcg10": ft_win["with_cf"]["ndcg_at_10"] - ft_base["with_cf"]["ndcg_at_10"],
            "delta_with_cf_mrr": ft_win["with_cf"]["mrr"] - ft_base["with_cf"]["mrr"],
            "delta_with_cf_auc": ft_win["with_cf"]["roc_auc"] - ft_base["with_cf"]["roc_auc"],
            "delta_with_cf_bpp": ft_win["with_cf"]["bits_per_play"] - ft_base["with_cf"]["bits_per_play"],
            "leakage_guard": data.leakage_guard.to_dict(),
        }
        _atomic_write_json(out_dir / "final_test_audit.json", final_audit)
        pw = ft_win["with_cf"]
        bw = ft_base["with_cf"]
        print(
            f"  FINAL TEST {promoted_name}: ndcg@10={pw['ndcg_at_10']:.5f} mrr={pw['mrr']:.5f} "
            f"r@10={pw['recall_at_10']:.5f} auc={pw['roc_auc']:.5f} bpp={pw['bits_per_play']:.4f}",
            flush=True,
        )
        print(
            f"  FINAL TEST {base_cfg.name}: ndcg@10={bw['ndcg_at_10']:.5f} mrr={bw['mrr']:.5f} "
            f"r@10={bw['recall_at_10']:.5f} auc={bw['roc_auc']:.5f} bpp={bw['bits_per_play']:.4f}",
            flush=True,
        )
    else:
        print("[phase3-v2] final_test kept SEALED (winner did not cleanly beat base on all 4 metrics).", flush=True)

    best_recipe = {
        "version": 2,
        "metric_name": "ndcg_at_10",
        "metric_direction": "higher_is_better",
        "hardware": gpu_name,
        "hip_version": getattr(torch.version, "hip", None),
        "compile_backend": "eager_no_compile",
        "preset": args.preset,
        "batch_size": args.batch_size,
        "hist_len": args.hist_len,
        "micro_wall_clock_s": args.wall_clock_s,
        "scale_transfer_factor": args.scale_factor,
        "active_name": promoted_name,
        "active_run_id": promoted_rec["run_id"],
        "active_config": promoted_rec["config"],
        "active_config_hash": promoted_rec["config_hash"],
        "active_val_metrics_3x": promoted_rec["val_metrics"],
        "baseline_3x_val_metrics": confirm_base["val_metrics"],
        "cleanly_wins_3x": bool(cleanly_wins),
        "final_test_unlocked": bool(final_audit is not None),
        "final_test_audit": final_audit,
        "data_summary": data.summary,
        "catalog_info": cat_info,
        "updated_at_s": time.time(),
    }
    _atomic_write_json(out_dir / "best_recipe.json", best_recipe)
    _write_summary_md(
        out_dir, gpu_name=gpu_name, cat_info=cat_info, data_summary=data.summary,
        arms_1x=arms_1x, confirm_base=confirm_base, confirm_win=confirm_win, final_audit=final_audit,
    )
    print(f"[phase3-v2] wrote outputs under {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
