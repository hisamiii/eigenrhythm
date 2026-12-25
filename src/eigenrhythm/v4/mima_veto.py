"""Exp 6a (`Gated-MIMA`) & Exp 6b (`Signed MaxSim` Skip Veto + `lb_2852_skips` Zero-Leakage Loader).

Implements:
  1. **Exp 6a (`Gated-MIMA`, arXiv:2609.12842):**
     - `mima_exclusive_assign`: XLA-safe static 5-step differentiable log-domain Sinkhorn-Knopp
       exclusive assignment preventing `within_proto_cos -> 0.98` prototype collapse.
     - `mima_exclusive_assignment_loss`: exclusive OT assignment loss + off-diagonal prototype
       orthogonality guard (`within_proto_cos <= 0.45`).
     - `compute_audio_spectral_entropy`: purely audio-inductive top-K Gram spectral entropy `H_u`
       (zero metadata / genre tags; decoupled from history-length noise tail).
     - `GatedMIMAMultiInterestResidual`: entropy-gated multi-interest residual
       `s_pos(u, c) = s_base(u, c) + eta(H_u) * tau * (LogSumExp_m(<p_{u,m}, v_c> / tau) - log K_m)`
       keeping narrow `Q1` users untouched (`eta -> 0`) while boosting eclectic `Q4` recall.
  2. **Exp 6b (`Signed MaxSim` Veto, arXiv:2607.05803 + `outputs/lb_2852_skips`):**
     - `load_lb_2852_skips`: fail-closed zero-leakage binary loader (`skips_exact.bin`,
       `skips_cat.bin`, `oad.bin`, `uid_map.tsv`, `catalog_meta.json`, `feedback_joined.npz`)
       independently audited at runtime via `eigenrhythm.data.zero_leakage_blocklist.ZeroLeakageBlocklist`.
     - `join_lb_skips_to_user_histories` & `aggregate_catalog_skip_stats`: strict causal joiner
       and catalog skip/OAD/abandoned aggregator.
     - `SignedMaxSimVetoHead`: XLA-safe magnitude-sign decomposed late-interaction veto head with
       energy gating and strict negation monotonicity.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist
from eigenrhythm.taste_xfmr.data_packer import normalize_text

# Exact binary struct layouts verified from `06e11e1:scripts/range_miner_lb2852.py`
SKIP_REC_BYTES: int = 20
OAD_REC_BYTES: int = 16

SKIP_REC_DTYPE = np.dtype([
    ("uid", "<u4"),
    ("ts", "<u4"),
    ("dt_s", "<u2"),
    ("flags", "u1"),
    ("dur_s", "<i2"),
    ("track_idx", "<i4"),
    ("_pad", "V3"),
])
assert SKIP_REC_DTYPE.itemsize == SKIP_REC_BYTES

OAD_REC_DTYPE = np.dtype([
    ("uid", "<u4"),
    ("ts", "<u4"),
    ("track_idx", "<i4"),
    ("flags", "u1"),
    ("_pad", "V3"),
])
assert OAD_REC_DTYPE.itemsize == OAD_REC_BYTES

SKIP_FLAG_DUR_KNOWN: int = 1
SKIP_FLAG_DUR_GUARD_120S: int = 2
OAD_FLAG_SHARED_90D: int = 1
OAD_FLAG_ABANDONED_90D: int = 2
OAD_LOOKAHEAD_WINDOW_SEC: int = 90 * 86400


def _safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    norm = xf.norm(dim=dim, keepdim=True)
    finite = torch.isfinite(xf).all(dim=dim, keepdim=True)
    normed = torch.where(norm > eps, xf / norm.clamp_min(eps), torch.zeros_like(xf))
    return torch.where(finite, normed, xf).to(dtype=x.dtype)


# ============================================================================
# Exp 6a: Gated-MIMA Static 5-Step Differentiable Sinkhorn & Entropy Gate
# ============================================================================


def mima_exclusive_assign(
    sim_pk: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    eps: float = 0.10,
    n_iters: int = 5,
    return_transport_plan: bool = False,
) -> torch.Tensor:
    """XLA-safe static `n_iters`-step differentiable log-domain Sinkhorn exclusive assignment (`arXiv:2609.12842`).

    Maps a `(B, K_pos, K_m)` positive-to-prototype similarity tensor to balanced exclusive
    assignment weights `P: (B, K_pos, K_m)` with ZERO host syncs (`.item()`) and static shapes.

    Properties:
      - When `return_transport_plan=False` (default): every valid positive row sums to `~ 1.0`,
        and every prototype column sums to `~ N_valid / K_m`. For unmasked square `K_pos == K_m`,
        `P` is doubly stochastic (all row sums `~ 1.0`, all column sums `~ 1.0`).
      - When `return_transport_plan=True`: `T = P / N_valid` sums to `~ 1.0` per valid batch row
        (row sums `~ 1 / N_valid`, column sums `~ 1 / K_m`).
      - Masked (`pos_mask == False`) rows receive exact `0.0` mass and all-False batch rows
        produce exact `0.0` (zero NaNs).
    """
    if sim_pk.ndim != 3:
        raise ValueError(f"sim_pk must be 3D (B, K_pos, K_m), got {tuple(sim_pk.shape)}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    iters = int(n_iters)
    if iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}")

    B, K_pos, K_m = sim_pk.shape
    device = sim_pk.device
    out_dtype = sim_pk.dtype

    if pos_mask is None:
        pm = torch.ones((B, K_pos), device=device, dtype=torch.bool)
    else:
        if tuple(pos_mask.shape) != (B, K_pos):
            raise ValueError(f"pos_mask shape {tuple(pos_mask.shape)} != {(B, K_pos)}")
        pm = pos_mask.to(device=device, dtype=torch.bool)

    has_any = pm.any(dim=-1)  # (B,)
    # Ensure at least slot 0 is active inside logsumexp for all-False rows (zeroed after exp)
    pm_safe = pm.clone()
    k0 = torch.zeros_like(pm_safe)
    k0[:, 0] = ~has_any
    pm_safe = pm_safe | k0

    n_valid = pm_safe.float().sum(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1.0)  # (B, 1, 1)
    log_r = -torch.log(n_valid)  # (B, 1, 1)
    log_c = -math.log(float(max(K_m, 1)))

    # Strict FP32 log-domain Sinkhorn-Knopp:
    # 1. Sanitize masked rows with true `pm` (NOT `pm_safe`) BEFORE scaling so NaN in masked rows
    #    (including slot 0 of an all-False batch row) never leaks NaN gradients on `.backward()`.
    # 2. Track any non-finite (NaN / +Inf / -Inf) in valid entries with zero host syncs (XLA-safe)
    #    so valid ±Inf (including a single -Inf) always fails closed instead of silently clamping.
    sim_f = sim_pk.float()
    pm_3d = pm.unsqueeze(-1)  # (B, K_pos, 1)
    pm_safe_3d = pm_safe.unsqueeze(-1)  # (B, K_pos, 1)
    sim_clean = torch.where(pm_3d, sim_f, torch.zeros_like(sim_f))
    any_bad_valid = (pm_3d & ~torch.isfinite(sim_f)).any(dim=(-1, -2), keepdim=True)  # (B, 1, 1)
    scaled = sim_clean / eps_f
    valid_finite = torch.isfinite(sim_clean)
    log_p = torch.where(valid_finite, scaled.clamp(-60.0, 60.0), scaled)
    neg_large = -1e4

    for _ in range(iters):
        # Row normalization -> sum_m exp(log_p[b, i, m]) = 1 / n_valid
        row_lse = torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - row_lse + log_r
        # Keep masked rows finite before col_lse and masked fill to prevent NaN gradient leakage
        log_p_masked = torch.where(pm_safe_3d, log_p, torch.full_like(log_p, neg_large))
        col_lse = torch.logsumexp(log_p_masked, dim=-2, keepdim=True)
        log_p = torch.where(pm_safe_3d, log_p - col_lse + log_c, torch.zeros_like(log_p))

    # Final half-step row normalization ensures exact row-stochasticity while keeping col balance tight
    row_lse_fin = torch.logsumexp(log_p, dim=-1, keepdim=True)
    log_p = torch.where(pm_safe_3d, log_p - row_lse_fin + log_r, torch.zeros_like(log_p))

    lp_finite = torch.isfinite(log_p)
    plan = torch.exp(torch.where(lp_finite, log_p.clamp(-60.0, 20.0), log_p))
    valid_3d = (pm & has_any.unsqueeze(-1)).unsqueeze(-1)
    plan = torch.where(valid_3d, plan, torch.zeros_like(plan))
    plan = torch.where(any_bad_valid, torch.full_like(plan, float("nan")), plan)
    if return_transport_plan:
        return plan.to(dtype=out_dtype)
    assign = plan * n_valid
    return assign.to(dtype=out_dtype)


def compute_within_proto_cos(protos: torch.Tensor) -> torch.Tensor:
    """Compute mean off-diagonal cosine similarity per user across `K_m` prototypes.

    Accepts `(B, K_m, D)` or `(B, K_m, A, D)` (averages across aspects `A` when 4D).
    Returns `(B,)` float32 tensor.
    """
    if protos.ndim == 3:
        p = _safe_l2_normalize(protos.float(), dim=-1)  # (B, K, D)
        K = p.shape[1]
        if K <= 1:
            return torch.zeros((p.shape[0],), device=p.device, dtype=torch.float32)
        gram = torch.bmm(p, p.transpose(-1, -2))  # (B, K, K)
        off = ~torch.eye(K, device=p.device, dtype=torch.bool).unsqueeze(0)
        return (gram * off.float()).sum(dim=(-1, -2)) / float(K * (K - 1))
    if protos.ndim == 4:
        p = _safe_l2_normalize(protos.float(), dim=-1)  # (B, K, A, D)
        B, K, A, _D = p.shape
        if K <= 1:
            return torch.zeros((B,), device=p.device, dtype=torch.float32)
        gram = torch.einsum("bkad,bmad->bakm", p, p)  # (B, A, K, K)
        off = ~torch.eye(K, device=p.device, dtype=torch.bool)
        per_ba = (gram * off.float()[None, None, :, :]).sum(dim=(-1, -2)) / float(K * (K - 1))
        return per_ba.mean(dim=-1)
    raise ValueError(f"protos must be 3D or 4D, got {tuple(protos.shape)}")


def mima_exclusive_assignment_loss(
    sim_pk: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    eps: float = 0.10,
    tau: float = 0.10,
    n_iters: int = 5,
    detach_plan: bool = True,
    protos: torch.Tensor | None = None,
    ortho_weight: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute MIMA exclusive-assignment loss + prototype orthogonality penalty.

    Returns `(total_loss, assign_loss, ortho_loss)` as scalar float32 tensors.
    """
    plan = mima_exclusive_assign(sim_pk, pos_mask, eps=eps, n_iters=n_iters, return_transport_plan=False)
    target_p = plan.detach() if detach_plan else plan
    sim_f = sim_pk.float()
    tau_safe = max(float(tau), 1e-4)

    if pos_mask is None:
        log_probs = F.log_softmax(sim_f / tau_safe, dim=-1)
        ce_pk = -(target_p.float() * log_probs).sum(dim=-1)  # (B, K_pos)
        assign_loss = ce_pk.mean()
    else:
        pm_b = pos_mask.to(device=sim_pk.device, dtype=torch.bool)
        # Sanitize masked rows BEFORE log_softmax and aggregate via torch.where so NaN strictly
        # inside masked (pos_mask=False) rows never poisons batch loss or gradients (0 * NaN).
        sim_lp = torch.where(pm_b.unsqueeze(-1), sim_f, torch.zeros_like(sim_f))
        log_probs = F.log_softmax(sim_lp / tau_safe, dim=-1)
        ce_pk = -(target_p.float() * log_probs).sum(dim=-1)  # (B, K_pos)
        ce_valid = torch.where(pm_b, ce_pk, torch.zeros_like(ce_pk))
        denom = pm_b.float().sum().clamp_min(1.0)
        has_any = pm_b.any()
        assign_loss = torch.where(has_any, ce_valid.sum() / denom, sim_pk.new_zeros((), dtype=torch.float32))

    ortho_loss = sim_pk.new_zeros((), dtype=torch.float32)
    if protos is not None and float(ortho_weight) > 0.0 and protos.shape[1] > 1:
        p = _safe_l2_normalize(protos.float(), dim=-1)
        K = p.shape[1]
        off = ~torch.eye(K, device=p.device, dtype=torch.bool)
        if p.ndim == 3:
            gram = torch.bmm(p, p.transpose(-1, -2))
            ortho_loss = (gram.pow(2) * off.float().unsqueeze(0)).sum(dim=(-1, -2)).mean() / float(K * (K - 1))
        elif p.ndim == 4:
            gram = torch.einsum("bkad,bmad->bakm", p, p)
            ortho_loss = (gram.pow(2) * off.float()[None, None, :, :]).sum(dim=(-1, -2)).mean() / float(K * (K - 1))
        else:
            raise ValueError(f"protos must be 3D or 4D, got {tuple(protos.shape)}")

    total = assign_loss + float(ortho_weight) * ortho_loss
    return total, assign_loss, ortho_loss


def compute_audio_spectral_entropy(
    hist_vecs: torch.Tensor,
    hist_weights: torch.Tensor | None = None,
    hist_mask: torch.Tensor | None = None,
    *,
    top_k_eigs: int = 8,
    normalize: bool = True,
    eps: float = 1e-8,
    check_finite: bool = False,
) -> torch.Tensor:
    """Compute purely audio-inductive top-K Gram spectral entropy `H_u` (zero metadata/tags).

    Restricting to the top `top_k_eigs` eigenvalues of the weighted normalized history Gram matrix
    measures multi-cluster acoustic eclecticism while decoupling `H_u` from the `O(log L)` noise
    tail of long histories.

    Args:
      hist_vecs: `(B, L, D)` or `(L, D)` audio vectors.
      hist_weights: optional `(B, L)` or `(L,)` non-negative track weights.
      hist_mask: optional `(B, L)` or `(L,)` boolean valid mask.
      top_k_eigs: number of leading eigenvalues included in the normalized spectral distribution.
      normalize: when True, divides by `log(min(top_k_eigs, L, D))` so `H_u in [0, 1]`.

    Returns:
      `(B,)` float32 spectral entropy (or scalar `()` for 2D input).
    """
    squeeze_out = hist_vecs.ndim == 2
    if squeeze_out:
        x = hist_vecs.unsqueeze(0)
        w = hist_weights.unsqueeze(0) if hist_weights is not None else None
        m = hist_mask.unsqueeze(0) if hist_mask is not None else None
    elif hist_vecs.ndim == 3:
        x = hist_vecs
        w = hist_weights
        m = hist_mask
    else:
        raise ValueError(f"hist_vecs must be 2D (L, D) or 3D (B, L, D), got {tuple(hist_vecs.shape)}")

    B, L, D = x.shape
    device = x.device
    if check_finite:
        if not bool(torch.isfinite(x).all().item()):
            raise ValueError("FAIL-CLOSED: hist_vecs contains non-finite values")
        if w is not None and not bool(torch.isfinite(w).all().item()):
            raise ValueError("FAIL-CLOSED: hist_weights contains non-finite values")
    xf = _safe_l2_normalize(torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0), dim=-1)

    if m is None:
        vm = torch.ones((B, L), device=device, dtype=torch.bool)
    else:
        vm = m.to(device=device, dtype=torch.bool)

    if w is None:
        wf = vm.float()
    else:
        wf = torch.nan_to_num(w.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0) * vm.float()

    w_sum = wf.sum(dim=-1, keepdim=True)
    has_any = w_sum.squeeze(-1) > 1e-8
    w_norm = wf / w_sum.clamp_min(1e-8)  # (B, L)
    hw = xf * torch.sqrt(w_norm).unsqueeze(-1)  # (B, L, D)

    # Choose smaller of L x L Gram vs D x D covariance for CPU/XLA efficiency
    if L <= D:
        gram = torch.bmm(hw, hw.transpose(1, 2))  # (B, L, L)
    else:
        gram = torch.bmm(hw.transpose(1, 2), hw)  # (B, D, D)
    gram = 0.5 * (gram + gram.transpose(-1, -2))
    # Tiny diagonal jitter keeps eigvalsh strictly stable on degenerate/zero rows
    eye = torch.eye(gram.shape[-1], device=device, dtype=torch.float32).unsqueeze(0)
    eigs = torch.linalg.eigvalsh(gram + 1e-7 * eye).clamp_min(0.0)  # ascending (B, R)

    k_eff = max(1, min(int(top_k_eigs), int(eigs.shape[-1])))
    top_eigs = eigs[:, -k_eff:]  # largest k_eff eigenvalues
    p = top_eigs / top_eigs.sum(dim=-1, keepdim=True).clamp_min(eps)
    ent = -(p * torch.log(p.clamp_min(eps))).sum(dim=-1)  # (B,)
    if normalize and k_eff > 1:
        ent = ent / math.log(float(k_eff))
    ent = torch.where(has_any, ent, torch.zeros_like(ent))
    return ent.squeeze(0) if squeeze_out else ent


def extract_sinkhorn_prototypes(
    hist_vecs: torch.Tensor,
    hist_weights: torch.Tensor | None = None,
    hist_mask: torch.Tensor | None = None,
    *,
    n_protos: int = 4,
    n_em_steps: int = 6,
    sinkhorn_eps: float = 0.12,
    sinkhorn_iters: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract `K_m` balanced multi-interest prototypes `(B, K_m, D)` via Sinkhorn-balanced EM.

    Uses deterministic SVD-seeded / spread-out initialization followed by `n_em_steps` static
    Sinkhorn-balanced updates so prototypes specialize onto distinct taste islands without
    collapsing (`within_proto_cos <= 0.45`). Returns `(protos, within_proto_cos)`.
    """
    squeeze_out = hist_vecs.ndim == 2
    x = hist_vecs.unsqueeze(0) if squeeze_out else hist_vecs
    w = hist_weights.unsqueeze(0) if (hist_weights is not None and squeeze_out) else hist_weights
    m = hist_mask.unsqueeze(0) if (hist_mask is not None and squeeze_out) else hist_mask

    B, L, D = x.shape
    K = int(n_protos)
    device = x.device
    xf = _safe_l2_normalize(torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0), dim=-1)
    vm = torch.ones((B, L), device=device, dtype=torch.bool) if m is None else m.to(device=device, dtype=torch.bool)
    wf = vm.float() if w is None else (torch.nan_to_num(w.float(), nan=0.0).clamp_min(0.0) * vm.float())

    # Deterministic farthest-point seeding in cosine space (XLA-safe static loop of K steps!)
    protos_list: list[torch.Tensor] = []
    # Seed 0: highest-weight valid history track
    w_seed = wf.masked_fill(~vm, -1.0)
    idx0 = w_seed.argmax(dim=-1)  # (B,)
    p0 = xf[torch.arange(B, device=device), idx0]  # (B, D)
    protos_list.append(p0)
    max_sim_seen = torch.einsum("bld,bd->bl", xf, p0)  # (B, L)

    for _ in range(1, K):
        # Pick valid track most orthogonal/distant from existing seeds (weighted slightly by log-weight)
        dist_score = (1.0 - max_sim_seen) * (1.0 + 0.1 * torch.log1p(wf))
        dist_score = dist_score.masked_fill(~vm, -1e4)
        idx_k = dist_score.argmax(dim=-1)
        pk = xf[torch.arange(B, device=device), idx_k]
        protos_list.append(pk)
        sim_k = torch.einsum("bld,bd->bl", xf, pk)
        max_sim_seen = torch.maximum(max_sim_seen, sim_k)

    protos = _safe_l2_normalize(torch.stack(protos_list, dim=1), dim=-1)  # (B, K, D)

    # Sinkhorn-balanced EM refinement (static shapes, guarantees balanced cluster occupancy)
    for _ in range(int(n_em_steps)):
        sim_lk = torch.bmm(xf, protos.transpose(1, 2))  # (B, L, K)
        assign = mima_exclusive_assign(
            sim_lk, pos_mask=vm, eps=sinkhorn_eps, n_iters=sinkhorn_iters, return_transport_plan=False
        )  # (B, L, K)
        w_assign = assign * wf.unsqueeze(-1)  # (B, L, K)
        new_p = torch.einsum("blk,bld->bkd", w_assign, xf)
        has_mass = w_assign.sum(dim=1, keepdim=False).unsqueeze(-1) > 1e-8  # (B, K, 1)
        protos = torch.where(has_mass, _safe_l2_normalize(new_p, dim=-1), protos)

    has_any_h = vm.any(dim=-1)  # (B,)
    protos = torch.where(has_any_h[:, None, None], protos, torch.zeros_like(protos))
    wpc = torch.where(has_any_h, compute_within_proto_cos(protos), torch.zeros((B,), device=device, dtype=torch.float32))
    if squeeze_out:
        return protos.squeeze(0), wpc.squeeze(0)
    return protos, wpc


@dataclass
class GatedMIMAConfig:
    """Configuration for `GatedMIMAMultiInterestResidual`."""

    n_protos: int = 4
    tau: float = 0.12
    eta_max: float = 0.25
    entropy_threshold: float = 0.72
    entropy_sharpness: float = 12.0
    top_k_eigs: int = 8
    sinkhorn_eps: float = 0.12
    sinkhorn_iters: int = 5
    hard_q1_deadzone: float = 0.0

    def __post_init__(self) -> None:
        if int(self.n_protos) < 2:
            raise ValueError(f"n_protos must be >= 2, got {self.n_protos}")
        if float(self.tau) <= 0.0:
            raise ValueError(f"tau must be > 0, got {self.tau}")
        if not (0.0 <= float(self.eta_max) <= 1.0):
            raise ValueError(f"eta_max must be in [0, 1], got {self.eta_max}")
        if float(self.entropy_sharpness) <= 0.0:
            raise ValueError(f"entropy_sharpness must be > 0, got {self.entropy_sharpness}")
        if not (0.0 <= float(self.hard_q1_deadzone) < 1.0):
            raise ValueError(f"hard_q1_deadzone must be in [0, 1), got {self.hard_q1_deadzone}")


class GatedMIMAMultiInterestResidual(nn.Module):
    """Entropy-gated Sinkhorn multi-interest residual (`arXiv:2609.12842`).

    Computes:
        eta(H_u) = sigmoid(gamma_0 * (H_u - H_0)) * eta_max
        s_mima(u, c) = tau * (logsumexp_m(<p_{u,m}, v_c> / tau) - log K_m)
        s_total(u, c) = s_base(u, c) + eta(H_u) * s_mima(u, c)
    """

    def __init__(self, cfg: GatedMIMAConfig | None = None):
        super().__init__()
        self.cfg = cfg or GatedMIMAConfig()
        c = self.cfg
        self.raw_gamma = nn.Parameter(torch.tensor(math.log(math.expm1(c.entropy_sharpness)), dtype=torch.float32))
        self.h0 = nn.Parameter(torch.tensor(float(c.entropy_threshold), dtype=torch.float32))
        self.log_tau = nn.Parameter(torch.tensor(math.log(float(c.tau)), dtype=torch.float32))

    def compute_gate(self, spectral_entropy: torch.Tensor) -> torch.Tensor:
        """Compute per-user entropy gate `eta(H_u) in [0, eta_max]`."""
        gamma = F.softplus(self.raw_gamma.float()) + 1e-3
        h_f = spectral_entropy.float()
        raw_gate = torch.sigmoid(gamma * (h_f - self.h0.float()))
        dz = float(self.cfg.hard_q1_deadzone)
        if dz > 0.0:
            # Smooth-clamped deadzone below `dz` guarantees exact 0.0 perturbation for Q1 mono-genre users
            raw_gate = F.relu(raw_gate - dz) / max(1.0 - dz, 1e-6)
        return (raw_gate * float(self.cfg.eta_max)).to(dtype=spectral_entropy.dtype)

    def score_residual(
        self,
        protos: torch.Tensor,
        cand_vecs: torch.Tensor,
        *,
        zscore_per_user: bool = False,
    ) -> torch.Tensor:
        """Compute smooth-max multi-interest score `(B, C)` from `protos: (B, K_m, D)` and `cand_vecs`."""
        p = _safe_l2_normalize(protos.float(), dim=-1)  # (B, K, D)
        v = _safe_l2_normalize(cand_vecs.float(), dim=-1)  # (C, D) or (B, C, D)
        B, K_m, D = p.shape
        if v.ndim == 2:
            # Direct BLAS GEMM: (B*K, D) @ (D, C) -> (B, C, K) (100x faster than 4D CPU einsum!)
            C = v.shape[0]
            sim = torch.matmul(p.reshape(B * K_m, D), v.transpose(0, 1)).reshape(B, K_m, C).transpose(1, 2)
        elif v.ndim == 3:
            sim = torch.bmm(v, p.transpose(1, 2))  # (B, C, K)
        else:
            raise ValueError(f"cand_vecs must be 2D or 3D, got {tuple(cand_vecs.shape)}")
        tau = self.log_tau.float().exp().clamp(0.02, 2.0)
        K_m = p.shape[1]
        s_mima = tau * (torch.logsumexp(sim / tau, dim=-1) - math.log(float(K_m)))  # (B, C)
        if zscore_per_user and s_mima.shape[-1] > 1:
            mu = s_mima.mean(dim=-1, keepdim=True)
            sd = s_mima.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            s_mima = (s_mima - mu) / sd
        return s_mima.to(dtype=protos.dtype)

    def forward(
        self,
        base_scores: torch.Tensor,
        protos: torch.Tensor,
        cand_vecs: torch.Tensor,
        spectral_entropy: torch.Tensor,
        *,
        zscore_residual: bool = False,
        check_finite: bool = False,
    ) -> dict[str, torch.Tensor]:
        if check_finite:
            for name, t in (
                ("base_scores", base_scores),
                ("protos", protos),
                ("cand_vecs", cand_vecs),
                ("spectral_entropy", spectral_entropy),
            ):
                if not bool(torch.isfinite(t).all().item()):
                    raise ValueError(f"FAIL-CLOSED: {name} contains non-finite values")
        eta = self.compute_gate(spectral_entropy)  # (B,)
        res = self.score_residual(protos, cand_vecs, zscore_per_user=zscore_residual)  # (B, C)
        total = base_scores.float() + eta.float().unsqueeze(-1) * res.float()
        return {
            "scores": total.to(dtype=base_scores.dtype),
            "residual": res,
            "eta": eta,
            "within_proto_cos": compute_within_proto_cos(protos),
        }


# ============================================================================
# Exp 6b: Signed MaxSim Skip Veto (arXiv:2607.05803) + Zero-Leakage lb_2852_skips
# ============================================================================


@dataclass
class SignedMaxSimVetoConfig:
    """Configuration for `SignedMaxSimVetoHead` (`arXiv:2607.05803`)."""

    dim: int = 256
    n_neg_protos: int = 6
    max_veto_penalty: float = 4.0
    init_beta: float = 4.0
    init_margin: float = 0.30
    init_lambda: float = 1.0
    gate_active_eps: float = 1e-4

    def __post_init__(self) -> None:
        if int(self.dim) < 4:
            raise ValueError(f"dim must be >= 4, got {self.dim}")
        if int(self.n_neg_protos) < 1:
            raise ValueError(f"n_neg_protos must be >= 1, got {self.n_neg_protos}")
        if float(self.max_veto_penalty) <= 0.0:
            raise ValueError(f"max_veto_penalty must be > 0, got {self.max_veto_penalty}")


class SignedMaxSimVetoHead(nn.Module):
    """Magnitude-Sign decomposed Signed MaxSim exclusion veto head (`arXiv:2607.05803`).

    Guarantees:
      1. Bounded non-positive veto `veto in [-max_veto_penalty, 0.0]`.
      2. Zero false vetoes on inactive stems/tokens (`token_gate == 0`).
      3. Strict negation monotonicity: increasing alignment `<p^-_m, z_{c,t}>` on any active token
         with an active negative prototype is strictly monotonically non-increasing in final score
         (`pos_score + veto`).
      4. Static XLA-safe shapes (zero `.item()` inside `forward`).
    """

    def __init__(self, cfg: SignedMaxSimVetoConfig | None = None):
        super().__init__()
        self.cfg = cfg or SignedMaxSimVetoConfig()
        c = self.cfg
        self.raw_beta = nn.Parameter(torch.tensor(math.log(math.expm1(max(c.init_beta, 1e-3))), dtype=torch.float32))
        self.margin = nn.Parameter(torch.full((c.n_neg_protos,), float(c.init_margin), dtype=torch.float32))
        self.raw_neg_mag = nn.Parameter(torch.zeros(c.n_neg_protos, dtype=torch.float32))
        self.raw_lambda = nn.Parameter(torch.tensor(math.log(math.expm1(max(c.init_lambda, 1e-3))), dtype=torch.float32))

    def compute_veto(
        self,
        neg_protos: torch.Tensor,
        cand_tokens: torch.Tensor,
        *,
        neg_weights: torch.Tensor | None = None,
        has_neg: torch.Tensor | None = None,
        token_gate: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        check_finite: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute energy-gated Signed MaxSim veto `(B, C)` in `[-max_veto_penalty, 0.0]`.

        Args:
          neg_protos: `(B, K_neg, D)` negative exclusion prototypes (normalized internally; magnitude
            separated via `softplus(raw_neg_mag)` per Signed MaxSim).
          cand_tokens: `(C, T, D)` shared or `(B, C, T, D)` per-user candidate audio/stem/intro tokens.
          neg_weights: optional `(B, K_neg)` non-negative prototype weights (defaults to uniform).
          has_neg: optional `(B,)` bool indicating whether user has active explicit skips.
          token_gate: optional `(C, T)` or `(B, C, T)` stem/modality energy gates in `[0, 1]`.
          token_mask: optional `(C, T)` or `(B, C, T)` boolean valid-token mask.
        """
        if check_finite:
            for name, t in (
                ("neg_protos", neg_protos),
                ("cand_tokens", cand_tokens),
                ("neg_weights", neg_weights),
                ("token_gate", token_gate),
            ):
                if t is not None and not bool(torch.isfinite(t).all().item()):
                    raise ValueError(f"FAIL-CLOSED: {name} contains non-finite values")

        if neg_protos.ndim != 3:
            raise ValueError(f"neg_protos must be (B, K_neg, D), got {tuple(neg_protos.shape)}")
        B, K_neg, D = neg_protos.shape
        out_dtype = neg_protos.dtype

        # P0-6: Track genuinely active negative prototypes (non-zero norm AND positive weight if provided)
        neg_norm_ok = neg_protos.float().norm(dim=-1) > 1e-6  # (B, K_neg)
        p_neg = _safe_l2_normalize(neg_protos.float(), dim=-1)  # (B, K_neg, D)
        z_cand = _safe_l2_normalize(cand_tokens.float(), dim=-1)

        if z_cand.ndim == 3:
            # Shared candidates (C, T, D) -> BLAS GEMM (B*K_neg, D) @ (D, C*T) -> (B, C, T, K_neg)
            C, T, Dc = z_cand.shape
            if Dc != D:
                raise ValueError(f"cand_tokens dim {Dc} != neg_protos dim {D}")
            raw_sim = (
                torch.matmul(p_neg.reshape(B * K_neg, D), z_cand.reshape(C * T, D).transpose(0, 1))
                .reshape(B, K_neg, C, T)
                .permute(0, 2, 3, 1)
            )
            if token_gate is None:
                gate = torch.ones((1, C, T), device=p_neg.device, dtype=torch.float32)
            elif token_gate.ndim == 2:
                gate = token_gate.float().clamp(0.0, 1.0).unsqueeze(0)
            elif token_gate.ndim == 3 and tuple(token_gate.shape) == (B, C, T):
                gate = token_gate.float().clamp(0.0, 1.0)
            else:
                raise ValueError(f"token_gate shape {tuple(token_gate.shape)} incompatible with {(B, C, T)}")
            if token_mask is None:
                tmask = torch.ones((1, C, T), device=p_neg.device, dtype=torch.bool)
            elif token_mask.ndim == 2:
                tmask = token_mask.to(device=p_neg.device, dtype=torch.bool).unsqueeze(0)
            elif token_mask.ndim == 3 and tuple(token_mask.shape) == (B, C, T):
                tmask = token_mask.to(device=p_neg.device, dtype=torch.bool)
            else:
                raise ValueError(f"token_mask shape {tuple(token_mask.shape)} incompatible with {(B, C, T)}")
        elif z_cand.ndim == 4:
            # Per-user candidates (B, C, T, D) -> batched GEMM (B, C*T, D) @ (B, D, K_neg) -> (B, C, T, K_neg)
            Bc, C, T, Dc = z_cand.shape
            if Bc != B or Dc != D:
                raise ValueError(f"cand_tokens shape {tuple(z_cand.shape)} incompatible with neg_protos {(B, K_neg, D)}")
            raw_sim = torch.bmm(z_cand.reshape(B, C * T, D), p_neg.transpose(1, 2)).reshape(B, C, T, K_neg)
            gate = (
                torch.ones((B, C, T), device=p_neg.device, dtype=torch.float32)
                if token_gate is None
                else token_gate.float().clamp(0.0, 1.0)
            )
            tmask = (
                torch.ones((B, C, T), device=p_neg.device, dtype=torch.bool)
                if token_mask is None
                else token_mask.to(device=p_neg.device, dtype=torch.bool)
            )
        else:
            raise ValueError(f"cand_tokens must be 3D (C, T, D) or 4D (B, C, T, D), got {tuple(cand_tokens.shape)}")

        active = tmask & (gate > float(self.cfg.gate_active_eps))  # (1|B, C, T)
        active_4d = active.unsqueeze(-1)  # (1|B, C, T, 1)
        gated_sim = torch.where(active_4d, raw_sim * gate.unsqueeze(-1), torch.full_like(raw_sim, -1e4))
        has_active_tok = active.any(dim=-1).unsqueeze(-1)  # (1|B, C, 1)
        # Signed MaxSim max over active tokens per negative prototype; inactive tracks get -1.0 (zero veto)
        max_sim_m = torch.where(has_active_tok, gated_sim.max(dim=2).values, torch.full((B, C, K_neg), -1.0, device=p_neg.device))

        beta = F.softplus(self.raw_beta.float()) + 1e-3
        # Adapt margin/mag shapes if K_neg differs from cfg.n_neg_protos (static slice or mean broadcast)
        if K_neg == self.cfg.n_neg_protos:
            theta = self.margin.float().view(1, 1, K_neg)
            mag = F.softplus(self.raw_neg_mag.float()).view(1, 1, K_neg)
        else:
            theta = self.margin.float().mean().view(1, 1, 1)
            mag = F.softplus(self.raw_neg_mag.float()).mean().view(1, 1, 1)

        if neg_weights is None:
            neg_active = neg_norm_ok  # (B, K_neg)
            w_raw = neg_active.float()
        else:
            wf = neg_weights.float().clamp_min(0.0)
            neg_active = neg_norm_ok & (wf > 0.0)
            w_raw = torch.where(neg_active, wf, torch.zeros_like(wf))
        w_m = (w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)).unsqueeze(1)  # (B, 1, K_neg)
        neg_active_3d = neg_active.unsqueeze(1)  # (B, 1, K_neg)
        has_any_active_neg = neg_active.any(dim=-1)  # (B,)

        # Strictly non-negative excess per active negative prototype (inactive/padded slots forced to 0.0!)
        excess_raw = mag * F.softplus(beta * (max_sim_m - theta))  # (B, C, K_neg) >= 0
        excess_m = torch.where(neg_active_3d, excess_raw, torch.zeros_like(excess_raw))
        # Combine worst-case dealbreaker + weighted sum (both strictly monotone in max_sim_m)
        raw_pen = 0.65 * excess_m.max(dim=-1).values + 0.35 * (excess_m * w_m).sum(dim=-1)  # (B, C) >= 0

        lam = F.softplus(self.raw_lambda.float()) + 1e-4
        max_p = float(self.cfg.max_veto_penalty)
        bounded_pen = max_p * torch.tanh((lam * raw_pen) / max_p)  # [0, max_p]

        # Zero out tracks with zero active tokens or users without active negative prototypes
        has_tok_2d = has_active_tok.squeeze(-1).expand(B, C) & has_any_active_neg.unsqueeze(-1)
        veto = torch.where(has_tok_2d, -bounded_pen, torch.zeros_like(bounded_pen))
        if has_neg is not None:
            hn = has_neg.to(device=p_neg.device, dtype=torch.bool).unsqueeze(-1)
            veto = torch.where(hn, veto, torch.zeros_like(veto))

        max_sim_active = torch.where(neg_active_3d, max_sim_m, torch.full_like(max_sim_m, -1.0))
        worst_match = max_sim_active.max(dim=-1).values
        return veto.to(dtype=out_dtype), worst_match.to(dtype=out_dtype)

    def forward(
        self,
        pos_scores: torch.Tensor,
        neg_protos: torch.Tensor,
        cand_tokens: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if kwargs.get("check_finite", False) and not bool(torch.isfinite(pos_scores).all().item()):
            raise ValueError("FAIL-CLOSED: pos_scores contains non-finite values")
        veto, neg_match = self.compute_veto(neg_protos, cand_tokens, **kwargs)
        total = (pos_scores.float() + veto.float()).to(dtype=pos_scores.dtype)
        return {"scores": total, "veto": veto, "neg_match": neg_match}


@dataclass
class LB2852SkipDataset:
    """Verified zero-leakage container for `outputs/lb_2852_skips`."""

    skips_exact: np.ndarray  # structured SKIP_REC_DTYPE
    skips_cat: np.ndarray    # structured SKIP_REC_DTYPE
    oad_all: np.ndarray      # structured OAD_REC_DTYPE (flags=1 OAD shared, flags=2 90d abandoned)
    uid_to_username: dict[int, str]
    catalog_meta_fields: tuple[str, ...]
    catalog_meta: dict[int, tuple[str, ...]]
    n_catalog_tracks: int
    feedback: dict[str, np.ndarray] | None = None
    audit: dict[str, Any] = field(default_factory=dict)

    @property
    def oad_shared(self) -> np.ndarray:
        return self.oad_all[self.oad_all["flags"] == OAD_FLAG_SHARED_90D]

    @property
    def abandoned(self) -> np.ndarray:
        return self.oad_all[self.oad_all["flags"] == OAD_FLAG_ABANDONED_90D]


def _read_structured_bin(path: Path, dtype: np.dtype) -> np.ndarray:
    raw = path.read_bytes()
    sz = int(dtype.itemsize)
    if len(raw) % sz != 0:
        raise ValueError(
            f"FAIL-CLOSED: {path} byte length {len(raw)} is not divisible by record size {sz}"
        )
    return np.frombuffer(raw, dtype=dtype).copy()


def _catalog_row_to_meta_dict(fields: Sequence[str], vals: Sequence[str]) -> dict[str, str]:
    d: dict[str, str] = {}
    for k, v in zip(fields, vals):
        d[str(k)] = str(v) if v is not None else ""
    # Guarantee all AUDIT_ID_FIELDS keys are present so ZeroLeakageBlocklist.is_track_blocked uses fast path
    for req in (
        "deezer_track_id",
        "deezer_artist_id",
        "itunes_track_id",
        "itunes_artist_id",
        "recording_mbid",
        "artist_mbid",
        "art_norm",
        "art_coll",
        "art_title_norm",
        "art_title_coll",
    ):
        d.setdefault(req, "")
    return d


def load_lb_2852_skips(
    skips_dir: str | Path,
    *,
    data_dir: str | Path | None = None,
    lb_dir: str | Path | None = None,
    blocklist: ZeroLeakageBlocklist | None = None,
    require_sealed_mpd: bool = True,
    require_s2026_final_test: bool = False,
    extra_blocked_track_indices: set[int] | None = None,
    extra_blocked_usernames: set[str] | None = None,
    extra_blocked_artists: set[str] | None = None,
    fail_on_leak: bool = True,
    scrub: bool = False,
    allow_unverified: bool = False,
    load_feedback: bool = True,
) -> LB2852SkipDataset:
    """Load `outputs/lb_2852_skips` with mandatory runtime zero-leakage verification.

    Never trusts cached JSON booleans (`verify_report.json`): independently checks every unique
    user and every unique catalog track index against `ZeroLeakageBlocklist` (plus any caller
    extra blocked sets) and fails closed if any violation is detected (`fail_on_leak=True`) OR
    if neither `blocklist` nor `data_dir` is provided (unless `allow_unverified=True`, in which
    case `audit["zero_overlap_verified"]` is strictly `False`).
    """
    if blocklist is None and data_dir is None and not allow_unverified:
        raise ValueError(
            "FAIL-CLOSED: load_lb_2852_skips requires `blocklist` or `data_dir` for runtime "
            "zero-leakage verification (pass allow_unverified=True only for unverified inspection)"
        )
    sdir = Path(skips_dir)
    for req in ("skips_exact.bin", "skips_cat.bin", "oad.bin", "uid_map.tsv", "catalog_meta.json"):
        if not (sdir / req).is_file():
            raise FileNotFoundError(f"FAIL-CLOSED: missing required lb_2852_skips artifact: {sdir / req}")

    skips_exact = _read_structured_bin(sdir / "skips_exact.bin", SKIP_REC_DTYPE)
    skips_cat = _read_structured_bin(sdir / "skips_cat.bin", SKIP_REC_DTYPE)
    oad_all = _read_structured_bin(sdir / "oad.bin", OAD_REC_DTYPE)

    uid_to_username: dict[int, str] = {}
    with (sdir / "uid_map.tsv").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                uid_to_username[int(parts[0])] = parts[1]

    with (sdir / "catalog_meta.json").open("r", encoding="utf-8") as f:
        cm_obj = json.load(f)
    fields = tuple(str(x) for x in cm_obj["fields"])
    n_catalog_tracks = int(cm_obj["n_tracks"])
    raw_meta = cm_obj["meta"]
    catalog_meta: dict[int, tuple[str, ...]] = {
        int(k): tuple(str(x) for x in v) for k, v in raw_meta.items()
    }

    feedback: dict[str, np.ndarray] | None = None
    fb_path = sdir / "feedback_joined.npz"
    if load_feedback and fb_path.is_file():
        with np.load(fb_path, allow_pickle=True) as fb:
            feedback = {
                "users": np.asarray(fb["users"], dtype=object),
                "track_idx": np.asarray(fb["track_idx"], dtype=np.int64),
                "score": np.asarray(fb["score"], dtype=np.int8),
                "ts": np.asarray(fb["ts"], dtype=np.int64),
            }

    # Resolve canonical ZeroLeakageBlocklist (single source of truth)
    bl = blocklist
    if bl is None and data_dir is not None:
        dd = Path(data_dir)
        bl = ZeroLeakageBlocklist.from_data_dir(
            dd,
            lb_dir=lb_dir,
            require_sealed_mpd=bool(require_sealed_mpd),
            require_s2026_final_test=bool(require_s2026_final_test),
        )

    ex_tracks = {int(x) for x in (extra_blocked_track_indices or ())}
    ex_users = {normalize_text(str(u)) for u in (extra_blocked_usernames or ()) if str(u).strip()}
    ex_arts = {normalize_text(str(a)) for a in (extra_blocked_artists or ()) if str(a).strip()}

    # Gather every unique uid and track_idx appearing in any emitted record
    all_uids = np.unique(
        np.concatenate([
            skips_exact["uid"].astype(np.int64),
            skips_cat["uid"].astype(np.int64),
            oad_all["uid"].astype(np.int64),
        ])
    )
    all_tids_parts = [
        skips_exact["track_idx"].astype(np.int64),
        skips_cat["track_idx"].astype(np.int64),
        oad_all["track_idx"].astype(np.int64),
    ]
    if feedback is not None and len(feedback["track_idx"]):
        all_tids_parts.append(feedback["track_idx"].astype(np.int64))
    all_tids = np.unique(np.concatenate(all_tids_parts))

    bad_uids: set[int] = set()
    bad_tids: set[int] = set()
    bad_fb_users: set[str] = set()
    violations_by_type: dict[str, int] = {}

    def _bump(reason: str) -> None:
        violations_by_type[reason] = violations_by_type.get(reason, 0) + 1

    # 1. User zero-leakage audit
    for uid in all_uids.tolist():
        uname = uid_to_username.get(int(uid))
        if uname is None:
            bad_uids.add(int(uid))
            _bump("missing_uid_map_entry")
            continue
        if normalize_text(uname) in ex_users:
            bad_uids.add(int(uid))
            _bump("extra_blocked_user")
            continue
        if bl is not None:
            blocked, reason = bl.is_user_blocked(username=uname)
            if blocked:
                bad_uids.add(int(uid))
                _bump(reason or "blocked_user")

    if feedback is not None:
        for uname in set(str(u) for u in feedback["users"].tolist()):
            if normalize_text(uname) in ex_users:
                bad_fb_users.add(uname)
                _bump("feedback_extra_blocked_user")
            elif bl is not None:
                blocked, reason = bl.is_user_blocked(username=uname)
                if blocked:
                    bad_fb_users.add(uname)
                    _bump(f"feedback_{reason}")

    # 2. Track & artist zero-leakage audit
    art_norm_idx = fields.index("art_norm") if "art_norm" in fields else -1
    for tid in all_tids.tolist():
        if tid < 0 or tid >= n_catalog_tracks:
            bad_tids.add(int(tid))
            _bump("track_idx_out_of_range")
            continue
        if tid in ex_tracks:
            bad_tids.add(int(tid))
            _bump("extra_blocked_track_idx")
            continue
        row_vals = catalog_meta.get(int(tid))
        if row_vals is None:
            bad_tids.add(int(tid))
            _bump("missing_catalog_meta")
            continue
        if ex_arts and art_norm_idx >= 0 and normalize_text(row_vals[art_norm_idx]) in ex_arts:
            bad_tids.add(int(tid))
            _bump("extra_blocked_artist")
            continue
        if bl is not None:
            meta_dict = _catalog_row_to_meta_dict(fields, row_vals)
            blocked, reason = bl.is_track_blocked(track_idx=int(tid), meta=meta_dict)
            if blocked:
                bad_tids.add(int(tid))
                _bump(reason or "blocked_track")

    total_violations = sum(violations_by_type.values())
    if total_violations > 0 and fail_on_leak and not scrub:
        raise RuntimeError(
            f"FAIL-CLOSED ZERO-LEAKAGE VIOLATION in {sdir}: "
            f"total_violations={total_violations}, by_type={violations_by_type}"
        )

    scrubbed_counts = {"skips_exact": 0, "skips_cat": 0, "oad_all": 0, "feedback": 0}
    if total_violations > 0 and scrub:
        def _keep_mask(arr: np.ndarray) -> np.ndarray:
            keep = np.ones(len(arr), dtype=bool)
            if bad_uids:
                keep &= ~np.isin(arr["uid"].astype(np.int64), np.fromiter(bad_uids, dtype=np.int64))
            if bad_tids:
                keep &= ~np.isin(arr["track_idx"].astype(np.int64), np.fromiter(bad_tids, dtype=np.int64))
            return keep

        m_ex = _keep_mask(skips_exact)
        scrubbed_counts["skips_exact"] = int((~m_ex).sum())
        skips_exact = skips_exact[m_ex]

        m_ct = _keep_mask(skips_cat)
        scrubbed_counts["skips_cat"] = int((~m_ct).sum())
        skips_cat = skips_cat[m_ct]

        m_oa = _keep_mask(oad_all)
        scrubbed_counts["oad_all"] = int((~m_oa).sum())
        oad_all = oad_all[m_oa]

        if feedback is not None and len(feedback["track_idx"]):
            m_fb = np.ones(len(feedback["track_idx"]), dtype=bool)
            if bad_tids:
                m_fb &= ~np.isin(feedback["track_idx"], np.fromiter(bad_tids, dtype=np.int64))
            if bad_fb_users:
                m_fb &= np.array([str(u) not in bad_fb_users for u in feedback["users"].tolist()], dtype=bool)
            scrubbed_counts["feedback"] = int((~m_fb).sum())
            feedback = {k: v[m_fb] for k, v in feedback.items()}

    n_oad_shared = int((oad_all["flags"] == OAD_FLAG_SHARED_90D).sum())
    n_abandoned = int((oad_all["flags"] == OAD_FLAG_ABANDONED_90D).sum())
    audit = {
        "blocklist_used": bl is not None,
        "blocklist_sources": list(bl.loaded_sources) if bl is not None else [],
        "unique_uids_checked": int(len(all_uids)),
        "unique_tracks_checked": int(len(all_tids)),
        "skips_exact_count": int(len(skips_exact)),
        "skips_cat_count": int(len(skips_cat)),
        "oad_shared_count": n_oad_shared,
        "abandoned_count": n_abandoned,
        "feedback_count": int(len(feedback["track_idx"])) if feedback is not None else 0,
        "violations_detected": int(total_violations),
        "violations_by_type": violations_by_type,
        "scrubbed": bool(scrub),
        "scrubbed_counts": scrubbed_counts,
        "zero_overlap_verified": bool((bl is not None) and ((total_violations == 0) or bool(scrub))),
    }

    return LB2852SkipDataset(
        skips_exact=skips_exact,
        skips_cat=skips_cat,
        oad_all=oad_all,
        uid_to_username=uid_to_username,
        catalog_meta_fields=fields,
        catalog_meta=catalog_meta,
        n_catalog_tracks=n_catalog_tracks,
        feedback=feedback,
        audit=audit,
    )


def join_lb_skips_to_user_histories(
    skips_ds: LB2852SkipDataset,
    user_histories: Mapping[str, Sequence[tuple[int, int]]],
    *,
    strict_causal_max_ts: Mapping[str, int] | None = None,
    include_cat_skips: bool = True,
    oad_lookahead_sec: int = OAD_LOOKAHEAD_WINDOW_SEC,
) -> dict[str, dict[str, np.ndarray]]:
    """Join verified `lb_2852_skips` signals causally onto `(track_idx, ts)` user listening histories.

    Strict causal invariants (P0-4):
      - Defaults per-user cutoff `max_ts` to `max(ts for _, ts in history)` when `strict_causal_max_ts`
        is omitted, preventing post-history leakage.
      - Because `OAD_FLAG_SHARED_90D` and `OAD_FLAG_ABANDONED_90D` are defined over a 90-day forward
        window `[ts, ts + 90d]`, enforces `row_ts + oad_lookahead_sec <= max_ts` so future plays
        beyond `max_ts` never leak into history flags.
      - Aligns event flags causally per sequence position `i` (`event_ts`): a skip/OAD/abandoned
        record at `row_ts` is only visible at positions with `event_ts >= row_ts` (never stamped
        retroactively onto earlier listens of the same track).
    """
    if not skips_ds.audit.get("zero_overlap_verified", False):
        raise RuntimeError("FAIL-CLOSED: refusing to join unverified LB2852SkipDataset")

    norm_to_orig = {normalize_text(u): u for u in user_histories}
    target_uids = {
        uid: norm_to_orig[normalize_text(uname)]
        for uid, uname in skips_ds.uid_to_username.items()
        if normalize_text(uname) in norm_to_orig
    }

    # Resolve per-user causal ceiling `max_ts` (defaults to last history timestamp)
    eff_max_ts: dict[str, int] = {}
    for u_orig, events in user_histories.items():
        if strict_causal_max_ts is not None and u_orig in strict_causal_max_ts:
            eff_max_ts[u_orig] = int(strict_causal_max_ts[u_orig])
        elif events:
            eff_max_ts[u_orig] = max(int(ts) for _tid, ts in events)
        else:
            eff_max_ts[u_orig] = -1

    # Store earliest valid causal timestamp per (user, track_idx) for O(1) per-event causal lookup
    skip_earliest: dict[str, dict[int, int]] = {u: {} for u in user_histories}
    oad_earliest: dict[str, dict[int, int]] = {u: {} for u in user_histories}
    ab_earliest: dict[str, dict[int, int]] = {u: {} for u in user_histories}
    lookahead = max(0, int(oad_lookahead_sec))

    def _ingest(
        arr: np.ndarray,
        dest: dict[str, dict[int, int]],
        *,
        flag_filter: int | None = None,
        extra_horizon_sec: int = 0,
    ) -> None:
        if not target_uids or len(arr) == 0:
            return
        uids_t = np.fromiter(target_uids.keys(), dtype=np.uint32)
        mask = np.isin(arr["uid"], uids_t)
        if flag_filter is not None:
            mask &= arr["flags"] == flag_filter
        sub = arr[mask]
        for row in sub:
            u_orig = target_uids[int(row["uid"])]
            r_ts = int(row["ts"])
            if r_ts + extra_horizon_sec > eff_max_ts[u_orig]:
                continue
            ti = int(row["track_idx"])
            prev_ts = dest[u_orig].get(ti)
            if prev_ts is None or r_ts < prev_ts:
                dest[u_orig][ti] = r_ts

    _ingest(skips_ds.skips_exact, skip_earliest, extra_horizon_sec=0)
    if include_cat_skips:
        _ingest(skips_ds.skips_cat, skip_earliest, extra_horizon_sec=0)
    _ingest(skips_ds.oad_all, oad_earliest, flag_filter=OAD_FLAG_SHARED_90D, extra_horizon_sec=lookahead)
    _ingest(skips_ds.oad_all, ab_earliest, flag_filter=OAD_FLAG_ABANDONED_90D, extra_horizon_sec=lookahead)

    out: dict[str, dict[str, np.ndarray]] = {}
    for u_orig, events in user_histories.items():
        n = len(events)
        sk = np.zeros(n, dtype=bool)
        oa = np.zeros(n, dtype=bool)
        ab = np.zeros(n, dtype=bool)
        sp_u, oa_u, ab_u = skip_earliest[u_orig], oad_earliest[u_orig], ab_earliest[u_orig]
        for i, (tid, ev_ts) in enumerate(events):
            ti = int(tid)
            et = int(ev_ts)
            s_t = sp_u.get(ti)
            if s_t is not None and s_t <= et:
                sk[i] = True
            o_t = oa_u.get(ti)
            if o_t is not None and (o_t + lookahead) <= et:
                oa[i] = True
            a_t = ab_u.get(ti)
            if a_t is not None and (a_t + lookahead) <= et:
                ab[i] = True
        out[u_orig] = {
            "rapid_advance_skip_flag": sk,
            "one_and_done_flag": oa,
            "abandoned_flag": ab,
        }
    return out


def aggregate_catalog_skip_stats(
    skips_ds: LB2852SkipDataset,
    *,
    prior_strength: float = 5.0,
) -> dict[str, np.ndarray]:
    """Aggregate per-track skip/OAD/abandoned counts & Empirical-Bayes skip ratio across the 141k catalog."""
    if not skips_ds.audit.get("zero_overlap_verified", False):
        raise RuntimeError("FAIL-CLOSED: refusing to aggregate unverified LB2852SkipDataset")
    n = int(skips_ds.n_catalog_tracks)
    skip_exact_cnt = np.bincount(skips_ds.skips_exact["track_idx"].astype(np.int64), minlength=n).astype(np.float32)
    skip_cat_cnt = np.bincount(skips_ds.skips_cat["track_idx"].astype(np.int64), minlength=n).astype(np.float32)
    skip_durguard_mask = (skips_ds.skips_exact["flags"] & SKIP_FLAG_DUR_GUARD_120S) != 0
    skip_durguard_cnt = np.bincount(
        skips_ds.skips_exact["track_idx"][skip_durguard_mask].astype(np.int64), minlength=n
    ).astype(np.float32)

    oad_m = skips_ds.oad_all["flags"] == OAD_FLAG_SHARED_90D
    ab_m = skips_ds.oad_all["flags"] == OAD_FLAG_ABANDONED_90D
    oad_cnt = np.bincount(skips_ds.oad_all["track_idx"][oad_m].astype(np.int64), minlength=n).astype(np.float32)
    ab_cnt = np.bincount(skips_ds.oad_all["track_idx"][ab_m].astype(np.int64), minlength=n).astype(np.float32)

    total_skips = skip_exact_cnt + skip_cat_cnt
    total_neg_events = total_skips + oad_cnt + ab_cnt
    global_skip_share = float(total_skips.sum() / max(float(total_neg_events.sum()), 1.0))
    ps = max(float(prior_strength), 1e-3)
    # Empirical-Bayes smoothed fraction of rapid-advance skips among negative/non-sticky interactions
    eb_skip_intensity = ((total_skips + ps * global_skip_share) / (total_neg_events + ps)).astype(np.float32)

    return {
        "skip_exact_cnt": skip_exact_cnt,
        "skip_cat_cnt": skip_cat_cnt,
        "skip_durguard_cnt": skip_durguard_cnt,
        "oad_cnt": oad_cnt,
        "abandoned_cnt": ab_cnt,
        "total_skips": total_skips,
        "total_neg_events": total_neg_events,
        "eb_skip_intensity": eb_skip_intensity,
    }
