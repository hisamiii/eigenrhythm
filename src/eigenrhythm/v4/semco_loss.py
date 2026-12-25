"""SEMCo Sparse alpha-Entmax Contrastive Loss & Pre-L2 Norm-Growth Guard (V4 Experiment 3).

Isolated module under `src/eigenrhythm/v4/` implementing:
  - Exact closed-form `entmax15` (`alpha = 1.5`) with analytical Jacobian backward.
  - Static-iteration (`15`-iter bisect + safeguarded Newton polish) `entmax_bisect` for general
    `alpha > 1.0` (e.g. `1.25`, `1.5`), 100% XLA/TPU static-shape safe with zero dynamic loops.
  - Exact Fenchel-Young Tsallis alpha-entmax loss (`SEMCo`, arXiv:2604.01994) with exact envelope
    gradient `p* - y` (zeroing gradients on easy far-away negatives to eliminate semantic fog),
    smoothly converging to KL / cross-entropy dense softmax as `alpha -> 1.0`.
  - Compatibility with `corrected_logq` (arXiv:2507.09331) and causal popularity prior `log_p_prior`.
  - Same-artist false-negative masking across candidate pools.
  - Per-positive top-K hard-negative contrast (fixing single-scalar `p_mean_hn` positive smearing).
  - Pre-L2 norm variance regularizer `Var(log ||z_pre||_2)` (arXiv:2612.08068).
  - Zero-leakage batch verification helper integrating with `ZeroLeakageBlocklist`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _prepare_masked_logits(
    logits: torch.Tensor,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(z_work, valid_mask, safe_mask, row_has_valid)` along last dim without dynamic loops."""
    work_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    z = logits.to(dtype=work_dtype)
    if mask is None:
        cm = torch.ones_like(z, dtype=torch.bool)
    else:
        cm = mask.to(device=z.device, dtype=torch.bool)
        if cm.shape != z.shape:
            cm = torch.broadcast_to(cm, z.shape)
    row_has_valid = cm.any(dim=-1, keepdim=True)
    # Guard all-False rows by unmasking slot 0 during internal reductions, then zeroing output at end.
    slot0 = torch.zeros_like(cm)
    slot0[..., 0] = True
    safe_cm = cm | ((~row_has_valid) & slot0)
    return z, cm, safe_cm, row_has_valid


def _entmax15_forward_impl(
    z: torch.Tensor,
    cm: torch.Tensor,
    safe_cm: torch.Tensor,
    row_has_valid: torch.Tensor,
) -> torch.Tensor:
    """Exact closed-form `entmax15` (`alpha = 1.5`) along last dim; 100% static-shape XLA-safe."""
    x_half = 0.5 * z
    neg_inf = torch.full_like(x_half, float("-inf"))
    x_max = torch.where(safe_cm, x_half, neg_inf).amax(dim=-1, keepdim=True)
    # Guard all-False rows so x_shifted slot 0 is 0.0 instead of NaN from (-inf) - (-inf).
    x_shifted = torch.where(row_has_valid, x_half - x_max, torch.zeros_like(x_half))

    # Any valid entry <= -1.0 is provably outside the entmax15 support (since (0 - tau)^2 <= 1 => tau >= -1).
    # Clamping valid entries at -2.0 keeps xs^2 <= 4.0 (zero overflow) while preserving active NaNs.
    x_sort_in = torch.where(safe_cm, x_shifted, neg_inf)
    xs, sort_idx = torch.sort(x_sort_in, dim=-1, descending=True)
    sorted_valid = torch.gather(safe_cm, -1, sort_idx)
    xs_clean = torch.where(sorted_valid, xs.clamp_min(-2.0), torch.zeros_like(xs))

    c_dim = int(z.shape[-1])
    rho = torch.arange(1, c_dim + 1, device=z.device, dtype=z.dtype)
    mean = xs_clean.cumsum(dim=-1) / rho
    mean_sq = (xs_clean * xs_clean).cumsum(dim=-1) / rho
    ss = (rho * (mean_sq - mean * mean)).clamp_min(0.0)
    delta = (1.0 - ss) / rho
    tau_k = mean - torch.sqrt(delta.clamp_min(0.0))

    support = sorted_valid & (delta > 0.0) & (xs_clean > tau_k)
    k_star = support.sum(dim=-1, keepdim=True).clamp_min(1)
    tau_star = torch.gather(tau_k, -1, k_star - 1)

    p = (x_shifted - tau_star).clamp_min(0.0).pow(2)
    p = torch.where(cm & row_has_valid, p, torch.zeros_like(p))
    return p


def _entmax_bisect_forward_impl(
    z: torch.Tensor,
    alpha: float,
    cm: torch.Tensor,
    safe_cm: torch.Tensor,
    row_has_valid: torch.Tensor,
    n_iter: int = 15,
    polish_newton: bool = True,
) -> torch.Tensor:
    """Static-iteration bisection for `alpha`-entmax (`alpha > 1.0`) with exact analytic bracket."""
    a_m1 = float(alpha) - 1.0
    inv_a_m1 = 1.0 / a_m1
    z_scaled = a_m1 * z
    neg_inf = torch.full_like(z_scaled, float("-inf"))
    z_max = torch.where(safe_cm, z_scaled, neg_inf).amax(dim=-1, keepdim=True)
    z_hat = torch.where(row_has_valid, z_scaled - z_max, torch.zeros_like(z_scaled))
    zero = torch.zeros_like(z_hat)

    # Exact provable bracket: tau* in [-1, -n_valid^{-(alpha-1)}]
    n_valid = safe_cm.to(dtype=z.dtype).sum(dim=-1, keepdim=True).clamp_min(1.0)
    lo = torch.full_like(z_max, -1.0)
    hi = -torch.pow(n_valid, -a_m1)

    # Fixed static iteration count (zero dynamic control flow -> one static XLA HLO graph).
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        p_mid = torch.where(safe_cm, (z_hat - mid).clamp_min(0.0).pow(inv_a_m1), zero)
        s_mid = p_mid.sum(dim=-1, keepdim=True)
        too_high = s_mid > 1.0
        lo = torch.where(too_high, mid, lo)
        hi = torch.where(too_high, hi, mid)

    tau = 0.5 * (lo + hi)
    if polish_newton:
        # One safeguarded Newton step strictly inside [lo, hi] improves precision to ~1e-7 / 1e-10.
        diff = (z_hat - tau).clamp_min(0.0)
        p_cur = torch.where(safe_cm, diff.pow(inv_a_m1), zero)
        err = p_cur.sum(dim=-1, keepdim=True) - 1.0
        pos_d = safe_cm & (diff > 1e-12)
        diff_safe = torch.where(pos_d, diff, torch.ones_like(diff))
        deriv_terms = torch.where(pos_d, diff_safe.pow(inv_a_m1 - 1.0), zero)
        dg_dtau = -inv_a_m1 * deriv_terms.sum(dim=-1, keepdim=True)
        tau_new = tau - err / dg_dtau.clamp_max(-1e-12)
        tau = torch.minimum(torch.maximum(tau_new, lo), hi)

    p = (z_hat - tau).clamp_min(0.0).pow(inv_a_m1)
    p = torch.where(cm & row_has_valid, p, zero)
    return p


class _EntmaxAlphaFunction(torch.autograd.Function):
    """Differentiable masked `alpha`-entmax (`alpha > 1.0`) with exact sparse Jacobian backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits: torch.Tensor,
        mask: torch.Tensor | None,
        alpha: float,
        n_iter: int,
        use_closed_form_15: bool,
        polish_newton: bool,
    ) -> torch.Tensor:
        z, cm, safe_cm, row_has_valid = _prepare_masked_logits(logits, mask)
        if use_closed_form_15 and abs(float(alpha) - 1.5) <= 1e-12:
            p = _entmax15_forward_impl(z, cm, safe_cm, row_has_valid)
        else:
            p = _entmax_bisect_forward_impl(
                z,
                float(alpha),
                cm,
                safe_cm,
                row_has_valid,
                n_iter=int(n_iter),
                polish_newton=bool(polish_newton),
            )
        ctx.alpha = float(alpha)
        ctx.orig_dtype = logits.dtype
        ctx.save_for_backward(p, cm)
        return p.to(dtype=logits.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        p, cm = ctx.saved_tensors
        alpha = float(ctx.alpha)
        g = grad_output.to(dtype=p.dtype)
        # Exact Jacobian: J_jk = s_j (delta_jk - s_k / sum(s)), where s_j = p_j^{2 - alpha} on support {p_j > 0}.
        supp = (p > 0.0) & cm
        p_safe = torch.where(supp, p, torch.ones_like(p))
        s = torch.where(supp, p_safe.pow(2.0 - alpha), torch.zeros_like(p))
        g_clean = torch.where(supp, g, torch.zeros_like(g))
        s_sum = s.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        dot = (s * g_clean).sum(dim=-1, keepdim=True) / s_sum
        grad_z = s * (g_clean - dot)
        grad_z = torch.where(cm, grad_z, torch.zeros_like(grad_z))
        return grad_z.to(dtype=ctx.orig_dtype), None, None, None, None, None


class _EntmaxFenchelYoungLossFunction(torch.autograd.Function):
    """Exact Tsallis alpha-entmax Fenchel-Young loss with analytical envelope gradient `p* - y`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits: torch.Tensor,
        target_dist: torch.Tensor,
        mask: torch.Tensor | None,
        alpha: float,
        n_iter: int,
        polish_newton: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z, cm, safe_cm, row_has_valid = _prepare_masked_logits(logits, mask)
        y = torch.where(cm & row_has_valid, target_dist.to(dtype=z.dtype), torch.zeros_like(z))
        if abs(float(alpha) - 1.5) <= 1e-12:
            p = _entmax15_forward_impl(z, cm, safe_cm, row_has_valid)
        else:
            p = _entmax_bisect_forward_impl(
                z,
                float(alpha),
                cm,
                safe_cm,
                row_has_valid,
                n_iter=int(n_iter),
                polish_newton=bool(polish_newton),
            )

        a = float(alpha)
        inv_aa1 = 1.0 / (a * (a - 1.0))
        zero = torch.zeros_like(p)
        # Tsallis entropy H_alpha^T(q) = sum(q - q^alpha) / (alpha * (alpha - 1))
        p_pos = p > 0.0
        y_pos = y > 0.0
        p_pow = torch.where(p_pos, torch.where(p_pos, p, torch.ones_like(p)).pow(a), zero)
        y_pow = torch.where(y_pos, torch.where(y_pos, y, torch.ones_like(y)).pow(a), zero)
        h_p = inv_aa1 * (p - p_pow).sum(dim=-1)
        h_y = inv_aa1 * (y - y_pow).sum(dim=-1)

        # Evaluate <p - y, z> strictly on valid masked slots so 0 * (-inf/NaN) in masked slots never triggers NaN.
        inner = torch.where(cm & row_has_valid, (p - y) * z, zero).sum(dim=-1)
        loss = (inner + h_p - h_y).clamp_min(0.0)
        loss = torch.where(row_has_valid.squeeze(-1), loss, torch.zeros_like(loss))

        ctx.orig_dtype = logits.dtype
        ctx.save_for_backward(p, y, cm, row_has_valid)
        return loss.to(dtype=logits.dtype), p.to(dtype=logits.dtype)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_loss: torch.Tensor,
        grad_p: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        del grad_p  # p returned as detached telemetry only
        p, y, cm, row_has_valid = ctx.saved_tensors
        g_row = grad_loss.to(dtype=p.dtype).unsqueeze(-1)
        # Danskin / envelope theorem: d L_alpha(z; y) / d z = p* - y (exact 0 on zero-prob negatives!).
        grad_z = torch.where(cm & row_has_valid, g_row * (p - y), torch.zeros_like(p))
        return grad_z.to(dtype=ctx.orig_dtype), None, None, None, None, None


def _move_dim_last(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, int]:
    d = dim if dim >= 0 else x.ndim + dim
    if d < 0 or d >= x.ndim:
        raise ValueError(f"dim {dim} out of range for tensor of ndim {x.ndim}")
    if d == x.ndim - 1:
        return x, d
    return x.movedim(d, -1), d


def entmax15(
    logits: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    dim: int = -1,
) -> torch.Tensor:
    """Exact closed-form `1.5`-entmax (`entmax15`) along `dim` with optional candidate mask."""
    z, d = _move_dim_last(logits, dim)
    m = mask.movedim(d, -1) if (mask is not None and d != logits.ndim - 1) else mask
    out = _EntmaxAlphaFunction.apply(z, m, 1.5, 15, True, False)
    return out if d == logits.ndim - 1 else out.movedim(-1, d)


def entmax_bisect(
    logits: torch.Tensor,
    *,
    alpha: float = 1.25,
    mask: torch.Tensor | None = None,
    n_iter: int = 15,
    polish_newton: bool = True,
    dim: int = -1,
) -> torch.Tensor:
    """Static-iteration (`n_iter=15` default) XLA-safe `alpha`-entmax (`alpha > 1.0`) along `dim`."""
    a = float(alpha)
    if not (a > 1.0):
        raise ValueError(f"entmax_bisect requires alpha > 1.0, got {alpha!r}")
    if int(n_iter) < 1:
        raise ValueError(f"n_iter must be >= 1, got {n_iter!r}")
    z, d = _move_dim_last(logits, dim)
    m = mask.movedim(d, -1) if (mask is not None and d != logits.ndim - 1) else mask
    out = _EntmaxAlphaFunction.apply(z, m, a, int(n_iter), False, bool(polish_newton))
    return out if d == logits.ndim - 1 else out.movedim(-1, d)


def entmax_alpha(
    logits: torch.Tensor,
    *,
    alpha: float = 1.25,
    mask: torch.Tensor | None = None,
    n_iter: int = 15,
    polish_newton: bool = True,
    dim: int = -1,
) -> torch.Tensor:
    """Unified `alpha`-entmax (`alpha == 1.0` -> softmax, `alpha == 1.5` -> exact `entmax15`, else bisect)."""
    a = float(alpha)
    if a < 1.0:
        raise ValueError(f"entmax_alpha requires alpha >= 1.0, got {alpha!r}")
    if a == 1.0:
        z, d = _move_dim_last(logits, dim)
        m = mask.movedim(d, -1) if (mask is not None and d != logits.ndim - 1) else mask
        z_w, cm, safe_cm, row_has_valid = _prepare_masked_logits(z, m)
        z_m = torch.where(safe_cm, z_w, torch.full_like(z_w, float("-inf")))
        p = torch.softmax(torch.where(row_has_valid, z_m, torch.zeros_like(z_m)), dim=-1)
        p = torch.where(cm & row_has_valid, p, torch.zeros_like(p)).to(dtype=logits.dtype)
        return p if d == logits.ndim - 1 else p.movedim(-1, d)
    if abs(a - 1.5) <= 1e-12:
        return entmax15(logits, mask=mask, dim=dim)
    return entmax_bisect(logits, alpha=a, mask=mask, n_iter=n_iter, polish_newton=polish_newton, dim=dim)


def entmax_fenchel_young_loss(
    logits: torch.Tensor,
    target_dist: torch.Tensor,
    *,
    alpha: float = 1.25,
    cand_mask: torch.Tensor | None = None,
    n_iter: int = 15,
    polish_newton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row Tsallis `alpha`-entmax Fenchel-Young loss `(B,)` and detached probabilities `(B, C)`.

    At `alpha == 1.0`, evaluates exact dense KL divergence `KL(target_dist || softmax(logits))`,
    which equals standard cross-entropy for one-hot targets and matches the `alpha -> 1+` limit
    of the Fenchel-Young loss (both value and gradient `p* - y`).
    """
    a = float(alpha)
    if a < 1.0:
        raise ValueError(f"entmax_fenchel_young_loss requires alpha >= 1.0, got {alpha!r}")
    if a == 1.0:
        z, cm, safe_cm, row_has_valid = _prepare_masked_logits(logits, cand_mask)
        y = torch.where(cm & row_has_valid, target_dist.to(dtype=z.dtype), torch.zeros_like(z))
        z_m = torch.where(safe_cm, z, torch.full_like(z, float("-inf")))
        z_m = torch.where(row_has_valid, z_m, torch.zeros_like(z_m))
        log_p = F.log_softmax(z_m, dim=-1)
        p = torch.where(cm & row_has_valid, torch.exp(log_p), torch.zeros_like(z))
        y_pos = y > 0.0
        y_log_y = torch.where(y_pos, y * torch.log(torch.where(y_pos, y, torch.ones_like(y))), torch.zeros_like(y))
        ce = -torch.where(cm & row_has_valid, y * log_p, torch.zeros_like(y)).sum(dim=-1)
        kl = (ce + y_log_y.sum(dim=-1)).clamp_min(0.0)
        kl = torch.where(row_has_valid.squeeze(-1), kl, torch.zeros_like(kl))
        return kl.to(dtype=logits.dtype), p.detach().to(dtype=logits.dtype)
    loss, p = _EntmaxFenchelYoungLossFunction.apply(logits, target_dist, cand_mask, a, int(n_iter), bool(polish_newton))
    return loss, p.detach()


def build_same_artist_false_neg_mask(
    cand_artist_ids: torch.Tensor,
    pos_mask: torch.Tensor,
    *,
    seen_artist_ids: torch.Tensor | None = None,
    cand_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build `(B, C)` boolean mask of non-positive candidates sharing an artist with user positives/history.

    Static-shape XLA-safe: `artist_id < 0` is treated as padding/unknown and never matches.
    Positive candidates (`pos_mask == True`) are NEVER marked as false negatives.
    """
    if cand_artist_ids.ndim == 1:
        c_art = cand_artist_ids.unsqueeze(0).expand(pos_mask.shape[0], -1)
    else:
        c_art = cand_artist_ids
    B, C = pos_mask.shape
    device = pos_mask.device
    c_art = c_art.to(device=device, dtype=torch.long)
    pm = pos_mask.to(device=device, dtype=torch.bool)
    cm = torch.ones((B, C), device=device, dtype=torch.bool) if cand_mask is None else cand_mask.to(device=device, dtype=torch.bool)
    c_valid = cm & (c_art >= 0)

    # Match against any positive candidate's artist in the same user row: (B, C, C)
    pos_art_ok = pm & c_valid
    same_pos_art = (
        (c_art.unsqueeze(2) == c_art.unsqueeze(1))
        & c_valid.unsqueeze(2)
        & pos_art_ok.unsqueeze(1)
    ).any(dim=-1)

    if seen_artist_ids is not None:
        s_art = seen_artist_ids.to(device=device, dtype=torch.long)
        if s_art.ndim == 1:
            s_art = s_art.unsqueeze(0).expand(B, -1)
        s_valid = s_art >= 0
        same_seen_art = (
            (c_art.unsqueeze(2) == s_art.unsqueeze(1))
            & c_valid.unsqueeze(2)
            & s_valid.unsqueeze(1)
        ).any(dim=-1)
        same_art = same_pos_art | same_seen_art
    else:
        same_art = same_pos_art

    return same_art & cm & (~pm)


def compute_pre_l2_norm_var_loss(
    z_pre: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pre-L2 norm variance regularizer `Var(log ||z_pre||_2)` (arXiv:2612.08068).

    Counters orthogonal-gradient norm inflation of popular tracks under cosine losses.
    Accepts `(B, D)` or `(B, M, D)` pre-L2 tensors (averages variance across middle aspect dims `M`).
    100% static-shape XLA-safe; returns exact `0.0` when `< 2` valid items exist.
    """
    zero = z_pre.new_zeros((), dtype=torch.float32)
    if z_pre.ndim < 2 or int(z_pre.shape[0]) < 2:
        return zero
    B = int(z_pre.shape[0])
    device = z_pre.device
    vm = (
        torch.ones((B,), device=device, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(device=device, dtype=torch.bool)
    )
    z_f = z_pre.float()
    if z_f.ndim == 2:
        z_f = z_f.unsqueeze(1)  # (B, 1, D)
    elif z_f.ndim > 3:
        z_f = z_f.reshape(B, -1, int(z_f.shape[-1]))

    # Mask padded rows cleanly without touching active NaNs (fail-closed if active row is NaN).
    vm3 = vm[:, None, None]
    z_masked = torch.where(vm3, z_f, torch.zeros_like(z_f))
    norms = torch.sqrt((z_masked * z_masked).sum(dim=-1) + float(eps) * float(eps))  # (B, M)
    log_n = torch.where(vm[:, None], torch.log(norms.clamp_min(float(eps))), torch.zeros_like(norms))

    n_valid = vm.float().sum()
    denom = n_valid.clamp_min(1.0)
    mu = log_n.sum(dim=0, keepdim=True) / denom  # (1, M)
    diff = torch.where(vm[:, None], log_n - mu, torch.zeros_like(log_n))
    var = (diff * diff).sum(dim=0) / denom  # (M,)
    return torch.where(n_valid >= 2.0, var.mean(), zero)


def compute_per_positive_hard_neg_loss(
    logits: torch.Tensor,
    pos_mask: torch.Tensor,
    *,
    cand_mask: torch.Tensor | None = None,
    pos_weights: torch.Tensor | None = None,
    false_neg_mask: torch.Tensor | None = None,
    hard_neg_k: int = 16,
) -> torch.Tensor:
    """Per-positive top-K hard-negative InfoNCE (fixes single-scalar `p_mean_hn` positive smearing).

    Contrasts EACH valid positive `p` individually against the user's top-`hard_neg_k` hardest valid
    negatives (excluding positives and `false_neg_mask`), using exact identity:
      `-log(exp(s_p) / (exp(s_p) + sum_k exp(h_k))) == softplus(logsumexp(h_1..K) - s_p)`.
    100% static-shape XLA-safe with `O(B * C)` memory.
    """
    B, C = logits.shape
    device = logits.device
    zero = logits.new_zeros((), dtype=torch.float32)
    if C <= 1 or int(hard_neg_k) <= 0:
        return zero

    cm = torch.ones((B, C), device=device, dtype=torch.bool) if cand_mask is None else cand_mask.to(device=device, dtype=torch.bool)
    pm = pos_mask.to(device=device, dtype=torch.bool) & cm
    neg_m = cm & (~pm)
    if false_neg_mask is not None:
        neg_m = neg_m & (~false_neg_mask.to(device=device, dtype=torch.bool))

    log_f = logits.float()
    k_h = min(int(hard_neg_k), max(1, C - 1))
    # Select top-K hardest negatives with detached scores so gradient flows only through selected logits
    neg_sc = torch.where(neg_m, log_f.detach(), torch.full_like(log_f, -1e9))
    h_idx = torch.topk(neg_sc, k=k_h, dim=-1).indices  # (B, K_h)
    h_valid = torch.gather(neg_m, 1, h_idx)  # (B, K_h)
    has_hn_row = h_valid.any(dim=-1)  # (B,)

    # Safe mask for logsumexp on rows with zero valid negatives
    h_safe = h_valid.clone()
    h_safe[:, 0] = h_safe[:, 0] | (~has_hn_row)
    h_logits = torch.where(h_safe, torch.gather(log_f, 1, h_idx), torch.full((B, k_h), -1e9, device=device, dtype=torch.float32))
    lse_hn = torch.logsumexp(h_logits, dim=-1, keepdim=True)  # (B, 1)

    # Exact per-positive -log softmax([s_p, h_1..K])[0] == softplus(lse_hn - s_p)
    if pos_weights is not None:
        pw = torch.where(pm, pos_weights.float().clamp_min(0.0), torch.zeros_like(log_f))
    else:
        pw = pm.float()
    pw_sum = pw.sum(dim=-1, keepdim=True)
    row_ok = (pw_sum.squeeze(-1) > 0.0) & has_hn_row
    target_w = pw / pw_sum.clamp_min(1e-6)

    per_pos_loss = torch.where(pm, F.softplus(lse_hn - log_f), torch.zeros_like(log_f))
    row_loss = (per_pos_loss * target_w).sum(dim=-1)
    n_ok = row_ok.float().sum()
    return torch.where(n_ok > 0.0, (row_loss * row_ok.float()).sum() / n_ok.clamp_min(1.0), zero)


def _unpack_block_result(res: Any) -> bool:
    if isinstance(res, tuple):
        return bool(res[0])
    return bool(res)


def verify_semco_batch_zero_leakage(
    blocklist: Any,
    *,
    recording_mbids: Sequence[str | None] | None = None,
    artist_mbids: Sequence[str | None] | None = None,
    artists: Sequence[str | None] | None = None,
    titles: Sequence[str | None] | None = None,
    deezer_track_ids: Sequence[str | None] | None = None,
    deezer_artist_ids: Sequence[str | None] | None = None,
    usernames: Sequence[str | None] | None = None,
) -> dict[str, int]:
    """Fail-closed zero-leakage check of a SEMCo training batch against `ZeroLeakageBlocklist`.

    Supports both `eigenrhythm.taste_xfmr.data_packer.ZeroLeakageBlocklist` and
    `eigenrhythm.data.zero_leakage_blocklist.ZeroLeakageBlocklist`.
    """
    is_meta_bl = hasattr(blocklist, "add_blocked_track_meta")

    blocked_users = 0
    if usernames is not None:
        for u in usernames:
            if not u:
                continue
            res_u = blocklist.is_user_blocked(username=u) if is_meta_bl else blocklist.is_user_blocked(u)
            if _unpack_block_result(res_u):
                blocked_users += 1
    if blocked_users > 0:
        raise AssertionError(f"ZERO-LEAKAGE VIOLATION: {blocked_users} blocked eval user(s) in SEMCo batch!")

    seq_list = [
        x
        for x in (recording_mbids, artist_mbids, artists, titles, deezer_track_ids, deezer_artist_ids)
        if x is not None
    ]
    n_items = max((len(x) for x in seq_list), default=0)

    blocked_items = 0
    for i in range(n_items):
        rec_mbid = recording_mbids[i] if recording_mbids is not None else None
        art_mbid = artist_mbids[i] if artist_mbids is not None else None
        art = artists[i] if artists is not None else None
        tit = titles[i] if titles is not None else None
        dz_t = deezer_track_ids[i] if deezer_track_ids is not None else None
        dz_a = deezer_artist_ids[i] if deezer_artist_ids is not None else None
        if is_meta_bl:
            res_t = blocklist.is_track_blocked(
                meta={
                    "recording_mbid": rec_mbid or "",
                    "artist_mbid": art_mbid or "",
                    "artist": art or "",
                    "title": tit or "",
                    "deezer_track_id": dz_t or "",
                    "deezer_artist_id": dz_a or "",
                }
            )
        else:
            res_t = blocklist.is_track_blocked(
                rec_mbid=rec_mbid,
                art_mbid=art_mbid,
                artist=art,
                title=tit,
                deezer_track_id=dz_t,
            )
        if _unpack_block_result(res_t):
            blocked_items += 1
    if blocked_items > 0:
        raise AssertionError(f"ZERO-LEAKAGE VIOLATION: {blocked_items}/{n_items} blocked eval item(s) in SEMCo batch!")
    return {"checked_items": int(n_items), "checked_users": len(usernames) if usernames is not None else 0, "violations": 0}


@dataclass
class SEMCoLossConfig:
    """Configuration for `SEMCoContrastiveLoss` (V4 Experiment 3)."""

    alpha: float = 1.25  # 1.0 => dense softmax KL/CE, 1.25 => bisect entmax, 1.5 => exact closed-form entmax15
    bisect_iters: int = 15
    polish_newton: bool = True
    contrastive_weight: float = 1.0
    logit_clamp: float = 30.0
    label_smoothing: float = 0.0
    corrected_logq: bool = True  # arXiv:2507.09331 (RecSys 2025)
    pop_prior_alpha: float = 0.0
    mask_same_artist_negatives: bool = True
    hard_neg_weight: float = 0.0
    hard_neg_k: int = 16
    pre_l2_norm_var_weight: float = 0.0  # arXiv:2612.08068


@dataclass
class SEMCoLossOutput:
    total: torch.Tensor
    contrastive: torch.Tensor
    hard_neg: torch.Tensor
    pre_l2_norm_var: torch.Tensor
    mean_support_frac: torch.Tensor
    mean_zero_grad_neg_frac: torch.Tensor


class SEMCoContrastiveLoss(nn.Module):
    """Static-shape XLA-safe SEMCo sparse alpha-entmax contrastive loss + norm-growth guard."""

    def __init__(self, cfg: SEMCoLossConfig | None = None):
        super().__init__()
        self.cfg = cfg or SEMCoLossConfig()
        if float(self.cfg.alpha) < 1.0:
            raise ValueError(f"SEMCoLossConfig.alpha must be >= 1.0, got {self.cfg.alpha!r}")

    def forward(
        self,
        logits: torch.Tensor,
        pos_mask: torch.Tensor,
        *,
        cand_mask: torch.Tensor | None = None,
        pos_weights: torch.Tensor | None = None,
        log_q_cand: torch.Tensor | None = None,
        log_p_prior: torch.Tensor | None = None,
        same_artist_cand_mask: torch.Tensor | None = None,
        cand_artist_ids: torch.Tensor | None = None,
        seen_artist_ids: torch.Tensor | None = None,
        z_pre: torch.Tensor | None = None,
        z_pre_valid_mask: torch.Tensor | None = None,
    ) -> SEMCoLossOutput:
        """Compute sparse alpha-entmax contrastive loss + per-positive hard-neg + pre-L2 norm variance."""
        B, C = logits.shape
        device = logits.device
        zero = logits.new_zeros((), dtype=torch.float32)

        cm = (
            torch.ones((B, C), device=device, dtype=torch.bool)
            if cand_mask is None
            else cand_mask.to(device=device, dtype=torch.bool)
        )
        pm = pos_mask.to(device=device, dtype=torch.bool) & cm

        # Build / merge same-artist false-negative mask (never masks genuine positives).
        fn_mask = torch.zeros((B, C), device=device, dtype=torch.bool)
        if self.cfg.mask_same_artist_negatives:
            if same_artist_cand_mask is not None:
                fn_mask = fn_mask | (same_artist_cand_mask.to(device=device, dtype=torch.bool) & cm & (~pm))
            if cand_artist_ids is not None:
                fn_mask = fn_mask | build_same_artist_false_neg_mask(
                    cand_artist_ids, pm, seen_artist_ids=seen_artist_ids, cand_mask=cm
                )

        # Effective candidate mask excludes false-negative same-artist tracks from the negative denominator.
        eff_cm = (cm & (~fn_mask)) | pm

        lim = float(self.cfg.logit_clamp)
        # Preserve NaN/Inf on active entries (fail-closed) while clamping finite values symmetrically,
        # and strictly zero masked-out entries so padded NaN/Inf can never leak into outputs or grads.
        raw_f = logits.float()
        active_fin = torch.isfinite(raw_f)
        clamped = raw_f.clamp(-lim, lim)
        nan_t = torch.full_like(raw_f, float("nan"))
        log_f = torch.where(eff_cm, torch.where(active_fin, clamped, nan_t), torch.zeros_like(raw_f))
        eff_cm_f = eff_cm.float()

        # Optional causal popularity prior (Menon et al. / PDA)
        pop_alpha = float(self.cfg.pop_prior_alpha)
        if log_p_prior is not None and pop_alpha > 0.0:
            lp = torch.nan_to_num(log_p_prior.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=-20.0)
            if lp.ndim == 1:
                lp = lp.unsqueeze(0).expand(B, C)
            lp_mean = (lp * eff_cm_f).sum(dim=-1, keepdim=True) / eff_cm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            log_eff = log_f + pop_alpha * ((lp - lp_mean) * eff_cm_f)
            c_lim = max(lim, 60.0)
        else:
            log_eff = log_f
            c_lim = lim

        # Sampled-softmax log-Q debiasing (`corrected_logq`: arXiv:2507.09331)
        if log_q_cand is not None:
            lq = torch.nan_to_num(log_q_cand.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=-20.0)
            if lq.ndim == 1:
                lq = lq.unsqueeze(0).expand(B, C)
            if self.cfg.corrected_logq:
                neg_mask = eff_cm & (~pm)
                k_neg = neg_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                log_k_neg = torch.log(k_neg)
                q_pos_mass = (torch.exp(lq.clamp(-40.0, 0.0)) * pm.float()).sum(dim=-1, keepdim=True).clamp(0.0, 1.0 - 1e-6)
                log_one_minus_q_pos = torch.log1p(-q_pos_mass)
                neg_log = (log_eff - (lq - log_one_minus_q_pos) - log_k_neg).clamp(-c_lim, c_lim)
                log_c = torch.where(pm, log_eff.clamp(-c_lim, c_lim), neg_log)
            else:
                lq_mean = (lq * eff_cm_f).sum(dim=-1, keepdim=True) / eff_cm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                log_c = (log_eff - (lq - lq_mean) * eff_cm_f).clamp(-c_lim, c_lim)
        else:
            log_c = log_eff.clamp(-c_lim, c_lim)

        # Target distribution over multi-positive targets
        if pos_weights is not None:
            pw = torch.where(pm, pos_weights.float().clamp_min(0.0), torch.zeros_like(log_f))
        else:
            pw = pm.float()
        pw_sum = pw.sum(dim=-1, keepdim=True)
        row_has_pos = (pw_sum.squeeze(-1) > 0.0) & eff_cm.any(dim=-1)
        target_dist = pw / pw_sum.clamp_min(1e-6)

        eps_ls = float(self.cfg.label_smoothing)
        if eps_ls > 0.0:
            unif = eff_cm_f / eff_cm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            target_eff = (1.0 - eps_ls) * target_dist + eps_ls * unif
        else:
            target_eff = target_dist

        fy_row, probs = entmax_fenchel_young_loss(
            log_c,
            target_eff,
            alpha=float(self.cfg.alpha),
            cand_mask=eff_cm,
            n_iter=int(self.cfg.bisect_iters),
            polish_newton=bool(self.cfg.polish_newton),
        )
        n_pos_rows = row_has_pos.float().sum()
        l_contrast = torch.where(
            n_pos_rows > 0.0,
            (fy_row * row_has_pos.float()).sum() / n_pos_rows.clamp_min(1.0),
            zero,
        )

        # Per-positive top-K hard-negative contrast (replaces mean-pooled p_mean_hn)
        if float(self.cfg.hard_neg_weight) > 0.0:
            l_hn = compute_per_positive_hard_neg_loss(
                log_f,
                pm,
                cand_mask=eff_cm,
                pos_weights=pos_weights,
                false_neg_mask=fn_mask,
                hard_neg_k=int(self.cfg.hard_neg_k),
            )
        else:
            l_hn = zero

        # Pre-L2 norm variance regularizer (arXiv:2612.08068)
        if float(self.cfg.pre_l2_norm_var_weight) > 0.0 and z_pre is not None:
            l_norm_var = compute_pre_l2_norm_var_loss(z_pre, valid_mask=z_pre_valid_mask)
        else:
            l_norm_var = zero

        # Sparsity telemetry on valid positive rows
        supp_cnt = ((probs > 0.0) & eff_cm).float().sum(dim=-1)
        valid_cnt = eff_cm_f.sum(dim=-1).clamp_min(1.0)
        mean_supp = torch.where(
            n_pos_rows > 0.0,
            ((supp_cnt / valid_cnt) * row_has_pos.float()).sum() / n_pos_rows.clamp_min(1.0),
            zero,
        )
        neg_m = eff_cm & (~pm)
        neg_cnt = neg_m.float().sum(dim=-1)
        zero_neg_cnt = ((probs == 0.0) & neg_m).float().sum(dim=-1)
        has_neg_row = row_has_pos & (neg_cnt > 0.0)
        n_neg_rows = has_neg_row.float().sum()
        mean_zero_neg = torch.where(
            n_neg_rows > 0.0,
            ((zero_neg_cnt / neg_cnt.clamp_min(1.0)) * has_neg_row.float()).sum() / n_neg_rows.clamp_min(1.0),
            zero,
        )

        total = (
            float(self.cfg.contrastive_weight) * l_contrast
            + float(self.cfg.hard_neg_weight) * l_hn
            + float(self.cfg.pre_l2_norm_var_weight) * l_norm_var
        )
        return SEMCoLossOutput(
            total=total,
            contrastive=l_contrast,
            hard_neg=l_hn,
            pre_l2_norm_var=l_norm_var,
            mean_support_frac=mean_supp.detach(),
            mean_zero_grad_neg_frac=mean_zero_neg.detach(),
        )
