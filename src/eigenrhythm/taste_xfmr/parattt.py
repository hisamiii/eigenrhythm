"""ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories (arXiv:2610.38255).

Pure eager PyTorch implementation (zero Triton/Inductor/CUDA extensions; ROCm, CUDA, TPU, CPU safe).
Standalone additive module with zero edits to existing ``taste_xfmr`` files.

Implements:
  1. ``ParaTTTMemoryCore``: exact token-by-token online GD recurrence (Eq. 2) + ``O(1)`` streaming
     decode step + exact ParaTTT 3-pass parallel iterative refinement (Algorithm 1 & Appendix C.1-C.5):
       - Step 1: Parallel forward pass (shifted GLA or hidden-layer gated delta rule, Eq. 4 / Eq. 17)
       - Step 2: Exact chunkwise gated-delta-rule readout + feature gradient ``DeltaRuleGrad`` (Eq. 5, 20-23)
       - Step 3: Parallel backward pass via shifted transposed scan (Eq. 6) + damped Picard update (Eq. 7)
       - Final pass: shifted features for keys, unshifted features for queries, exact readout output (Eq. 22)
     Supports arbitrary memory depth ``L >= 2`` (default ``L = 2``), ``SiLU``/``GELU`` activations,
     ``"hard"`` (unit-ball projection, Appendix D) or ``"soft"`` (Theorem 1 Lipschitz clip) or ``"none"``
     feature clipping, and optional readout centering (Section 3.4 / Appendix C.5).
  2. ``ParaTTTTasteLayer`` (and ``ParaTTTTasteBlock``): drop-in multi-head sequence mixer for
     ``TasteXfmr`` (``(B, T, D) -> (B, T, D)``) with causal width-4 conv, RMS-normalized ``k/q``,
     shared Gated DeltaNet decay ``alpha_t`` (with optional ``dt_prev`` modulation), per-layer ``eta_t``
     (with optional causal engagement/skip modulation), zero item-ID tables, and strict pad/causality safety.
  3. ``ParaTTTTasteAdapter``: zero-pretraining strictly causal prefix-only user taste adapter over
     multi-view audio transitions ``(k_t -> v_{t+1})`` with trailing-pad-safe ``skip_v[last_valid] = False``
     and residual anchor to the initial prior ``W0`` so short histories never overfit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Helpers: RMSNorm, activations, feature projection & safe causal decay ratios
# ---------------------------------------------------------------------------


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMSNorm scaling vector norm to sqrt(d) (paper Section 3.1)."""
    orig_dtype = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig_dtype)


class _LearnedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig_dtype)


def _act_and_deriv(z: torch.Tensor, activation: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Pointwise activation sigma(z) and its exact derivative sigma'(z)."""
    if activation == "silu":
        s = torch.sigmoid(z)
        h = z * s
        ds = s * (1.0 + z * (1.0 - s))
        return h, ds
    if activation == "gelu":
        inv_sqrt2 = 0.7071067811865476
        inv_sqrt2pi = 0.3989422804014327
        cdf = 0.5 * (1.0 + torch.erf(z * inv_sqrt2))
        pdf = inv_sqrt2pi * torch.exp(-0.5 * z * z)
        return z * cdf, cdf + z * pdf
    raise ValueError(f"Unsupported activation {activation!r} (expected 'silu' or 'gelu')")


def _feature_clip(u: torch.Tensor, mode: str, eps: float = 1e-12) -> torch.Tensor:
    """Project hidden features onto unit ball (hard) or soft clip (Theorem 1)."""
    if mode == "none":
        return u
    norm_sq = u.pow(2).sum(dim=-1, keepdim=True)
    if mode == "soft":
        return u * torch.rsqrt(1.0 + norm_sq)
    if mode == "hard":
        norm = torch.sqrt(norm_sq + eps)
        denom = torch.clamp(norm, min=1.0)
        return u / denom
    raise ValueError(f"Unsupported proj_mode {mode!r} (expected 'hard', 'soft', or 'none')")


def _feature_clip_vjp(u: torch.Tensor, phi: torch.Tensor, g: torch.Tensor, mode: str, eps: float = 1e-12) -> torch.Tensor:
    """Exact vector-Jacobian product J_n(u)^T g for unit-ball / soft-clip projection."""
    if mode == "none":
        return g
    norm_sq = u.pow(2).sum(dim=-1, keepdim=True)
    dot = (phi * g).sum(dim=-1, keepdim=True)
    if mode == "soft":
        inv_s = torch.rsqrt(1.0 + norm_sq)
        return (g - dot * phi) * inv_s
    if mode == "hard":
        norm = torch.sqrt(norm_sq + eps)
        inside = norm <= 1.0
        scaled = (g - dot * phi) / torch.clamp(norm, min=1.0)
        return torch.where(inside, g, scaled)
    raise ValueError(f"Unsupported proj_mode {mode!r}")


def _safe_chunk_decays(alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute zero-safe, NaN-free intra-chunk decay factors in the input float dtype.

    Args:
      alpha: ``(..., C)`` decay gates in ``[0, 1]``.

    Returns:
      - ``gamma``: ``(..., C)`` where ``gamma[t] = prod_{i=0}^{t} alpha[i]``
      - ``gamma_ratio``: ``(..., C, C)`` where ``gamma_ratio[t, j] = prod_{i=j+1}^{t} alpha[i]``
        for ``t >= j`` (and ``0`` for ``t < j``).
      - ``gamma_end``: ``(..., C)`` where ``gamma_end[j] = prod_{i=j+1}^{C-1} alpha[i]``
        (with ``gamma_end[C-1] = 1.0``).
    """
    C = alpha.shape[-1]
    is_zero = alpha <= 0.0
    zero_cum = is_zero.to(torch.int32).cumsum(dim=-1)
    safe_a = torch.where(is_zero, torch.ones_like(alpha), alpha)
    log_a = torch.log(safe_a)
    log_cum = log_a.cumsum(dim=-1)

    # gamma[t] = prod_{i=0..t} alpha[i]
    gamma = torch.where(zero_cum > 0, torch.zeros_like(log_cum), torch.exp(log_cum))

    # gamma_ratio[t, j] = prod_{i=j+1..t} alpha[i] for t >= j
    causal = torch.tril(torch.ones((C, C), device=alpha.device, dtype=torch.bool))
    diff_log = log_cum.unsqueeze(-1) - log_cum.unsqueeze(-2)
    diff_zero = zero_cum.unsqueeze(-1) - zero_cum.unsqueeze(-2)
    valid_pos = causal & (diff_zero == 0)
    # Clamp diff_log inside non-causal/zero masked positions before exp so backward is finite.
    safe_diff = torch.where(valid_pos, diff_log, torch.zeros_like(diff_log))
    gamma_ratio = torch.where(valid_pos, torch.exp(safe_diff), torch.zeros_like(safe_diff))

    # gamma_end[j] = prod_{i=j+1..C-1} alpha[i] == gamma_ratio[C-1, j]
    gamma_end = gamma_ratio[..., -1, :]
    return gamma, gamma_ratio, gamma_end


def _pad_seq_right(x: torch.Tensor, pad: int, value: float = 0.0, seq_dim: int = -2) -> torch.Tensor:
    if pad <= 0:
        return x
    shape = list(x.shape)
    shape[seq_dim] = pad
    p = torch.full(shape, value, device=x.device, dtype=x.dtype)
    return torch.cat([x, p], dim=seq_dim)


def _chunk_gla_scan(
    keys: torch.Tensor,
    values: torch.Tensor,
    queries: torch.Tensor,
    alpha: torch.Tensor,
    *,
    chunk_size: int = 64,
    shifted: bool = True,
    return_unshifted_queries: torch.Tensor | None = None,
    return_state: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Exact chunkwise Gated Linear Attention scan (Appendix C.1, Eq. 14-15).

    State recurrence:
      ``S_t = alpha_t * S_{t-1} + v_t k_t^T`` (stored transposed as ``(d_k, d_v)``).
    Shifted read:   ``o_t = alpha_t * S_{t-1}^T q_t = sum_{j < t} (prod_{i=j+1}^t alpha_i) (q_t^T k_j) v_j``.
    Unshifted read: ``o_t = S_t^T q_t             = sum_{j <= t} (prod_{i=j+1}^t alpha_i) (q_t^T k_j) v_j``.

    Args:
      keys: ``(..., T, d_k)``
      values: ``(..., T, d_v)``
      queries: ``(..., T, d_k)``
      alpha: ``(..., T)`` in ``[0, 1]``
      return_unshifted_queries: optional ``(..., T, d_k)`` read unshifted in the same pass.
    """
    lead = keys.shape[:-2]
    T = keys.shape[-2]
    d_k = keys.shape[-1]
    d_v = values.shape[-1]
    C = max(1, min(int(chunk_size), T))
    n_chunks = (T + C - 1) // C
    pad = n_chunks * C - T

    K = _pad_seq_right(keys, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_k)
    V = _pad_seq_right(values, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_v)
    Q = _pad_seq_right(queries, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_k)
    A = _pad_seq_right(alpha, pad, 1.0, seq_dim=-1).reshape(*lead, n_chunks, C)
    Qu = (
        _pad_seq_right(return_unshifted_queries, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_k)
        if return_unshifted_queries is not None
        else None
    )

    diag = -1 if shifted else 0
    causal_mask = torch.tril(torch.ones((C, C), device=keys.device, dtype=torch.bool), diagonal=diag)
    causal_unshifted = torch.tril(torch.ones((C, C), device=keys.device, dtype=torch.bool), diagonal=0)

    S = torch.zeros((*lead, d_k, d_v), device=keys.device, dtype=keys.dtype)
    outs = []
    outs_u = []
    for c in range(n_chunks):
        Kc = K[..., c, :, :]
        Vc = V[..., c, :, :]
        Qc = Q[..., c, :, :]
        Ac = A[..., c, :]
        gamma, gamma_ratio, gamma_end = _safe_chunk_decays(Ac)

        # Intra-chunk scores
        scores = torch.matmul(Qc, Kc.transpose(-1, -2)) * gamma_ratio
        scores = torch.where(causal_mask, scores, torch.zeros_like(scores))
        inter = gamma.unsqueeze(-1) * torch.matmul(Qc, S)
        Oc = inter + torch.matmul(scores, Vc)
        outs.append(Oc)

        if Qu is not None:
            Quc = Qu[..., c, :, :]
            su = torch.matmul(Quc, Kc.transpose(-1, -2)) * gamma_ratio
            su = torch.where(causal_unshifted, su, torch.zeros_like(su))
            inter_u = gamma.unsqueeze(-1) * torch.matmul(Quc, S)
            outs_u.append(inter_u + torch.matmul(su, Vc))

        # Advance chunk boundary state: S_{c+1} = gamma_C * S_c + K^T (gamma_end * V)
        g_end_scalar = gamma[..., -1].unsqueeze(-1).unsqueeze(-1)
        S = g_end_scalar * S + torch.matmul(Kc.transpose(-1, -2), gamma_end.unsqueeze(-1) * Vc)

    out = torch.cat(outs, dim=-2)[..., :T, :]
    ret: list[torch.Tensor] = [out]
    if Qu is not None:
        ret.append(torch.cat(outs_u, dim=-2)[..., :T, :])
    if return_state:
        ret.append(S.transpose(-1, -2))  # return (..., d_v, d_k) matching Delta W convention
    return tuple(ret)


def _chunk_delta_rule_readout(
    phi_k: torch.Tensor,
    tilde_v: torch.Tensor,
    alpha: torch.Tensor,
    eta: torch.Tensor,
    W0_out: torch.Tensor,
    *,
    chunk_size: int = 64,
    phi_q: torch.Tensor | None = None,
    compute_grad: bool = True,
    return_state: bool = False,
) -> dict[str, torch.Tensor]:
    """Exact chunkwise Gated Delta Rule readout + DeltaRuleGrad (Appendix C.3-C.4, Eq. 19-23).

    State ``S_t = Delta W_t^{(L)T}`` evolves as:
      ``S_t = alpha_t S_{t-1} + phi_k,t u_t^T``,
      ``u_t = eta_t (tilde_v_t - alpha_t S_{t-1}^T phi_k,t) = eta_t r_t``.

    To avoid dividing ``e_t`` by tiny or zero ``eta_t`` (e.g. padding / skipped tokens),
    we solve the equivalent unit-lower-triangular system directly for ``R_v = U_v / eta``:
      ``(I + tril((Phi Phi^T) * Gamma_/ * eta_col, -1)) R_v = tilde_V - Gamma Phi S_c``
    so ``g_t = e_t / eta_t = -(bar{S}_{t-1} + W0_out^T) r_t`` is exact and finite for all ``eta_t >= 0``!
    """
    lead = phi_k.shape[:-2]
    T = phi_k.shape[-2]
    d_h = phi_k.shape[-1]
    d_v = tilde_v.shape[-1]
    C = max(1, min(int(chunk_size), T))
    n_chunks = (T + C - 1) // C
    pad = n_chunks * C - T

    Pk = _pad_seq_right(phi_k, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_h)
    Tv = _pad_seq_right(tilde_v, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_v)
    A = _pad_seq_right(alpha, pad, 1.0, seq_dim=-1).reshape(*lead, n_chunks, C)
    Et = _pad_seq_right(eta, pad, 0.0, seq_dim=-1).reshape(*lead, n_chunks, C)
    Pq = (
        _pad_seq_right(phi_q, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_h)
        if phi_q is not None
        else None
    )

    strict_tril = torch.tril(torch.ones((C, C), device=phi_k.device, dtype=torch.bool), diagonal=-1)
    causal_tril = torch.tril(torch.ones((C, C), device=phi_k.device, dtype=torch.bool), diagonal=0)
    eye = torch.eye(C, device=phi_k.device, dtype=phi_k.dtype)

    # W0_out shape: (..., d_v, d_h)
    S = torch.zeros((*lead, d_h, d_v), device=phi_k.device, dtype=phi_k.dtype)
    grads_g: list[torch.Tensor] = []
    outs_fast: list[torch.Tensor] = []
    for c in range(n_chunks):
        Pkc = Pk[..., c, :, :]
        Tvc = Tv[..., c, :, :]
        Ac = A[..., c, :]
        Etc = Et[..., c, :]
        gamma, gamma_ratio, gamma_end = _safe_chunk_decays(Ac)

        gram = torch.matmul(Pkc, Pkc.transpose(-1, -2)) * gamma_ratio
        # Multiply column j by eta_j (since u_j = eta_j * r_j).
        A_sys = gram * Etc.unsqueeze(-2)
        A_sys = eye + torch.where(strict_tril, A_sys, torch.zeros_like(A_sys))

        rhs = Tvc - gamma.unsqueeze(-1) * torch.matmul(Pkc, S)
        # Solve unit-lower-triangular system: R_v = residual (v - bar{S}^T phi_k)
        R_v = torch.linalg.solve_triangular(A_sys, rhs, upper=False, unitriangular=True)
        U_v = Etc.unsqueeze(-1) * R_v

        if compute_grad:
            # g_t = e_t / eta_t = -(gamma_t S_c + W0_out^T) r_t - sum_{j<t} gamma_{t,j} (r_t^T u_j) phi_j
            term_inter = torch.matmul(R_v, S.transpose(-1, -2)) * gamma.unsqueeze(-1)
            term_w0 = torch.matmul(R_v, W0_out)
            ru = torch.matmul(R_v, U_v.transpose(-1, -2)) * gamma_ratio
            ru = torch.where(strict_tril, ru, torch.zeros_like(ru))
            term_intra = torch.matmul(ru, Pkc)
            grads_g.append(-(term_inter + term_w0 + term_intra))

        if Pq is not None:
            Pqc = Pq[..., c, :, :]
            o_inter = gamma.unsqueeze(-1) * torch.matmul(Pqc, S)
            sc_q = torch.matmul(Pqc, Pkc.transpose(-1, -2)) * gamma_ratio
            sc_q = torch.where(causal_tril, sc_q, torch.zeros_like(sc_q))
            outs_fast.append(o_inter + torch.matmul(sc_q, U_v))

        g_end_scalar = gamma[..., -1].unsqueeze(-1).unsqueeze(-1)
        S = g_end_scalar * S + torch.matmul(Pkc.transpose(-1, -2), gamma_end.unsqueeze(-1) * U_v)

    res: dict[str, torch.Tensor] = {}
    if compute_grad:
        res["g"] = torch.cat(grads_g, dim=-2)[..., :T, :]
    if Pq is not None:
        res["o_fast"] = torch.cat(outs_fast, dim=-2)[..., :T, :]
    if return_state:
        res["state"] = S.transpose(-1, -2)  # (..., d_v, d_h) matching Delta W^{(L)}
    return res


def _chunk_hidden_delta_rule(
    h_prev: torch.Tensor,
    dz: torch.Tensor,
    r_prev: torch.Tensor,
    alpha: torch.Tensor,
    eta: torch.Tensor,
    *,
    chunk_size: int = 64,
    q_prev: torch.Tensor | None = None,
    return_state: bool = False,
) -> dict[str, torch.Tensor]:
    """Exact chunkwise hidden-layer gated delta rule (Appendix C.2, Eq. 16-17).

    With unit key ``k_hat_t = h_prev_t / max(||h_prev_t||, eps)`` and write rate ``beta_t = eta_t``:
      ``Delta W_t = alpha_t Delta W_{t-1} + beta_t (y_t - r_t) k_hat_t^T``
      ``r_t = alpha_t Delta W_{t-1} k_hat_t``
      ``y_t = r_prev_t - ||h_prev_t|| * dz_t``
    At the fixed point ``r_prev_t == r_t``, the stale-write correction vanishes identically and
    the update reduces to ``Delta W_t = alpha_t Delta W_{t-1} - eta_t dz_t h_prev_t^T``.
    """
    lead = h_prev.shape[:-2]
    T = h_prev.shape[-2]
    d_in = h_prev.shape[-1]
    d_out = dz.shape[-1]
    C = max(1, min(int(chunk_size), T))
    n_chunks = (T + C - 1) // C
    pad = n_chunks * C - T

    h_norm = torch.sqrt(h_prev.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
    is_zero_h = h_norm <= 1e-6
    k_hat = torch.where(is_zero_h, torch.zeros_like(h_prev), h_prev / torch.clamp(h_norm, min=1e-6))
    y_tgt = r_prev - h_norm * dz
    # Note: zero h_prev implies zero write even if eta > 0
    beta = torch.where(is_zero_h.squeeze(-1), torch.zeros_like(eta), eta)

    Kh = _pad_seq_right(k_hat, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_in)
    Yt = _pad_seq_right(y_tgt, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_out)
    A = _pad_seq_right(alpha, pad, 1.0, seq_dim=-1).reshape(*lead, n_chunks, C)
    Bt = _pad_seq_right(beta, pad, 0.0, seq_dim=-1).reshape(*lead, n_chunks, C)
    Qh = (
        _pad_seq_right(q_prev, pad, 0.0, seq_dim=-2).reshape(*lead, n_chunks, C, d_in)
        if q_prev is not None
        else None
    )

    strict_tril = torch.tril(torch.ones((C, C), device=h_prev.device, dtype=torch.bool), diagonal=-1)
    causal_tril = torch.tril(torch.ones((C, C), device=h_prev.device, dtype=torch.bool), diagonal=0)
    eye = torch.eye(C, device=h_prev.device, dtype=h_prev.dtype)

    # S = Delta W^T of shape (..., d_in, d_out)
    S = torch.zeros((*lead, d_in, d_out), device=h_prev.device, dtype=h_prev.dtype)
    r_list: list[torch.Tensor] = []
    w_list: list[torch.Tensor] = []
    q_list: list[torch.Tensor] = []
    for c in range(n_chunks):
        Khc = Kh[..., c, :, :]
        Ytc = Yt[..., c, :, :]
        Ac = A[..., c, :]
        Btc = Bt[..., c, :]
        gamma, gamma_ratio, gamma_end = _safe_chunk_decays(Ac)

        gram = torch.matmul(Khc, Khc.transpose(-1, -2)) * gamma_ratio
        A_sys = eye + torch.where(strict_tril, gram * Btc.unsqueeze(-2), torch.zeros_like(gram))
        r_inter = gamma.unsqueeze(-1) * torch.matmul(Khc, S)
        # Delta = y_t - r_t
        delta_yr = torch.linalg.solve_triangular(A_sys, Ytc - r_inter, upper=False, unitriangular=True)
        W_val = Btc.unsqueeze(-1) * delta_yr  # beta_t * (y_t - r_t)
        r_c = Ytc - delta_yr

        r_list.append(r_c)
        w_list.append(W_val)

        if Qh is not None:
            Qhc = Qh[..., c, :, :]
            o_inter = gamma.unsqueeze(-1) * torch.matmul(Qhc, S)
            sc_q = torch.matmul(Qhc, Khc.transpose(-1, -2)) * gamma_ratio
            sc_q = torch.where(causal_tril, sc_q, torch.zeros_like(sc_q))
            q_list.append(o_inter + torch.matmul(sc_q, W_val))

        g_end_scalar = gamma[..., -1].unsqueeze(-1).unsqueeze(-1)
        S = g_end_scalar * S + torch.matmul(Khc.transpose(-1, -2), gamma_end.unsqueeze(-1) * W_val)

    r_out = torch.cat(r_list, dim=-2)[..., :T, :]
    w_out = torch.cat(w_list, dim=-2)[..., :T, :]
    res = {
        "r": r_out,
        "fast_k": h_norm * r_out,
        "w_val": w_out,
        "k_hat": k_hat,
    }
    if Qh is not None:
        res["fast_q"] = torch.cat(q_list, dim=-2)[..., :T, :]
    if return_state:
        res["state"] = S.transpose(-1, -2)  # (..., d_out, d_in)
    return res


# ---------------------------------------------------------------------------
# 1. ParaTTTMemoryCore (exact Algorithm 1 + sequential reference + O(1) decode)
# ---------------------------------------------------------------------------


class ParaTTTMemoryCore(nn.Module):
    """Deep ``L``-layer nonlinear fast-weight memory with exact sequential and ParaTTT parallel passes.

    Supports arbitrary leading batch dimensions ``(..., T, d)`` (e.g. ``(B, H, T, d)`` or ``(B, T, d)``).
    When ``n_heads`` is provided, ``W0`` and biases are per-head parameters of shape ``(H, d_out, d_in)``.
    When ``n_heads=None``, ``W0`` and biases are shared across the leading batch dims ``(d_out, d_in)``.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int | None = None,
        d_out: int | None = None,
        *,
        n_layers: int = 2,
        n_heads: int | None = None,
        activation: str = "silu",
        proj_mode: str = "hard",
        chunk_size: int = 64,
        centered: bool = True,
        hidden_delta_rule: bool = True,
        damping: float = 0.8,
        use_fast_gain: bool = False,
        init_std: float = 0.02,
    ):
        super().__init__()
        if n_layers < 2:
            raise ValueError(f"ParaTTTMemoryCore requires n_layers >= 2, got {n_layers}")
        if activation not in ("silu", "gelu"):
            raise ValueError(f"Unsupported activation {activation!r}")
        if proj_mode not in ("hard", "soft", "none"):
            raise ValueError(f"Unsupported proj_mode {proj_mode!r}")

        self.d_in = int(d_in)
        self.d_hidden = int(d_in if d_hidden is None else d_hidden)
        self.d_out = int(d_in if d_out is None else d_out)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads) if n_heads is not None else None
        self.activation = activation
        self.proj_mode = proj_mode
        self.chunk_size = int(chunk_size)
        self.centered = bool(centered)
        self.hidden_delta_rule = bool(hidden_delta_rule)
        self.damping = float(damping)
        self.use_fast_gain = bool(use_fast_gain)

        dims = [self.d_in] + [self.d_hidden] * (self.n_layers - 1) + [self.d_out]
        self.dims = tuple(dims)
        self.w0_list = nn.ParameterList()
        self.b_list = nn.ParameterList()
        for l_idx in range(self.n_layers):
            d_i, d_o = dims[l_idx], dims[l_idx + 1]
            shape_w = (self.n_heads, d_o, d_i) if self.n_heads is not None else (d_o, d_i)
            w = torch.empty(shape_w)
            if l_idx == self.n_layers - 1 and self.centered:
                # Paper Appendix D: initialize slow readout W0^{(L)} to zero before training.
                nn.init.zeros_(w)
            else:
                nn.init.normal_(w, mean=0.0, std=init_std if init_std > 0 else 1.0 / math.sqrt(d_i))
            self.w0_list.append(nn.Parameter(w))
            if l_idx < self.n_layers - 1:
                shape_b = (self.n_heads, d_o) if self.n_heads is not None else (d_o,)
                self.b_list.append(nn.Parameter(torch.zeros(shape_b)))

        if self.use_fast_gain:
            g_shape = (self.n_layers - 1, self.n_heads) if self.n_heads is not None else (self.n_layers - 1,)
            self.log_gain = nn.Parameter(torch.zeros(g_shape))
        else:
            self.register_parameter("log_gain", None)

    def _compute_dtype(self, x: torch.Tensor) -> torch.dtype:
        return torch.float64 if x.dtype == torch.float64 else torch.float32

    def _layer_params(
        self, l_idx: int, target_lead: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Broadcast ``W0^{(l)}``, ``b^{(l)}``, and fast gain ``g_fast^{(l)}`` to match ``target_lead``."""
        w0 = self.w0_list[l_idx].to(device=device, dtype=dtype)
        b = self.b_list[l_idx].to(device=device, dtype=dtype) if l_idx < self.n_layers - 1 else None
        if self.n_heads is not None:
            # Expect target_lead ending with n_heads: e.g. (B, H)
            extra = len(target_lead) - 1
            for _ in range(extra):
                w0 = w0.unsqueeze(0)
                if b is not None:
                    b = b.unsqueeze(0)
            if self.log_gain is not None and l_idx < self.n_layers - 1:
                gf = torch.exp(self.log_gain[l_idx].to(device=device, dtype=dtype))
                for _ in range(extra):
                    gf = gf.unsqueeze(0)
                gf = gf.unsqueeze(-1)  # broadcast against vector dim
            else:
                gf = torch.ones((*target_lead, 1), device=device, dtype=dtype)
        else:
            for _ in range(len(target_lead)):
                w0 = w0.unsqueeze(0)
                if b is not None:
                    b = b.unsqueeze(0)
            if self.log_gain is not None and l_idx < self.n_layers - 1:
                gf = torch.exp(self.log_gain[l_idx].to(device=device, dtype=dtype)).view(*([1] * len(target_lead)), 1)
            else:
                gf = torch.ones((*target_lead, 1), device=device, dtype=dtype)
        return w0, b, gf

    def _slow_mlp_features(
        self, x: torch.Tensor, lead: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Compute features ``phi_0`` under slow weights ``W0`` (``Delta W = 0``)."""
        h = x
        for l_idx in range(self.n_layers - 1):
            w0, b, _ = self._layer_params(l_idx, lead, dtype, x.device)
            z = torch.matmul(h, w0.transpose(-1, -2)) + b.unsqueeze(-2)
            h, _ = _act_and_deriv(z, self.activation)
            if l_idx == self.n_layers - 2:
                h = _feature_clip(h, self.proj_mode)
        return h

    def _normalize_eta(self, eta: torch.Tensor, lead: tuple[int, ...], T: int) -> torch.Tensor:
        """Accept eta as ``(..., T, L)`` and validate shape."""
        if eta.shape != (*lead, T, self.n_layers):
            raise ValueError(f"Expected eta shape {(*lead, T, self.n_layers)}, got {tuple(eta.shape)}")
        return eta

    def init_state(
        self,
        batch_shape: tuple[int, ...],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> list[torch.Tensor]:
        """Initialize fast-weight state ``Delta W_0^{(l)} = 0`` for all layers ``l = 0..L-1``."""
        states = []
        for l_idx in range(self.n_layers):
            d_i, d_o = self.dims[l_idx], self.dims[l_idx + 1]
            states.append(torch.zeros((*batch_shape, d_o, d_i), device=device, dtype=dtype))
        return states

    def step_decode(
        self,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        q_t: torch.Tensor,
        alpha_t: torch.Tensor,
        eta_t: torch.Tensor,
        state: list[torch.Tensor],
        *,
        centered: bool | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Single exact token update (Eq. 2) for ``O(1)`` streaming decode.

        Args:
          k_t: ``(..., d_in)``
          v_t: ``(..., d_out)``
          q_t: ``(..., d_in)``
          alpha_t: ``(...)`` decay gate in ``[0, 1]``
          eta_t: ``(..., L)`` per-layer step sizes in ``[0, 1]``
          state: list of ``L`` tensors ``(..., d_out_l, d_in_l)``

        Returns:
          ``(o_t, new_state, dz_hidden_list)``
        """
        use_centered = self.centered if centered is None else bool(centered)
        orig_dtype = q_t.dtype
        cdtype = self._compute_dtype(k_t)
        lead = k_t.shape[:-1]

        with torch.autocast(device_type=k_t.device.type, enabled=False):
            k = k_t.to(cdtype)
            v = v_t.to(cdtype)
            q = q_t.to(cdtype)
            a = alpha_t.to(cdtype)
            et = eta_t.to(cdtype)

            # 1. Decay
            dw_bar = [a.unsqueeze(-1).unsqueeze(-1) * s.to(cdtype) for s in state]

            # 2. Forward key pass under decayed weights bar{W}_{t-1}
            hs: list[torch.Tensor] = [k]
            act_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            h = k
            for l_idx in range(self.n_layers - 1):
                w0, b, gf = self._layer_params(l_idx, lead, cdtype, k.device)
                z_slow = torch.matmul(w0, h.unsqueeze(-1)).squeeze(-1) + b
                z_fast = torch.matmul(dw_bar[l_idx], h.unsqueeze(-1)).squeeze(-1)
                z = z_slow + gf * z_fast
                u, dsig = _act_and_deriv(z, self.activation)
                if l_idx == self.n_layers - 2:
                    phi = _feature_clip(u, self.proj_mode)
                    act_list.append((u, phi, dsig))
                    h = phi
                else:
                    act_list.append((u, u, dsig))
                    h = u
                hs.append(h)

            phi_k = hs[-1]
            w0_out, _, _ = self._layer_params(self.n_layers - 1, lead, cdtype, k.device)
            if use_centered:
                phi0_k = self._slow_mlp_features(k.unsqueeze(-2), lead, cdtype).squeeze(-2)
                tilde_v = v - torch.matmul(w0_out, (phi_k - phi0_k).unsqueeze(-1)).squeeze(-1)
            else:
                phi0_k = None
                tilde_v = v - torch.matmul(w0_out, phi_k.unsqueeze(-1)).squeeze(-1)

            pred_fast = torch.matmul(dw_bar[-1], phi_k.unsqueeze(-1)).squeeze(-1)
            err = pred_fast - tilde_v  # delta z^{(L)}_t

            # 3. Backward pass through memory MLP at decayed weights
            w_out_bar = w0_out + dw_bar[-1]
            g = torch.matmul(w_out_bar.transpose(-1, -2), err.unsqueeze(-1)).squeeze(-1)
            dz_hidden: list[torch.Tensor] = [torch.empty(0)] * (self.n_layers - 1)
            for l_idx in range(self.n_layers - 2, -1, -1):
                u, phi, dsig = act_list[l_idx]
                if l_idx == self.n_layers - 2:
                    g_pre = _feature_clip_vjp(u, phi, g, self.proj_mode)
                else:
                    g_pre = g
                dz_l = dsig * g_pre
                dz_hidden[l_idx] = dz_l
                if l_idx > 0:
                    w0_l, _, gf_l = self._layer_params(l_idx, lead, cdtype, k.device)
                    w_bar_l = w0_l + gf_l.unsqueeze(-1) * dw_bar[l_idx]
                    g = torch.matmul(w_bar_l.transpose(-1, -2), dz_l.unsqueeze(-1)).squeeze(-1)

            # 4. Exact online GD step on fast weights
            new_state: list[torch.Tensor] = []
            for l_idx in range(self.n_layers - 1):
                _, _, gf_l = self._layer_params(l_idx, lead, cdtype, k.device)
                eta_l = et[..., l_idx].unsqueeze(-1).unsqueeze(-1)
                upd = eta_l * (gf_l * dz_hidden[l_idx]).unsqueeze(-1) * hs[l_idx].unsqueeze(-2)
                new_state.append(dw_bar[l_idx] - upd)
            eta_L = et[..., self.n_layers - 1].unsqueeze(-1).unsqueeze(-1)
            new_state.append(dw_bar[-1] - eta_L * err.unsqueeze(-1) * phi_k.unsqueeze(-2))

            # 5. Query output under updated weights W_t
            hq = q
            for l_idx in range(self.n_layers - 1):
                w0_l, b_l, gf_l = self._layer_params(l_idx, lead, cdtype, q.device)
                z_q = (
                    torch.matmul(w0_l, hq.unsqueeze(-1)).squeeze(-1)
                    + b_l
                    + gf_l * torch.matmul(new_state[l_idx], hq.unsqueeze(-1)).squeeze(-1)
                )
                hq, _ = _act_and_deriv(z_q, self.activation)
                if l_idx == self.n_layers - 2:
                    hq = _feature_clip(hq, self.proj_mode)
            if use_centered:
                phi0_q = self._slow_mlp_features(q.unsqueeze(-2), lead, cdtype).squeeze(-2)
                o_t = (
                    torch.matmul(new_state[-1], hq.unsqueeze(-1)).squeeze(-1)
                    + torch.matmul(w0_out, (hq - phi0_q).unsqueeze(-1)).squeeze(-1)
                )
            else:
                o_t = torch.matmul(w0_out + new_state[-1], hq.unsqueeze(-1)).squeeze(-1)

        return o_t.to(orig_dtype), new_state, dz_hidden

    def forward_sequential_exact(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        eta: torch.Tensor,
        *,
        centered: bool | None = None,
        return_aux: bool = False,
        initial_state: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]] | tuple[torch.Tensor, list[torch.Tensor], dict[str, Any]]:
        """Ground-truth token-by-token online GD recurrence (Eq. 2)."""
        orig_dtype = q.dtype
        cdtype = self._compute_dtype(k)
        lead = k.shape[:-2]
        T = k.shape[-2]
        self._normalize_eta(eta, lead, T)

        with torch.autocast(device_type=k.device.type, enabled=False):
            state = (
                [s.to(device=k.device, dtype=cdtype) for s in initial_state]
                if initial_state is not None
                else self.init_state(lead, device=k.device, dtype=cdtype)
            )
            outs: list[torch.Tensor] = []
            dz_traj: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers - 1)]
            kf = k.to(cdtype)
            vf = v.to(cdtype)
            qf = q.to(cdtype)
            af = alpha.to(cdtype)
            ef = eta.to(cdtype)
            for t in range(T):
                o_t, state, dz_h = self.step_decode(
                    kf[..., t, :],
                    vf[..., t, :],
                    qf[..., t, :],
                    af[..., t],
                    ef[..., t, :],
                    state,
                    centered=centered,
                )
                outs.append(o_t)
                if return_aux:
                    for l_idx in range(self.n_layers - 1):
                        dz_traj[l_idx].append(dz_h[l_idx])

            out = torch.stack(outs, dim=-2)
        out = out.to(orig_dtype)
        if return_aux:
            aux = {"D": [torch.stack(dz_l, dim=-2) for dz_l in dz_traj]}
            return out, state, aux
        return out, state

    def forward_parattt(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        eta: torch.Tensor,
        *,
        n_iters: int = 2,
        damping: float | None = None,
        hidden_delta_rule: bool | None = None,
        centered: bool | None = None,
        chunk_size: int | None = None,
        return_state: bool = False,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None] | tuple[torch.Tensor, list[torch.Tensor] | None, dict[str, Any]]:
        """Exact ParaTTT parallel iterative refinement (Algorithm 1 & Appendix C.1-C.5).

        Fully differentiable for end-to-end training through all ``n_iters`` iterations.
        """
        orig_dtype = q.dtype
        cdtype = self._compute_dtype(k)
        lead = k.shape[:-2]
        T = k.shape[-2]
        if T == 0:
            empty_out = torch.zeros((*lead, 0, self.d_out), device=q.device, dtype=orig_dtype)
            empty_state = self.init_state(lead, device=q.device, dtype=cdtype) if return_state else None
            if return_aux:
                return empty_out, empty_state, {"D": [torch.zeros((*lead, 0, self.dims[l + 1]), device=q.device, dtype=cdtype) for l in range(self.n_layers - 1)]}
            return empty_out, empty_state

        self._normalize_eta(eta, lead, T)
        lam = self.damping if damping is None else float(damping)
        use_hdr = self.hidden_delta_rule if hidden_delta_rule is None else bool(hidden_delta_rule)
        use_centered = self.centered if centered is None else bool(centered)
        cs = max(1, int(self.chunk_size if chunk_size is None else chunk_size))
        n_it = max(0, int(n_iters))

        with torch.autocast(device_type=k.device.type, enabled=False):
            kf = k.to(cdtype)
            vf = v.to(cdtype)
            qf = q.to(cdtype)
            af = alpha.to(cdtype)
            ef = eta.to(cdtype)

            w0_out, _, _ = self._layer_params(self.n_layers - 1, lead, cdtype, kf.device)
            # Slow features of keys (free for centered readout, also equals iteration 0 when D=0).
            phi0_k = self._slow_mlp_features(kf, lead, cdtype) if use_centered else None

            # Initial pseudo-label estimate D = 0 for every hidden layer l = 0..L-2
            D: list[torch.Tensor] = [
                torch.zeros((*lead, T, self.dims[l_idx + 1]), device=kf.device, dtype=cdtype)
                for l_idx in range(self.n_layers - 1)
            ]
            # Previous iteration's shifted read r_prev for hidden delta rule (Appendix C.2)
            r_prev: list[torch.Tensor] = [
                torch.zeros((*lead, T, self.dims[l_idx + 1]), device=kf.device, dtype=cdtype)
                for l_idx in range(self.n_layers - 1)
            ]

            # Track whether D is known to be identically zero (skips first forward scan per Section 3.2)
            is_d_zero = True

            for _ in range(n_it):
                # --- Step 1: parallel forward pass (shifted reads) ---
                hs: list[torch.Tensor] = [kf]
                act_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                scan_cache: list[tuple[torch.Tensor, torch.Tensor]] = []  # (k_scan, v_scan) for Step 3
                h = kf
                for l_idx in range(self.n_layers - 1):
                    w0_l, b_l, gf_l = self._layer_params(l_idx, lead, cdtype, kf.device)
                    z_slow = torch.matmul(h, w0_l.transpose(-1, -2)) + b_l.unsqueeze(-2)
                    gf_seq = gf_l.unsqueeze(-2)
                    if is_d_zero:
                        fast_k = torch.zeros_like(z_slow)
                        k_scan = torch.zeros_like(h)
                        v_scan = torch.zeros_like(z_slow)
                        if use_hdr:
                            r_prev[l_idx] = torch.zeros_like(z_slow)
                    elif use_hdr:
                        hdr = _chunk_hidden_delta_rule(
                            h,
                            gf_seq * D[l_idx],
                            r_prev[l_idx],
                            af,
                            ef[..., l_idx],
                            chunk_size=cs,
                        )
                        fast_k = hdr["fast_k"]
                        r_prev[l_idx] = hdr["r"]
                        k_scan = hdr["k_hat"]
                        v_scan = hdr["w_val"]
                    else:
                        v_scan = -(ef[..., l_idx].unsqueeze(-1) * gf_seq * D[l_idx])
                        k_scan = h
                        (fast_k,) = _chunk_gla_scan(k_scan, v_scan, h, af, chunk_size=cs, shifted=True)

                    z = z_slow + gf_seq * fast_k
                    u, dsig = _act_and_deriv(z, self.activation)
                    if l_idx == self.n_layers - 2:
                        phi = _feature_clip(u, self.proj_mode)
                        act_cache.append((u, phi, dsig))
                        h = phi
                    else:
                        act_cache.append((u, u, dsig))
                        h = u
                    hs.append(h)
                    scan_cache.append((k_scan, v_scan))

                # --- Step 2: exact readout trajectory and feature gradient (DeltaRuleGrad) ---
                phi_k = hs[-1]
                if use_centered:
                    assert phi0_k is not None
                    tilde_v = vf - torch.matmul(phi_k - phi0_k, w0_out.transpose(-1, -2))
                else:
                    tilde_v = vf - torch.matmul(phi_k, w0_out.transpose(-1, -2))

                ro = _chunk_delta_rule_readout(
                    phi_k,
                    tilde_v,
                    af,
                    ef[..., self.n_layers - 1],
                    w0_out,
                    chunk_size=cs,
                    phi_q=None,
                    compute_grad=True,
                    return_state=False,
                )
                g = ro["g"]  # exact e_t / eta_t^{(L)} with zero division by eta_t

                # --- Step 3: parallel backward pass (shifted transposed scan) ---
                D_hat: list[torch.Tensor] = [torch.empty(0)] * (self.n_layers - 1)
                for l_idx in range(self.n_layers - 2, -1, -1):
                    u, phi, dsig = act_cache[l_idx]
                    if l_idx == self.n_layers - 2:
                        g_pre = _feature_clip_vjp(u, phi, g, self.proj_mode)
                    else:
                        g_pre = g
                    dz_hat = dsig * g_pre
                    D_hat[l_idx] = dz_hat
                    if l_idx > 0:
                        w0_l, _, gf_l = self._layer_params(l_idx, lead, cdtype, kf.device)
                        gf_seq = gf_l.unsqueeze(-2)
                        g_slow = torch.matmul(dz_hat, w0_l)
                        if is_d_zero:
                            g = g_slow
                        else:
                            k_scan, v_scan = scan_cache[l_idx]
                            # Delta W_{t-1}^T dz_hat: swap keys and values in shifted GLA scan (Eq. 6)
                            (g_fast,) = _chunk_gla_scan(v_scan, k_scan, dz_hat, af, chunk_size=cs, shifted=True)
                            g = g_slow + gf_seq * g_fast

                # Damped Picard update (Eq. 7)
                D = [D[l_idx] + lam * (D_hat[l_idx] - D[l_idx]) for l_idx in range(self.n_layers - 1)]
                is_d_zero = False

            # --- Final pass: keys shifted, queries unshifted ---
            final_states: list[torch.Tensor] = []
            hk = kf
            hq = qf
            for l_idx in range(self.n_layers - 1):
                w0_l, b_l, gf_l = self._layer_params(l_idx, lead, cdtype, kf.device)
                gf_seq = gf_l.unsqueeze(-2)
                zk_slow = torch.matmul(hk, w0_l.transpose(-1, -2)) + b_l.unsqueeze(-2)
                zq_slow = torch.matmul(hq, w0_l.transpose(-1, -2)) + b_l.unsqueeze(-2)

                if is_d_zero:
                    fk = torch.zeros_like(zk_slow)
                    fq = torch.zeros_like(zq_slow)
                    if return_state:
                        d_i, d_o = self.dims[l_idx], self.dims[l_idx + 1]
                        final_states.append(torch.zeros((*lead, d_o, d_i), device=kf.device, dtype=cdtype))
                elif use_hdr:
                    hdr_f = _chunk_hidden_delta_rule(
                        hk,
                        gf_seq * D[l_idx],
                        r_prev[l_idx],
                        af,
                        ef[..., l_idx],
                        chunk_size=cs,
                        q_prev=hq,
                        return_state=return_state,
                    )
                    fk = hdr_f["fast_k"]
                    fq = hdr_f["fast_q"]
                    if return_state:
                        final_states.append(hdr_f["state"])
                else:
                    v_scan = -(ef[..., l_idx].unsqueeze(-1) * gf_seq * D[l_idx])
                    res_gla = _chunk_gla_scan(
                        hk,
                        v_scan,
                        hk,
                        af,
                        chunk_size=cs,
                        shifted=True,
                        return_unshifted_queries=hq,
                        return_state=return_state,
                    )
                    fk = res_gla[0]
                    fq = res_gla[1]
                    if return_state:
                        final_states.append(res_gla[2])

                uk, _ = _act_and_deriv(zk_slow + gf_seq * fk, self.activation)
                uq, _ = _act_and_deriv(zq_slow + gf_seq * fq, self.activation)
                if l_idx == self.n_layers - 2:
                    hk = _feature_clip(uk, self.proj_mode)
                    hq = _feature_clip(uq, self.proj_mode)
                else:
                    hk = uk
                    hq = uq

            phi_k, phi_q = hk, hq
            if use_centered:
                assert phi0_k is not None
                phi0_q = self._slow_mlp_features(qf, lead, cdtype)
                tilde_v = vf - torch.matmul(phi_k - phi0_k, w0_out.transpose(-1, -2))
            else:
                phi0_q = None
                tilde_v = vf - torch.matmul(phi_k, w0_out.transpose(-1, -2))

            ro_final = _chunk_delta_rule_readout(
                phi_k,
                tilde_v,
                af,
                ef[..., self.n_layers - 1],
                w0_out,
                chunk_size=cs,
                phi_q=phi_q,
                compute_grad=False,
                return_state=return_state,
            )
            o_fast = ro_final["o_fast"]
            if return_state:
                final_states.append(ro_final["state"])

            if use_centered:
                assert phi0_q is not None
                out = o_fast + torch.matmul(phi_q - phi0_q, w0_out.transpose(-1, -2))
            else:
                out = o_fast + torch.matmul(phi_q, w0_out.transpose(-1, -2))

        out = out.to(orig_dtype)
        state_ret = final_states if return_state else None
        if return_aux:
            return out, state_ret, {"D": D}
        return out, state_ret

    def forward_from_state(
        self,
        q: torch.Tensor,
        state: list[torch.Tensor],
        *,
        centered: bool | None = None,
    ) -> torch.Tensor:
        """Evaluate adapted fast-weight memory ``W_0 + Delta W`` on arbitrary query tensor ``q``.

        Args:
          q: ``(..., M, d_in)`` query vectors.
          state: list of ``L`` tensors ``(..., d_out_l, d_in_l)``.

        Returns:
          ``(..., M, d_out)`` memory outputs.
        """
        use_centered = self.centered if centered is None else bool(centered)
        orig_dtype = q.dtype
        cdtype = self._compute_dtype(q)
        lead = q.shape[:-2]
        with torch.autocast(device_type=q.device.type, enabled=False):
            qf = q.to(cdtype)
            hq = qf
            for l_idx in range(self.n_layers - 1):
                w0_l, b_l, gf_l = self._layer_params(l_idx, lead, cdtype, q.device)
                st = state[l_idx].to(device=q.device, dtype=cdtype)
                z = (
                    torch.matmul(hq, w0_l.transpose(-1, -2))
                    + b_l.unsqueeze(-2)
                    + gf_l.unsqueeze(-2) * torch.matmul(hq, st.transpose(-1, -2))
                )
                hq, _ = _act_and_deriv(z, self.activation)
                if l_idx == self.n_layers - 2:
                    hq = _feature_clip(hq, self.proj_mode)
            w0_out, _, _ = self._layer_params(self.n_layers - 1, lead, cdtype, q.device)
            st_out = state[-1].to(device=q.device, dtype=cdtype)
            if use_centered:
                phi0_q = self._slow_mlp_features(qf, lead, cdtype)
                out = torch.matmul(hq, st_out.transpose(-1, -2)) + torch.matmul(hq - phi0_q, w0_out.transpose(-1, -2))
            else:
                out = torch.matmul(hq, (w0_out + st_out).transpose(-1, -2))
        return out.to(orig_dtype)


# ---------------------------------------------------------------------------
# 2. ParaTTTTasteLayer & ParaTTTTasteBlock (drop-in TasteXfmr sequence mixer)
# ---------------------------------------------------------------------------


class _CausalShortConv1d(nn.Module):
    """Strictly causal depthwise 1D convolution (left-pad only, Appendix D width=4)."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(dim, dim, kernel_size=self.kernel_size, groups=dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        y = F.silu(self.conv(xt))
        return y.transpose(1, 2)


class ParaTTTTasteLayer(nn.Module):
    """Drop-in multi-head ParaTTT sequence layer for ``TasteXfmr`` (``(B, T, D) -> (B, T, D)``).

    Pure eager PyTorch (zero Triton/Inductor/CUDA extensions). Supports:
      - Causal width-4 short conv on ``q/k/v`` (Appendix D).
      - Normalized ``k, q`` per head (default unit norm ``||k|| = ||q|| = 1`` so ``eta * ||k||^2 < 1``
        contracts cleanly at any ``d_head``; if ``norm_scale_sqrt_d=True`` scales ``eta`` by ``1/d_head``).
      - Shared Gated DeltaNet decay ``alpha_t in (0, 1]`` with optional causal ``dt_prev`` modulation.
      - Per-layer learning rates ``eta_t^{(l)} in (0, 1)`` with optional causal engagement/skip modulation.
      - Strict padding safety: when ``valid_mask[b, t] == False``, forces ``eta_t = 0`` and ``alpha_t = 1``
        so pad tokens never corrupt fast-weight states, and zeroes outputs at pad positions.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        *,
        d_hidden: int | None = None,
        n_memory_layers: int = 2,
        n_iters: int = 2,
        damping: float = 0.8,
        chunk_size: int = 64,
        activation: str = "silu",
        proj_mode: str = "hard",
        centered: bool = True,
        hidden_delta_rule: bool = True,
        use_short_conv: bool = True,
        conv_kernel_size: int = 4,
        use_fast_gain: bool = True,
        use_engagement_mod: bool = True,
        use_dt_mod: bool = True,
        norm_scale_sqrt_d: bool = False,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.d_hidden = self.d_head if d_hidden is None else int(d_hidden)
        self.n_memory_layers = int(n_memory_layers)
        self.n_iters = int(n_iters)
        self.use_short_conv = bool(use_short_conv)
        self.use_engagement_mod = bool(use_engagement_mod)
        self.use_dt_mod = bool(use_dt_mod)
        self.norm_scale_sqrt_d = bool(norm_scale_sqrt_d)

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        if self.use_short_conv:
            self.q_conv = _CausalShortConv1d(self.d_model, conv_kernel_size)
            self.k_conv = _CausalShortConv1d(self.d_model, conv_kernel_size)
            self.v_conv = _CausalShortConv1d(self.d_model, conv_kernel_size)
        else:
            self.q_conv = self.k_conv = self.v_conv = None

        # Gated DeltaNet decay parameters: alpha_t = exp(-exp(A_log) * softplus(alpha_proj(x) + dt_bias))
        self.alpha_proj = nn.Linear(self.d_model, self.n_heads, bias=False)
        self.A_log = nn.Parameter(torch.empty(self.n_heads).uniform_(math.log(1.0), math.log(4.0)))
        self.dt_bias = nn.Parameter(torch.full((self.n_heads,), -2.0))

        # Per-layer learning rates eta_t^{(l)} = sigmoid(eta_proj(x))
        self.eta_proj = nn.Linear(self.d_model, self.n_heads * self.n_memory_layers, bias=True)
        nn.init.constant_(self.eta_proj.bias, -2.0)

        # Optional causal engagement/skip modulation on eta_t (never looks into future)
        if self.use_engagement_mod:
            # Takes [completion_ratio, log1p(plays), is_skip] -> per-head per-layer logit delta
            self.eng_eta_proj = nn.Linear(3, self.n_heads * self.n_memory_layers, bias=False)
            nn.init.zeros_(self.eng_eta_proj.weight)
        else:
            self.register_parameter("eng_eta_proj", None)

        # Optional causal dt_prev modulation on alpha_t decay (longer time gap -> faster forget)
        if self.use_dt_mod:
            self.dt_alpha_proj = nn.Linear(1, self.n_heads, bias=False)
            nn.init.zeros_(self.dt_alpha_proj.weight)
        else:
            self.register_parameter("dt_alpha_proj", None)

        self.head_norm = _LearnedRMSNorm(self.d_head)
        self.memory = ParaTTTMemoryCore(
            d_in=self.d_head,
            d_hidden=self.d_hidden,
            d_out=self.d_head,
            n_layers=self.n_memory_layers,
            n_heads=self.n_heads,
            activation=activation,
            proj_mode=proj_mode,
            chunk_size=chunk_size,
            centered=centered,
            hidden_delta_rule=hidden_delta_rule,
            damping=damping,
            use_fast_gain=use_fast_gain,
        )

    def _compute_gates_and_lr(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        dt_prev: torch.Tensor | None = None,
        completion: torch.Tensor | None = None,
        plays: torch.Tensor | None = None,
        skip_flag: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        x_in = x.masked_fill(~valid_mask.unsqueeze(-1), 0.0) if valid_mask is not None else x
        # Shared decay gate alpha_t in (0, 1]
        a_logit = self.alpha_proj(x_in) + self.dt_bias.to(x.dtype)
        if self.use_dt_mod and dt_prev is not None:
            dt_clean = dt_prev.to(x.dtype)
            if valid_mask is not None:
                dt_clean = dt_clean.masked_fill(~valid_mask, 0.0)
            dt_feat = torch.log1p(torch.clamp(dt_clean, min=0.0)).unsqueeze(-1)
            a_logit = a_logit + self.dt_alpha_proj(dt_feat)
        a_scale = torch.exp(self.A_log.float().clamp(-10.0, 5.0))
        alpha_f = torch.exp(-a_scale * F.softplus(a_logit.float()))
        alpha = alpha_f.transpose(1, 2).contiguous()  # (B, H, T)

        # Per-layer learning rates eta_t^{(l)} in (0, 1)
        eta_logit = self.eta_proj(x_in)
        if self.use_engagement_mod and (completion is not None or plays is not None or skip_flag is not None):
            c_f = completion.to(x.dtype) if completion is not None else torch.ones((B, T), device=x.device, dtype=x.dtype)
            p_raw = plays.to(x.dtype) if plays is not None else torch.zeros((B, T), device=x.device, dtype=x.dtype)
            s_f = skip_flag.to(x.dtype) if skip_flag is not None else torch.zeros((B, T), device=x.device, dtype=x.dtype)
            if valid_mask is not None:
                c_f = c_f.masked_fill(~valid_mask, 0.0)
                p_raw = p_raw.masked_fill(~valid_mask, 0.0)
                s_f = s_f.masked_fill(~valid_mask, 0.0)
            p_f = torch.log1p(torch.clamp(p_raw, min=0.0))
            eng_feat = torch.stack([c_f, p_f, s_f], dim=-1)
            eta_logit = eta_logit + self.eng_eta_proj(eng_feat)
        eta = torch.sigmoid(eta_logit.float()).view(B, T, self.n_heads, self.n_memory_layers)
        eta = eta.permute(0, 2, 1, 3).contiguous()  # (B, H, T, L)
        if self.norm_scale_sqrt_d:
            # Keep eta * ||k||^2 = (eta / d_head) * d_head = eta < 1 under sqrt(d_head) key scaling.
            eta = eta / float(self.d_head)

        if valid_mask is not None:
            vm = valid_mask.unsqueeze(1)  # (B, 1, T)
            alpha = torch.where(vm, alpha, torch.ones_like(alpha))
            eta = torch.where(vm.unsqueeze(-1), eta, torch.zeros_like(eta))

        return alpha, eta

    def _project_qkv(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        x_in = x.masked_fill(~valid_mask.unsqueeze(-1), 0.0) if valid_mask is not None else x
        q = self.q_proj(x_in)
        k = self.k_proj(x_in)
        v = self.v_proj(x_in)
        if self.use_short_conv:
            assert self.q_conv is not None and self.k_conv is not None and self.v_conv is not None
            q = self.q_conv(q)
            k = self.k_conv(k)
            v = self.v_conv(v)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        if self.norm_scale_sqrt_d:
            q = _rms_norm(q)
            k = _rms_norm(k)
        else:
            q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(q.dtype)
            k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(k.dtype)
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        dt_prev: torch.Tensor | None = None,
        completion: torch.Tensor | None = None,
        plays: torch.Tensor | None = None,
        skip_flag: torch.Tensor | None = None,
        n_iters: int | None = None,
        use_sequential: bool = False,
    ) -> torch.Tensor:
        """Forward pass ``(B, T, D) -> (B, T, D)``."""
        B, T, _ = x.shape
        x_in = x.masked_fill(~valid_mask.unsqueeze(-1), 0.0) if valid_mask is not None else x
        q, k, v = self._project_qkv(x_in, valid_mask=valid_mask)
        alpha, eta = self._compute_gates_and_lr(
            x_in,
            valid_mask=valid_mask,
            dt_prev=dt_prev,
            completion=completion,
            plays=plays,
            skip_flag=skip_flag,
        )
        it = self.n_iters if n_iters is None else int(n_iters)
        if use_sequential:
            o, _ = self.memory.forward_sequential_exact(k, v, q, alpha, eta)
        else:
            o, _ = self.memory.forward_parattt(k, v, q, alpha, eta, n_iters=it)
        o = self.head_norm(o)
        o = o.transpose(1, 2).contiguous().view(B, T, self.d_model)
        out = self.o_proj(o.to(x.dtype))
        if valid_mask is not None:
            out = out.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return out


class ParaTTTTasteBlock(nn.Module):
    """Pre-RMSNorm ParaTTT mixer + SwiGLU FFN residual block matching ``TasteTransformerBlock``."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        ffn_dim: int | None = None,
        dropout: float = 0.0,
        **parattt_kwargs: Any,
    ):
        super().__init__()
        self.norm1 = _LearnedRMSNorm(d_model)
        self.mixer = ParaTTTTasteLayer(d_model, n_heads=n_heads, **parattt_kwargs)
        self.norm2 = _LearnedRMSNorm(d_model)
        hidden = int(ffn_dim) if ffn_dim is not None else int(round(d_model * 8 / 3 / 64) * 64)
        self.w_gate_up = nn.Linear(d_model, hidden * 2, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        dt_prev: torch.Tensor | None = None,
        completion: torch.Tensor | None = None,
        plays: torch.Tensor | None = None,
        skip_flag: torch.Tensor | None = None,
        n_iters: int | None = None,
        use_sequential: bool = False,
    ) -> torch.Tensor:
        x_in = x.masked_fill(~valid_mask.unsqueeze(-1), 0.0) if valid_mask is not None else x
        x_in = x_in + self.drop(
            self.mixer(
                self.norm1(x_in),
                valid_mask=valid_mask,
                dt_prev=dt_prev,
                completion=completion,
                plays=plays,
                skip_flag=skip_flag,
                n_iters=n_iters,
                use_sequential=use_sequential,
            )
        )
        gu = self.w_gate_up(self.norm2(x_in))
        g, u = gu.chunk(2, dim=-1)
        x_out = x_in + self.drop(self.w_down(F.silu(g) * u))
        if valid_mask is not None:
            x_out = x_out.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return x_out


# ---------------------------------------------------------------------------
# 3. ParaTTTTasteAdapter (zero-pretraining causal test-time user taste adapter)
# ---------------------------------------------------------------------------


@dataclass
class ParaTTTAdapterConfig:
    d_in: int
    d_hidden: int | None = None
    n_iters: int = 3
    damping: float = 0.8
    chunk_size: int = 64
    alpha_base: float = 0.96
    eta_hidden: float = 0.08
    eta_readout: float = 0.25
    context_ema: float = 0.35
    prior_strength: float = 8.0
    residual_blend: float = 0.35
    skip_eta_scale: float = 0.0
    dt_half_life: float = 0.0
    activation: str = "silu"
    proj_mode: str = "hard"
    centered: bool = True
    hidden_delta_rule: bool = True
    use_sequential: bool = False
    query_tail_k: int = 8
    query_decay: float = 0.85


class ParaTTTTasteAdapter(nn.Module):
    """Zero-pretraining strictly causal test-time user taste adapter using ParaTTT.

    For each user's audio prefix ``t < T_cut``:
      1. Enforces trailing-pad safety: ``skip_v[last_valid] = False`` and ``eta[last_valid] = 0.0``
         so no transition can read past ``T_cut``.
      2. Builds strictly causal transition pairs ``(k_t -> v_t)`` where:
           - ``k_t`` = L2-normalized blend of track ``t`` and the strictly causal running EMA taste context.
           - ``v_t`` = next track ``t + 1`` (for valid ``t + 1 < T_cut``; masked out at ``last_valid``).
      3. Runs ParaTTT's 2-layer nonlinear fast-weight memory (``W0 = I`` residual prior for layer 1,
         ``centered=True`` readout with zero ``W0^{(L)}`` or identity-anchored residual) over ``t < T_cut``.
      4. Queries the adapted deep memory from the recency-weighted recent tail of the prefix to produce
         a predicted next-track taste vector ``v_hat``, blends it smoothly with the causal prior centroid
         using ``n_trans / (n_trans + prior_strength)`` so short histories never overfit, and scores
         candidate tracks by cosine similarity!
    """

    def __init__(self, cfg: ParaTTTAdapterConfig):
        super().__init__()
        self.cfg = cfg
        d_h = cfg.d_in if cfg.d_hidden is None else int(cfg.d_hidden)
        self.memory = ParaTTTMemoryCore(
            d_in=cfg.d_in,
            d_hidden=d_h,
            d_out=cfg.d_in,
            n_layers=2,
            n_heads=None,
            activation=cfg.activation,
            proj_mode=cfg.proj_mode,
            chunk_size=cfg.chunk_size,
            centered=cfg.centered,
            hidden_delta_rule=cfg.hidden_delta_rule,
            damping=cfg.damping,
            use_fast_gain=False,
        )
        # Deterministic near-identity slow prior on hidden layer so zero-pretraining adaptation
        # preserves geometry across all audio views from token 0.
        with torch.no_grad():
            if d_h == cfg.d_in:
                self.memory.w0_list[0].copy_(torch.eye(cfg.d_in))
            else:
                nn.init.orthogonal_(self.memory.w0_list[0])
            self.memory.b_list[0].zero_()
            if cfg.centered:
                # Paper Section 3.4: nonzero W0^{(L)} provides immediate hidden-layer gradients
                # while centering keeps initial output strictly zero!
                if d_h == cfg.d_in:
                    self.memory.w0_list[1].copy_(torch.eye(cfg.d_in))
                else:
                    nn.init.orthogonal_(self.memory.w0_list[1])
            else:
                self.memory.w0_list[1].zero_()

    def _build_causal_prefix_pairs(
        self,
        prefix: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        skip_v: torch.Tensor | None = None,
        plays: torch.Tensor | None = None,
        dt_prev: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Construct strictly causal ``(k_t, v_t, alpha_t, eta_t, q_vec, prior_vec, n_trans)``."""
        single = prefix.ndim == 2
        x = prefix.unsqueeze(0) if single else prefix
        B, T, D = x.shape
        device, dtype = x.device, x.dtype

        if valid_mask is None:
            vm = torch.ones((B, T), device=device, dtype=torch.bool)
        elif single and valid_mask.ndim == 1:
            vm = valid_mask.unsqueeze(0).to(device=device, dtype=torch.bool)
        else:
            vm = valid_mask.to(device=device, dtype=torch.bool)
        if single and skip_v is not None and skip_v.ndim == 1:
            sv = skip_v.unsqueeze(0).to(device=device, dtype=torch.bool).clone()
        elif skip_v is not None:
            sv = skip_v.to(device=device, dtype=torch.bool).clone()
        else:
            sv = torch.zeros((B, T), device=device, dtype=torch.bool)

        if single and plays is not None and plays.ndim == 1:
            pl = plays.unsqueeze(0).to(device=device, dtype=dtype)
        elif plays is not None:
            pl = plays.to(device=device, dtype=dtype)
        else:
            pl = torch.ones((B, T), device=device, dtype=dtype)

        if single and dt_prev is not None and dt_prev.ndim == 1:
            dtp = dt_prev.unsqueeze(0).to(device=device, dtype=dtype)
        elif dt_prev is not None:
            dtp = dt_prev.to(device=device, dtype=dtype)
        else:
            dtp = None

        # Normalize tracks (zero vector for invalid pads)
        xn = F.normalize(x.float(), p=2, dim=-1, eps=1e-6).to(dtype)
        xn = torch.where(vm.unsqueeze(-1), xn, torch.zeros_like(xn))

        # Trailing-pad-safe last_valid index per row
        idx_pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        valid_pos = torch.where(vm, idx_pos, torch.full_like(idx_pos, -1))
        last_valid = valid_pos.max(dim=1).values  # (B,), -1 if empty row
        has_any = last_valid >= 0

        # Mandatory safety: clear skip_v at last valid position and invalid positions
        is_last = has_any.unsqueeze(1) & (idx_pos == last_valid.unsqueeze(1))
        sv = sv & vm & (~is_last)

        # Strictly causal running EMA taste context up to and including t
        beta = float(self.cfg.context_ema)
        ctx = torch.zeros_like(xn)
        if T > 0:
            cur = torch.zeros((B, D), device=device, dtype=dtype)
            has_seen = torch.zeros((B, 1), device=device, dtype=torch.bool)
            for t in range(T):
                v_t = vm[:, t : t + 1]
                x_t = xn[:, t, :]
                is_sk = sv[:, t : t + 1]
                upd = v_t & (~is_sk)
                first = upd & (~has_seen)
                cont = upd & has_seen
                cur = torch.where(first, x_t, torch.where(cont, (1.0 - beta) * cur + beta * x_t, cur))
                has_seen = has_seen | upd
                ctx[:, t, :] = torch.where(v_t, F.normalize(cur.float(), p=2, dim=-1, eps=1e-6).to(dtype), torch.zeros_like(cur))

        # k_t blends track t with causal context up to t
        k_raw = 0.5 * xn + 0.5 * ctx if beta > 0.0 else xn
        k = torch.where(vm.unsqueeze(-1), F.normalize(k_raw.float(), p=2, dim=-1, eps=1e-6).to(dtype), torch.zeros_like(k_raw))

        # v_t = next track t + 1 strictly inside prefix (last_valid has zero target and eta=0)
        v = torch.zeros_like(xn)
        trans_valid = torch.zeros((B, T), device=device, dtype=torch.bool)
        if T > 1:
            v[:, :-1, :] = xn[:, 1:, :]
            trans_valid[:, :-1] = vm[:, :-1] & vm[:, 1:] & (~sv[:, 1:])

        # Play weight & skip gating (strictly causal)
        w_play = torch.log1p(torch.clamp(pl, min=0.0))
        w_play = torch.clamp(w_play / math.log(2.0), min=0.25, max=2.0)
        eta_base_h = float(self.cfg.eta_hidden)
        eta_base_r = float(self.cfg.eta_readout)
        # Apply target-side weight only on valid interior transitions (t+1 < T_cut)
        w_tgt = torch.ones((B, T), device=device, dtype=dtype)
        if T > 1:
            w_tgt[:, :-1] = w_play[:, 1:]
        skip_gate = torch.where(sv, torch.full_like(w_tgt, float(self.cfg.skip_eta_scale)), torch.ones_like(w_tgt))
        eff_scale = torch.where(trans_valid, torch.clamp(w_tgt * skip_gate, min=0.0, max=2.0), torch.zeros_like(w_tgt))

        eta = torch.stack([eta_base_h * eff_scale, eta_base_r * eff_scale], dim=-1)  # (B, T, 2)

        # Decay gate alpha_t with optional causal dt_prev half-life modulation
        alpha = torch.full((B, T), float(self.cfg.alpha_base), device=device, dtype=dtype)
        if dtp is not None and float(self.cfg.dt_half_life) > 0.0:
            hl = float(self.cfg.dt_half_life)
            dt_decay = torch.pow(0.5, torch.clamp(dtp, min=0.0) / hl)
            alpha = torch.clamp(alpha * dt_decay, min=0.05, max=1.0)
        alpha = torch.where(trans_valid, alpha, torch.ones_like(alpha))

        # Causal prior centroid (play-weighted, excluding skipped tracks)
        w_prior = torch.where(vm & (~sv), torch.clamp(w_play, min=0.0), torch.zeros_like(w_play))
        prior_num = (xn * w_prior.unsqueeze(-1)).sum(dim=1)
        prior_vec = F.normalize(prior_num.float(), p=2, dim=-1, eps=1e-6).to(dtype)

        # Recency-weighted tail query vector (strictly causal inside prefix)
        tail_k = max(1, int(self.cfg.query_tail_k))
        q_dec = float(self.cfg.query_decay)
        dist_from_last = torch.clamp(last_valid.unsqueeze(1) - idx_pos, min=0)
        in_tail = vm & (~sv) & (dist_from_last < tail_k)
        q_w = torch.where(in_tail, (q_dec ** dist_from_last.to(dtype)) * w_play, torch.zeros_like(w_play))
        q_num = (k * q_w.unsqueeze(-1)).sum(dim=1)
        q_vec = F.normalize(q_num.float(), p=2, dim=-1, eps=1e-6).to(dtype)

        n_trans = trans_valid.to(dtype).sum(dim=1)
        return {
            "k": k,
            "v": v,
            "alpha": alpha,
            "eta": eta,
            "q_vec": q_vec,
            "prior_vec": prior_vec,
            "n_trans": n_trans,
            "valid_mask": vm,
            "trans_valid": trans_valid,
            "skip_v_safe": sv,
            "last_valid": last_valid,
        }

    def adapt_user_profile(
        self,
        prefix: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        skip_v: torch.Tensor | None = None,
        plays: torch.Tensor | None = None,
        dt_prev: torch.Tensor | None = None,
        n_iters: int | None = None,
        use_sequential: bool | None = None,
    ) -> dict[str, Any]:
        """Adapt the 2-layer fast-weight memory to a causal user prefix and return profile + state."""
        pairs = self._build_causal_prefix_pairs(
            prefix,
            valid_mask=valid_mask,
            skip_v=skip_v,
            plays=plays,
            dt_prev=dt_prev,
        )
        k, v, alpha, eta = pairs["k"], pairs["v"], pairs["alpha"], pairs["eta"]
        q_vec, prior_vec, n_trans = pairs["q_vec"], pairs["prior_vec"], pairs["n_trans"]
        use_seq = self.cfg.use_sequential if use_sequential is None else bool(use_sequential)
        it = self.cfg.n_iters if n_iters is None else int(n_iters)

        # Dummy q during scan; we evaluate final_state on q_vec explicitly for clean readout.
        if use_seq:
            _, state = self.memory.forward_sequential_exact(k, v, k, alpha, eta)
        else:
            _, state = self.memory.forward_parattt(k, v, k, alpha, eta, n_iters=it, return_state=True)
        assert state is not None

        # Predict next-track taste direction from the adapted 2-layer nonlinear fast-weight memory.
        v_pred = self.memory.forward_from_state(q_vec.unsqueeze(1), state).squeeze(1)
        v_pred_n = F.normalize(v_pred.float(), p=2, dim=-1, eps=1e-6).to(prefix.dtype)
        # Smooth shrinkage toward initial prior so short histories never overfit.
        ps = max(1e-6, float(self.cfg.prior_strength))
        adapt_gate = (n_trans / (n_trans + ps)).unsqueeze(-1) * float(self.cfg.residual_blend)
        blended = (1.0 - adapt_gate) * prior_vec + adapt_gate * v_pred_n
        user_vec = F.normalize(blended.float(), p=2, dim=-1, eps=1e-6).to(prefix.dtype)

        return {
            "user_vec": user_vec,
            "v_pred": v_pred_n,
            "prior_vec": prior_vec,
            "adapt_gate": adapt_gate.squeeze(-1),
            "n_trans": n_trans,
            "state": state,
            "skip_v_safe": pairs["skip_v_safe"],
            "last_valid": pairs["last_valid"],
        }

    def score_candidates(
        self,
        prefix: torch.Tensor,
        candidates: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        skip_v: torch.Tensor | None = None,
        plays: torch.Tensor | None = None,
        dt_prev: torch.Tensor | None = None,
        n_iters: int | None = None,
        use_sequential: bool | None = None,
        return_profile: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Score candidate tracks ``(M, D)`` or ``(B, M, D)`` using the adapted deep memory."""
        single = prefix.ndim == 2
        prof = self.adapt_user_profile(
            prefix,
            valid_mask=valid_mask,
            skip_v=skip_v,
            plays=plays,
            dt_prev=dt_prev,
            n_iters=n_iters,
            use_sequential=use_sequential,
        )
        u_vec = prof["user_vec"]  # (B, D)
        c_n = F.normalize(candidates.float(), p=2, dim=-1, eps=1e-6).to(u_vec.dtype)
        if c_n.ndim == 2:
            scores = torch.matmul(u_vec, c_n.transpose(-1, -2))  # (B, M)
        elif c_n.ndim == 3:
            scores = torch.einsum("bd,bmd->bm", u_vec, c_n)
        else:
            raise ValueError(f"Expected candidates ndim 2 or 3, got {candidates.ndim}")
        if single:
            scores = scores.squeeze(0)
        if return_profile:
            return scores, prof
        return scores
