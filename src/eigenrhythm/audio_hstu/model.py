"""`#731` V6E1 XLA-native `AudioHSTU-ColBERT` (`~35-50M` params).

Architecture highlights:
  - **Zero item-ID lookup tables** (`assert_no_item_id_tables()`): operates 100% on `EncoderV3`
    multi-aspect audio vectors (`8 x 256-d` + `4 x 256-d` arc tokens + `16-d` dynamics).
  - **Fast+Medium HSTU Transducer (`L = 256`)**: pointwise-gated SiLU attention (Zhai et al.,
    ICML 2024) with per-head `QK-Norm`, `FP32 RoPE` (`apply_rope_indexed`), continuous `log-dt`,
    `session_id` boundaries, dual-timescale exponential decay, and 4-tier graded engagement tokens
    (`skip=-2`, `one-and-done=-1`, `exploratory=+1`, `sticky=+2`). Strictly `ts[t+1]` causal!
  - **Slow Memory Bank (`<= 4,096` history -> `K_long = 16` prototypes)**: static-shape
    cross-attention compression weighted by `log1p(play_count)` and `sticky_flag`.
  - **Aspect-Routed ColBERT MaxSim + `top5_csls` + `SkipVetoHead`**: `K_u = 16..32` positive
    aspect-aware prototypes + per-user aspect gate `g_u in Delta^8` + `K_neg = 4..8` bounded
    non-positive skip/one-and-done veto prototypes + static-shape `top5_csls` hubness suppression.
  - **`0%-CF` pure-audio mode**: `pure_audio_only=True` cleanly zeros `v_taste_direct` (aspect 7)
    and renormalizes `g_u` over acoustic aspects `0..6`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.audio_hstu.config import (
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_PAD,
    ENGAGEMENT_TIER_SKIP,
    TOP4_ASPECT_INDICES,
    AudioHSTUConfig,
)
from eigenrhythm.encoder_v1.model import RMSNorm, SwiGLUConformerFFN, _build_rope_cache
from eigenrhythm.encoder_v2.backbone import apply_rope_indexed
from eigenrhythm.encoder_v3.model import mask_mix_db_from_dynamics


def _safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    norm = xf.norm(dim=dim, keepdim=True)
    finite = torch.isfinite(xf).all(dim=dim, keepdim=True)
    normed = torch.where(norm > eps, xf / norm.clamp_min(eps), torch.zeros_like(xf))
    out = torch.where(finite, normed, xf)
    return out.to(dtype=x.dtype)


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(float(y), 1e-4)))


def _should_use_pcg_ridge(device: Any) -> bool:
    """Return True on XLA/TPU or ROCm where `torch.linalg.cholesky` is missing or unstable."""
    dev_type = str(getattr(device, "type", ""))
    if dev_type in ("xla", "tpu"):
        return True
    if dev_type == "cuda" and getattr(torch.version, "hip", None) is not None:
        return True
    return False


def _pcg_spd_solve(
    A_r: torch.Tensor,
    rhs_r: torch.Tensor,
    *,
    max_iter: int = 64,
    tol_sq: float = 1e-12,
    max_rel_res_sq: float = 1e-6,
    allow_cholesky_fallback: bool = False,
    return_status: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Masked Jacobi-PCG solver for batched SPD systems `A_r @ x = rhs_r` with ZERO host sync (`.item()`).

    Fail-closed on XLA/TPU & CPU without any device-to-host sync: any system failing finiteness or
    residual tolerance `rel_res_sq <= max_rel_res_sq` is replaced on-device with a `NaN` sentinel via
    `torch.where`, and device-side `(pcg_ok_all, max_rel_res_sq)` tensors are returned when
    `return_status=True` so callers check convergence ONLY at host-logging boundaries.
    """
    del allow_cholesky_fallback  # never perform host-branching Cholesky fallback inside PCG graph
    A_f = A_r.float()
    b_f = rhs_r.float()
    diag_inv = 1.0 / torch.diagonal(A_f, dim1=-2, dim2=-1).unsqueeze(-1).clamp_min(1e-6)
    x_cg = b_f * diag_inv
    r_cg = b_f - torch.matmul(A_f, x_cg)
    z_cg = r_cg * diag_inv
    p_cg = z_cg
    rz_cg = (r_cg * z_cg).sum(dim=-2, keepdim=True)
    rhs_norm_sq = (b_f * b_f).sum(dim=-2, keepdim=True).clamp_min(1e-12)
    stop_tol_sq = float(tol_sq) * rhs_norm_sq

    for _ in range(int(max_iter)):
        r_norm_sq = (r_cg * r_cg).sum(dim=-2, keepdim=True)
        active = (r_norm_sq > stop_tol_sq) & (rz_cg > 1e-24)
        Ap_cg = torch.matmul(A_f, p_cg)
        pAp_cg = (p_cg * Ap_cg).sum(dim=-2, keepdim=True)
        step_ok = active & (pAp_cg > 1e-24) & torch.isfinite(pAp_cg)
        alpha_cg = torch.where(step_ok, rz_cg / pAp_cg.clamp_min(1e-24), torch.zeros_like(rz_cg))
        x_cg = x_cg + alpha_cg * p_cg
        r_cg = r_cg - alpha_cg * Ap_cg
        z_cg = r_cg * diag_inv
        rz_new = (r_cg * z_cg).sum(dim=-2, keepdim=True)
        beta_cg = torch.where(
            step_ok & (rz_cg > 1e-24),
            rz_new / rz_cg.clamp_min(1e-24),
            torch.zeros_like(rz_new),
        )
        p_cg = torch.where(step_ok, z_cg + beta_cg * p_cg, p_cg)
        rz_cg = torch.where(step_ok, rz_new, rz_cg)

    pcg_finite = torch.isfinite(x_cg).all(dim=-2, keepdim=True)
    final_res_sq = (r_cg * r_cg).sum(dim=-2, keepdim=True)
    rel_res_sq = final_res_sq / rhs_norm_sq
    pcg_ok = pcg_finite & torch.isfinite(rel_res_sq) & (rel_res_sq <= float(max_rel_res_sq))
    nan_sentinel = torch.full_like(x_cg, float("nan"))
    sol_checked = torch.where(pcg_ok, x_cg, nan_sentinel)
    if return_status:
        pcg_ok_all = pcg_ok.all()
        safe_rel_sq = torch.where(
            torch.isfinite(rel_res_sq),
            rel_res_sq.clamp_min(0.0),
            torch.full_like(rel_res_sq, float("inf")),
        )
        max_rel_sq = safe_rel_sq.max()
        return sol_checked, pcg_ok_all, max_rel_sq
    return sol_checked


def check_ridge_pcg_status(
    status: dict[str, torch.Tensor] | None,
    *,
    max_rel_res_sq: float = 1e-6,
) -> None:
    """Host-boundary fail-closed check for deferred device-side PCG status (call ONLY at log/eval boundaries)."""
    if not status or "pcg_ok" not in status:
        return
    if not bool(status["pcg_ok"].detach().all().item()):
        rel_sq_t = status.get("max_rel_res_sq")
        if rel_sq_t is not None and bool(torch.isfinite(rel_sq_t).all().item()):
            max_rel = float(rel_sq_t.detach().clamp_min(0.0).sqrt().item())
        else:
            max_rel = float("inf")
        raise RuntimeError(
            f"FAIL-CLOSED: Ridge PCG failed to converge "
            f"(max_rel_res={max_rel:.3e}, max_allowed={math.sqrt(float(max_rel_res_sq)):.3e})"
        )


class _SPDRidgeSolveFunction(torch.autograd.Function):
    """Implicitly differentiated SPD linear solve `A x = b` (O(1) backward memory, zero PCG unroll, zero `.item()`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        A_r: torch.Tensor,
        rhs_r: torch.Tensor,
        use_pcg: bool,
        allow_cholesky_fallback: bool,
        pcg_max_iter: int,
        pcg_max_rel_res_sq: float,
        status_sink: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        A_sym = 0.5 * (A_r.float() + A_r.float().transpose(-1, -2))
        b_f = rhs_r.float()
        if use_pcg:
            sol, fwd_ok, fwd_rel_sq = _pcg_spd_solve(
                A_sym,
                b_f,
                max_iter=int(pcg_max_iter),
                max_rel_res_sq=float(pcg_max_rel_res_sq),
                allow_cholesky_fallback=bool(allow_cholesky_fallback),
                return_status=True,
            )
            if status_sink is not None:
                status_sink["pcg_ok"] = fwd_ok.detach()
                status_sink["max_rel_res_sq"] = fwd_rel_sq.detach()
            ctx.save_for_backward(A_sym, sol)
            ctx.use_pcg = True
        else:
            L_r = torch.linalg.cholesky(A_sym)
            sol = torch.cholesky_solve(b_f, L_r)
            if status_sink is not None:
                status_sink["pcg_ok"] = torch.isfinite(sol).all().detach()
                status_sink["max_rel_res_sq"] = sol.new_zeros((), dtype=torch.float32).detach()
            ctx.save_for_backward(L_r, sol)
            ctx.use_pcg = False
        ctx.allow_cholesky_fallback = bool(allow_cholesky_fallback)
        ctx.pcg_max_iter = int(pcg_max_iter)
        ctx.pcg_max_rel_res_sq = float(pcg_max_rel_res_sq)
        ctx.status_sink = status_sink
        return sol

    @staticmethod
    def backward(ctx: Any, grad_sol: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        g_f = grad_sol.float()
        if ctx.use_pcg:
            A_sym, sol = ctx.saved_tensors
            v, bwd_ok, bwd_rel_sq = _pcg_spd_solve(
                A_sym,
                g_f,
                max_iter=ctx.pcg_max_iter,
                max_rel_res_sq=ctx.pcg_max_rel_res_sq,
                allow_cholesky_fallback=ctx.allow_cholesky_fallback,
                return_status=True,
            )
            if ctx.status_sink is not None:
                prev_ok = ctx.status_sink.get("pcg_ok")
                prev_rel = ctx.status_sink.get("max_rel_res_sq")
                ctx.status_sink["pcg_ok"] = (
                    (prev_ok & bwd_ok.detach()) if prev_ok is not None else bwd_ok.detach()
                )
                ctx.status_sink["max_rel_res_sq"] = (
                    torch.maximum(prev_rel, bwd_rel_sq.detach()) if prev_rel is not None else bwd_rel_sq.detach()
                )
        else:
            L_r, sol = ctx.saved_tensors
            v = torch.cholesky_solve(g_f, L_r)
        # P1-MATH: forward symmetrizes A_sym = 0.5 * (A_r + A_r^T), so dL/dA_r MUST be symmetrized!
        g_A_raw = torch.matmul(v, sol.transpose(-1, -2))
        grad_A = -0.5 * (g_A_raw + g_A_raw.transpose(-1, -2))
        grad_rhs = v
        return grad_A, grad_rhs, None, None, None, None, None


def solve_spd_ridge(
    A_r: torch.Tensor,
    rhs_r: torch.Tensor,
    *,
    device: Any | None = None,
    force_pcg: bool = False,
    pcg_max_iter: int = 64,
    pcg_max_rel_res_sq: float = 1e-6,
    status_out: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Solve symmetric positive-definite ridge system `A_r @ x = rhs_r` with implicit differentiation."""
    dev = A_r.device if device is None else device
    use_pcg = bool(force_pcg) or _should_use_pcg_ridge(dev)
    dev_type = str(getattr(dev, "type", ""))
    allow_fallback = (not bool(force_pcg)) and (dev_type not in ("xla", "tpu"))
    return _SPDRidgeSolveFunction.apply(
        A_r.float(),
        rhs_r.float(),
        use_pcg,
        allow_fallback,
        int(pcg_max_iter),
        float(pcg_max_rel_res_sq),
        status_out,
    )


def _mask_last_valid_position(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Zero out the final valid position `L_b - 1` per batch row (prevents unshifted `ts[t+1]` skip leakage)."""
    B, T = valid_mask.shape
    idx = torch.arange(T, device=valid_mask.device, dtype=torch.long).unsqueeze(0).expand(B, T)
    valid_pos = torch.where(valid_mask, idx, torch.full_like(idx, -1))
    last_pos = valid_pos.max(dim=-1, keepdim=True).values  # (B, 1)
    is_last = valid_mask & (idx == last_pos)
    return values.masked_fill(is_last, 0.0)


@dataclass
class TrackV3Features:
    """`EncoderV3-Chunk/AggNet` track representation for history or candidate tracks (`*lead` leading dims)."""

    aspects: torch.Tensor  # (*lead, 8, d_aspect)
    arc_tokens: torch.Tensor  # (*lead, K_s=4, d_aspect)
    dynamics_16: torch.Tensor  # (*lead, 16) with [..., 8] == mix_db

    @property
    def lead_shape(self) -> tuple[int, ...]:
        return tuple(self.aspects.shape[:-2])

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TrackV3Features:
        return TrackV3Features(
            aspects=self.aspects.to(device=device, dtype=dtype),
            arc_tokens=self.arc_tokens.to(device=device, dtype=dtype),
            dynamics_16=self.dynamics_16.to(device=device, dtype=dtype),
        )

    def with_pure_audio_only(self, taste_direct_index: int = 7) -> TrackV3Features:
        """Zero out `v_taste_direct` (aspect 7) for strict `0%-CF` pure-audio scoring."""
        mask = torch.ones((self.aspects.shape[-2], 1), device=self.aspects.device, dtype=self.aspects.dtype)
        mask[int(taste_direct_index), 0] = 0.0
        view_shape = (1,) * (self.aspects.ndim - 2) + (self.aspects.shape[-2], 1)
        return TrackV3Features(
            aspects=self.aspects * mask.view(view_shape),
            arc_tokens=self.arc_tokens,
            dynamics_16=self.dynamics_16,
        )

    def gather_leading(self, indices: torch.Tensor) -> TrackV3Features:
        """Static-shape XLA-safe `index_select` gather from a 1D catalog `(N, ...)`."""
        idx = indices.to(device=self.aspects.device)
        if idx.dtype not in (torch.int32, torch.int64):
            idx = idx.to(dtype=torch.int64)
        lead = tuple(idx.shape)
        flat_idx = idx.reshape(-1)

        def _sel(t: torch.Tensor) -> torch.Tensor:
            return torch.index_select(t, 0, flat_idx).reshape(*lead, *t.shape[1:])

        return TrackV3Features(
            aspects=_sel(self.aspects),
            arc_tokens=_sel(self.arc_tokens),
            dynamics_16=_sel(self.dynamics_16),
        )

    @classmethod
    def from_encoder_v3_outputs(cls, outputs: dict[str, torch.Tensor]) -> TrackV3Features:
        return cls(
            aspects=outputs["aspects"],
            arc_tokens=outputs["arc_tokens"],
            dynamics_16=outputs["dynamics_16"],
        )


@dataclass
class GradedEngagement:
    """Strictly causal 4-tier graded engagement & temporal context for Fast+Medium HSTU `(B, L)`.

    All signals at position `t` MUST be observable at or before `ts[t]`.
    `tier` values: `-2` (skip/hate), `-1` (one-and-done), `0` (pad/unknown), `+1` (exploratory), `+2` (sticky).
    """

    tier: torch.Tensor  # (B, L) int in {-2, -1, 0, 1, 2}
    delta_prev_sec: torch.Tensor  # (B, L) float >= 0.0 (ts[t] - ts[t-1])
    session_id: torch.Tensor  # (B, L) int >= 0 (monotone session id)
    play_count: torch.Tensor  # (B, L) float >= 0.0 (causal plays so far)
    completion_ratio: torch.Tensor  # (B, L) float in [0, 1]
    is_skip_proxy: torch.Tensor | None = None  # optional (B, L) 0/1 (last valid pos auto-masked!)

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> GradedEngagement:
        return GradedEngagement(
            tier=self.tier.to(device=device),
            delta_prev_sec=self.delta_prev_sec.to(device=device, dtype=dtype),
            session_id=self.session_id.to(device=device),
            play_count=self.play_count.to(device=device, dtype=dtype),
            completion_ratio=self.completion_ratio.to(device=device, dtype=dtype),
            is_skip_proxy=(
                self.is_skip_proxy.to(device=device, dtype=dtype)
                if self.is_skip_proxy is not None
                else None
            ),
        )


@dataclass
class SlowMemoryInput:
    """Static-shape padded long-term user history (`<= 4,096` events) for `SlowMemoryBank`."""

    aspects: torch.Tensor  # (B, L_slow, 8, d_aspect)
    play_count: torch.Tensor  # (B, L_slow) float >= 0.0
    sticky_flag: torch.Tensor  # (B, L_slow) float in {0.0, 1.0}
    valid_mask: torch.Tensor  # (B, L_slow) bool
    recency: torch.Tensor | None = None  # optional (B, L_slow) float in [0.0, 1.0] (1.0 = most recent)

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> SlowMemoryInput:
        return SlowMemoryInput(
            aspects=self.aspects.to(device=device, dtype=dtype),
            play_count=self.play_count.to(device=device, dtype=dtype),
            sticky_flag=self.sticky_flag.to(device=device, dtype=dtype),
            valid_mask=self.valid_mask.to(device=device, dtype=torch.bool),
            recency=(self.recency.to(device=device, dtype=dtype) if self.recency is not None else None),
        )


@torch.no_grad()
def compute_catalog_bg_gram(
    aspects: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute static-shape FP32 per-aspect catalog second-moment Gram `G_all = E^T E / N_valid`.

    Accepts `(N, M, Da)` or `(B, C, M, Da)` aspects with optional matching `valid_mask`.
    Returns `(G_all: (M, Da, Da), has_valid: (M,) bool)` with ZERO `.item()` / `.nonzero()` calls.
    """
    x_f = torch.nan_to_num(aspects.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if x_f.ndim == 4:
        B, C, M, Da = x_f.shape
        x_flat = x_f.reshape(B * C, M, Da)
        if valid_mask is None:
            vm_flat = torch.ones((B * C,), device=x_f.device, dtype=torch.bool)
        elif valid_mask.ndim == 2:
            vm_flat = valid_mask.detach().to(device=x_f.device, dtype=torch.bool).reshape(B * C)
        elif valid_mask.ndim == 1 and int(valid_mask.shape[0]) == C:
            vm_flat = valid_mask.detach().to(device=x_f.device, dtype=torch.bool).unsqueeze(0).expand(B, C).reshape(B * C)
        else:
            raise ValueError(f"Unsupported valid_mask shape {tuple(valid_mask.shape)} for aspects {tuple(x_f.shape)}")
    elif x_f.ndim == 3:
        N, M, Da = x_f.shape
        x_flat = x_f
        if valid_mask is None:
            vm_flat = torch.ones((N,), device=x_f.device, dtype=torch.bool)
        elif valid_mask.ndim == 1:
            vm_flat = valid_mask.detach().to(device=x_f.device, dtype=torch.bool)
        elif valid_mask.ndim == 2 and int(valid_mask.shape[1]) == N:
            vm_flat = valid_mask.detach().to(device=x_f.device, dtype=torch.bool).any(dim=0)
        else:
            raise ValueError(f"Unsupported valid_mask shape {tuple(valid_mask.shape)} for aspects {tuple(x_f.shape)}")
    else:
        raise ValueError(f"aspects must be 3D or 4D, got {tuple(x_f.shape)}")

    vm_f = vm_flat.float()  # (N_tot,)
    x_clean = torch.where(vm_flat[:, None, None], x_flat, torch.zeros_like(x_flat))
    n_valid = vm_f.sum()
    # Native BLAS/MXU batched matmul: (M, Da, N) @ (M, N, Da) -> (M, Da, Da)
    x_mnd = x_clean.transpose(0, 1)  # (M, N_tot, Da)
    G_raw = torch.matmul(x_mnd.transpose(-2, -1), x_mnd) / n_valid.clamp_min(1.0)
    G_sym = 0.5 * (G_raw + G_raw.transpose(-1, -2))
    # Per-aspect non-zero signal check (protects zeroed v_taste_direct in pure_audio_only mode!)
    tr = torch.diagonal(G_sym, dim1=-2, dim2=-1).sum(dim=-1)  # (M,)
    has_sig = (n_valid > 0.0) & (tr > 1e-6) & torch.isfinite(G_sym).all(dim=(-2, -1))
    eye_iso = (torch.eye(Da, device=x_f.device, dtype=torch.float32) / float(max(Da, 1))).unsqueeze(0).expand(M, Da, Da)
    G_safe = torch.where(has_sig[:, None, None], G_sym, eye_iso)
    return G_safe, has_sig


def compute_static_top5_csls_hubness(
    cand_aspects: torch.Tensor,
    *,
    k: int = 5,
    aspect_weights: torch.Tensor | None = None,
    cand_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Static-shape XLA-safe `top5_csls` hubness `r_top5` over a candidate pool.

    Accepts shared catalog `(C, 8, Da)` -> `(C,)` (or `(B, C)` when 2D `cand_mask (B, C)` is
    supplied) OR per-user pool `(B, C, 8, Da)` -> `(B, C)`.
    Uses pure matmul + masked diagonal/invalid slots (`-inf`) + `torch.topk` with zero dynamic
    shapes. Invalid slots have exact `0.0` output, `0.0` effect on valid `r_top5`, and `0.0`
    gradient leakage even if invalid slots contain `NaN`/`Inf` or adversarial values.
    """
    if cand_aspects.ndim == 3:
        C, M, Da = cand_aspects.shape
        device = cand_aspects.device
        x = cand_aspects.float()
        if cand_mask is not None and cand_mask.ndim == 1:
            vm1 = cand_mask.to(device=device, dtype=torch.bool)
            x = torch.where(vm1[:, None, None], x, torch.zeros_like(x))
        elif cand_mask is not None and cand_mask.ndim == 2:
            vm_any = cand_mask.to(device=device, dtype=torch.bool).any(dim=0)
            x = torch.where(vm_any[:, None, None], x, torch.zeros_like(x))
        if aspect_weights is not None:
            w = aspect_weights.float().view(1, M, 1)
            x = x * torch.sqrt(w.clamp_min(0.0))
        flat = _safe_l2_normalize(x.reshape(C, M * Da), dim=-1)
        if C <= 1:
            if cand_mask is not None and cand_mask.ndim == 2:
                return cand_aspects.new_zeros((int(cand_mask.shape[0]), C), dtype=torch.float32)
            return cand_aspects.new_zeros((C,), dtype=torch.float32)
        k_eff = min(int(k), C - 1)
        sim = flat @ flat.T  # (C, C)
        eye = torch.eye(C, device=device, dtype=torch.bool)
        if cand_mask is not None and cand_mask.ndim == 2:
            B = int(cand_mask.shape[0])
            vm2 = cand_mask.to(device=device, dtype=torch.bool)  # (B, C)
            sim_b = sim.unsqueeze(0).expand(B, C, C)
            invalid_k = eye.unsqueeze(0) | (~vm2.unsqueeze(1))
            sim_b = sim_b.masked_fill(invalid_k, float("-inf"))
            top_vals = torch.topk(sim_b, k=k_eff, dim=-1, largest=True).values
            top_valid = torch.isfinite(top_vals)
            safe_top = torch.where(top_valid, top_vals, torch.zeros_like(top_vals))
            denom = top_valid.float().sum(dim=-1).clamp_min(1.0)
            r_b = safe_top.sum(dim=-1) / denom
            return torch.where(vm2, r_b, torch.zeros_like(r_b))

        if cand_mask is not None:
            if cand_mask.ndim != 1 or int(cand_mask.shape[0]) != C:
                raise ValueError(f"Expected 1D/2D cand_mask matching C={C}, got shape {tuple(cand_mask.shape)}")
            vm1 = cand_mask.to(device=device, dtype=torch.bool)
            invalid_k = eye | (~vm1.unsqueeze(0))
            sim = sim.masked_fill(invalid_k, float("-inf"))
            top_vals = torch.topk(sim, k=k_eff, dim=-1, largest=True).values
            top_valid = torch.isfinite(top_vals)
            safe_top = torch.where(top_valid, top_vals, torch.zeros_like(top_vals))
            denom = top_valid.float().sum(dim=-1).clamp_min(1.0)
            r = safe_top.sum(dim=-1) / denom
            return torch.where(vm1, r, torch.zeros_like(r))

        sim = sim.masked_fill(eye, float("-inf"))
        top_vals = torch.topk(sim, k=k_eff, dim=-1, largest=True).values
        return top_vals.mean(dim=-1)

    if cand_aspects.ndim == 4:
        B, C, M, Da = cand_aspects.shape
        device = cand_aspects.device
        x = cand_aspects.float()
        vm: torch.Tensor | None = None
        if cand_mask is not None:
            if cand_mask.ndim == 1 and int(cand_mask.shape[0]) == C:
                vm = cand_mask.to(device=device, dtype=torch.bool).unsqueeze(0).expand(B, C)
            elif cand_mask.ndim == 2 and tuple(cand_mask.shape) == (B, C):
                vm = cand_mask.to(device=device, dtype=torch.bool)
            else:
                raise ValueError(f"Expected cand_mask of shape ({B}, {C}) or ({C},), got {tuple(cand_mask.shape)}")
            x = torch.where(vm[:, :, None, None], x, torch.zeros_like(x))
        if aspect_weights is not None:
            w = aspect_weights.float()
            if w.ndim == 1:
                w = w.view(1, 1, M, 1)
            elif w.ndim == 2:
                w = w.view(B, 1, M, 1)
            x = x * torch.sqrt(w.clamp_min(0.0))
        flat = _safe_l2_normalize(x.reshape(B, C, M * Da), dim=-1)
        if C <= 1:
            return cand_aspects.new_zeros((B, C), dtype=torch.float32)
        k_eff = min(int(k), C - 1)
        sim = torch.bmm(flat, flat.transpose(1, 2))  # (B, C, C)
        eye = torch.eye(C, device=device, dtype=torch.bool).unsqueeze(0)
        if vm is not None:
            invalid_k = eye | (~vm.unsqueeze(1))
            sim = sim.masked_fill(invalid_k, float("-inf"))
            top_vals = torch.topk(sim, k=k_eff, dim=-1, largest=True).values
            top_valid = torch.isfinite(top_vals)
            safe_top = torch.where(top_valid, top_vals, torch.zeros_like(top_vals))
            denom = top_valid.float().sum(dim=-1).clamp_min(1.0)
            r = safe_top.sum(dim=-1) / denom
            return torch.where(vm, r, torch.zeros_like(r))
        sim = sim.masked_fill(eye, float("-inf"))
        top_vals = torch.topk(sim, k=k_eff, dim=-1, largest=True).values
        return top_vals.mean(dim=-1)

    raise ValueError(f"cand_aspects must be 3D or 4D, got shape {tuple(cand_aspects.shape)}")


def _safe_pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    """Finite-only Pearson correlation returning 0.0 when fewer than 2 points or zero/ULP-level variance."""
    if x.numel() < 2 or y.numel() < 2 or x.shape != y.shape:
        return 0.0
    xc = x - x.mean()
    yc = y - y.mean()
    n = float(x.numel())
    vx = (xc * xc).sum()
    vy = (yc * yc).sum()
    # Guard against amplifying fp32 L2-normalization rounding noise (~1e-7) into spurious correlation
    x_scale = float(x.abs().mean().item())
    y_scale = float(y.abs().mean().item())
    if float(torch.sqrt(vx / n).item()) <= 1e-5 * max(x_scale, 1.0):
        return 0.0
    if float(torch.sqrt(vy / n).item()) <= 1e-5 * max(y_scale, 1.0):
        return 0.0
    denom = torch.sqrt(vx * vy)
    if not torch.isfinite(denom) or float(denom.item()) <= 1e-12:
        return 0.0
    r = (xc * yc).sum() / denom
    if not torch.isfinite(r):
        return 0.0
    return float(r.clamp(-1.0, 1.0).item())


@torch.no_grad()
def compute_emb_norm_vs_playcount_corr(
    embeddings: torch.Tensor,
    play_counts: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Lightweight diagnostic (`arXiv:2611.03456`) measuring embedding L2 norm vs item play count.

    Detects orthogonal norm growth (frequency-correlated norm inflation) that can bias dot-product
    retrieval toward popular head items. Accepts `(N, D)` or multi-aspect `(N, M, Da)` tensors.
    Fail-closed on non-finite values, empty masks, or zero-variance inputs (returns `0.0`).
    """
    if embeddings.ndim not in (2, 3):
        raise ValueError(f"Expected embeddings of shape (N, D) or (N, M, Da), got {tuple(embeddings.shape)}")
    n = int(embeddings.shape[0])
    pc = play_counts.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if int(pc.shape[0]) != n:
        raise ValueError(f"play_counts length {int(pc.shape[0])} does not match embeddings N={n}")
    emb = embeddings.detach().to(device="cpu", dtype=torch.float32)

    if emb.ndim == 3:
        per_aspect_norms = emb.norm(dim=-1)  # (N, M)
        overall_norm = emb.reshape(n, -1).norm(dim=-1)  # (N,)
        finite_emb = torch.isfinite(per_aspect_norms).all(dim=-1) & torch.isfinite(overall_norm)
    else:
        per_aspect_norms = None
        overall_norm = emb.norm(dim=-1)
        finite_emb = torch.isfinite(overall_norm)

    vm = torch.ones((n,), dtype=torch.bool) if valid_mask is None else valid_mask.detach().to(device="cpu", dtype=torch.bool).reshape(-1)
    if int(vm.shape[0]) != n:
        raise ValueError(f"valid_mask length {int(vm.shape[0])} does not match embeddings N={n}")
    ok = vm & finite_emb & torch.isfinite(pc) & (pc >= 0.0)
    n_valid = int(ok.sum().item())
    if n_valid < 2:
        out: dict[str, Any] = {
            "n_valid": n_valid,
            "corr_log_playcount": 0.0,
            "corr_raw_playcount": 0.0,
            "norm_mean": float(overall_norm[ok].mean().item()) if n_valid == 1 else 0.0,
            "norm_std": 0.0,
        }
        if per_aspect_norms is not None:
            m = int(per_aspect_norms.shape[1])
            out["per_aspect_corr_log_playcount"] = [0.0] * m
            out["max_abs_aspect_corr_log_playcount"] = 0.0
        return out

    norms_ok = overall_norm[ok]
    pc_ok = pc[ok]
    log_pc_ok = torch.log1p(pc_ok)
    out = {
        "n_valid": n_valid,
        "corr_log_playcount": _safe_pearson_corr(norms_ok, log_pc_ok),
        "corr_raw_playcount": _safe_pearson_corr(norms_ok, pc_ok),
        "norm_mean": float(norms_ok.mean().item()),
        "norm_std": float(norms_ok.std(unbiased=False).item()),
    }
    if per_aspect_norms is not None:
        m = int(per_aspect_norms.shape[1])
        pa_corrs = [_safe_pearson_corr(per_aspect_norms[ok, a], log_pc_ok) for a in range(m)]
        out["per_aspect_corr_log_playcount"] = pa_corrs
        out["max_abs_aspect_corr_log_playcount"] = max((abs(c) for c in pa_corrs), default=0.0)
    return out


class HSTUBlock(nn.Module):
    """Pointwise-gated Hierarchical Sequential Transduction Unit (`Zhai et al., ICML 2024`).

    Strictly causal (`j <= i` intersected with `valid_mask[j]`, self-diagonal unmasked on padded
    rows for zero `NaN` gradients), with per-head `QK-Norm`, `FP32 RoPE`, continuous causal `log-dt`
    + `session_id` relative attention bias, dual-timescale exponential decay, and `LayerScale`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.in_norm = RMSNorm(self.d_model)
        self.uvqk = nn.Linear(self.d_model, 4 * self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        # P0-7: Per-head RMSNorm(head_dim) (Zhai et al. HSTU) + learned per-head QK scale
        # prevents fast session heads from being attenuated 3.4x vs medium heads!
        self.attn_norm = RMSNorm(self.head_dim)
        self.raw_qk_scale = nn.Parameter(torch.full((self.n_heads,), _inv_softplus(1.0), dtype=torch.float32))
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(float(dropout))
        self.ls = nn.Parameter(torch.full((self.d_model,), float(layer_scale_init)))

        # Dual-timescale per-head causal relative time + session bias:
        # half heads fast (session-local minutes/hours), half heads medium (30-180d drift)
        half_h = max(1, self.n_heads // 2)
        fast_rates = [0.25 * (1.6**i) for i in range(half_h)]
        med_rates = [0.01 * (1.8**i) for i in range(self.n_heads - half_h)]
        init_rates = torch.tensor(fast_rates + med_rates, dtype=torch.float32)
        self.raw_time_decay = nn.Parameter(torch.tensor([_inv_softplus(float(r)) for r in init_rates]))
        self.same_session_bias = nn.Parameter(torch.full((self.n_heads,), 0.15, dtype=torch.float32))
        self.rel_pos_decay = nn.Parameter(torch.full((self.n_heads,), _inv_softplus(0.02), dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid_mask: torch.Tensor,
        cum_time_sec: torch.Tensor,
        session_id: torch.Tensor,
        *,
        precomputed_geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run one strictly causal HSTU block over `(B, L, D)`."""
        B, L, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        dtype = x.dtype
        device = x.device

        h = self.in_norm(x)
        uvqk = F.silu(self.uvqk(h))
        u, v, q, k = uvqk.chunk(4, dim=-1)

        q = self.q_norm(q.reshape(B, L, H, Dh)).transpose(1, 2)  # (B, H, L, Dh)
        k = self.k_norm(k.reshape(B, L, H, Dh)).transpose(1, 2)
        v = v.reshape(B, L, H, Dh).transpose(1, 2)

        q = apply_rope_indexed(q, cos, sin, pos_ids=None)
        k = apply_rope_indexed(k, cos, sin, pos_ids=None)

        if precomputed_geom is not None:
            log_dt_ij, same_sess, log_dist_ij, allow_f = precomputed_geom
        else:
            # Pairwise causal time gap `dt(i, j) = max(cum_time[i] - cum_time[j], 0)` depends ONLY on <= i
            dt_ij = (cum_time_sec.unsqueeze(2) - cum_time_sec.unsqueeze(1)).clamp_min(0.0)  # (B, L, L)
            log_dt_ij = torch.log1p(dt_ij / 60.0).unsqueeze(1)  # (B, 1, L, L) minutes scale
            same_sess = (session_id.unsqueeze(2) == session_id.unsqueeze(1)).float().unsqueeze(1)  # (B, 1, L, L)
            pos_idx = torch.arange(L, device=device, dtype=torch.float32)
            dist_ij = (pos_idx.unsqueeze(1) - pos_idx.unsqueeze(0)).clamp_min(0.0)  # (L, L)
            log_dist_ij = torch.log1p(dist_ij).view(1, 1, L, L)
            # Strict causal mask: j <= i AND valid_mask[b, j]; unmask self-diagonal on padded rows (zero NaN)
            causal_tri = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool))  # (L, L)
            eye = torch.eye(L, device=device, dtype=torch.bool).unsqueeze(0)
            allow = (causal_tri.unsqueeze(0) & valid_mask.unsqueeze(1)) | eye  # (B, L, L)
            allow_f = allow.unsqueeze(1).float()

        time_decay = F.softplus(self.raw_time_decay.float()).view(1, H, 1, 1)
        pos_decay = F.softplus(self.rel_pos_decay.float()).view(1, H, 1, 1)
        sess_b = self.same_session_bias.float().view(1, H, 1, 1)
        qk_s = F.softplus(self.raw_qk_scale.float()).view(1, H, 1, 1)
        rel_bias = (
            -time_decay * log_dt_ij
            - pos_decay * log_dist_ij
            + sess_b * same_sess
        )  # (B, H, L, L)

        # P0-7: Non-negative softplus (eliminates SiLU negative valley!) normalized by active decayed
        # attention mass per head (eliminates 1/L fast-head crush at L=256!)
        scores = qk_s * torch.matmul(q.float() * self.scale, k.float().transpose(-2, -1)) + rel_bias
        # er6_a036: straight-through clamp keeps forward bound while preserving grad flow
        scores = scores + (scores.clamp(-20.0, 20.0) - scores).detach()
        attn_pos = F.softplus(scores) * allow_f
        active_mass = attn_pos.sum(dim=-1, keepdim=True).clamp_min(1e-4)  # (B, H, L, 1)
        attn = (attn_pos / active_mass).to(dtype=dtype)
        attn = self.drop(attn)

        # Per-head RMSNorm(head_dim) before concatenating heads & gating by u
        agg_h = torch.matmul(attn, v).transpose(1, 2)  # (B, L, H, Dh)
        agg = self.attn_norm(agg_h).reshape(B, L, D)
        gated = agg * u
        out = self.out_proj(gated)
        y = x + self.ls.to(dtype=out.dtype) * out
        return y.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class _ProtoSelfAttnBlock(nn.Module):
    """P1: Lightweight QK-Norm Multi-Head Self-Attention block coordinating the `K_u=24` prototypes."""

    def __init__(self, d_model: int, n_heads: int, *, dropout: float = 0.0, layer_scale_init: float = 0.1):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.in_norm = RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(float(dropout))
        self.ls = nn.Parameter(torch.full((self.d_model,), float(layer_scale_init)))

    def forward(self, q_in: torch.Tensor) -> torch.Tensor:
        B, K, D = q_in.shape
        H, Dh = self.n_heads, self.head_dim
        h = self.in_norm(q_in)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.reshape(B, K, H, Dh)).transpose(1, 2)
        k = self.k_norm(k.reshape(B, K, H, Dh)).transpose(1, 2)
        v = v.reshape(B, K, H, Dh).transpose(1, 2)
        scores = torch.matmul(q.float() * self.scale, k.float().transpose(-2, -1))
        attn = self.drop(torch.softmax(scores, dim=-1).to(dtype=v.dtype))
        out = self.out_proj(torch.matmul(attn, v).transpose(1, 2).reshape(B, K, D))
        return q_in + self.ls.to(dtype=out.dtype) * out


class _CrossAttnBlock(nn.Module):
    """Static-shape QK-Norm Multi-Head Cross-Attention + SwiGLU block (zero NaN on all-False masks)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        *,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_in_norm = RMSNorm(self.d_model)
        self.kv_in_norm = RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(float(dropout))

        self.ln_ff = RMSNorm(self.d_model)
        self.ff = SwiGLUConformerFFN(self.d_model, ffn_dim, dropout=float(dropout))

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        kv_valid_mask: torch.Tensor,
        *,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, Q, D = q_in.shape
        S = kv_in.shape[1]
        H, Dh = self.n_heads, self.head_dim
        dtype = q_in.dtype

        kv_m = kv_valid_mask.to(device=q_in.device, dtype=torch.bool)
        has_any = kv_m.any(dim=-1)  # (B,)
        kv_safe = kv_m.clone()
        k0 = torch.zeros_like(kv_safe)
        k0[:, 0] = ~has_any
        kv_safe = kv_safe | k0

        qh = self.q_norm(self.q_proj(self.q_in_norm(q_in)).reshape(B, Q, H, Dh)).transpose(1, 2)
        kvh = self.kv_in_norm(kv_in)
        kh = self.k_norm(self.k_proj(kvh).reshape(B, S, H, Dh)).transpose(1, 2)
        vh = self.v_proj(kvh).reshape(B, S, H, Dh).transpose(1, 2)

        scores = torch.matmul(qh.float() * self.scale, kh.float().transpose(-2, -1))
        scores = scores.masked_fill(~kv_safe[:, None, None, :], -1e4)
        w_f32 = torch.softmax(scores, dim=-1) * kv_m[:, None, None, :].float()
        w = self.drop(w_f32.to(dtype=dtype))

        ctx = torch.matmul(w, vh).transpose(1, 2).reshape(B, Q, D)
        x = q_in + self.out_proj(ctx)
        x = x + self.ff(self.ln_ff(x))
        out = torch.where(has_any[:, None, None], x, torch.zeros_like(x))
        if return_attn:
            return out, w_f32.mean(dim=1)  # (B, Q, S)
        return out


class SlowMemoryBank(nn.Module):
    """Static-shape long-term memory bank compressing `<= 4,096` history events into `K_long = 16` prototypes."""

    def __init__(self, cfg: AudioHSTUConfig):
        super().__init__()
        self.cfg = cfg
        self.n_slow_prototypes = int(cfg.n_slow_prototypes)
        self.d_slow = int(cfg.d_slow)

        in_dim = cfg.n_aspects * cfg.d_aspect + 3  # aspects + log_plays + play_sat + sticky_flag
        self.in_norm = RMSNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, self.d_slow, bias=False)
        self.queries = nn.Parameter(
            torch.randn(self.n_slow_prototypes, self.d_slow) * (1.0 / math.sqrt(float(self.d_slow)))
        )
        self.blocks = nn.ModuleList([
            _CrossAttnBlock(
                self.d_slow,
                cfg.n_slow_heads,
                cfg.slow_ffn_dim,
                dropout=cfg.dropout,
            )
            for _ in range(int(cfg.n_slow_layers))
        ])
        self.out_norm = RMSNorm(self.d_slow)
        self.to_fast = nn.Linear(self.d_slow, cfg.d_model, bias=False)

    def forward(
        self,
        slow_input: SlowMemoryInput | None,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        pure_audio_only: bool = False,
        return_aspects: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(slow_bank: (B, K_long, d_model), slow_has_any: (B,) bool)` (plus optional `(B, K_long, 8, Da)`)."""
        if slow_input is None:
            z_tok = torch.zeros((batch_size, self.n_slow_prototypes, self.cfg.d_model), device=device, dtype=dtype)
            z_any = torch.zeros((batch_size,), device=device, dtype=torch.bool)
            if return_aspects:
                z_asp = torch.zeros(
                    (batch_size, self.n_slow_prototypes, self.cfg.n_aspects, self.cfg.d_aspect),
                    device=device,
                    dtype=dtype,
                )
                return z_tok, z_any, z_asp
            return z_tok, z_any

        vm = slow_input.valid_mask.to(device=device, dtype=torch.bool)
        B, L_s = vm.shape
        asp = torch.where(
            vm[:, :, None, None],
            torch.nan_to_num(slow_input.aspects.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(slow_input.aspects, device=device, dtype=dtype),
        )
        if pure_audio_only:
            m_td = torch.ones((1, 1, self.cfg.n_aspects, 1), device=device, dtype=dtype)
            m_td[:, :, self.cfg.taste_direct_index, :] = 0.0
            asp = asp * m_td

        plays = torch.where(
            vm,
            torch.nan_to_num(slow_input.play_count.to(device=device, dtype=torch.float32), nan=0.0, posinf=1e4, neginf=0.0).clamp_min(0.0),
            torch.zeros((B, L_s), device=device, dtype=torch.float32),
        )
        log_p = torch.log1p(plays)
        p_norm = log_p / 4.0
        p_sat = log_p / (1.0 + log_p)
        sticky = torch.where(
            vm,
            torch.nan_to_num(slow_input.sticky_flag.to(device=device, dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0),
            torch.zeros((B, L_s), device=device, dtype=torch.float32),
        )

        # Balance 3 scalar features to unit-sphere scale
        sc_scale = 1.0 / math.sqrt(512.0)
        sc_feats = torch.stack([p_norm, p_sat, sticky], dim=-1).to(dtype=dtype) * sc_scale
        kv_in = torch.cat([asp.reshape(B, L_s, -1), sc_feats], dim=-1)
        kv = self.in_proj(self.in_norm(kv_in)).masked_fill(~vm.unsqueeze(-1), 0.0)

        q = self.queries.to(dtype=dtype).unsqueeze(0).expand(B, self.n_slow_prototypes, self.d_slow)
        last_w: torch.Tensor | None = None
        for bi, blk in enumerate(self.blocks):
            if return_aspects and bi == len(self.blocks) - 1:
                q, last_w = blk(q, kv, vm, return_attn=True)
            else:
                q = blk(q, kv, vm)
        q = self.to_fast(self.out_norm(q))
        has_any = vm.any(dim=-1)
        q = torch.where(has_any[:, None, None], q, torch.zeros_like(q))
        if return_aspects:
            assert last_w is not None
            slow_asp = _safe_l2_normalize(torch.einsum("bqs,bsad->bqad", last_w, asp.float()), dim=-1).to(dtype=dtype)
            slow_asp = torch.where(has_any[:, None, None, None], slow_asp, torch.zeros_like(slow_asp))
            return q, has_any, slow_asp
        return q, has_any


class AspectSkipVetoHead(nn.Module):
    """Aspect-routed negative skip/one-and-done veto head producing bounded non-positive penalties `[-max_veto, 0]`."""

    def __init__(self, cfg: AudioHSTUConfig):
        super().__init__()
        self.cfg = cfg
        self.n_neg_prototypes = int(cfg.n_neg_prototypes)
        self.n_aspects = int(cfg.n_aspects)
        self.d_aspect = int(cfg.d_aspect)
        self.d_neg = int(cfg.d_neg)
        self.max_veto_penalty = float(cfg.max_veto_penalty)

        # Fuse track aspects + causal history context + severity scalar -> d_neg
        kv_in_dim = self.n_aspects * self.d_aspect + cfg.d_model + 1
        self.kv_fuse = nn.Sequential(
            RMSNorm(kv_in_dim),
            nn.Linear(kv_in_dim, self.d_neg, bias=False),
            nn.SiLU(),
            nn.Linear(self.d_neg, self.d_neg, bias=False),
        )
        self.neg_queries = nn.Parameter(
            torch.randn(self.n_neg_prototypes, self.d_neg) * (1.0 / math.sqrt(float(self.d_neg)))
        )
        self.cross_blocks = nn.ModuleList([
            _CrossAttnBlock(
                self.d_neg,
                cfg.n_neg_heads,
                cfg.neg_ffn_dim,
                dropout=cfg.dropout,
            )
            for _ in range(int(cfg.n_neg_cross_layers))
        ])
        self.out_norm = RMSNorm(self.d_neg)
        self.neg_aspect_proj = nn.Linear(self.d_neg, self.n_aspects * self.d_aspect, bias=False)
        self.neg_weight_head = nn.Linear(self.d_neg, 1)

        self.raw_beta = nn.Parameter(torch.tensor(_inv_softplus(cfg.veto_init_beta), dtype=torch.float32))
        self.margin = nn.Parameter(torch.tensor(float(cfg.veto_init_margin), dtype=torch.float32))

    def encode_neg_prototypes(
        self,
        hist_ctx: torch.Tensor,
        hist_aspects: torch.Tensor,
        tier: torch.Tensor,
        hist_mask: torch.Tensor,
        *,
        is_skip_proxy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cross-attend negative prototypes STRICTLY over Tier `-2` (explicit hate + causal skip proxy).

        P0-6: Tier `-1` (one-and-done, 48.5% of history) is explicitly EXCLUDED from `SkipVetoHead`
        and handled strictly as a soft negative margin (`oad_margin_weight=0.18`) in `AudioHSTULoss`!
        """
        B, L, M, Da = hist_aspects.shape
        device = hist_ctx.device
        dtype = hist_ctx.dtype
        hm = hist_mask.to(device=device, dtype=torch.bool)
        tier_l = tier.to(device=device, dtype=torch.long)

        # P0-6: Strictly Tier -2 (hard skip / explicit hate) ONLY; never Tier -1 (one-and-done)!
        is_hard_skip = hm & (tier_l == ENGAGEMENT_TIER_SKIP)
        neg_mask = is_hard_skip
        severity = torch.where(is_hard_skip, torch.ones((B, L), device=device), torch.zeros((B, L), device=device))

        if is_skip_proxy is not None:
            # Strict ts[t+1] causality: mask unshifted skip proxy on the last valid event L_b - 1!
            sp_clean = torch.nan_to_num(
                is_skip_proxy.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
            ).clamp(0.0, 1.0)
            sp_causal = _mask_last_valid_position(sp_clean, hm)
            sp_flag = hm & (sp_causal >= 0.5)
            neg_mask = neg_mask | sp_flag
            severity = torch.where(sp_flag, torch.clamp(severity, min=0.8), severity)

        has_neg = neg_mask.any(dim=-1)  # (B,)

        kv_raw = torch.cat(
            [
                hist_aspects.reshape(B, L, M * Da),
                hist_ctx,
                severity.unsqueeze(-1).to(dtype=dtype) * (1.0 / math.sqrt(512.0)),
            ],
            dim=-1,
        )
        kv = self.kv_fuse(kv_raw).masked_fill(~neg_mask.unsqueeze(-1), 0.0)

        q = self.neg_queries.to(dtype=dtype).unsqueeze(0).expand(B, self.n_neg_prototypes, self.d_neg)
        for blk in self.cross_blocks:
            q = blk(q, kv, neg_mask)
        q = self.out_norm(q)

        q_neg = _safe_l2_normalize(
            self.neg_aspect_proj(q).reshape(B, self.n_neg_prototypes, M, Da),
            dim=-1,
        )
        w_neg = torch.softmax(self.neg_weight_head(q).squeeze(-1).float(), dim=-1).to(dtype=dtype)
        return q_neg, w_neg, has_neg

    def compute_veto(
        self,
        q_neg: torch.Tensor,
        w_neg: torch.Tensor,
        has_neg: torch.Tensor,
        g_u: torch.Tensor,
        cand_aspects: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute bounded non-positive aspect-routed veto penalty `(B, C)` in `[-max_veto, 0.0]`."""
        q = q_neg.float()  # (B, K_neg, 8, Da)
        c = cand_aspects.float()
        if c.ndim == 3:
            # Shared candidates (C, 8, Da) -> (B, C, K_neg, 8)
            sim_a = torch.einsum("bkad,cad->bcka", q, c)
        elif c.ndim == 4:
            # Per-user candidates (B, C, 8, Da) -> (B, C, K_neg, 8)
            sim_a = torch.einsum("bkad,bcad->bcka", q, c)
        else:
            raise ValueError(f"cand_aspects must be 3D or 4D, got {tuple(cand_aspects.shape)}")

        # Weight aspect matches by user's aspect gate g_u: (B, 1, 1, 8)
        proto_sim = (sim_a * g_u.float()[:, None, None, :]).sum(dim=-1)  # (B, C, K_neg)
        worst = proto_sim.max(dim=-1).values
        weighted = (proto_sim * w_neg.float().unsqueeze(1)).sum(dim=-1)
        neg_match = 0.65 * worst + 0.35 * weighted  # (B, C)

        beta = F.softplus(self.raw_beta.float()) + 1e-3
        excess = F.softplus(beta * (neg_match - self.margin.float()))
        bounded = self.max_veto_penalty * torch.tanh(excess / self.max_veto_penalty)
        veto_f32 = torch.where(has_neg.unsqueeze(-1), -bounded, torch.zeros_like(bounded))
        return veto_f32.to(dtype=q_neg.dtype), neg_match.to(dtype=q_neg.dtype)


class AudioHSTUColBERT(nn.Module):
    """Unified `AudioHSTU-ColBERT` (`~35-50M` params, XLA-native, zero item-ID lookup tables)."""

    def __init__(self, cfg: AudioHSTUConfig | None = None):
        super().__init__()
        self.cfg = cfg or AudioHSTUConfig.base()
        c = self.cfg

        # 0. Strictly linear zero-bias per-aspect item projection W_item_a (identity init, foldable into EncoderV3!)
        self.item_aspect_proj = nn.Parameter(
            torch.eye(c.d_aspect, dtype=torch.float32).unsqueeze(0).repeat(c.n_aspects, 1, 1)
        )
        # PyTorch Tensor._version tracker for zero-overhead frozen-identity fast-path (invalidated automatically
        # on any in-place mutation such as copy_, add_, load_state_dict, or optimizer.step!)
        self._identity_proj_version: int | None = int(self.item_aspect_proj._version)

        # 1. Track + 4-tier graded engagement tokenizer (zero item-ID tables; only 5 engagement tier embeddings!)
        track_in_dim = c.n_aspects * c.d_aspect + c.n_arc_tokens * c.d_aspect + c.dynamics_dim
        self.track_in_norm = RMSNorm(track_in_dim)
        self.track_proj = nn.Linear(track_in_dim, c.d_model, bias=False)

        # Tier mapping {-2, -1, 0, +1, +2} -> {0, 1, 2, 3, 4} (5 tokens total, NOT item IDs!)
        self.tier_emb = nn.Embedding(5, c.d_model)
        nn.init.normal_(self.tier_emb.weight, mean=0.0, std=0.02)

        # Continuous causal temporal + engagement FiLM (10 features: comp, comp^2, log_plays, play_sat,
        # 5 multi-scale log_dt, session_boundary)
        self.eng_in_norm = RMSNorm(10)
        self.eng_film = nn.Sequential(
            nn.Linear(10, c.d_model // 2),
            nn.SiLU(),
            nn.Linear(c.d_model // 2, 2 * c.d_model),
        )
        nn.init.zeros_(self.eng_film[-1].bias)
        nn.init.normal_(self.eng_film[-1].weight, mean=0.0, std=0.02)
        self.tok_out_norm = RMSNorm(c.d_model)

        # 2. Fast+Medium HSTU Transducer (L=256) + FP32 RoPE cache
        cos, sin = _build_rope_cache(c.max_fast_len, c.d_model // c.n_heads, base=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.hstu_blocks = nn.ModuleList([
            HSTUBlock(
                c.d_model,
                c.n_heads,
                dropout=c.dropout,
                layer_scale_init=c.layer_scale_init,
            )
            for _ in range(int(c.n_layers))
        ])
        self.hstu_out_norm = RMSNorm(c.d_model)

        # 3. Slow Memory Bank (<= 4,096 -> K_long=16 prototypes)
        self.slow_bank = SlowMemoryBank(c)

        # 4. Positive Aspect-Routed ColBERT Prototype Readout (K_u = 16..32) + Per-User Aspect Gate g_u
        self.pos_queries = nn.Parameter(
            torch.randn(c.n_pos_prototypes, c.d_model) * (1.0 / math.sqrt(float(c.d_model)))
        )
        self.pos_cross_blocks = nn.ModuleList([
            _CrossAttnBlock(
                c.d_model,
                c.n_heads,
                c.pos_cross_ffn_dim,
                dropout=c.dropout,
            )
            for _ in range(int(c.n_pos_cross_layers))
        ])
        # P1: Lightweight prototype self-attention coordinating Q4 eclectic K_u=24 prototypes
        self.pos_self_blocks = nn.ModuleList([
            _ProtoSelfAttnBlock(
                c.d_model,
                c.n_heads,
                dropout=c.dropout,
                layer_scale_init=c.layer_scale_init,
            )
            for _ in range(int(c.n_pos_self_layers))
        ])
        self.pos_out_norm = RMSNorm(c.d_model)
        self.pos_aspect_proj = nn.Linear(c.d_model, c.n_aspects * c.d_aspect, bias=False)
        self.arc_query_proj = nn.Linear(c.d_model, c.d_aspect, bias=False)

        # History-anchored aspect-space prototype readout (#731 collapse fix):
        # Anchors each prototype directly into a convex combination of the user's own causal
        # history+slow aspects, adding a bounded learnable HSTU contextual residual `pos_res_gate * q_delta`.
        if bool(c.history_anchor_enabled):
            d_anc = int(c.history_anchor_dim)
            self.anchor_q_norm = RMSNorm(c.d_model)
            self.anchor_k_norm = RMSNorm(c.d_model)
            self.anchor_q_proj = nn.Linear(c.d_model, d_anc, bias=False)
            self.anchor_k_proj = nn.Linear(c.d_model, d_anc, bias=False)
            self.anchor_qk_q_norm = RMSNorm(d_anc)
            self.anchor_qk_k_norm = RMSNorm(d_anc)
            g_max = max(0.05, min(1.0, float(c.history_anchor_res_gate_max)))
            init_ratio = max(-0.95, min(0.95, float(c.history_anchor_res_gate_init) / g_max))
            self.pos_res_gate = nn.Parameter(
                torch.full((c.n_aspects,), math.atanh(init_ratio), dtype=torch.float32)
            )
            if bool(c.in_context_ridge_enabled):
                # Effective lambda = softplus(raw_ridge_lam) + 1.0 -> subtract 1.0 so nominal init=10.0 is exact 10.0.
                self.raw_ridge_lam = nn.Parameter(
                    torch.full(
                        (c.n_aspects,),
                        _inv_softplus(max(float(c.in_context_ridge_lam) - 1.0, 1e-4)),
                        dtype=torch.float32,
                    )
                )
                # A1 learned per-aspect positive diagonal metric inside Ridge Gram (init 0 => exact identity 1.0)
                self.ridge_aspect_metric_log = nn.Parameter(
                    torch.zeros((c.n_aspects, c.d_aspect), dtype=torch.float32)
                )
                # BiLevel-CatRidge (unified_v3.py:760 parity): learned per-aspect catalog background Gram weight bg_a
                if float(c.in_context_ridge_bg) > 0.0:
                    self.raw_ridge_bg: nn.Parameter | None = nn.Parameter(
                        torch.full(
                            (c.n_aspects,),
                            _inv_softplus(max(float(c.in_context_ridge_bg), 1e-4)),
                            dtype=torch.float32,
                        )
                    )
                else:
                    self.raw_ridge_bg = None
                # Learned per-aspect SNR calibration scale gamma_a (init softplus -> 1.0) when preserving sol_r scale
                if bool(c.in_context_ridge_preserve_snr):
                    self.raw_ridge_aspect_scale: nn.Parameter | None = nn.Parameter(
                        torch.full((c.n_aspects,), _inv_softplus(1.0), dtype=torch.float32)
                    )
                else:
                    self.raw_ridge_aspect_scale = None
                # Closed-form negative skip (Tier -2) Ridge parameters matching unified_v3.py:762
                if bool(c.in_context_ridge_neg_enabled):
                    self.raw_ridge_neg_alpha: nn.Parameter | None = nn.Parameter(
                        torch.tensor(_inv_softplus(max(float(c.in_context_ridge_neg_alpha), 1e-4)), dtype=torch.float32)
                    )
                    self.raw_ridge_neg_target: nn.Parameter | None = nn.Parameter(
                        torch.tensor(_inv_softplus(max(float(c.in_context_ridge_neg_target), 1e-4)), dtype=torch.float32)
                    )
                else:
                    self.raw_ridge_neg_alpha = None
                    self.raw_ridge_neg_target = None
            else:
                self.raw_ridge_lam = None
                self.ridge_aspect_metric_log = None
                self.raw_ridge_bg = None
                self.raw_ridge_aspect_scale = None
                self.raw_ridge_neg_alpha = None
                self.raw_ridge_neg_target = None
        else:
            self.anchor_q_norm = None
            self.anchor_k_norm = None
            self.anchor_q_proj = None
            self.anchor_k_proj = None
            self.anchor_qk_q_norm = None
            self.anchor_qk_k_norm = None
            self.pos_res_gate = None
            self.raw_ridge_lam = None
            self.ridge_aspect_metric_log = None
            self.raw_ridge_bg = None
            self.raw_ridge_aspect_scale = None
            self.raw_ridge_neg_alpha = None
            self.raw_ridge_neg_target = None

        if c.scoring_mode == "hybrid_coupled":
            w_c = float(c.hybrid_centroid_weight_init)
            self.hybrid_centroid_logit = nn.Parameter(
                torch.tensor(math.log(w_c / (1.0 - w_c)), dtype=torch.float32)
            )
        else:
            self.hybrid_centroid_logit = None

        # Per-user aspect gating network g_u in Delta^8
        self.aspect_gate_mlp = nn.Sequential(
            RMSNorm(c.d_model),
            nn.Linear(c.d_model, c.d_model // 4),
            nn.SiLU(),
            nn.Linear(c.d_model // 4, c.n_aspects),
        )
        nn.init.zeros_(self.aspect_gate_mlp[-1].weight)
        nn.init.zeros_(self.aspect_gate_mlp[-1].bias)
        if float(c.top4_aspect_prior_logit) > 0.0:
            with torch.no_grad():
                for a_i in TOP4_ASPECT_INDICES:
                    if int(a_i) < int(c.n_aspects):
                        self.aspect_gate_mlp[-1].bias[int(a_i)] = float(c.top4_aspect_prior_logit)

        # 5. Aspect-Routed Skip Veto Head (strictly Tier -2 only!)
        self.skip_veto = AspectSkipVetoHead(c)

        # 6. Bounded Calibrated Scoring Parameters:
        #   - P0-1: fixed non-trainable csls_alpha buffer (eval-only by default, zero cluster-repulsion grad!)
        #   - P1: single bounded trainable logit_scale <= 32 + frozen temperature=1.0 buffer (post-hoc val calibration only!)
        #   - P1: XLA-safe 0-d maxsim_temp buffer for smooth-to-sharp 0.12 -> 0.03 schedule (zero recompiles!)
        self.register_buffer("csls_alpha_buf", torch.tensor(float(c.csls_init_alpha), dtype=torch.float32))
        self.arc_bonus_weight = nn.Parameter(torch.tensor(float(c.arc_bonus_init), dtype=torch.float32))
        self.raw_logit_scale = nn.Parameter(torch.tensor(math.log(float(c.init_logit_scale)), dtype=torch.float32))
        self.register_buffer("temperature_buf", torch.tensor(float(c.init_temperature), dtype=torch.float32))
        self.register_buffer("maxsim_temp_buf", torch.tensor(float(c.maxsim_temp), dtype=torch.float32))
        # EMA-tracked catalog second-moment Gram G_all (8, Da, Da) for in-context Ridge (init isotropic I/Da)
        self.register_buffer(
            "catalog_bg_gram",
            (torch.eye(c.d_aspect, dtype=torch.float32) / float(max(c.d_aspect, 1))).unsqueeze(0).repeat(c.n_aspects, 1, 1),
        )
        self.register_buffer("catalog_bg_gram_initialized", torch.zeros((c.n_aspects,), dtype=torch.bool))
        # Device-side deferred PCG convergence status (zero `.item()` inside forward/backward!)
        self._ridge_pcg_status: dict[str, torch.Tensor] = {}

        self.assert_no_item_id_tables()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Backward compatibility for checkpoints saved before catalog_bg_gram buffers existed
        for buf_name, default_val in (
            (
                "catalog_bg_gram",
                (torch.eye(self.cfg.d_aspect, dtype=torch.float32) / float(max(self.cfg.d_aspect, 1)))
                .unsqueeze(0)
                .repeat(self.cfg.n_aspects, 1, 1),
            ),
            ("catalog_bg_gram_initialized", torch.zeros((self.cfg.n_aspects,), dtype=torch.bool)),
        ):
            k = prefix + buf_name
            if k not in state_dict:
                state_dict[k] = default_val.to(device=self.catalog_bg_gram.device)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @torch.no_grad()
    def update_catalog_bg_gram(
        self,
        aspects: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        project: bool = False,
        ema_decay: float | None = None,
    ) -> None:
        """XLA static-shape EMA update of `catalog_bg_gram` from batch/catalog aspects (ZERO `.item()`!)."""
        asp_in = self.project_item_aspects(aspects.detach(), pure_audio_only=False) if project else aspects.detach()
        g_batch, has_sig = compute_catalog_bg_gram(asp_in, valid_mask=valid_mask)
        g_batch = g_batch.to(device=self.catalog_bg_gram.device, dtype=self.catalog_bg_gram.dtype)
        has_sig = has_sig.to(device=self.catalog_bg_gram.device, dtype=torch.bool)
        decay = float(self.cfg.in_context_ridge_bg_ema_decay if ema_decay is None else ema_decay)
        decay = max(0.0, min(1.0, decay))
        is_init = self.catalog_bg_gram_initialized
        blended = torch.where(
            is_init[:, None, None],
            decay * self.catalog_bg_gram + (1.0 - decay) * g_batch,
            g_batch,
        )
        updated = torch.where(has_sig[:, None, None], blended, self.catalog_bg_gram)
        self.catalog_bg_gram.copy_(0.5 * (updated + updated.transpose(-1, -2)))
        self.catalog_bg_gram_initialized.copy_(is_init | has_sig)

    @torch.no_grad()
    def set_catalog_bg_gram(self, bg_gram: torch.Tensor) -> None:
        """Explicitly install exact catalog second-moment Gram `(n_aspects, d_aspect, d_aspect)` (eval allow-only)."""
        g_f = bg_gram.detach().to(device=self.catalog_bg_gram.device, dtype=torch.float32)
        expected = (self.cfg.n_aspects, self.cfg.d_aspect, self.cfg.d_aspect)
        if tuple(g_f.shape) != expected:
            raise ValueError(f"catalog_bg_gram shape must be {expected}, got {tuple(g_f.shape)}")
        if not bool(torch.isfinite(g_f).all().item()):
            raise ValueError("FAIL-CLOSED: catalog_bg_gram contains non-finite values")
        g_sym = 0.5 * (g_f + g_f.transpose(-1, -2))
        self.catalog_bg_gram.copy_(g_sym)
        self.catalog_bg_gram_initialized.fill_(True)

    def get_ridge_pcg_status(self) -> dict[str, torch.Tensor]:
        """Return latest device-side Ridge PCG status tensors (`pcg_ok`, `max_rel_res_sq`) with zero host sync."""
        return dict(self._ridge_pcg_status)

    def configure_item_projection_trainable(self, trainable: bool, *, reset_to_identity: bool = False) -> None:
        """P0-5: freeze `item_aspect_proj = I` in joint co-train; unfreeze ONLY in `hstu_only`."""
        if reset_to_identity:
            with torch.no_grad():
                M, Da, _ = self.item_aspect_proj.shape
                eye = torch.eye(Da, device=self.item_aspect_proj.device, dtype=self.item_aspect_proj.dtype).unsqueeze(0).expand(M, Da, Da)
                self.item_aspect_proj.copy_(eye)
            self._identity_proj_version = int(self.item_aspect_proj._version)
        elif bool(trainable):
            self._identity_proj_version = None
        self.item_aspect_proj.requires_grad_(bool(trainable))

    def set_posthoc_temperature(self, temperature: float) -> None:
        """P1: Set post-hoc validation calibration temperature (frozen to 1.0 during training)."""
        t_val = max(float(self.cfg.min_temperature), min(float(self.cfg.max_temperature), float(temperature)))
        with torch.no_grad():
            t_src = torch.tensor(t_val, dtype=self.temperature_buf.dtype).to(device=self.temperature_buf.device)
            self.temperature_buf.copy_(t_src)

    def set_csls_alpha(self, alpha: float) -> None:
        """Set post-hoc/eval `top5_csls` anti-hubness strength `alpha` in `[0, max_csls_alpha]`."""
        a_val = max(0.0, min(float(self.cfg.max_csls_alpha), float(alpha)))
        with torch.no_grad():
            a_src = torch.tensor(a_val, dtype=self.csls_alpha_buf.dtype).to(device=self.csls_alpha_buf.device)
            self.csls_alpha_buf.copy_(a_src)

    def set_maxsim_temp(self, temp: float) -> None:
        """P1: Update smooth-to-sharp `maxsim_temp` buffer (`0.12 -> 0.03`) via tensor `.copy_` (zero XLA HLO constant bake)."""
        t_val = max(0.0, float(temp))
        with torch.no_grad():
            t_src = torch.tensor(t_val, dtype=self.maxsim_temp_buf.dtype).to(device=self.maxsim_temp_buf.device)
            self.maxsim_temp_buf.copy_(t_src)

    def assert_no_item_id_tables(self) -> None:
        """Runtime contract assertion guaranteeing zero item-ID lookup tables inside AudioHSTU."""
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Embedding) and int(mod.num_embeddings) > 16:
                raise AssertionError(
                    f"Forbidden item-ID embedding table detected at {name!r} "
                    f"(num_embeddings={mod.num_embeddings})"
                )

    @property
    def logit_scale(self) -> torch.Tensor:
        # er6_a032 + er6_a033: clamp in log-space before exp() (avoids fp32 inf -> 0*inf=NaN)
        # with straight-through gradient so raw_logit_scale never freezes at [min, max].
        lo = math.log(float(self.cfg.min_logit_scale))
        hi = math.log(float(self.cfg.max_logit_scale))
        raw = self.raw_logit_scale.float()
        clamped_raw = raw.clamp(min=lo, max=hi)
        eff_raw = raw + (clamped_raw - raw).detach()
        return torch.exp(eff_raw)

    @property
    def temperature(self) -> torch.Tensor:
        return self.temperature_buf.float().clamp(
            min=float(self.cfg.min_temperature),
            max=float(self.cfg.max_temperature),
        )

    @property
    def csls_alpha(self) -> torch.Tensor:
        return self.csls_alpha_buf.float().clamp(min=0.0, max=float(self.cfg.max_csls_alpha))

    def project_item_aspects(
        self,
        aspects: torch.Tensor,
        *,
        pure_audio_only: bool = False,
    ) -> torch.Tensor:
        """Apply strictly linear zero-bias `W_item_a` per aspect followed by FP32-safe L2 norm.

        Because L2-normalization is positively 1-homogeneous, `W_item_a` folds exactly into
        `EncoderV3.agg_net.final_aspect_proj` via `fuse_item_projection_into_encoder(...)`.
        """
        a_f = torch.nan_to_num(aspects.float(), nan=0.0, posinf=0.0, neginf=0.0)
        # Zero-math-change fast-path: when W_item_a is frozen at exact identity I and unmodified
        # (verified via PyTorch Tensor._version with zero host sync), skip the no-op FP32 einsum.
        if (
            (not self.item_aspect_proj.requires_grad)
            and self._identity_proj_version is not None
            and self._identity_proj_version == int(self.item_aspect_proj._version)
        ):
            proj = a_f
        else:
            w = self.item_aspect_proj.float()  # (8, Da, Da)
            proj = torch.einsum("aij,...aj->...ai", w, a_f)
        out = _safe_l2_normalize(proj, dim=-1).to(dtype=aspects.dtype)
        if pure_audio_only:
            m_td = torch.ones((self.cfg.n_aspects, 1), device=aspects.device, dtype=aspects.dtype)
            m_td[self.cfg.taste_direct_index, 0] = 0.0
            view_shape = (1,) * (aspects.ndim - 2) + (self.cfg.n_aspects, 1)
            out = out * m_td.view(view_shape)
        return out

    def _sanitize_history(
        self,
        hist_audio: TrackV3Features,
        eng: GradedEngagement,
        hist_mask: torch.Tensor,
        *,
        pure_audio_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mask & sanitize all padded/non-finite slots BEFORE linear/norm layers (zero NaN grads)."""
        device = hist_audio.aspects.device
        hm = hist_mask.to(device=device, dtype=torch.bool)
        B, L = hm.shape

        asp = torch.where(
            hm[:, :, None, None],
            self.project_item_aspects(hist_audio.aspects, pure_audio_only=pure_audio_only),
            torch.zeros_like(hist_audio.aspects),
        )

        arc = torch.where(
            hm[:, :, None, None],
            torch.nan_to_num(hist_audio.arc_tokens, nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(hist_audio.arc_tokens),
        )
        dyn = torch.where(
            hm[:, :, None],
            torch.nan_to_num(hist_audio.dynamics_16, nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(hist_audio.dynamics_16),
        )
        # P0-8: Mask dynamics[:, 8] (mix_db) before feeding AudioHSTU tokenizer so +6 dB gain gives cos=1.0000
        dyn = mask_mix_db_from_dynamics(dyn)

        tier = torch.where(
            hm,
            eng.tier.to(device=device, dtype=torch.long).clamp(-2, 2),
            torch.full((B, L), ENGAGEMENT_TIER_PAD, device=device, dtype=torch.long),
        )
        dt_prev = torch.where(
            hm,
            torch.nan_to_num(eng.delta_prev_sec.to(device=device, dtype=torch.float32), nan=0.0, posinf=1e7, neginf=0.0).clamp_min(0.0),
            torch.zeros((B, L), device=device, dtype=torch.float32),
        )
        sess_id = torch.where(
            hm,
            eng.session_id.to(device=device, dtype=torch.long).clamp_min(0),
            torch.zeros((B, L), device=device, dtype=torch.long),
        )
        plays = torch.where(
            hm,
            torch.nan_to_num(eng.play_count.to(device=device, dtype=torch.float32), nan=0.0, posinf=1e4, neginf=0.0).clamp_min(0.0),
            torch.zeros((B, L), device=device, dtype=torch.float32),
        )
        comp = torch.where(
            hm,
            torch.nan_to_num(eng.completion_ratio.to(device=device, dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0),
            torch.zeros((B, L), device=device, dtype=torch.float32),
        )
        return asp, arc, dyn, tier, dt_prev, sess_id, plays, comp

    def encode_history_causal(
        self,
        hist_audio: TrackV3Features,
        eng: GradedEngagement,
        hist_mask: torch.Tensor,
        *,
        pure_audio_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run the strictly `ts[t+1]`-causal Fast+Medium HSTU transducer over `(B, L)` history events.

        Guarantee: perturbing ANY input at index `> t` produces exact `0.0` change in `hist_ctx[:, :t+1]`.
        """
        device = hist_audio.aspects.device
        dtype = hist_audio.aspects.dtype
        hm = hist_mask.to(device=device, dtype=torch.bool)
        B, L = hm.shape

        asp, arc, dyn, tier, dt_prev, sess_id, plays, comp = self._sanitize_history(
            hist_audio, eng, hm, pure_audio_only=pure_audio_only
        )

        # Build track token without crushing the 8 aspects (d_model=768)
        flat_track = torch.cat(
            [
                asp.reshape(B, L, -1),
                arc.reshape(B, L, -1),
                dyn * (1.0 / math.sqrt(512.0)),
            ],
            dim=-1,
        )
        h_track = self.track_proj(self.track_in_norm(flat_track))

        # 4-tier graded engagement embedding: {-2, -1, 0, +1, +2} + 2 -> {0, 1, 2, 3, 4}
        tier_tok = self.tier_emb(tier + 2).to(dtype=dtype)

        # Causal session boundary flag: strictly compares sess_id[t] != sess_id[t-1] (t=0 => 1.0)
        prev_sess = torch.cat([sess_id[:, :1] - 1, sess_id[:, :-1]], dim=1)
        sess_bnd = (sess_id != prev_sess).float()

        log_p = torch.log1p(plays)
        dt_scales = (10.0, 60.0, 600.0, 3600.0, 86400.0)
        dt_feats = [torch.log1p(dt_prev / s) / 10.0 for s in dt_scales]
        eng_vec = torch.stack(
            [comp, comp * comp, log_p / 4.0, log_p / (1.0 + log_p), *dt_feats, sess_bnd],
            dim=-1,
        ).to(dtype=dtype)
        gamma, beta = self.eng_film(self.eng_in_norm(eng_vec)).chunk(2, dim=-1)

        x = self.tok_out_norm((h_track + tier_tok) * (1.0 + 0.25 * torch.tanh(gamma)) + beta)
        x = x.masked_fill(~hm.unsqueeze(-1), 0.0)

        # Causal cumulative elapsed time (depends strictly on delta_prev_sec[0..t], zero future leakage)
        cum_time_sec = torch.cumsum(dt_prev, dim=1)

        if L <= self.rope_cos.shape[2]:
            cos, sin = self.rope_cos[:, :, :L, :], self.rope_sin[:, :, :L, :]
        else:
            cos, sin = _build_rope_cache(L, self.cfg.d_model // self.cfg.n_heads, base=self.cfg.rope_theta)
            cos, sin = cos.to(device=device, dtype=torch.float32), sin.to(device=device, dtype=torch.float32)

        # Precompute shared strictly-causal (B, L, L) relative-time/session geometry ONCE for all HSTU blocks
        # (eliminates 7x redundant (B, L, L) log1p/tril/eye materializations with exact 0.0 numerical diff!)
        dt_ij = (cum_time_sec.unsqueeze(2) - cum_time_sec.unsqueeze(1)).clamp_min(0.0)
        log_dt_ij = torch.log1p(dt_ij / 60.0).unsqueeze(1)  # (B, 1, L, L)
        same_sess = (sess_id.unsqueeze(2) == sess_id.unsqueeze(1)).float().unsqueeze(1)  # (B, 1, L, L)
        pos_idx = torch.arange(L, device=device, dtype=torch.float32)
        log_dist_ij = torch.log1p((pos_idx.unsqueeze(1) - pos_idx.unsqueeze(0)).clamp_min(0.0)).view(1, 1, L, L)
        causal_tri = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool))
        eye = torch.eye(L, device=device, dtype=torch.bool).unsqueeze(0)
        allow_f = ((causal_tri.unsqueeze(0) & hm.unsqueeze(1)) | eye).unsqueeze(1).float()
        precomputed_geom = (log_dt_ij, same_sess, log_dist_ij, allow_f)

        for blk in self.hstu_blocks:
            x = blk(x, cos, sin, hm, cum_time_sec, sess_id, precomputed_geom=precomputed_geom)

        hist_ctx = self.hstu_out_norm(x).masked_fill(~hm.unsqueeze(-1), 0.0)
        return {
            "hist_ctx": hist_ctx,
            "hist_aspects": asp,
            "hist_mask": hm,
            "tier": tier,
            "cum_time_sec": cum_time_sec,
        }

    def encode_user_state(
        self,
        hist_audio: TrackV3Features,
        eng: GradedEngagement,
        hist_mask: torch.Tensor,
        *,
        slow_memory: SlowMemoryInput | None = None,
        pure_audio_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Produce positive aspect-routed prototypes `q_pos`, aspect gate `g_u`, and `SkipVetoHead` state."""
        causal = self.encode_history_causal(
            hist_audio, eng, hist_mask, pure_audio_only=pure_audio_only
        )
        hist_ctx = causal["hist_ctx"]  # (B, L, D)
        hist_aspects = causal["hist_aspects"]  # (B, L, 8, Da)
        hm = causal["hist_mask"]  # (B, L)
        tier = causal["tier"]  # (B, L)
        B, _L, D = hist_ctx.shape
        device = hist_ctx.device
        dtype = hist_ctx.dtype

        # Slow Memory Bank (<= 4,096 -> K_long=16 persistent prototypes)
        if slow_memory is not None:
            slow_memory_proj = SlowMemoryInput(
                aspects=self.project_item_aspects(slow_memory.aspects, pure_audio_only=pure_audio_only),
                play_count=slow_memory.play_count,
                sticky_flag=slow_memory.sticky_flag,
                valid_mask=slow_memory.valid_mask,
                recency=slow_memory.recency,
            )
        else:
            slow_memory_proj = None
        use_anchor = bool(self.cfg.history_anchor_enabled) and (self.anchor_q_proj is not None)
        if use_anchor:
            slow_tokens, slow_has_any, slow_anchor_aspects = self.slow_bank(
                slow_memory_proj,
                batch_size=B,
                device=device,
                dtype=dtype,
                pure_audio_only=pure_audio_only,
                return_aspects=True,
            )
        else:
            slow_tokens, slow_has_any = self.slow_bank(
                slow_memory_proj,
                batch_size=B,
                device=device,
                dtype=dtype,
                pure_audio_only=pure_audio_only,
                return_aspects=False,
            )
            slow_anchor_aspects = None
        slow_slot_mask = slow_has_any.unsqueeze(1).expand(B, self.cfg.n_slow_prototypes)

        # P0-6 & Killer #12: Positive memory pool uses strictly positive (+1/+2) events ONLY;
        # never fall back to OAD (-1) or Skip (-2) events as positive prototypes!
        pos_hist_mask = hm & (tier >= ENGAGEMENT_TIER_EXPLORATORY)
        has_pos = pos_hist_mask.any(dim=-1, keepdim=True)
        eff_hist_mask = pos_hist_mask

        mem_kv = torch.cat([hist_ctx, slow_tokens], dim=1)  # (B, L + K_long, D)
        mem_mask = torch.cat([eff_hist_mask, slow_slot_mask], dim=1)  # (B, L + K_long)

        q = self.pos_queries.to(dtype=dtype).unsqueeze(0).expand(B, self.cfg.n_pos_prototypes, D)
        for blk in self.pos_cross_blocks:
            q = blk(q, mem_kv, mem_mask)
        for sblk in self.pos_self_blocks:
            q = sblk(q)
        q = self.pos_out_norm(q)  # (B, K_u, D)

        q_delta = _safe_l2_normalize(
            self.pos_aspect_proj(q).reshape(B, self.cfg.n_pos_prototypes, self.cfg.n_aspects, self.cfg.d_aspect),
            dim=-1,
        )
        if use_anchor:
            assert slow_anchor_aspects is not None and self.anchor_q_norm is not None and self.anchor_k_norm is not None
            assert self.anchor_k_proj is not None and self.anchor_qk_q_norm is not None and self.anchor_qk_k_norm is not None
            assert self.pos_res_gate is not None
            mem_aspects = torch.cat([hist_aspects, slow_anchor_aspects], dim=1)  # (B, L + K_long, 8, Da)
            has_mem = mem_mask.any(dim=-1)  # (B,)
            mem_safe = mem_mask.clone()
            k0_m = torch.zeros_like(mem_safe)
            k0_m[:, 0] = ~has_mem
            mem_safe = mem_safe | k0_m

            aq = self.anchor_qk_q_norm(self.anchor_q_proj(self.anchor_q_norm(q))).float()
            ak = self.anchor_qk_k_norm(self.anchor_k_proj(self.anchor_k_norm(mem_kv))).float()
            # Sharper 4x QK scale lets K_u=24 prototypes specialize to distinct history clusters
            a_scale = 4.0 / math.sqrt(float(aq.shape[-1]))
            a_scores = torch.matmul(aq * a_scale, ak.transpose(-2, -1))  # (B, K_u, L + K_long)
            a_scores = a_scores.masked_fill(~mem_safe.unsqueeze(1), -1e4)
            a_w = torch.softmax(a_scores, dim=-1) * mem_mask.unsqueeze(1).float()
            q_anchor = _safe_l2_normalize(
                torch.einsum("bkl,blad->bkad", a_w, mem_aspects.float()),
                dim=-1,
            )
            res_max = max(0.05, min(1.0, float(self.cfg.history_anchor_res_gate_max)))
            res_g = (res_max * torch.tanh(self.pos_res_gate.float())).view(1, 1, self.cfg.n_aspects, 1)
            q_comb = _safe_l2_normalize(q_anchor + res_g * q_delta.float(), dim=-1).to(dtype=dtype)
            q_pos = torch.where(has_mem[:, None, None, None], q_comb, q_delta)

            # Sublinear log1p(play_count) unique-history base centroid (with optional differentiable
            # in-context per-aspect Ridge + pure-audio redundancy de-duplication, 100% zero-leakage!)
            if slow_memory_proj is not None:
                sm_vm = slow_memory_proj.valid_mask.to(device=device, dtype=torch.bool)
                sm_pl = torch.where(
                    sm_vm,
                    torch.nan_to_num(slow_memory_proj.play_count.to(device=device, dtype=torch.float32), nan=0.0, posinf=1e4, neginf=0.0).clamp_min(0.0),
                    torch.zeros_like(slow_memory_proj.play_count, device=device, dtype=torch.float32),
                )
                sm_w = torch.log1p(sm_pl) * sm_vm.float()
                sticky_boost = float(self.cfg.in_context_ridge_sticky_boost)
                if sticky_boost > 0.0:
                    sm_st = torch.where(
                        sm_vm,
                        torch.nan_to_num(
                            slow_memory_proj.sticky_flag.to(device=device, dtype=torch.float32),
                            nan=0.0,
                            posinf=1.0,
                            neginf=0.0,
                        ).clamp(0.0, 1.0),
                        torch.zeros_like(sm_w),
                    )
                    sm_w = sm_w * (1.0 + sticky_boost * sm_st)
                rec_boost = float(self.cfg.in_context_ridge_rec_boost)
                if rec_boost > 0.0 and slow_memory_proj.recency is not None:
                    sm_rec = torch.where(
                        sm_vm,
                        torch.nan_to_num(
                            slow_memory_proj.recency.to(device=device, dtype=torch.float32),
                            nan=0.0,
                            posinf=1.0,
                            neginf=0.0,
                        ).clamp(0.0, 1.0),
                        torch.zeros_like(sm_w),
                    )
                    sm_w = sm_w * (1.0 + rec_boost * sm_rec.pow(float(self.cfg.in_context_ridge_rec_pow)))
                sm_w_sum = sm_w.sum(dim=-1, keepdim=True)
                sm_asp = torch.where(
                    sm_vm[:, :, None, None],
                    torch.nan_to_num(slow_memory_proj.aspects.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0),
                    torch.zeros_like(slow_memory_proj.aspects, device=device, dtype=torch.float32),
                )
                if bool(self.cfg.in_context_ridge_enabled) and self.raw_ridge_lam is not None:
                    # P0-4: Execute entire dedup + Gram + symmetrization + SPD solve in strict FP32
                    # outside bf16 autocast so high-play-count histories never lose SPD or crash!
                    amp_dev_r = (
                        "cuda"
                        if device.type == "cuda"
                        else ("xla" if device.type == "xla" else ("tpu" if device.type == "tpu" else "cpu"))
                    )
                    with torch.amp.autocast(device_type=amp_dev_r, enabled=False):
                        sm_asp_f = sm_asp.float()
                        sm_w_f = sm_w.float()
                        L_u = sm_vm.float().sum(dim=-1)  # (B,) valid unique slow history count
                        # #1026 P0-2: memory-bounded chunked ridge for full-history l_slow (e.g. 4096).
                        # When L_slow > in_context_ridge_chunk_l > 0, pad L to a static multiple of the
                        # block size (padded slots are invalid + zero-weight => exactly neutral) and
                        # accumulate the dedup similarity and the Gram/RHS in L-blocks, bounding peak
                        # memory to O(B * chunk_l * (M*Da + L)) instead of naive O(B * L^2 + B * M * L * Da).
                        # L_u / sm_w_sum are computed BEFORE padding, so invalid pad slots never count.
                        chunk_l = int(self.cfg.in_context_ridge_chunk_l)
                        L_slow = int(sm_asp_f.shape[1])
                        use_chunked_ridge = chunk_l > 0 and L_slow > chunk_l
                        if use_chunked_ridge:
                            n_blocks = (L_slow + chunk_l - 1) // chunk_l
                            L_pad = n_blocks * chunk_l
                            if L_pad > L_slow:
                                pad_l = L_pad - L_slow
                                sm_asp_f = torch.cat([sm_asp_f, sm_asp_f.new_zeros((B, pad_l, *sm_asp_f.shape[2:]))], dim=1)
                                sm_w_f = torch.cat([sm_w_f, sm_w_f.new_zeros((B, pad_l))], dim=1)
                                sm_vm = torch.cat([sm_vm, torch.zeros((B, pad_l), device=sm_vm.device, dtype=torch.bool)], dim=1)
                        # Pure-audio redundancy de-duplication over user's own history (zero artist_id!)
                        dedup_a = float(self.cfg.in_context_ridge_dedup_alpha)
                        if dedup_a > 0.0:
                            if use_chunked_ridge:
                                # Blocked dedup over (query-block x key-block) tiles so the (B, L, L)
                                # similarity matrix is never materialized. Row-wise L2 normalization is
                                # block-invariant, so per-block _safe_l2_normalize matches the naive path.
                                L_cur = int(sm_asp_f.shape[1])
                                h_blocks = [
                                    _safe_l2_normalize(sm_asp_f[:, b0:b0 + chunk_l].reshape(B, chunk_l, -1), dim=-1)
                                    for b0 in range(0, L_cur, chunk_l)
                                ]
                                vm_f = sm_vm.float()
                                n_sim_blocks: list[torch.Tensor] = []
                                for qi, h_q in enumerate(h_blocks):
                                    acc = sm_asp_f.new_zeros((B, int(h_q.shape[1])))
                                    for ki, h_k in enumerate(h_blocks):
                                        k0 = ki * chunk_l
                                        sim_blk = torch.bmm(h_q, h_k.transpose(1, 2))  # (B, chunk_l, chunk_l)
                                        acc = acc + (F.relu(sim_blk - 0.30) * vm_f[:, k0:k0 + int(h_k.shape[1])].unsqueeze(1)).sum(dim=-1)
                                    n_sim_blocks.append(acc)
                                n_sim = torch.cat(n_sim_blocks, dim=1).clamp_min(1.0)
                                sm_w_eff = sm_w_f / n_sim.pow(dedup_a)
                            else:
                                h_flat = _safe_l2_normalize(sm_asp_f.reshape(B, sm_asp_f.shape[1], -1), dim=-1)
                                sim_hh = torch.bmm(h_flat, h_flat.transpose(1, 2))
                                n_sim = (F.relu(sim_hh - 0.30) * sm_vm.float().unsqueeze(1)).sum(dim=-1).clamp_min(1.0)
                                sm_w_eff = sm_w_f / n_sim.pow(dedup_a)
                        else:
                            sm_w_eff = sm_w_f
                        use_bilevel_scale = (
                            (self.raw_ridge_bg is not None)
                            or bool(self.cfg.in_context_ridge_adaptive_lam)
                            or bool(self.cfg.in_context_ridge_neg_enabled)
                        )
                        if use_bilevel_scale:
                            # Mean-normalize positive weights over valid slots so sum(wr) == L_u (unified_v3.py:828)
                            w_mean = sm_w_eff.sum(dim=-1, keepdim=True) / L_u.unsqueeze(-1).clamp_min(1.0)
                            sm_w_eff = torch.where(
                                sm_vm & (w_mean > 1e-8),
                                sm_w_eff / w_mean.clamp_min(1e-8),
                                torch.zeros_like(sm_w_eff),
                            )
                        # Exact differentiable primal per-aspect BiLevel-CatRidge with A1 diagonal aspect metric:
                        # (H_m^T W H_m + (bg_a * L_u) G_m + alpha_n H_nm^T W_n H_nm + lam_a(L_u) I)^{-1}
                        #   * (H_m^T w - alpha_n * target_n * H_nm^T w_n), then map back by * s_a.
                        Da_r = int(self.cfg.d_aspect)
                        M_r = int(self.cfg.n_aspects)
                        if self.ridge_aspect_metric_log is not None:
                            s_a = torch.exp(0.5 * self.ridge_aspect_metric_log.float().clamp(-2.0, 2.0)).view(
                                1, 1, M_r, Da_r
                            )
                        else:
                            s_a = sm_asp_f.new_ones((1, 1, M_r, Da_r))
                        s_bm = s_a.permute(0, 2, 1, 3)  # (1, M_r, 1, Da_r)
                        if use_chunked_ridge:
                            # Blocked Gram/RHS accumulation over L. Partial block matmuls stay fp32
                            # (BLAS/MXU path) and are summed in fp64, so the only difference vs the
                            # naive full-L matmul is fp32 summation order INSIDE each block matmul.
                            L_cur = int(sm_asp_f.shape[1])
                            A_acc: torch.Tensor | None = None
                            rhs_acc: torch.Tensor | None = None
                            for b0 in range(0, L_cur, chunk_l):
                                b1 = min(b0 + chunk_l, L_cur)
                                h_blk = sm_asp_f[:, b0:b1].permute(0, 2, 1, 3) * s_bm  # (B, M_r, blk, Da_r)
                                hw_blk = h_blk * sm_w_eff[:, None, b0:b1, None]
                                A_blk = torch.matmul(hw_blk.transpose(-2, -1), h_blk).double()
                                rhs_blk = hw_blk.sum(dim=2).unsqueeze(-1).double()
                                A_acc = A_blk if A_acc is None else A_acc + A_blk
                                rhs_acc = rhs_blk if rhs_acc is None else rhs_acc + rhs_blk
                            assert A_acc is not None and rhs_acc is not None
                            A_raw = A_acc.float()
                            rhs_r = rhs_acc.float()
                        else:
                            # Native BLAS/MXU batched matmul: (B, M_r, Da_r, L) @ (B, M_r, L, Da_r) -> (B, M_r, Da_r, Da_r)
                            h_bml = sm_asp_f.permute(0, 2, 1, 3) * s_bm  # (B, M_r, L_slow, Da_r)
                            hw_bml = h_bml * sm_w_eff[:, None, :, None]
                            A_raw = torch.matmul(hw_bml.transpose(-2, -1), h_bml)
                            rhs_r = hw_bml.sum(dim=2).unsqueeze(-1)

                        # 1. Missing catalog background Gram `(bg_a * L_u) * G_all` (unified_v3.py:760)
                        if self.raw_ridge_bg is not None:
                            bg_a = F.softplus(self.raw_ridge_bg.float()).clamp(max=20.0).view(1, M_r, 1, 1)
                            s_1 = s_a.squeeze(1)  # (1, M_r, Da_r)
                            # Clone buffer snapshot so subsequent EMA updates cannot invalidate pending autograd graphs
                            G_m = self.catalog_bg_gram.detach().clone().float().unsqueeze(0) * (
                                s_1.unsqueeze(-1) * s_1.unsqueeze(-2)
                            )
                            A_raw = A_raw + (L_u.view(B, 1, 1, 1) * bg_a) * G_m

                        # 2. Closed-form negative skip (Tier -2 + causal masked is_skip_proxy) term (unified_v3.py:762)
                        if (
                            bool(self.cfg.in_context_ridge_neg_enabled)
                            and self.raw_ridge_neg_alpha is not None
                            and self.raw_ridge_neg_target is not None
                        ):
                            neg_m_r = hm & (tier == ENGAGEMENT_TIER_SKIP)
                            if eng.is_skip_proxy is not None:
                                sp_c = torch.nan_to_num(
                                    eng.is_skip_proxy.to(device=device, dtype=torch.float32),
                                    nan=0.0,
                                    posinf=0.0,
                                    neginf=0.0,
                                ).clamp(0.0, 1.0)
                                sp_causal_r = _mask_last_valid_position(sp_c, hm)
                                neg_m_r = neg_m_r | (hm & (sp_causal_r >= 0.5))
                            nw_r = neg_m_r.float()  # (B, L_fast)
                            neg_alpha = F.softplus(self.raw_ridge_neg_alpha.float()).clamp(max=4.0)
                            neg_target = F.softplus(self.raw_ridge_neg_target.float()).clamp(max=4.0)
                            hn_bml = hist_aspects.float().permute(0, 2, 1, 3) * s_bm  # (B, M_r, L_fast, Da_r)
                            hn_w_bml = hn_bml * (neg_alpha * nw_r)[:, None, :, None]
                            A_raw = A_raw + torch.matmul(hn_w_bml.transpose(-2, -1), hn_bml)
                            rhs_r = rhs_r - (neg_target * hn_w_bml).sum(dim=2).unsqueeze(-1)

                        # 3. Length-adaptive regularization lam_a(L_u) (matching unified_v3.py compute_adaptive_eb_params)
                        base_lam_a = (F.softplus(self.raw_ridge_lam.float()) + 1.0).view(1, M_r, 1, 1)
                        if bool(self.cfg.in_context_ridge_adaptive_lam):
                            ref_l = max(float(self.cfg.in_context_ridge_lam_ref_len), 1.0)
                            w_light = ref_l / (ref_l + L_u.clamp_min(1.0))  # (B,)
                            lam_l = float(self.cfg.in_context_ridge_lam_light)
                            lam_h = float(self.cfg.in_context_ridge_lam_heavy)
                            scale_l = (lam_h + (lam_l - lam_h) * w_light) / 10.0  # (B,)
                            lam_a = (base_lam_a * scale_l.view(B, 1, 1, 1)).clamp_min(1.0)
                        else:
                            lam_a = base_lam_a

                        eye_r = torch.eye(Da_r, device=device, dtype=torch.float32).view(1, 1, Da_r, Da_r)
                        A_r = 0.5 * (A_raw + A_raw.transpose(-1, -2)) + lam_a * eye_r
                        self._ridge_pcg_status.clear()
                        sol_m = solve_spd_ridge(
                            A_r,
                            rhs_r,
                            device=device,
                            status_out=self._ridge_pcg_status,
                        ).squeeze(-1)
                        sol_r = sol_m * s_a.squeeze(1)

                        # 4. Preserve per-aspect SNR scales (stop blindly L2-normalizing sol_r!)
                        if bool(self.cfg.in_context_ridge_preserve_snr):
                            if self.raw_ridge_aspect_scale is not None:
                                gamma_a = F.softplus(self.raw_ridge_aspect_scale.float()).clamp(0.05, 8.0).view(1, M_r, 1)
                                sol_scaled = sol_r * gamma_a
                            else:
                                sol_scaled = sol_r
                            act_a = sm_asp_f.new_ones((1, M_r))
                            if pure_audio_only:
                                td_m = torch.zeros((1, M_r), device=device, dtype=torch.bool)
                                td_m[0, self.cfg.taste_direct_index] = True
                                act_a = act_a.masked_fill(td_m, 0.0)
                                sol_scaled = sol_scaled * act_a.unsqueeze(-1)
                            n_act_a = act_a.sum().clamp_min(1.0)
                            # Single per-user RMS across active aspects preserves exact relative per-aspect SNR ratios!
                            # Fail-closed (Audit #2 B3): preserve NaN/Inf sentinels from diverged PCG solves!
                            sq_norms = sol_scaled.pow(2).sum(dim=-1)  # (B, M_r)
                            rms_u = torch.sqrt((sq_norms * act_a).sum(dim=-1, keepdim=True) / n_act_a + 1e-12)  # (B, 1)
                            sol_finite = torch.isfinite(sol_scaled).all(dim=(-2, -1), keepdim=True)
                            normed_sol = torch.where(
                                rms_u.unsqueeze(-1) > 1e-6,
                                sol_scaled / rms_u.unsqueeze(-1).clamp_min(1e-6),
                                torch.zeros_like(sol_scaled),
                            )
                            q_slow_base = torch.where(sol_finite, normed_sol, sol_scaled)
                        else:
                            q_slow_base = _safe_l2_normalize(sol_r, dim=-1)
                else:
                    sm_w_norm = sm_w / sm_w_sum.clamp_min(1e-6)
                    q_slow_base = _safe_l2_normalize(torch.einsum("bs,bsad->bad", sm_w_norm, sm_asp), dim=-1)
                has_slow_base = sm_w_sum.squeeze(-1) > 1e-6
            else:
                q_slow_base = torch.zeros((B, self.cfg.n_aspects, self.cfg.d_aspect), device=device, dtype=torch.float32)
                has_slow_base = torch.zeros((B,), device=device, dtype=torch.bool)
            # Fallback from fast positive history with sublinear repeat de-weighting
            fh_w = eff_hist_mask.float()
            fh_w_norm = fh_w / fh_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            q_fast_base = _safe_l2_normalize(torch.einsum("bl,blad->bad", fh_w_norm, hist_aspects.float()), dim=-1)
            q_base_cent = torch.where(has_slow_base[:, None, None], q_slow_base, q_fast_base).to(dtype=dtype)
        else:
            q_pos = q_delta
            q_base_cent = None
        if pure_audio_only:
            m_td = torch.ones((1, 1, self.cfg.n_aspects, 1), device=device, dtype=dtype)
            m_td[:, :, self.cfg.taste_direct_index, :] = 0.0
            q_pos = q_pos * m_td
            if q_base_cent is not None:
                q_base_cent = q_base_cent * m_td.squeeze(1)

        user_summary = q.mean(dim=1)  # (B, D)
        q_cent_delta = _safe_l2_normalize(
            self.pos_aspect_proj(user_summary).reshape(B, self.cfg.n_aspects, self.cfg.d_aspect),
            dim=-1,
        )
        if pure_audio_only:
            m_td_c = torch.ones((1, self.cfg.n_aspects, 1), device=device, dtype=dtype)
            m_td_c[:, self.cfg.taste_direct_index, :] = 0.0
            q_cent_delta = q_cent_delta * m_td_c
        q_arc = _safe_l2_normalize(self.arc_query_proj(user_summary), dim=-1)  # (B, Da)

        # Per-user aspect gate g_u in Delta^8 with anti-death floor & temperature (zeros aspect 7 in 0%-CF mode!)
        g_logits = self.aspect_gate_mlp(user_summary).float() / max(float(self.cfg.aspect_gate_temp), 1e-3)
        active_g = torch.ones((1, self.cfg.n_aspects), device=device, dtype=torch.float32)
        if pure_audio_only:
            td_mask = torch.zeros((1, self.cfg.n_aspects), device=device, dtype=torch.bool)
            td_mask[0, self.cfg.taste_direct_index] = True
            g_logits = g_logits.masked_fill(td_mask, -1e4)
            active_g[0, self.cfg.taste_direct_index] = 0.0
        g_soft = torch.softmax(g_logits, dim=-1)
        g_floor = float(self.cfg.aspect_gate_floor)
        if g_floor > 0.0:
            g_unif = active_g / active_g.sum(dim=-1, keepdim=True).clamp_min(1.0)
            g_u = ((1.0 - g_floor) * g_soft + g_floor * g_unif).to(dtype=dtype)
        else:
            g_u = g_soft.to(dtype=dtype)  # (B, 8)

        # Negative Skip/One-and-Done Veto Prototypes
        q_neg, w_neg, has_neg = self.skip_veto.encode_neg_prototypes(
            hist_ctx,
            hist_aspects,
            tier,
            hm,
            is_skip_proxy=eng.is_skip_proxy,
        )

        out_state: dict[str, torch.Tensor] = {
            "q_pos": q_pos,
            "g_u": g_u,
            "q_arc": q_arc,
            "q_neg": q_neg,
            "w_neg": w_neg,
            "has_neg": has_neg,
            "has_pos_history": (has_pos.squeeze(-1) | slow_has_any),
            "hist_ctx": hist_ctx,
            "slow_bank": slow_tokens,
        }
        if q_base_cent is not None:
            out_state["q_base_cent"] = q_base_cent
            out_state["q_cent_delta"] = q_cent_delta
        return out_state

    def score_candidates(
        self,
        user_state: dict[str, torch.Tensor],
        cand_audio: TrackV3Features,
        *,
        cand_r_top5: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
        apply_csls: bool | None = None,
        pure_audio_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Aspect-Routed ColBERT MaxSim + eval-only `top5_csls` + `SkipVetoHead` candidate scoring."""
        q_pos = user_state["q_pos"].float()  # (B, K_u, 8, Da)
        g_u = user_state["g_u"].float()  # (B, 8)
        q_arc = user_state["q_arc"].float()  # (B, Da)
        out_dtype = user_state["q_pos"].dtype

        c_asp = self.project_item_aspects(cand_audio.aspects, pure_audio_only=pure_audio_only).float()
        c_arc = torch.nan_to_num(cand_audio.arc_tokens.float(), nan=0.0, posinf=0.0, neginf=0.0)

        # Aspect-Routed ColBERT MaxSim: sum_{a=0..7} g_{u,a} * max_{m=1..K_u} <q_{u,m,a}, v_{c,a}>
        # w2_audit_er_11: mask zero/padded arc tokens (norm <= 1e-6) so they never pin arc_sim >= 0.0
        arc_valid = c_arc.norm(dim=-1) > 1e-6  # (C, R) or (B, C, R)
        if c_asp.ndim == 3:
            # Shared candidate pool: (C, 8, Da)
            sim_pm = torch.einsum("bmad,cad->bcma", q_pos, c_asp)  # (B, C, K_u, 8)
            arc_dots = torch.einsum("bd,crd->bcr", q_arc, c_arc)  # (B, C, R)
            arc_vm = arc_valid.unsqueeze(0)  # (1, C, R)
            has_arc = arc_vm.any(dim=-1)  # (1, C)
            arc_sim = torch.where(has_arc, arc_dots.masked_fill(~arc_vm, -1e9).max(dim=-1).values, torch.zeros_like(arc_dots[:, :, 0]))
        elif c_asp.ndim == 4:
            # Per-user candidate pool: (B, C, 8, Da)
            sim_pm = torch.einsum("bmad,bcad->bcma", q_pos, c_asp)  # (B, C, K_u, 8)
            arc_dots = torch.einsum("bd,bcrd->bcr", q_arc, c_arc)  # (B, C, R)
            has_arc = arc_valid.any(dim=-1)  # (B, C)
            arc_sim = torch.where(has_arc, arc_dots.masked_fill(~arc_valid, -1e9).max(dim=-1).values, torch.zeros_like(arc_dots[:, :, 0]))
        else:
            raise ValueError(f"cand_audio.aspects must be 3D or 4D, got {tuple(cand_audio.aspects.shape)}")

        K_u = int(sim_pm.shape[2])
        log_k_u = math.log(float(max(K_u, 1)))
        max_per_aspect: torch.Tensor | None = None
        if self.cfg.scoring_mode == "aspect_maxsim":
            if float(self.cfg.maxsim_temp) > 0.0:
                # P1: Smooth-to-sharp temperature read from 0-d device buffer (zero XLA recompiles!)
                tau = self.maxsim_temp_buf.float().clamp_min(1e-3)
                max_per_aspect = tau * (torch.logsumexp(sim_pm / tau, dim=2) - log_k_u)  # (B, C, 8)
            else:
                max_per_aspect = sim_pm.max(dim=2).values  # (B, C, 8)
            aspect_sim = (max_per_aspect * g_u.unsqueeze(1)).sum(dim=-1)  # (B, C)
        else:
            # Coherent multi-interest prototype scoring: aspect-weighted match per prototype FIRST,
            # then smooth-max across K_u prototypes (eliminates cross-prototype Frankensteining AND
            # avoids computing the unused 50.3 MB per-aspect logsumexp reduction in hybrid_coupled!).
            proto_sim = (sim_pm * g_u[:, None, None, :]).sum(dim=-1)  # (B, C, K_u)
            if float(self.cfg.maxsim_temp) > 0.0:
                tau = self.maxsim_temp_buf.float().clamp_min(1e-3)
                coupled_sim = tau * (torch.logsumexp(proto_sim / tau, dim=-1) - log_k_u)  # (B, C)
            else:
                coupled_sim = proto_sim.max(dim=-1).values  # (B, C)
            if self.cfg.scoring_mode == "coupled_maxsim" or self.hybrid_centroid_logit is None:
                aspect_sim = coupled_sim
            else:
                q_pos_mean = _safe_l2_normalize(q_pos.mean(dim=1), dim=-1)  # (B, 8, Da)
                if "q_base_cent" in user_state and self.pos_res_gate is not None:
                    res_max_c = max(0.05, min(1.0, float(self.cfg.history_anchor_res_gate_max)))
                    res_g_c = (res_max_c * torch.tanh(self.pos_res_gate.float())).view(1, self.cfg.n_aspects, 1)
                    q_cd = user_state["q_cent_delta"].float() if "q_cent_delta" in user_state else q_pos_mean
                    if bool(self.cfg.in_context_ridge_enabled) and bool(self.cfg.in_context_ridge_preserve_snr):
                        # Preserve per-aspect SNR scales computed by BiLevel-CatRidge (do NOT re-L2-normalize per aspect!)
                        q_cent = user_state["q_base_cent"].float() + res_g_c * q_cd
                    else:
                        q_cent = _safe_l2_normalize(user_state["q_base_cent"].float() + res_g_c * q_cd, dim=-1)
                else:
                    q_cent = q_pos_mean
                if c_asp.ndim == 3:
                    cent_a = torch.einsum("bad,cad->bca", q_cent, c_asp)
                else:
                    cent_a = torch.einsum("bad,bcad->bca", q_cent, c_asp)
                cent_sim = (cent_a * g_u.unsqueeze(1)).sum(dim=-1)  # (B, C)
                alpha_c = torch.sigmoid(self.hybrid_centroid_logit.float())
                aspect_sim = alpha_c * cent_sim + (1.0 - alpha_c) * coupled_sim
        arc_w = torch.tanh(self.arc_bonus_weight.float()) * 0.25  # bounded structural bonus
        sim_raw = aspect_sim + arc_w * arc_sim

        # P0-1: Disable differentiable top5_csls during training (default OFF in train, ON at eval;
        # strictly detached if explicitly enabled during training to eliminate cluster-repulsion grad!)
        use_csls = (
            bool(apply_csls)
            if apply_csls is not None
            else ((not self.training) or bool(self.cfg.apply_csls_in_train))
        )
        if not use_csls:
            r_top5 = sim_raw.new_zeros(sim_raw.shape)
            sim_csls = sim_raw
        else:
            if cand_r_top5 is not None:
                r_top5 = torch.nan_to_num(cand_r_top5.float(), nan=0.0, posinf=1.0, neginf=-1.0)
                if r_top5.ndim == 1:
                    r_top5 = r_top5.unsqueeze(0).expand_as(sim_raw)
                if cand_mask is not None:
                    cm_b = cand_mask.to(device=r_top5.device, dtype=torch.bool)
                    if cm_b.ndim == 1:
                        cm_b = cm_b.unsqueeze(0).expand_as(r_top5)
                    r_top5 = torch.where(cm_b, r_top5, torch.zeros_like(r_top5))
            else:
                c_for_csls = c_asp.detach() if (self.training and bool(self.cfg.detach_csls_in_train)) else c_asp
                r_c = compute_static_top5_csls_hubness(c_for_csls, k=self.cfg.csls_k, cand_mask=cand_mask)
                r_top5 = r_c.unsqueeze(0).expand_as(sim_raw) if r_c.ndim == 1 else r_c
            if self.training and bool(self.cfg.detach_csls_in_train):
                r_top5 = r_top5.detach()
            sim_csls = sim_raw - self.csls_alpha.detach() * r_top5

        # Bounded non-positive SkipVetoHead penalty (strictly Tier -2 only)
        veto, neg_match = self.skip_veto.compute_veto(
            user_state["q_neg"],
            user_state["w_neg"],
            user_state["has_neg"],
            user_state["g_u"],
            c_asp.to(dtype=out_dtype),
        )

        # P1: temperature is frozen to 1.0 in training (post-hoc val calibration only); single bounded logit_scale <= 32
        logits = (self.logit_scale / self.temperature.detach()) * sim_csls + veto.float()
        out_dict: dict[str, torch.Tensor] = {
            "logits": logits.to(dtype=out_dtype),
            "sim_raw": sim_raw.to(dtype=out_dtype),
            "r_top5": r_top5.to(dtype=out_dtype),
            "veto": veto,
            "neg_match": neg_match,
            "sim_pm": sim_pm.to(dtype=out_dtype),
        }
        if max_per_aspect is not None:
            out_dict["max_per_aspect"] = max_per_aspect.to(dtype=out_dtype)
        return out_dict

    def forward(
        self,
        hist_audio: TrackV3Features,
        eng: GradedEngagement,
        hist_mask: torch.Tensor,
        cand_audio: TrackV3Features,
        *,
        slow_memory: SlowMemoryInput | None = None,
        cand_r_top5: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
        apply_csls: bool | None = None,
        pure_audio_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        # Online XLA-safe EMA update of catalog background Gram G_all during active training steps
        # (never mutates EMA buffer under eval() or torch.no_grad() diagnostic probes!)
        if (
            self.training
            and torch.is_grad_enabled()
            and bool(self.cfg.in_context_ridge_enabled)
            and self.raw_ridge_bg is not None
        ):
            self.update_catalog_bg_gram(
                cand_audio.aspects,
                valid_mask=cand_mask,
                project=True,
            )
        user_state = self.encode_user_state(
            hist_audio,
            eng,
            hist_mask,
            slow_memory=slow_memory,
            pure_audio_only=pure_audio_only,
        )
        scored = self.score_candidates(
            user_state,
            cand_audio,
            cand_r_top5=cand_r_top5,
            cand_mask=cand_mask,
            apply_csls=apply_csls,
            pure_audio_only=pure_audio_only,
        )
        return {**user_state, **scored}


@torch.no_grad()
def fuse_item_projection_into_encoder(
    encoder_v3: Any,
    audio_hstu: AudioHSTUColBERT,
    *,
    extra_rotations: torch.Tensor | None = None,
    extra_mean_shift: torch.Tensor | None = None,
    reset_hstu_proj: bool = True,
) -> dict[str, Any]:
    """Mathematically fold `AudioHSTU-ColBERT`'s linear `W_item_a` (and optional strictly linear `R_a`) into `EncoderV3`.

    Computes `W_head_a' = W_item_a @ R_a @ W_head_a` directly on `encoder_v3.agg_net.final_aspect_proj`
    (zero extra runtime layer!) and resets `audio_hstu.item_aspect_proj` to exact identity `I` when
    `reset_hstu_proj=True`.

    P0-5 Affine Safety Contract:
      - `extra_rotations` MUST be strictly linear (zero bias, e.g. orthogonal Procrustes / linear whitening matrix).
      - `PCAWhitener` affine mean centering (`-mu` when `mu != 0`) CANNOT be folded into a zero-bias linear
        matrix before `L2Norm` and MUST remain explicit at eval/serving. Passing a non-zero `extra_mean_shift`
        fails closed with `ValueError`.
    """
    if extra_mean_shift is not None:
        mu_f = extra_mean_shift.detach().float()
        if not bool(torch.isfinite(mu_f).all().item()):
            raise ValueError("extra_mean_shift contains non-finite values")
        if float(mu_f.abs().max().item()) > 0.0:
            raise ValueError(
                "FAIL-CLOSED (P0-5): Cannot fold non-zero affine mean shift (-mu) into zero-bias linear "
                "final_aspect_proj; keep PCAWhitener affine centering explicit at eval/serving!"
            )
    w_head = encoder_v3.agg_net.final_aspect_proj
    w_item = audio_hstu.item_aspect_proj
    if tuple(w_head.shape) != tuple(w_item.shape):
        raise ValueError(
            f"Shape mismatch between encoder final_aspect_proj {tuple(w_head.shape)} and "
            f"audio_hstu item_aspect_proj {tuple(w_item.shape)}"
        )
    M, Da, _ = w_head.shape
    w_i_f = w_item.detach().to(device=w_head.device, dtype=torch.float32)

    if extra_rotations is not None:
        r_f = extra_rotations.detach().to(device=w_head.device, dtype=torch.float32)
        if tuple(r_f.shape) != (M, Da, Da):
            raise ValueError(f"extra_rotations shape must be {(M, Da, Da)}, got {tuple(r_f.shape)}")
        if not bool(torch.isfinite(r_f).all().item()):
            raise ValueError("extra_rotations contains non-finite values")
        w_eff = torch.bmm(w_i_f, r_f)
    else:
        w_eff = w_i_f

    # P0-1: When EncoderV3 has frozen P0-1 affine ZCA enabled (applied AFTER final_aspect_proj + L2Norm),
    # W_item_a acts AFTER ZCA: L2Norm(W_item @ L2Norm((x - mu) @ W_zca)) == L2Norm((x - mu) @ (W_zca @ W_item^T)).
    # Folding into aspect_zca_mat preserves exact step-0 handoff parity (max|d_logits| < 1e-5)!
    has_zca = bool(getattr(encoder_v3, "has_aspect_zca", lambda: False)())
    if has_zca:
        w_zca = encoder_v3.agg_net.aspect_zca_mat
        combined = torch.bmm(w_zca.detach().float(), w_eff.transpose(-1, -2))
        if not bool(torch.isfinite(combined).all().item()):
            raise ValueError("Fused ZCA projection contains non-finite values")
        w_zca.copy_(combined.to(dtype=w_zca.dtype))
        fused_target = "aspect_zca_mat"
    else:
        w_h_f = w_head.detach().float()
        combined = torch.bmm(w_eff, w_h_f)
        if not bool(torch.isfinite(combined).all().item()):
            raise ValueError("Fused projection contains non-finite values")
        w_head.copy_(combined.to(dtype=w_head.dtype))
        fused_target = "final_aspect_proj"

    if reset_hstu_proj:
        eye = torch.eye(Da, device=w_item.device, dtype=w_item.dtype).unsqueeze(0).expand(M, Da, Da)
        w_item.copy_(eye)
        audio_hstu._identity_proj_version = int(w_item._version)

    return {
        "n_aspects": int(M),
        "d_aspect": int(Da),
        "used_extra_rotations": extra_rotations is not None,
        "reset_hstu_proj": bool(reset_hstu_proj),
        "fused_target": fused_target,
    }
