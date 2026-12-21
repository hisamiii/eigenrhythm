"""Strictly-causal per-user test-time training (TTT) & skip-steering taste adapter.

Standalone additive module implementing three fast, vectorized, CPU/ROCm-eager-safe
per-user adaptation layers over multi-view frozen track embeddings
(`mulan`, `clap2`, `clap2_l`, `mert`, `stems`, optional `cf`):

  - Variant A (`ttt_aspect_ridge` / `ttt_aspect_logreg`):
      Strictly causal prefix self-supervision (`prefix[0..t-1] -> prefix[t]` vs fixed
      in-catalog random negatives) optimizing per-user positive simplex aspect weights
      `w_u` with shrinkage toward global prior `w_0` (inactive / CF views strictly `0.0`
      in `0%-CF` mode).
  - Variant B (`ttt_lowrank_proj`):
      1-to-3 step TTT-Linear / residual metric adapter learning a damped diagonal +
      low-rank residual projection `d_u` and `Delta_W_u = B_u A_u` in the user's causal
      prefix subspace on next-track InfoNCE transitions, with smooth short-history
      shrinkage so 0/1-play users fall back cleanly to the global prior.
  - Variant C (`causal_skip_ortho_steer`):
      Ridge-damped negative-skip subspace projection
      `q_steered = q_u - alpha * proj(S_skip)` built strictly from causal prefix skips
      at `t < T_cut - 1` (never inspecting the `last_valid` step `t == T_cut - 1` or
      any future event `t >= T_cut`).

Causality & zero-leakage contract:
  - All adaptation methods immediately slice inputs to `[:T_cut]` via
    `_slice_strictly_causal_prefix(...)`.
  - Skip masks are additionally restricted to `[:max(0, T_cut - 1)]` so perturbing
    `t == T_cut - 1` skip labels or any `t >= T_cut` track/weight/skip produces exact
    `0.0` change in every adapted parameter and output score.
  - Negative banks for prefix self-supervision are drawn deterministically from a fixed
    seed over the global catalog (never from candidate pools or test targets).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch

VIEW_ORDER: tuple[str, ...] = ("mulan", "clap2", "clap2_l", "mert", "stems", "cf")

_NPZ_VIEW_MAP: dict[str, str] = {
    "mulan": "mulan_emb",
    "clap2": "clap2_emb",
    "clap2_l": "clap2_l_emb",
    "mert": "mert_emb",
    "cf": "cf_emb",
}

AspectSolver = Literal["ridge", "logreg"]
LowRankSolver = Literal["ridge", "sgd", "adam"]


def _l2_normalize_torch(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    denom = x.norm(dim=-1, keepdim=True).clamp_min(eps)
    out = x / denom
    # preserve exact zero vectors without NaN
    zero_mask = x.norm(dim=-1, keepdim=True) <= eps
    return torch.where(zero_mask, torch.zeros_like(out), out)


def _assert_finite_tensor(t: torch.Tensor, label: str) -> None:
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"Non-finite values detected in {label}")


def _thin_right_svd_fast(mat: torch.Tensor, max_rank: int, sv_thresh: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-`max_rank` singular values and right singular vectors `(D, r)` of `mat` `(L, D)`.

    Uses exact `L x L` Gram eigendecomposition when `L * 2 < D`, avoiding full `(L, D)` SVD
    overhead on wide embeddings (`D=4032`, `L<=128`) while staying exact and eager-safe.
    """
    L, D = int(mat.shape[0]), int(mat.shape[1])
    r_req = min(max(0, int(max_rank)), L, D)
    if r_req == 0:
        return (
            torch.zeros((0,), dtype=mat.dtype, device=mat.device),
            torch.zeros((D, 0), dtype=mat.dtype, device=mat.device),
        )
    if L * 2 < D:
        gram = mat @ mat.T  # (L, L) symmetric PSD
        # Symmetrize defensively against fp32 rounding
        gram = 0.5 * (gram + gram.T)
        evals, evecs = torch.linalg.eigh(gram)
        # Descending order
        evals = torch.flip(evals, dims=(0,))[:r_req]
        evecs = torch.flip(evecs, dims=(1,))[:, :r_req]
        sv = torch.sqrt(evals.clamp_min(0.0))
        keep = sv > float(sv_thresh)
        if not bool(keep.any()):
            return (
                torch.zeros((0,), dtype=mat.dtype, device=mat.device),
                torch.zeros((D, 0), dtype=mat.dtype, device=mat.device),
            )
        sv_k = sv[keep]
        u_k = evecs[:, keep]
        V_k = (mat.T @ (u_k / sv_k[None, :])).contiguous()
        # Orthonormalize defensively when near-degenerate singular values occur
        if int(V_k.shape[1]) > 1:
            V_k, _ = torch.linalg.qr(V_k, mode="reduced")
        return sv_k, V_k

    _, sv, vh = torch.linalg.svd(mat, full_matrices=False)
    sv = sv[:r_req]
    vh = vh[:r_req]
    keep = sv > float(sv_thresh)
    if not bool(keep.any()):
        return (
            torch.zeros((0,), dtype=mat.dtype, device=mat.device),
            torch.zeros((D, 0), dtype=mat.dtype, device=mat.device),
        )
    return sv[keep], vh[keep].T.contiguous()


def _project_simplex_active(v: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection onto the probability simplex over `active_mask` entries."""
    out = torch.zeros_like(v)
    idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return out
    a = v[idx]
    if idx.numel() == 1:
        out[idx[0]] = 1.0
        return out
    u, _ = torch.sort(a, descending=True)
    cssv = torch.cumsum(u, dim=0) - 1.0
    ind = torch.arange(1, a.numel() + 1, device=a.device, dtype=a.dtype)
    cond = u - cssv / ind > 0
    if bool(cond.any()):
        rho = int(torch.nonzero(cond, as_tuple=False)[-1].item())
        theta = cssv[rho] / float(rho + 1)
    else:
        theta = (a.sum() - 1.0) / float(a.numel())
    proj = (a - theta).clamp_min(0.0)
    s = proj.sum()
    if float(s.item()) <= 0.0:
        proj = torch.full_like(proj, 1.0 / float(idx.numel()))
    else:
        proj = proj / s
    out[idx] = proj
    return out


def _slice_strictly_causal_prefix(
    prefix_items: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    n_catalog: int,
    cutoff: int | None = None,
    prefix_weights: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    prefix_skip_mask: Sequence[bool] | np.ndarray | torch.Tensor | None = None,
    max_history: int | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Slice raw user sequence strictly to `[:T_cut]` and skip mask strictly to `[:max(0, T_cut - 1)]`.

    Returns:
      `(items_t, weights_t, skip_mask_t, t_cut)` where:
        - `items_t`: int64 `(L,)` valid catalog indices from `t < T_cut`
        - `weights_t`: float32 `(L,)` finite non-negative engagement weights
        - `skip_mask_t`: bool `(L,)` where index `L - 1` (i.e. `t == T_cut - 1`, `last_valid`)
          is ALWAYS forced to `False` so perturbing the `last_valid` skip label has exact `0.0` effect.
        - `t_cut`: effective causal cutoff length used before filtering invalid IDs.
    """
    if isinstance(prefix_items, torch.Tensor):
        items_raw = prefix_items.detach().to(dtype=torch.int64, device=device)
    else:
        items_raw = torch.as_tensor(np.asarray(prefix_items, dtype=np.int64), dtype=torch.int64, device=device)
    if items_raw.ndim != 1:
        raise ValueError(f"prefix_items must be 1D, got shape {tuple(items_raw.shape)}")

    seq_len = int(items_raw.shape[0])
    t_cut = seq_len if cutoff is None else max(0, min(int(cutoff), seq_len))

    # Hard causal boundary: NEVER read indices >= t_cut
    items_cut = items_raw[:t_cut]

    if prefix_weights is None:
        weights_cut = torch.ones((t_cut,), dtype=torch.float32, device=device)
    else:
        if isinstance(prefix_weights, torch.Tensor):
            w_all = prefix_weights.detach().to(dtype=torch.float32, device=device)
        else:
            w_all = torch.as_tensor(np.asarray(prefix_weights, dtype=np.float32), dtype=torch.float32, device=device)
        if int(w_all.shape[0]) < t_cut:
            raise ValueError(f"prefix_weights length ({int(w_all.shape[0])}) < cutoff ({t_cut})")
        weights_cut = w_all[:t_cut]
        _assert_finite_tensor(weights_cut, "prefix_weights[:cutoff]")
        weights_cut = weights_cut.clamp_min(0.0)

    # Hard skip causality boundary: copy up to t_cut, filter invalid IDs FIRST,
    # and THEN force the actual last VALID element's skip label to False.
    # (Zeroing before filtering leaks last_valid when trailing -1 padding exists!)
    skip_cut = torch.zeros((t_cut,), dtype=torch.bool, device=device)
    if prefix_skip_mask is not None and t_cut > 1:
        if isinstance(prefix_skip_mask, torch.Tensor):
            s_all = prefix_skip_mask.detach().to(dtype=torch.bool, device=device)
        else:
            s_all = torch.as_tensor(np.asarray(prefix_skip_mask, dtype=bool), dtype=torch.bool, device=device)
        if int(s_all.shape[0]) < t_cut - 1:
            raise ValueError(f"prefix_skip_mask length ({int(s_all.shape[0])}) < cutoff - 1 ({t_cut - 1})")
        copy_n = min(int(s_all.shape[0]), t_cut)
        skip_cut[:copy_n] = s_all[:copy_n]

    # Filter out-of-range padding IDs while preserving causal order
    valid = (items_cut >= 0) & (items_cut < int(n_catalog))
    items_v = items_cut[valid]
    weights_v = weights_cut[valid]
    skip_v = skip_cut[valid]

    # Guarantee the last VALID element (last_valid) NEVER exposes its skip label
    if int(skip_v.shape[0]) > 0:
        skip_v = skip_v.clone()
        skip_v[-1] = False

    if max_history is not None and int(max_history) > 0 and int(items_v.shape[0]) > int(max_history):
        mh = int(max_history)
        items_v = items_v[-mh:]
        weights_v = weights_v[-mh:]
        skip_v = skip_v[-mh:]

    return items_v, weights_v, skip_v, t_cut


@dataclass(frozen=True)
class MultiViewTrackBank:
    """Normalized multi-view track embedding bank aligned on `[0..n_items-1]`.

    Each entry in `views` is a float32 tensor of shape `(n_items, dim_v)`.
    In `0%-CF` mode (`include_cf=False`), `"cf"` is excluded completely from `views`
    and `active_names`.
    """

    views: dict[str, torch.Tensor]
    include_cf: bool = True
    view_order: tuple[str, ...] = field(default_factory=lambda: VIEW_ORDER)

    def __post_init__(self) -> None:
        if not self.views:
            raise ValueError("MultiViewTrackBank requires at least one view")
        n_items: int | None = None
        ref_dev: torch.device | None = None
        for name, mat in self.views.items():
            if not isinstance(mat, torch.Tensor) or mat.ndim != 2:
                raise ValueError(f"View {name!r} must be a 2D torch.Tensor")
            _assert_finite_tensor(mat, f"MultiViewTrackBank.views[{name!r}]")
            if n_items is None:
                n_items = int(mat.shape[0])
                ref_dev = mat.device
            else:
                if int(mat.shape[0]) != n_items:
                    raise ValueError(f"View {name!r} row count {int(mat.shape[0])} != {n_items}")
                if mat.device != ref_dev:
                    raise ValueError(f"View {name!r} device {mat.device} != {ref_dev}")
        if not self.include_cf and "cf" in self.views:
            raise ValueError("include_cf=False forbids 'cf' inside MultiViewTrackBank.views")

    @property
    def n_items(self) -> int:
        first = next(iter(self.views.values()))
        return int(first.shape[0])

    @property
    def device(self) -> torch.device:
        return next(iter(self.views.values())).device

    @property
    def active_names(self) -> tuple[str, ...]:
        ordered = [name for name in self.view_order if name in self.views]
        extras = [name for name in self.views if name not in self.view_order]
        return tuple(ordered + sorted(extras))

    @property
    def view_dims(self) -> dict[str, int]:
        return {name: int(self.views[name].shape[1]) for name in self.active_names}

    @property
    def total_dim(self) -> int:
        return sum(self.view_dims.values())

    def to(self, device: torch.device | str) -> MultiViewTrackBank:
        dev = torch.device(device)
        return MultiViewTrackBank(
            views={k: v.to(device=dev, dtype=torch.float32) for k, v in self.views.items()},
            include_cf=self.include_cf,
            view_order=self.view_order,
        )

    def without_cf(self) -> MultiViewTrackBank:
        if not self.include_cf and "cf" not in self.views:
            return self
        return MultiViewTrackBank(
            views={k: v for k, v in self.views.items() if k != "cf"},
            include_cf=False,
            view_order=self.view_order,
        )

    def default_prior_weights(self, prior: Mapping[str, float] | None = None) -> torch.Tensor:
        """Return normalized non-negative global prior `w_0` over `active_names`."""
        names = self.active_names
        vals = []
        for name in names:
            if name == "cf" and not self.include_cf:
                vals.append(0.0)
            elif prior is not None:
                vals.append(max(0.0, float(prior.get(name, 0.0))))
            else:
                vals.append(1.0)
        w = torch.tensor(vals, dtype=torch.float32, device=self.device)
        s = float(w.sum().item())
        if s <= 0.0:
            w = torch.full_like(w, 1.0 / float(len(names)))
        else:
            w = w / s
        return w

    def stacked_weighted_catalog(self, weights: torch.Tensor) -> torch.Tensor:
        """Build `(n_items, total_dim)` concatenation where view `v` is scaled by `sqrt(w_v)`.

        For unit-norm per-view vectors `e_v`, `<z_a, z_b> = sum_v w_v <e_v[a], e_v[b]>`.
        """
        names = self.active_names
        if weights.numel() != len(names):
            raise ValueError(f"weights length {weights.numel()} != active views {len(names)}")
        parts = []
        for i, name in enumerate(names):
            scale = float(max(0.0, weights[i].item())) ** 0.5
            parts.append(self.views[name] * scale)
        return torch.cat(parts, dim=-1)

    def gather_weighted(self, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Gather `(..., total_dim)` weighted concatenated embeddings for `indices`."""
        names = self.active_names
        if weights.numel() != len(names):
            raise ValueError(f"weights length {weights.numel()} != active views {len(names)}")
        parts = []
        for i, name in enumerate(names):
            scale = float(max(0.0, weights[i].item())) ** 0.5
            parts.append(self.views[name][indices] * scale)
        return torch.cat(parts, dim=-1)

    @classmethod
    def from_dict(
        cls,
        raw_views: Mapping[str, np.ndarray | torch.Tensor],
        *,
        include_cf: bool = True,
        normalize: bool = True,
        device: torch.device | str = "cpu",
    ) -> MultiViewTrackBank:
        dev = torch.device(device)
        views: dict[str, torch.Tensor] = {}
        for name, arr in raw_views.items():
            if name == "cf" and not include_cf:
                continue
            if isinstance(arr, torch.Tensor):
                t = arr.detach().to(device=dev, dtype=torch.float32)
            else:
                t = torch.as_tensor(np.asarray(arr, dtype=np.float32), device=dev, dtype=torch.float32)
            if t.ndim != 2:
                raise ValueError(f"View {name!r} must be 2D, got {tuple(t.shape)}")
            _assert_finite_tensor(t, f"raw_views[{name!r}]")
            if normalize:
                t = _l2_normalize_torch(t)
            views[name] = t
        return cls(views=views, include_cf=include_cf)

    @classmethod
    def from_eval_emb_npz(
        cls,
        npz_path: str | Path,
        *,
        include_cf: bool = True,
        center_views: bool = True,
        device: torch.device | str = "cpu",
        views_to_load: Sequence[str] | None = None,
    ) -> MultiViewTrackBank:
        """Load frozen `eval_emb_cache_v2` `.npz` (`mulan`, `clap2`, `clap2_l`, `mert`, `stems`, optional `cf`)."""
        p = Path(npz_path)
        if not p.is_file():
            raise FileNotFoundError(f"Embedding cache not found: {p}")
        want = tuple(views_to_load) if views_to_load is not None else VIEW_ORDER
        dev = torch.device(device)
        loaded: dict[str, torch.Tensor] = {}
        with np.load(p, allow_pickle=False) as d:
            available = set(d.files)
            for name in want:
                if name == "cf" and not include_cf:
                    continue
                if name == "stems":
                    if "stream_stems" not in available:
                        continue
                    st = np.asarray(d["stream_stems"], dtype=np.float32)  # (N, C, 4, D)
                    if st.ndim == 4:
                        if "stem_active" in available:
                            sa = np.clip(np.asarray(d["stem_active"], dtype=np.float32), 0.0, 1.0)[..., None]
                            num = (st * sa).sum(axis=1)
                            den = np.maximum(sa.sum(axis=1), 1e-3)
                            pooled = (num / den).reshape(st.shape[0], -1)
                        else:
                            pooled = st.mean(axis=1).reshape(st.shape[0], -1)
                    elif st.ndim == 3:
                        pooled = st.mean(axis=1)
                    else:
                        pooled = st
                    t = torch.as_tensor(pooled, device=dev, dtype=torch.float32)
                    _assert_finite_tensor(t, "stream_stems")
                    if center_views and t.shape[0] > 1:
                        t = t - t.mean(dim=0, keepdim=True)
                    loaded["stems"] = _l2_normalize_torch(t)
                    continue
                key = _NPZ_VIEW_MAP.get(name, name)
                if key not in available:
                    continue
                arr = np.asarray(d[key], dtype=np.float32)
                if arr.ndim == 3:
                    arr = arr.mean(axis=1)
                elif arr.ndim != 2:
                    raise ValueError(f"Unexpected shape {arr.shape} for {key!r}")
                t = torch.as_tensor(arr, device=dev, dtype=torch.float32)
                _assert_finite_tensor(t, key)
                if center_views and t.shape[0] > 1:
                    t = t - t.mean(dim=0, keepdim=True)
                loaded[name] = _l2_normalize_torch(t)
        return cls(views=loaded, include_cf=include_cf)


@dataclass(frozen=True)
class TTTAdapterConfig:
    """Configuration for strictly-causal per-user TTT adapters."""

    # Global prior weights (over active views; missing or CF-disabled views are ignored/zeroed)
    prior_weights: dict[str, float] | None = None
    max_history: int = 128

    # Shared negative bank for causal prefix self-supervision (never touches targets)
    n_negatives: int = 64
    neg_seed: int = 20260101

    # Variant A: per-user simplex aspect weights
    aspect_solver: AspectSolver = "logreg"
    aspect_temperature: float = 8.0
    aspect_l2_lambda: float = 0.35
    aspect_shrinkage_k: float = 6.0
    aspect_min_transitions: int = 2
    aspect_steps: int = 16
    aspect_lr: float = 1.5

    # Variant B: low-rank residual metric adapter (d_u + B_u A_u)
    lowrank_solver: LowRankSolver = "adam"
    lowrank_rank: int = 4
    lowrank_steps: int = 3
    lowrank_lr: float = 0.15
    lowrank_temperature: float = 6.0
    lowrank_l2_lambda: float = 0.50
    lowrank_shrinkage_k: float = 10.0
    lowrank_min_transitions: int = 3
    lowrank_diag_scale: float = 0.65
    lowrank_proj_scale: float = 0.45
    lowrank_use_diag: bool = True

    # Variant C: causal negative-skip orthogonal steering
    skip_alpha: float = 0.65
    skip_max_rank: int = 4
    skip_ridge: float = 0.25
    skip_sv_thresh: float = 1e-4
    skip_renorm: bool = False

    # Scoring temperature / recency decay for running causal centroid
    recency_decay: float = 1.0  # 1.0 = uniform over positive history; <1.0 = exponential recency


@dataclass(frozen=True)
class AspectAdapterState:
    """Output state for Variant A (`ttt_aspect_ridge` / `ttt_aspect_logreg`)."""

    weights: torch.Tensor  # (V,) simplex weights over bank.active_names
    prior_weights: torch.Tensor  # (V,)
    view_names: tuple[str, ...]
    n_transitions: int
    solver: str

    def as_dict(self) -> dict[str, float]:
        return {name: float(self.weights[i].item()) for i, name in enumerate(self.view_names)}


@dataclass(frozen=True)
class LowRankAdapterState:
    """Output state for Variant B (`ttt_lowrank_proj`)."""

    diag_delta: torch.Tensor  # (D,) residual diagonal scaling (0 at prior)
    B: torch.Tensor  # (D, r) low-rank left factor (0 at prior)
    A: torch.Tensor  # (r, D) low-rank right factor (orthonormal prefix basis)
    base_weights: torch.Tensor  # (V,) aspect weights used to construct pooled embedding
    shrinkage_alpha: float
    n_transitions: int
    solver: str

    def apply_to_query(self, q: torch.Tensor) -> torch.Tensor:
        """Apply linear residual metric `(I + diag(d_u) + B_u A_u)^T` to query `q` `(..., D)`."""
        out = q * (1.0 + self.diag_delta)
        if self.B.shape[1] > 0:
            out = out + (q @ self.B) @ self.A
        return out


@dataclass(frozen=True)
class SkipSteerState:
    """Output state for Variant C (`causal_skip_ortho_steer`)."""

    basis: torch.Tensor  # (D, r) orthonormal skip subspace basis
    damping: torch.Tensor  # (r,) ridge damping weights in [0, 1]
    n_causal_skips: int
    alpha: float


def build_fixed_negative_bank(
    n_catalog: int,
    *,
    n_negatives: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Deterministically sample global in-catalog negatives independent of user targets."""
    k = max(1, min(int(n_negatives), int(n_catalog)))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    idx = torch.randperm(int(n_catalog), generator=gen)[:k].to(dtype=torch.int64, device=device)
    return idx


def _build_causal_positive_transitions(
    items_v: torch.Tensor,
    weights_v: torch.Tensor,
    skip_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract strictly-causal positive events and transition step pairs.

    Returns:
      `(pos_items, pos_weights, prev_cumsum_items_flag, valid_steps)`
      where `pos_items` excludes skips observed at `t < T_cut - 1` (remember
      `skip_v[-1]` is guaranteed `False` by `_slice_strictly_causal_prefix`).
    """
    keep = ~skip_v
    pos_items = items_v[keep]
    pos_weights = weights_v[keep]
    if int(pos_weights.shape[0]) > 0:
        pos_weights = torch.where(pos_weights > 0.0, pos_weights, torch.zeros_like(pos_weights))
        nz = pos_weights > 0.0
        pos_items = pos_items[nz]
        pos_weights = pos_weights[nz]
    return pos_items, pos_weights, keep, pos_items


def _causal_running_mean(embs: torch.Tensor, weights: torch.Tensor, decay: float = 1.0) -> torch.Tensor:
    """Given `(L, D)` embeddings for positive prefix events, return `(L-1, D)` centroids `c[0..L-2]`
    where `c[t-1]` summarizes strictly `0..t-1` (no peeking at `t`)."""
    L = int(embs.shape[0])
    if L < 2:
        return torch.zeros((0, embs.shape[1]), dtype=embs.dtype, device=embs.device)
    if decay >= 1.0 - 1e-6:
        w = weights[:-1, None]
        num = torch.cumsum(embs[:-1] * w, dim=0)
        den = torch.cumsum(w, dim=0).clamp_min(1e-8)
        return _l2_normalize_torch(num / den)
    # Exponential recency causal centroid
    d = float(max(1e-4, min(decay, 1.0)))
    cents = []
    cur = torch.zeros((embs.shape[1],), dtype=embs.dtype, device=embs.device)
    cur_w = 0.0
    for i in range(L - 1):
        wi = float(weights[i].item())
        cur = d * cur + wi * embs[i]
        cur_w = d * cur_w + wi
        cents.append(cur / max(cur_w, 1e-8))
    return _l2_normalize_torch(torch.stack(cents, dim=0))


def _causal_running_mean_per_view_weighted(
    bank: MultiViewTrackBank,
    pos_items: torch.Tensor,
    pos_weights: torch.Tensor,
    weights: torch.Tensor,
    *,
    decay: float = 1.0,
) -> torch.Tensor:
    """Build `(L-1, D)` causal centroids matching `build_user_query_vector` norm convention.

    L2-normalizes each view centroid independently before scaling by `sqrt(w_v)` and
    concatenating, guaranteeing exact train/serve norm parity with `q_base`.
    """
    L = int(pos_items.shape[0])
    if L < 2:
        return torch.zeros((0, bank.total_dim), dtype=torch.float32, device=bank.device)
    parts: list[torch.Tensor] = []
    for i, name in enumerate(bank.active_names):
        mat = bank.views[name][pos_items]  # (L, D_v)
        c_v = _causal_running_mean(mat, pos_weights, decay=decay)  # (L-1, D_v) unit-norm per view
        scale = float(max(0.0, weights[i].item())) ** 0.5
        parts.append(c_v * scale)
    return torch.cat(parts, dim=-1)


def _compute_user_profile_per_view(
    bank: MultiViewTrackBank,
    pos_items: torch.Tensor,
    pos_weights: torch.Tensor,
    *,
    recency_decay: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Build L2-normalized user profile vector per active view from causal positive prefix."""
    n_pos = int(pos_items.shape[0])
    if n_pos == 0:
        return {name: torch.zeros((bank.views[name].shape[1],), dtype=torch.float32, device=bank.device) for name in bank.active_names}
    w = pos_weights.clone()
    if recency_decay < 1.0 - 1e-6 and n_pos > 1:
        exps = torch.arange(n_pos - 1, -1, -1, dtype=torch.float32, device=bank.device)
        w = w * (float(max(1e-4, recency_decay)) ** exps)
    w_sum = w.sum().clamp_min(1e-8)
    w_norm = w / w_sum
    out: dict[str, torch.Tensor] = {}
    for name in bank.active_names:
        mat = bank.views[name][pos_items]  # (L, D_v)
        prof = (mat * w_norm[:, None]).sum(dim=0)
        out[name] = _l2_normalize_torch(prof)
    return out


def _select_user_negatives(
    global_neg_idx: torch.Tensor,
    pos_items: torch.Tensor,
) -> torch.Tensor:
    """Exclude causal prefix positives from the fixed global negative bank (never peeks at targets)."""
    if int(pos_items.numel()) == 0:
        return global_neg_idx
    # Vectorized membership test against small prefix set
    eq = global_neg_idx[:, None] == pos_items[None, :]
    keep = ~eq.any(dim=1)
    negs = global_neg_idx[keep]
    return negs if int(negs.numel()) > 0 else global_neg_idx


def fit_ttt_aspect_weights(
    bank: MultiViewTrackBank,
    prefix_items: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    cutoff: int | None = None,
    prefix_weights: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    prefix_skip_mask: Sequence[bool] | np.ndarray | torch.Tensor | None = None,
    cfg: TTTAdapterConfig | None = None,
    global_neg_idx: torch.Tensor | None = None,
) -> AspectAdapterState:
    """Variant A: strictly-causal per-user simplex aspect weight adapter (`ridge` or `logreg`)."""
    c = cfg if cfg is not None else TTTAdapterConfig()
    names = bank.active_names
    n_views = len(names)
    w0 = bank.default_prior_weights(c.prior_weights)

    items_v, weights_v, skip_v, _ = _slice_strictly_causal_prefix(
        prefix_items,
        n_catalog=bank.n_items,
        cutoff=cutoff,
        prefix_weights=prefix_weights,
        prefix_skip_mask=prefix_skip_mask,
        max_history=c.max_history,
        device=bank.device,
    )
    pos_items, pos_weights, _, _ = _build_causal_positive_transitions(items_v, weights_v, skip_v)
    n_pos = int(pos_items.shape[0])
    n_trans = max(0, n_pos - 1)

    if n_trans < max(1, int(c.aspect_min_transitions)) or n_views <= 1:
        return AspectAdapterState(
            weights=w0.clone(),
            prior_weights=w0.clone(),
            view_names=names,
            n_transitions=n_trans,
            solver=f"ttt_aspect_{c.aspect_solver}",
        )

    neg_pool = (
        global_neg_idx
        if global_neg_idx is not None
        else build_fixed_negative_bank(bank.n_items, n_negatives=c.n_negatives, seed=c.neg_seed, device=bank.device)
    )
    neg_idx = _select_user_negatives(neg_pool, pos_items)

    # Collect per-view causal transition similarities:
    # s_pos[t, v] = <c_v[t-1], e_v[pos_t]>
    # s_neg[t, m, v] = <c_v[t-1], e_v[neg_m]>
    s_pos_list = []
    s_neg_list = []
    for name in names:
        v_mat = bank.views[name]
        h_emb = v_mat[pos_items]  # (L, D_v)
        cents = _causal_running_mean(h_emb, pos_weights, decay=c.recency_decay)  # (T, D_v)
        targets = h_emb[1:]  # (T, D_v)
        s_pos_v = (cents * targets).sum(dim=-1)  # (T,)
        neg_emb = v_mat[neg_idx]  # (M, D_v)
        s_neg_v = cents @ neg_emb.T  # (T, M)
        s_pos_list.append(s_pos_v)
        s_neg_list.append(s_neg_v)

    s_pos = torch.stack(s_pos_list, dim=-1)  # (T, V)
    s_neg = torch.stack(s_neg_list, dim=-1)  # (T, M, V)
    diff = s_neg - s_pos[:, None, :]  # (T, M, V); negative diff favors pos over neg

    active_mask = w0 > 0.0
    if int(active_mask.sum().item()) <= 1:
        return AspectAdapterState(
            weights=w0.clone(),
            prior_weights=w0.clone(),
            view_names=names,
            n_transitions=n_trans,
            solver=f"ttt_aspect_{c.aspect_solver}",
        )

    # Empirical-Bayes short-history shrinkage toward global prior w0
    shrink_boost = float(c.aspect_shrinkage_k) / float(max(n_trans, 1))
    lam_eff = max(1e-4, float(c.aspect_l2_lambda) * (1.0 + shrink_boost))

    if c.aspect_solver == "ridge":
        # P1-4: Standardize per-view lifts (s_pos - mean_neg) / std_neg so collapsed/anisotropic
        # views (e.g. mert) are compared on equal SNR scale rather than raw unstandardized spread.
        neg_mean = s_neg.mean(dim=1)
        neg_std = s_neg.std(dim=1, unbiased=False).clamp_min(1e-3)
        x = ((s_pos - neg_mean) / neg_std) * active_mask[None, :].to(s_pos.dtype)  # (T, V)
        y = torch.ones((n_trans,), dtype=s_pos.dtype, device=s_pos.device)
        xtx = (x.T @ x) / float(n_trans)
        xty = (x.T @ y) / float(n_trans)
        # Scale ridge penalty to empirical feature energy so lam_eff doesn't drown out xtx
        diag_scale = float(torch.diagonal(xtx)[active_mask].mean().item()) if active_mask.any() else 1.0
        eff_reg = lam_eff * max(diag_scale, 1e-3)
        A = xtx + eff_reg * torch.eye(n_views, dtype=s_pos.dtype, device=s_pos.device)
        b = xty + eff_reg * w0
        w_raw = torch.linalg.solve(A, b)
        w = _project_simplex_active(w_raw, active_mask)
    elif c.aspect_solver == "logreg":
        # Strictly convex InfoNCE cross-entropy on the simplex with KL(w || w0) shrinkage
        # solved via damped mirror descent (exponentiated gradient) in logit space.
        tau = float(max(1e-2, c.aspect_temperature))
        log_w0 = torch.where(active_mask, torch.log(w0.clamp_min(1e-12)), torch.full_like(w0, -1e9))
        log_w = log_w0.clone()
        w = w0.clone()
        zeros_col = torch.zeros((n_trans, 1), dtype=s_pos.dtype, device=s_pos.device)
        # Scale step size by loss smoothness so mirror descent stays monotone even at small lam_eff
        eta = float(c.aspect_lr) / (1.0 + 0.25 * tau + lam_eff)
        diff_flat = diff.reshape(-1, n_views)  # (T*M, V)
        n_m = int(diff.shape[1])
        for _ in range(max(1, int(c.aspect_steps))):
            logits = tau * (diff_flat @ w).reshape(n_trans, n_m)  # (T, M)
            all_logits = torch.cat([zeros_col, logits], dim=1)  # (T, 1 + M)
            probs_neg = torch.softmax(all_logits, dim=1)[:, 1:]  # (T, M)
            grad_ce = (tau / float(n_trans)) * (probs_neg.reshape(-1) @ diff_flat)
            grad_total = grad_ce + lam_eff * (log_w - log_w0)
            grad_total = torch.where(active_mask, grad_total, torch.zeros_like(grad_total))
            log_w = log_w - eta * grad_total
            # Re-center on active entries and project back to simplex via softmax
            log_w_masked = torch.where(active_mask, log_w, torch.full_like(log_w, -1e9))
            w = torch.softmax(log_w_masked, dim=0)
            w = torch.where(active_mask, w, torch.zeros_like(w))
            w = w / w.sum().clamp_min(1e-12)
            log_w = torch.where(active_mask, torch.log(w.clamp_min(1e-12)), torch.full_like(log_w, -1e9))
        w = torch.where(active_mask, w, torch.zeros_like(w))
        w = w / w.sum().clamp_min(1e-12)
    else:
        raise ValueError(f"Unknown aspect_solver: {c.aspect_solver!r}")

    _assert_finite_tensor(w, "aspect_adapter.weights")
    return AspectAdapterState(
        weights=w,
        prior_weights=w0.clone(),
        view_names=names,
        n_transitions=n_trans,
        solver=f"ttt_aspect_{c.aspect_solver}",
    )


def fit_ttt_lowrank_adapter(
    bank: MultiViewTrackBank,
    prefix_items: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    cutoff: int | None = None,
    prefix_weights: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    prefix_skip_mask: Sequence[bool] | np.ndarray | torch.Tensor | None = None,
    base_weights: torch.Tensor | None = None,
    cfg: TTTAdapterConfig | None = None,
    global_neg_idx: torch.Tensor | None = None,
) -> LowRankAdapterState:
    """Variant B: strictly-causal 1-to-3 step TTT-Linear / low-rank residual metric adapter.

    Learns a damped metric residual `I + diag(d_u) + B_u A_u` in the user's causal prefix
    subspace using `lowrank_steps` (default 3) inner steps on prefix next-track transitions:
      `s_u(c_{t-1}, x) = <c_{t-1}, (1 + d_u) * x> + (U_r^T c_{t-1})^T M_u (U_r^T x)`
    with `B_u = U_r @ M_u`, `A_u = U_r^T`. Both `d_u` and `M_u` start at exact `0`, so
    short histories shrink smoothly back to the global prior with zero overfitting.
    """
    c = cfg if cfg is not None else TTTAdapterConfig()
    w_base = base_weights.clone() if base_weights is not None else bank.default_prior_weights(c.prior_weights)
    w_base = w_base / w_base.sum().clamp_min(1e-12)
    D = bank.total_dim
    dev = bank.device

    zero_d = torch.zeros((D,), dtype=torch.float32, device=dev)
    zero_B = torch.zeros((D, 0), dtype=torch.float32, device=dev)
    zero_A = torch.zeros((0, D), dtype=torch.float32, device=dev)

    items_v, weights_v, skip_v, _ = _slice_strictly_causal_prefix(
        prefix_items,
        n_catalog=bank.n_items,
        cutoff=cutoff,
        prefix_weights=prefix_weights,
        prefix_skip_mask=prefix_skip_mask,
        max_history=c.max_history,
        device=dev,
    )
    pos_items, pos_weights, _, _ = _build_causal_positive_transitions(items_v, weights_v, skip_v)
    n_pos = int(pos_items.shape[0])
    n_trans = max(0, n_pos - 1)

    if n_trans < max(1, int(c.lowrank_min_transitions)):
        return LowRankAdapterState(
            diag_delta=zero_d,
            B=zero_B,
            A=zero_A,
            base_weights=w_base,
            shrinkage_alpha=0.0,
            n_transitions=n_trans,
            solver=f"ttt_lowrank_{c.lowrank_solver}",
        )

    neg_pool = (
        global_neg_idx
        if global_neg_idx is not None
        else build_fixed_negative_bank(bank.n_items, n_negatives=c.n_negatives, seed=c.neg_seed, device=dev)
    )
    neg_idx = _select_user_negatives(neg_pool, pos_items)

    # Pooled weighted embeddings strictly for causal prefix positives and fixed global negatives.
    # Use per-view L2-normalized causal centroids to match `build_user_query_vector` norm parity.
    h_emb = bank.gather_weighted(pos_items, w_base)  # (L, D)
    neg_emb = bank.gather_weighted(neg_idx, w_base)  # (M, D)
    cents = _causal_running_mean_per_view_weighted(
        bank, pos_items, pos_weights, w_base, decay=c.recency_decay
    )  # (T, D)
    targets = _l2_normalize_torch(h_emb[1:])  # (T, D)
    neg_n = _l2_normalize_torch(neg_emb)  # (M, D)

    # Build orthonormal prefix subspace basis U_r strictly from causal prefix embeddings
    rank_req = max(0, int(c.lowrank_rank))
    _, U_r = _thin_right_svd_fast(h_emb, max_rank=rank_req, sv_thresh=1e-6)
    r_eff = int(U_r.shape[1])

    # Smooth short-history damping in [0, 1]
    shrink_alpha = float(n_trans) / float(n_trans + max(1e-6, float(c.lowrank_shrinkage_k)))
    lam_eff = max(1e-4, float(c.lowrank_l2_lambda) / max(shrink_alpha, 1e-3))

    d_u = torch.zeros((D,), dtype=torch.float32, device=dev)
    M_u = torch.zeros((r_eff, r_eff), dtype=torch.float32, device=dev)

    # Precompute subspace projections (T, r) and (M, r)
    if r_eff > 0:
        c_sub = cents @ U_r  # (T, r)
        t_sub = targets @ U_r  # (T, r)
        n_sub = neg_n @ U_r  # (M, r)
    else:
        c_sub = t_sub = n_sub = None

    if c.lowrank_solver == "ridge":
        # Exact closed-form ridge on diagonal lift and subspace bilinear lift
        # Scale regularization to empirical feature energy so behavior is invariant across D.
        if c.lowrank_use_diag:
            mean_neg = neg_n.mean(dim=0)  # (D,)
            feat_diag = cents * (targets - mean_neg[None, :])  # (T, D)
            num = feat_diag.mean(dim=0)
            var_diag = feat_diag.pow(2).mean(dim=0)
            scale_d = float(var_diag.mean().item()) + 1e-12
            den = (var_diag + lam_eff * scale_d).clamp_min(1e-12)
            # Normalize step magnitude cleanly into [-diag_scale, diag_scale]
            raw_d = num / den
            d_rms = float(raw_d.pow(2).mean().sqrt().item()) + 1e-12
            target_rms = float(c.lowrank_diag_scale) * 0.5
            d_u = (raw_d * min(1.0, target_rms / d_rms)).clamp(-float(c.lowrank_diag_scale), float(c.lowrank_diag_scale))
        if r_eff > 0 and c_sub is not None and t_sub is not None and n_sub is not None:
            mean_n_sub = n_sub.mean(dim=0)  # (r,)
            diff_sub = t_sub - mean_n_sub[None, :]  # (T, r)
            X_outer = (c_sub[:, :, None] * diff_sub[:, None, :]).reshape(n_trans, r_eff * r_eff)
            gram = (X_outer.T @ X_outer) / float(n_trans)
            gram_scale = float(torch.diagonal(gram).mean().item()) + 1e-12
            A_r = gram + (lam_eff * gram_scale) * torch.eye(
                r_eff * r_eff, dtype=torch.float32, device=dev
            )
            b_r = X_outer.mean(dim=0)
            M_u = torch.linalg.solve(A_r, b_r).reshape(r_eff, r_eff)
            m_norm = float(M_u.norm().item())
            max_m = float(c.lowrank_proj_scale) * math.sqrt(float(r_eff))
            if m_norm > max_m and m_norm > 0.0:
                M_u = M_u * (max_m / m_norm)
    elif c.lowrank_solver in ("sgd", "adam"):
        # 1-to-3 inner steps of InfoNCE optimizing (d_u, M_u) from exact 0 initialization
        tau = float(max(1e-2, c.lowrank_temperature))
        base_pos = (cents * targets).sum(dim=-1)  # (T,)
        base_neg = cents @ neg_n.T  # (T, M)
        zeros_col = torch.zeros((n_trans, 1), dtype=torch.float32, device=dev)

        # Precompute diagonal feature tensors (cheap elementwise ops)
        if c.lowrank_use_diag:
            d_pos_feat = cents * targets  # (T, D)

        m_d = torch.zeros_like(d_u)
        v_d = torch.zeros_like(d_u)
        m_M = torch.zeros_like(M_u)
        v_M = torch.zeros_like(M_u)
        beta1, beta2 = 0.9, 0.999
        lr = float(c.lowrank_lr)

        for step_i in range(1, max(1, int(c.lowrank_steps)) + 1):
            # Current pairwise logits: pos (T,), neg (T, M)
            s_pos = base_pos.clone()
            s_neg = base_neg.clone()
            if c.lowrank_use_diag:
                s_pos = s_pos + (d_pos_feat @ d_u)
                s_neg = s_neg + (cents * d_u[None, :]) @ neg_n.T
            if r_eff > 0 and c_sub is not None and t_sub is not None and n_sub is not None:
                cM = c_sub @ M_u  # (T, r)
                s_pos = s_pos + (cM * t_sub).sum(dim=-1)
                s_neg = s_neg + (cM @ n_sub.T)

            all_logits = torch.cat([zeros_col, tau * (s_neg - s_pos[:, None])], dim=1)
            p_neg = torch.softmax(all_logits, dim=1)[:, 1:]  # (T, M)
            p_neg_sum = p_neg.sum(dim=1)  # (T,)
            # Weighted negative expectation per transition: (T, D) and (T, r)
            exp_neg = p_neg @ neg_n  # (T, D)

            if c.lowrank_use_diag:
                g_d = (tau / float(n_trans)) * (cents * (exp_neg - p_neg_sum[:, None] * targets)).sum(dim=0)
                g_d = g_d + lam_eff * d_u
                if c.lowrank_solver == "adam":
                    m_d = beta1 * m_d + (1.0 - beta1) * g_d
                    v_d = beta2 * v_d + (1.0 - beta2) * (g_d * g_d)
                    m_hat = m_d / (1.0 - beta1**step_i)
                    v_hat = v_d / (1.0 - beta2**step_i)
                    # P1-4: SNR-damped Adam denominator prevents tiny 1e-5 noise coordinates from
                    # getting the exact same ±lr sign-kick as 1.0 signal coordinates in 1-3 steps.
                    snr_floor = max(float(g_d.pow(2).mean().sqrt().item()), 1e-3)
                    d_u = d_u - lr * m_hat / (torch.sqrt(v_hat) + snr_floor)
                else:
                    d_u = d_u - lr * g_d
                d_u = d_u.clamp(-float(c.lowrank_diag_scale), float(c.lowrank_diag_scale))

            if r_eff > 0 and c_sub is not None and t_sub is not None and n_sub is not None:
                exp_neg_sub = p_neg @ n_sub  # (T, r)
                diff_r = exp_neg_sub - p_neg_sum[:, None] * t_sub  # (T, r)
                g_M = (tau / float(n_trans)) * (c_sub.T @ diff_r) + lam_eff * M_u
                if c.lowrank_solver == "adam":
                    m_M = beta1 * m_M + (1.0 - beta1) * g_M
                    v_M = beta2 * v_M + (1.0 - beta2) * (g_M * g_M)
                    m_hat = m_M / (1.0 - beta1**step_i)
                    v_hat = v_M / (1.0 - beta2**step_i)
                    snr_floor_m = max(float(g_M.pow(2).mean().sqrt().item()), 1e-3)
                    M_u = M_u - lr * m_hat / (torch.sqrt(v_hat) + snr_floor_m)
                else:
                    M_u = M_u - lr * g_M
                m_norm = float(M_u.norm().item())
                max_m = float(c.lowrank_proj_scale) * math.sqrt(float(r_eff))
                if m_norm > max_m and m_norm > 0.0:
                    M_u = M_u * (max_m / m_norm)
    else:
        raise ValueError(f"Unknown lowrank_solver: {c.lowrank_solver!r}")

    # Apply explicit short-history shrinkage factor
    d_u = d_u * shrink_alpha
    if r_eff > 0:
        M_u = M_u * shrink_alpha
        B_u = (U_r @ M_u).contiguous()
        A_u = U_r.T.contiguous()
    else:
        B_u = zero_B
        A_u = zero_A

    _assert_finite_tensor(d_u, "lowrank_adapter.diag_delta")
    _assert_finite_tensor(B_u, "lowrank_adapter.B")
    _assert_finite_tensor(A_u, "lowrank_adapter.A")

    return LowRankAdapterState(
        diag_delta=d_u,
        B=B_u,
        A=A_u,
        base_weights=w_base,
        shrinkage_alpha=shrink_alpha,
        n_transitions=n_trans,
        solver=f"ttt_lowrank_{c.lowrank_solver}",
    )


def fit_causal_skip_steer(
    bank: MultiViewTrackBank,
    prefix_items: Sequence[int] | np.ndarray | torch.Tensor,
    prefix_skip_mask: Sequence[bool] | np.ndarray | torch.Tensor | None,
    *,
    cutoff: int | None = None,
    base_weights: torch.Tensor | None = None,
    cfg: TTTAdapterConfig | None = None,
) -> SkipSteerState:
    """Variant C: build damped orthogonal skip subspace strictly from `t < T_cut - 1`."""
    c = cfg if cfg is not None else TTTAdapterConfig()
    w_base = base_weights.clone() if base_weights is not None else bank.default_prior_weights(c.prior_weights)
    w_base = w_base / w_base.sum().clamp_min(1e-12)
    D = bank.total_dim
    dev = bank.device

    empty_state = SkipSteerState(
        basis=torch.zeros((D, 0), dtype=torch.float32, device=dev),
        damping=torch.zeros((0,), dtype=torch.float32, device=dev),
        n_causal_skips=0,
        alpha=float(c.skip_alpha),
    )
    if prefix_skip_mask is None or float(c.skip_alpha) <= 0.0:
        return empty_state

    # `_slice_strictly_causal_prefix` forces skip_v[-1] = False and ignores >= cutoff
    items_v, _, skip_v, _ = _slice_strictly_causal_prefix(
        prefix_items,
        n_catalog=bank.n_items,
        cutoff=cutoff,
        prefix_skip_mask=prefix_skip_mask,
        max_history=c.max_history,
        device=dev,
    )
    skip_items = items_v[skip_v]
    n_skips = int(skip_items.shape[0])
    if n_skips == 0:
        return empty_state

    S_skip = bank.gather_weighted(skip_items, w_base)  # (K_skip, D)
    S_skip = _l2_normalize_torch(S_skip)
    sv, basis = _thin_right_svd_fast(
        S_skip, max_rank=max(1, int(c.skip_max_rank)), sv_thresh=float(c.skip_sv_thresh)
    )
    if int(basis.shape[1]) == 0:
        return empty_state
    # Smooth ridge damping: single skip gets damped projection, repeated skips saturate toward 1.0
    ridge = max(1e-6, float(c.skip_ridge))
    damping = (sv * sv) / (sv * sv + ridge)

    _assert_finite_tensor(basis, "skip_steer.basis")
    _assert_finite_tensor(damping, "skip_steer.damping")
    return SkipSteerState(
        basis=basis,
        damping=damping,
        n_causal_skips=n_skips,
        alpha=float(c.skip_alpha),
    )


def causal_skip_ortho_steer(
    q_u: torch.Tensor,
    skip_state: SkipSteerState,
    *,
    alpha: float | None = None,
    renorm: bool = False,
) -> torch.Tensor:
    """Project `q_u` away from the causal negative-skip subspace (`t < T_cut - 1`).

    `q_steered = q_u - alpha * proj_damped(q_u, S_skip)`
    Returns `q_u` unchanged (bit-for-bit equal) when `n_causal_skips == 0`.
    """
    eff_alpha = float(skip_state.alpha if alpha is None else alpha)
    if skip_state.n_causal_skips == 0 or skip_state.basis.shape[1] == 0 or eff_alpha <= 0.0:
        return q_u.clone()
    coords = q_u @ skip_state.basis  # (..., r)
    damped_coords = coords * skip_state.damping  # (..., r)
    proj = damped_coords @ skip_state.basis.T  # (..., D)
    q_steered = q_u - eff_alpha * proj
    if renorm:
        q_steered = _l2_normalize_torch(q_steered)
    _assert_finite_tensor(q_steered, "causal_skip_ortho_steer.q_steered")
    return q_steered


def build_user_query_vector(
    bank: MultiViewTrackBank,
    prefix_items: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    cutoff: int | None = None,
    prefix_weights: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    prefix_skip_mask: Sequence[bool] | np.ndarray | torch.Tensor | None = None,
    recency_decay: float = 1.0,
    max_history: int | None = None,
) -> torch.Tensor:
    """Build pooled weighted user query `q_u` `(D,)` strictly from causal positive prefix."""
    w = weights if weights is not None else bank.default_prior_weights()
    items_v, weights_v, skip_v, _ = _slice_strictly_causal_prefix(
        prefix_items,
        n_catalog=bank.n_items,
        cutoff=cutoff,
        prefix_weights=prefix_weights,
        prefix_skip_mask=prefix_skip_mask,
        max_history=max_history,
        device=bank.device,
    )
    pos_items, pos_weights, _, _ = _build_causal_positive_transitions(items_v, weights_v, skip_v)
    profs = _compute_user_profile_per_view(bank, pos_items, pos_weights, recency_decay=recency_decay)
    parts = []
    for i, name in enumerate(bank.active_names):
        scale = float(max(0.0, w[i].item())) ** 0.5
        parts.append(profs[name] * scale)
    return torch.cat(parts, dim=-1)


@dataclass
class AdaptedUserState:
    """Combined per-user TTT adaptation state for inspection and causality verification."""

    q_base: torch.Tensor
    q_final: torch.Tensor
    aspect: AspectAdapterState | None
    lowrank: LowRankAdapterState | None
    skip: SkipSteerState | None


def fit_and_score_user(
    bank: MultiViewTrackBank,
    catalog_z_cache: dict[str, torch.Tensor] | None,
    prefix_items: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    variant: Literal["baseline", "aspect", "lowrank", "skip", "aspect+skip", "lowrank+skip", "all"] = "all",
    cutoff: int | None = None,
    prefix_weights: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    prefix_skip_mask: Sequence[bool] | np.ndarray | torch.Tensor | None = None,
    cfg: TTTAdapterConfig | None = None,
    global_neg_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, AdaptedUserState]:
    """Fit selected strictly-causal TTT variant(s) and return full-catalog scores `(N_cat,)`.

    `catalog_z_cache` is optional; passing `bank.views` (no extra memory) computes exact
    weighted dot products per view without materializing a per-user catalog copy.
    """
    c = cfg if cfg is not None else TTTAdapterConfig()
    w0 = bank.default_prior_weights(c.prior_weights)

    use_aspect = variant in ("aspect", "aspect+skip", "all")
    use_lowrank = variant in ("lowrank", "lowrank+skip", "all")
    use_skip = variant in ("skip", "aspect+skip", "lowrank+skip", "all")

    aspect_state: AspectAdapterState | None = None
    if use_aspect:
        aspect_state = fit_ttt_aspect_weights(
            bank,
            prefix_items,
            cutoff=cutoff,
            prefix_weights=prefix_weights,
            prefix_skip_mask=prefix_skip_mask,
            cfg=c,
            global_neg_idx=global_neg_idx,
        )
        w_eff = aspect_state.weights
    else:
        w_eff = w0

    q_base = build_user_query_vector(
        bank,
        prefix_items,
        weights=w_eff,
        cutoff=cutoff,
        prefix_weights=prefix_weights,
        prefix_skip_mask=prefix_skip_mask,
        recency_decay=c.recency_decay,
        max_history=c.max_history,
    )

    q_cur = q_base
    lowrank_state: LowRankAdapterState | None = None
    if use_lowrank:
        lowrank_state = fit_ttt_lowrank_adapter(
            bank,
            prefix_items,
            cutoff=cutoff,
            prefix_weights=prefix_weights,
            prefix_skip_mask=prefix_skip_mask,
            base_weights=w_eff,
            cfg=c,
            global_neg_idx=global_neg_idx,
        )
        q_cur = lowrank_state.apply_to_query(q_cur)

    skip_state: SkipSteerState | None = None
    if use_skip:
        skip_state = fit_causal_skip_steer(
            bank,
            prefix_items,
            prefix_skip_mask,
            cutoff=cutoff,
            base_weights=w_eff,
            cfg=c,
        )
        q_cur = causal_skip_ortho_steer(q_cur, skip_state, alpha=c.skip_alpha, renorm=c.skip_renorm)

    # Zero-copy per-view scoring: sum_v sqrt(w_v) * (e_v @ q_v_slice)
    scores = torch.zeros((bank.n_items,), dtype=torch.float32, device=bank.device)
    offset = 0
    views_map = catalog_z_cache if catalog_z_cache is not None else bank.views
    for i, name in enumerate(bank.active_names):
        v_mat = views_map[name]
        dv = int(v_mat.shape[1])
        q_slice = q_cur[offset : offset + dv]
        scale = float(max(0.0, w_eff[i].item())) ** 0.5
        if scale > 0.0:
            scores = scores + scale * (v_mat @ q_slice)
        offset += dv

    _assert_finite_tensor(scores, f"fit_and_score_user[{variant}]")
    return scores, AdaptedUserState(
        q_base=q_base,
        q_final=q_cur,
        aspect=aspect_state,
        lowrank=lowrank_state,
        skip=skip_state,
    )


def score_users_with_ttt(
    bank: MultiViewTrackBank,
    user_histories: Sequence[tuple[Sequence[int], Sequence[float] | None]],
    *,
    skip_masks: Sequence[Sequence[bool] | None] | None = None,
    cutoffs: Sequence[int | None] | None = None,
    variant: Literal["baseline", "aspect", "lowrank", "skip", "aspect+skip", "lowrank+skip", "all"] = "baseline",
    cfg: TTTAdapterConfig | None = None,
) -> tuple[np.ndarray, list[AdaptedUserState]]:
    """Score a batch of users against the full catalog `(N_users, N_catalog)`."""
    c = cfg if cfg is not None else TTTAdapterConfig()
    n_users = len(user_histories)
    n_cat = bank.n_items
    scores_out = np.zeros((n_users, n_cat), dtype=np.float32)
    states: list[AdaptedUserState] = []
    if n_users == 0:
        return scores_out, states

    global_neg_idx = build_fixed_negative_bank(
        n_cat, n_negatives=c.n_negatives, seed=c.neg_seed, device=bank.device
    )
    for u_i in range(n_users):
        it, pl = user_histories[u_i]
        sm = skip_masks[u_i] if skip_masks is not None else None
        co = cutoffs[u_i] if cutoffs is not None else None
        sc, st = fit_and_score_user(
            bank,
            bank.views,
            it,
            variant=variant,
            cutoff=co,
            prefix_weights=pl,
            prefix_skip_mask=sm,
            cfg=c,
            global_neg_idx=global_neg_idx,
        )
        scores_out[u_i] = sc.detach().cpu().numpy()
        states.append(st)
    return scores_out, states


def verify_strict_causality_single_user(
    bank: MultiViewTrackBank,
    items: Sequence[int],
    *,
    cutoff: int,
    weights: Sequence[float] | None = None,
    skip_mask: Sequence[bool] | None = None,
    cfg: TTTAdapterConfig | None = None,
    variant: Literal["aspect", "lowrank", "skip", "all"] = "all",
    seed: int = 123,
) -> dict[str, float]:
    """Perturb `t >= cutoff` items/weights AND `t >= cutoff - 1` skip labels; assert exact `0.0` diff."""
    rng = np.random.default_rng(int(seed))
    items_orig = np.asarray(items, dtype=np.int64).copy()
    w_orig = np.asarray(weights, dtype=np.float32).copy() if weights is not None else np.ones(len(items_orig), dtype=np.float32)
    s_orig = np.asarray(skip_mask, dtype=bool).copy() if skip_mask is not None else np.zeros(len(items_orig), dtype=bool)

    items_pert = items_orig.copy()
    w_pert = w_orig.copy()
    s_pert = s_orig.copy()

    if cutoff < len(items_orig):
        items_pert[cutoff:] = rng.integers(0, bank.n_items, size=(len(items_orig) - cutoff,))
        w_pert[cutoff:] = rng.uniform(0.1, 100.0, size=(len(items_orig) - cutoff,)).astype(np.float32)
    if cutoff >= 1 and cutoff - 1 < len(s_pert):
        s_pert[cutoff - 1 :] = ~s_pert[cutoff - 1 :]

    c = cfg if cfg is not None else TTTAdapterConfig()
    neg = build_fixed_negative_bank(bank.n_items, n_negatives=c.n_negatives, seed=c.neg_seed, device=bank.device)

    sc_a, st_a = fit_and_score_user(
        bank, bank.views, items_orig, variant=variant, cutoff=cutoff,
        prefix_weights=w_orig, prefix_skip_mask=s_orig, cfg=c, global_neg_idx=neg,
    )
    sc_b, st_b = fit_and_score_user(
        bank, bank.views, items_pert, variant=variant, cutoff=cutoff,
        prefix_weights=w_pert, prefix_skip_mask=s_pert, cfg=c, global_neg_idx=neg,
    )

    diffs: dict[str, float] = {
        "score_linf": float((sc_a - sc_b).abs().max().item()),
        "q_final_linf": float((st_a.q_final - st_b.q_final).abs().max().item()),
    }
    if st_a.aspect is not None and st_b.aspect is not None:
        diffs["aspect_weights_linf"] = float((st_a.aspect.weights - st_b.aspect.weights).abs().max().item())
    if st_a.lowrank is not None and st_b.lowrank is not None:
        diffs["lowrank_diag_linf"] = float((st_a.lowrank.diag_delta - st_b.lowrank.diag_delta).abs().max().item())
        diffs["lowrank_B_linf"] = float((st_a.lowrank.B - st_b.lowrank.B).abs().max().item())
        diffs["lowrank_A_linf"] = float((st_a.lowrank.A - st_b.lowrank.A).abs().max().item())
    if st_a.skip is not None and st_b.skip is not None:
        diffs["skip_basis_linf"] = float((st_a.skip.basis - st_b.skip.basis).abs().max().item()) if st_a.skip.basis.numel() > 0 else 0.0
        diffs["skip_damping_linf"] = float((st_a.skip.damping - st_b.skip.damping).abs().max().item()) if st_a.skip.damping.numel() > 0 else 0.0

    for k, v in diffs.items():
        if v != 0.0:
            raise AssertionError(f"CAUSALITY LEAK in {k}: max abs diff = {v} (expected exact 0.0)")
    return diffs
