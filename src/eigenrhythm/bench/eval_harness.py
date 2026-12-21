"""Frozen unified evaluation harness with 4 mandatory pre-leaderboard hard gates.

Canonical evaluator for EigenRhythm ML experiments across `bench_p6`, `bench_underground_1k`,
clean strict 5-fold 0-play-artist, and personal `library.db` (`mode=ro`). Every plugin exposes
`fit` / `score` / `latency_ms` and must pass `run_hard_gates(...)` before leaderboard logging.
"""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize, minimize_scalar, nnls
import torch
from torch import nn

from eigenrhythm.bench.bench_1k_p6 import MACRO_GENRES, load_catalog_meta_and_genres, sample_stratified_1k_users
from eigenrhythm.bench.eval_suite import bootstrap_ci, fast_roc_auc
from eigenrhythm.bench.fast_eval import (
    canonicalize_entity_artist_ids, compute_top_k_diversity,
    fast_rank_subset_artist_capped, ips_debiased_ndcg_at_k, load_fast_pack,
)
from eigenrhythm.bench.personal_p6f import build_universe_readonly, connect_readonly
from eigenrhythm.bench.underground_1k.evaluate import (
    evaluate_ug1k_model, extended_rank_metrics, fast_pr_auc, genre_calibration_kl, load_ug1k_corpus,
)
from eigenrhythm.config import load_config
from eigenrhythm.model.data import load_store, primary_artist
from eigenrhythm.model.eval import _hash_holdout, make_labels, ndcg_at_k as personal_ndcg, roc_auc as personal_roc_auc
from eigenrhythm.model.phase8_wave2 import predict_stage2_ranker, resolve_data_dir, train_stage2_ranker
from eigenrhythm.model.reranker_v1 import splice_top_k_scores
from eigenrhythm.model.unified_v3 import compute_artist_other_counts


# --- 1. Plug-In Interface (`fit` / `score` / `latency_ms`) ---

class HardGateViolation(RuntimeError):
    """Raised loudly whenever a mandatory pre-leaderboard hard gate fails."""


@runtime_checkable
class RankerPlugin(Protocol):
    name: str
    def fit(self, train_ctx: dict[str, Any]) -> Any: ...
    def score(self, eval_ctx: dict[str, Any]) -> np.ndarray: ...
    def latency_ms(self, eval_ctx: dict[str, Any]) -> float: ...


def measure_latency_ms(
    score_fn: Callable[[dict[str, Any]], np.ndarray], eval_ctx: dict[str, Any],
    *, n_users: int = 64, n_repeats: int = 3,
) -> float:
    """Measure median CPU inference latency in ms/user on a deterministic slice."""
    u_tot = next((int(eval_ctx[k].shape[0]) for k in ("X", "base_scores", "scores") if isinstance(eval_ctx.get(k), np.ndarray) and eval_ctx[k].ndim >= 2), 1)
    n = min(max(int(n_users), 1), max(u_tot, 1))
    def _sl(v: Any) -> Any:
        return v[:n] if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[0] == u_tot else v
    sub = {k: ({ek: _sl(ev) for ek, ev in v.items()} if k == "extra" and isinstance(v, dict) else _sl(v)) for k, v in eval_ctx.items()}
    _ = score_fn(sub)
    times = []
    for _ in range(max(int(n_repeats), 1)):
        t0 = time.perf_counter()
        _ = score_fn(sub)
        times.append((time.perf_counter() - t0) * 1000.0 / float(max(n, 1)))
    return round(float(np.median(times)), 4)


class CallableRankerPlugin:
    """Adapter turning `(fit_fn, score_fn)` callables into a `RankerPlugin`."""

    def __init__(self, name: str, score_fn: Callable[[dict[str, Any]], np.ndarray], fit_fn: Callable[[dict[str, Any]], Any] | None = None):
        self.name, self._score_fn, self._fit_fn = str(name), score_fn, fit_fn

    def fit(self, train_ctx: dict[str, Any]) -> Any:
        return self._fit_fn(train_ctx) if self._fit_fn is not None else {}

    def score(self, eval_ctx: dict[str, Any]) -> np.ndarray:
        return np.asarray(self._score_fn(eval_ctx), dtype=np.float32)

    def latency_ms(self, eval_ctx: dict[str, Any]) -> float:
        return measure_latency_ms(self.score, eval_ctx)


class Stage2RankerPlugin:
    """Adapter for PyTorch Stage-2 rankers (`GloP`, `STRM`, `WHALE`, `TastePFN`, `DealRank`)."""

    def __init__(self, name: str, model: nn.Module, *, train_kwargs: dict[str, Any] | None = None, device: str = "cpu"):
        self.name, self.model, self.train_kwargs, self.device = str(name), model, dict(train_kwargs or {}), str(device)
        self.fit_info: dict[str, Any] = {}

    def fit(self, train_ctx: dict[str, Any]) -> dict[str, Any]:
        self.model, self.fit_info = train_stage2_ranker(
            self.model, train_ctx["X_tr"], train_ctx["y_tr"], train_ctx.get("cand_arts_tr"),
            pure_aud_tr=train_ctx.get("pure_aud_tr"), ips_weights_tr=train_ctx.get("ips_weights_tr"),
            extra_tr=train_ctx.get("extra_tr"), X_val=train_ctx.get("X_val"), y_val=train_ctx.get("y_val"),
            cand_arts_val=train_ctx.get("cand_arts_val"), extra_val=train_ctx.get("extra_val"),
            **{"device": self.device, **self.train_kwargs},
        )
        return self.fit_info

    def score(self, eval_ctx: dict[str, Any]) -> np.ndarray:
        return predict_stage2_ranker(self.model, eval_ctx["X"], cand_arts=eval_ctx.get("cand_arts"), extra=eval_ctx.get("extra"), device="cpu")

    def latency_ms(self, eval_ctx: dict[str, Any]) -> float:
        return measure_latency_ms(self.score, eval_ctx)


# --- 2. Four Mandatory Pre-Leaderboard Hard Gates (`run_hard_gates`) ---

def _corrupt_slice(sl: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if np.issubdtype(sl.dtype, np.floating):
        return (-5.0 * sl + 3.0 + rng.normal(scale=2.0, size=sl.shape)).astype(sl.dtype)
    if np.issubdtype(sl.dtype, np.integer):
        return (sl + 777).astype(sl.dtype)
    if sl.dtype == np.bool_:
        return ~sl
    return sl


def _corrupt_ndarray(arr: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = arr.copy()
    m_len = len(mask)
    if not np.any(mask) or out.ndim == 0:
        return out
    match0 = out.shape[0] == m_len
    match1 = out.ndim >= 2 and out.shape[1] == m_len
    if match0 and match1:
        out[mask] = _corrupt_slice(out[mask], rng)
        sub = out[~mask]
        sub[:, mask] = _corrupt_slice(sub[:, mask], rng)
        out[~mask] = sub
    elif match0:
        out[mask] = _corrupt_slice(out[mask], rng)
    elif match1:
        out[:, mask] = _corrupt_slice(out[:, mask], rng)
    return out


def _corrupt_held(obj: Any, mask: np.ndarray, rng: np.random.Generator) -> Any:
    if isinstance(obj, np.ndarray):
        return _corrupt_ndarray(obj, mask, rng)
    if isinstance(obj, torch.Tensor):
        arr = _corrupt_ndarray(obj.detach().cpu().numpy(), mask, rng)
        out_t = torch.as_tensor(arr, dtype=obj.dtype, device=obj.device)
        if obj.requires_grad:
            out_t = out_t.requires_grad_(True)
        return out_t
    if sp.issparse(obj):
        m_len = len(mask)
        coo = obj.tocoo(copy=True)
        match0 = coo.shape[0] == m_len
        match1 = coo.ndim == 2 and coo.shape[1] == m_len
        if (match0 or match1) and np.any(mask):
            hit = np.zeros(coo.nnz, dtype=bool)
            if match0:
                hit |= mask[coo.row]
            if match1:
                hit |= mask[coo.col]
            if np.any(hit):
                coo.data[hit] = _corrupt_slice(coo.data[hit], rng)
            else:
                held_idx = np.flatnonzero(mask)
                n_add = min(len(held_idx), 32)
                if match0 and coo.shape[1] > 0:
                    new_r = held_idx[:n_add]
                    new_c = rng.integers(0, coo.shape[1], size=n_add)
                elif match1 and coo.shape[0] > 0:
                    new_c = held_idx[:n_add]
                    new_r = rng.integers(0, coo.shape[0], size=n_add)
                else:
                    new_r = np.zeros(0, dtype=np.int64)
                    new_c = np.zeros(0, dtype=np.int64)
                if len(new_r) > 0:
                    zeros = np.zeros(len(new_r), dtype=coo.dtype)
                    new_v = _corrupt_slice(zeros, rng)
                    coo = sp.coo_matrix(
                        (
                            np.concatenate([coo.data, new_v]),
                            (np.concatenate([coo.row, new_r]), np.concatenate([coo.col, new_c])),
                        ),
                        shape=coo.shape,
                        dtype=coo.dtype,
                    )
        return coo.asformat(obj.format)
    if isinstance(obj, dict):
        return {k: _corrupt_held(v, mask, rng) for k, v in obj.items()}
    return type(obj)(_corrupt_held(v, mask, rng) for v in obj) if isinstance(obj, (list, tuple)) else copy.deepcopy(obj)


def _artifact_max_diff(a: Any, b: Any, mask: np.ndarray) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise HardGateViolation(f"Gate 1 (zero_leakage) FAILED: mismatched artifact keys {sorted(a)} vs {sorted(b)}")
        return max((_artifact_max_diff(a[k], b[k], mask) for k in a), default=0.0)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            raise HardGateViolation(f"Gate 1 (zero_leakage) FAILED: mismatched sequence lengths {len(a)} vs {len(b)}")
        return max((_artifact_max_diff(x, y, mask) for x, y in zip(a, b)), default=0.0)
    keep = ~mask
    if sp.issparse(a) or sp.issparse(b):
        if not (sp.issparse(a) and sp.issparse(b)) or a.shape != b.shape:
            raise HardGateViolation("Gate 1 (zero_leakage) FAILED: sparse/dense artifact mismatch")
        sa, sb = a.tocsr(), b.tocsr()
        if sa.shape[0] == len(mask):
            sa, sb = sa[keep], sb[keep]
        if sa.ndim == 2 and sa.shape[1] == len(mask):
            sa, sb = sa[:, keep], sb[:, keep]
        if not (np.all(np.isfinite(sa.data)) and np.all(np.isfinite(sb.data))):
            raise HardGateViolation("Gate 1 (zero_leakage) FAILED: non-finite values in sparse artifact")
        diff = (sa - sb).tocoo()
        return float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    if isinstance(b, torch.Tensor):
        b = b.detach().cpu().numpy()
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise HardGateViolation(f"Gate 1 (zero_leakage) FAILED: invalid/mismatched artifacts {xa.shape} vs {xb.shape}")
    if xa.ndim >= 1 and xa.shape[0] == len(mask):
        xa, xb = xa[keep], xb[keep]
    if xa.ndim >= 2 and xa.shape[1] == len(mask):
        xa, xb = xa[:, keep], xb[:, keep]
    return float(np.max(np.abs(xa - xb))) if xa.size > 0 else 0.0


def assert_zero_leakage(
    fit_fn: Callable[[Any], Any], clean_data: Any, held_mask: np.ndarray,
    *, perturb_fn: Callable[[Any, np.ndarray], Any] | None = None, atol: float = 1e-6, seed: int = 7,
) -> dict[str, Any]:
    """Gate 1: Perturbing held-out artists/users must produce `<= atol` (0.0) diff on train artifacts."""
    mask = np.asarray(held_mask, dtype=bool)
    if not np.any(mask) or np.all(mask):
        raise HardGateViolation("Gate 1 (zero_leakage) requires non-empty held-out AND train partitions")
    out_clean = fit_fn(copy.deepcopy(clean_data))
    pert = perturb_fn(copy.deepcopy(clean_data), mask) if perturb_fn is not None else _corrupt_held(clean_data, mask, np.random.default_rng(seed))
    max_diff = _artifact_max_diff(out_clean, fit_fn(pert), mask)
    if max_diff > float(atol):
        raise HardGateViolation(f"Gate 1 (zero_leakage) FAILED: max_abs_diff={max_diff:.3e} > {atol:.3e}")
    return {"passed": True, "max_abs_diff": max_diff, "atol": float(atol)}


def assert_depth_variance_flat(
    scores: np.ndarray, track_artist_id: np.ndarray,
    *, unseen_masks: np.ndarray | Sequence[np.ndarray] | None = None, max_ratio: float = 1.05,
    max_mean_shift: float = 0.50, high_depth_min: int = 16, fallback_to_max_depth: bool = False,
) -> dict[str, Any]:
    """Gate 2: Unseen-pool `std(score[d>=16]) / std(score[d==0]) <= 1.05` AND bounded depth mean-shift."""
    sc = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    arts = np.asarray(track_artist_id, dtype=np.int64)
    if sc.shape[1] != len(arts) or not np.all(np.isfinite(sc)):
        raise HardGateViolation(f"Gate 2 (depth_variance_flat) FAILED: invalid scores {sc.shape} for {len(arts)} tracks")
    n_other = compute_artist_other_counts(arts)
    eff_hi = int(high_depth_min)
    if fallback_to_max_depth and not np.any(n_other >= float(eff_hi)) and float(n_other.max()) >= 1.0:
        eff_hi = max(1, int(np.quantile(n_other[n_other > 0.0], 0.90)))
    m0, m_hi = (n_other == 0.0), (n_other >= float(eff_hi))
    if unseen_masks is None:
        sc_c = sc - sc.mean(axis=1, keepdims=True)
        v0, v_hi = sc_c[:, m0].ravel(), sc_c[:, m_hi].ravel()
        v_all = sc_c.ravel()
    elif isinstance(unseen_masks, np.ndarray):
        um = unseen_masks.astype(bool)
        um2 = np.broadcast_to(um[None, :] if um.ndim == 1 else um, sc.shape)
        cnt = um2.sum(axis=1, keepdims=True)
        mu = np.where(cnt > 0, np.where(um2, sc, 0.0).sum(axis=1, keepdims=True) / np.maximum(cnt, 1), 0.0)
        sc_c = sc - mu
        v0, v_hi = sc_c[um2 & m0[None, :]], sc_c[um2 & m_hi[None, :]]
        v_all = sc_c[um2]
    else:
        pools = [np.asarray(p, dtype=np.int64) for p in unseen_masks]
        v0_parts: list[np.ndarray] = []
        vhi_parts: list[np.ndarray] = []
        vall_parts: list[np.ndarray] = []
        for ui, p in enumerate(pools):
            if len(p) == 0:
                continue
            mu_u = float(sc[ui, p].mean())
            vall_parts.append(sc[ui, p] - mu_u)
            p0 = p[m0[p]]
            phi = p[m_hi[p]]
            if len(p0) > 0:
                v0_parts.append(sc[ui, p0] - mu_u)
            if len(phi) > 0:
                vhi_parts.append(sc[ui, phi] - mu_u)
        v0 = np.concatenate(v0_parts) if v0_parts else np.zeros(0)
        v_hi = np.concatenate(vhi_parts) if vhi_parts else np.zeros(0)
        v_all = np.concatenate(vall_parts) if vall_parts else np.zeros(0)
    if len(v0) < 2 or len(v_hi) < 2:
        raise HardGateViolation(f"Gate 2 (depth_variance_flat) FAILED: insufficient unseen items (d==0: {len(v0)}, d>={eff_hi}: {len(v_hi)})")
    sd0, sd_hi = float(v0.std()), float(v_hi.std())
    if not (math.isfinite(sd0) and math.isfinite(sd_hi)) or sd0 <= 1e-8 or (sd_hi / sd0) > float(max_ratio):
        raise HardGateViolation(f"Gate 2 (depth_variance_flat) FAILED: unseen std(d>={eff_hi})/std(d==0) = {sd_hi / max(sd0, 1e-12):.4f} > {max_ratio:.4f}")
    sd_all = float(v_all.std()) if len(v_all) > 1 else max(sd0, sd_hi)
    mean_d0, mean_d_hi = float(v0.mean()), float(v_hi.mean())
    mean_shift = abs(mean_d_hi - mean_d0) / max(sd_all, 1e-12)
    if not math.isfinite(mean_shift) or mean_shift > float(max_mean_shift):
        raise HardGateViolation(
            f"Gate 2 (depth_variance_flat) FAILED: normalized depth mean-shift |mean(d>={eff_hi}) - mean(d==0)| / std(all) = "
            f"{mean_shift:.4f} > {max_mean_shift:.4f} (mean_d0={mean_d0:.4f}, mean_d_hi={mean_d_hi:.4f})"
        )
    return {
        "passed": True,
        "ratio": round(sd_hi / sd0, 5),
        "mean_shift": round(mean_shift, 5),
        "std_d0": round(sd0, 5),
        "std_d_high": round(sd_hi, 5),
        "high_depth_min": eff_hi,
        "max_ratio": float(max_ratio),
        "max_mean_shift": float(max_mean_shift),
    }


def assert_beats_placebo_and_null(
    *, candidate_score: float, baseline_score: float,
    placebo_score: float | None = None, placebo_fn: Callable[[], float] | None = None,
    null_scores: Sequence[float] | float | None = None, null_fn: Callable[[], Sequence[float] | float] | None = None,
    random_steer_score: float | None = None, random_steer_fn: Callable[[], float] | None = None,
    min_delta: float = 1e-4, null_chance: float | None = None, null_tol: float = 0.08, allow_tie_baseline: bool = False,
) -> dict[str, Any]:
    """Gate 3: Rejects `param=0` placebos, label-shuffle leakage, and confounded steering controls."""
    cand, base, md = float(candidate_score), float(baseline_score), float(min_delta)
    if not (math.isfinite(cand) and math.isfinite(base) and math.isfinite(md)):
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: non-finite score(s) candidate={cand}, baseline={base}, min_delta={md}")
    if not allow_tie_baseline and (cand - base) <= md:
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: candidate {cand:.5f} <= baseline {base:.5f} + {md:.5f}")
    p_val = float(placebo_fn()) if placebo_fn is not None else (float(placebo_score) if placebo_score is not None else None)
    r_val = float(random_steer_fn()) if random_steer_fn is not None else (float(random_steer_score) if random_steer_score is not None else None)
    raw_null = null_fn() if null_fn is not None else null_scores
    if p_val is not None and not math.isfinite(p_val):
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: non-finite placebo_score={p_val}")
    if r_val is not None and not math.isfinite(r_val):
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: non-finite random_steer_score={r_val}")
    n_mean: float | None = None
    if raw_null is not None:
        null_arr = np.atleast_1d(np.asarray(raw_null, dtype=np.float64))
        if null_arr.size == 0 or not np.all(np.isfinite(null_arr)):
            raise HardGateViolation("Gate 3 (beats_placebo_and_null) FAILED: empty or non-finite null_scores")
        n_mean = float(np.mean(null_arr))
    if p_val is None and n_mean is None and r_val is None:
        raise HardGateViolation("Gate 3 (beats_placebo_and_null) FAILED: at least one control (placebo/null/random_steer) is required")
    if p_val is not None and p_val >= cand - md:
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: param=0 placebo ({p_val:.5f}) matched/beat candidate ({cand:.5f})")
    if n_mean is not None and n_mean >= cand - md:
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: label-shuffle null ({n_mean:.5f}) matched/beat candidate ({cand:.5f})")
    if n_mean is not None and null_chance is not None:
        nc, nt = float(null_chance), float(null_tol)
        if not (math.isfinite(nc) and math.isfinite(nt)):
            raise HardGateViolation("Gate 3 (beats_placebo_and_null) FAILED: non-finite null_chance or null_tol")
        if abs(n_mean - nc) > nt:
            raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: null ({n_mean:.5f}) outside chance {nc:.5f} +/- {nt:.5f}")
    if r_val is not None and r_val >= cand - md:
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: random-subset steering ({r_val:.5f}) matched/beat candidate ({cand:.5f})")
    return {
        "passed": True, "candidate_delta": round(cand - base, 5),
        "placebo_score": round(p_val, 5) if p_val is not None else None,
        "null_mean": round(n_mean, 5) if n_mean is not None else None,
        "random_steer_score": round(r_val, 5) if r_val is not None else None,
    }


def assert_neural_health(
    model: nn.Module, *, max_dead_grad_frac: float = 0.05, min_codebook_util: float = 0.70,
    codebook_indices: np.ndarray | torch.Tensor | None = None, codebook_size: int | None = None,
    codebook_util: float | None = None, extra_grads: torch.Tensor | Sequence[torch.Tensor] | None = None,
    ignore_param_names: Sequence[str] = (),
) -> dict[str, Any]:
    """Gate 4: Require `< 5%` dead gradients and `> 70%` codebook utilization (when quantized)."""
    ignore = set(ignore_param_names)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and n not in ignore]
    if not params:
        raise HardGateViolation("Gate 4 (neural_health) FAILED: model has zero trainable parameters")
    unconn_names: list[str] = []
    tot_e, dead_e = 0, 0
    for name, p in params:
        n_el = int(p.numel())
        tot_e += n_el
        if p.grad is None:
            dead_e += n_el
            unconn_names.append(name)
        elif not torch.all(torch.isfinite(p.grad)):
            raise HardGateViolation(f"Gate 4 (neural_health) FAILED: non-finite gradient in '{name}'")
        else:
            dead_e += int((p.grad == 0.0).sum().item())
    unconn_frac, dead_e_frac, ex_dead_frac = len(unconn_names) / float(len(params)), dead_e / float(max(tot_e, 1)), 0.0
    if extra_grads is not None:
        g_list = [extra_grads] if isinstance(extra_grads, torch.Tensor) else list(extra_grads)
        if any(not torch.all(torch.isfinite(g)) for g in g_list):
            raise HardGateViolation("Gate 4 (neural_health) FAILED: non-finite value in extra_grads")
        ex_dead_frac = sum(int((g == 0.0).sum().item()) for g in g_list) / float(max(sum(int(g.numel()) for g in g_list), 1))
    worst_dead = max(unconn_frac, dead_e_frac, ex_dead_frac)
    max_dg, min_cu = float(max_dead_grad_frac), float(min_codebook_util)
    if not (math.isfinite(max_dg) and math.isfinite(min_cu)):
        raise HardGateViolation("Gate 4 (neural_health) FAILED: non-finite threshold(s)")
    if not math.isfinite(worst_dead) or worst_dead >= max_dg:
        raise HardGateViolation(f"Gate 4 (neural_health) FAILED: dead_grad_frac={worst_dead:.4f} >= {max_dg:.4f} (unconnected={unconn_names[:5]})")
    util_val: float | None = float(codebook_util) if codebook_util is not None else None
    if util_val is not None and not math.isfinite(util_val):
        raise HardGateViolation(f"Gate 4 (neural_health) FAILED: non-finite codebook_util={util_val}")
    if util_val is None and codebook_indices is not None:
        if codebook_size is None or int(codebook_size) <= 0:
            raise HardGateViolation("Gate 4 (neural_health) FAILED: codebook_size > 0 required with codebook_indices")
        idx_np = codebook_indices.detach().cpu().numpy() if isinstance(codebook_indices, torch.Tensor) else np.asarray(codebook_indices)
        if idx_np.size == 0 or (np.issubdtype(idx_np.dtype, np.floating) and not np.all(np.isfinite(idx_np))):
            raise HardGateViolation("Gate 4 (neural_health) FAILED: empty or non-finite codebook_indices")
        util_val = len(np.unique(idx_np)) / float(codebook_size)
    if util_val is not None and (not math.isfinite(util_val) or util_val <= min_cu):
        raise HardGateViolation(f"Gate 4 (neural_health) FAILED: codebook util {100.0 * util_val:.2f}% <= {100.0 * min_cu:.1f}%")
    return {"passed": True, "unconnected_tensor_frac": round(unconn_frac, 5), "dead_elem_frac": round(dead_e_frac, 5), "extra_dead_frac": round(ex_dead_frac, 5), "codebook_util": round(util_val, 5) if util_val is not None else None}


def run_hard_gates(
    *, zero_leakage: dict[str, Any] | None = None, depth_variance: dict[str, Any] | None = None,
    placebo_and_null: dict[str, Any] | None = None, neural_health: dict[str, Any] | None = None, require_all: bool = False,
) -> dict[str, Any]:
    """Execute mandatory pre-leaderboard hard gates; raises `HardGateViolation` loudly on breach."""
    specs = (
        ("zero_leakage", zero_leakage, assert_zero_leakage),
        ("depth_variance", depth_variance, assert_depth_variance_flat),
        ("placebo_and_null", placebo_and_null, assert_beats_placebo_and_null),
        ("neural_health", neural_health, assert_neural_health),
    )
    if require_all:
        missing = [name for name, cfg, _ in specs if cfg is None]
        if missing:
            raise HardGateViolation(f"run_hard_gates(require_all=True) missing required gates: {missing}")
    return {"passed": True, "gates": {name: fn(**cfg) for name, cfg, fn in specs if cfg is not None}}


# --- 3. Unified Benchmark Loaders & Evaluators (`p6`, `ug1k`, `5-fold`, `library.db` ro) ---

def _rank_top(
    scores_1d: np.ndarray,
    pool: np.ndarray,
    arts: np.ndarray,
    top_k: int,
    cap: int | None,
    *,
    tiebreak_zeros: bool = True,
    seed: int = 0,
) -> np.ndarray:
    return fast_rank_subset_artist_capped(
        scores_1d,
        pool,
        arts,
        top_k=top_k,
        max_per_artist=cap,
        tiebreak_zeros=tiebreak_zeros,
        seed=seed,
    )


def _unseen_pools(seen_per_user: Sequence[Sequence[int]], arts: np.ndarray) -> list[np.ndarray]:
    n_art = int(arts.max()) + 1
    out = []
    for seen in seen_per_user:
        sm = np.zeros(n_art, dtype=bool)
        if len(seen) > 0:
            sm[np.asarray(list(seen), dtype=np.int64)] = True
        out.append(np.flatnonzero(~sm[arts]))
    return out


def _cap_feasible_ndcg20(top_k: np.ndarray, targets: set[int], arts: np.ndarray, cap: int | None) -> float:
    if not targets or len(top_k) == 0:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 2.0) for r, idx in enumerate(top_k[:20]) if int(idx) in targets)
    n_feas = min(20, sum(min(int(cap), c) for c in Counter(int(arts[t]) for t in targets).values())) if (cap and cap > 0) else min(20, len(targets))
    return float(dcg / max(sum(1.0 / math.log2(r + 2.0) for r in range(n_feas)), 1e-8))


def _resolve_full_scores(raw: np.ndarray, eval_ctx: dict[str, Any], *, alpha: float = 0.85) -> np.ndarray:
    if "base_scores" in eval_ctx and "cand_indices" in eval_ctx and raw.shape != eval_ctx["base_scores"].shape:
        cands = eval_ctx["cand_indices"]
        return splice_top_k_scores(eval_ctx["base_scores"], [cands[i] for i in range(len(cands))], raw, alpha=alpha)
    return np.asarray(raw, dtype=np.float32)


def _remap_cand_arts(cand_idx: np.ndarray, orig_arts: np.ndarray, arts: np.ndarray) -> np.ndarray:
    c = np.asarray(cand_idx, dtype=np.int64)
    out = np.asarray(orig_arts, dtype=np.int32).copy()
    valid = (c >= 0) & (c < len(arts)) & (out >= 0)
    out[valid] = arts[c[valid]].astype(np.int32)
    return out


def verify_p6_cache_alignment(
    eval_users: Sequence[dict[str, Any]],
    eval_orig_ids: np.ndarray,
    s1: dict[str, np.ndarray],
    s2: dict[str, np.ndarray],
    *,
    ext_40k_eval_orig_ids: np.ndarray | None = None,
    ext_40k_train_orig_ids: np.ndarray | None = None,
) -> None:
    """Fail closed if cached `p6_s1_cache.npz` / `p6_s2_cache.npz` rows are misaligned with `eval_users`."""
    n_u = len(eval_users)
    ev_ids = np.asarray(eval_orig_ids, dtype=np.int64)
    if len(ev_ids) != n_u:
        raise ValueError(f"eval_orig_ids length ({len(ev_ids)}) != eval_users ({n_u})")
    if ext_40k_eval_orig_ids is not None:
        cached_ev = np.sort(np.asarray(ext_40k_eval_orig_ids, dtype=np.int64))
        if not np.array_equal(cached_ev, np.sort(ev_ids)):
            overlap = len(set(cached_ev.tolist()) & set(ev_ids.tolist()))
            raise ValueError(
                f"p6 cache misalignment: ext_lb_train_40k eval_orig_ids only matches {overlap}/{n_u} sampled eval users"
            )
    if ext_40k_train_orig_ids is not None:
        tr_set = set(int(x) for x in np.asarray(ext_40k_train_orig_ids, dtype=np.int64).tolist())
        leaked = tr_set & set(int(x) for x in ev_ids.tolist())
        if leaked:
            raise ValueError(f"p6 zero-leakage violation: {len(leaked)} eval_orig_ids found in train_orig_ids")

    for label, cache in (("p6_s1_cache", s1), ("p6_s2_cache", s2)):
        if "eval_orig_ids" in cache:
            c_ids = np.asarray(cache["eval_orig_ids"], dtype=np.int64)
            if not np.array_equal(c_ids, ev_ids):
                raise ValueError(f"{label} eval_orig_ids does not match sampled eval_users order/IDs")

    base_s1 = np.asarray(s1["base_s1_eval"])
    c_te = np.asarray(s2["C_te"])
    if base_s1.shape[0] != n_u or c_te.shape[0] != n_u:
        raise ValueError(
            f"p6 cache row count mismatch: eval_users={n_u}, base_s1_eval={base_s1.shape}, C_te={c_te.shape}"
        )

    n_train_in_cte = 0
    for ui, u in enumerate(eval_users):
        tr_items = set(int(x) for x in np.asarray(u["c_train_items"][0], dtype=np.int64).tolist())
        cand_row = set(int(x) for x in c_te[ui].tolist() if int(x) >= 0)
        if tr_items & cand_row:
            n_train_in_cte += 1
    if n_train_in_cte > 0:
        raise ValueError(
            f"p6_s2_cache row misalignment: {n_train_in_cte}/{n_u} users have c_train_items inside C_te!"
        )

    if "h_te_idx" in s2 and "h_te_mask" in s2:
        h_idx = np.asarray(s2["h_te_idx"])
        h_mask = np.asarray(s2["h_te_mask"], dtype=bool)
        n_hist_mismatch = 0
        for ui, u in enumerate(eval_users):
            tr_items = set(int(x) for x in np.asarray(u["c_train_items"][0], dtype=np.int64).tolist())
            cached_h = set(int(x) for x in h_idx[ui][h_mask[ui]].tolist())
            if not cached_h.issubset(tr_items):
                n_hist_mismatch += 1
        if n_hist_mismatch > 0:
            raise ValueError(
                f"p6_s2_cache history misalignment: {n_hist_mismatch}/{n_u} users have h_te_idx outside c_train_items!"
            )


def load_p6_context(
    data_dir: Path | None = None,
    *,
    track_artist_id_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Load read-only `bench_p6` context from cached `data/bench_p6` & `data/phase8_wave2`."""
    dd = resolve_data_dir(data_dir)
    bdir, w1, w2 = dd / "bench_p6", dd / "phase8_wave1", dd / "phase8_wave2"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _, track_dom_genre = load_catalog_meta_and_genres(bdir)
    if track_artist_id_override is not None:
        arts = np.asarray(track_artist_id_override, dtype=np.int64)
    elif len(cat_meta) == len(pack.track_artist_id):
        arts = canonicalize_entity_artist_ids(
            np.asarray(pack.track_artist_id, dtype=np.int64),
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
        )
    else:
        arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz",
        pack.held_r6_indices,
        seed=2026,
        track_artist_id_override=arts,
    )
    with np.load(bdir / "bench_1k_cache" / "ext_lb_train_40k.npz", allow_pickle=False) as d:
        pop_p6, plays_p6 = np.asarray(d["train_user_pop"], dtype=np.float64), np.asarray(d["train_play_sum"], dtype=np.float64)
        ext_40k_eval_ids = np.asarray(d["eval_orig_ids"], dtype=np.int64) if "eval_orig_ids" in d.files else None
        ext_40k_train_ids = np.asarray(d["train_orig_ids"], dtype=np.int64) if "train_orig_ids" in d.files else None
    with np.load(w1 / "cache_p6_views.npz", allow_pickle=False) as vp6:
        neutral = np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1).astype(np.float32)
        neutral /= np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8
    s1, s2 = dict(np.load(w2 / "p6_s1_cache.npz", allow_pickle=False)), dict(np.load(w2 / "p6_s2_cache.npz", allow_pickle=False))
    verify_p6_cache_alignment(
        eval_users,
        eval_orig_ids,
        s1,
        s2,
        ext_40k_eval_orig_ids=ext_40k_eval_ids,
        ext_40k_train_orig_ids=ext_40k_train_ids,
    )
    cand_arts_te = _remap_cand_arts(s2["C_te"], s2["A_te"], arts)
    cand_arts_r6 = _remap_cand_arts(s2["C_r6"], s2["A_r6"], arts)
    return {
        "arts": arts, "eval_users": eval_users, "eval_orig_ids": eval_orig_ids, "plays_p6": plays_p6,
        "lt_mask": pop_p6 <= float(np.median(pop_p6[pop_p6 > 0])), "neutral_emb": neutral,
        "track_dom_genre": track_dom_genre, "held_r6": pack.held_r6_indices,
        "base_scores": s1["base_s1_eval"], "cand_indices": s2["C_te"], "X": s2["X_te"], "cand_arts": cand_arts_te,
        "r6_eval_ctx": {"base_scores": s1["base_s1_r6"], "cand_indices": s2["C_r6"], "X": s2["X_r6"], "cand_arts": cand_arts_r6},
    }


def eval_bench_p6(
    plugin: RankerPlugin, ctx: dict[str, Any], *, cap: int | None = 2, alpha: float = 0.85,
    n_boot: int = 200, enforce_depth_gate: bool = True,
    include_bits_metrics: bool = False, bits_tau: float | None = None,
    val_ctx: dict[str, Any] | None = None, pop_prior: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a plugin on `bench_p6` with built-in Gate 2 unseen depth-variance check."""
    sc_cold = _resolve_full_scores(plugin.score(ctx), ctx, alpha=alpha)
    sc_r6 = _resolve_full_scores(plugin.score(ctx["r6_eval_ctx"]), ctx["r6_eval_ctx"], alpha=alpha) if "r6_eval_ctx" in ctx else None
    arts, eval_users, plays, lt_mask = ctx["arts"], ctx["eval_users"], ctx["plays_p6"], ctx["lt_mask"]
    neutral_emb, track_dom_genre, held_r6 = ctx["neutral_emb"], ctx["track_dom_genre"], ctx.get("held_r6")
    unseen_pools = _unseen_pools([u["c_seen_artists"] for u in eval_users], arts)
    depth_gate = assert_depth_variance_flat(sc_cold, arts, unseen_masks=unseen_pools) if enforce_depth_gate else None

    m: dict[str, list[float]] = {k: [] for k in ("ndcg", "cap_feas", "auc", "pr", "ips", "lt", "ua", "ild", "gkl")}
    sticky_nd, r6_nd, by_bkt = [], [], {b: [] for b in ("light_25_40", "med_41_90", "heavy_91_200", "heavy_201p")}
    exposure, n_genres = np.zeros(sc_cold.shape[1], dtype=np.int64), len(MACRO_GENRES)
    for ui, u in enumerate(eval_users):
        cand, tgts = unseen_pools[ui], u["c_test_tracks"]
        top20 = _rank_top(sc_cold[ui], cand, arts, 20, cap, seed=ui)
        np.add.at(exposure, top20[:20], 1)
        rm = extended_rank_metrics(top20, tgts)
        pm = np.isin(cand, np.fromiter(tgts, dtype=np.int64, count=len(tgts)))
        ua, ild = compute_top_k_diversity(top20, arts, neutral_emb, k=20)
        ug = np.bincount(track_dom_genre[u["c_train_items"][0]], minlength=n_genres).astype(np.float64)
        ug /= max(float(ug.sum()), 1.0)
        for k, v in (
            ("ndcg", rm["ndcg@20"]), ("cap_feas", _cap_feasible_ndcg20(top20, tgts, arts, cap)),
            ("auc", fast_roc_auc(sc_cold[ui, cand], pm)), ("pr", fast_pr_auc(sc_cold[ui, cand], pm)),
            ("ips", ips_debiased_ndcg_at_k(top20, tgts, plays, k=20)), ("ua", ua), ("ild", ild),
            ("gkl", genre_calibration_kl(top20[:20], track_dom_genre, ug, n_genres)),
        ):
            m[k].append(v)
        by_bkt.setdefault(u["activity_bucket"], []).append(rm["ndcg@20"])
        lt_t = {t for t in tgts if lt_mask[t]}
        if lt_t:
            m["lt"].append(extended_rank_metrics(_rank_top(sc_cold[ui], cand[lt_mask[cand]], arts, 20, cap, seed=ui * 37 + 1), lt_t)["ndcg@20"])
        if u.get("c_sticky_test_tracks"):
            sticky_nd.append(extended_rank_metrics(top20, u["c_sticky_test_tracks"])["ndcg@20"])
        if sc_r6 is not None and held_r6 is not None and u.get("r6_test_tracks"):
            r6_seen = u.get("r6_seen_artists")
            if r6_seen is None and u.get("r6_train_items") is not None:
                r6_tr = u["r6_train_items"]
                r6_idx = r6_tr[0] if isinstance(r6_tr, tuple) else r6_tr
                r6_seen = {int(arts[int(t)]) for t in r6_idx if 0 <= int(t) < len(arts)}
            if r6_seen:
                r6_pool = held_r6[~np.isin(arts[held_r6], np.fromiter(r6_seen, dtype=np.int64, count=len(r6_seen)))]
            else:
                r6_pool = held_r6
            r6_nd.append(extended_rank_metrics(_rank_top(sc_r6[ui], r6_pool, arts, 20, cap, seed=ui * 43 + 2), u["r6_test_tracks"])["ndcg@20"])
    out = {
        "model": plugin.name, "benchmark": "bench_p6", "cap": cap,
        "cold_ndcg@20": bootstrap_ci(m["ndcg"], n_boot=n_boot),
        "macro_bucket_ndcg@20": round(float(np.mean([np.mean(v) for v in by_bkt.values() if v])), 5),
        "cap_feasible_ndcg@20": round(float(np.mean(m["cap_feas"])), 5),
        "sticky_ndcg@20": round(float(np.mean(sticky_nd)), 5) if sticky_nd else None,
        "ips_cold_ndcg@20": round(float(np.mean(m["ips"])), 5),
        "long_tail_ndcg@20": round(float(np.mean(m["lt"])), 5) if m["lt"] else None,
        "r6_ndcg@20": round(float(np.mean(r6_nd)), 5) if r6_nd else None,
        "roc_auc": round(float(np.mean(m["auc"])), 5),
        "pr_auc": round(float(np.mean(m["pr"])), 5),
        "unique_artists@20": round(float(np.mean(m["ua"])), 3),
        "ild@20": round(float(np.mean(m["ild"])), 5),
        "genre_kl@20": round(float(np.mean(m["gkl"])), 5),
        "coverage@20": round(float(np.mean(exposure > 0)), 5),
        "latency_ms": plugin.latency_ms(ctx), "depth_gate": depth_gate,
    }
    if include_bits_metrics or bits_tau is not None or val_ctx is not None:
        out["bits_metrics"] = _eval_optional_bits_metrics(
            plugin, sc_cold, unseen_pools, [u["c_test_tracks"] for u in eval_users],
            alpha=alpha, bits_tau=bits_tau, val_ctx=val_ctx,
            pop_prior=pop_prior if pop_prior is not None else ctx.get("pop_prior"),
        )
    return out


def load_ug1k_context(data_dir: Path | None = None, *, seed: int = 7) -> dict[str, Any]:
    """Load read-only `bench_underground_1k` context from cached Wave-1/2A artifacts."""
    dd = resolve_data_dir(data_dir)
    corpus = load_ug1k_corpus(dd / "bench_underground_1k", r6_seed=seed)
    with np.load(dd / "phase8_wave1" / "cache_ug1k_views.npz", allow_pickle=False) as vug:
        neutral = np.asarray(vug["neutral_emb"], dtype=np.float32)
    s1, s2 = dict(np.load(dd / "phase8_wave2" / "ug1k_s1_cache.npz", allow_pickle=False)), dict(np.load(dd / "phase8_wave2" / "ug1k_s2_cache.npz", allow_pickle=False))
    return {
        "corpus": corpus, "arts": corpus["track_artist_id"], "neutral_emb": neutral,
        "temporal_ctx": {"base_scores": s1["s1_t"], "cand_indices": s2["C_ug_t"], "X": s2["X_ug_t"], "cand_arts": s2["A_ug_t"]},
        "cold_ctx": {"base_scores": s1["s1_c"], "cand_indices": s2["C_ug_c"], "X": s2["X_ug_c"], "cand_arts": s2["A_ug_c"]},
        "r6_ctx": {"base_scores": s1["s1_r"], "cand_indices": s2["C_ug_r"], "X": s2["X_ug_r"], "cand_arts": s2["A_ug_r"]},
    }


def eval_bench_ug1k(
    plugin: RankerPlugin, ctx: dict[str, Any], *, cap: int | None = None, alpha: float = 0.85,
    n_boot: int = 100, enforce_depth_gate: bool = True,
    include_bits_metrics: bool = False, bits_tau: float | None = None,
    val_ctx: dict[str, Any] | None = None, pop_prior: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a plugin on `bench_underground_1k` with Gate 2 depth-variance check."""
    st = _resolve_full_scores(plugin.score(ctx["temporal_ctx"]), ctx["temporal_ctx"], alpha=alpha)
    sc = _resolve_full_scores(plugin.score(ctx["cold_ctx"]), ctx["cold_ctx"], alpha=alpha)
    sr = _resolve_full_scores(plugin.score(ctx["r6_ctx"]), ctx["r6_ctx"], alpha=alpha)
    arts, corpus = ctx["arts"], ctx["corpus"]
    seen_u = [csp.seen_artists for csp in corpus["c_splits"]]
    unseen_pools = _unseen_pools(seen_u, arts)
    depth_gate = assert_depth_variance_flat(sc, arts, unseen_masks=unseen_pools, fallback_to_max_depth=True) if enforce_depth_gate else None
    res, per_genre, per_tier, _ = evaluate_ug1k_model(corpus, ctx["neutral_emb"], temporal_scores=st, cold_scores=sc, r6_scores=sr, max_per_artist=cap, n_boot=n_boot)
    cd = res["cold_unseen_artist"]
    out = {
        "model": plugin.name, "benchmark": "bench_underground_1k", "cap": cap,
        "cold_ndcg@20": round(float(cd["ndcg@20"]["mean"]), 5),
        "ultra_underground_ndcg@20": round(float(per_tier["ultra_underground"]["cold_ndcg@20"]["mean"]), 5),
        "indie_underground_ndcg@20": round(float(per_tier["indie_underground"]["cold_ndcg@20"]["mean"]), 5),
        "ips_cold_ndcg@20": round(float(cd["ips_cold_ndcg@20"]["mean"]), 5),
        "r6_ndcg@20": round(float(res["zero_play_cold_start"]["ndcg@20"]["mean"]), 5),
        "roc_auc": round(float(cd["roc_auc"]["mean"]), 5), "coverage@20": round(float(cd["catalog_coverage@20"]), 5),
        "by_genre": {g: round(float(v["cold_ndcg@20"]["mean"]), 5) for g, v in per_genre.items() if "cold_ndcg@20" in v},
        "latency_ms": plugin.latency_ms(ctx["cold_ctx"]), "depth_gate": depth_gate,
    }
    if include_bits_metrics or bits_tau is not None or val_ctx is not None:
        out["bits_metrics"] = _eval_optional_bits_metrics(
            plugin, sc, unseen_pools, [csp.test_tracks for csp in corpus["c_splits"]],
            alpha=alpha, bits_tau=bits_tau, val_ctx=val_ctx,
            pop_prior=pop_prior if pop_prior is not None else ctx.get("pop_prior"),
        )
    return out


def eval_strict_5fold(
    plugin: RankerPlugin, f5_ctx: dict[str, Any], *, cap: int | None = 2, alpha: float = 0.85,
    include_bits_metrics: bool = False, bits_tau: float | None = None,
    val_ctx: dict[str, Any] | None = None, pop_prior: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a plugin across clean strict 5-fold 0-play-artist unseen pools."""
    arts, plays = f5_ctx["arts"], f5_ctx["plays"]
    nd_l, st_l, ips_l, hit_l, lat_ms = [], [], [], [], 0.0
    want_bits = include_bits_metrics or bits_tau is not None or val_ctx is not None
    all_sc, all_pools, all_tgts = [], [], []
    for fi, fold in enumerate(f5_ctx["folds"]):
        sc = _resolve_full_scores(plugin.score(fold), fold, alpha=alpha)
        if fi == 0:
            lat_ms = plugin.latency_ms(fold)
        if want_bits:
            all_sc.append(sc)
            all_pools.extend(fold["pools"])
            all_tgts.extend(fold["tgts"])
        for j, (pool, tg, st_tg) in enumerate(zip(fold["pools"], fold["tgts"], fold["sticky"])):
            top = _rank_top(sc[j], pool, arts, 20, cap, seed=fi * 10000 + j)
            rm = extended_rank_metrics(top, tg)
            nd_l.append(rm["ndcg@20"])
            hit_l.append(rm["hit@20"])
            ips_l.append(ips_debiased_ndcg_at_k(top, tg, plays, k=20))
            if st_tg:
                st_l.append(extended_rank_metrics(top, st_tg)["ndcg@20"])
    out = {
        "model": plugin.name, "benchmark": "strict_5fold_0play_artist", "cap": cap, "n_evals": len(nd_l),
        "cold_ndcg@20": round(float(np.mean(nd_l)), 5) if nd_l else 0.0,
        "sticky_ndcg@20": round(float(np.mean(st_l)), 5) if st_l else 0.0,
        "ips_ndcg@20": round(float(np.mean(ips_l)), 5) if ips_l else 0.0,
        "hit@20": round(float(np.mean(hit_l)), 5) if hit_l else 0.0, "latency_ms": lat_ms,
    }
    if want_bits and all_sc:
        out["bits_metrics"] = _eval_optional_bits_metrics(
            plugin, np.concatenate(all_sc, axis=0), all_pools, all_tgts,
            alpha=alpha, bits_tau=bits_tau, val_ctx=val_ctx,
            pop_prior=pop_prior if pop_prior is not None else f5_ctx.get("pop_prior"),
        )
    return out


def load_personal_readonly_context(data_dir: Path | None = None) -> dict[str, Any]:
    """Load clean `PERS-01`/`PERS-02` personal `library.db` context strictly via `mode=ro`."""
    dd = resolve_data_dir(data_dir)
    db_path, emb_dir = dd / "library.db", dd / "embeddings"
    if not (db_path.exists() and emb_dir.exists()):
        raise FileNotFoundError(f"Missing personal library.db or embeddings under {dd}")
    cfg, store = load_config(), load_store(emb_dir)
    uni = build_universe_readonly(db_path, store)
    p_k2i, art_of = {k: i for i, k in enumerate(store.keys)}, dict(zip(uni.keys, uni.artist))
    con_ro = connect_readonly(db_path)
    try:
        for r in con_ro.execute("SELECT id, artist, album_artist FROM tracks"):
            art_of.setdefault(f"track:{r['id']}", primary_artist(r["artist"] or r["album_artist"]))
        for r in con_ro.execute("SELECT id, artist FROM candidates"):
            art_of.setdefault(f"candidate:{r['id']}", primary_artist(r["artist"]))
    finally:
        con_ro.close()

    local = [k for k, s in zip(uni.keys, uni.source) if s == 0 and k in p_k2i]
    prev = [k for k, s in zip(uni.keys, uni.source) if s == 1 and k in p_k2i]
    local_ts = sorted(t for k in local for t in uni.plays.get(k, []))
    cutoff = int(local_ts[int(len(local_ts) * (1.0 - float(cfg.get("eval.test_fraction", 0.3))))])
    end = max(t for t, _ in uni.all_plays) + 1
    lab_c = make_labels(cfg, uni, cutoff, include_feedback=False)
    ql_p, ql_s = dict(zip(lab_c.train_keys, lab_c.ql_plays.tolist())), dict(zip(lab_c.train_keys, lab_c.ql_skips.tolist()))
    ch_idx, ch_pos = [], []
    for k in local:
        q = uni.quodlibet.get(k)
        tr_c = sum(1 for t in uni.plays.get(k, []) if t < cutoff)
        te_c = sum(1 for t in uni.plays.get(k, []) if cutoff <= t < end)
        if tr_c > 0 or ql_p.get(k, 0) > 0 or ql_s.get(k, 0) > 0 or (q and 0 < max(q["last_played"], q["last_started"]) < cutoff):
            continue
        if te_c >= 1 and (not q or int(q["skip_count"]) == 0):
            ch_idx.append(p_k2i[k])
            ch_pos.append(True)
        elif q and int(q["skip_count"]) >= 1 and (int(q["play_count"]) + te_c == 0):
            ch_idx.append(p_k2i[k])
            ch_pos.append(False)

    held = {a for a in sorted({art_of[k] for k in local}) if _hash_holdout(a)}
    a_loc = [k for k in local if art_of[k] in held]
    a_st = [k for k in prev if art_of[k] in held and uni.plays.get(k)]
    return {
        "n_items": len(p_k2i), "cutoff": cutoff, "end": end,
        "chrono_idx": np.asarray(ch_idx, dtype=np.int64), "chrono_pos": np.asarray(ch_pos, dtype=bool),
        "artist_local_idx": np.asarray([p_k2i[k] for k in a_loc], dtype=np.int64),
        "artist_local_gains": np.asarray([math.log2(1.0 + len(uni.plays.get(k, []))) for k in a_loc], dtype=np.float64),
        "artist_sticky_idx": np.asarray([p_k2i[k] for k in a_st], dtype=np.int64),
        "artist_sticky_pos": np.asarray([len(uni.plays[k]) >= 2 for k in a_st], dtype=bool),
    }


def eval_personal_library_ro(plugin: RankerPlugin, ctx: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a plugin on clean read-only personal `library.db` splits (no confounded skip steering)."""
    sc = np.asarray(plugin.score(ctx), dtype=np.float64).ravel()
    ch_i, ch_y, al_i, al_g, as_i, as_y = ctx["chrono_idx"], ctx["chrono_pos"], ctx["artist_local_idx"], ctx["artist_local_gains"], ctx["artist_sticky_idx"], ctx["artist_sticky_pos"]
    return {
        "model": plugin.name, "benchmark": "personal_library_ro",
        "chrono_new_vs_skip_auc": round(float(personal_roc_auc(sc[ch_i], ch_y)), 5) if len(ch_i) > 1 and ch_y.any() and (~ch_y).any() else None,
        "artist_local_ndcg@20": round(float(personal_ndcg(sc[al_i], al_g, k=20)), 5) if len(al_i) > 0 else None,
        "artist_local_auc": round(float(personal_roc_auc(sc[al_i], al_g > 0.0)), 5) if len(al_i) > 1 and (al_g > 0.0).any() and (al_g == 0.0).any() else None,
        "artist_sticky_auc": round(float(personal_roc_auc(sc[as_i], as_y)), 5) if len(as_i) > 1 and as_y.any() and (~as_y).any() else None,
        "latency_ms": plugin.latency_ms(ctx),
    }


def evaluate_plugin(
    plugin: RankerPlugin, *, benchmark: str, ctx: dict[str, Any], train_ctx: dict[str, Any] | None = None,
    run_fit: bool = True, gate_kwargs: dict[str, Any] | None = None, **eval_kwargs: Any,
) -> dict[str, Any]:
    """Canonical frozen entry point: fit -> mandatory `run_hard_gates` -> leaderboard metrics."""
    fit_info = plugin.fit(train_ctx) if (run_fit and train_ctx is not None) else None
    gates_report = run_hard_gates(**gate_kwargs) if gate_kwargs is not None else None
    dispatch = {
        "bench_p6": lambda: eval_bench_p6(plugin, ctx, **eval_kwargs),
        "bench_underground_1k": lambda: eval_bench_ug1k(plugin, ctx, **eval_kwargs),
        "strict_5fold": lambda: eval_strict_5fold(plugin, ctx, **eval_kwargs),
        "personal_library_ro": lambda: eval_personal_library_ro(plugin, ctx),
    }
    if benchmark not in dispatch:
        raise ValueError(f"Unknown benchmark '{benchmark}'. Expected one of {sorted(dispatch)}")
    res = dispatch[benchmark]()
    if fit_info is not None:
        res["fit_info"] = fit_info
    if gates_report is not None:
        res["hard_gates"] = gates_report
    return res


# --- 4. Information-Theoretic Bits-Per-Play & Chinchilla Bayes-Ceiling Scaling ---

_INV_LN2 = 1.0 / math.log(2.0)


def _as_binary_mask(
    arr: Any, *, expected_shape: tuple[int, int], allow_1d_items: bool = False, name: str = "mask",
) -> np.ndarray:
    m = np.asarray(arr)
    n_u, n_i = expected_shape
    if m.ndim == 1:
        if allow_1d_items and m.shape[0] == n_i:
            pass
        elif n_u == 1 and m.shape[0] == n_i:
            m = m[None, :]
        else:
            raise ValueError(f"{name} shape {m.shape} incompatible with scores shape {expected_shape}")
    elif m.ndim == 2:
        if m.shape != expected_shape:
            raise ValueError(f"{name} shape {m.shape} does not match scores shape {expected_shape}")
    else:
        raise ValueError(f"{name} must be 1D or 2D, got shape {m.shape}")
    if m.dtype == np.bool_:
        return m
    if np.issubdtype(m.dtype, np.number) and np.all((m == 0) | (m == 1)):
        return m.astype(bool)
    raise ValueError(f"{name} must be boolean or binary {{0, 1}}, got dtype {m.dtype}")


def _prepare_bits_inputs(
    scores: np.ndarray, pos_mask: np.ndarray, candidate_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    sc = np.asarray(scores)
    if sc.ndim == 1:
        sc = sc[None, :]
    elif sc.ndim != 2:
        raise ValueError(f"scores must be 1D or 2D, got shape {sc.shape}")
    n_u, n_i = sc.shape
    if n_u == 0 or n_i == 0:
        raise ValueError(f"scores must be non-empty, got shape {sc.shape}")
    pm = _as_binary_mask(pos_mask, expected_shape=(n_u, n_i), allow_1d_items=False, name="pos_mask")
    cm = (
        _as_binary_mask(candidate_mask, expected_shape=(n_u, n_i), allow_1d_items=True, name="candidate_mask")
        if candidate_mask is not None
        else None
    )
    return sc, pm, cm


def _prepare_pop_prior(
    pop_prior: np.ndarray,
    *,
    expected_shape: tuple[int, int],
    pop_floor: float,
    candidate_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Validate `pop_prior` and apply `pop_floor` strictly AFTER candidate masking.

    Returns `(pop_arr, pop_log2_q, needs_per_row_post_mask_floor)`:
    - When `needs_per_row_post_mask_floor` is `False`, `pop_arr` is normalized `q` and `pop_log2_q = log2(q)`
      (either `candidate_mask` is None/1D or `pop_floor` cannot bind on any masked candidate subset).
    - When `needs_per_row_post_mask_floor` is `True`, `pop_arr` is the validated raw non-negative prior and
      `_compute_lse_and_stats` applies normalization + `pop_floor` strictly after per-row candidate masking.
    """
    pf = float(pop_floor)
    if not (math.isfinite(pf) and pf > 0.0):
        raise ValueError(f"pop_floor must be finite and > 0, got {pop_floor}")
    n_u, n_i = expected_shape
    raw = np.asarray(pop_prior, dtype=np.float64)
    if raw.ndim == 1:
        if raw.shape != (n_i,):
            raise ValueError(f"1D pop_prior shape {raw.shape} must match n_items={n_i}")
    elif raw.ndim == 2:
        if raw.shape != (n_u, n_i):
            raise ValueError(f"2D pop_prior shape {raw.shape} must match scores shape {expected_shape}")
    else:
        raise ValueError(f"pop_prior must be 1D or 2D, got shape {raw.shape}")
    if not np.all(np.isfinite(raw)) or np.any(raw < 0.0):
        raise ValueError("pop_prior must contain finite non-negative values")
    totals = raw.sum(axis=-1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("pop_prior must have strictly positive total mass")

    if candidate_mask is None:
        q = raw / totals
        q = np.maximum(q, pf)
        q /= q.sum(axis=-1, keepdims=True)
        return q, np.log2(q), False

    if candidate_mask.ndim == 1:
        cm1 = candidate_mask
        raw_m = np.where(cm1, raw, 0.0)
        t_m = raw_m.sum(axis=-1, keepdims=True)
        if raw.ndim == 1:
            if float(t_m.item()) > 0.0:
                q = np.where(cm1, np.maximum(raw_m / t_m, pf), 0.0)
            else:
                q = np.where(cm1, pf, 0.0)
            q_sum = float(q.sum())
            if q_sum > 0.0:
                q = q / q_sum
        else:
            q = np.where(cm1[None, :], np.where(t_m > 0.0, np.maximum(raw_m / np.maximum(t_m, 1e-300), pf), pf), 0.0)
            q_sum = q.sum(axis=-1, keepdims=True)
            q = np.where(q_sum > 0.0, q / np.maximum(q_sum, 1e-300), 0.0)
        log2_q = np.where(q > 0.0, np.log2(np.maximum(q, 1e-300)), 0.0)
        return q, log2_q, False

    # 2D candidate_mask: if every entry already satisfies raw_i / total >= pf, post-mask floor never binds
    # (since masked total <= global total), so the fast BLAS path is exact.
    if np.all(raw >= pf * totals):
        q = raw / totals
        return q, np.log2(q), False
    return raw, None, True


def _exact_row_shifted_lse_and_pos_sum(
    s_row: np.ndarray, p_row: np.ndarray, c_row: np.ndarray | None, beta: float,
) -> tuple[float, float, float]:
    """Return `(lse_shifted, pos_sum_shifted, row_shift)` in float64, subtracting max before `* beta`."""
    s64 = np.asarray(s_row, dtype=np.float64)
    if c_row is None:
        if not np.all(np.isfinite(s64)):
            raise ValueError("scores contain non-finite values on valid candidates")
        m_raw = float(np.max(s64))
        with np.errstate(over="ignore"):
            scaled = (s64 - m_raw) * beta
        lse_s = math.log(float(np.sum(np.exp(scaled))))
        pos_sum_s = float(np.sum(scaled[p_row])) if np.any(p_row) else 0.0
        return lse_s, pos_sum_s, m_raw
    if not np.any(c_row):
        return 0.0, 0.0, 0.0
    valid_s = s64[c_row]
    if not np.all(np.isfinite(valid_s)):
        raise ValueError("scores contain non-finite values on valid candidates")
    m_raw = float(np.max(valid_s))
    with np.errstate(over="ignore"):
        scaled_valid = (valid_s - m_raw) * beta
    lse_s = math.log(float(np.sum(np.exp(scaled_valid))))
    if np.any(p_row):
        with np.errstate(over="ignore"):
            pos_sum_s = float(np.sum((s64[p_row] - m_raw) * beta))
    else:
        pos_sum_s = 0.0
    return lse_s, pos_sum_s, m_raw


def _compute_lse_and_stats(
    sc: np.ndarray,
    pm: np.ndarray,
    cm: np.ndarray | None,
    beta: float,
    *,
    pop_q: np.ndarray | None = None,
    pop_log2_q: np.ndarray | None = None,
    pop_post_mask_floor: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute per-user `(lse_shifted, pos_sum_shifted, row_shift, pos_cnt, n_cand, pop_z, pop_pos_log2)` in float64."""
    n_u, n_i = sc.shape
    lse_shifted = np.zeros(n_u, dtype=np.float64)
    pos_sum_shifted = np.zeros(n_u, dtype=np.float64)
    row_shift = np.zeros(n_u, dtype=np.float64)
    pos_cnt = np.empty(n_u, dtype=np.int64)
    n_cand = np.empty(n_u, dtype=np.int64)
    pop_z = np.empty(n_u, dtype=np.float64) if pop_q is not None else None
    pop_pos_log2 = np.empty(n_u, dtype=np.float64) if pop_q is not None else None

    # Unified cache-blocked float64 + BLAS path (<50 ms on 1,000 x 17,303) with exact per-row fallback.
    chunk = min(32, n_u)
    buf = np.empty((chunk, n_i), dtype=np.float64)
    buf2 = np.empty((chunk, n_i), dtype=np.float64)
    bbuf = np.empty((chunk, n_i), dtype=bool)
    ones = np.ones(n_i, dtype=np.float64)
    c_is_1d = cm is not None and cm.ndim == 1
    c_1d_f64 = cm.astype(np.float64) if c_is_1d and cm is not None else None
    c_1d_count = int(cm.sum()) if c_is_1d and cm is not None else 0
    w_c: np.ndarray | None = None
    w_p: np.ndarray | None = None
    pop_const_z: float | None = None
    if pop_post_mask_floor is None and pop_q is not None and pop_log2_q is not None and pop_q.ndim == 1:
        w_p = np.column_stack([ones, pop_log2_q])
        if cm is None:
            pop_const_z = float(pop_q.sum())
        elif c_is_1d and cm is not None:
            pop_const_z = float(pop_q[cm].sum())
        else:
            w_c = np.column_stack([ones, pop_q])

    for start in range(0, n_u, chunk):
        end = min(start + chunk, n_u)
        k = end - start
        b = buf[:k]
        b2 = buf2[:k]
        p = pm[start:end]
        c = None if cm is None else (cm if c_is_1d else cm[start:end])
        if c is not None:
            np.greater(p, c, out=bbuf[:k])
            if bbuf[:k].any():
                raise ValueError("Positive targets must be a subset of candidate_mask")

        # 1. Load positives into b2 (float64) and compute pos_cnt (+ pop_pos_log2 via BLAS if 1D pop_prior).
        np.copyto(b2, p)
        if pop_post_mask_floor is not None and pop_q is not None and pop_z is not None and pop_pos_log2 is not None and c is not None:
            pos_cnt[start:end] = np.rint(b2 @ ones).astype(np.int64)
            r_src = pop_q[None, :] if pop_q.ndim == 1 else pop_q[start:end]
            r_valid = np.where(c, r_src, 0.0)
            tot_r = r_valid.sum(axis=1, keepdims=True)
            q_chunk = np.where(
                c,
                np.where(tot_r > 0.0, np.maximum(r_valid / np.maximum(tot_r, 1e-300), pop_post_mask_floor), pop_post_mask_floor),
                0.0,
            )
            pop_z[start:end] = q_chunk @ ones
            pop_pos_log2[start:end] = np.where(p, np.log2(np.maximum(q_chunk, 1e-300)), 0.0) @ ones
        elif w_p is not None and pop_pos_log2 is not None:
            pr = b2 @ w_p
            pos_cnt[start:end] = np.rint(pr[:, 0]).astype(np.int64)
            pop_pos_log2[start:end] = pr[:, 1]
        else:
            pos_cnt[start:end] = np.rint(b2 @ ones).astype(np.int64)
            if pop_log2_q is not None and pop_pos_log2 is not None:
                pl_c = pop_log2_q if pop_log2_q.ndim == 1 else pop_log2_q[start:end]
                pop_pos_log2[start:end] = (b2 * pl_c) @ ones

        # 2. Promote scores to float64, subtract row_max BEFORE scaling by beta (exact shift invariance & overflow guard).
        np.copyto(b, sc[start:end])
        row_max = b.max(axis=1, keepdims=True)
        row_min = b.min(axis=1)
        row_shift[start:end] = row_max[:, 0]
        with np.errstate(invalid="ignore", over="ignore"):
            b -= row_max
            b *= beta
            b2 *= b
        pos_sum_shifted[start:end] = b2 @ ones

        # 3. Compute n_cand, float64 pop_z, and masked exp sum via BLAS reductions.
        if c is None:
            n_cand[start:end] = n_i
            if pop_post_mask_floor is None:
                if pop_const_z is not None and pop_z is not None:
                    pop_z[start:end] = pop_const_z
                elif pop_q is not None and pop_z is not None:
                    pop_z[start:end] = (pop_q if pop_q.ndim == 1 else pop_q[start:end]) @ ones
            with np.errstate(invalid="ignore", over="ignore"):
                np.exp(b, out=b)
        elif c_is_1d and c_1d_f64 is not None:
            n_cand[start:end] = c_1d_count
            if pop_post_mask_floor is None:
                if pop_const_z is not None and pop_z is not None:
                    pop_z[start:end] = pop_const_z
                elif pop_q is not None and pop_z is not None:
                    pq_c = pop_q if pop_q.ndim == 1 else pop_q[start:end]
                    pop_z[start:end] = pq_c @ c_1d_f64
            with np.errstate(invalid="ignore", over="ignore"):
                np.exp(b, out=b)
                b *= c_1d_f64
        else:
            np.copyto(b2, c)
            if pop_post_mask_floor is None and w_c is not None and pop_z is not None:
                cr = b2 @ w_c
                n_cand[start:end] = np.rint(cr[:, 0]).astype(np.int64)
                pop_z[start:end] = cr[:, 1]
            else:
                n_cand[start:end] = np.rint(b2 @ ones).astype(np.int64)
                if pop_post_mask_floor is None and pop_q is not None and pop_z is not None:
                    pq_c = pop_q if pop_q.ndim == 1 else pop_q[start:end]
                    pop_z[start:end] = (b2 * pq_c) @ ones
            with np.errstate(invalid="ignore", over="ignore"):
                np.exp(b, out=b)
                b *= b2

        s_exp = b @ ones
        lse_shifted[start:end] = np.log(np.maximum(s_exp, 1e-300))

        # Trigger exact per-row fallback only for active rows (pos_cnt > 0) with non-finite values or underflow.
        bad = (pos_cnt[start:end] > 0) & (
            (~np.isfinite(row_max[:, 0]))
            | (~np.isfinite(row_min))
            | (~np.isfinite(s_exp))
            | (~np.isfinite(pos_sum_shifted[start:end]))
            | (s_exp < 1e-100)
        )
        if np.any(bad):
            for r_i in np.flatnonzero(bad):
                u_i = start + int(r_i)
                c_row = None if cm is None else (cm if c_is_1d else cm[u_i])
                lse_shifted[u_i], pos_sum_shifted[u_i], row_shift[u_i] = _exact_row_shifted_lse_and_pos_sum(
                    sc[u_i], pm[u_i], c_row, beta,
                )

    return lse_shifted, pos_sum_shifted, row_shift, pos_cnt, n_cand, pop_z, pop_pos_log2


def _verify_softmax_normalization(
    sc: np.ndarray,
    cm: np.ndarray | None,
    lse_shifted: np.ndarray,
    row_shift: np.ndarray,
    valid_idx: np.ndarray,
    beta: float,
    *,
    atol: float = 1e-6,
) -> float:
    """Verify finite probabilities in [0, 1] summing to 1.0 over valid candidates."""
    max_err = 0.0
    n_i = sc.shape[1]
    c_is_1d = cm is not None and cm.ndim == 1
    chunk = 32
    for start in range(0, len(valid_idx), chunk):
        rows = valid_idx[start : start + chunk]
        s_sub = np.asarray(sc[rows], dtype=np.float64)
        shift_sub = row_shift[rows, None]
        l_sub = lse_shifted[rows, None]
        if cm is None:
            with np.errstate(over="ignore"):
                probs = np.exp((s_sub - shift_sub) * beta - l_sub)
            if not np.all(np.isfinite(probs)) or np.any(probs < 0.0):
                raise ValueError("Calibrated softmax produced non-finite or negative probabilities")
            err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
        else:
            c_sub = np.broadcast_to(cm, (len(rows), n_i)) if c_is_1d else cm[rows]
            with np.errstate(invalid="ignore", over="ignore"):
                logits = np.where(c_sub, (s_sub - shift_sub) * beta - l_sub, -np.inf)
                probs = np.where(c_sub, np.exp(logits), 0.0)
            if not np.all(np.isfinite(probs)) or np.any(probs < 0.0):
                raise ValueError("Calibrated softmax produced non-finite or negative probabilities")
            err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
        max_err = max(max_err, err)
    if not math.isfinite(max_err) or max_err > float(atol):
        raise ValueError(f"Softmax probability sum drift {max_err:.3e} exceeds tolerance {atol:.3e}")
    return max_err


def calibrate_softmax_temperature(
    val_scores: np.ndarray,
    val_pos_mask: np.ndarray,
    candidate_mask: np.ndarray | None = None,
    *,
    tau_bounds: tuple[float, float] = (1e-3, 1e3),
    objective: str = "user_mean",
    max_iter: int = 100,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Fit a single scalar temperature `tau > 0` strictly on disjoint validation scores/targets.

    Minimizes held-out validation `bits_per_play` (`-mean log2 softmax(s / tau)` over positive
    targets). Never pass test scores here; reuse the returned `tau` unchanged on held-out test sets.
    """
    tau_lo, tau_hi = float(tau_bounds[0]), float(tau_bounds[1])
    if not (math.isfinite(tau_lo) and math.isfinite(tau_hi) and 0.0 < tau_lo < tau_hi):
        raise ValueError(f"tau_bounds must satisfy 0 < lo < hi, got {tau_bounds}")
    if objective not in ("user_mean", "micro"):
        raise ValueError(f"objective must be 'user_mean' or 'micro', got '{objective}'")

    sc, pm, cm = _prepare_bits_inputs(val_scores, val_pos_mask, candidate_mask)
    pos_cnt_all = pm.sum(axis=1, dtype=np.int64)
    valid_idx = np.flatnonzero(pos_cnt_all > 0)
    if valid_idx.size == 0:
        raise ValueError("val_pos_mask contains zero positive targets across all validation users")

    sc_v = sc[valid_idx]
    pm_v = pm[valid_idx]
    cm_v = None if cm is None else (cm if cm.ndim == 1 else cm[valid_idx])

    # Validate inputs & compute uncalibrated tau=1.0 baseline once.
    lse_1, psum_1, _, pcnt_v, _, _, _ = _compute_lse_and_stats(sc_v, pm_v, cm_v, 1.0)
    total_pos = int(pcnt_v.sum())
    uncal_user = float(np.mean((lse_1 - psum_1 / pcnt_v) * _INV_LN2))
    uncal_micro = float(((np.sum(lse_1 * pcnt_v) - np.sum(psum_1)) / float(total_pos)) * _INV_LN2)

    def _loss_at_tau(tau_val: float) -> float:
        lse_t, psum_t, _, _, _, _, _ = _compute_lse_and_stats(sc_v, pm_v, cm_v, 1.0 / float(tau_val))
        if objective == "user_mean":
            return float(np.mean((lse_t - psum_t / pcnt_v) * _INV_LN2))
        return float(((np.sum(lse_t * pcnt_v) - np.sum(psum_t)) / float(total_pos)) * _INV_LN2)

    # Optimize in log(tau) since NLL(1/tau) is convex in 1/tau (hence unimodal in log(tau)).
    res = minimize_scalar(
        lambda log_tau: _loss_at_tau(math.exp(float(log_tau))),
        bounds=(math.log(tau_lo), math.log(tau_hi)),
        method="bounded",
        options={"xatol": float(tol), "maxiter": int(max_iter)},
    )
    cand_taus = [math.exp(float(res.x)), tau_lo, tau_hi]
    if tau_lo <= 1.0 <= tau_hi:
        cand_taus.append(1.0)
    best_tau = cand_taus[0]
    best_loss = _loss_at_tau(best_tau)
    for t_c in cand_taus[1:]:
        l_c = _loss_at_tau(t_c)
        if l_c < best_loss - 1e-12:
            best_loss = l_c
            best_tau = t_c
    # Prefer tau=1.0 cleanly when objective is flat (e.g. constant validation scores).
    if tau_lo <= 1.0 <= tau_hi:
        loss_unit = uncal_user if objective == "user_mean" else uncal_micro
        if loss_unit <= best_loss + 1e-12:
            best_tau = 1.0

    if not (math.isfinite(best_tau) and best_tau > 0.0):
        raise ValueError(f"Calibrated temperature must be finite and > 0, got {best_tau}")

    beta_opt = 1.0 / best_tau
    lse_opt, psum_opt, shift_opt, _, _, _, _ = _compute_lse_and_stats(sc_v, pm_v, cm_v, beta_opt)
    prob_err = _verify_softmax_normalization(sc_v, cm_v, lse_opt, shift_opt, np.arange(len(valid_idx)), beta_opt)
    val_bpp_user = max(0.0, float(np.mean((lse_opt - psum_opt / pcnt_v) * _INV_LN2)))
    val_bpp_micro = max(0.0, float(((np.sum(lse_opt * pcnt_v) - np.sum(psum_opt)) / float(total_pos)) * _INV_LN2))

    return {
        "tau": float(best_tau),
        "val_bits_per_play": val_bpp_user,
        "val_bits_per_play_micro": val_bpp_micro,
        "uncalibrated_val_bits_per_play": max(0.0, uncal_user),
        "uncalibrated_val_bits_per_play_micro": max(0.0, uncal_micro),
        "n_val_users": int(valid_idx.size),
        "n_val_positives": total_pos,
        "objective": objective,
        "tau_bounds": (tau_lo, tau_hi),
        "prob_sum_max_err": float(prob_err),
        "converged": bool(getattr(res, "success", True)),
    }


def compute_bits_per_play_metrics(
    scores: np.ndarray,
    pos_mask: np.ndarray,
    candidate_mask: np.ndarray | None = None,
    tau: float = 1.0,
    pop_prior: np.ndarray | None = None,
    *,
    pop_floor: float = 1e-12,
) -> dict[str, Any]:
    """Compute held-out arithmetic-coding metrics (`bits_per_play`, `bits_saved_vs_uniform`, `bits_saved_vs_pop`).

    Uses a fixed temperature `tau > 0` calibrated strictly on disjoint validation data (never tuned on
    test scores) and an optional train-only, floor-smoothed `pop_prior` so `log2(0)` never occurs.
    """
    tau_f = float(tau)
    if not (math.isfinite(tau_f) and tau_f > 0.0):
        raise ValueError(f"tau must be finite and > 0, got {tau}")

    sc, pm, cm = _prepare_bits_inputs(scores, pos_mask, candidate_mask)
    pop_q, pop_log2_q, needs_post_floor = (
        _prepare_pop_prior(pop_prior, expected_shape=sc.shape, pop_floor=pop_floor, candidate_mask=cm)
        if pop_prior is not None
        else (None, None, False)
    )
    lse, pos_sum, _, pos_cnt, n_cand, pop_z, pop_pos_log2 = _compute_lse_and_stats(
        sc, pm, cm, 1.0 / tau_f, pop_q=pop_q, pop_log2_q=pop_log2_q,
        pop_post_mask_floor=float(pop_floor) if needs_post_floor else None,
    )
    valid = pos_cnt > 0
    if not np.any(valid):
        raise ValueError("pos_mask contains zero positive targets across all users")

    lse_v = lse[valid]
    psum_v = pos_sum[valid]
    pcnt_v = pos_cnt[valid]
    ncand_v = n_cand[valid]
    total_pos = int(pcnt_v.sum())

    user_bpp = np.maximum(0.0, (lse_v - psum_v / pcnt_v) * _INV_LN2)
    bits_per_play = float(np.mean(user_bpp))
    bits_per_play_micro = max(
        0.0, float(((np.sum(lse_v * pcnt_v) - np.sum(psum_v)) / float(total_pos)) * _INV_LN2),
    )

    log2_ncand = np.log2(ncand_v.astype(np.float64))
    uniform_bits = float(np.mean(log2_ncand))
    uniform_bits_micro = float(np.sum(log2_ncand * pcnt_v) / float(total_pos))
    bits_saved_vs_uniform = float(uniform_bits - bits_per_play)
    bits_saved_vs_uniform_micro = float(uniform_bits_micro - bits_per_play_micro)

    pop_bits: float | None = None
    pop_bits_micro: float | None = None
    bits_saved_vs_pop: float | None = None
    bits_saved_vs_pop_micro: float | None = None
    if pop_z is not None and pop_pos_log2 is not None:
        pz_v = pop_z[valid]
        ppl_v = pop_pos_log2[valid]
        log2_pz = np.log2(np.maximum(pz_v, 1e-300))
        user_pop_bpp = np.maximum(0.0, log2_pz - ppl_v / pcnt_v)
        pop_bits = float(np.mean(user_pop_bpp))
        pop_bits_micro = max(
            0.0, float((np.sum(log2_pz * pcnt_v) - np.sum(ppl_v)) / float(total_pos)),
        )
        bits_saved_vs_pop = float(pop_bits - bits_per_play)
        bits_saved_vs_pop_micro = float(pop_bits_micro - bits_per_play_micro)

    return {
        "bits_per_play": bits_per_play,
        "bits_per_play_micro": bits_per_play_micro,
        "uniform_bits": uniform_bits,
        "uniform_bits_micro": uniform_bits_micro,
        "bits_saved_vs_uniform": bits_saved_vs_uniform,
        "bits_saved_vs_uniform_micro": bits_saved_vs_uniform_micro,
        "pop_bits": pop_bits,
        "pop_bits_micro": pop_bits_micro,
        "bits_saved_vs_pop": bits_saved_vs_pop,
        "bits_saved_vs_pop_micro": bits_saved_vs_pop_micro,
        "tau": tau_f,
        "n_users": int(np.sum(valid)),
        "n_positives": total_pos,
        "mean_valid_candidates": float(np.mean(ncand_v)),
    }


def _masks_from_pools_and_targets(
    n_items: int, pools: Sequence[np.ndarray], targets: Sequence[set[int] | Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    n_u = len(pools)
    cand_mask = np.zeros((n_u, n_items), dtype=bool)
    pos_mask = np.zeros((n_u, n_items), dtype=bool)
    for ui, (pool, tgts) in enumerate(zip(pools, targets)):
        p_idx = np.asarray(pool, dtype=np.int64)
        cand_mask[ui, p_idx] = True
        if tgts:
            t_idx = np.fromiter((int(t) for t in tgts), dtype=np.int64, count=len(tgts))
            pos_mask[ui, t_idx] = True
    pos_mask &= cand_mask
    return pos_mask, cand_mask


def _eval_optional_bits_metrics(
    plugin: RankerPlugin,
    test_scores: np.ndarray,
    test_pools: Sequence[np.ndarray],
    test_targets: Sequence[set[int] | Sequence[int]],
    *,
    alpha: float = 0.85,
    bits_tau: float | None = None,
    val_ctx: dict[str, Any] | None = None,
    pop_prior: np.ndarray | None = None,
) -> dict[str, Any]:
    """Zero-leakage optional bits-per-play evaluation glue for harness benchmark runners."""
    cal_report: dict[str, Any] | None = None
    if bits_tau is not None:
        tau_val = float(bits_tau)
        tau_source = "fixed_external"
    elif val_ctx is not None:
        if "val_scores" in val_ctx and "val_pos_mask" in val_ctx:
            cal_report = calibrate_softmax_temperature(
                val_ctx["val_scores"], val_ctx["val_pos_mask"], val_ctx.get("candidate_mask"),
            )
        else:
            score_ctx = val_ctx["cold_ctx"] if ("corpus" in val_ctx and "cold_ctx" in val_ctx) else val_ctx
            val_sc = _resolve_full_scores(plugin.score(score_ctx), score_ctx, alpha=alpha)
            if "pools" in val_ctx and "tgts" in val_ctx:
                val_pools, val_tgts = val_ctx["pools"], val_ctx["tgts"]
            elif "eval_users" in val_ctx and "arts" in val_ctx:
                val_pools = _unseen_pools([u["c_seen_artists"] for u in val_ctx["eval_users"]], val_ctx["arts"])
                val_tgts = [u["c_test_tracks"] for u in val_ctx["eval_users"]]
            elif "corpus" in val_ctx and "arts" in val_ctx:
                val_pools = _unseen_pools([csp.seen_artists for csp in val_ctx["corpus"]["c_splits"]], val_ctx["arts"])
                val_tgts = [csp.test_tracks for csp in val_ctx["corpus"]["c_splits"]]
            else:
                raise ValueError("val_ctx must provide (val_scores, val_pos_mask) or benchmark eval pools/targets")
            val_pm, val_cm = _masks_from_pools_and_targets(val_sc.shape[1], val_pools, val_tgts)
            cal_report = calibrate_softmax_temperature(val_sc, val_pm, val_cm)
        tau_val = float(cal_report["tau"])
        tau_source = "disjoint_val"
    else:
        tau_val = 1.0
        tau_source = "fixed_default_1.0"

    pos_mask, cand_mask = _masks_from_pools_and_targets(test_scores.shape[1], test_pools, test_targets)
    metrics = compute_bits_per_play_metrics(test_scores, pos_mask, cand_mask, tau=tau_val, pop_prior=pop_prior)
    metrics["tau_source"] = tau_source
    if cal_report is not None:
        metrics["val_calibration"] = cal_report
    return metrics


def _parse_chinchilla_measurements(
    measurements: Sequence[tuple[float, float, float] | Sequence[float] | dict[str, float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(measurements, np.ndarray):
        arr = np.asarray(measurements, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"measurements ndarray must have shape (M, 3), got {arr.shape}")
        n_arr, d_arr, l_arr = arr[:, 0], arr[:, 1], arr[:, 2]
    else:
        rows = list(measurements)
        n_list, d_list, l_list = [], [], []
        for idx, row in enumerate(rows):
            if isinstance(row, dict):
                nv = row.get("N_params", row.get("N"))
                dv = row.get("D_samples", row.get("D"))
                lv = row.get("bits_per_play", row.get("L"))
                if nv is None or dv is None or lv is None:
                    raise ValueError(f"measurement[{idx}] dict missing N_params/D_samples/bits_per_play keys")
            else:
                seq = tuple(row)
                if len(seq) != 3:
                    raise ValueError(f"measurement[{idx}] must have 3 elements (N_params, D_samples, bits_per_play)")
                nv, dv, lv = seq
            n_list.append(float(nv))
            d_list.append(float(dv))
            l_list.append(float(lv))
        n_arr = np.asarray(n_list, dtype=np.float64)
        d_arr = np.asarray(d_list, dtype=np.float64)
        l_arr = np.asarray(l_list, dtype=np.float64)

    if len(n_arr) < 4:
        raise ValueError(f"fit_chinchilla_bayes_floor requires >= 4 measurements, got {len(n_arr)}")
    if not (np.all(np.isfinite(n_arr)) and np.all(np.isfinite(d_arr)) and np.all(np.isfinite(l_arr))):
        raise ValueError("measurements must contain only finite numbers")
    if np.any(n_arr <= 0.0) or np.any(d_arr <= 0.0) or np.any(l_arr < 0.0):
        raise ValueError("measurements require N_params > 0, D_samples > 0, and bits_per_play >= 0")
    return n_arr, d_arr, l_arr


def _restart_log_range(bounds: tuple[float, float], pref_lo: float = 0.03, pref_hi: float = 2.5) -> tuple[float, float]:
    lo, hi = float(bounds[0]), float(bounds[1])
    r_lo, r_hi = max(lo, pref_lo), min(hi, pref_hi)
    if r_lo >= r_hi:
        r_lo, r_hi = lo, hi
    return math.log(r_lo), math.log(r_hi)


def _fit_chinchilla_single(
    n_arr: np.ndarray,
    d_arr: np.ndarray,
    l_arr: np.ndarray,
    *,
    huber_delta: float,
    rng: np.random.Generator,
    n_restarts: int,
    alpha_bounds: tuple[float, float],
    beta_bounds: tuple[float, float],
    warm_params: Sequence[tuple[float, float, float, float, float]] = (),
    use_grid: bool = True,
) -> dict[str, Any]:
    log_n = np.log(n_arr)
    log_d = np.log(d_arr)
    log_n0 = float(np.mean(log_n))
    log_d0 = float(np.mean(log_d))
    ln_n = log_n - log_n0
    ln_d = log_d - log_d0
    has_n = float(np.ptp(log_n)) > 1e-12
    has_d = float(np.ptp(log_d)) > 1e-12
    m_cnt = float(len(l_arr))
    l_hi = float(np.max(l_arr)) * 1.5 + 1e-6

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        l_inf, t_a, alpha, t_b, beta = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), float(theta[4])
        u = np.exp(-alpha * ln_n) if has_n else np.zeros_like(ln_n)
        v = np.exp(-beta * ln_d) if has_d else np.zeros_like(ln_d)
        r = (l_inf + t_a * u + t_b * v) - l_arr
        ar = np.abs(r)
        loss = float(np.mean(np.where(ar <= huber_delta, 0.5 * r * r, huber_delta * (ar - 0.5 * huber_delta))))
        psi = np.clip(r, -huber_delta, huber_delta) / m_cnt
        grad = np.array([
            float(np.sum(psi)),
            float(np.sum(psi * u)) if has_n else 0.0,
            float(-np.sum(psi * t_a * u * ln_n)) if has_n else 0.0,
            float(np.sum(psi * v)) if has_d else 0.0,
            float(-np.sum(psi * t_b * v * ln_d)) if has_d else 0.0,
        ], dtype=np.float64)
        return loss, grad

    bounds = [
        (0.0, l_hi),
        (0.0, None) if has_n else (0.0, 0.0),
        alpha_bounds,
        (0.0, None) if has_d else (0.0, 0.0),
        beta_bounds,
    ]

    inits: list[np.ndarray] = []
    for wp in warm_params:
        w_li, w_a, w_al, w_b, w_be = (float(v) for v in wp)
        t_a0 = w_a * math.exp(-w_al * log_n0) if has_n else 0.0
        t_b0 = w_b * math.exp(-w_be * log_d0) if has_d else 0.0
        inits.append(np.array([w_li, t_a0, w_al, t_b0, w_be], dtype=np.float64))
    log_a_lo, log_a_hi = _restart_log_range(alpha_bounds)
    log_b_lo, log_b_hi = _restart_log_range(beta_bounds)
    if use_grid:
        a_lo_g, a_hi_g = max(alpha_bounds[0], 0.15), min(alpha_bounds[1], 1.1)
        b_lo_g, b_hi_g = max(beta_bounds[0], 0.15), min(beta_bounds[1], 1.1)
        if has_n:
            grid_a = tuple(float(v) for v in np.geomspace(a_lo_g, a_hi_g, 4)) if a_lo_g < a_hi_g else tuple(
                float(v) for v in np.geomspace(alpha_bounds[0], alpha_bounds[1], 4)
            )
        else:
            grid_a = (0.5 * (alpha_bounds[0] + alpha_bounds[1]),)
        if has_d:
            grid_b = tuple(float(v) for v in np.geomspace(b_lo_g, b_hi_g, 4)) if b_lo_g < b_hi_g else tuple(
                float(v) for v in np.geomspace(beta_bounds[0], beta_bounds[1], 4)
            )
        else:
            grid_b = (0.5 * (beta_bounds[0] + beta_bounds[1]),)
        scored_starts: list[tuple[float, np.ndarray]] = []
        for a0 in grid_a:
            u = np.exp(-a0 * ln_n) if has_n else np.zeros_like(ln_n)
            for b0 in grid_b:
                v = np.exp(-b0 * ln_d) if has_d else np.zeros_like(ln_d)
                coef, resid = nnls(np.column_stack([np.ones_like(l_arr), u, v]), l_arr)
                scored_starts.append((float(resid), np.array([coef[0], coef[1], a0, coef[2], b0], dtype=np.float64)))
        scored_starts.sort(key=lambda item: item[0])
        n_grid_keep = max(1, min(len(scored_starts), max(n_restarts // 2, 1)))
        inits.extend(s[1] for s in scored_starts[:n_grid_keep])

    while len(inits) < max(int(n_restarts), 1):
        a0 = float(math.exp(rng.uniform(log_a_lo, log_a_hi)))
        b0 = float(math.exp(rng.uniform(log_b_lo, log_b_hi)))
        u = np.exp(-a0 * ln_n) if has_n else np.zeros_like(ln_n)
        v = np.exp(-b0 * ln_d) if has_d else np.zeros_like(ln_d)
        coef, _ = nnls(np.column_stack([np.ones_like(l_arr), u, v]), l_arr)
        jit = rng.uniform(0.8, 1.2, size=3)
        inits.append(np.array([coef[0] * jit[0], coef[1] * jit[1], a0, coef[2] * jit[2], b0], dtype=np.float64))

    best_res = None
    for raw_x0 in inits[: max(int(n_restarts), len(warm_params) + 1)]:
        x0 = np.array([
            min(max(float(raw_x0[0]), 0.0), l_hi),
            max(float(raw_x0[1]), 0.0) if has_n else 0.0,
            min(max(float(raw_x0[2]), alpha_bounds[0]), alpha_bounds[1]),
            max(float(raw_x0[3]), 0.0) if has_d else 0.0,
            min(max(float(raw_x0[4]), beta_bounds[0]), beta_bounds[1]),
        ], dtype=np.float64)
        res = minimize(
            obj_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds,
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 500},
        )
        if best_res is None or float(res.fun) < float(best_res.fun):
            best_res = res

    assert best_res is not None
    theta_opt = np.asarray(best_res.x, dtype=np.float64)
    l_inf, t_a, alpha, t_b, beta = (float(v) for v in theta_opt)
    a_param = float(t_a * math.exp(alpha * log_n0)) if has_n else 0.0
    b_param = float(t_b * math.exp(beta * log_d0)) if has_d else 0.0
    pred = l_inf + (t_a * np.exp(-alpha * ln_n) if has_n else 0.0) + (t_b * np.exp(-beta * ln_d) if has_d else 0.0)
    return {
        "L_inf": l_inf, "A": a_param, "alpha": alpha, "B": b_param, "beta": beta,
        "huber_loss": float(best_res.fun), "pred": pred, "converged": bool(best_res.success),
    }


def fit_chinchilla_bayes_floor(
    measurements: Sequence[tuple[float, float, float] | Sequence[float] | dict[str, float]] | np.ndarray,
    *,
    uniform_bits: float | None = None,
    eval_point: tuple[float, float] | None = None,
    huber_delta: float = 0.05,
    n_restarts: int = 24,
    n_boot: int = 200,
    ci_level: float = 0.95,
    alpha_bounds: tuple[float, float] = (1e-3, 5.0),
    beta_bounds: tuple[float, float] = (1e-3, 5.0),
    boot_use_grid: bool = True,
    boot_restarts: int = 4,
    seed: int = 7,
) -> dict[str, Any]:
    """Fit empirical Chinchilla scaling law `L(N, D) = L_inf + A / N^alpha + B / D^beta`.

    Uses bounded multi-start Huber/L-BFGS-B via `scipy.optimize` (with NNLS warm starts in centered
    log-coordinates) enforcing `L_inf >= 0, A >= 0, B >= 0, alpha > 0, beta > 0`. Returns `L_inf`,
    `pct_of_bayes_optimal = (uniform_bits - L) / (uniform_bits - L_inf)`, bootstrap uncertainty CI,
    and a `data_vs_param_bottleneck` diagnostic at the frontier (or requested `eval_point`).
    """
    n_arr, d_arr, l_arr = _parse_chinchilla_measurements(measurements)
    if float(np.ptp(np.log(n_arr))) <= 1e-12 and float(np.ptp(np.log(d_arr))) <= 1e-12:
        raise ValueError("measurements must vary in at least one of N_params or D_samples")
    if not (math.isfinite(float(huber_delta)) and float(huber_delta) > 0.0):
        raise ValueError(f"huber_delta must be finite and > 0, got {huber_delta}")
    if not (0.0 < float(ci_level) < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    if int(n_restarts) < 1 or int(n_boot) < 0:
        raise ValueError("n_restarts must be >= 1 and n_boot >= 0")
    for b_name, b_pair in (("alpha_bounds", alpha_bounds), ("beta_bounds", beta_bounds)):
        if not (math.isfinite(float(b_pair[0])) and math.isfinite(float(b_pair[1])) and 0.0 < float(b_pair[0]) < float(b_pair[1])):
            raise ValueError(f"{b_name} must satisfy 0 < lo < hi, got {b_pair}")
    if uniform_bits is not None and not (math.isfinite(float(uniform_bits)) and float(uniform_bits) > 0.0):
        raise ValueError(f"uniform_bits must be finite and > 0 when provided, got {uniform_bits}")

    a_b = (float(alpha_bounds[0]), float(alpha_bounds[1]))
    b_b = (float(beta_bounds[0]), float(beta_bounds[1]))
    rng = np.random.default_rng(int(seed))
    fit = _fit_chinchilla_single(
        n_arr, d_arr, l_arr,
        huber_delta=float(huber_delta), rng=rng, n_restarts=int(n_restarts),
        alpha_bounds=a_b, beta_bounds=b_b,
    )

    l_inf, a_val, alpha_val, b_val, beta_val = fit["L_inf"], fit["A"], fit["alpha"], fit["B"], fit["beta"]
    warm_p = (l_inf, a_val, alpha_val, b_val, beta_val)
    pred = fit["pred"]
    resid = pred - l_arr
    rmse = float(np.sqrt(np.mean(resid * resid)))
    max_abs_err = float(np.max(np.abs(resid)))
    ss_tot = float(np.sum((l_arr - np.mean(l_arr)) ** 2))
    r2 = float(1.0 - np.sum(resid * resid) / ss_tot) if ss_tot > 1e-18 else 1.0

    best_idx = int(np.argmin(l_arr))
    best_l = float(l_arr[best_idx])
    u_bits = float(uniform_bits) if uniform_bits is not None else None
    pct_opt: float | None = None
    pct_opt_pts: list[float] | None = None
    if u_bits is not None and u_bits > l_inf:
        denom = u_bits - l_inf
        pct_opt = float((u_bits - best_l) / denom)
        pct_opt_pts = [float((u_bits - float(lv)) / denom) for lv in l_arr]

    # Bootstrap uncertainty CI on L_inf (and pct_of_bayes_optimal when uniform_bits is given).
    boot_linf: list[float] = []
    boot_pct: list[float] = []
    m_len = len(l_arr)
    min_uniq = min(3, len({(float(nv), float(dv)) for nv, dv in zip(n_arr, d_arr)}))
    if int(n_boot) > 0:
        for _ in range(int(n_boot)):
            idx = rng.integers(0, m_len, size=m_len)
            for _attempt in range(10):
                if len(np.unique(idx)) >= min_uniq and (
                    float(np.ptp(np.log(n_arr[idx]))) > 1e-12 or float(np.ptp(np.log(d_arr[idx]))) > 1e-12
                ):
                    break
                idx = rng.integers(0, m_len, size=m_len)
            if float(np.ptp(np.log(n_arr[idx]))) <= 1e-12 and float(np.ptp(np.log(d_arr[idx]))) <= 1e-12:
                continue
            b_fit = _fit_chinchilla_single(
                n_arr[idx], d_arr[idx], l_arr[idx],
                huber_delta=float(huber_delta), rng=rng, n_restarts=max(2, int(boot_restarts)),
                alpha_bounds=a_b, beta_bounds=b_b, warm_params=(warm_p,), use_grid=bool(boot_use_grid),
            )
            b_li = float(b_fit["L_inf"])
            boot_linf.append(b_li)
            if u_bits is not None and u_bits > b_li:
                boot_pct.append(float((u_bits - best_l) / (u_bits - b_li)))

    alpha_tail = 0.5 * (1.0 - float(ci_level))
    if boot_linf:
        arr_li = np.asarray(boot_linf, dtype=np.float64)
        lo_li, hi_li = np.quantile(arr_li, [alpha_tail, 1.0 - alpha_tail])
        l_inf_ci = {
            "mean": float(np.mean(arr_li)), "ci_lo": float(lo_li), "ci_hi": float(hi_li),
            "std": float(np.std(arr_li)), "ci_level": float(ci_level), "n_boot": len(boot_linf),
        }
    else:
        l_inf_ci = {
            "mean": l_inf, "ci_lo": l_inf, "ci_hi": l_inf,
            "std": 0.0, "ci_level": float(ci_level), "n_boot": 0,
        }

    pct_opt_ci: dict[str, Any] | None = None
    if u_bits is not None and pct_opt is not None:
        if boot_pct:
            arr_p = np.asarray(boot_pct, dtype=np.float64)
            lo_p, hi_p = np.quantile(arr_p, [alpha_tail, 1.0 - alpha_tail])
            pct_opt_ci = {
                "mean": float(np.mean(arr_p)), "ci_lo": float(lo_p), "ci_hi": float(hi_p),
                "std": float(np.std(arr_p)), "ci_level": float(ci_level), "n_boot": len(boot_pct),
            }
        else:
            pct_opt_ci = {
                "mean": pct_opt, "ci_lo": pct_opt, "ci_hi": pct_opt,
                "std": 0.0, "ci_level": float(ci_level), "n_boot": 0,
            }

    # Design and identifiability diagnostics (prevent silent claims on collinear, 1D, or underdetermined fits).
    log_n_all = np.log(n_arr)
    log_d_all = np.log(d_arr)
    n_unique_n = int(len(np.unique(np.round(log_n_all, 12))))
    n_unique_d = int(len(np.unique(np.round(log_d_all, 12))))
    n_unique_pts = int(len({(round(float(a), 12), round(float(b), 12)) for a, b in zip(log_n_all, log_d_all)}))
    has_n_var = float(np.ptp(log_n_all)) > 1e-12
    has_d_var = float(np.ptp(log_d_all)) > 1e-12
    n_free_params = 5
    dof = int(n_unique_pts - n_free_params)
    underdetermined = bool(n_unique_pts <= n_free_params)
    log_nd_corr: float | None = None
    if has_n_var and has_d_var:
        corr_v = float(np.corrcoef(log_n_all, log_d_all)[0, 1])
        if math.isfinite(corr_v):
            log_nd_corr = corr_v
    fit_warnings: list[str] = []
    if not has_n_var:
        fit_warnings.append("constant_N: N_params has only 1 unique value; A/N^alpha is confounded with L_inf")
    if not has_d_var:
        fit_warnings.append("constant_D: D_samples has only 1 unique value; B/D^beta is confounded with L_inf")
    if log_nd_corr is not None and abs(log_nd_corr) >= 0.99:
        fit_warnings.append(
            f"collinear_log_ND: |corr(log N, log D)|={abs(log_nd_corr):.4f} >= 0.99; N and D scaling terms cannot be separated"
        )
    if underdetermined:
        fit_warnings.append(
            f"underdetermined: {n_unique_pts} unique (N, D) points <= {n_free_params} free parameters (dof={dof})"
        )
    identifiable = bool(
        has_n_var and has_d_var and (log_nd_corr is not None and abs(log_nd_corr) < 0.99) and (not underdetermined)
    )

    # Data vs parameter bottleneck diagnostic at eval_point (or best observed frontier point).
    if eval_point is not None:
        ref_n, ref_d = float(eval_point[0]), float(eval_point[1])
        if not (math.isfinite(ref_n) and math.isfinite(ref_d) and ref_n > 0.0 and ref_d > 0.0):
            raise ValueError(f"eval_point must contain finite positive (N, D), got {eval_point}")
    else:
        ref_n, ref_d = float(n_arr[best_idx]), float(d_arr[best_idx])

    param_excess = float(a_val * (ref_n ** (-alpha_val)))
    data_excess = float(b_val * (ref_d ** (-beta_val)))
    tot_excess = param_excess + data_excess
    if tot_excess > 1e-15:
        param_frac = param_excess / tot_excess
        data_frac = data_excess / tot_excess
    else:
        param_frac = 0.5
        data_frac = 0.5
    if not identifiable:
        dominant = "unidentifiable"
    elif data_frac > 0.60:
        dominant = "data_limited"
    elif param_frac > 0.60:
        dominant = "param_limited"
    else:
        dominant = "balanced"

    bottleneck = {
        "dominant": dominant,
        "identifiable": identifiable,
        "warnings": list(fit_warnings),
        "ref_N_params": ref_n,
        "ref_D_samples": ref_d,
        "predicted_bits_per_play": float(l_inf + param_excess + data_excess),
        "param_excess_bits": param_excess,
        "data_excess_bits": data_excess,
        "param_excess_frac": float(param_frac),
        "data_excess_frac": float(data_frac),
        "gain_2x_params_bits": float(param_excess * (1.0 - (2.0 ** (-alpha_val)))),
        "gain_2x_data_bits": float(data_excess * (1.0 - (2.0 ** (-beta_val)))),
    }

    return {
        "L_inf": l_inf,
        "A": a_val,
        "alpha": alpha_val,
        "B": b_val,
        "beta": beta_val,
        "huber_loss": float(fit["huber_loss"]),
        "rmse_bits": rmse,
        "max_abs_err_bits": max_abs_err,
        "r2": r2,
        "n_measurements": m_len,
        "n_unique_points": n_unique_pts,
        "n_unique_N": n_unique_n,
        "n_unique_D": n_unique_d,
        "n_free_params": n_free_params,
        "dof": dof,
        "log_nd_corr": log_nd_corr,
        "identifiable": identifiable,
        "underdetermined": underdetermined,
        "warnings": fit_warnings,
        "best_bits_per_play": best_l,
        "uniform_bits": u_bits,
        "pct_of_bayes_optimal": pct_opt,
        "pct_of_bayes_optimal_per_point": pct_opt_pts,
        "L_inf_ci": l_inf_ci,
        "pct_of_bayes_optimal_ci": pct_opt_ci,
        "data_vs_param_bottleneck": bottleneck,
        "predicted_bits_per_play": [float(v) for v in pred],
        "converged": bool(fit["converged"]),
    }
