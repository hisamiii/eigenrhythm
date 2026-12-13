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
import torch
from torch import nn

from eigenrhythm.bench.bench_1k_p6 import MACRO_GENRES, load_catalog_meta_and_genres, sample_stratified_1k_users
from eigenrhythm.bench.eval_suite import bootstrap_ci, fast_roc_auc
from eigenrhythm.bench.fast_eval import (
    compute_top_k_diversity, fast_rank_subset, fast_rank_subset_artist_capped,
    ips_debiased_ndcg_at_k, load_fast_pack,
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

def _corrupt_held(obj: Any, mask: np.ndarray, rng: np.random.Generator) -> Any:
    if isinstance(obj, np.ndarray):
        arr = obj.copy()
        if arr.ndim >= 1 and arr.shape[0] == len(mask) and np.any(mask):
            if np.issubdtype(arr.dtype, np.floating):
                arr[mask] = (-5.0 * arr[mask] + 3.0 + rng.normal(scale=2.0, size=arr[mask].shape)).astype(arr.dtype)
            elif np.issubdtype(arr.dtype, np.integer):
                arr[mask] = arr[mask] + 777
            elif arr.dtype == np.bool_:
                arr[mask] = ~arr[mask]
        return arr
    if isinstance(obj, dict):
        return {k: _corrupt_held(v, mask, rng) for k, v in obj.items()}
    return type(obj)(_corrupt_held(v, mask, rng) for v in obj) if isinstance(obj, (list, tuple)) else copy.deepcopy(obj)


def _artifact_max_diff(a: Any, b: Any, mask: np.ndarray) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        return max((_artifact_max_diff(a[k], b[k], mask) for k in set(a) | set(b)), default=0.0)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return max((_artifact_max_diff(x, y, mask) for x, y in zip(a, b)), default=0.0)
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise HardGateViolation(f"Gate 1 (zero_leakage) FAILED: invalid/mismatched artifacts {xa.shape} vs {xb.shape}")
    keep = ~mask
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
    high_depth_min: int = 16, fallback_to_max_depth: bool = False,
) -> dict[str, Any]:
    """Gate 2: Unseen-pool `std(score[d>=16]) / std(score[d==0]) <= 1.05` (prevents `W1-BUG-2`)."""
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
        v0, v_hi = sc[:, m0].ravel(), sc[:, m_hi].ravel()
    elif isinstance(unseen_masks, np.ndarray):
        um = unseen_masks.astype(bool)
        um2 = um[None, :] if um.ndim == 1 else um
        v0, v_hi = sc[np.broadcast_to(um2 & m0[None, :], sc.shape)], sc[np.broadcast_to(um2 & m_hi[None, :], sc.shape)]
    else:
        pools = [np.asarray(p, dtype=np.int64) for p in unseen_masks]
        v0 = np.concatenate([sc[ui, p[m0[p]]] for ui, p in enumerate(pools)]) if pools else np.zeros(0)
        v_hi = np.concatenate([sc[ui, p[m_hi[p]]] for ui, p in enumerate(pools)]) if pools else np.zeros(0)
    if len(v0) < 2 or len(v_hi) < 2:
        raise HardGateViolation(f"Gate 2 (depth_variance_flat) FAILED: insufficient unseen items (d==0: {len(v0)}, d>={eff_hi}: {len(v_hi)})")
    sd0, sd_hi = float(v0.std()), float(v_hi.std())
    if sd0 <= 1e-8 or (sd_hi / sd0) > float(max_ratio):
        raise HardGateViolation(f"Gate 2 (depth_variance_flat) FAILED: unseen std(d>={eff_hi})/std(d==0) = {sd_hi / max(sd0, 1e-12):.4f} > {max_ratio:.4f}")
    return {"passed": True, "ratio": round(sd_hi / sd0, 5), "std_d0": round(sd0, 5), "std_d_high": round(sd_hi, 5), "high_depth_min": eff_hi, "max_ratio": float(max_ratio)}


def assert_beats_placebo_and_null(
    *, candidate_score: float, baseline_score: float,
    placebo_score: float | None = None, placebo_fn: Callable[[], float] | None = None,
    null_scores: Sequence[float] | float | None = None, null_fn: Callable[[], Sequence[float] | float] | None = None,
    random_steer_score: float | None = None, random_steer_fn: Callable[[], float] | None = None,
    min_delta: float = 1e-4, null_chance: float | None = None, null_tol: float = 0.08, allow_tie_baseline: bool = False,
) -> dict[str, Any]:
    """Gate 3: Rejects `param=0` placebos, label-shuffle leakage, and confounded steering controls."""
    cand, base = float(candidate_score), float(baseline_score)
    if not allow_tie_baseline and (cand - base) <= float(min_delta):
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: candidate {cand:.5f} <= baseline {base:.5f} + {min_delta:.5f}")
    p_val = float(placebo_fn()) if placebo_fn is not None else (float(placebo_score) if placebo_score is not None else None)
    r_val = float(random_steer_fn()) if random_steer_fn is not None else (float(random_steer_score) if random_steer_score is not None else None)
    raw_null = null_fn() if null_fn is not None else null_scores
    n_mean = float(np.mean(np.atleast_1d(np.asarray(raw_null, dtype=np.float64)))) if raw_null is not None else None
    if p_val is None and n_mean is None and r_val is None:
        raise HardGateViolation("Gate 3 (beats_placebo_and_null) FAILED: at least one control (placebo/null/random_steer) is required")
    if p_val is not None and p_val >= cand - float(min_delta):
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: param=0 placebo ({p_val:.5f}) matched/beat candidate ({cand:.5f})")
    if n_mean is not None and n_mean >= cand - float(min_delta):
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: label-shuffle null ({n_mean:.5f}) matched/beat candidate ({cand:.5f})")
    if n_mean is not None and null_chance is not None and abs(n_mean - float(null_chance)) > float(null_tol):
        raise HardGateViolation(f"Gate 3 (beats_placebo_and_null) FAILED: null ({n_mean:.5f}) outside chance {null_chance:.5f} +/- {null_tol:.5f}")
    if r_val is not None and r_val >= cand - float(min_delta):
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
    if worst_dead >= float(max_dead_grad_frac):
        raise HardGateViolation(f"Gate 4 (neural_health) FAILED: dead_grad_frac={worst_dead:.4f} >= {max_dead_grad_frac:.4f} (unconnected={unconn_names[:5]})")
    util_val: float | None = float(codebook_util) if codebook_util is not None else None
    if util_val is None and codebook_indices is not None:
        if codebook_size is None or int(codebook_size) <= 0:
            raise HardGateViolation("Gate 4 (neural_health) FAILED: codebook_size > 0 required with codebook_indices")
        idx_np = codebook_indices.detach().cpu().numpy() if isinstance(codebook_indices, torch.Tensor) else np.asarray(codebook_indices)
        util_val = len(np.unique(idx_np)) / float(codebook_size)
    if util_val is not None and util_val <= float(min_codebook_util):
        raise HardGateViolation(f"Gate 4 (neural_health) FAILED: codebook util {100.0 * util_val:.2f}% <= {100.0 * min_codebook_util:.1f}%")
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

def _rank_top(scores_1d: np.ndarray, pool: np.ndarray, arts: np.ndarray, top_k: int, cap: int | None) -> np.ndarray:
    return fast_rank_subset_artist_capped(scores_1d, pool, arts, top_k=top_k, max_per_artist=cap) if (cap and cap > 0) else fast_rank_subset(scores_1d, pool, top_k=top_k)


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


def load_p6_context(data_dir: Path | None = None) -> dict[str, Any]:
    """Load read-only `bench_p6` context from cached `data/bench_p6` & `data/phase8_wave2`."""
    dd = resolve_data_dir(data_dir)
    bdir, w1, w2 = dd / "bench_p6", dd / "phase8_wave1", dd / "phase8_wave2"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    eval_users, _, _ = sample_stratified_1k_users(bdir / "external_lb_100k.npz", pack.held_r6_indices, seed=2026)
    _, _, track_dom_genre = load_catalog_meta_and_genres(bdir)
    with np.load(bdir / "bench_1k_cache" / "ext_lb_train_40k.npz", allow_pickle=False) as d:
        pop_p6, plays_p6 = np.asarray(d["train_user_pop"], dtype=np.float64), np.asarray(d["train_play_sum"], dtype=np.float64)
    with np.load(w1 / "cache_p6_views.npz", allow_pickle=False) as vp6:
        neutral = np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1).astype(np.float32)
        neutral /= np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8
    s1, s2 = dict(np.load(w2 / "p6_s1_cache.npz", allow_pickle=False)), dict(np.load(w2 / "p6_s2_cache.npz", allow_pickle=False))
    return {
        "arts": pack.track_artist_id, "eval_users": eval_users, "plays_p6": plays_p6,
        "lt_mask": pop_p6 <= float(np.median(pop_p6[pop_p6 > 0])), "neutral_emb": neutral,
        "track_dom_genre": track_dom_genre, "held_r6": pack.held_r6_indices,
        "base_scores": s1["base_s1_eval"], "cand_indices": s2["C_te"], "X": s2["X_te"], "cand_arts": s2["A_te"],
        "r6_eval_ctx": {"base_scores": s1["base_s1_r6"], "cand_indices": s2["C_r6"], "X": s2["X_r6"], "cand_arts": s2["A_r6"]},
    }


def eval_bench_p6(
    plugin: RankerPlugin, ctx: dict[str, Any], *, cap: int | None = 2, alpha: float = 0.85,
    n_boot: int = 200, enforce_depth_gate: bool = True,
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
        top20 = _rank_top(sc_cold[ui], cand, arts, 20, cap)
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
            m["lt"].append(extended_rank_metrics(_rank_top(sc_cold[ui], cand[lt_mask[cand]], arts, 20, cap), lt_t)["ndcg@20"])
        if u.get("c_sticky_test_tracks"):
            sticky_nd.append(extended_rank_metrics(top20, u["c_sticky_test_tracks"])["ndcg@20"])
        if sc_r6 is not None and held_r6 is not None and u.get("r6_test_tracks"):
            r6_nd.append(extended_rank_metrics(_rank_top(sc_r6[ui], held_r6, arts, 20, cap), u["r6_test_tracks"])["ndcg@20"])
    return {
        "model": plugin.name, "benchmark": "bench_p6", "cap": cap,
        "cold_ndcg@20": bootstrap_ci(m["ndcg"], n_boot=n_boot),
        "macro_bucket_ndcg@20": round(float(np.mean([np.mean(v) for v in by_bkt.values() if v])), 5),
        "cap_feasible_ndcg@20": round(float(np.mean(m["cap_feas"])), 5),
        "sticky_ndcg@20": round(float(np.mean(sticky_nd)), 5) if sticky_nd else None,
        "ips_cold_ndcg@20": round(float(np.mean(m["ips"])), 5),
        "long_tail_ndcg@20": round(float(np.mean(m["lt"])), 5) if m["lt"] else None,
        "r6_ndcg@20": round(float(np.mean(r6_nd)), 5) if r6_nd else None,
        "roc_auc": round(float(np.mean(m["auc"])), 5), "unique_artists@20": round(float(np.mean(m["ua"])), 3),
        "ild@20": round(float(np.mean(m["ild"])), 5), "coverage@20": round(float(np.mean(exposure > 0)), 5),
        "latency_ms": plugin.latency_ms(ctx), "depth_gate": depth_gate,
    }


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
) -> dict[str, Any]:
    """Evaluate a plugin on `bench_underground_1k` with Gate 2 depth-variance check."""
    st = _resolve_full_scores(plugin.score(ctx["temporal_ctx"]), ctx["temporal_ctx"], alpha=alpha)
    sc = _resolve_full_scores(plugin.score(ctx["cold_ctx"]), ctx["cold_ctx"], alpha=alpha)
    sr = _resolve_full_scores(plugin.score(ctx["r6_ctx"]), ctx["r6_ctx"], alpha=alpha)
    arts, corpus = ctx["arts"], ctx["corpus"]
    seen_u = [csp.seen_artists for csp in corpus["c_splits"]]
    depth_gate = assert_depth_variance_flat(sc, arts, unseen_masks=_unseen_pools(seen_u, arts), fallback_to_max_depth=True) if enforce_depth_gate else None
    res, per_genre, per_tier, _ = evaluate_ug1k_model(corpus, ctx["neutral_emb"], temporal_scores=st, cold_scores=sc, r6_scores=sr, max_per_artist=cap, n_boot=n_boot)
    cd = res["cold_unseen_artist"]
    return {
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


def eval_strict_5fold(plugin: RankerPlugin, f5_ctx: dict[str, Any], *, cap: int | None = 2, alpha: float = 0.85) -> dict[str, Any]:
    """Evaluate a plugin across clean strict 5-fold 0-play-artist unseen pools."""
    arts, plays = f5_ctx["arts"], f5_ctx["plays"]
    nd_l, st_l, ips_l, hit_l, lat_ms = [], [], [], [], 0.0
    for fi, fold in enumerate(f5_ctx["folds"]):
        sc = _resolve_full_scores(plugin.score(fold), fold, alpha=alpha)
        if fi == 0:
            lat_ms = plugin.latency_ms(fold)
        for j, (pool, tg, st_tg) in enumerate(zip(fold["pools"], fold["tgts"], fold["sticky"])):
            top = _rank_top(sc[j], pool, arts, 20, cap)
            rm = extended_rank_metrics(top, tg)
            nd_l.append(rm["ndcg@20"])
            hit_l.append(rm["hit@20"])
            ips_l.append(ips_debiased_ndcg_at_k(top, tg, plays, k=20))
            if st_tg:
                st_l.append(extended_rank_metrics(top, st_tg)["ndcg@20"])
    return {
        "model": plugin.name, "benchmark": "strict_5fold_0play_artist", "cap": cap, "n_evals": len(nd_l),
        "cold_ndcg@20": round(float(np.mean(nd_l)), 5) if nd_l else 0.0,
        "sticky_ndcg@20": round(float(np.mean(st_l)), 5) if st_l else 0.0,
        "ips_ndcg@20": round(float(np.mean(ips_l)), 5) if ips_l else 0.0,
        "hit@20": round(float(np.mean(hit_l)), 5) if hit_l else 0.0, "latency_ms": lat_ms,
    }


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
