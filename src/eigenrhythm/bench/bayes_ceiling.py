"""Canonical Zero-Inflated Negative Binomial (ZINB) Bayes ceiling estimator (Audit #5 P0-4).

Fixes the three compounding mathematical bugs identified in Audit #5:
  1. Consistent generative process: separates `exposure_zinb` (`Bernoulli(p_exp) * Poisson(lam)`)
     from `poisson_thin` (`Poisson(p_obs * lam)`), matching docstring and code exactly.
  2. Exact ZINB MLE (`fit_zinb_mle`): fits `(r, theta)` under
     `P(c = 0) = (1 - p_exp) + p_exp * (1 + theta)^(-r)`, `P(c = k >= 1) = p_exp * NB(k; r, theta)`
     so structural exposure zeros do NOT collapse `r_hat` or inflate `theta_hat`, and test counts
     are drawn ONCE (never double-thinned).
  3. Artist-cap parity (`cap=2` or arbitrary `cap`): enforces per-artist caps when ranking
     by oracle `lambda` and computing `NDCG@K` / `Recall@K` over the per-user unseen pool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


@dataclass(frozen=True)
class ZINBFit:
    """Maximum-likelihood parameters of `p_exp * NB(r, theta) + (1 - p_exp) * delta_0`."""

    r: float
    theta: float
    p_exp: float
    n_pool: int
    n_pos: int
    neg_log_lik: float
    converged: bool


def _zinb_neg_log_lik(
    log_r: float,
    log_theta: float,
    *,
    n_zero: int,
    pos_counts: np.ndarray,
    p_exp: float,
) -> float:
    r = math.exp(float(np.clip(log_r, -14.0, 8.0)))
    theta = math.exp(float(np.clip(log_theta, -14.0, 12.0)))
    log1p_th = math.log1p(theta)
    log_p0_nb = -r * log1p_th
    p0_nb = math.exp(max(log_p0_nb, -700.0))
    p0_zi = (1.0 - p_exp) + p_exp * p0_nb
    if p0_zi <= 0.0 or not math.isfinite(p0_zi):
        return 1e30

    ll_zero = float(n_zero) * math.log(p0_zi)
    if pos_counts.size == 0:
        return -ll_zero

    log_q = math.log(theta) - log1p_th
    ll_pos = float(
        pos_counts.size * (math.log(p_exp) + log_p0_nb - float(gammaln(r)))
        + np.sum(gammaln(pos_counts + r) - gammaln(pos_counts + 1.0) + pos_counts * log_q)
    )
    total = -(ll_zero + ll_pos)
    return float(total) if math.isfinite(total) else 1e30


def fit_zinb_mle(
    pos_counts: np.ndarray,
    pool_size: int,
    *,
    p_exp: float = 1.0,
) -> ZINBFit:
    """Fit exact Zero-Inflated Negative Binomial `(r, theta)` at fixed exposure probability `p_exp`.

    Parameters
    ----------
    pos_counts:
        1D array of strictly positive (`>= 1`) observed play counts in the user's pool.
    pool_size:
        Total number of items in the user's candidate pool (`>= len(pos_counts)`).
    p_exp:
        Exposure probability in `(0, 1]`. Setting `p_exp = 1.0` recovers exact pure NB MLE.
    """
    pos = np.asarray(pos_counts, dtype=np.float64)
    pos = pos[pos > 0.0]
    n_pool = int(pool_size)
    n_pos = int(pos.size)
    if n_pool < n_pos or n_pool <= 0:
        raise ValueError(f"Invalid pool_size={pool_size} for n_pos={n_pos}")
    pe = float(p_exp)
    if not (0.0 < pe <= 1.0) or not math.isfinite(pe):
        raise ValueError(f"p_exp must be in (0, 1], got {p_exp}")
    n_zero = n_pool - n_pos
    if n_pos == 0:
        return ZINBFit(r=1e-4, theta=1e-4, p_exp=pe, n_pool=n_pool, n_pos=0, neg_log_lik=0.0, converged=True)

    # Method-of-moments initializer adjusted for exposure thinning: E[c] = p_exp * r * theta
    mean_obs = float(np.sum(pos)) / float(n_pool)
    mean_unthinned = mean_obs / pe
    mean_pos = float(np.mean(pos))
    theta0 = max(mean_pos - 1.0, 0.25)
    r0 = max(mean_unthinned / max(theta0, 1e-4), 1e-5)

    def _obj(x: np.ndarray) -> float:
        return _zinb_neg_log_lik(float(x[0]), float(x[1]), n_zero=n_zero, pos_counts=pos, p_exp=pe)

    best_res = None
    for init_pair in [
        (math.log(r0), math.log(theta0)),
        (math.log(max(r0 * 0.5, 1e-5)), math.log(max(theta0 * 2.0, 0.05))),
        (math.log(max(r0 * 2.0, 1e-5)), math.log(max(theta0 * 0.5, 0.05))),
    ]:
        res = minimize(
            _obj,
            x0=np.asarray(init_pair, dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(-13.0, 6.0), (-10.0, 10.0)],
        )
        if best_res is None or float(res.fun) < float(best_res.fun):
            best_res = res

    assert best_res is not None
    r_hat = math.exp(float(best_res.x[0]))
    theta_hat = math.exp(float(best_res.x[1]))
    return ZINBFit(
        r=float(r_hat),
        theta=float(theta_hat),
        p_exp=pe,
        n_pool=n_pool,
        n_pos=n_pos,
        neg_log_lik=float(best_res.fun),
        converged=bool(best_res.success),
    )


def _capped_top_k_indices(
    scores: np.ndarray,
    k: int,
    *,
    artist_ids: np.ndarray | None = None,
    cap: int | None = None,
) -> np.ndarray:
    """Return top-k item indices ordered by descending `scores`, respecting optional per-artist `cap`."""
    n = int(scores.shape[0])
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return np.empty(0, dtype=np.int64)
    if artist_ids is None or cap is None or int(cap) <= 0:
        if k_eff < n:
            part = np.argpartition(-scores, k_eff - 1)[:k_eff]
            return part[np.argsort(-scores[part], kind="mergesort")].astype(np.int64)
        return np.argsort(-scores, kind="mergesort").astype(np.int64)

    cap_i = int(cap)
    arts = np.asarray(artist_ids, dtype=np.int64)
    # Fast shortlist scan before falling back to full sort
    cand_k = min(n, max(k_eff * 8, k_eff + 64))
    if cand_k < n:
        part = np.argpartition(-scores, cand_k - 1)[:cand_k]
        order = part[np.argsort(-scores[part], kind="mergesort")]
    else:
        order = np.argsort(-scores, kind="mergesort")

    picked: list[int] = []
    counts: dict[int, int] = {}
    for idx in order:
        ii = int(idx)
        a = int(arts[ii])
        if a >= 0:
            c = counts.get(a, 0)
            if c >= cap_i:
                continue
            counts[a] = c + 1
        picked.append(ii)
        if len(picked) >= k_eff:
            return np.asarray(picked, dtype=np.int64)

    if cand_k < n:
        full_order = np.argsort(-scores, kind="mergesort")
        picked = []
        counts = {}
        for idx in full_order:
            ii = int(idx)
            a = int(arts[ii])
            if a >= 0:
                c = counts.get(a, 0)
                if c >= cap_i:
                    continue
                counts[a] = c + 1
            picked.append(ii)
            if len(picked) >= k_eff:
                break
    return np.asarray(picked, dtype=np.int64)


def simulate_bayes_ceiling(
    r: float,
    theta: float,
    pool_size: int,
    *,
    p_exp: float = 1.0,
    mode: Literal["exposure_zinb", "poisson_thin", "unthinned_oracle"] = "exposure_zinb",
    k_ndcg: int = 20,
    k_recall: int = 50,
    artist_ids: np.ndarray | None = None,
    cap: int | None = 2,
    n_draws: int = 64,
    seed: int = 7,
) -> dict[str, float]:
    """Monte-Carlo estimate of the Bayes-optimal NDCG@K and Recall@K ceiling.

    Draws latent rates `lam ~ Gamma(r, scale=theta)` ONCE per trial and realizes test counts
    under the exact requested generative process (never double-thinning):
      - `exposure_zinb`: `c' = Bernoulli(p_exp) * Poisson(lam)`
      - `poisson_thin`:  `c' = Poisson(p_exp * lam)`
      - `unthinned_oracle`: `c' = Poisson(lam)`

    Ranks by oracle `lam` subject to optional per-artist `cap` (e.g. `cap=2`).
    """
    n = int(pool_size)
    if n <= 0:
        raise ValueError(f"pool_size must be > 0, got {pool_size}")
    if artist_ids is not None and len(artist_ids) != n:
        raise ValueError(f"artist_ids length {len(artist_ids)} != pool_size {n}")
    pe = float(p_exp)
    if not (0.0 < pe <= 1.0):
        raise ValueError(f"p_exp must be in (0, 1], got {p_exp}")

    rng = np.random.default_rng(int(seed))
    discounts = 1.0 / np.log2(np.arange(2, int(k_ndcg) + 2, dtype=np.float64))
    ndcgs: list[float] = []
    recalls: list[float] = []
    n_pos_list: list[float] = []

    for _ in range(int(n_draws)):
        lam = rng.gamma(shape=float(r), scale=float(theta), size=n)
        if mode == "exposure_zinb":
            c_raw = rng.poisson(lam)
            exposed = rng.random(n) < pe
            c_draw = np.where(exposed, c_raw, 0)
        elif mode == "poisson_thin":
            c_draw = rng.poisson(pe * lam)
        elif mode == "unthinned_oracle":
            c_draw = rng.poisson(lam)
        else:
            raise ValueError(f"Unknown mode={mode!r}")

        pos_mask = c_draw > 0
        n_pos = int(np.sum(pos_mask))
        n_pos_list.append(float(n_pos))
        if n_pos == 0:
            continue

        top_ndcg = _capped_top_k_indices(lam, k_ndcg, artist_ids=artist_ids, cap=cap)
        hits_ndcg = pos_mask[top_ndcg].astype(np.float64)
        dcg = float(np.dot(hits_ndcg, discounts[: len(top_ndcg)]))
        idcg = float(np.sum(discounts[: min(n_pos, len(top_ndcg))]))
        ndcgs.append(dcg / idcg if idcg > 0.0 else 0.0)

        top_rec = _capped_top_k_indices(lam, k_recall, artist_ids=artist_ids, cap=cap)
        recalls.append(float(np.sum(pos_mask[top_rec])) / float(n_pos))

    return {
        "ndcg": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "mean_n_pos": float(np.mean(n_pos_list)) if n_pos_list else 0.0,
        "n_eligible_draws": float(len(ndcgs)),
        "cap": float(cap) if cap is not None else 0.0,
    }
