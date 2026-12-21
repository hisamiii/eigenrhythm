"""BaRT-style contextual bandit over recommendation arms.

prior per item = taste-ensemble mean z-score mu and epistemic std sigma (disagreement of the 5 members).
designed around implicit listening signals (completions, repeats, early skips) with optional explicit
controls. ranking = thompson sample theta ~ N(post_mu, post_sigma), so uncertain items get explored and
confidently good ones exploited (McInerney et al., "explore, exploit, explain", recsys 2018).
the next `mdisc train` folds the same feedback into the graded intensity labels."""

from __future__ import annotations

import time

import numpy as np

REWARD = {
    "love": 2.0,
    "star": 1.0,
    "like": 1.0,
    "promote": 1.0,
    "completed": 0.75,
    "played": 0.35,
    "play": 0.25,
    "meh": -0.5,
    "skip": -0.5,
    "skipped": -0.75,
    "dislike": -1.0,
    "hate": -2.0,
    "delete": -1.0,
}


def posterior(
    mu: np.ndarray,
    sigma: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    *,
    prior_strength: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Normal-Normal conjugate posterior update (SERV-03).

    `alpha` / `beta` hold accumulated positive / negative reward since the last model retrain (both start at 0).
    Shrinks `(alpha - beta)` by `(prior_strength + n)` so repeated plays stay bounded instead of drifting unboundedly.
    """
    mu_f = np.asarray(mu, dtype=np.float64)
    sd_f = np.asarray(sigma, dtype=np.float64)
    a_f = np.maximum(np.asarray(alpha, dtype=np.float64), 0.0)
    b_f = np.maximum(np.asarray(beta, dtype=np.float64), 0.0)
    n = a_f + b_f
    tau0 = float(max(prior_strength, 1e-6))
    # Audit #6 P0-11: shift relative to prior mu so d(post_mu)/d(alpha) > 0 and d(post_mu)/d(beta) < 0
    # everywhere (never inverting "love" into a penalty when mu > 1.0 or "hate" into a reward when mu < -1.0).
    post_mu = mu_f + (a_f - b_f) / (tau0 + n)
    post_sd = sd_f / np.sqrt(1.0 + n) + 0.05
    return post_mu, post_sd


def reset_arms_on_retrain(con, trained_before_ts: float | None = None) -> int:
    """Reset/decay bandit arm counters for feedback already folded into retrained model weights (SERV-03)."""
    if trained_before_ts is None:
        cur = con.execute("UPDATE bandit_arms SET alpha = 0.0, beta = 0.0 WHERE alpha != 0.0 OR beta != 0.0")
        con.commit()
        return int(cur.rowcount)
    # Recompute arm alpha/beta strictly from post-training feedback events only
    con.execute("UPDATE bandit_arms SET alpha = 0.0, beta = 0.0")
    rows = con.execute(
        "SELECT item_type, item_id, action, value FROM feedback WHERE ts > ?",
        (float(trained_before_ts),),
    ).fetchall()
    n_updated = 0
    for t, i, action, value in rows:
        if action not in REWARD:
            continue
        r = REWARD[action] * (1.0 if value is None else float(value))
        con.execute("INSERT OR IGNORE INTO bandit_arms (item_type, item_id, alpha, beta) VALUES (?,?,0,0)", (t, i))
        if r >= 0:
            con.execute("UPDATE bandit_arms SET alpha = alpha + ? WHERE item_type=? AND item_id=?", (r, t, i))
        else:
            con.execute("UPDATE bandit_arms SET beta = beta + ? WHERE item_type=? AND item_id=?", (-r, t, i))
        n_updated += 1
    con.commit()
    return n_updated


def thompson(mu, sigma, alpha, beta, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    pm, ps = posterior(np.asarray(mu, float), np.asarray(sigma, float), np.asarray(alpha, float), np.asarray(beta, float))
    return pm + ps * rng.standard_normal(len(pm))


def implicit_event_action(action: str, listened_seconds: float | None = None,
                          duration_seconds: float | None = None) -> tuple[str, float]:
    """derive normalized (action, weight) from a player event with optional listen/duration seconds."""
    if listened_seconds is None:
        return action, 1.0
    sec = max(0.0, float(listened_seconds))
    dur = float(duration_seconds) if duration_seconds and duration_seconds > 0 else None
    ratio = (sec / dur) if dur else None
    if action in ("skipped", "skip") or (sec < 35.0 and (ratio is None or ratio < 0.45)):
        # very early skip (<15s) penalises harder than a mid-track skip
        w = 1.5 if sec < 15.0 else 1.0
        return "skipped", w
    if action == "completed" or (ratio is not None and ratio >= 0.75) or (ratio is None and sec >= 120.0):
        return "completed", 1.0
    if sec >= 45.0:
        return "played", 1.0
    return action, 1.0


def record_feedback(con, item_type: str, item_id: int, action: str, value: float | None = None,
                    crate: str | None = None, listened_seconds: float | None = None,
                    duration_seconds: float | None = None) -> dict:
    if listened_seconds is not None and action in ("played", "play", "completed", "skipped", "skip"):
        action, auto_val = implicit_event_action(action, listened_seconds, duration_seconds)
        if value is None:
            value = auto_val
    if action not in REWARD:
        raise ValueError(f"unknown action {action!r}; expected one of {sorted(REWARD)}")
    r = REWARD[action] * (1.0 if value is None else float(value))
    con.execute("INSERT INTO feedback (ts, item_type, item_id, action, value, crate) VALUES (?,?,?,?,?,?)",
                (time.time(), item_type, item_id, action, value, crate))
    con.execute("INSERT OR IGNORE INTO bandit_arms (item_type, item_id, alpha, beta) VALUES (?,?,0,0)",
                (item_type, item_id))
    if r >= 0:
        con.execute("UPDATE bandit_arms SET alpha = alpha + ? WHERE item_type=? AND item_id=?", (r, item_type, item_id))
    else:
        con.execute("UPDATE bandit_arms SET beta = beta + ? WHERE item_type=? AND item_id=?", (-r, item_type, item_id))
    status = {"promote": "promoted", "delete": "deleted"}.get(action)
    if status:
        con.execute("UPDATE bandit_arms SET status=? WHERE item_type=? AND item_id=?", (status, item_type, item_id))
    con.commit()
    row = con.execute("SELECT alpha, beta, status, n_shown FROM bandit_arms WHERE item_type=? AND item_id=?",
                      (item_type, item_id)).fetchone()
    return {"item": f"{item_type}:{item_id}", "action": action, "alpha": row[0], "beta": row[1], "status": row[2]}


def mark_shown(con, items: list[tuple[str, int]]) -> None:
    now = time.time()
    for t, i in items:
        con.execute("INSERT OR IGNORE INTO bandit_arms (item_type, item_id, alpha, beta) VALUES (?,?,0,0)", (t, i))
        con.execute("UPDATE bandit_arms SET n_shown = n_shown + 1, last_shown=? WHERE item_type=? AND item_id=?",
                    (now, t, i))
    con.commit()


def impression_fatigue_penalty(
    n_shown: np.ndarray,
    last_shown: np.ndarray,
    *,
    now_ts: float | None = None,
    gamma: float = 0.25,
    cool_hours: float = 48.0,
) -> np.ndarray:
    """Compute exponential impression-fatigue penalty from `n_shown` and `last_shown` (A05, FM-8).

    Unclicked items that were recently shown receive a bounded cool-down penalty that decays
    exponentially over `cool_hours` so fresh discovery items rotate cleanly.
    """
    ns = np.maximum(np.asarray(n_shown, dtype=np.float64), 0.0)
    ls = np.asarray(last_shown, dtype=np.float64)
    now = float(time.time() if now_ts is None else now_ts)
    tau_s = max(float(cool_hours), 0.1) * 3600.0
    age_s = np.maximum(now - ls, 0.0)
    has_shown = (ns > 0.0) & (ls > 0.0)
    recency_decay = np.where(has_shown, np.exp(-age_s / tau_s), 0.0)
    # Concave saturation in repeat count `log1p(n_shown)` so fatigue stays bounded
    pen = float(gamma) * np.log1p(ns) * recency_decay
    return pen.astype(np.float32)


class EBRidgeLinTS:
    """Exact Closed-Form EB-Ridge Linear Thompson Sampling with Rank-1 Sherman-Morrison Updates (A05, FM-8).

    Maintains SPD precision `A_u`, inverse `A_inv = A_u^{-1}`, and RHS `b_u` in O(D^2):
      - `sample_weights(nu)` draws `w_tilde ~ N(w_hat, nu^2 A_u^{-1})` via Cholesky in <0.5 ms CPU
      - `update_feedback(x, reward)` applies an exact O(D^2) rank-1 Sherman-Morrison update so a single
        skip or like immediately generalizes across the entire acoustically similar neighborhood
      - `predictive_std(X)` computes exact epistemic uncertainty `sqrt(diag(X A_u^{-1} X^T))` for
        posterior t-statistic calibration (FM-7).
    """

    def __init__(self, A: np.ndarray, b: np.ndarray):
        A64 = np.asarray(A, dtype=np.float64)
        A64 = 0.5 * (A64 + A64.T)
        D = A64.shape[0]
        self.D = int(D)
        self.A = A64.copy()
        self.b = np.asarray(b, dtype=np.float64).reshape(D).copy()
        self._chol = np.linalg.cholesky(self.A)
        inv_l = np.linalg.solve(self._chol, np.eye(D, dtype=np.float64))
        self.A_inv = inv_l.T @ inv_l
        self.w_hat = self.A_inv @ self.b

    def update_feedback(self, x: np.ndarray, reward: float, *, weight: float = 1.0) -> np.ndarray:
        """Exact rank-1 Sherman-Morrison update: `A <- A + w x x^T`, `b <- b + w * r * x`."""
        xv = np.asarray(x, dtype=np.float64).reshape(self.D)
        w = max(float(weight), 0.0)
        if w <= 0.0:
            return self.w_hat.astype(np.float32)
        v = self.A_inv @ xv
        denom = 1.0 + w * float(xv @ v)
        if denom > 1e-10:
            self.A = self.A + w * np.outer(xv, xv)
            self.A_inv = self.A_inv - (w / denom) * np.outer(v, v)
            self.A_inv = 0.5 * (self.A_inv + self.A_inv.T)
            self.b = self.b + (w * float(reward)) * xv
            self.w_hat = self.A_inv @ self.b
            self._chol = None  # Lazily recompute Cholesky only when sampling
        return self.w_hat.astype(np.float32)

    def predictive_std(self, X: np.ndarray) -> np.ndarray:
        """Compute exact epistemic std `sqrt(max(x^T A^{-1} x, 0))` for `(M, D)` candidates."""
        Xm = np.asarray(X, dtype=np.float64)
        V = Xm @ self.A_inv
        var = np.sum(V * Xm, axis=1)
        return np.sqrt(np.maximum(var, 0.0)).astype(np.float32)

    def sample_weights(self, *, nu: float = 0.25, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw coherent Thompson weight vector `w_tilde ~ N(w_hat, nu^2 A^{-1})`."""
        if nu <= 0.0:
            return self.w_hat.astype(np.float32)
        r = rng or np.random.default_rng()
        if self._chol is None:
            self._chol = np.linalg.cholesky(0.5 * (self.A + self.A.T) + 1e-8 * np.eye(self.D))
        z = r.standard_normal(self.D)
        # If A = L L^T, then A^{-1} = L^{-T} L^{-1}, so L^{-T} z ~ N(0, A^{-1})!
        eps = np.linalg.solve(self._chol.T, z)
        return (self.w_hat + float(nu) * eps).astype(np.float32)

    def score_thompson(
        self,
        X: np.ndarray,
        *,
        nu: float = 0.25,
        n_shown: np.ndarray | None = None,
        last_shown: np.ndarray | None = None,
        fatigue_gamma: float = 0.25,
        cool_hours: float = 48.0,
        now_ts: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Score candidates `(M, D)` with coherent LinTS + optional exponential impression fatigue."""
        w = self.sample_weights(nu=nu, rng=rng)
        sc = (np.asarray(X, dtype=np.float32) @ w).astype(np.float32)
        if n_shown is not None and last_shown is not None and fatigue_gamma > 0.0:
            sc = sc - impression_fatigue_penalty(
                n_shown, last_shown, now_ts=now_ts, gamma=fatigue_gamma, cool_hours=cool_hours
            )
        return sc
