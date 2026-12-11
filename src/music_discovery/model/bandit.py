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


def posterior(mu: np.ndarray, sigma: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """alpha / beta hold accumulated positive / negative reward (both start at 0 here)."""
    n = alpha + beta
    post_mu = mu + alpha - beta
    post_sd = sigma / np.sqrt(1.0 + n) + 0.05
    return post_mu, post_sd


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
