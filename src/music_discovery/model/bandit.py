"""BaRT-style contextual bandit over recommendation arms.

prior per item = taste-ensemble mean z-score mu and epistemic std sigma (disagreement of the 5 members).
explicit feedback moves the posterior: each star / promote adds +1 z, each skip -0.5 z, delete / dislike -1 z,
and shrinks the uncertainty as sigma / sqrt(1 + n). ranking = thompson sample theta ~ N(post_mu, post_sigma),
so uncertain items get explored and confidently good ones exploited (McInerney et al., "explore, exploit,
explain", recsys 2018). the next `mdisc train` also folds the same feedback into the ACT-R labels, so the
taste head itself learns from it locally."""

from __future__ import annotations

import time

import numpy as np

REWARD = {"star": 1.0, "like": 1.0, "promote": 1.0, "skip": -0.5, "dislike": -1.0, "delete": -1.0, "play": 0.25}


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


def record_feedback(con, item_type: str, item_id: int, action: str, value: float | None = None,
                    crate: str | None = None) -> dict:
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
