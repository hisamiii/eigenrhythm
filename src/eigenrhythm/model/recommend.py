"""scoring, crates and the demo recommendation export."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.model.bandit import thompson

log = logging.getLogger(__name__)

SECTIONS = ("early", "peak", "late")


def score_all(cfg: Config, ens, store, version: str) -> int:
    from eigenrhythm.device import resolve_device
    from eigenrhythm.model.train import Feats, ensemble_scores
    con = connect(cfg.path("paths.db"))
    keys = list(store.keys)
    f = Feats(store, keys)
    res = ensemble_scores(ens, f.omar, f.mulan, device=resolve_device(cfg.get("model.device", "auto")))
    rows = []
    for k, m, s, att in zip(keys, res["mean"], res["std"], res["section_att"]):
        t, i = k.split(":")
        rows.append((t, int(i), float(m), float(s), int(np.argmax(att)), version))
    con.execute("DELETE FROM scores")
    con.executemany("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    np.save(cfg.path("paths.models_dir") / "taste_emb.npy", res["emb"].astype(np.float16))
    (cfg.path("paths.models_dir") / "taste_emb_keys.json").write_text(json.dumps(keys))
    con.close()
    return len(rows)


def zero_shot_tags(cfg: Config, store, keys: list[str], top: int = 3) -> dict[str, list[str]]:
    p = cfg.path("paths.embeddings_dir") / "texts.npz"
    if not p.exists() or not keys:
        return {}
    d = np.load(p)
    all_texts = d["texts"].tolist()
    keep = [i for i, t in enumerate(all_texts) if len(t) < 40]  # short tags only
    texts = [all_texts[i] for i in keep]
    T = d["emb"][keep].astype(np.float32)
    T /= (np.linalg.norm(T, axis=1, keepdims=True) + 1e-8)
    # compute hubness baseline over the full embedded catalogue, not just the top picks
    all_M = store.mulan.astype(np.float32).mean(1)
    all_M /= (np.linalg.norm(all_M, axis=1, keepdims=True) + 1e-8)
    hub = (all_M @ T.T).mean(0, keepdims=True)
    M = store.mulan[store.rows(keys)].astype(np.float32).mean(1)
    M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
    S = (M @ T.T) - hub
    return {k: [texts[j] for j in np.argsort(-S[i])[:top]] for i, k in enumerate(keys)}


def candidate_rows(con, bucket: str) -> list[dict]:
    q = ("SELECT c.id, c.artist, c.title, c.album, c.link, c.bucket, c.query, s.mean, s.std, s.best_section, "
         "COALESCE(b.alpha, 0) AS alpha, COALESCE(b.beta, 0) AS beta, COALESCE(b.status, 'new') AS status "
         "FROM candidates c JOIN scores s ON s.item_type='candidate' AND s.item_id=c.id "
         "LEFT JOIN bandit_arms b ON b.item_type='candidate' AND b.item_id=c.id WHERE c.bucket=?")
    return [dict(r) for r in con.execute(q, (bucket,))]


def rank_bucket(con, bucket: str, n: int, explore: bool = True, seed: int | None = None,
                heard=None) -> list[dict]:
    from eigenrhythm.harvest.graph import is_generic_tag_seed
    rows = [r for r in candidate_rows(con, bucket)
            if r["status"] != "deleted" and not (bucket == "outside" and is_generic_tag_seed(r.get("query")))]
    if heard is not None:
        rows = [r for r in rows if not heard.heard(r["artist"] or "", r["title"] or "")]
    if not rows:
        return []
    mu = np.array([r["mean"] for r in rows])
    sd = np.array([r["std"] for r in rows])
    a = np.array([r["alpha"] for r in rows])
    b = np.array([r["beta"] for r in rows])
    if explore:
        theta = thompson(mu, sd, a, b, np.random.default_rng(seed))
    else:
        theta = mu + a - b
    order = np.argsort(-theta)
    # artist diversity: at most 2 per artist in a crate
    out, per_artist = [], {}
    for j in order:
        r = rows[j]
        key = (r["artist"] or "").casefold()
        if per_artist.get(key, 0) >= 2:
            continue
        per_artist[key] = per_artist.get(key, 0) + 1
        r["theta"] = float(theta[j])
        out.append(r)
        if len(out) >= n:
            break
    return out


def write_demo_recommendations(cfg: Config, out: str = "data/demo_recommendations.json", n: int = 20) -> dict:
    from eigenrhythm.harvest.previews import HeardIndex
    from eigenrhythm.model.data import load_store
    con = connect(cfg.path("paths.db"))
    heard = HeardIndex(con)
    store = load_store(cfg.path("paths.embeddings_dir"))
    meta_p = cfg.path("paths.models_dir") / "taste_ensemble.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    result = {"generated": time.strftime("%Y-%m-%d %H:%M"), "model_version": meta.get("version"),
              "ranking": "pure exploitation (ensemble mean z-score); the live api uses thompson sampling"}
    for bucket, name in (("deep_cut", "deep_cuts"), ("outside", "outside_scene")):
        picks = rank_bucket(con, bucket, n, explore=False, heard=heard)
        tags = zero_shot_tags(cfg, store, [f"candidate:{p['id']}" for p in picks])
        result[name] = [{
            "rank": i + 1, "artist": p["artist"], "title": p["title"], "album": p["album"], "link": p["link"],
            "seed": p["query"], "score_z": round(p["mean"], 3), "uncertainty": round(p["std"], 3),
            "best_section": SECTIONS[p["best_section"]], "tags": tags.get(f"candidate:{p['id']}", []),
        } for i, p in enumerate(picks)]
        from eigenrhythm.harvest.graph import is_generic_tag_seed
        unheard_pool = [r for r in candidate_rows(con, bucket)
                        if r["status"] != "deleted"
                        and not (bucket == "outside" and is_generic_tag_seed(r.get("query")))
                        and not heard.heard(r["artist"] or "", r["title"] or "")]
        result[f"{name}_pool"] = len(unheard_pool)
    con.close()
    p = cfg.resolve(out)
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return {"out": str(p), "deep_cuts": len(result["deep_cuts"]), "outside_scene": len(result["outside_scene"]),
            "pools": [result["deep_cuts_pool"], result["outside_scene_pool"]]}
