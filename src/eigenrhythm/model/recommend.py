"""scoring, crates and the demo recommendation export."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.model.bandit import posterior, reset_arms_on_retrain, thompson
from eigenrhythm.textnorm import is_spam_or_digest_title, norm_title, primary_artist_key

log = logging.getLogger(__name__)

SECTIONS = ("early", "peak", "late")


def score_all(cfg: Config, ens, store, version: str, projector=None) -> int:
    from eigenrhythm.device import resolve_device
    from eigenrhythm.model.train import Feats, ensemble_scores
    con = connect(cfg.path("paths.db"))
    keys = list(store.keys)
    use_temp = bool(ens.kw.get("temporal_k", 1) > 1 and store.has_v2)
    use_stems = bool(ens.kw.get("use_stems", False) and store.has_v2)
    dev = resolve_device(cfg.get("model.device", "auto"))
    cf_np = None
    ac_np = None
    msk_np = None
    if (ens.kw.get("cf_dim", 0) > 0 or ens.kw.get("acarec_dim", 0) > 0) and projector is not None:
        from eigenrhythm.model.taste_projector import build_acarec_artist_embeddings, project_store
        cf_np = project_store(projector, store, keys, device=dev)
        if ens.kw.get("acarec_dim", 0) > 0:
            cf_map = {k: cf_np[i] for i, k in enumerate(keys)}
            ac_np, msk_np = build_acarec_artist_embeddings(cfg.path("paths.db"), keys, cf_map)
    import torch
    chunk_sz = 1024 if (use_temp or use_stems) else 4096
    rows = []
    emb_chunks = []
    for i0 in range(0, len(keys), chunk_sz):
        sub_k = keys[i0 : i0 + chunk_sz]
        cf_sub = torch.from_numpy(cf_np[i0 : i0 + chunk_sz]) if (cf_np is not None and ens.kw.get("cf_dim", 0) > 0) else None
        ac_sub = torch.from_numpy(ac_np[i0 : i0 + chunk_sz]) if ac_np is not None else None
        mk_sub = torch.from_numpy(msk_np[i0 : i0 + chunk_sz]) if msk_np is not None else None
        f = Feats(
            store, sub_k, use_temporal=use_temp, use_stems=use_stems,
            cf_emb=cf_sub, artist_cf_emb=ac_sub, artist_cf_mask=mk_sub,
        )
        res = ensemble_scores(
            ens,
            f.omar,
            f.mulan,
            device=dev,
            omar_stems=f.omar_stems,
            stem_active=f.stem_active,
            dynamics=f.dynamics,
            cf_emb=f.cf_emb,
            artist_cf_emb=f.artist_cf_emb,
            artist_cf_mask=f.artist_cf_mask,
        )
        for k, m, s, att in zip(sub_k, res["mean"], res["std"], res["section_att"]):
            t, i = k.split(":")
            rows.append((t, int(i), float(m), float(s), int(np.argmax(att)), version))
        emb_chunks.append(res["emb"].astype(np.float16))
    con.execute("DELETE FROM scores")
    con.executemany("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?)", rows)
    # SERV-03: reset bandit arm accumulators already folded into newly trained scores
    reset_arms_on_retrain(con)
    con.commit()
    emb_all = np.concatenate(emb_chunks, axis=0) if emb_chunks else np.zeros((0, 1), dtype=np.float16)
    np.save(cfg.path("paths.models_dir") / "taste_emb.npy", emb_all)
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
                heard=None, session_bonus: dict[str, float] | None = None) -> list[dict]:
    from eigenrhythm.harvest.graph import is_generic_tag_seed
    rows = [r for r in candidate_rows(con, bucket)
            if r["status"] != "deleted" and not (bucket == "outside" and is_generic_tag_seed(r.get("query")))]
    if heard is not None:
        filtered_rows = []
        for r in rows:
            art = r["artist"] or ""
            tit = r["title"] or ""
            if is_spam_or_digest_title(tit):
                continue
            if heard.heard(art, tit, link=r.get("link"), source_seed=r.get("query")):
                continue
            if bucket == "outside" and hasattr(heard, "is_known_artist") and heard.is_known_artist(
                art, link=r.get("link"), source_seed=r.get("query")
            ):
                continue
            filtered_rows.append(r)
        rows = filtered_rows
    if not rows:
        return []
    mu = np.array([r["mean"] for r in rows], dtype=np.float64)
    if session_bonus:
        mu = mu + np.array([session_bonus.get(f"candidate:{r['id']}", 0.0) for r in rows], dtype=np.float64)
    sd = np.array([r["std"] for r in rows])
    a = np.array([r["alpha"] for r in rows])
    b = np.array([r["beta"] for r in rows])
    if explore:
        theta = thompson(mu, sd, a, b, np.random.default_rng(seed))
    else:
        theta, _ = posterior(mu, sd, a, b)
    order = np.argsort(-theta)
    # artist diversity (EVL-03) + remaster dedup (FM-4): at most 2 per primary artist & 1 per base title
    out, per_artist, seen_titles = [], {}, set()
    for j in order:
        r = rows[j]
        key = primary_artist_key(r["artist"]) or (r["artist"] or "").casefold()
        nt = norm_title(r["title"])
        if nt and (key, nt) in seen_titles:
            continue
        if per_artist.get(key, 0) >= 2:
            continue
        per_artist[key] = per_artist.get(key, 0) + 1
        if nt:
            seen_titles.add((key, nt))
        r["theta"] = float(theta[j])
        if session_bonus:
            r["session_bonus"] = round(float(session_bonus.get(f"candidate:{r['id']}", 0.0)), 4)
        out.append(r)
        if len(out) >= n:
            break
    return out


def write_demo_recommendations(cfg: Config, out: str = "data/demo_recommendations.json", n: int = 20,
                               use_session: bool = False, session_weight: float = 0.35) -> dict:
    from eigenrhythm.harvest.previews import HeardIndex
    from eigenrhythm.model.data import load_store
    con = connect(cfg.path("paths.db"))
    heard = HeardIndex(con)
    store = load_store(cfg.path("paths.embeddings_dir"))
    session_bonus = None
    session_info = {"active": False}
    if use_session:
        from eigenrhythm.model.session import live_session_bonus
        cand_keys = [k for k in store.keys if k.startswith("candidate:")]
        session_bonus, session_info = live_session_bonus(cfg, store, cand_keys, session_weight=session_weight)
    meta_p = cfg.path("paths.models_dir") / "taste_ensemble.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    result = {"generated": time.strftime("%Y-%m-%d %H:%M"), "model_version": meta.get("version"),
              "session": session_info,
              "ranking": "pure exploitation (ensemble mean z-score); the live api uses thompson sampling"}
    for bucket, name in (("deep_cut", "deep_cuts"), ("outside", "outside_scene")):
        picks = rank_bucket(con, bucket, n, explore=False, heard=heard, session_bonus=session_bonus)
        tags = zero_shot_tags(cfg, store, [f"candidate:{p['id']}" for p in picks])
        result[name] = [{
            "rank": i + 1, "artist": p["artist"], "title": p["title"], "album": p["album"], "link": p["link"],
            "seed": p["query"], "score_z": round(p["mean"], 3), "uncertainty": round(p["std"], 3),
            "best_section": SECTIONS[p["best_section"]], "tags": tags.get(f"candidate:{p['id']}", []),
        } for i, p in enumerate(picks)]
        from eigenrhythm.harvest.graph import is_generic_tag_seed
        unheard_pool = [r for r in candidate_rows(con, bucket)
                        if r["status"] != "deleted"
                        and not is_spam_or_digest_title(r["title"])
                        and not (bucket == "outside" and is_generic_tag_seed(r.get("query")))
                        and not heard.heard(r["artist"] or "", r["title"] or "", link=r.get("link"), source_seed=r.get("query"))
                        and not (bucket == "outside" and heard.is_known_artist(r["artist"] or "", link=r.get("link"), source_seed=r.get("query")))]
        result[f"{name}_pool"] = len(unheard_pool)
    con.close()
    p = cfg.resolve(out)
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return {"out": str(p), "deep_cuts": len(result["deep_cuts"]), "outside_scene": len(result["outside_scene"]),
            "pools": [result["deep_cuts_pool"], result["outside_scene_pool"]], "session": session_info}
