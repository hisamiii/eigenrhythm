"""Unified targeted discovery (`eigenrhythm find` and `GET /api/find`).

Supports filtering and ranking by any combination of:
- `--artist`: fuzzy/substring artist match
- `--genre`: genre/tag/query match (+ MuQ-MuLan text-audio similarity when embeddings exist)
- `--label`: indie label / provenance match (`mb-label:`, `discogs-label:`, `quodlibet_tracks.label`)
- `--vibe`: free-text MuQ-MuLan text-audio similarity combined with the learned taste score
- `--limit`: number of items to return
- `--include-heard`: include tracks already in the user's library / listening history
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from rapidfuzz import fuzz

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.harvest.previews import HeardIndex
from eigenrhythm.model.recommend import SECTIONS
from eigenrhythm.textnorm import norm_artist

log = logging.getLogger(__name__)


def _match_text(needle: str, haystack: str | None, threshold: float = 75.0) -> bool:
    if not haystack:
        return False
    n = needle.strip().casefold()
    h = haystack.strip().casefold()
    if n in h:
        return True
    return fuzz.partial_ratio(n, h) >= threshold


def find_tracks(
    cfg: Config,
    *,
    artist: str | None = None,
    genre: str | None = None,
    label: str | None = None,
    vibe: str | None = None,
    limit: int = 20,
    include_heard: bool = False,
    taste_weight: float = 0.35,
    store=None,
    text_encoder: Callable[[list[str]], np.ndarray] | None = None,
) -> dict:
    """Search and rank tracks/candidates by artist, genre, label, and/or MuQ-MuLan vibe."""
    con = connect(cfg.path("paths.db"))
    heard = None if include_heard else HeardIndex(con)

    # collect candidate & track pool
    pool: list[dict] = []

    # 1. candidates (unheard discoveries + optional history if include_heard)
    c_rows = con.execute(
        "SELECT c.id, c.artist, c.title, c.album, c.duration, c.link, c.bucket, c.query, "
        "s.mean, s.std, s.best_section, COALESCE(b.status, 'new') AS status "
        "FROM candidates c "
        "LEFT JOIN scores s ON s.item_type='candidate' AND s.item_id=c.id "
        "LEFT JOIN bandit_arms b ON b.item_type='candidate' AND b.item_id=c.id"
    ).fetchall()
    for r in c_rows:
        if r["status"] == "deleted":
            continue
        if not include_heard:
            if r["bucket"] == "history":
                continue
            if heard and heard.heard(r["artist"] or "", r["title"] or ""):
                continue
        pool.append({
            "id": f"c{r['id']}",
            "key": f"candidate:{r['id']}",
            "type": "candidate",
            "bucket": r["bucket"],
            "artist": r["artist"] or "",
            "title": r["title"] or "",
            "album": r["album"],
            "duration": r["duration"] or 30,
            "link": r["link"],
            "query": r["query"] or "",
            "label": r["query"][len("mb-label:"):] if (r["query"] or "").startswith("mb-label:") else (
                r["query"][len("discogs-label:"):] if (r["query"] or "").startswith("discogs-label:") else ""
            ),
            "genre": r["query"][len("tag:"):] if (r["query"] or "").startswith("tag:") else "",
            "score": float(r["mean"]) if r["mean"] is not None else 0.0,
            "uncertainty": float(r["std"]) if r["std"] is not None else 0.0,
            "best_section": SECTIONS[r["best_section"]] if r["best_section"] is not None else None,
        })

    # 2. local tracks (included when include_heard=True OR when explicitly searching artist/genre/label/vibe and no candidates match)
    if include_heard:
        t_rows = con.execute(
            "SELECT t.id, t.artist, t.title, t.album, t.duration, "
            "q.label, q.genre, s.mean, s.std, s.best_section "
            "FROM tracks t "
            "LEFT JOIN quodlibet_tracks q ON q.track_id=t.id "
            "LEFT JOIN scores s ON s.item_type='track' AND s.item_id=t.id"
        ).fetchall()
        for r in t_rows:
            pool.append({
                "id": f"t{r['id']}",
                "key": f"track:{r['id']}",
                "type": "track",
                "bucket": "library",
                "artist": r["artist"] or "",
                "title": r["title"] or "",
                "album": r["album"],
                "duration": r["duration"],
                "link": None,
                "query": "",
                "label": r["label"] or "",
                "genre": r["genre"] or "",
                "score": float(r["mean"]) if r["mean"] is not None else 0.0,
                "uncertainty": float(r["std"]) if r["std"] is not None else 0.0,
                "best_section": SECTIONS[r["best_section"]] if r["best_section"] is not None else None,
            })
    con.close()

    # apply metadata filters
    filtered = pool
    if artist:
        na = norm_artist(artist)
        filtered = [
            it for it in filtered
            if na in norm_artist(it["artist"])
            or _match_text(artist, it["artist"], threshold=80.0)
        ]
    if label:
        filtered = [
            it for it in filtered
            if _match_text(label, it["label"], threshold=80.0)
            or _match_text(label, it["query"], threshold=80.0)
        ]

    # vibe / genre text-audio similarity via MuQ-MuLan (offline)
    text_query = " ".join(p for p in (vibe, genre) if p).strip()
    sim_by_key: dict[str, float] = {}
    if text_query:
        if store is None:
            from eigenrhythm.model.data import load_store
            store = load_store(cfg.path("paths.embeddings_dir"))
        if len(store):
            qvec = _embed_query_text(cfg, text_query, text_encoder=text_encoder)
            if qvec is not None:
                mulan = store.mulan.astype(np.float32).mean(1)
                mulan = mulan / (np.linalg.norm(mulan, axis=1, keepdims=True) + 1e-8)
                sims = mulan @ qvec
                for idx, k in enumerate(store.keys):
                    sim_by_key[k] = float(sims[idx])

    if genre and not vibe:
        # keep items matching genre tag/query OR top text-audio matches if embeddings exist
        meta_hits = [
            it for it in filtered
            if _match_text(genre, it["genre"], threshold=75.0)
            or _match_text(genre, it["query"], threshold=75.0)
        ]
        if meta_hits:
            filtered = meta_hits

    # rank: combine text similarity (when vibe/genre query used) + normalized taste score
    if filtered:
        raw_scores = np.array([it["score"] for it in filtered], dtype=np.float32)
        s_scale = float(np.abs(raw_scores).max()) + 1e-6
        for it in filtered:
            norm_taste = it["score"] / s_scale
            if text_query and it["key"] in sim_by_key:
                sim = sim_by_key[it["key"]]
                it["similarity"] = round(sim, 4)
                it["rank_score"] = float(sim + taste_weight * norm_taste)
            else:
                it["rank_score"] = float(it["score"])
        filtered.sort(key=lambda it: it["rank_score"], reverse=True)

    # cap per-artist unless searching for a specific artist
    out = []
    per_artist: dict[str, int] = {}
    for it in filtered:
        if not artist:
            ak = it["artist"].casefold()
            if per_artist.get(ak, 0) >= 2:
                continue
            per_artist[ak] = per_artist.get(ak, 0) + 1
        item = {k: v for k, v in it.items() if k not in ("key", "rank_score")}
        out.append(item)
        if len(out) >= limit:
            break

    return {
        "filters": {
            "artist": artist,
            "genre": genre,
            "label": label,
            "vibe": vibe,
            "include_heard": include_heard,
        },
        "total_matched": len(filtered),
        "items": out,
    }


def _embed_query_text(
    cfg: Config,
    text: str,
    text_encoder: Callable[[list[str]], np.ndarray] | None = None,
) -> np.ndarray | None:
    if text_encoder is not None:
        v = np.asarray(text_encoder([text]), dtype=np.float32)[0]
        return v / (np.linalg.norm(v) + 1e-8)
    try:
        from eigenrhythm.audio.encoders import MulanEncoder
        from eigenrhythm.device import resolve_device
        dev = resolve_device(cfg.get("model.device", "auto"))
        enc = MulanEncoder(cfg.get("encoders.mulan_model"), dev)
        v = enc.text([text]).cpu().numpy().astype(np.float32)[0]
        return v / (np.linalg.norm(v) + 1e-8)
    except Exception as e:  # noqa: BLE001
        log.debug("MuLan text tower unavailable (%s); falling back to cached text bank", e)
        p = cfg.path("paths.embeddings_dir") / "texts.npz"
        if not p.exists():
            return None
        d = np.load(p)
        texts, emb = d["texts"].tolist(), d["emb"].astype(np.float32)
        sims = np.array([fuzz.token_set_ratio(text.lower(), t.lower()) for t in texts], dtype=np.float32)
        w = np.exp((sims - sims.max()) / 10.0)
        v = (w[:, None] * emb).sum(0)
        return v / (np.linalg.norm(v) + 1e-8)
