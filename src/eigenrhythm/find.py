"""Unified targeted discovery (`eigenrhythm find` and `GET /api/find`).

Supports filtering and ranking by any combination of:
- `--artist`: fuzzy/substring artist match
- `--genre`: genre/tag/query match (+ MuQ-MuLan text-audio similarity when embeddings exist)
- `--label`: indie label / provenance match (`mb-label:`, `discogs-label:`, `quodlibet_tracks.label`)
- `--vibe`: free-text MuQ-MuLan text-audio similarity combined with the learned taste score
- `--drums-like`: zero-shot stem arithmetic matching the `drums` stem of a reference track/artist
- `--melody-like`: zero-shot stem arithmetic matching the `other` (melody/harmony) stem of a reference track/artist
- `--vocals-like`: zero-shot stem arithmetic matching the `vocals` stem of a reference track/artist
- `--no-vocals`: exclude tracks with active vocals (using `stem_active` + `vocal_presence_ratio`)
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
from eigenrhythm.textnorm import is_spam_or_digest_title, norm_artist, norm_title, primary_artist_key

log = logging.getLogger(__name__)


def _match_text(needle: str, haystack: str | None, threshold: float = 75.0) -> bool:
    if not haystack:
        return False
    n = needle.strip().casefold()
    h = haystack.strip().casefold()
    if n in h:
        return True
    return fuzz.partial_ratio(n, h) >= threshold


def _resolve_reference_key(con, query: str, store) -> tuple[str, str] | None:
    """Resolve a human query ('Artist - Title', 'Title', or 'Artist') to an embedded store key."""
    q = (query or "").strip()
    if not q:
        return None
    q_low = q.casefold()
    best_k, best_label, best_sc = None, "", 0.0
    for tbl, prefix in (("tracks", "track"), ("candidates", "candidate")):
        for r in con.execute(f"SELECT id, artist, title FROM {tbl}"):
            k = f"{prefix}:{r['id']}"
            if not store.has(k) or (store.has_v2 and k not in store.v2_index):
                continue
            art = r["artist"] or ""
            tit = r["title"] or ""
            full = f"{art} - {tit}".strip()
            sc = max(
                fuzz.ratio(q_low, full.casefold()),
                fuzz.ratio(q_low, tit.casefold()),
                fuzz.ratio(q_low, art.casefold()) * 0.92,
                fuzz.token_set_ratio(q_low, full.casefold()) * 0.96,
            )
            if sc > best_sc:
                best_sc = sc
                best_k = k
                best_label = full
    if best_k is not None and best_sc >= 55.0:
        return best_k, best_label
    return None


def _pool_raw_stem_vectors(store, keys: list[str], stem_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Return raw active-weighted `(pooled (N, C), present (N,))` for one stem index."""
    v2 = store.get_v2_arrays(keys, fields=("omar_stems", "stem_active"))
    st = v2["omar_stems"][:, :, stem_idx].astype(np.float32)    # (N, S, G, C)
    act = v2["stem_active"][:, :, stem_idx].astype(np.float32)  # (N, S)
    st_g = st.mean(axis=2)                                       # (N, S, C)
    w = act[:, :, None]                                          # (N, S, 1)
    denom = np.maximum(w.sum(axis=1), 1e-6)
    pooled = (st_g * w).sum(axis=1) / denom                      # (N, C)
    present = act.sum(axis=1) > 0
    return pooled, present


def _get_stem_deconfounder(store, stem_idx: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute/cache `(mean_vec (1, C), pc1_vec (1, C) | None)` over catalog active stems (SERV-01)."""
    cache = getattr(store, "_find_stem_deconfound_cache", None)
    if cache is None:
        cache = {}
        try:
            setattr(store, "_find_stem_deconfound_cache", cache)
        except Exception:  # noqa: BLE001
            pass
    if stem_idx in cache:
        return cache[stem_idx]

    v2_keys = list(getattr(store, "v2_keys", None) or getattr(store, "keys", ()))
    if len(v2_keys) < 3:
        cache[stem_idx] = (None, None)
        return None, None
    # Sample up to 2048 catalog items deterministically for fast O(1) mean + PC1 estimation
    if len(v2_keys) > 2048:
        step = max(1, len(v2_keys) // 2048)
        sample_keys = v2_keys[::step][:2048]
    else:
        sample_keys = v2_keys
    pooled, present = _pool_raw_stem_vectors(store, sample_keys, stem_idx)
    active_vecs = pooled[present]
    if len(active_vecs) < 3:
        cache[stem_idx] = (None, None)
        return None, None
    mu = active_vecs.mean(axis=0, keepdims=True).astype(np.float32)
    xc = (active_vecs - mu).astype(np.float64)
    pc1: np.ndarray | None = None
    if len(active_vecs) >= 8 and float(np.var(xc)) > 1e-10:
        # Remove dominant loudness/anisotropy PC1 (r ~ 0.9974 in raw omar_stems!)
        if xc.shape[0] > xc.shape[1]:
            cov = (xc.T @ xc) / max(len(xc), 1)
            cov = 0.5 * (cov + cov.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            pc1 = eigvecs[:, -1:].T.astype(np.float32)
        else:
            _, _, vt = np.linalg.svd(xc, full_matrices=False)
            pc1 = vt[0:1].astype(np.float32)
    cache[stem_idx] = (mu, pc1)
    return mu, pc1


def _stem_unit_vectors(store, keys: list[str], stem_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Return centered & PC1-deconfounded `(unit_vecs (N, C), present_mask (N,))` for one stem (SERV-01)."""
    pooled, present = _pool_raw_stem_vectors(store, keys, stem_idx)
    mu, pc1 = _get_stem_deconfounder(store, stem_idx)
    if mu is not None:
        centered = pooled - mu
        if pc1 is not None:
            centered = centered - (centered @ pc1.T) * pc1
        # Keep non-degenerate vectors; fall back to raw pooled only if centering collapsed everything to 0
        cnorms = np.linalg.norm(centered, axis=1, keepdims=True)
        vec = np.where(cnorms > 1e-6, centered, pooled)
    else:
        vec = pooled
    norms = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-8
    return (vec / norms).astype(np.float32), present


def find_tracks(
    cfg: Config,
    *,
    artist: str | None = None,
    genre: str | None = None,
    label: str | None = None,
    vibe: str | None = None,
    drums_like: str | None = None,
    melody_like: str | None = None,
    vocals_like: str | None = None,
    no_vocals: bool = False,
    limit: int = 20,
    include_heard: bool = False,
    taste_weight: float = 0.35,
    store=None,
    text_encoder: Callable[[list[str]], np.ndarray] | None = None,
) -> dict:
    """Search and rank tracks/candidates by artist, genre, label, MuQ-MuLan vibe, and zero-shot stem arithmetic."""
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
            if is_spam_or_digest_title(r["title"]):
                continue
            if heard and heard.heard(r["artist"] or "", r["title"] or "", link=r["link"], source_seed=r["query"]):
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

    # 2. local tracks (included when include_heard=True)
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

    # load store once if needed for vibe/genre or stem arithmetic
    need_stem = bool(drums_like or melody_like or vocals_like or no_vocals)
    text_query = " ".join(p for p in (vibe, genre) if p).strip()
    if (text_query or need_stem) and store is None:
        from eigenrhythm.model.data import load_store
        store = load_store(cfg.path("paths.embeddings_dir"))

    # zero-shot stem arithmetic (--drums-like / --melody-like / --vocals-like / --no-vocals)
    stem_sim_by_key: dict[str, float] = {}
    stem_refs_resolved: dict[str, str] = {}
    if need_stem and store is not None and store.has_v2:
        # Filter to items that have v2 stem arrays
        v2_items = [it for it in filtered if it["key"] in store.v2_index]
        if no_vocals and v2_items:
            v2_arr = store.get_v2_arrays([it["key"] for it in v2_items])
            voc_act = v2_arr["stem_active"][:, :, 3].mean(axis=1)  # fraction of sections with active vocals
            voc_rat = v2_arr["dynamics"][:, :, 7].astype(np.float32).mean(axis=1)  # vocal_presence_ratio
            v2_items = [
                it for it, va, vr in zip(v2_items, voc_act, voc_rat)
                if (va < 0.34) and (vr < 0.10)
            ]
            filtered = v2_items

        stem_specs = [
            ("drums", 0, drums_like),
            ("melody", 2, melody_like),
            ("vocals", 3, vocals_like),
        ]
        active_specs = [(nm, idx, q) for nm, idx, q in stem_specs if q]
        if active_specs and filtered:
            cand_keys = [it["key"] for it in filtered if it["key"] in store.v2_index]
            if cand_keys:
                acc_sim = np.zeros(len(cand_keys), dtype=np.float32)
                acc_cnt = np.zeros(len(cand_keys), dtype=np.float32)
                ref_keys_excl: set[str] = set()
                for nm, s_idx, q in active_specs:
                    ref = _resolve_reference_key(con, q, store)
                    if ref is None:
                        continue
                    rk, rlabel = ref
                    stem_refs_resolved[nm] = rlabel
                    ref_keys_excl.add(rk)
                    r_vec, r_pres = _stem_unit_vectors(store, [rk], s_idx)
                    if not r_pres[0]:
                        continue
                    c_vecs, c_pres = _stem_unit_vectors(store, cand_keys, s_idx)
                    sims = (c_vecs @ r_vec[0]).astype(np.float32)
                    # Penalize candidates missing the queried stem (e.g., instrumental when --vocals-like given)
                    sims = np.where(c_pres, sims, sims - 0.5)
                    acc_sim += sims
                    acc_cnt += 1.0
                if (acc_cnt > 0).any():
                    avg_sim = acc_sim / np.maximum(acc_cnt, 1.0)
                    for k, sv in zip(cand_keys, avg_sim):
                        if k not in ref_keys_excl:
                            stem_sim_by_key[k] = float(sv)
                    filtered = [it for it in filtered if it["key"] in stem_sim_by_key]

    con.close()

    # vibe / genre text-audio similarity via MuQ-MuLan (offline)
    sim_by_key: dict[str, float] = {}
    if text_query and store is not None and len(store):
        qvec = _embed_query_text(cfg, text_query, text_encoder=text_encoder)
        if qvec is not None:
            mulan = store.mulan.astype(np.float32).mean(1)
            mulan = mulan / (np.linalg.norm(mulan, axis=1, keepdims=True) + 1e-8)
            sims = mulan @ qvec
            # SERV-01: subtract catalog text hubness mean (matching recommend.py:90)
            if len(sims) >= 8:
                sims = sims - float(np.mean(sims))
            for idx, k in enumerate(store.keys):
                sim_by_key[k] = float(sims[idx])

    if genre and not vibe:
        meta_hits = [
            it for it in filtered
            if _match_text(genre, it["genre"], threshold=75.0)
            or _match_text(genre, it["query"], threshold=75.0)
        ]
        if meta_hits:
            filtered = meta_hits

    # rank: z-score stem similarity, text similarity, and taste over candidate pool before blending (SERV-01)
    if filtered:
        raw_scores = np.array([it["score"] for it in filtered], dtype=np.float32)
        if len(filtered) >= 2 and float(raw_scores.std()) > 1e-6:
            z_taste = (raw_scores - float(raw_scores.mean())) / (float(raw_scores.std()) + 1e-6)
        else:
            s_scale = float(np.abs(raw_scores).max()) + 1e-6
            z_taste = raw_scores / s_scale

        st_vals = [stem_sim_by_key[it["key"]] for it in filtered if it["key"] in stem_sim_by_key]
        st_mu = float(np.mean(st_vals)) if len(st_vals) >= 2 else 0.0
        st_sd = float(np.std(st_vals)) if len(st_vals) >= 2 else 0.0

        tx_vals = [sim_by_key[it["key"]] for it in filtered if text_query and it["key"] in sim_by_key]
        tx_mu = float(np.mean(tx_vals)) if len(tx_vals) >= 2 else 0.0
        tx_sd = float(np.std(tx_vals)) if len(tx_vals) >= 2 else 0.0

        for idx_it, it in enumerate(filtered):
            norm_taste = float(z_taste[idx_it])
            has_txt = bool(text_query and it["key"] in sim_by_key)
            has_st = it["key"] in stem_sim_by_key
            if has_st and has_txt:
                st_raw = stem_sim_by_key[it["key"]]
                tx_raw = sim_by_key[it["key"]]
                st_s = (st_raw - st_mu) / (st_sd + 1e-6) if st_sd > 1e-6 else st_raw
                tx_s = (tx_raw - tx_mu) / (tx_sd + 1e-6) if tx_sd > 1e-6 else tx_raw
                it["stem_similarity"] = round(st_raw, 4)
                it["similarity"] = round(tx_raw, 4)
                it["rank_score"] = float(0.60 * st_s + 0.40 * tx_s + taste_weight * norm_taste)
            elif has_st:
                st_raw = stem_sim_by_key[it["key"]]
                st_s = (st_raw - st_mu) / (st_sd + 1e-6) if st_sd > 1e-6 else st_raw
                it["stem_similarity"] = round(st_raw, 4)
                it["rank_score"] = float(st_s + taste_weight * norm_taste)
            elif has_txt:
                tx_raw = sim_by_key[it["key"]]
                tx_s = (tx_raw - tx_mu) / (tx_sd + 1e-6) if tx_sd > 1e-6 else tx_raw
                it["similarity"] = round(tx_raw, 4)
                it["rank_score"] = float(tx_s + taste_weight * norm_taste)
            else:
                it["rank_score"] = float(it["score"])
        filtered.sort(key=lambda it: it["rank_score"], reverse=True)

    # cap per-artist using normalized primary_artist_key (EVL-03) and dedup same-artist remasters (FM-4)
    out = []
    per_artist: dict[str, int] = {}
    seen_titles: set[tuple[str, str]] = set()
    for it in filtered:
        ak = primary_artist_key(it["artist"]) or it["artist"].casefold()
        nt = norm_title(it["title"])
        if not artist:
            if nt and (ak, nt) in seen_titles:
                continue
            if per_artist.get(ak, 0) >= 2:
                continue
            per_artist[ak] = per_artist.get(ak, 0) + 1
            if nt:
                seen_titles.add((ak, nt))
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
            "drums_like": drums_like,
            "melody_like": melody_like,
            "vocals_like": vocals_like,
            "no_vocals": no_vocals,
            "stem_refs_resolved": stem_refs_resolved,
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
