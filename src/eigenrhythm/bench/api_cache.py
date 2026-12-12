"""Resumable disk cache for live external recommender APIs (ListenBrainz Labs CF & Deezer Radio/Related).

Every response is cached strictly keyed by seed artist/recording ID, so at evaluation time each
user's predictions query ONLY that user's pre-cutoff training seeds (zero temporal or artist leakage).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from eigenrhythm.bench.corpus import DZ_BASE, PoliteClient, valid_mbid
from eigenrhythm.harvest.listenbrainz_cf import (
    DEFAULT_ARTIST_ALGO,
    DEFAULT_RECORDING_ALGO,
    ListenBrainzCFClient,
)
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)


def cache_listenbrainz_cf(bench_dir: Path) -> dict:
    """Cache ListenBrainz Labs similar-artists & similar-recordings for all catalog MBIDs."""
    cache_dir = bench_dir / "api_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    art_cache_p = cache_dir / "lb_similar_artists.json"
    rec_cache_p = cache_dir / "lb_similar_recordings.json"

    art_cache: dict[str, list[dict]] = json.loads(art_cache_p.read_text()) if art_cache_p.exists() else {}
    rec_cache: dict[str, list[dict]] = json.loads(rec_cache_p.read_text()) if rec_cache_p.exists() else {}

    con = sqlite3.connect(str(bench_dir / "corpus.sqlite"))
    con.row_factory = sqlite3.Row
    art_mbids = sorted({
        m
        for r in con.execute("SELECT DISTINCT artist_mbid FROM catalog_tracks WHERE chunk_status='ok' AND artist_mbid IS NOT NULL")
        for m in [valid_mbid(r["artist_mbid"])]
        if m
    })
    rec_mbids = sorted({
        m
        for r in con.execute("SELECT DISTINCT recording_mbid FROM catalog_tracks WHERE chunk_status='ok' AND recording_mbid IS NOT NULL")
        for m in [valid_mbid(r["recording_mbid"])]
        if m
    })
    con.close()

    todo_art = [m for m in art_mbids if m not in art_cache]
    todo_rec = [m for m in rec_mbids if m not in rec_cache]
    log.info(
        "LB Labs CF cache: artists %d todo / %d total, recordings %d todo / %d total",
        len(todo_art), len(art_mbids), len(todo_rec), len(rec_mbids),
    )

    client = ListenBrainzCFClient(min_interval=0.22)
    try:
        # 1. Similar artists (batched 25 per POST)
        for i in range(0, len(todo_art), 25):
            batch = todo_art[i : i + 25]
            for m in batch:
                art_cache.setdefault(m, [])
            rows = client.similar_artists(batch, algorithm=DEFAULT_ARTIST_ALGO, batch_size=25)
            for r in rows:
                src = valid_mbid(r.get("reference_mbid"))
                dst = valid_mbid(r.get("artist_mbid"))
                sc = float(r.get("score") or 0.0)
                nm = norm_artist(r.get("name") or "")
                if src and dst and sc > 0:
                    art_cache.setdefault(src, []).append({"mbid": dst, "norm_artist": nm, "score": sc})
            if (i // 25 + 1) % 20 == 0 or i + 25 >= len(todo_art):
                art_cache_p.write_text(json.dumps(art_cache))
                log.info("LB similar-artists cached: %d/%d", min(i + 25, len(todo_art)), len(todo_art))

        # 2. Similar recordings (batched 40 per POST)
        for i in range(0, len(todo_rec), 40):
            batch = todo_rec[i : i + 40]
            for m in batch:
                rec_cache.setdefault(m, [])
            rows = client.similar_recordings(batch, algorithm=DEFAULT_RECORDING_ALGO, batch_size=40)
            for r in rows:
                src = valid_mbid(r.get("reference_mbid"))
                dst = valid_mbid(r.get("recording_mbid"))
                sc = float(r.get("score") or 0.0)
                na = norm_artist(r.get("artist_credit_name") or "")
                nt = norm_title(r.get("recording_name") or "")
                if src and dst and sc > 0:
                    rec_cache.setdefault(src, []).append({
                        "mbid": dst,
                        "norm_artist": na,
                        "norm_title": nt,
                        "score": sc,
                    })
            if (i // 40 + 1) % 25 == 0 or i + 40 >= len(todo_rec):
                rec_cache_p.write_text(json.dumps(rec_cache))
                log.info("LB similar-recordings cached: %d/%d", min(i + 40, len(todo_rec)), len(todo_rec))
    finally:
        client.close()

    art_nonempty = sum(1 for v in art_cache.values() if v)
    rec_nonempty = sum(1 for v in rec_cache.values() if v)
    out = {
        "artist_mbids_cached": len(art_cache),
        "artist_mbids_nonempty": art_nonempty,
        "recording_mbids_cached": len(rec_cache),
        "recording_mbids_nonempty": rec_nonempty,
    }
    log.info("LB Labs CF cache done: %s", out)
    return out


def cache_deezer_recs(bench_dir: Path, *, max_workers: int = 6) -> dict:
    """Cache Deezer /artist/{id}/related and /artist/{id}/radio for all unique catalog Deezer artists."""
    cache_dir = bench_dir / "api_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_p = cache_dir / "deezer_artist_recs.json"
    cache: dict[str, dict] = json.loads(cache_p.read_text()) if cache_p.exists() else {}

    con = sqlite3.connect(str(bench_dir / "corpus.sqlite"))
    con.row_factory = sqlite3.Row
    dz_aids = sorted({
        int(r["deezer_artist_id"])
        for r in con.execute(
            "SELECT DISTINCT deezer_artist_id FROM catalog_tracks WHERE chunk_status='ok' AND deezer_artist_id > 0"
        )
    })
    con.close()

    todo = [aid for aid in dz_aids if str(aid) not in cache]
    log.info("Deezer Radio/Related cache: %d todo / %d unique catalog artists", len(todo), len(dz_aids))

    dz = PoliteClient(min_interval=0.115, timeout=20.0)
    try:
        def _fetch_one(aid: int):
            rel_d = dz.get_json(f"{DZ_BASE}/artist/{aid}/related", params={"limit": 30})
            rad_d = dz.get_json(f"{DZ_BASE}/artist/{aid}/radio", params={"limit": 40})
            related = []
            for idx, a in enumerate((rel_d or {}).get("data") or []):
                related.append({
                    "dz_artist_id": int(a.get("id") or 0),
                    "norm_artist": norm_artist(a.get("name") or ""),
                    "rank_idx": idx,
                })
            radio = []
            for idx, t in enumerate((rad_d or {}).get("data") or []):
                a = t.get("artist") or {}
                radio.append({
                    "dz_track_id": int(t.get("id") or 0),
                    "dz_artist_id": int(a.get("id") or 0),
                    "norm_artist": norm_artist(a.get("name") or ""),
                    "norm_title": norm_title(t.get("title") or ""),
                    "rank_idx": idx,
                })
            return str(aid), {"related": related, "radio": radio}

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_fetch_one, aid) for aid in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    k, val = fut.result()
                    cache[k] = val
                except Exception as e:  # noqa: BLE001
                    log.debug("deezer cache err: %s", e)
                if i % 200 == 0 or i == len(todo):
                    cache_p.write_text(json.dumps(cache))
                    log.info("Deezer artist recs cached: %d/%d", i, len(todo))
    finally:
        dz.close()

    nonempty_rel = sum(1 for v in cache.values() if v.get("related"))
    nonempty_rad = sum(1 for v in cache.values() if v.get("radio"))
    out = {
        "dz_artists_cached": len(cache),
        "nonempty_related": nonempty_rel,
        "nonempty_radio": nonempty_rad,
    }
    log.info("Deezer Radio/Related cache done: %s", out)
    return out


def map_lb_cf_scores(
    train_track_weights: dict[int, float],
    catalog_meta: list[dict],
    art_cache: dict[str, list[dict]],
    rec_cache: dict[str, list[dict]],
    *,
    artist_weight: float = 0.65,
    rec_weight: float = 0.35,
    allowed_indices: set[int] | None = None,
) -> dict[int, float]:
    """Map ListenBrainz Labs CF recommendations strictly from `train_track_weights` into catalog indices.

    Args:
        train_track_weights: {catalog_idx: positive_weight} strictly from user's training split.
        catalog_meta: list of dicts aligned with catalog index `0..N-1`, containing
            `artist_mbid`, `recording_mbid`, `norm_artist`, `norm_title`.
        art_cache / rec_cache: cached LB Labs responses.
        allowed_indices: optional set of allowed target catalog indices.

    Returns:
        {catalog_idx: aggregated_cf_score}
    """
    # Build fast lookup maps into catalog indices
    by_rec_mbid: dict[str, list[int]] = {}
    by_pair: dict[tuple[str, str], list[int]] = {}
    by_art_mbid: dict[str, list[int]] = {}
    by_art_name: dict[str, list[int]] = {}
    for idx, m in enumerate(catalog_meta):
        if allowed_indices is not None and idx not in allowed_indices:
            continue
        rm = m.get("recording_mbid")
        if rm:
            by_rec_mbid.setdefault(rm, []).append(idx)
        pair = (m["norm_artist"], m["norm_title"])
        by_pair.setdefault(pair, []).append(idx)
        am = m.get("artist_mbid")
        if am:
            by_art_mbid.setdefault(am, []).append(idx)
        by_art_name.setdefault(m["norm_artist"], []).append(idx)

    # Aggregate seed weights by artist_mbid and recording_mbid
    seed_art_w: dict[str, float] = {}
    seed_rec_w: dict[str, float] = {}
    for idx, w in train_track_weights.items():
        if w <= 0:
            continue
        m = catalog_meta[idx]
        if m.get("artist_mbid"):
            seed_art_w[m["artist_mbid"]] = seed_art_w.get(m["artist_mbid"], 0.0) + w
        if m.get("recording_mbid"):
            seed_rec_w[m["recording_mbid"]] = seed_rec_w.get(m["recording_mbid"], 0.0) + w

    scores: dict[int, float] = {}

    # Artist-level CF transfer (weighted by normalized similarity score)
    for amb, sw in seed_art_w.items():
        neighbors = art_cache.get(amb)
        if not neighbors:
            continue
        max_sc = max((float(x["score"]) for x in neighbors), default=1.0) or 1.0
        for nb in neighbors:
            rel = (float(nb["score"]) / max_sc) * sw * artist_weight
            targets = by_art_mbid.get(nb["mbid"]) or by_art_name.get(nb.get("norm_artist", ""))
            if not targets:
                continue
            # Divide gently by log1p(n_tracks) so mega-catalog artists don't overwhelm smaller artists
            denom = 1.0 + 0.25 * len(targets)
            add = rel / denom
            for ti in targets:
                scores[ti] = scores.get(ti, 0.0) + add

    # Recording-level CF transfer (exact recording co-listening)
    for rmb, sw in seed_rec_w.items():
        neighbors = rec_cache.get(rmb)
        if not neighbors:
            continue
        max_sc = max((float(x["score"]) for x in neighbors), default=1.0) or 1.0
        for nb in neighbors:
            rel = (float(nb["score"]) / max_sc) * sw * rec_weight
            targets = by_rec_mbid.get(nb["mbid"]) or by_pair.get((nb.get("norm_artist", ""), nb.get("norm_title", "")))
            if not targets:
                continue
            for ti in targets:
                scores[ti] = scores.get(ti, 0.0) + rel

    return scores


def map_deezer_scores(
    train_track_weights: dict[int, float],
    catalog_meta: list[dict],
    dz_cache: dict[str, dict],
    *,
    radio_track_weight: float = 0.55,
    radio_artist_weight: float = 0.25,
    related_artist_weight: float = 0.45,
    allowed_indices: set[int] | None = None,
) -> dict[int, float]:
    """Map Deezer /artist/{id}/radio & /related strictly from `train_track_weights` into catalog indices."""
    by_dz_tid: dict[int, list[int]] = {}
    by_pair: dict[tuple[str, str], list[int]] = {}
    by_dz_aid: dict[int, list[int]] = {}
    by_art_name: dict[str, list[int]] = {}
    for idx, m in enumerate(catalog_meta):
        if allowed_indices is not None and idx not in allowed_indices:
            continue
        dtid = int(m.get("deezer_track_id") or 0)
        if dtid > 0:
            by_dz_tid.setdefault(dtid, []).append(idx)
        by_pair.setdefault((m["norm_artist"], m["norm_title"]), []).append(idx)
        daid = int(m.get("deezer_artist_id") or 0)
        if daid > 0:
            by_dz_aid.setdefault(daid, []).append(idx)
        by_art_name.setdefault(m["norm_artist"], []).append(idx)

    seed_aid_w: dict[int, float] = {}
    for idx, w in train_track_weights.items():
        if w <= 0:
            continue
        daid = int(catalog_meta[idx].get("deezer_artist_id") or 0)
        if daid > 0:
            seed_aid_w[daid] = seed_aid_w.get(daid, 0.0) + w

    scores: dict[int, float] = {}
    for aid, sw in seed_aid_w.items():
        entry = dz_cache.get(str(aid))
        if not entry:
            continue
        # 1. Related artists (rank-decayed)
        for nb in entry.get("related") or []:
            r_decay = 1.0 / (1.0 + 0.15 * int(nb.get("rank_idx", 0)))
            targets = by_dz_aid.get(int(nb.get("dz_artist_id") or 0)) or by_art_name.get(nb.get("norm_artist", ""))
            if not targets:
                continue
            add = sw * related_artist_weight * r_decay / (1.0 + 0.25 * len(targets))
            for ti in targets:
                scores[ti] = scores.get(ti, 0.0) + add

        # 2. Artist Radio tracks (exact track match + weaker artist-level match)
        for nb in entry.get("radio") or []:
            r_decay = 1.0 / (1.0 + 0.10 * int(nb.get("rank_idx", 0)))
            t_targets = by_dz_tid.get(int(nb.get("dz_track_id") or 0)) or by_pair.get(
                (nb.get("norm_artist", ""), nb.get("norm_title", ""))
            )
            if t_targets:
                add_t = sw * radio_track_weight * r_decay
                for ti in t_targets:
                    scores[ti] = scores.get(ti, 0.0) + add_t
            a_targets = by_dz_aid.get(int(nb.get("dz_artist_id") or 0)) or by_art_name.get(nb.get("norm_artist", ""))
            if a_targets:
                add_a = sw * radio_artist_weight * r_decay / (1.0 + 0.30 * len(a_targets))
                for ti in a_targets:
                    scores[ti] = scores.get(ti, 0.0) + add_a

    return scores


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Cache ListenBrainz Labs CF and Deezer Radio/Related APIs")
    ap.add_argument("--dir", default="data/bench_p6")
    ap.add_argument("--which", choices=["all", "lb", "deezer"], default="all")
    args = ap.parse_args()
    bdir = Path(args.dir)
    if args.which in ("all", "lb"):
        cache_listenbrainz_cf(bdir)
    if args.which in ("all", "deezer"):
        cache_deezer_recs(bdir)


if __name__ == "__main__":
    main()
