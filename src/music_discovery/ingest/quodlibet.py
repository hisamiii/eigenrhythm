"""optional importer for Quod Libet's local song pickle DB (typically ~/.config/quodlibet/songs).

imports playcount, skipcount, lastplayed, laststarted, rating, and MusicBrainz/label tags without
requiring quodlibet to be installed. matched strictly against tracks already in library.db."""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any

from music_discovery.config import Config
from music_discovery.db import connect

log = logging.getLogger(__name__)


class _QLObj(dict):
    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.update(state)
        elif isinstance(state, tuple):
            for x in state:
                if isinstance(x, dict):
                    self.update(x)


class _QLUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("quodlibet"):
            return _QLObj
        return super().find_class(module, name)


def _get(d: dict, key: str) -> Any:
    v = d.get(key.encode("utf-8"))
    if v is None:
        v = d.get(key)
    return v


def _as_str(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, bytes):
        s = v.decode("utf-8", "surrogateescape").strip()
    elif isinstance(v, (list, tuple, set)):
        parts = [str(x).strip() for x in v if x is not None and str(x).strip()]
        s = "\n".join(parts)
    else:
        s = str(v).strip()
    return s or None


def _as_int(v: Any) -> int:
    if v is None:
        return 0
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def _norm_rating(v: Any) -> float | None:
    if v is None:
        return None
    try:
        r = float(v)
    except (TypeError, ValueError):
        return None
    if r < 0:
        return None
    # Quod Libet uses 0..1 natively, though some tag imports store 0..100
    return round(r / 100.0 if r > 1.0 else r, 4)


def _pick_label(d: dict) -> str | None:
    vals: list[str] = []
    seen: set[str] = set()
    for k in ("label", "organization", "publisher"):
        raw = _as_str(_get(d, k))
        if not raw:
            continue
        for line in raw.replace(";", "\n").splitlines():
            p = line.strip()
            if p and p.casefold() not in seen:
                seen.add(p.casefold())
                vals.append(p)
    return "\n".join(vals) if vals else None


def load_quodlibet_songs(path: str | Path) -> list[dict]:
    p = Path(path).expanduser()
    with open(p, "rb") as f:
        data = _QLUnpickler(f).load()
    if isinstance(data, dict):
        return list(data.values())
    return list(data)


def import_quodlibet(cfg: Config, path: str | Path | None = None) -> dict:
    raw_path = path or cfg.get("paths.quodlibet_songs", "")
    if not raw_path:
        return {"skipped": "paths.quodlibet_songs not configured"}
    p = Path(raw_path).expanduser()
    if not p.is_absolute():
        p = cfg.resolve(raw_path)
    if not p.exists():
        return {"skipped": f"file not found: {p}"}

    songs = load_quodlibet_songs(p)
    con = connect(cfg.path("paths.db"))
    by_path: dict[str, int] = {}
    by_resolved: dict[str, int] = {}
    by_rel: dict[str, int] = {}
    for r in con.execute("SELECT id, path, rel_path FROM tracks"):
        by_path[r["path"]] = r["id"]
        try:
            by_resolved[str(Path(r["path"]).resolve())] = r["id"]
        except OSError:
            pass
        if r["rel_path"]:
            by_rel[r["rel_path"]] = r["id"]

    music_root = cfg.path("paths.music_dir")
    now = time.time()
    rows = []
    matched = plays_nz = skips_nz = rated = has_label = has_mb = 0
    for s in songs:
        fn = _as_str(_get(s, "~filename"))
        if not fn:
            continue
        tid = by_path.get(fn)
        if tid is None:
            try:
                tid = by_resolved.get(str(Path(fn).resolve()))
            except OSError:
                tid = None
        if tid is None:
            try:
                rel = str(Path(fn).relative_to(music_root))
                tid = by_rel.get(rel)
            except ValueError:
                tid = None
        if tid is None:
            continue
        matched += 1
        pc = _as_int(_get(s, "~#playcount"))
        sc = _as_int(_get(s, "~#skipcount"))
        lp = _as_int(_get(s, "~#lastplayed")) or None
        ls = _as_int(_get(s, "~#laststarted")) or None
        added = _as_int(_get(s, "~#added")) or None
        rating = _norm_rating(_get(s, "~#rating"))
        label = _pick_label(s)
        mb_art = _as_str(_get(s, "musicbrainz_artistid"))
        mb_alb = _as_str(_get(s, "musicbrainz_albumid"))
        mb_trk = _as_str(_get(s, "musicbrainz_trackid"))
        genre = _as_str(_get(s, "genre"))
        if pc > 0:
            plays_nz += 1
        if sc > 0:
            skips_nz += 1
        if rating is not None:
            rated += 1
        if label:
            has_label += 1
        if mb_art or mb_alb:
            has_mb += 1
        rows.append((tid, pc, sc, lp, ls, added, rating, label, mb_art, mb_alb, mb_trk, genre, now))

    con.executemany(
        "INSERT OR REPLACE INTO quodlibet_tracks "
        "(track_id, play_count, skip_count, last_played, last_started, added, rating, "
        "label, mb_artist_id, mb_album_id, mb_track_id, genre, imported_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    con.commit()
    con.close()
    res = {
        "source": str(p),
        "songs_in_file": len(songs),
        "matched_tracks": matched,
        "with_plays": plays_nz,
        "with_skips": skips_nz,
        "with_rating": rated,
        "with_label": has_label,
        "with_mbid": has_mb,
    }
    log.info("quodlibet import: %s", res)
    return res
