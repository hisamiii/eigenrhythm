"""play -> local track matching, ACT-R memory activation, listening sessions and in-album hard negatives.

ACT-R base-level activation (Anderson; used for music re-listening by Deezer, "Beyond the Past", 2024):
    B_i(t) = ln( sum_k (t - t_k)^(-d) )
over the past plays t_k of track i. time is measured in *active listening hours*: every gap between
consecutive plays is capped (listening.active_gap_cap_hours, default 12 h), so a multi-month dropout
in the export (or a scrobbler that was off) does not decay the whole library to zero.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
try:
    from rapidfuzz import fuzz, process
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    fuzz = process = None  # type: ignore[assignment]

from eigenrhythm.config import Config
from eigenrhythm.db import connect, set_meta
from eigenrhythm.textnorm import norm_artist, norm_title, split_artists, version_tokens

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- ACT-R / active time


def active_clock(ts: np.ndarray, gap_cap_s: float) -> np.ndarray:
    """map sorted wall-clock unix seconds onto a monotonically increasing 'active seconds' axis."""
    if len(ts) == 0:
        return ts.astype(float)
    gaps = np.diff(ts.astype(float), prepend=float(ts[0]))
    return np.cumsum(np.minimum(gaps, gap_cap_s))


def actr_activation(play_times_h: np.ndarray, t_ref_h: float, decay: float, min_dt_h: float = 0.05) -> float:
    """B = ln(sum (t - t_k)^-d) over plays strictly before t_ref. returns -inf when there are none."""
    dt = t_ref_h - play_times_h[play_times_h < t_ref_h]
    if dt.size == 0:
        return float("-inf")
    return float(np.log(np.sum(np.maximum(dt, min_dt_h) ** (-decay))))


def compute_actr(plays: list[tuple[int, int]], t_ref: int, decay: float, gap_cap_h: float = 12.0) -> dict[int, float]:
    """plays: [(ts, track_id)] (any order). returns {track_id: activation} at wall-clock t_ref using the
    active clock built from the plays themselves (plus t_ref)."""
    if not plays:
        return {}
    plays = sorted(p for p in plays if p[0] < t_ref)
    if not plays:
        return {}
    ts = np.array([p[0] for p in plays] + [t_ref], dtype=float)
    act = active_clock(ts, gap_cap_h * 3600) / 3600.0
    ref = act[-1]
    by_track: dict[int, list[float]] = defaultdict(list)
    for (_, tid), a in zip(plays, act[:-1]):
        by_track[tid].append(a)
    return {tid: actr_activation(np.array(v), ref + 1e-6, decay) for tid, v in by_track.items()}


def sessions(ts_sorted: list[int], gap_s: int) -> list[tuple[int, int]]:
    """split a sorted timestamp list into [start_idx, end_idx) sessions at gaps > gap_s."""
    out, start = [], 0
    for i in range(1, len(ts_sorted)):
        if ts_sorted[i] - ts_sorted[i - 1] > gap_s:
            out.append((start, i))
            start = i
    if ts_sorted:
        out.append((start, len(ts_sorted)))
    return out


# ---------------------------------------------------------------- matcher


@dataclass
class LibTrack:
    id: int
    artists: list[str]
    title: str
    raw_title: str
    album: str


class Matcher:
    def __init__(self, tracks: list[LibTrack], threshold: float = 88):
        self.threshold = threshold
        self.by_title: dict[str, list[LibTrack]] = defaultdict(list)
        self.by_artist: dict[str, list[LibTrack]] = defaultdict(list)
        for t in tracks:
            self.by_title[t.title].append(t)
            for a in t.artists:
                self.by_artist[a].append(t)
        self.artist_keys = list(self.by_artist)

    def _artist_ok(self, play_artists: list[str], track: LibTrack) -> float:
        best = 0.0
        for pa in play_artists:
            for ta in track.artists:
                if pa == ta:
                    return 100.0
                best = max(best, fuzz.ratio(pa, ta), fuzz.token_set_ratio(pa, ta) if min(len(pa), len(ta)) > 3 else 0)
        return best

    def match(self, artist: str, title: str, raw_title: str = "") -> tuple[int, float, str] | None:
        nt = norm_title(title)
        if not nt:
            return None
        pas = split_artists(artist) or [norm_artist(artist)]
        vt = version_tokens(raw_title or title)
        # 1. exact normalized title, artist verified
        best = None
        for t in self.by_title.get(nt, []):
            if version_tokens(t.raw_title) != vt:
                continue
            s = self._artist_ok(pas, t)
            if s >= self.threshold and (best is None or s > best[1]):
                best = (t.id, s, "exact")
        if best:
            return best
        # 2. same (fuzzy) artist, fuzzy title
        cands: list[LibTrack] = []
        for pa in pas:
            if pa in self.by_artist:
                cands += self.by_artist[pa]
            else:
                hit = process.extractOne(pa, self.artist_keys, scorer=fuzz.ratio, score_cutoff=self.threshold)
                if hit:
                    cands += self.by_artist[hit[0]]
        for t in cands:
            if version_tokens(t.raw_title) != vt:
                continue
            s = fuzz.ratio(nt, t.title)
            if s >= self.threshold and (best is None or s > best[1]):
                best = (t.id, s, "fuzzy")
        return best


def load_matcher(con, threshold: float) -> Matcher:
    tracks = []
    for r in con.execute("SELECT id, artist, album_artist, title, album FROM tracks"):
        arts = set(split_artists(r["artist"])) | {norm_artist(r["artist"]), norm_artist(r["album_artist"])}
        tracks.append(LibTrack(r["id"], [a for a in arts if a], norm_title(r["title"]), r["title"] or "",
                               norm_title(r["album"])))
    return Matcher(tracks, threshold)


def _ytm_title(row) -> tuple[str, str]:
    from eigenrhythm.ingest.takeout import split_title
    return split_title(row["title"], row["channel"] or "")


def run_matching(cfg: Config) -> dict:
    con = connect(cfg.path("paths.db"))
    thr = float(cfg.get("listening.fuzzy_threshold", 88))
    m = load_matcher(con, thr)
    con.execute("DELETE FROM play_matches")
    con.execute("DELETE FROM skip_events")
    # ---- youtube music (+ topic uploads on youtube)
    import bisect
    cache: dict[tuple, tuple | None] = {}
    rows = con.execute("SELECT id, ts, title, channel, artist FROM ytm_plays WHERE is_music > 0").fetchall()
    ins = []
    skips_ins = []
    seen_ts_by_track: dict[int, list[int]] = defaultdict(list)
    for r in rows:
        artist, title = _ytm_title(r)
        key = (artist, title)
        if key not in cache:
            res = m.match(artist, title, title)
            if res is None and r["channel"] and not r["channel"].lower().endswith(" - topic"):
                res = m.match(r["channel"], r["title"], r["title"])  # official channel + bare title
            cache[key] = res
        res = cache[key]
        if res:
            ins.append(("ytm", r["id"], res[0], r["ts"], res[1], res[2]))
            seen_ts_by_track[res[0]].append(int(r["ts"]))
    for v in seen_ts_by_track.values():
        v.sort()

    def _is_near(tid: int, ts: int, dedup_s: int) -> bool:
        existing = seen_ts_by_track.get(tid)
        if not existing or dedup_s <= 0:
            return False
        pos = bisect.bisect_left(existing, ts)
        return ((pos < len(existing) and abs(existing[pos] - ts) <= dedup_s)
                or (pos > 0 and abs(existing[pos - 1] - ts) <= dedup_s))

    # ---- last.fm (deduplicated against YTM plays of the same track within dedup_s seconds)
    dedup_s = int(cfg.get("listening.cross_source_dedup_seconds", 120))
    lfm_deduped = 0
    for r in con.execute("SELECT id, ts, artist, title FROM lastfm_scrobbles").fetchall():
        key = ("lfm", r["artist"], r["title"])
        if key not in cache:
            cache[key] = m.match(r["artist"], r["title"], r["title"])
        res = cache[key]
        if res:
            tid = res[0]
            ts = int(r["ts"])
            if _is_near(tid, ts, dedup_s):
                lfm_deduped += 1
                continue
            ins.append(("lastfm", r["id"], tid, ts, res[1], res[2]))
            bisect.insort(seen_ts_by_track[tid], ts)

    # ---- spotify extended streaming history (completed plays -> play_matches, skips -> skip_events)
    min_play_ms = int(float(cfg.get("listening.min_play_seconds", 30)) * 1000)
    spotify_matched = 0
    spotify_skips_matched = 0
    for r in con.execute("SELECT id, ts, ms_played, skipped, artist, title FROM spotify_plays").fetchall():
        key = ("sp", r["artist"], r["title"])
        if key not in cache:
            cache[key] = m.match(r["artist"], r["title"], r["title"])
        res = cache[key]
        if not res:
            continue
        tid, ts = res[0], int(r["ts"])
        if r["skipped"] or int(r["ms_played"] or 0) < min_play_ms:
            skips_ins.append(("spotify", r["id"], tid, ts, int(r["ms_played"] or 0)))
            spotify_skips_matched += 1
        else:
            if _is_near(tid, ts, dedup_s):
                continue
            ins.append(("spotify", r["id"], tid, ts, res[1], res[2]))
            bisect.insort(seen_ts_by_track[tid], ts)
            spotify_matched += 1

    # ---- listenbrainz listens
    lb_matched = 0
    for r in con.execute("SELECT id, ts, artist, title FROM listenbrainz_listens").fetchall():
        key = ("lb", r["artist"], r["title"])
        if key not in cache:
            cache[key] = m.match(r["artist"], r["title"], r["title"])
        res = cache[key]
        if res:
            tid, ts = res[0], int(r["ts"])
            if _is_near(tid, ts, dedup_s):
                continue
            ins.append(("listenbrainz", r["id"], tid, ts, res[1], res[2]))
            bisect.insort(seen_ts_by_track[tid], ts)
            lb_matched += 1

    con.executemany("INSERT OR REPLACE INTO play_matches VALUES (?,?,?,?,?,?)", ins)
    con.executemany("INSERT OR REPLACE INTO skip_events VALUES (?,?,?,?,?)", skips_ins)
    con.commit()

    stats = derive_stats(cfg, con)
    n_music = con.execute("SELECT COUNT(*) FROM ytm_plays WHERE is_music=1").fetchone()[0]
    n_topic = con.execute("SELECT COUNT(*) FROM ytm_plays WHERE is_music=2").fetchone()[0]
    q = lambda s: con.execute(s).fetchone()[0]  # noqa: E731
    stats.update({
        "ytm_music_plays": n_music,
        "ytm_music_plays_matched": q("SELECT COUNT(*) FROM play_matches pm JOIN ytm_plays y ON y.id=pm.play_id "
                                     "WHERE pm.source='ytm' AND y.is_music=1"),
        "youtube_topic_plays": n_topic,
        "youtube_topic_plays_matched": q("SELECT COUNT(*) FROM play_matches pm JOIN ytm_plays y ON y.id=pm.play_id "
                                         "WHERE pm.source='ytm' AND y.is_music=2"),
        "lastfm_matched": q("SELECT COUNT(*) FROM play_matches WHERE source='lastfm'"),
        "lastfm_deduped_against_ytm": lfm_deduped,
        "spotify_matched": spotify_matched,
        "spotify_skips_matched": spotify_skips_matched,
        "listenbrainz_matched": lb_matched,
        "distinct_tracks_played": q("SELECT COUNT(DISTINCT track_id) FROM play_matches"),
        "match_methods": dict(con.execute("SELECT method, COUNT(*) FROM play_matches GROUP BY 1").fetchall()),
    })
    for k, v in stats.items():
        if isinstance(v, (int, float)):
            set_meta(con, f"stat_{k}", str(v))
    con.close()
    return stats


def all_music_plays(con) -> list[tuple[int, int | None]]:
    """every listening event (matched or not) as (ts, track_id|None), sorted. unmatched plays still
    define session boundaries and the active clock."""
    rows = con.execute(
        "SELECT y.ts, pm.track_id FROM ytm_plays y LEFT JOIN play_matches pm ON pm.source='ytm' AND pm.play_id=y.id "
        "WHERE y.is_music > 0 UNION ALL "
        "SELECT l.ts, pm.track_id FROM lastfm_scrobbles l LEFT JOIN play_matches pm "
        "ON pm.source='lastfm' AND pm.play_id=l.id UNION ALL "
        "SELECT s.ts, pm.track_id FROM spotify_plays s LEFT JOIN play_matches pm "
        "ON pm.source='spotify' AND pm.play_id=s.id WHERE s.skipped = 0 UNION ALL "
        "SELECT lb.ts, pm.track_id FROM listenbrainz_listens lb LEFT JOIN play_matches pm "
        "ON pm.source='listenbrainz' AND pm.play_id=lb.id"
    ).fetchall()
    return sorted(((r[0], r[1]) for r in rows), key=lambda p: (p[0], p[1] or 0))


def session_pairs(plays: list[tuple[int, int | None]], gap_s: int, window: int = 8) -> dict[tuple[int, int], float]:
    """co-listened track pairs inside <gap sessions, weighted 1/distance within a sliding window."""
    ts = [p[0] for p in plays]
    pairs: dict[tuple[int, int], float] = defaultdict(float)
    for a, b in sessions(ts, gap_s):
        seq = [p[1] for p in plays[a:b] if p[1] is not None]
        for i, x in enumerate(seq):
            for j in range(i + 1, min(i + 1 + window, len(seq))):
                y = seq[j]
                if x != y:
                    pairs[(min(x, y), max(x, y))] += 1.0 / (j - i)
    return pairs


def hard_negatives(
    con,
    play_count: dict[int, int],
    max_plays: int,
    sibling_min: int,
    *,
    max_group_size: int = 30,
) -> set[int]:
    """tracks with <= max_plays plays sharing an album folder & primary artist (or artist + non-empty album)
    with a track played >= sibling_min times. caps album group size (`max_group_size`) so multi-artist
    compilations and flat download folders never manufacture false hard negatives (PERS-02)."""
    groups: dict[tuple, list[int]] = defaultdict(list)
    for r in con.execute("SELECT id, folder, norm_album, norm_artist, artist FROM tracks"):
        parts = split_artists(r["artist"])
        pa = parts[0] if parts else (r["norm_artist"] or "").strip()
        if not pa or pa == "various artists":
            continue
        folder = (r["folder"] or "").strip()
        if folder and folder != ".":
            groups[("folder_artist", folder, pa)].append(r["id"])
        alb = (r["norm_album"] or "").strip()
        if alb:
            groups[("album_artist", pa, alb)].append(r["id"])
    out: set[int] = set()
    for ids in groups.values():
        if not (2 <= len(ids) <= int(max_group_size)):
            continue
        if max(play_count.get(i, 0) for i in ids) >= sibling_min:
            out |= {i for i in ids if play_count.get(i, 0) <= max_plays}
    return out


def derive_stats(cfg: Config, con, t_ref: int | None = None) -> dict:
    gap_s = int(cfg.get("listening.session_gap_minutes", 30)) * 60
    decay = float(cfg.get("listening.actr_decay", 0.5))
    cap_h = float(cfg.get("listening.active_gap_cap_hours", 12))
    plays = all_music_plays(con)
    if t_ref is None:
        t_ref = (plays[-1][0] + 1) if plays else 0
    matched = [(t, tid) for t, tid in plays if tid is not None]
    act = compute_actr(matched, t_ref, decay, cap_h)
    pc: dict[int, int] = defaultdict(int)
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for t, tid in matched:
        pc[tid] += 1
        first.setdefault(tid, t)
        last[tid] = t
    hn = hard_negatives(con, pc, int(cfg.get("listening.hard_negative_max_plays", 1)),
                        int(cfg.get("listening.hard_negative_sibling_min_plays", 5)))
    con.execute("DELETE FROM track_stats")
    con.executemany(
        "INSERT INTO track_stats VALUES (?,?,?,?,?,?)",
        [(r[0], pc.get(r[0], 0), first.get(r[0]), last.get(r[0]),
          act.get(r[0]) if r[0] in act else None, int(r[0] in hn))
         for r in con.execute("SELECT id FROM tracks").fetchall()],
    )
    sess = sessions([p[0] for p in plays], gap_s)
    con.execute("DELETE FROM listening_sessions")
    con.executemany("INSERT INTO listening_sessions (source, start_ts, end_ts, n_plays) VALUES ('all',?,?,?)",
                    [(plays[a][0], plays[b - 1][0], b - a) for a, b in sess])
    pairs = session_pairs(plays, gap_s)
    con.execute("DELETE FROM session_pairs")
    con.executemany("INSERT INTO session_pairs VALUES (?,?,?)", [(a, b, w) for (a, b), w in pairs.items()])
    con.commit()
    lens = [b - a for a, b in sess]
    return {
        "sessions": len(sess),
        "median_session_len": float(np.median(lens)) if lens else 0,
        "session_pairs": len(pairs),
        "tracks_with_plays": len(pc),
        "hard_negatives": len(hn),
        "actr_ref_ts": t_ref,
        "actr_max": max(act.values()) if act else None,
        "actr_median": float(np.median([v for v in act.values() if math.isfinite(v)])) if act else None,
    }
