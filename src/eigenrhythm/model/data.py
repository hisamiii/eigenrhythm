"""embedding store + training data assembly.

items are ("track", id) local files or ("candidate", id) previews (history or external). every item
has 3 sections x (omar 3 groups x 1024, mulan 512) cached fp16 features."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.ingest.matching import compute_actr, hard_negatives
from eigenrhythm.textnorm import norm_artist, split_artists

log = logging.getLogger(__name__)

# implicit + optional explicit feedback weights (net shift on taste intensity)
FEEDBACK_WEIGHTS = {
    "love": 2.5,
    "star": 1.5,
    "promote": 1.5,
    "like": 1.0,
    "completed": 0.75,
    "played": 0.35,
    "play": 0.25,
    "meh": -0.75,
    "skip": -0.75,
    "skipped": -1.0,
    "dislike": -1.5,
    "hate": -2.5,
    "delete": -2.5,
}


@dataclass
class EmbeddingStore:
    keys: list[str]
    omar: np.ndarray  # (N, 3, G, C) fp16
    mulan: np.ndarray  # (N, 3, D) fp16
    index: dict[str, int] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.index = {k: i for i, k in enumerate(self.keys)}

    def __len__(self):
        return len(self.keys)

    def rows(self, keys: list[str]) -> np.ndarray:
        return np.array([self.index[k] for k in keys], dtype=np.int64)

    def has(self, key: str) -> bool:
        return key in self.index


def load_store(emb_dir: str | Path) -> EmbeddingStore:
    emb_dir = Path(emb_dir)
    keys: list[str] = []
    om, mu = [], []
    meta = {}
    files = sorted(p for p in emb_dir.glob("*.npz") if p.name not in ("texts.npz",) and not p.name.startswith("smoke"))
    seen: dict[str, int] = {}
    for p in files:
        d = np.load(p, allow_pickle=False)
        if "omar" not in d:
            continue
        meta[p.name] = json.loads(str(d["meta"])) if "meta" in d else {}
        d_om, d_mu = d["omar"], d["mulan"]  # npz members re-read on every access: load once
        for j, k in enumerate(d["keys"].tolist()):
            if k in seen:  # later files (local re-embeds) override
                om[seen[k]] = d_om[j]
                mu[seen[k]] = d_mu[j]
                continue
            seen[k] = len(keys)
            keys.append(k)
            om.append(d_om[j])
            mu.append(d_mu[j])
    if not keys:
        return EmbeddingStore([], np.zeros((0, 3, 3, 1024), np.float16), np.zeros((0, 3, 512), np.float16))
    return EmbeddingStore(keys, np.stack(om), np.stack(mu), meta=meta)


def primary_artist(name: str | None) -> str:
    parts = split_artists(name)
    return parts[0] if parts else norm_artist(name)


@dataclass
class Universe:
    """everything the trainer needs, independent of the split."""
    keys: list[str]                    # trainable items with embeddings
    source: np.ndarray                 # 0 = local track, 1 = preview (history)
    artist: list[str]
    group: list[str | None]            # album folder for local tracks (hard negatives)
    plays: dict[str, list[int]]        # key -> sorted play timestamps
    all_plays: list[tuple[int, str | None]]  # every music play (matched or not), for sessions + active clock
    feedback: dict[str, float]         # key -> net implicit/explicit feedback (+play/star / -skip)
    all_artists: list[set[str]] = field(default_factory=list)  # all credited artists (for leak-free holdout)
    quodlibet: dict[str, dict] = field(default_factory=dict)   # key -> {play_count, skip_count, last_played, last_started, rating}


def build_universe(cfg: Config, store: EmbeddingStore) -> Universe:
    con = connect(cfg.path("paths.db"))
    keys, source, artist, all_artists, group = [], [], [], [], []
    for r in con.execute("SELECT id, artist, album_artist, folder FROM tracks ORDER BY id"):
        k = f"track:{r['id']}"
        if store.has(k):
            keys.append(k)
            source.append(0)
            raw_a = r["artist"] or r["album_artist"]
            pa = primary_artist(raw_a)
            artist.append(pa)
            aset = set(split_artists(raw_a)) | ({pa} if pa else set())
            if r["album_artist"]:
                aset |= set(split_artists(r["album_artist"]))
            all_artists.append({a for a in aset if a})
            group.append(r["folder"])
    for r in con.execute("SELECT id, artist FROM candidates WHERE bucket='history' ORDER BY id"):
        k = f"candidate:{r['id']}"
        if store.has(k):
            keys.append(k)
            source.append(1)
            pa = primary_artist(r["artist"])
            artist.append(pa)
            aset = set(split_artists(r["artist"])) | ({pa} if pa else set())
            all_artists.append({a for a in aset if a})
            group.append(None)
    plays: dict[str, list[int]] = defaultdict(list)
    for tid, ts in con.execute("SELECT track_id, ts FROM play_matches"):
        plays[f"track:{tid}"].append(ts)
    for cid, ts in con.execute("SELECT candidate_id, ts FROM history_plays"):
        plays[f"candidate:{cid}"].append(ts)
    for v in plays.values():
        v.sort()
    # all plays incl. unmatched, for the active clock and session boundaries
    hp = {pid: f"candidate:{cid}" for pid, cid in con.execute("SELECT play_id, candidate_id FROM history_plays")}
    pm = {pid: f"track:{tid}" for pid, tid in con.execute("SELECT play_id, track_id FROM play_matches WHERE source='ytm'")}
    allp = [(ts, pm.get(pid) or hp.get(pid)) for pid, ts in con.execute("SELECT id, ts FROM ytm_plays WHERE is_music > 0")]
    lfm_pm = {pid: f"track:{tid}" for pid, tid in con.execute(
        "SELECT play_id, track_id FROM play_matches WHERE source='lastfm'")}
    allp += [(ts, lfm_pm.get(pid)) for pid, ts in con.execute("SELECT id, ts FROM lastfm_scrobbles")]
    sp_pm = {pid: f"track:{tid}" for pid, tid in con.execute(
        "SELECT play_id, track_id FROM play_matches WHERE source='spotify'")}
    allp += [(ts, sp_pm.get(pid)) for pid, ts in con.execute("SELECT id, ts FROM spotify_plays WHERE skipped=0")]
    lb_pm = {pid: f"track:{tid}" for pid, tid in con.execute(
        "SELECT play_id, track_id FROM play_matches WHERE source='listenbrainz'")}
    allp += [(ts, lb_pm.get(pid)) for pid, ts in con.execute("SELECT id, ts FROM listenbrainz_listens")]
    allp.sort(key=lambda p: p[0])
    fb: dict[str, float] = defaultdict(float)
    for t, i, action, value in con.execute("SELECT item_type, item_id, action, value FROM feedback"):
        delta = FEEDBACK_WEIGHTS.get(action, 0.0)
        fb[f"{t}:{i}"] += delta if value is None else delta * float(value)
    for tid, n_skips in con.execute("SELECT track_id, COUNT(*) FROM skip_events GROUP BY track_id"):
        fb[f"track:{tid}"] += FEEDBACK_WEIGHTS["skipped"] * float(n_skips)
    ql: dict[str, dict] = {}
    for r in con.execute("SELECT track_id, play_count, skip_count, last_played, last_started, rating FROM quodlibet_tracks"):
        ql[f"track:{r['track_id']}"] = {
            "play_count": int(r["play_count"] or 0),
            "skip_count": int(r["skip_count"] or 0),
            "last_played": int(r["last_played"]) if r["last_played"] else 0,
            "last_started": int(r["last_started"]) if r["last_started"] else 0,
            "rating": float(r["rating"]) if r["rating"] is not None else None,
        }
    con.close()
    return Universe(keys, np.array(source), artist, group, dict(plays), allp, dict(fb), all_artists, ql)


@dataclass
class SplitLabels:
    train_keys: list[str]
    actr: np.ndarray            # activation at cutoff for train_keys (-inf if unplayed)
    n_plays: np.ndarray
    hard_neg: np.ndarray        # bool
    source: np.ndarray
    artist_ids: np.ndarray      # int, for the GRL (0 = rare / other)
    n_artists: int
    session_pairs: list[tuple[int, int, float]]   # indices into train_keys
    hn_pairs: list[tuple[int, int]]               # (high-play sibling, hard negative)
    intensity: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    skip_penalty: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    n_days: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    ql_plays: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    ql_skips: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    artist_names: list[str] = field(default_factory=list)


def make_labels(cfg: Config, uni: Universe, cutoff: int, exclude_artists: set[str] | None = None,
                include_feedback: bool = True, include_quodlibet: bool = True) -> SplitLabels:
    """labels from plays strictly before `cutoff`. preview (history) items only enter training once they
    have been played before the cutoff: their mere existence implies a play, so including them earlier
    would leak the future. Quod Libet cumulative stats only enter when max(last_played, last_started) < cutoff."""
    exclude_artists = exclude_artists or set()
    decay = float(cfg.get("listening.actr_decay", 0.5))
    cap_h = float(cfg.get("listening.active_gap_cap_hours", 12))
    gap_s = int(cfg.get("listening.session_gap_minutes", 30)) * 60
    keep = []
    for i, k in enumerate(uni.keys):
        item_artists = uni.all_artists[i] if uni.all_artists else {uni.artist[i]}
        if uni.artist[i] in exclude_artists or (exclude_artists and bool(item_artists & exclude_artists)):
            continue
        p = uni.plays.get(k, [])
        n_before = sum(1 for t in p if t < cutoff)
        if uni.source[i] == 1 and n_before == 0:
            continue
        keep.append(i)
    keys = [uni.keys[i] for i in keep]
    kidx = {k: j for j, k in enumerate(keys)}
    # ACT-R on the active clock built from all plays before cutoff
    played = [(t, k) for t, k in uni.all_plays if k is not None and t < cutoff and k in kidx]
    clock_plays = [(t, k or "_") for t, k in uni.all_plays if t < cutoff]
    act_map = _actr_with_clock(clock_plays, played, cutoff, decay, cap_h)
    actr = np.array([act_map.get(k, -np.inf) for k in keys], dtype=np.float64)
    n_plays = np.array([sum(1 for t in uni.plays.get(k, []) if t < cutoff) for k in keys], dtype=np.int64)
    n_days = np.array([len({t // 86400 for t in uni.plays.get(k, []) if t < cutoff}) for k in keys], dtype=np.int64)

    # Quod Libet leak-free integration: only use rows whose latest play/start event is strictly before cutoff
    ql_plays = np.zeros(len(keys), dtype=np.int64)
    ql_skips = np.zeros(len(keys), dtype=np.int64)
    ql_rating = np.full(len(keys), np.nan, dtype=np.float64)
    if include_quodlibet and uni.quodlibet:
        for j, k in enumerate(keys):
            q = uni.quodlibet.get(k)
            if not q:
                continue
            last_ev = max(q["last_played"], q["last_started"])
            if 0 < last_ev < cutoff:
                ql_plays[j] = q["play_count"]
                ql_skips[j] = q["skip_count"]
            if include_feedback and q["rating"] is not None:
                # ratings carry no timestamp in Quod Libet, so only include in production / feedback-enabled runs
                ql_rating[j] = q["rating"]

    # graded implicit repeat-intensity + skip-ratio penalty
    fin_actr = np.isfinite(actr)
    z_act = np.zeros(len(keys), dtype=np.float64)
    if fin_actr.sum() > 1:
        a = actr[fin_actr]
        z_act[fin_actr] = (a - a.mean()) / (a.std() + 1e-6)
    rec = 1.0 / (1.0 + np.exp(-np.clip(z_act, -4.0, 4.0)))

    total_plays = n_plays + ql_plays
    skip_pen = np.zeros(len(keys), dtype=np.float64)
    for j in range(len(keys)):
        sc = int(ql_skips[j])
        if sc <= 0:
            continue
        tot = int(total_plays[j]) + sc
        ratio = sc / max(tot, 1)
        if (total_plays[j] == 0 and sc >= 1) or (sc >= 2 and ratio > 0.55):
            skip_pen[j] = max(0.0, (ratio - 0.5) * 2.0) * np.log1p(sc)

    intensity = np.zeros(len(keys), dtype=np.float64)
    for j in range(len(keys)):
        tp = int(total_plays[j])
        if tp > 0:
            # combine repeat volume, multi-day stickiness, and gentle ACT-R recency
            rec_term = rec[j] if fin_actr[j] else 0.35
            days_eff = max(int(n_days[j]), 1 if ql_plays[j] == 0 else min(int(ql_plays[j]), 2))
            pos = np.log1p(tp) + 0.65 * np.log1p(max(days_eff - 1, 0)) + 0.55 * rec_term
            intensity[j] = pos - skip_pen[j]
        elif skip_pen[j] > 0:
            intensity[j] = -skip_pen[j]

    if include_feedback:
        for j in range(len(keys)):
            if np.isfinite(ql_rating[j]):
                intensity[j] += (ql_rating[j] - 0.5) * 4.0
        if uni.feedback:
            for k, v in uni.feedback.items():
                if k in kidx and v != 0:
                    j = kidx[k]
                    base = actr[j] if np.isfinite(actr[j]) else -6.0
                    actr[j] = base + v  # explicit/implicit feedback shifts memory activation
                    intensity[j] += v

    # hard negatives by album folder (local tracks only)
    pc = {}
    folder_of = {}
    for j, i in enumerate(keep):
        if uni.source[i] == 0:
            tid = int(uni.keys[i].split(":")[1])
            pc[tid] = int(n_plays[j])
            folder_of[tid] = uni.group[i]
    hn_ids = _hard_negs(pc, folder_of, int(cfg.get("listening.hard_negative_max_plays", 1)),
                        int(cfg.get("listening.hard_negative_sibling_min_plays", 5)))
    hard = np.array([k.startswith("track:") and int(k.split(":")[1]) in hn_ids for k in keys])
    by_folder = defaultdict(list)
    for tid, f in folder_of.items():
        by_folder[f].append(tid)
    hn_pairs = []
    sib_min = int(cfg.get("listening.hard_negative_sibling_min_plays", 5))
    for f, tids in by_folder.items():
        hi = [t for t in tids if pc[t] >= sib_min]
        lo = [t for t in tids if t in hn_ids]
        hn_pairs += [(kidx[f"track:{a}"], kidx[f"track:{b}"]) for a in hi for b in lo]
    # session co-occurrence among train items
    from eigenrhythm.ingest.matching import session_pairs as _sp
    seq = [(t, kidx.get(k) if k else None) for t, k in uni.all_plays if t < cutoff]
    pairs = _sp(seq, gap_s)
    sp = [(a, b, w) for (a, b), w in pairs.items()]
    # artist ids for GRL: artists with >= 3 train items get their own class
    cnt = defaultdict(int)
    arts = [uni.artist[i] for i in keep]
    for a in arts:
        cnt[a] += 1
    amap = {a: n + 1 for n, a in enumerate(sorted(a for a, c in cnt.items() if c >= 3))}
    artist_ids = np.array([amap.get(a, 0) for a in arts])
    return SplitLabels(keys, actr, n_plays, hard, uni.source[keep], artist_ids, len(amap) + 1, sp, hn_pairs,
                       intensity=intensity, skip_penalty=skip_pen, n_days=n_days,
                       ql_plays=ql_plays, ql_skips=ql_skips, artist_names=arts)


def _actr_with_clock(clock_plays, played, cutoff, decay, cap_h) -> dict[str, float]:
    """ACT-R where the active clock is built from every music play (matched or not)."""
    from eigenrhythm.ingest.matching import active_clock, actr_activation
    if not played:
        return {}
    ts = np.array([t for t, _ in clock_plays] + [cutoff], dtype=float)
    clock = active_clock(ts, cap_h * 3600) / 3600.0
    t2c = {}
    for t, c in zip(ts[:-1], clock[:-1]):
        t2c.setdefault(int(t), c)
    ref = clock[-1] + 1e-6
    by = defaultdict(list)
    for t, k in played:
        by[k].append(t2c[int(t)])
    return {k: actr_activation(np.array(v), ref, decay) for k, v in by.items()}


def _hard_negs(pc: dict[int, int], folder_of: dict[int, str], max_plays: int, sib_min: int) -> set[int]:
    groups = defaultdict(list)
    for tid, f in folder_of.items():
        groups[f].append(tid)
    out = set()
    for tids in groups.values():
        if len(tids) > 1 and max(pc[t] for t in tids) >= sib_min:
            out |= {t for t in tids if pc[t] <= max_plays}
    return out


# re-exported for callers that want the db-level helpers
__all__ = ["EmbeddingStore", "load_store", "build_universe", "make_labels", "Universe", "SplitLabels",
           "FEEDBACK_WEIGHTS", "compute_actr", "hard_negatives"]
