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
    # Optional frontier v2 memmap-backed arrays (loaded seamlessly from data/embeddings_v2/ when present)
    v2_keys: list[str] = field(default_factory=list)
    v2_index: dict[str, int] = field(default_factory=dict)
    omar_temporal: np.ndarray | None = None   # (N2, 3, K=6, G=3, 1024) fp16
    omar_stems: np.ndarray | None = None      # (N2, 3, 4, G=3, 1024) fp16
    stem_active: np.ndarray | None = None     # (N2, 3, 4) bool
    dynamics: np.ndarray | None = None        # (N2, 3, 16) fp16

    def __post_init__(self):
        self.index = {k: i for i, k in enumerate(self.keys)}
        if self.v2_keys and not self.v2_index:
            self.v2_index = {k: i for i, k in enumerate(self.v2_keys)}

    def __len__(self):
        return len(self.keys)

    def rows(self, keys: list[str]) -> np.ndarray:
        return np.array([self.index[k] for k in keys], dtype=np.int64)

    def has(self, key: str) -> bool:
        return key in self.index

    @property
    def has_v2(self) -> bool:
        return (
            self.omar_temporal is not None
            and self.omar_stems is not None
            and self.stem_active is not None
            and self.dynamics is not None
            and len(self.v2_index) > 0
        )

    def has_all_v2(self, keys: list[str]) -> bool:
        return self.has_v2 and all(k in self.v2_index for k in keys)

    def v2_rows(self, keys: list[str]) -> np.ndarray:
        return np.array([self.v2_index[k] for k in keys], dtype=np.int64)

    def get_v2_arrays(
        self,
        keys: list[str],
        fields: tuple[str, ...] | None = None,
    ) -> dict[str, np.ndarray]:
        """Fetch selected v2 arrays (`omar_temporal`, `omar_stems`, `stem_active`, `dynamics`) aligned to `keys`.
        When an item lacks v2 data (graceful fallback), synthesizes safe zero-stem/1-token fallback."""
        want = set(fields) if fields is not None else {"omar_temporal", "omar_stems", "stem_active", "dynamics"}
        n = len(keys)
        if not self.has_v2:
            rows = self.rows(keys)
            om = self.omar[rows]  # (N, 3, G, C)
            out: dict[str, np.ndarray] = {}
            if "omar_temporal" in want:
                out["omar_temporal"] = om[:, :, None, :, :]
            if "omar_stems" in want:
                out["omar_stems"] = np.zeros((n, om.shape[1], 4, om.shape[2], om.shape[3]), dtype=np.float16)
            if "stem_active" in want:
                out["stem_active"] = np.zeros((n, om.shape[1], 4), dtype=bool)
            if "dynamics" in want:
                out["dynamics"] = np.zeros((n, om.shape[1], 16), dtype=np.float16)
            return out
        if self.has_all_v2(keys):
            r2 = self.v2_rows(keys)
            out = {}
            if "omar_temporal" in want:
                out["omar_temporal"] = np.asarray(self.omar_temporal[r2])
            if "omar_stems" in want:
                out["omar_stems"] = np.asarray(self.omar_stems[r2])
            if "stem_active" in want:
                out["stem_active"] = np.asarray(self.stem_active[r2])
            if "dynamics" in want:
                out["dynamics"] = np.asarray(self.dynamics[r2])
            return out
        K = self.omar_temporal.shape[2]
        G = self.omar_temporal.shape[3]
        C = self.omar_temporal.shape[4]
        D = self.dynamics.shape[2]
        out_t = np.zeros((n, 3, K, G, C), dtype=np.float16) if "omar_temporal" in want else None
        out_s = np.zeros((n, 3, 4, G, C), dtype=np.float16) if "omar_stems" in want else None
        out_a = np.zeros((n, 3, 4), dtype=bool) if "stem_active" in want else None
        out_d = np.zeros((n, 3, D), dtype=np.float16) if "dynamics" in want else None
        dyn_fallback: np.ndarray | None = None
        if out_d is not None and len(self.dynamics) > 0:
            # SERV-04: impute missing v2 dynamics with catalog mean rather than 0.0 (+5.77 sigma OOD!)
            cached_mean = getattr(self, "_v2_dyn_mean_cache", None)
            if cached_mean is None:
                n_samp = min(len(self.dynamics), 4096)
                cached_mean = np.asarray(self.dynamics[:n_samp], dtype=np.float32).mean(axis=(0, 1)).astype(np.float16)
                self._v2_dyn_mean_cache = cached_mean
            dyn_fallback = cached_mean
        for i, k in enumerate(keys):
            j = self.v2_index.get(k)
            if j is not None:
                if out_t is not None:
                    out_t[i] = self.omar_temporal[j]
                if out_s is not None:
                    out_s[i] = self.omar_stems[j]
                if out_a is not None:
                    out_a[i] = self.stem_active[j]
                if out_d is not None:
                    out_d[i] = self.dynamics[j]
            else:
                if k in self.index and out_t is not None:
                    out_t[i] = self.omar[self.index[k]][:, None, :, :]
                if out_d is not None and dyn_fallback is not None:
                    out_d[i] = dyn_fallback[None, :]
        out = {}
        if out_t is not None:
            out["omar_temporal"] = out_t
        if out_s is not None:
            out["omar_stems"] = out_s
        if out_a is not None:
            out["stem_active"] = out_a
        if out_d is not None:
            out["dynamics"] = out_d
        return out


def load_store(emb_dir: str | Path, v2_dir: str | Path | None = None) -> EmbeddingStore:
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
        store = EmbeddingStore([], np.zeros((0, 3, 3, 1024), np.float16), np.zeros((0, 3, 512), np.float16))
    else:
        store = EmbeddingStore(keys, np.stack(om), np.stack(mu), meta=meta)

    # Auto-detect sibling data/embeddings_v2/ memmap store when present (zero-copy mmap_mode="r")
    cand_v2 = Path(v2_dir) if v2_dir is not None else (emb_dir.parent / "embeddings_v2")
    if (
        cand_v2.exists()
        and (cand_v2 / "keys.json").exists()
        and (cand_v2 / "omar_temporal.npy").exists()
        and (cand_v2 / "omar_stems.npy").exists()
        and (cand_v2 / "stem_active.npy").exists()
        and (cand_v2 / "dynamics.npy").exists()
    ):
        try:
            v2_keys = json.loads((cand_v2 / "keys.json").read_text())
            store.v2_keys = v2_keys
            store.v2_index = {k: i for i, k in enumerate(v2_keys)}
            store.omar_temporal = np.load(cand_v2 / "omar_temporal.npy", mmap_mode="r")
            store.omar_stems = np.load(cand_v2 / "omar_stems.npy", mmap_mode="r")
            store.stem_active = np.load(cand_v2 / "stem_active.npy", mmap_mode="r")
            store.dynamics = np.load(cand_v2 / "dynamics.npy", mmap_mode="r")
            if (cand_v2 / "meta.json").exists():
                store.meta["embeddings_v2"] = json.loads((cand_v2 / "meta.json").read_text())
        except Exception as e:  # noqa: BLE001
            log.warning("could not attach embeddings_v2 from %s: %s", cand_v2, e)
    return store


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
    durations: dict[str, float] = field(default_factory=dict)  # key -> track duration in seconds (for D2Q)
    feedback_events: dict[str, list[tuple[float, float]]] = field(default_factory=dict)  # key -> [(ts, delta)] (PERS-01)


def build_universe(cfg: Config, store: EmbeddingStore) -> Universe:
    con = connect(cfg.path("paths.db"))
    keys, source, artist, all_artists, group = [], [], [], [], []
    durations: dict[str, float] = {}
    for r in con.execute("SELECT id, artist, album_artist, folder, duration FROM tracks ORDER BY id"):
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
            if r["duration"]:
                durations[k] = float(r["duration"])
    for r in con.execute("SELECT id, artist, duration FROM candidates WHERE bucket='history' ORDER BY id"):
        k = f"candidate:{r['id']}"
        if store.has(k):
            keys.append(k)
            source.append(1)
            pa = primary_artist(r["artist"])
            artist.append(pa)
            aset = set(split_artists(r["artist"])) | ({pa} if pa else set())
            all_artists.append({a for a in aset if a})
            group.append(None)
            if r["duration"]:
                durations[k] = float(r["duration"])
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
    fb_events: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for ts, t, i, action, value in con.execute("SELECT ts, item_type, item_id, action, value FROM feedback"):
        delta = FEEDBACK_WEIGHTS.get(action, 0.0)
        eff = delta if value is None else delta * float(value)
        if eff != 0.0:
            key = f"{t}:{i}"
            fb[key] += eff
            fb_events[key].append((float(ts or 0.0), float(eff)))
    for ts, tid in con.execute("SELECT ts, track_id FROM skip_events"):
        key = f"track:{tid}"
        eff = float(FEEDBACK_WEIGHTS["skipped"])
        fb[key] += eff
        fb_events[key].append((float(ts or 0.0), eff))
    ql: dict[str, dict] = {}
    ql_cols = {r[1] for r in con.execute("PRAGMA table_info(quodlibet_tracks)").fetchall()}
    has_added = "added" in ql_cols
    q_sel = (
        "SELECT track_id, play_count, skip_count, last_played, last_started, added, rating FROM quodlibet_tracks"
        if has_added
        else "SELECT track_id, play_count, skip_count, last_played, last_started, rating FROM quodlibet_tracks"
    )
    for r in con.execute(q_sel):
        ql[f"track:{r['track_id']}"] = {
            "play_count": int(r["play_count"] or 0),
            "skip_count": int(r["skip_count"] or 0),
            "last_played": int(r["last_played"]) if r["last_played"] else 0,
            "last_started": int(r["last_started"]) if r["last_started"] else 0,
            "added": int(r["added"]) if (has_added and r["added"]) else 0,
            "rating": float(r["rating"]) if r["rating"] is not None else None,
        }
    con.close()
    return Universe(
        keys, np.array(source), artist, group, dict(plays), allp, dict(fb),
        all_artists, ql, durations, dict(fb_events),
    )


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
    durations: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))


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
        # PERS-01: filter feedback & skip_events strictly by ts < cutoff when timestamps are available
        if uni.feedback_events:
            fb_filtered: dict[str, float] = {}
            for k, evs in uni.feedback_events.items():
                v = sum(delta for ts_ev, delta in evs if ts_ev < cutoff)
                if v != 0.0:
                    fb_filtered[k] = v
        else:
            fb_filtered = uni.feedback or {}
        if fb_filtered:
            for k, v in fb_filtered.items():
                if k in kidx and v != 0:
                    j = kidx[k]
                    base = actr[j] if np.isfinite(actr[j]) else -6.0
                    actr[j] = base + v  # explicit/implicit feedback shifts memory activation
                    intensity[j] += v

    # hard negatives by (album folder, primary artist) with compilation-size cap (PERS-02)
    pc = {}
    group_of: dict[int, tuple[str, str]] = {}
    for j, i in enumerate(keep):
        if uni.source[i] == 0:
            tid = int(uni.keys[i].split(":")[1])
            pc[tid] = int(total_plays[j])
            f_str = (uni.group[i] or "").strip()
            art_str = (uni.artist[i] or "").strip()
            if f_str and f_str != "." and art_str:
                group_of[tid] = (f_str, art_str)
    max_grp = int(cfg.get("listening.hard_negative_max_group_size", 30))
    hn_ids = _hard_negs(
        pc,
        group_of,
        int(cfg.get("listening.hard_negative_max_plays", 1)),
        int(cfg.get("listening.hard_negative_sibling_min_plays", 5)),
        max_group_size=max_grp,
    )
    hard = np.array([k.startswith("track:") and int(k.split(":")[1]) in hn_ids for k in keys])
    by_folder: dict[tuple[str, str], list[int]] = defaultdict(list)
    for tid, grp in group_of.items():
        by_folder[grp].append(tid)
    hn_pairs = []
    sib_min = int(cfg.get("listening.hard_negative_sibling_min_plays", 5))
    for grp, tids in by_folder.items():
        if not (2 <= len(tids) <= max_grp):
            continue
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
    durs = np.array([uni.durations.get(k, 210.0) for k in keys], dtype=np.float64)
    return SplitLabels(keys, actr, n_plays, hard, uni.source[keep], artist_ids, len(amap) + 1, sp, hn_pairs,
                       intensity=intensity, skip_penalty=skip_pen, n_days=n_days,
                       ql_plays=ql_plays, ql_skips=ql_skips, artist_names=arts, durations=durs)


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


def _hard_negs(
    pc: dict[int, int],
    folder_of: dict[int, str | tuple[str, str]],
    max_plays: int,
    sib_min: int,
    *,
    max_group_size: int = 30,
) -> set[int]:
    groups = defaultdict(list)
    for tid, f in folder_of.items():
        if not f or f == ".":
            continue
        groups[f].append(tid)
    out = set()
    for tids in groups.values():
        if 2 <= len(tids) <= int(max_group_size) and max(pc[t] for t in tids) >= sib_min:
            out |= {t for t in tids if pc[t] <= max_plays}
    return out


# re-exported for callers that want the db-level helpers
__all__ = ["EmbeddingStore", "load_store", "build_universe", "make_labels", "Universe", "SplitLabels",
           "FEEDBACK_WEIGHTS", "compute_actr", "hard_negatives"]
