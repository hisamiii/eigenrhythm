"""sqlite storage. one file (data/library.db) holds the library index, listening history, matches,
derived per-track listening stats, candidates, feedback and bandit state."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    rel_path TEXT NOT NULL,
    folder TEXT NOT NULL,
    artist TEXT, album_artist TEXT, album TEXT, title TEXT,
    track_no INTEGER, disc_no INTEGER,
    duration REAL, codec TEXT, bitrate INTEGER, sample_rate INTEGER, channels INTEGER, bits_per_sample INTEGER,
    size INTEGER, mtime REAL, content_hash TEXT,
    norm_artist TEXT, norm_title TEXT, norm_album TEXT,
    scanned_at REAL
);
CREATE INDEX IF NOT EXISTS idx_tracks_norm ON tracks(norm_artist, norm_title);
CREATE INDEX IF NOT EXISTS idx_tracks_folder ON tracks(folder);

CREATE TABLE IF NOT EXISTS ytm_plays (
    id INTEGER PRIMARY KEY,
    ts INTEGER NOT NULL,
    video_id TEXT, title TEXT, channel TEXT, channel_url TEXT, artist TEXT,
    is_music INTEGER NOT NULL,
    norm_artist TEXT, norm_title TEXT,
    UNIQUE(ts, video_id)
);
CREATE INDEX IF NOT EXISTS idx_ytm_ts ON ytm_plays(ts);

CREATE TABLE IF NOT EXISTS lastfm_scrobbles (
    id INTEGER PRIMARY KEY,
    ts INTEGER NOT NULL,
    artist TEXT, album TEXT, title TEXT, mbid TEXT, album_mbid TEXT,
    norm_artist TEXT, norm_title TEXT,
    UNIQUE(ts, artist, title)
);

-- a listening event from any source mapped onto a local track
CREATE TABLE IF NOT EXISTS play_matches (
    source TEXT NOT NULL, play_id INTEGER NOT NULL,
    track_id INTEGER NOT NULL REFERENCES tracks(id),
    ts INTEGER NOT NULL, score REAL, method TEXT,
    PRIMARY KEY (source, play_id)
);
CREATE INDEX IF NOT EXISTS idx_pm_track ON play_matches(track_id);

CREATE TABLE IF NOT EXISTS listening_sessions (
    id INTEGER PRIMARY KEY, source TEXT, start_ts INTEGER, end_ts INTEGER, n_plays INTEGER
);

CREATE TABLE IF NOT EXISTS session_pairs (
    a INTEGER NOT NULL, b INTEGER NOT NULL, weight REAL NOT NULL,
    PRIMARY KEY (a, b)
);

CREATE TABLE IF NOT EXISTS track_stats (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id),
    play_count INTEGER NOT NULL DEFAULT 0,
    first_play INTEGER, last_play INTEGER,
    actr REAL, hard_negative INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL, source_id TEXT NOT NULL,
    bucket TEXT NOT NULL, query TEXT,
    artist TEXT, title TEXT, album TEXT, duration REAL, link TEXT,
    preview_url TEXT, preview_path TEXT,
    norm_artist TEXT, norm_title TEXT,
    harvested_at REAL,
    UNIQUE(source, source_id)
);

-- youtube music plays of songs NOT in the local library, mapped onto a harvested 30 s preview
-- (candidates.bucket = 'history'). gives the taste model audio for everything actually listened to.
CREATE TABLE IF NOT EXISTS history_plays (
    play_id INTEGER PRIMARY KEY, candidate_id INTEGER NOT NULL REFERENCES candidates(id), ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hp_cand ON history_plays(candidate_id);

CREATE TABLE IF NOT EXISTS scores (
    item_type TEXT NOT NULL, item_id INTEGER NOT NULL,
    mean REAL, std REAL, best_section INTEGER, model_version TEXT,
    PRIMARY KEY (item_type, item_id)
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY, ts REAL NOT NULL,
    item_type TEXT NOT NULL, item_id INTEGER NOT NULL,
    action TEXT NOT NULL, value REAL, crate TEXT
);

CREATE TABLE IF NOT EXISTS bandit_arms (
    item_type TEXT NOT NULL, item_id INTEGER NOT NULL,
    alpha REAL NOT NULL DEFAULT 0, beta REAL NOT NULL DEFAULT 0,
    n_shown INTEGER NOT NULL DEFAULT 0, last_shown REAL,
    status TEXT NOT NULL DEFAULT 'new',
    PRIMARY KEY (item_type, item_id)
);

-- the 3 structural sections cut from each track / preview (section 0 early, 1 peak, 2 late)
CREATE TABLE IF NOT EXISTS chunks (
    item_type TEXT NOT NULL, item_id INTEGER NOT NULL, k INTEGER NOT NULL,
    start REAL NOT NULL, kind TEXT NOT NULL, path TEXT NOT NULL, energy REAL,
    PRIMARY KEY (item_type, item_id, k)
);

CREATE TABLE IF NOT EXISTS quodlibet_tracks (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id),
    play_count INTEGER NOT NULL DEFAULT 0,
    skip_count INTEGER NOT NULL DEFAULT 0,
    last_played INTEGER,
    last_started INTEGER,
    added INTEGER,
    rating REAL,
    label TEXT,
    mb_artist_id TEXT,
    mb_album_id TEXT,
    mb_track_id TEXT,
    genre TEXT,
    imported_at REAL
);

CREATE TABLE IF NOT EXISTS spotify_plays (
    id INTEGER PRIMARY KEY,
    ts INTEGER NOT NULL,
    ms_played INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    artist TEXT,
    album TEXT,
    title TEXT,
    spotify_uri TEXT,
    reason_start TEXT,
    reason_end TEXT,
    norm_artist TEXT,
    norm_title TEXT,
    UNIQUE(ts, artist, title)
);
CREATE INDEX IF NOT EXISTS idx_spotify_ts ON spotify_plays(ts);

CREATE TABLE IF NOT EXISTS listenbrainz_listens (
    id INTEGER PRIMARY KEY,
    ts INTEGER NOT NULL,
    artist TEXT,
    album TEXT,
    title TEXT,
    recording_mbid TEXT,
    release_mbid TEXT,
    norm_artist TEXT,
    norm_title TEXT,
    UNIQUE(ts, artist, title)
);
CREATE INDEX IF NOT EXISTS idx_lb_ts ON listenbrainz_listens(ts);

CREATE TABLE IF NOT EXISTS skip_events (
    source TEXT NOT NULL,
    play_id INTEGER NOT NULL,
    track_id INTEGER NOT NULL REFERENCES tracks(id),
    ts INTEGER NOT NULL,
    ms_played INTEGER DEFAULT 0,
    PRIMARY KEY (source, play_id)
);
CREATE INDEX IF NOT EXISTS idx_skip_track ON skip_events(track_id);

CREATE TABLE IF NOT EXISTS graph_edges (
    src_artist TEXT NOT NULL,
    edge_type TEXT NOT NULL,
    target TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    source TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (src_artist, edge_type, target)
);
CREATE INDEX IF NOT EXISTS idx_graph_src ON graph_edges(src_artist);
CREATE INDEX IF NOT EXISTS idx_graph_target ON graph_edges(edge_type, target);

CREATE TABLE IF NOT EXISTS lb_similar_artists (
    ref_mbid TEXT NOT NULL,
    ref_artist TEXT NOT NULL DEFAULT '',
    sim_mbid TEXT NOT NULL,
    sim_artist TEXT NOT NULL,
    score REAL NOT NULL,
    algorithm TEXT NOT NULL DEFAULT '',
    fetched_at REAL,
    PRIMARY KEY (ref_mbid, sim_mbid)
);
CREATE INDEX IF NOT EXISTS idx_lbsa_ref ON lb_similar_artists(ref_artist);
CREATE INDEX IF NOT EXISTS idx_lbsa_sim ON lb_similar_artists(sim_artist);

CREATE TABLE IF NOT EXISTS lb_similar_recordings (
    ref_mbid TEXT NOT NULL,
    ref_artist TEXT NOT NULL DEFAULT '',
    ref_title TEXT NOT NULL DEFAULT '',
    sim_mbid TEXT NOT NULL,
    sim_artist TEXT NOT NULL,
    sim_title TEXT NOT NULL,
    release_name TEXT,
    score REAL NOT NULL,
    algorithm TEXT NOT NULL DEFAULT '',
    fetched_at REAL,
    PRIMARY KEY (ref_mbid, sim_mbid)
);
CREATE INDEX IF NOT EXISTS idx_lbsr_ref ON lb_similar_recordings(ref_artist, ref_title);
CREATE INDEX IF NOT EXISTS idx_lbsr_sim ON lb_similar_recordings(sim_artist, sim_title);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False, timeout=120)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    # additive migration for existing DBs
    cols = {r[1] for r in con.execute("PRAGMA table_info(lastfm_scrobbles)")}
    if "album_mbid" not in cols:
        con.execute("ALTER TABLE lastfm_scrobbles ADD COLUMN album_mbid TEXT")
    cand_cols = {r[1] for r in con.execute("PRAGMA table_info(candidates)")}
    if "audio_kind" not in cand_cols:
        con.execute("ALTER TABLE candidates ADD COLUMN audio_kind TEXT")
    return con


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, str(value)))
    con.commit()


def get_meta(con: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default
