"""a tiny self-contained world: config, sqlite db, real audio files, synthetic embedding store, trained
2-member ensemble. no network, no personal data."""

from __future__ import annotations

import json
import os
import time

# Prevent CPU thread oversubscription under bare `pytest -n auto` (e.g. 32 xdist workers x 16 OMP threads).
# Always override inherited host `OMP_NUM_THREADS` (often 16+) unless explicitly opted out.
if os.environ.get("PYTEST_XDIST_WORKER") and not os.environ.get("EIGENRHYTHM_KEEP_XDIST_THREADS"):
    for _var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[_var] = "1"

import numpy as np
import pytest
import soundfile as sf

from eigenrhythm.config import config_from_dict
from eigenrhythm.db import connect

SR = 24000


def pytest_configure(config: pytest.Config) -> None:
    if os.environ.get("PYTEST_XDIST_WORKER") and not os.environ.get("EIGENRHYTHM_KEEP_XDIST_THREADS"):
        try:
            import torch

            torch.set_num_threads(1)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except Exception:  # noqa: BLE001
            pass


def _tone(path, freq, seconds=4.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    y = 0.2 * np.sin(2 * np.pi * freq * t).astype(np.float32)
    sf.write(str(path), y, sr)


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("world")
    music = root / "music"
    (music / "Album A").mkdir(parents=True)
    (music / "Album B").mkdir(parents=True)
    emb = root / "emb"
    emb.mkdir()
    prev = root / "previews"
    prev.mkdir()
    raw = {
        "paths": {"music_dir": str(music), "data_dir": str(root), "db": str(root / "library.db"),
                  "chunks_dir": str(root / "chunks"), "previews_dir": str(prev), "embeddings_dir": str(emb),
                  "models_dir": str(root / "models"), "staging_dir": str(root / "staging")},
        "library": {"extensions": [".flac", ".wav"], "exclude_dirs": [], "hash_workers": 2},
        "listening": {"session_gap_minutes": 30, "actr_decay": 0.5, "hard_negative_max_plays": 1,
                      "hard_negative_sibling_min_plays": 3, "fuzzy_threshold": 88},
        "audio": {"sample_rate": SR, "chunk_seconds": 1, "opus_bitrate": "32k", "workers": 2, "nice": 0},
        "model": {"device": "cpu", "dim": 32, "prototypes": 4, "ensemble": 2, "epochs": 2, "batch_size": 32,
                  "lr": 3e-3, "seed": 1, "parallel_members": 1},
        "server": {"crate_size": 6},
        "quality": {"lossless_min_cutoff_hz": 19000},
    }
    cfg = config_from_dict(raw, root)
    con = connect(cfg.path("paths.db"))
    rng = np.random.default_rng(0)
    keys = []
    # 12 local tracks over 2 albums
    for n in range(12):
        album = "Album A" if n < 6 else "Album B"
        p = music / album / f"{n:02d} Song {n}.flac"
        _tone(p, 200 + 40 * n)
        con.execute("INSERT INTO tracks (path, rel_path, folder, artist, album_artist, album, title, track_no, duration, "
                    "codec, size, mtime, content_hash, norm_artist, norm_title, norm_album) VALUES "
                    "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (str(p), f"{album}/{p.name}", album, f"Artist {n // 6}", f"Artist {n // 6}", album, f"Song {n}",
                     n % 6 + 1, 4.0, "flac", p.stat().st_size, p.stat().st_mtime, f"h{n}", f"artist {n // 6}",
                     f"song {n}", album.lower()))
        keys.append(f"track:{n + 1}")
    now = int(time.time())
    # plays: tracks 1-3 heavy, others none; a session links 1 and 2
    pid = 0
    for tid, count in [(1, 6), (2, 4), (3, 3), (7, 5)]:
        for c in range(count):
            pid += 1
            ts = now - 86400 * (c + 1) - tid * 60
            con.execute("INSERT INTO ytm_plays (id, ts, video_id, title, channel, artist, is_music, norm_artist, norm_title) "
                        "VALUES (?,?,?,?,?,?,1,?,?)", (pid, ts, f"v{pid}", f"Song {tid}", f"Artist {(tid - 1) // 6} - Topic",
                                                        f"Artist {(tid - 1) // 6}", f"artist {(tid - 1) // 6}", f"song {tid}"))
            con.execute("INSERT INTO play_matches VALUES ('ytm', ?, ?, ?, 100, 'exact')", (pid, tid, ts))
    # candidates: 8 deep cuts, 8 outside, 4 history
    cid = 0
    for bucket, n in (("deep_cut", 8), ("outside", 8), ("history", 4)):
        for k in range(n):
            cid += 1
            p = prev / f"c{cid:06d}.wav"
            _tone(p, 300 + 25 * cid, seconds=3)
            con.execute("INSERT INTO candidates (id, source, source_id, bucket, query, artist, title, album, duration, link, "
                        "preview_url, preview_path, norm_artist, norm_title, harvested_at) VALUES "
                        "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (cid, "deezer", str(1000 + cid), bucket, "q", f"Cand Artist {cid % 5}", f"Cand {cid}", "LP", 30,
                         f"https://example.invalid/{cid}", "https://example.invalid/p.mp3", str(p), f"cand artist {cid % 5}",
                         f"cand {cid}", time.time()))
            keys.append(f"candidate:{cid}")
    for k, cid_ in enumerate(range(17, 21)):
        pid += 1
        con.execute("INSERT INTO ytm_plays (id, ts, video_id, title, channel, artist, is_music) VALUES (?,?,?,?,?,?,1)",
                    (pid, now - 3600 * (k + 1), f"h{pid}", f"Cand {cid_}", "x", "x"))
        con.execute("INSERT INTO history_plays VALUES (?,?,?)", (pid, cid_, now - 3600 * (k + 1)))
    con.commit()
    # synthetic embeddings with a planted "taste" direction for played items
    d = rng.standard_normal(64)
    N = len(keys)
    om = rng.standard_normal((N, 3, 3, 64)).astype(np.float32)
    mu = rng.standard_normal((N, 3, 16)).astype(np.float32)
    for i, k in enumerate(keys):
        if k in {"track:1", "track:2", "track:3", "track:7"} or k in {"candidate:3", "candidate:11"}:
            om[i] += 1.0 * d
    np.savez(emb / "library.npz", keys=np.array(keys), omar=om.astype(np.float16), mulan=mu.astype(np.float16),
             meta=json.dumps({}))
    texts = ["j-core", "neurofunk", "ambient piano"]
    np.savez(emb / "texts.npz", texts=np.array(texts), emb=rng.standard_normal((3, 16)).astype(np.float32))
    con.close()
    from eigenrhythm.ingest.matching import derive_stats
    con = connect(cfg.path("paths.db"))
    derive_stats(cfg, con)
    con.close()
    from eigenrhythm.model.train import train_production
    meta = train_production(cfg)
    return {"cfg": cfg, "root": root, "meta": meta, "keys": keys}
