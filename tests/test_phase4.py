"""Phase 4 unit and integration tests:
- device="auto" (CUDA / ROCm / MPS / CPU + safe autocast gating)
- eigenrhythm init wizard
- eigenrhythm find (artist / genre / label / vibe + include_heard)
- multi-source audio resolver cascade (deezer -> itunes -> ytdlp -> slskd audition)
- major-label cap (max_label_artists = 500) in graph.py
- Spotify Extended Streaming History (completion + real skip negatives)
- ListenBrainz (public API + JSONL export)
- RYM / Discogs / generic CSV list importer
- slskd auto-fetch + real FFT transcode rejection + automatic peer retry + staging
- Poweramp zero-Syncthing HTTP pull-sync + bearer token auth + auto-pruning
- OpenSubsonic endpoints (/rest/ping, getPlaylists, getPlaylist, stream, scrobble, getRandomSongs, search3)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from eigenrhythm.config import config_from_dict
from eigenrhythm.db import connect


# ---------------------------------------------------------------- 1. device="auto"


def test_device_auto_cuda_rocm_mps_cpu():
    from eigenrhythm import device as devmod

    # CUDA (NVIDIA sm>=80)
    with patch.object(torch.cuda, "is_available", return_value=True), \
         patch.object(devmod, "is_rocm", return_value=False), \
         patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), \
         patch.object(torch.cuda, "is_bf16_supported", return_value=True):
        assert devmod.resolve_device("auto") == "cuda"
        assert devmod.autocast_dtype("cuda", "auto") == torch.bfloat16
        assert devmod.autocast_dtype("cuda", "fp32") is None

    # NVIDIA older GPU (sm 61 -> no auto autocast)
    with patch.object(torch.cuda, "is_available", return_value=True), \
         patch.object(devmod, "is_rocm", return_value=False), \
         patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert devmod.autocast_dtype("cuda", "auto") is None

    # AMD ROCm HIP
    with patch.object(torch.cuda, "is_available", return_value=True), \
         patch.object(devmod, "is_rocm", return_value=True), \
         patch.object(torch.cuda, "is_bf16_supported", return_value=True):
        assert devmod.resolve_device("auto") == "cuda"
        assert devmod.autocast_dtype("cuda", "auto") == torch.bfloat16
        info = devmod.device_info("auto")
        assert info["backend"] == "rocm"

    # Apple MPS
    with patch.object(torch.cuda, "is_available", return_value=False), \
         patch.object(devmod, "mps_available", return_value=True):
        assert devmod.resolve_device("auto") == "mps"
        assert devmod.autocast_dtype("mps", "auto") == torch.float16
        assert devmod.device_info("auto")["backend"] == "mps"

    # CPU fallback
    with patch.object(torch.cuda, "is_available", return_value=False), \
         patch.object(devmod, "mps_available", return_value=False):
        assert devmod.resolve_device("auto") == "cpu"
        assert devmod.resolve_device("cuda") == "cpu"
        assert devmod.resolve_device("mps") == "cpu"
        assert devmod.autocast_dtype("cpu", "auto") is None


# ---------------------------------------------------------------- 2. eigenrhythm init


def test_init_wizard_non_interactive(tmp_path):
    from eigenrhythm.init_wizard import run_init

    out = tmp_path / "config.toml"
    with patch("eigenrhythm.init_wizard._probe_slskd", return_value=False):
        res = run_init(
            out_path=out,
            non_interactive=True,
            music_dir=str(tmp_path / "Music"),
            lastfm_user="alice",
            listenbrainz_user="alice_lb",
            no_slskd=True,
            device="auto",
            cwd=tmp_path,
        )
    assert out.exists()
    assert res["audio_resolvers"] == ["deezer", "itunes", "ytdlp"]
    txt = out.read_text()
    assert 'device = \'auto\'' in txt or 'device = "auto"' in txt
    assert "slskd" not in txt.split("audio_resolvers")[1].splitlines()[0]


# ---------------------------------------------------------------- 3. eigenrhythm find


def test_find_artist_label_genre_vibe(world):
    from eigenrhythm.find import find_tracks

    cfg = world["cfg"]
    con = connect(cfg.path("paths.db"))
    con.execute("UPDATE candidates SET artist='RoughSketch', title='Grimm', query='mb-label:Notebook Records' WHERE id=1")
    con.execute("UPDATE candidates SET artist='DJ Noriken', title='Makina Rush', query='tag:makina' WHERE id=2")
    con.commit()
    con.close()

    res_art = find_tracks(cfg, artist="RoughSketch", limit=5)
    assert any(it["artist"] == "RoughSketch" for it in res_art["items"])

    res_lbl = find_tracks(cfg, label="Notebook Records", limit=5)
    assert any(it["id"] == "c1" for it in res_lbl["items"])

    res_gen = find_tracks(cfg, genre="makina", limit=5,
                          text_encoder=lambda ts: np.ones((len(ts), 16), np.float32))
    assert any(it["id"] == "c2" for it in res_gen["items"])

    res_vibe = find_tracks(cfg, vibe="fast euphoric supersaw hardcore", limit=5,
                           text_encoder=lambda ts: np.ones((len(ts), 16), np.float32))
    assert len(res_vibe["items"]) == 5
    assert all("similarity" in it for it in res_vibe["items"])
    assert all(it["type"] == "candidate" for it in res_vibe["items"])

    res_heard = find_tracks(cfg, artist="Artist 0", include_heard=True, limit=10)
    assert any(it["type"] == "track" for it in res_heard["items"])


# ---------------------------------------------------------------- 4. resolvers + ytdlp + slskd audition


def _make_full_band_wav(path: Path, seconds: float = 8.0, sr: int = 44100):
    rng = np.random.default_rng(42)
    y = (0.15 * rng.standard_normal(int(seconds * sr))).astype(np.float32)
    sf.write(str(path), y, sr)


def _make_transcoded_flac(path: Path, seconds: float = 8.0, sr: int = 44100, cutoff_hz: float = 15500.0):
    """Create a synthetic FLAC with a sharp spectral brickwall cliff at cutoff_hz (simulating 128kbps MP3 transcode)."""
    rng = np.random.default_rng(7)
    n = int(seconds * sr)
    y = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec[freqs > cutoff_hz] *= 1e-4  # -80 dB brickwall shelf
    y_lp = np.fft.irfft(spec, n=n).astype(np.float32)
    y_lp = 0.25 * y_lp / (np.max(np.abs(y_lp)) + 1e-8)
    sf.write(str(path), y_lp, sr, format="FLAC")


def test_ytdlp_resolver_extracts_3_structural_chunks_and_cleans_temp(tmp_path):
    from eigenrhythm.harvest.resolvers import resolve_ytdlp

    cfg = config_from_dict({
        "paths": {"chunks_dir": str(tmp_path / "chunks")},
        "audio": {"sample_rate": 24000, "chunk_seconds": 1.0, "opus_bitrate": "32k", "nice": 0},
    }, tmp_path)

    def fake_runner(cmd, **kwargs):
        out_tpl = cmd[cmd.index("-o") + 1]
        dest = Path(out_tpl.replace("%(ext)s", "wav"))
        _make_full_band_wav(dest, seconds=6.0, sr=24000)
        info = {"id": "abc123", "extractor_key": "Bandcamp", "webpage_url": "https://bandcamp.example/track/demo",
                "duration": 6.0, "artist": "Indie Act", "track": "Deep Cut"}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(info) + "\n", stderr="")

    with patch("eigenrhythm.harvest.resolvers._ytdlp_bin", return_value="/usr/bin/yt-dlp"):
        res = resolve_ytdlp("Indie Act", "Deep Cut", cfg, out_prefix=tmp_path / "chunks" / "c999", runner=fake_runner)

    assert res is not None
    assert res.source == "ytdlp:bandcamp"
    assert res.chunks is not None and len(res.chunks) == 3
    assert [c["kind"] for c in res.chunks] == ["early", "peak", "late"]
    for c in res.chunks:
        assert Path(c["path"]).exists() and Path(c["path"]).stat().st_size > 100


def test_major_label_cap_skips_giant_labels(tmp_path):
    from eigenrhythm.harvest.graph import MusicBrainzClient, harvest_label_compilation_graph
    from eigenrhythm.harvest.previews import HeardIndex, Http

    cfg = config_from_dict({
        "paths": {"db": str(tmp_path / "lib.db")},
        "harvest": {
            "deezer_base": "https://dz.test",
            "itunes_base": "https://it.test",
            "mb_max_labels": 4,
            "mb_max_compilations": 0,
            "mb_max_label_releases": 4000,
            "max_label_artists": 500,
            "max_per_label": 10,
            "graph_per_artist": 2,
            "user_agent": "test",
        },
    }, tmp_path)
    con = connect(cfg.path("paths.db"))
    # seed 2 labels: one giant major (900 artists) and one indie label (45 artists)
    for i, lbl in enumerate(("Giant Corp Label", "Small Indie Circle"), 1):
        con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                    "VALUES (?,?,?,?,?,?,?,?)", (i, f"/m/{i}.flac", f"{i}.flac", "f", f"Seed {i}", f"T{i}", f"seed {i}", f"t{i}"))
        con.execute("INSERT INTO quodlibet_tracks (track_id, play_count, label) VALUES (?, 5, ?)", (i, lbl))
    con.commit()

    def mb_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        q = dict(request.url.params)
        if path.endswith("/label"):
            if "Giant Corp" in q.get("query", ""):
                return httpx.Response(200, json={"labels": [{"id": "11111111-1111-1111-1111-111111111111", "name": "Giant Corp Label"}]})
            return httpx.Response(200, json={"labels": [{"id": "22222222-2222-2222-2222-222222222222", "name": "Small Indie Circle"}]})
        if path.endswith("/release"):
            if q.get("label") == "11111111-1111-1111-1111-111111111111":
                return httpx.Response(200, json={"release-count": 300, "releases": [{"artist-credit": [{"name": "Pop Megastar"}]}]})
            return httpx.Response(200, json={"release-count": 40, "releases": [{"artist-credit": [{"name": "Underground Peer"}]}]})
        if path.endswith("/artist"):
            if q.get("label") == "11111111-1111-1111-1111-111111111111":
                return httpx.Response(200, json={"artist-count": 900, "artists": []})
            return httpx.Response(200, json={"artist-count": 45, "artists": []})
        return httpx.Response(200, json={})

    def dz_handler(request: httpx.Request) -> httpx.Response:
        if "/search/artist" in request.url.path:
            name = request.url.params.get("q", "")
            return httpx.Response(200, json={"data": [{"id": 77, "name": name}]})
        if "/artist/77/top" in request.url.path:
            return httpx.Response(200, json={"data": [{
                "id": 901, "title": "Circle Track", "duration": 200, "rank": 100,
                "readable": True, "preview": "https://cdn.test/p.mp3", "link": "https://dz.test/t/901",
                "artist": {"id": 77, "name": "Underground Peer"}, "album": {"title": "EP"},
            }]})
        return httpx.Response(200, json={"data": [], "results": []})

    mb = MusicBrainzClient("test", base_url="https://mb.test", min_interval=0.0, transport=httpx.MockTransport(mb_handler))
    http = Http("test", min_interval=0.0, transport=httpx.MockTransport(dz_handler))
    cands, stats = harvest_label_compilation_graph(con, mb, http, cfg, HeardIndex(con))
    con.close()

    assert stats["labels_walked"] == 1
    assert [c["artist"] for c in cands] == ["Underground Peer"]


# ---------------------------------------------------------------- 5. Spotify, ListenBrainz, CSV list importers


def test_spotify_importer_plays_and_skips(tmp_path):
    from eigenrhythm.ingest.matching import run_matching
    from eigenrhythm.ingest.spotify import import_spotify
    from eigenrhythm.model.data import EmbeddingStore, build_universe

    cfg = config_from_dict({
        "paths": {"db": str(tmp_path / "lib.db"), "embeddings_dir": str(tmp_path / "emb")},
        "listening": {"min_play_seconds": 30, "fuzzy_threshold": 88},
    }, tmp_path)
    con = connect(cfg.path("paths.db"))
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                "VALUES (1, '/m/1.flac', '1.flac', 'f', 'Camellia', 'GHOST', 'camellia', 'ghost')")
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                "VALUES (2, '/m/2.flac', '2.flac', 'f', 'Camellia', 'Skipped Song', 'camellia', 'skipped song')")
    con.commit()
    con.close()

    sp_file = tmp_path / "Streaming_History_Audio_2025.json"
    sp_file.write_text(json.dumps([
        {"ts": "2025-05-01T12:00:00Z", "ms_played": 210000, "skipped": False,
         "master_metadata_track_name": "GHOST", "master_metadata_album_artist_name": "Camellia",
         "master_metadata_album_album_name": "CYPHISONIA"},
        {"ts": "2025-05-01T12:05:00Z", "ms_played": 8000, "skipped": True,
         "master_metadata_track_name": "Skipped Song", "master_metadata_album_artist_name": "Camellia"},
        {"ts": "2025-05-01T12:10:00Z", "ms_played": 180000, "skipped": False,
         "master_metadata_track_name": None, "master_metadata_album_artist_name": None},  # podcast ignored
    ]))

    res = import_spotify(cfg, sp_file)
    assert res["inserted"] == 2 and res["completed"] == 1 and res["skips"] == 1

    mstat = run_matching(cfg)
    assert mstat["spotify_matched"] == 1
    assert mstat["spotify_skips_matched"] == 1

    store = EmbeddingStore(["track:1", "track:2"], np.zeros((2, 3, 3, 8), np.float16), np.zeros((2, 3, 4), np.float16))
    uni = build_universe(cfg, store)
    assert len(uni.plays["track:1"]) == 1
    assert uni.feedback["track:2"] < 0  # real skip negative!


def test_listenbrainz_api_and_jsonl(tmp_path):
    from eigenrhythm.ingest.listenbrainz import import_jsonl, sync_api
    from eigenrhythm.ingest.matching import run_matching

    cfg = config_from_dict({
        "paths": {"db": str(tmp_path / "lib.db")},
        "listenbrainz": {"user": "tester", "base_url": "https://lb.test/1"},
    }, tmp_path)
    con = connect(cfg.path("paths.db"))
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                "VALUES (1, '/m/1.flac', '1.flac', 'f', 't+pazolite', 'CENSORED!!', 't+pazolite', 'censored')")
    con.commit()
    con.close()

    def lb_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "payload": {"listens": [
                {"listened_at": 1700000100, "track_metadata": {
                    "artist_name": "t+pazolite", "track_name": "CENSORED!!", "release_name": "Good",
                    "additional_info": {"recording_mbid": "rec-1"},
                }},
            ]}
        })

    r_api = sync_api(cfg, transport=httpx.MockTransport(lb_handler))
    assert r_api["inserted"] == 1

    jl = tmp_path / "listens.jsonl"
    jl.write_text(json.dumps({
        "listened_at": 1700000500,
        "track_metadata": {"artist_name": "t+pazolite", "track_name": "CENSORED!!"},
    }) + "\n")
    r_jl = import_jsonl(cfg, jl)
    assert r_jl["inserted"] == 1 and r_jl["total_listenbrainz"] == 2

    mstat = run_matching(cfg)
    assert mstat["listenbrainz_matched"] == 2


def test_rym_csv_list_importer(tmp_path):
    from eigenrhythm.ingest.lists import harvest_list

    cfg = config_from_dict({
        "paths": {"db": str(tmp_path / "lib.db"), "chunks_dir": str(tmp_path / "chunks"),
                  "previews_dir": str(tmp_path / "previews")},
        "harvest": {"deezer_base": "https://dz.test", "audio_resolvers": ["deezer"], "user_agent": "test"},
    }, tmp_path)
    csv_p = tmp_path / "rym_chart.csv"
    csv_p.write_text("First Name,Last Name,Title\nSatoshi,Fumi,Deep Horizon\n", encoding="utf-8")

    def dz_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{
            "id": 555, "title": "Deep Horizon", "duration": 300, "rank": 50, "readable": True,
            "preview": "https://cdn.test/555.mp3", "link": "https://dz.test/555",
            "artist": {"name": "Satoshi Fumi"}, "album": {"title": "Single"},
        }]})

    res = harvest_list(cfg, csv_p, download=False, transport=httpx.MockTransport(dz_handler))
    assert res["entries"] == 1 and res["resolved"] == 1
    con = connect(cfg.path("paths.db"))
    row = con.execute("SELECT artist, title, query FROM candidates").fetchone()
    con.close()
    assert row["artist"] == "Satoshi Fumi" and row["query"] == "list:rym_chart"


# ---------------------------------------------------------------- 6. slskd fetch + FFT transcode reject + retry


def test_slskd_fetch_rejects_fake_transcode_and_stages_verified_flac(world, tmp_path):
    from eigenrhythm.fetch import fetch_picks
    from eigenrhythm.harvest.slskd_client import SlskdClient

    cfg = world["cfg"]
    dl_dir = tmp_path / "slskd_dl"
    dl_dir.mkdir()
    fake_flac = dl_dir / "bad_peer_track.flac"
    good_flac = dl_dir / "good_peer_track.flac"
    _make_transcoded_flac(fake_flac, seconds=6.0, sr=44100, cutoff_hz=15500.0)
    _make_full_band_wav(good_flac.with_suffix(".wav"), seconds=6.0, sr=44100)
    y_good, sr_good = sf.read(str(good_flac.with_suffix(".wav")), dtype="float32")
    sf.write(str(good_flac), y_good, sr_good, format="FLAC")

    enqueued: list[tuple[str, str]] = []

    def slskd_handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        if p.endswith("/application"):
            return httpx.Response(200, json={"version": "0.22"})
        if p.endswith("/searches") and request.method == "POST":
            return httpx.Response(200, json={"id": "s1"})
        if "/searches/" in p and p.endswith("/responses"):
            return httpx.Response(200, json=[
                {"username": "transcoder_peer", "hasFreeUploadSlot": True, "uploadSpeed": 900000, "queueLength": 0,
                 "files": [{"filename": f"music\\{fake_flac.name}", "size": fake_flac.stat().st_size, "extension": "flac"}]},
                {"username": "clean_peer", "hasFreeUploadSlot": True, "uploadSpeed": 500000, "queueLength": 0,
                 "files": [{"filename": f"music\\{good_flac.name}", "size": good_flac.stat().st_size, "extension": "flac"}]},
            ])
        if "/searches/" in p and request.method == "GET":
            return httpx.Response(200, json={"isComplete": True})
        if "/searches/" in p and request.method == "DELETE":
            return httpx.Response(204)
        if "/transfers/downloads/" in p and request.method == "POST":
            user = p.rsplit("/", 1)[-1]
            body = json.loads(request.content.decode())
            enqueued.append((user, body[0]["filename"]))
            return httpx.Response(201, json={})
        if p.endswith("/transfers/downloads") and request.method == "GET":
            return httpx.Response(200, json=[
                {"username": "transcoder_peer", "directories": [{"files": [
                    {"filename": f"music\\{fake_flac.name}", "state": "Completed, Succeeded", "localPath": str(fake_flac)}
                ]}]},
                {"username": "clean_peer", "directories": [{"files": [
                    {"filename": f"music\\{good_flac.name}", "state": "Completed, Succeeded", "localPath": str(good_flac)}
                ]}]},
            ])
        return httpx.Response(404)

    client = SlskdClient("http://slskd.local", api_key="k", transport=httpx.MockTransport(slskd_handler))
    res = fetch_picks(cfg, limit=1, bucket="deep_cut", client=client, download_dir=dl_dir, wait_s=0.1, poll_s=0.0)

    assert res["ok"] is True
    assert len(res["rejected"]) == 1
    assert res["rejected"][0]["peer"] == "transcoder_peer"
    assert not fake_flac.exists()  # fake transcode deleted!
    assert len(res["fetched"]) == 1
    assert res["fetched"][0]["peer"] == "clean_peer"
    assert res["fetched"][0]["verdict"] == "ok"
    assert Path(res["fetched"][0]["path"]).exists()
    assert Path(res["manifest"]).exists()


# ---------------------------------------------------------------- 7. Poweramp HTTP sync + bearer auth + pruning


def test_poweramp_http_sync_and_pruning(world, tmp_path):
    from eigenrhythm.server.app import Engine, create_app
    from eigenrhythm.sync_client import sync_picks

    raw = dict(world["cfg"].raw)
    tok = tmp_path / "tok"
    tok.write_text("sync-secret\n")
    raw["server"] = {**raw.get("server", {}), "token_file": str(tok)}
    cfg = config_from_dict(raw, world["root"])
    app = create_app(cfg, Engine(cfg, text_encoder=lambda t: np.ones((len(t), 16), np.float32)))

    dest = tmp_path / "phone_picks"
    (dest / "tracks").mkdir(parents=True)
    stale = dest / "tracks" / "old_heard_track.flac"
    stale.write_bytes(b"old")

    tc = TestClient(app)
    transport = httpx.MockTransport(lambda req: tc.request(req.method, str(req.url), headers=dict(req.headers)))
    res = sync_picks("http://testserver", dest, feeds="deep-cuts", token="sync-secret", transport=transport)
    assert res["downloaded"] > 0
    assert res["pruned"] == 1
    assert not stale.exists()
    m3u = Path(res["playlist"]).read_text()
    assert m3u.startswith("#EXTM3U") and "tracks/" in m3u


# ---------------------------------------------------------------- 8. OpenSubsonic endpoints + scrobble


def test_opensubsonic_endpoints_and_scrobble(world, tmp_path):
    from eigenrhythm.server.app import Engine, create_app

    raw = dict(world["cfg"].raw)
    tok = tmp_path / "tok_sub"
    tok.write_text("subpass\n")
    raw["server"] = {**raw.get("server", {}), "token_file": str(tok)}
    cfg = config_from_dict(raw, world["root"])
    c = TestClient(create_app(cfg, Engine(cfg, text_encoder=lambda t: np.ones((len(t), 16), np.float32))))

    salt = "abc123"
    t_hash = hashlib.md5(f"subpass{salt}".encode()).hexdigest()
    auth = {"u": "user", "t": t_hash, "s": salt, "v": "1.16.1", "c": "symfonium", "f": "json"}

    # rejected without auth
    bad = c.get("/rest/ping", params={"f": "json"}).json()["subsonic-response"]
    assert bad["status"] == "failed" and bad["error"]["code"] == 40

    # ping (JSON + XML)
    ok = c.get("/rest/ping.view", params=auth).json()["subsonic-response"]
    assert ok["status"] == "ok" and ok["openSubsonic"] is True
    xml_ping = c.get("/rest/ping", params={**auth, "f": "xml"})
    assert xml_ping.status_code == 200 and "<subsonic-response" in xml_ping.text

    # playlists + playlist detail
    pls = c.get("/rest/getPlaylists", params=auth).json()["subsonic-response"]["playlists"]["playlist"]
    assert any(p["id"] == "daily" for p in pls)
    pl = c.get("/rest/getPlaylist", params={**auth, "id": "deep-cuts"}).json()["subsonic-response"]["playlist"]
    assert pl["entry"]
    song_id = pl["entry"][0]["id"]

    # stream
    st = c.get("/rest/stream", params={**auth, "id": song_id})
    assert st.status_code == 200 and len(st.content) > 1000

    # scrobble feeds back into bandit
    sc = c.get("/rest/scrobble", params={**auth, "id": song_id, "submission": "true"}).json()["subsonic-response"]
    assert sc["status"] == "ok"
    con = connect(cfg.path("paths.db"))
    fb_row = con.execute("SELECT action, crate FROM feedback WHERE crate='opensubsonic' ORDER BY id DESC LIMIT 1").fetchone()
    con.close()
    assert fb_row["action"] == "completed"

    # randomSongs + search3
    rnd = c.get("/rest/getRandomSongs", params={**auth, "size": 4}).json()["subsonic-response"]["randomSongs"]["song"]
    assert len(rnd) == 4
    srch = c.get("/rest/search3", params={**auth, "query": "Song"}).json()["subsonic-response"]["searchResult3"]["song"]
    assert len(srch) > 0
