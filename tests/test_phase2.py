"""Phase 2 tests: colab named-session safety, Quod Libet & lastfmstats CSV import,
implicit events, multi-aspect section floor, residual anchor, genre-agnostic graph
harvester, and slskd peer-neighbor discovery."""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from music_discovery.audio.colab_bulk import stop_named_colab_session
from music_discovery.config import config_from_dict
from music_discovery.db import connect
from music_discovery.harvest.graph import (
    MusicBrainzClient,
    extract_niche_tags,
    harvest_graph,
    seed_labels_from_db,
)
from music_discovery.harvest.previews import HeardIndex, Http
from music_discovery.harvest.slskd_client import SlskdClient
from music_discovery.harvest.slskd_neighbors import (
    discover_peer_neighbors,
    harvest_slskd_neighbors,
    parse_shared_path,
    sample_peer_tracks,
)
from music_discovery.ingest.lastfm import import_csv, read_csv
from music_discovery.ingest.quodlibet import import_quodlibet
from music_discovery.model.data import EmbeddingStore, build_universe, make_labels
from music_discovery.model.perceiver import TasteMember
from music_discovery.model.train import VARIANTS, Feats, load_ensemble, save_ensemble, train_ensemble
from music_discovery.server.app import Engine, create_app


# ---------------------------------------------------------------- 1. colab safety


def test_colab_stop_only_stops_named_session_never_all_or_foreign(tmp_path):
    cfg = config_from_dict({"paths": {"data_dir": str(tmp_path)}}, tmp_path)
    calls: list[tuple[str, ...]] = []

    def fake_colab(_cfg, *args, **_kw):
        calls.append(args)
        if args[0] == "sessions":
            # foreign [?] session AND another user's named session still active
            return "[?] gpu-l4-s-ase1b1-sdcm80oaz945 (L4)\nfriend-notebook (A100)\n"
        if args[0] == "usage":
            return "balance: 2480.00\nActive assignments: 2\n"
        return "stopped mdisc-p2\n"

    with patch("music_discovery.audio.colab_bulk._colab", side_effect=fake_colab):
        sess_out, bal, active = stop_named_colab_session(cfg, "mdisc-p2")

    assert ("stop", "-s", "mdisc-p2") in calls
    # NEVER call --all and NEVER stop foreign [?] or friend sessions
    for c in calls:
        assert "--all" not in c
        assert "gpu-l4-s-ase1b1-sdcm80oaz945" not in c
        assert "friend-notebook" not in c
    assert bal == 2480.0 and active == 2
    assert "friend-notebook" in sess_out

    with pytest.raises(ValueError):
        stop_named_colab_session(cfg, "")
    with pytest.raises(ValueError):
        stop_named_colab_session(cfg, "--all")


# ---------------------------------------------------------------- 2. lastfmstats CSV + dedup


def test_lastfmstats_semicolon_bom_csv_and_comma_csv(tmp_path):
    p_semi = tmp_path / "lfm_stats.csv"
    p_semi.write_text(
        "\ufeffArtist;Album;AlbumId;Track;Date#alice\r\n"
        "Laur;MEGATON KICK 6;8cace1fa-d1fc-4ac2-9c69-7f353e88033c;Total Destruction;1749640464000\r\n"
        "Dustvoxx;MEGATON KICK 6;8cace1fa-d1fc-4ac2-9c69-7f353e88033c;Push The Reactor;1749640561000\r\n",
        encoding="utf-8",
    )
    rows = list(read_csv(p_semi))
    assert len(rows) == 2
    assert rows[0]["artist"] == "Laur"
    assert rows[0]["title"] == "Total Destruction"
    assert rows[0]["ts"] == 1749640464
    assert rows[0]["album_mbid"] == "8cace1fa-d1fc-4ac2-9c69-7f353e88033c"

    p_comma = tmp_path / "lfm_comma.csv"
    p_comma.write_text(
        "artist,album,track,uts\n"
        "USAO,XTREME,Boss Rush,1700000100\n",
        encoding="utf-8",
    )
    rows2 = list(read_csv(p_comma))
    assert len(rows2) == 1 and rows2[0]["ts"] == 1700000100

    cfg = config_from_dict({"paths": {"db": str(tmp_path / "lib.db")}}, tmp_path)
    res = import_csv(cfg, p_semi)
    assert res["added"] == 2
    con = connect(cfg.path("paths.db"))
    mb = con.execute("SELECT album_mbid FROM lastfm_scrobbles WHERE artist='Laur'").fetchone()[0]
    assert mb == "8cace1fa-d1fc-4ac2-9c69-7f353e88033c"
    heard = HeardIndex(con)
    assert heard.heard("Laur", "Total Destruction")
    assert not heard.heard("Laur", "Never Heard Track")
    # cross-script romanized duplicate check (same artist)
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                "VALUES (99, '/m/99.flac', '99.flac', 'f', 'Massive New Krew', '超MANJIラッシュ', 'massive new krew', '超manjiラッシュ')")
    con.commit()
    heard2 = HeardIndex(con)
    assert heard2.heard("Massive New Krew", "Super Manji Rush")
    assert not heard2.heard("Massive New Krew", "Completely Different Track")
    con.close()


# ---------------------------------------------------------------- 3. Quod Libet import & zero leakage


def test_quodlibet_import_and_strict_cutoff(tmp_path):
    cfg = config_from_dict({"paths": {"db": str(tmp_path / "lib.db"), "music_dir": str(tmp_path)}}, tmp_path)
    con = connect(cfg.path("paths.db"))
    t1 = str(tmp_path / "a1.flac")
    t2 = str(tmp_path / "a2.flac")
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) VALUES (1,?,?,?,?,?,?,?)",
                (t1, "a1.flac", "f1", "ArtistA", "Track Before", "artista", "track before"))
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) VALUES (2,?,?,?,?,?,?,?)",
                (t2, "a2.flac", "f1", "ArtistB", "Track After", "artistb", "track after"))
    con.commit()
    con.close()

    ql_file = tmp_path / "songs"
    songs = [
        {
            b"~filename": t1.encode("utf-8"),
            b"~#playcount": 1,
            b"~#skipcount": 8,
            b"~#lastplayed": 1_700_000_000,
            b"~#laststarted": 1_700_000_100,
            b"~#rating": 80.0,
            b"label": "Underground Circle",
            b"musicbrainz_artistid": "11111111-1111-1111-1111-111111111111",
            b"musicbrainz_albumid": "22222222-2222-2222-2222-222222222222",
        },
        {
            b"~filename": t2.encode("utf-8"),
            b"~#playcount": 20,
            b"~#skipcount": 0,
            b"~#lastplayed": 1_800_000_000,  # AFTER cutoff
            b"~#laststarted": 1_800_000_000,
            b"label": "Post Cutoff Label",
        },
    ]
    ql_file.write_bytes(pickle.dumps(songs))
    res = import_quodlibet(cfg, ql_file)
    assert res["matched_tracks"] == 2 and res["with_skips"] == 1 and res["with_label"] == 2

    # verify strict cutoff exclusion: cutoff = 1_750_000_000 must exclude track:2 completely!
    store = EmbeddingStore(
        ["track:1", "track:2"],
        np.ones((2, 3, 3, 16), dtype=np.float16),
        np.ones((2, 3, 8), dtype=np.float16),
    )
    uni = build_universe(cfg, store)
    lab = make_labels(cfg, uni, cutoff=1_750_000_000, include_feedback=False)
    assert lab.ql_skips[0] == 8 and lab.skip_penalty[0] > 0.5
    assert lab.ql_plays[1] == 0 and lab.ql_skips[1] == 0 and lab.intensity[1] == 0.0
    # production cutoff includes track:2 and rating on track:1
    lab_prod = make_labels(cfg, uni, cutoff=1_900_000_000, include_feedback=True)
    assert lab_prod.ql_plays[1] == 20 and lab_prod.intensity[1] > 2.0


# ---------------------------------------------------------------- 4. Model: multi-aspect floor, residual anchor, implicit events


def test_multi_aspect_section_pooling_penalizes_single_bad_section():
    torch.manual_seed(0)
    m_multi = TasteMember(omar_dim=16, mulan_dim=8, dim=16, prototypes=4, n_artists=2, dropout=0.0, multi_aspect=True)
    m_att = TasteMember(omar_dim=16, mulan_dim=8, dim=16, prototypes=4, n_artists=2, dropout=0.0, multi_aspect=False)
    m_att.load_state_dict(m_multi.state_dict())
    m_multi.eval()
    m_att.eval()

    # craft a consistent good track vs a trap track (1 good section + 2 opposite bad sections)
    good_o = torch.randn(1, 1, 3, 16)
    good_m = torch.randn(1, 1, 8)
    # align prototype 0 with the fused good token so good_o scores high and -good_o scores low
    with torch.no_grad():
        tok = m_multi.fuse(good_o.repeat(1, 3, 1, 1), good_m.repeat(1, 3, 1))
        v_good = m_multi.v_proj(tok[:, 0])
        m_multi.protos.data[0] = v_good[0]
        m_att.protos.data[0] = v_good[0]
        m_multi.protos.data[1:] = v_good[0]
        m_att.protos.data[1:] = v_good[0]

    om_consistent = good_o.repeat(1, 3, 1, 1)
    mu_consistent = good_m.repeat(1, 3, 1)
    om_trap = torch.cat([good_o, -2.5 * good_o, -2.5 * good_o], dim=1)
    mu_trap = torch.cat([good_m, -2.5 * good_m, -2.5 * good_m], dim=1)

    with torch.no_grad():
        gap_multi = (m_multi(om_consistent, mu_consistent)["score"] - m_multi(om_trap, mu_trap)["score"]).item()
        gap_att = (m_att(om_consistent, mu_consistent)["score"] - m_att(om_trap, mu_trap)["score"]).item()
    # multi-aspect pooling (mean + worst-section floor) must penalize the bad-section trap strictly more
    assert gap_multi > gap_att + 0.3


def test_residual_anchor_save_load_roundtrip(world, tmp_path):
    cfg = world["cfg"]
    from music_discovery.model.data import load_store
    store = load_store(cfg.path("paths.embeddings_dir"))
    uni = build_universe(cfg, store)
    lab = make_labels(cfg, uni, int(time.time()) + 1)
    feats = Feats(store, lab.train_keys)
    ens = train_ensemble(cfg, feats, lab, VARIANTS["p2"], n=2, epochs=2)
    assert ens.use_anchor.item() == 1.0
    p = tmp_path / "ens.pt"
    save_ensemble(ens, p, {"v": "p2"})
    ens2, meta = load_ensemble(p)
    assert meta["v"] == "p2" and ens2.use_anchor.item() == 1.0
    s1 = ens.predict(feats.omar, feats.mulan)["members"]
    s2 = ens2.predict(feats.omar, feats.mulan)["members"]
    assert torch.allclose(s1, s2, atol=1e-5)


def test_implicit_player_events_api(world):
    cfg = world["cfg"]
    rng = np.random.default_rng(1)
    eng = Engine(cfg, text_encoder=lambda texts: rng.standard_normal((len(texts), 16)).astype(np.float32))
    c = TestClient(create_app(cfg, eng))
    # early skip (<15s) -> strong negative beta
    r = c.post("/api/events", json={"id": "c1", "event": "played", "listened_seconds": 10, "duration_seconds": 210})
    assert r.status_code == 200 and r.json()["action"] == "skipped" and r.json()["beta"] > 1.0
    # full completion (>75%) -> positive alpha
    r2 = c.post("/api/events", json={"id": "c2", "event": "played", "listened_seconds": 190, "duration_seconds": 210})
    assert r2.status_code == 200 and r2.json()["action"] == "completed" and r2.json()["alpha"] > 0.5


# ---------------------------------------------------------------- 5. Genre-agnostic graph harvester + slskd neighbors


def test_genre_agnostic_graph_harvester_mocked(tmp_path):
    cfg = config_from_dict({
        "paths": {"db": str(tmp_path / "lib.db")},
        "harvest": {
            "deezer_base": "https://dz.test",
            "itunes_base": "https://it.test",
            "musicbrainz_base": "https://mb.test/ws/2",
            "user_agent": "mdisc-test/0.1",
            "deep_cut_artists": 2,
            "deep_cuts_per_artist": 2,
            "mb_max_labels": 4,
            "mb_max_compilations": 4,
            "mb_max_label_releases": 500,
            "hop_seed_artists": 2,
            "max_hop1_artists": 4,
            "max_hop2_artists": 4,
            "niche_tag_count": 2,
            "outside_per_tag": 4,
            "graph_per_artist": 2,
        },
    }, tmp_path)
    con = connect(cfg.path("paths.db"))
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                "VALUES (1, '/m/1.flac', '1.flac', 'f', 'SeedArtist', 'Known Song', 'seedartist', 'known song')")
    con.execute("INSERT INTO track_stats (track_id, play_count) VALUES (1, 15)")
    con.execute(
        "INSERT INTO quodlibet_tracks (track_id, play_count, skip_count, label, mb_artist_id, mb_album_id, genre) "
        "VALUES (1, 10, 0, 'Indie Imprint\nUniversal Music', '11111111-1111-1111-1111-111111111111', "
        "'22222222-2222-2222-2222-222222222222', 'electronic;micro-scene')"
    )
    con.execute("INSERT INTO lastfm_scrobbles (ts, artist, album, title, norm_artist, norm_title) "
                "VALUES (1700000000, 'LabelPeer', 'A', 'Already Scrobbled', 'labelpeer', 'already scrobbled')")
    con.commit()

    # verify megacorp label filtered from DB seeds
    labels = [n for n, _ in seed_labels_from_db(con)]
    assert "Indie Imprint" in labels and "Universal Music" not in labels
    con.close()

    def mb_handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p.endswith("/release/22222222-2222-2222-2222-222222222222"):
            return httpx.Response(200, json={
                "title": "Underground Comp Vol 1",
                "label-info": [{"label": {"name": "Indie Imprint", "id": "lbl-1"}}],
                "media": [{"tracks": [
                    {"title": "Known Song", "artist-credit": [{"name": "SeedArtist"}]},
                    {"title": "Comp Cut 1", "artist-credit": [{"name": "CompPeer1"}]},
                    {"title": "Comp Cut 2", "artist-credit": [{"name": "CompPeer2"}]},
                    {"title": "Comp Cut 3", "artist-credit": [{"name": "CompPeer3"}]},
                ]}],
            })
        if p.endswith("/label"):
            return httpx.Response(200, json={"labels": [{"id": "lbl-1", "name": "Indie Imprint"}]})
        if p.endswith("/release"):
            return httpx.Response(200, json={
                "release-count": 42,
                "releases": [{"artist-credit": [{"name": "LabelPeer"}]}],
            })
        if p.endswith("/artist/11111111-1111-1111-1111-111111111111"):
            return httpx.Response(200, json={"tags": [{"name": "electronic", "count": 50}, {"name": "acid-break", "count": 12}]})
        if p.endswith("/artist"):
            return httpx.Response(200, json={"artists": [{"name": "TagUnderground"}]})
        return httpx.Response(200, json={})

    def dz_handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        q = req.url.params.get("q", "")
        if p == "/search/artist":
            aid = {"SeedArtist": 10, "Hop1Peer": 20, "Hop2Outside": 30, "CompPeer1": 40, "TagUnderground": 50}.get(q)
            return httpx.Response(200, json={"data": [{"id": aid, "name": q}] if aid else []})
        if p == "/artist/10/related":
            return httpx.Response(200, json={"data": [
                {"id": 20, "name": "Hop1Peer", "nb_fan": 5000},
                {"id": 99, "name": "MegaMainstream", "nb_fan": 9_000_000},  # filtered by max_fans
            ]})
        if p == "/artist/20/related":
            return httpx.Response(200, json={"data": [{"id": 30, "name": "Hop2Outside", "nb_fan": 2000}]})
        if p == "/artist/20/top":
            return httpx.Response(200, json={"data": [
                {"id": 201, "title": "Hop1 Cut", "artist": {"name": "Hop1Peer"}, "album": {"title": "H1"},
                 "duration": 200, "link": "https://dz/201", "preview": "https://dz/p201.mp3", "rank": 100}
            ]})
        if p == "/artist/30/top":
            return httpx.Response(200, json={"data": [
                {"id": 301, "title": "Hop2 Outside Cut", "artist": {"name": "Hop2Outside"}, "album": {"title": "H2"},
                 "duration": 200, "link": "https://dz/301", "preview": "https://dz/p301.mp3", "rank": 50}
            ]})
        if p == "/artist/40/top":
            return httpx.Response(200, json={"data": [
                {"id": 401, "title": "Comp Cut 1", "artist": {"name": "CompPeer1"}, "album": {"title": "Comp"},
                 "duration": 200, "link": "https://dz/401", "preview": "https://dz/p401.mp3", "rank": 10}
            ]})
        if p == "/artist/50/top":
            return httpx.Response(200, json={"data": [
                {"id": 501, "title": "Niche Tag Track", "artist": {"name": "TagUnderground"}, "album": {"title": "NT"},
                 "duration": 200, "link": "https://dz/501", "preview": "https://dz/p501.mp3", "rank": 20}
            ]})
        if p == "/artist/10/top":
            return httpx.Response(200, json={"data": [
                {"id": 101, "title": "Known Song", "artist": {"name": "SeedArtist"}, "album": {"title": "S"},
                 "duration": 200, "link": "https://dz/101", "preview": "https://dz/p101.mp3", "rank": 10},
                {"id": 102, "title": "Rare B-Side", "artist": {"name": "SeedArtist"}, "album": {"title": "S"},
                 "duration": 200, "link": "https://dz/102", "preview": "https://dz/p102.mp3", "rank": 5},
            ]})
        if p == "/search":
            # iTunes fallback for LabelPeer (also verifies Last.fm scrobble dedup!)
            term = req.url.params.get("term", "")
            if term == "LabelPeer":
                return httpx.Response(200, json={"results": [
                    {"trackId": 901, "artistName": "LabelPeer", "trackName": "Already Scrobbled",
                     "collectionName": "A", "previewUrl": "https://it/901.m4a"},
                    {"trackId": 902, "artistName": "LabelPeer", "trackName": "Obscure Vinyl Cut",
                     "collectionName": "A", "previewUrl": "https://it/902.m4a"},
                ]})
            return httpx.Response(200, json={"results": []})
        return httpx.Response(200, json={"data": []})

    mb = MusicBrainzClient("mdisc-test/0.1", base_url="https://mb.test/ws/2", min_interval=0.0,
                           transport=httpx.MockTransport(mb_handler))
    http = Http("mdisc-test/0.1", min_interval=0.0, transport=httpx.MockTransport(dz_handler))
    cands, stats = harvest_graph(cfg, http=http, mb=mb)
    titles = {c["title"] for c in cands}
    artists = {c["artist"] for c in cands}
    buckets = {c["title"]: c["bucket"] for c in cands}

    # heard tracks (local + Last.fm) and mainstream headliners strictly excluded
    assert "Known Song" not in titles
    assert "Already Scrobbled" not in titles
    assert "MegaMainstream" not in artists
    # graph sources all contributed cleanly
    assert "Comp Cut 1" in titles and buckets["Comp Cut 1"] == "deep_cut"
    assert "Hop1 Cut" in titles and buckets["Hop1 Cut"] == "deep_cut"
    assert "Hop2 Outside Cut" in titles and buckets["Hop2 Outside Cut"] == "outside"
    assert "Niche Tag Track" in titles and buckets["Niche Tag Track"] == "outside"
    assert "Rare B-Side" in titles and buckets["Rare B-Side"] == "deep_cut"
    assert "acid-break" in stats["niche_tags"]["niche_tags"]


def test_slskd_peer_neighbor_harvester_mocked(tmp_path):
    cfg = config_from_dict({
        "paths": {"db": str(tmp_path / "lib.db")},
        "slskd": {"url": "http://slskd.test"},
        "harvest": {"slskd_min_shared": 2, "slskd_wait_seconds": 0.05},
    }, tmp_path)
    con = connect(cfg.path("paths.db"))
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                "VALUES (1, '/m/1.flac', '1.flac', 'f', 'SeedA', 'Obscure1', 'seeda', 'obscure1')")
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                "VALUES (2, '/m/2.flac', '2.flac', 'f', 'SeedB', 'Obscure2', 'seedb', 'obscure2')")
    con.execute("INSERT INTO track_stats (track_id, play_count) VALUES (1, 10), (2, 8)")
    con.commit()
    con.close()

    assert parse_shared_path("@@music/CircleX/EP1", "01 ArtistZ - Deep Track.flac") == ("ArtistZ", "Deep Track", "EP1")

    def slskd_handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/api/v0/application":
            return httpx.Response(200, json={"version": "0.22"})
        if req.method == "POST" and p == "/api/v0/searches":
            return httpx.Response(200, json={"id": "s1"})
        if p.endswith("/responses"):
            return httpx.Response(200, json=[
                {"username": "crate_digger_99", "hasFreeUploadSlot": True, "uploadSpeed": 500, "queueLength": 0,
                 "files": [{"filename": "music\\SeedA - Obscure1.flac", "size": 20_000_000}]},
            ])
        if p.startswith("/api/v0/searches/") and req.method == "GET":
            return httpx.Response(200, json={"isComplete": True})
        if req.method == "DELETE":
            return httpx.Response(204)
        if p == "/api/v0/users/crate_digger_99/browse":
            return httpx.Response(200, json={"directories": [
                {"name": "@@music\\Underground\\Release1", "files": [
                    {"filename": "01 SeedA - Obscure1.flac"},  # already owned -> must filter!
                    {"filename": "02 NewUnderground - Hidden Gem.flac"},
                    {"filename": "03 SeedB - Unheard Remix.flac"},
                ]}
            ]})
        return httpx.Response(404)

    client = SlskdClient("http://slskd.test", transport=httpx.MockTransport(slskd_handler))
    cands = harvest_slskd_neighbors(cfg, client=client, resolve_previews=False)
    titles = {c["title"] for c in cands}
    assert "Obscure1" not in titles
    assert "Hidden Gem" in titles and "Unheard Remix" in titles
    by_t = {c["title"]: c for c in cands}
    assert by_t["Hidden Gem"]["bucket"] == "outside"
    assert by_t["Unheard Remix"]["bucket"] == "deep_cut"
    assert by_t["Hidden Gem"]["query"] == "slskd-peer:crate_digger_99"
