"""Phase 5.5 unit tests: stratified seeding, ListenBrainz 2-hop CF, MusicBrainz url-rels / underground
yt-dlp enumeration (with clean CAPTCHA/403 skip), and incremental v2 embedding merge + verification."""

from __future__ import annotations

import json
import subprocess
from collections import Counter

import httpx
import numpy as np

from eigenrhythm.audio.colab_v2 import assemble_v2_store, verify_v2_store
from eigenrhythm.audio.encoders_v2 import DYNAMICS_DIM
from eigenrhythm.config import config_from_dict
from eigenrhythm.db import connect
from eigenrhythm.harvest.graph import (
    MusicBrainzClient,
    _select_stratified_ids,
    stratified_user_artists,
)
from eigenrhythm.harvest.listenbrainz_cf import harvest_listenbrainz_cf
from eigenrhythm.harvest.underground import (
    enumerate_ytdlp_page,
    insert_candidates_dedup,
)


def test_stratified_user_artists_balances_embedding_clusters(tmp_path):
    """A single dominant high-playcount cluster must not monopolize stratified seeds."""
    cfg = config_from_dict(
        {"paths": {"db": str(tmp_path / "lib.db"), "embeddings_dir": str(tmp_path / "emb")}},
        tmp_path,
    )
    con = connect(cfg.path("paths.db"))
    emb_dir = cfg.path("paths.embeddings_dir")
    emb_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    # 4 orthogonal taste clusters, 6 artists each; cluster 0 has 100x playcounts
    bases_om = np.eye(4, 16, dtype=np.float32)
    bases_mu = np.eye(4, 8, dtype=np.float32)
    keys, om_rows, mu_rows = [], [], []
    tid = 1
    for c in range(4):
        for j in range(6):
            artist = f"Cluster{c}Artist{j}"
            con.execute(
                "INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (tid, f"/m/{tid}.flac", f"{tid}.flac", "f", artist, f"Song {tid}", artist.lower(), f"song {tid}"),
            )
            plays = (500 - j * 20) if c == 0 else (5 - j % 3)
            con.execute("INSERT INTO track_stats (track_id, play_count) VALUES (?, ?)", (tid, plays))
            keys.append(f"track:{tid}")
            om = np.tile(bases_om[c] + 0.02 * rng.standard_normal(16).astype(np.float32), (3, 3, 1))
            mu = np.tile(bases_mu[c] + 0.02 * rng.standard_normal(8).astype(np.float32), (3, 1))
            om_rows.append(om)
            mu_rows.append(mu)
            tid += 1
    con.commit()
    np.savez(emb_dir / "library.npz", keys=np.array(keys), omar=np.stack(om_rows), mulan=np.stack(mu_rows))

    seeds = stratified_user_artists(con, emb_dir=emb_dir, limit=12, n_clusters=4)
    con.close()
    assert len(seeds) == 12
    # Every cluster (0..3) should be equally represented (3 each) despite 100x playcount skew!
    origin_counts = Counter(name[7] for name, _, _ in seeds)
    assert len(origin_counts) == 4
    assert all(cnt == 3 for cnt in origin_counts.values()), f"unbalanced clusters: {origin_counts}"


def test_stratified_user_artists_fallback_tiers_without_embeddings(tmp_path):
    """Without embeddings, stratified_user_artists mixes head, mid, and long-tail playcount tiers."""
    con = connect(tmp_path / "lib.db")
    for i in range(15):
        con.execute(
            "INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (i + 1, f"/m/{i}.flac", f"{i}.flac", "f", f"Art{i:02d}", f"T{i}", f"art{i:02d}", f"t{i}"),
        )
        con.execute("INSERT INTO track_stats (track_id, play_count) VALUES (?, ?)", (i + 1, (15 - i) * 10))
    con.commit()

    seeds = stratified_user_artists(con, emb_dir=None, limit=9)
    con.close()
    assert len(seeds) == 9
    facets = Counter(cid for _, _, cid in seeds)
    assert set(facets.keys()) == {0, 1, 2}
    assert all(v == 3 for v in facets.values())


def test_select_stratified_ids_enforces_parent_cap():
    score_map = Counter({i: 100 - i for i in range(1, 21)})
    # IDs 1..15 all come from the same dominant parent in cluster 0; 16..20 from cluster 1
    meta_map = {}
    for i in range(1, 16):
        meta_map[i] = (f"Peer{i}", "DominantParent", 1000, 0)
    for i in range(16, 21):
        meta_map[i] = (f"Other{i}", f"OtherParent{i}", 1000, 1)

    picked = _select_stratified_ids(score_map, meta_map, max_total=10, max_per_parent=3)
    parent_counts = Counter(meta_map[aid][1] for aid in picked)
    assert parent_counts["DominantParent"] <= 3
    assert sum(1 for aid in picked if meta_map[aid][3] == 1) == 5


def test_listenbrainz_cf_two_hop_edges(tmp_path):
    cfg = config_from_dict({"paths": {"db": str(tmp_path / "lib.db")}}, tmp_path)
    con = connect(cfg.path("paths.db"))
    mb1 = "11111111-1111-1111-1111-111111111111"
    mb2 = "22222222-2222-2222-2222-222222222222"
    mb3 = "33333333-3333-3333-3333-333333333333"
    con.execute(
        "INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
        "VALUES (1, '/m/1.flac', '1.flac', 'f', 'SeedAct', 'Song1', 'seedact', 'song1')"
    )
    con.execute(
        "INSERT INTO quodlibet_tracks (track_id, play_count, skip_count, mb_artist_id) VALUES (1, 10, 0, ?)",
        (mb1,),
    )
    con.commit()
    con.close()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/similar-artists/json"):
            body = json.loads(req.content.decode())
            out = []
            for item in body:
                m = item["artist_mbids"][0]
                if m == mb1:
                    out.append({"reference_mbid": mb1, "artist_mbid": mb2, "name": "Hop1Act", "score": 500})
                elif m == mb2:
                    out.append({"reference_mbid": mb2, "artist_mbid": mb3, "name": "Hop2Act", "score": 300})
            return httpx.Response(200, json=out)
        return httpx.Response(200, json=[])

    st = harvest_listenbrainz_cf(
        cfg,
        transport=httpx.MockTransport(handler),
        include_two_hop=True,
        two_hop_seeds=10,
        add_candidates=False,
    )
    assert st["artist_edges_added"] == 1
    assert st["two_hop_edges_added"] == 1
    con = connect(cfg.path("paths.db"))
    edges = {
        (r["src_artist"], r["target"], r["source"])
        for r in con.execute("SELECT src_artist, target, source FROM graph_edges")
    }
    con.close()
    assert ("seedact", "hop1act", "lb_cf") in edges
    assert ("hop1act", "hop2act", "lb_cf_2hop") in edges


def test_mb_url_rels_and_underground_clean_gate_skip(tmp_path):
    urls = MusicBrainzClient.extract_streaming_urls([
        {"url": {"resource": "https://indiecircle.bandcamp.com/"}},
        {"url": {"resource": "https://indiecircle.bandcamp.com/merch"}},
        {"url": {"resource": "https://soundcloud.com/undergroundact"}},
        {"url": {"resource": "https://soundcloud.com/undergroundact/likes"}},
        {"url": {"resource": "https://twitter.com/ignored"}},
    ])
    assert urls["bandcamp"] == ["https://indiecircle.bandcamp.com/"]
    assert urls["soundcloud"] == ["https://soundcloud.com/undergroundact"]

    def fake_gated_runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: HTTP Error 403: Forbidden (Cloudflare)")

    entries, reason = enumerate_ytdlp_page("https://gated.bandcamp.com", runner=fake_gated_runner)
    assert entries == []
    assert reason == "gated"

    def fake_ok_runner(cmd, **kw):
        payload = {
            "uploader": "IndieLabel",
            "title": "Comp Vol 1",
            "entries": [
                {"webpage_url": "https://indie.bandcamp.com/track/a", "title": "ArtistA - Cut One", "duration": 210},
                {"webpage_url": "https://indie.bandcamp.com/track/b", "title": "Short", "duration": 10},
            ],
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    entries, reason = enumerate_ytdlp_page("https://indie.bandcamp.com", runner=fake_ok_runner)
    assert reason is None
    assert len(entries) == 1
    assert entries[0]["artist"] == "ArtistA"
    assert entries[0]["title"] == "Cut One"

    # Verify dedup + global_max_per_artist cap
    con = connect(tmp_path / "lib.db")
    items = [
        {"source": "ytdlp:bandcamp", "source_id": f"bc:{i}", "bucket": "outside", "query": "mb-label:x",
         "artist": "SameArtist", "title": f"Track {i}"}
        for i in range(6)
    ]
    res = insert_candidates_dedup(con, items, global_max_per_artist=4)
    con.close()
    assert res["inserted"] == 4
    assert res["skipped_cap"] == 2


def test_incremental_v2_merge_preserves_existing_and_verifies(tmp_path):
    """Existing v2 rows must remain intact byte-for-byte when merging new checkpoint items."""
    cfg = config_from_dict(
        {
            "paths": {
                "data_dir": str(tmp_path),
                "db": str(tmp_path / "lib.db"),
                "embeddings_dir": str(tmp_path / "embeddings"),
            }
        },
        tmp_path,
    )
    con = connect(cfg.path("paths.db"))
    # 2 existing items (track:1, candidate:10) + 1 newly added item (candidate:11)
    for itype, iid in (("track", 1), ("candidate", 10), ("candidate", 11)):
        for k in range(3):
            con.execute(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?)",
                (itype, iid, k, float(k * 15), "early", f"/tmp/{itype}_{iid}_{k}.opus", 0.5),
            )
    con.commit()
    con.close()

    emb_dir = cfg.path("paths.embeddings_dir")
    v2_dir = tmp_path / "embeddings_v2"
    ckpt_dir = v2_dir / "ckpt"
    emb_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)

    rng = np.random.default_rng(123)
    # Initial assembled v2 store with 2 items
    old_keys = ["track:1", "candidate:10"]
    old_temp = rng.standard_normal((2, 3, 6, 3, 1024)).astype(np.float16)
    old_stems = rng.standard_normal((2, 3, 4, 3, 1024)).astype(np.float16)
    old_act = np.ones((2, 3, 4), dtype=bool)
    old_dyn = rng.standard_normal((2, 3, DYNAMICS_DIM)).astype(np.float16)
    np.save(v2_dir / "omar_temporal.npy", old_temp)
    np.save(v2_dir / "omar_stems.npy", old_stems)
    np.save(v2_dir / "stem_active.npy", old_act)
    np.save(v2_dir / "dynamics.npy", old_dyn)
    (v2_dir / "keys.json").write_text(json.dumps(old_keys))

    # Legacy npz for the 2 existing items
    np.savez(
        emb_dir / "library.npz",
        keys=np.array(["track:1"]),
        omar=rng.standard_normal((1, 3, 3, 1024)).astype(np.float16),
        mulan=rng.standard_normal((1, 3, 512)).astype(np.float16),
    )
    np.savez(
        emb_dir / "candidates.npz",
        keys=np.array(["candidate:10"]),
        omar=rng.standard_normal((1, 3, 3, 1024)).astype(np.float16),
        mulan=rng.standard_normal((1, 3, 512)).astype(np.float16),
    )

    # New checkpoint for ONLY candidate:11
    new_temp = rng.standard_normal((1, 3, 6, 3, 1024)).astype(np.float16)
    np.savez(
        ckpt_dir / "r1_ckpt_v2_full_new_0000.npz",
        keys=np.array(["candidate:11"]),
        omar=rng.standard_normal((1, 3, 3, 1024)).astype(np.float16),
        omar_temporal=new_temp,
        omar_stems=rng.standard_normal((1, 3, 4, 3, 1024)).astype(np.float16),
        stem_active=np.ones((1, 3, 4), dtype=bool),
        dynamics=rng.standard_normal((1, 3, DYNAMICS_DIM)).astype(np.float16),
        mulan=rng.standard_normal((1, 3, 512)).astype(np.float16),
    )

    full_manifest = {
        "library": [{"key": "track:1", "chunks": ["a", "b", "c"]}],
        "candidates": [
            {"key": "candidate:10", "chunks": ["a", "b", "c"]},
            {"key": "candidate:11", "chunks": ["a", "b", "c"]},
        ],
    }
    res = assemble_v2_store(full_manifest, emb_dir, v2_dir, ckpt_dir, {"omar": "x", "mulan": "y"})
    assert res["v2_items"] == 3
    assert res["legacy_counts"] == {"library": 1, "candidates": 2}

    ver = verify_v2_store(cfg, expected_prev_keys=set(old_keys))
    assert ver["ok"] is True
    assert ver["n_items"] == 3
    assert ver["prev_keys_intact"] == 2

    merged_temp = np.load(v2_dir / "omar_temporal.npy", mmap_mode="r")
    assert np.array_equal(merged_temp[0], old_temp[0])
    assert np.array_equal(merged_temp[1], old_temp[1])
    assert np.array_equal(merged_temp[2], new_temp[0])
