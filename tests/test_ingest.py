import math

import httpx
import numpy as np

from music_discovery.ingest import lastfm
from music_discovery.ingest.matching import (LibTrack, Matcher, active_clock, actr_activation, compute_actr,
                                             session_pairs, sessions)
from music_discovery.ingest.takeout import parse_date, parse_watch_history, split_title
from music_discovery.textnorm import norm_artist, norm_title, split_artists, version_tokens


def test_textnorm():
    assert norm_title("Sugar Rush [Monstercat EP Release]") == "sugar rush"
    assert norm_title("FREEDOM DiVE (feat. xi) (Official Video)") == "freedom dive"
    assert norm_artist("Yuta Imai - Topic") == "yuta imai"
    assert version_tokens("Blow my mind (tpz Overheat Remix)") == {"remix"}
    assert split_artists("USAO & Kobaryo feat. Camellia") == ["usao", "kobaryo", "camellia"]


def test_takeout_parse(tmp_path):
    html = ('<html><body><div class="mdl-grid">'
            '<div class="outer-cell mdl-cell"><div class="mdl-grid"><div class="header-cell"><p class="mdl-typography--title">'
            'YouTube Music<br></p></div><div class="content-cell mdl-typography--body-1">Watched '
            '<a href="https://music.youtube.com/watch?v=pgOsHz_NXPM">HAMMER &amp; CHAINS</a><br>'
            '<a href="https://www.youtube.com/channel/UC1">Yuta Imai - Topic</a><br>Dec 11, 2026, 6:23:51\u202fAM CET<br></div></div></div>'
            '<div class="outer-cell mdl-cell"><div class="mdl-grid"><div class="header-cell"><p class="mdl-typography--title">'
            'YouTube<br></p></div><div class="content-cell mdl-typography--body-1">Watched '
            '<a href="https://www.youtube.com/watch?v=abcdefghijk">some vlog</a><br>'
            '<a href="https://www.youtube.com/channel/UC2">someone</a><br>Jul 1, 2025, 10:00:00 PM CEST<br></div></div></div>'
            '<div class="outer-cell mdl-cell"><div class="mdl-grid"><div class="header-cell"><p class="mdl-typography--title">'
            'YouTube<br></p></div><div class="content-cell mdl-typography--body-1">Viewed '
            '<a href="https://www.youtube.com/post/x">a post</a><br>Jul 1, 2025, 10:00:00 PM CEST<br></div></div></div>'
            '</div></body></html>')
    p = tmp_path / "watch-history.html"
    p.write_text(html)
    rows = list(parse_watch_history(p))
    assert len(rows) == 2
    assert rows[0]["is_music"] == 1 and rows[0]["artist"] == "Yuta Imai" and rows[0]["title"] == "HAMMER & CHAINS"
    assert rows[0]["ts"] == parse_date("Dec 11, 2026, 6:23:51 AM CET") == 1796966631
    assert rows[1]["is_music"] == 0
    assert split_title("[Dubstep] - Droptek - Cosmic Ray [Monstercat Release]", "Monstercat") == \
        ("Droptek", "Cosmic Ray [Monstercat Release]")


def test_actr_math():
    # one play exactly 1 h ago with d = 0.5 -> ln(1) = 0
    assert math.isclose(actr_activation(np.array([0.0]), 1.0, 0.5), 0.0, abs_tol=1e-9)
    # more and more recent plays -> higher activation
    a1 = actr_activation(np.array([0.0]), 10.0, 0.5)
    a2 = actr_activation(np.array([0.0, 9.0]), 10.0, 0.5)
    assert a2 > a1
    assert actr_activation(np.array([5.0]), 1.0, 0.5) == float("-inf")
    # active clock caps a 100-day dropout at 12 h
    ts = np.array([0, 3600, 3600 + 100 * 86400])
    assert active_clock(ts, 12 * 3600)[-1] == 3600 + 12 * 3600
    act = compute_actr([(0, 1), (100, 1), (200, 2)], 10_000, 0.5)
    assert act[1] > act[2] - 1  # both finite
    assert set(act) == {1, 2}


def test_sessions_and_pairs():
    ts = [0, 600, 1200, 1200 + 31 * 60, 1200 + 32 * 60]
    assert sessions(ts, 1800) == [(0, 3), (3, 5)]
    plays = [(0, 1), (600, 2), (1200, None), (1300, 3), (9000, 4)]
    pairs = session_pairs(plays, 1800)
    assert pairs[(1, 2)] == 1.0 and pairs[(2, 3)] == 1.0 and (3, 4) not in pairs and (1, 4) not in pairs


def test_matcher():
    m = Matcher([LibTrack(1, ["usao"], "boss rush", "Boss Rush", "x"),
                 LibTrack(2, ["usao"], "boss rush", "Boss Rush (VIP)", "x"),
                 LibTrack(3, ["t pazolite"], "chrome vox", "Chrome VOX", "y")])
    assert m.match("USAO", "Boss Rush")[0] == 1
    assert m.match("USAO", "Boss Rush (VIP)", "Boss Rush (VIP)")[0] == 2
    assert m.match("t+pazolite", "Chrome Vox (Official)")[0] == 3
    assert m.match("t+pazolite", "Chrome Voxx")[0] == 3      # fuzzy title
    assert m.match("Someone Else", "Boss Rush") is None       # artist must agree


def test_lastfm_csv_and_api(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("USAO,Boss Rush EP,Boss Rush,11 Dec 2026 05:00\nCamellia,Album,Song,01 Jan 2020 10:00\n")
    rows = list(lastfm.read_csv(p))
    assert len(rows) == 2 and rows[0]["artist"] == "USAO" and rows[0]["ts"] > rows[1]["ts"]
    p2 = tmp_path / "b.csv"
    p2.write_text("uts,artist,album,track\n1700000000,A,B,C\n")
    assert list(lastfm.read_csv(p2))[0]["ts"] == 1700000000

    def handler(req: httpx.Request):
        page = int(req.url.params["page"])
        assert req.url.params["method"] == "user.getrecenttracks"
        tracks = [{"artist": {"#text": "A"}, "name": f"t{page}", "album": {"#text": "B"}, "date": {"uts": str(1000 + page)}}]
        if page == 1:
            tracks.insert(0, {"artist": {"#text": "A"}, "name": "now", "@attr": {"nowplaying": "true"}})
        return httpx.Response(200, json={"recenttracks": {"@attr": {"totalPages": "2"}, "track": tracks}})

    c = lastfm.LastFMClient("k", transport=httpx.MockTransport(handler), min_interval=0)
    got = list(c.recent_tracks("u"))
    assert [g["title"] for g in got] == ["t1", "t2"]
