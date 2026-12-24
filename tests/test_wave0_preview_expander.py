#!/usr/bin/env python3
"""Deterministic unit + adversarial tests for the Wave-0 preview expander (#731).

Covers `scripts/build_wave0_preview_targets.py` and `scripts/harvest_wave0_previews_colab.py`:
  - happy-path shape tests,
  - adversarial/mutant checks (blocked artists/tracks must be dropped fail-closed; the
    post-build audit must RAISE on any injected violation; covered tracks must never be
    emitted; NaN/empty identities fail closed),
  - a real-data read-only smoke probe against local `data/` + `outputs/` when present.

No network access and no sealed `final_test` contents are used anywhere in this file.
"""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist  # noqa: E402
from eigenrhythm.harvest.leakage_gate import ZeroLeakageViolationError  # noqa: E402

import build_wave0_preview_targets as T  # noqa: E402
import harvest_wave0_previews_colab as H  # noqa: E402

DATA_DIR = Path("/home/q/Development/Projects/music-discovery/data")
OUTPUTS_DIR = Path("/home/q/Development/Projects/music-discovery/outputs")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fake_catalog(covered_keys: set[str], covered_artists: set[str] | None = None) -> dict:
    import numpy as np

    return {
        "n_tracks": 2,
        "n_artists": 1,
        "artist_ids": np.zeros(2, dtype=np.int32),
        "covered_keys": set(covered_keys),
        "covered_artists": set(covered_artists or {k.split("||", 1)[0] for k in covered_keys}),
        "artist_id_to_norm": {0: "covered artist"},
        "track_ids": ["a", "b"],
    }


def _fake_phase1(covered_keys: set[str]) -> dict:
    return {
        "covered_keys": set(covered_keys),
        "covered_artists": {k.split("||", 1)[0] for k in covered_keys},
        "n_track_rows": len(covered_keys),
        "n_artist_target_rows": 0,
    }


def _artist_signals() -> dict:
    return {
        "new artist": {
            "norm_artist": "new artist",
            "freqs": {"lb_stage1": 120, "wave4_queue": 30},
            "raw_names": {"New Artist"},
            "deezer_artist_id": "12345",
            "artist_mbid": "",
        },
        "covered artist": {
            "norm_artist": "covered artist",
            "freqs": {"mega_artist": 999},
            "raw_names": {"Covered Artist"},
            "deezer_artist_id": "",
            "artist_mbid": "",
        },
    }


def _track_signals() -> dict:
    return {
        "new artist||new song": {
            "norm_artist": "new artist",
            "norm_title": "new song",
            "freqs": {"mpd": 45, "mlhd_sample": 12},
            "raw": {"artist": "New Artist", "title": "New Song"},
            "mbids": {"recording_mbid": "aaaa", "artist_mbid": "bbbb"},
        },
        "covered artist||covered song": {
            "norm_artist": "covered artist",
            "norm_title": "covered song",
            "freqs": {"mpd": 500},
            "raw": {},
            "mbids": {},
        },
        "blocked artist||blocked song": {
            "norm_artist": "blocked artist",
            "norm_title": "blocked song",
            "freqs": {"mpd": 999},
            "raw": {},
            "mbids": {},
        },
    }


def _blocklist_with_blocked_artist() -> ZeroLeakageBlocklist:
    bl = ZeroLeakageBlocklist()
    bl.add_blocked_track_meta({"norm_artist": "blocked artist", "norm_title": "blocked song"})
    return bl


# ---------------------------------------------------------------------------
# builder: pure functions
# ---------------------------------------------------------------------------


def test_norm_key_and_priority_score_deterministic() -> None:
    assert T.norm_key("a", "b") == "a||b"
    s1 = T.priority_score({"mpd": 100, "mlhd_sample": 10})
    s2 = T.priority_score({"mpd": 100, "mlhd_sample": 10})
    assert s1 == s2
    assert T.priority_score({"mpd": 100}) > T.priority_score({"mpd": 1})
    assert T.priority_score({}) == 0.0
    # unknown sources contribute nothing
    assert T.priority_score({"nope": 5}) == 0.0


def test_build_targets_excludes_covered_and_ranks() -> None:
    catalog = _fake_catalog({"covered artist||covered song"})
    phase1 = _fake_phase1(set())
    rows, stats = T.build_targets(
        catalog=catalog,
        phase1=phase1,
        artist_signals=_artist_signals(),
        track_signals=_track_signals(),
        mega=None,
        blocklist=ZeroLeakageBlocklist(),
    )
    keys = {r["target_key"] for r in rows}
    # covered track must never be emitted
    assert "covered artist||covered song" not in keys
    assert stats["track_targets_covered_skipped"] == 1
    # uncovered track + artists emitted
    assert "new artist||new song" in keys
    assert "new artist" in keys
    # deterministic ordering: sorted by (-priority_score, target_key)
    scores = [(-r["priority_score"], r["target_key"]) for r in rows]
    assert scores == sorted(scores)
    # blocked artist dropped fail-closed
    bl = _blocklist_with_blocked_artist()
    rows2, stats2 = T.build_targets(
        catalog=catalog,
        phase1=phase1,
        artist_signals=_artist_signals(),
        track_signals=_track_signals(),
        mega=None,
        blocklist=bl,
    )
    keys2 = {r["target_key"] for r in rows2}
    assert "blocked artist||blocked song" not in keys2
    assert any(k.startswith("track:blocked_") for k in stats2["drop_reasons"])


def test_build_targets_deterministic_across_runs() -> None:
    catalog = _fake_catalog({"covered artist||covered song"})
    phase1 = _fake_phase1(set())
    kwargs = dict(
        catalog=catalog,
        phase1=phase1,
        artist_signals=_artist_signals(),
        track_signals=_track_signals(),
        mega=None,
        blocklist=ZeroLeakageBlocklist(),
    )
    rows1, _ = T.build_targets(**kwargs)
    rows2, _ = T.build_targets(**kwargs)
    assert [r["target_key"] for r in rows1] == [r["target_key"] for r in rows2]
    assert json.dumps(rows1, sort_keys=True) == json.dumps(rows2, sort_keys=True)


def test_build_targets_min_freq_and_max_targets() -> None:
    catalog = _fake_catalog(set())
    phase1 = _fake_phase1(set())
    rows, stats = T.build_targets(
        catalog=catalog,
        phase1=phase1,
        artist_signals=_artist_signals(),
        track_signals=_track_signals(),
        mega=None,
        blocklist=ZeroLeakageBlocklist(),
        min_freq=1000,
    )
    # every signal freq < 1000 -> only the mega_artist=999 artist also below -> nothing emitted
    assert rows == []
    assert stats["emitted_rows"] == 0
    rows2, _ = T.build_targets(
        catalog=catalog,
        phase1=phase1,
        artist_signals=_artist_signals(),
        track_signals=_track_signals(),
        mega=None,
        blocklist=ZeroLeakageBlocklist(),
        max_targets=1,
    )
    assert len(rows2) == 1


def test_is_candidate_blocked_fail_closed_on_missing_identity() -> None:
    bl = ZeroLeakageBlocklist()
    blocked, reason = T.is_candidate_blocked({"record_type": "track", "title": "x"}, bl)
    assert blocked and reason == "missing_artist_identity_fail_closed"
    # artist_target rows without identity are not fail-closed on identity (artist may be mbid-only)
    blocked2, _ = T.is_candidate_blocked({"record_type": "artist_target", "artist_mbid": "abc"}, bl)
    assert not blocked2


def test_audit_target_rows_raises_on_injected_violation() -> None:
    """Mutant check: the post-build audit must RAISE when a blocked row is injected."""
    bl = _blocklist_with_blocked_artist()
    good = [{"record_type": "track", "target_key": "ok artist||ok song", "norm_artist": "ok artist", "norm_title": "ok song", "artist": "Ok Artist", "title": "Ok Song"}]
    report = T.audit_target_rows(good, bl)
    assert report["zero_overlap_verified"] is True
    bad = good + [
        {
            "record_type": "track",
            "target_key": "blocked artist||blocked song",
            "norm_artist": "blocked artist",
            "norm_title": "blocked song",
            "artist": "Blocked Artist",
            "title": "Blocked Song",
        }
    ]
    with pytest.raises(ZeroLeakageViolationError):
        T.audit_target_rows(bad, bl)


def test_zst_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("shutil").which("zstd") or pytest.skip("zstd CLI not on PATH")
    rows = [{"a": 1, "norm_artist": "x"}, {"a": 2, "norm_artist": "y"}]
    out = tmp_path / "t.jsonl.zst"
    n = T.write_jsonl_zst(rows, out)
    assert n == 2
    back = list(T.iter_zstd_jsonl(out))
    assert back == rows


def test_load_track_signals_from_audit_cache(tmp_path: Path) -> None:
    pytest.importorskip("shutil").which("zstd") or pytest.skip("zstd CLI not on PATH")
    cache = tmp_path / "cache"
    cache.mkdir()
    T.write_jsonl_zst(
        [{"norm_artist": "a", "norm_title": "s", "count": 7}],
        cache / "mpd_track_counts.jsonl.zst",
    )
    T.write_jsonl_zst(
        [
            {
                "recording_mbid": "m1",
                "artist_mbid": "am1",
                "artist": "A",
                "title": "S",
                "norm_artist": "a",
                "norm_title": "s",
                "count": 3,
                "source": "mlhd_sample_shard_0",
            }
        ],
        cache / "mlhd_joined_0.jsonl.zst",
    )
    signals = T.load_track_signals(cache, DATA_DIR if (DATA_DIR / "bench_p6").is_dir() else tmp_path)
    key = "a||s"
    assert key in signals
    assert signals[key]["freqs"]["mpd"] == 7
    assert signals[key]["freqs"]["mlhd_sample"] == 3
    assert signals[key]["mbids"]["recording_mbid"] == "m1"


# ---------------------------------------------------------------------------
# harvester: pure resolution/matching functions
# ---------------------------------------------------------------------------


def test_dz_and_it_candidate_conversion() -> None:
    dz = {"id": 1, "title": "Song", "preview": "https://x/p.mp3", "duration": 30, "artist": {"name": "A", "id": 9}}
    c = H.dz_track_to_candidate(dz)
    assert c is not None and c["source"] == "deezer_preview" and c["deezer_track_id"] == "1"
    assert H.dz_track_to_candidate({"id": 2, "title": "NoPreview", "artist": {"name": "A"}}) is None
    it = {"trackId": 5, "trackName": "T", "artistName": "A", "previewUrl": "https://y/p.m4a", "trackTimeMillis": 30000}
    c2 = H.it_track_to_candidate(it)
    assert c2 is not None and c2["source"] == "itunes_preview" and c2["itunes_track_id"] == "5"
    assert H.it_track_to_candidate({"trackId": 6, "trackName": "T", "artistName": "A"}) is None


def test_preview_arcname_preserves_codec_container() -> None:
    assert H.preview_arcname({"source": "deezer_preview", "deezer_track_id": "42", "preview_url": "https://x/p"}) == "dz_42.mp3"
    assert H.preview_arcname({"source": "itunes_preview", "itunes_track_id": "7", "preview_url": "https://y/p.m4a"}) == "it_7.m4a"
    assert H.preview_arcname({"source": "itunes_preview", "itunes_track_id": "8", "preview_url": "https://y/p.mp3"}) == "it_8.mp3"


def test_partition_targets_disjoint_and_complete() -> None:
    rows = [{"target_key": f"k{i}"} for i in range(100)]
    parts = [H.partition_targets(rows, shard_index=i, num_shards=4) for i in range(4)]
    all_keys = [r["target_key"] for p in parts for r in p]
    assert sorted(all_keys) == sorted(r["target_key"] for r in rows)
    assert len(all_keys) == len(set(all_keys))
    # deterministic
    assert H.partition_targets(rows, shard_index=0, num_shards=4) == parts[0]


def test_filter_candidate_accept_reject_matrix() -> None:
    bl = ZeroLeakageBlocklist()
    covered = {"covered artist||covered song"}
    cand = {
        "source": "deezer_preview",
        "artist": "New Artist",
        "title": "New Song",
        "preview_url": "https://x/p.mp3",
        "deezer_track_id": "1",
    }
    ok, key = H.filter_candidate(cand, covered_keys=covered, blocklist=bl, accept_keys={"new artist||new song"})
    assert ok and key == "new artist||new song"
    # covered -> reject
    ok2, r2 = H.filter_candidate(
        {**cand, "artist": "Covered Artist", "title": "Covered Song"},
        covered_keys=covered, blocklist=bl, accept_keys=None, accept_artists=None,
    )
    assert not ok2 and r2 == "already_covered"
    # not a target -> reject
    ok3, r3 = H.filter_candidate(cand, covered_keys=covered, blocklist=bl, accept_keys={"other||key"})
    assert not ok3 and r3 == "not_a_target"
    # duplicate -> reject
    seen = {"new artist||new song"}
    ok4, r4 = H.filter_candidate(cand, covered_keys=covered, blocklist=bl, accept_keys=None, accept_artists=None, seen_keys=seen)
    assert not ok4 and r4 == "duplicate"
    # no preview url -> reject
    ok5, r5 = H.filter_candidate({**cand, "preview_url": ""}, covered_keys=covered, blocklist=bl, accept_keys=None, accept_artists=None)
    assert not ok5 and r5 == "no_preview_url"
    # blocked by zero-leakage gate -> reject (mutant)
    bl2 = ZeroLeakageBlocklist()
    bl2.add_blocked_track_meta({"norm_artist": "new artist", "norm_title": "new song"})
    ok6, r6 = H.filter_candidate(cand, covered_keys=covered, blocklist=bl2, accept_keys=None, accept_artists=None)
    assert not ok6 and r6.startswith("blocked:")


# ---------------------------------------------------------------------------
# harvester: shard packer with a fake Drive client (no network)
# ---------------------------------------------------------------------------


class _FakeDrive:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def list_files(self, folder_id: str, *, suffix: str | None = None) -> list[dict]:
        out = []
        for name, data in self.files.items():
            if suffix is None or name.endswith(suffix):
                out.append({"id": name, "name": name, "size": len(data)})
        return out

    def download_bytes(self, file_id: str) -> bytes:
        return self.files[file_id]

    def upload_file_verified(self, local_path: Path, folder_id: str, *, remote_name: str | None = None, mime_type: str = "application/x-tar") -> dict:
        data = local_path.read_bytes()
        name = remote_name or local_path.name
        self.files[name] = data
        import hashlib

        return {
            "id": name,
            "name": name,
            "size": len(data),
            "md5": hashlib.md5(data).hexdigest(),
            "sha256": hashlib.sha256(data).hexdigest(),
            "verified": True,
        }


def _make_audio(tmp_path: Path, name: str, n_bytes: int = 2048) -> Path:
    p = tmp_path / name
    p.write_bytes(b"\xab" * n_bytes)
    return p


def test_shard_packer_upload_resume_and_cap(tmp_path: Path) -> None:
    drive = _FakeDrive()
    work = tmp_path / "work"
    stats = H.HarvesterStats()
    packer = H.PreviewShardPacker(
        work, drive, "folder", shard_index=0, target_shard_bytes=4096,
        min_free_disk_gib=0.0, stats=stats, upload_workers=1,
    )
    for i in range(3):
        audio = _make_audio(tmp_path, f"a{i}.mp3")
        cand = {"candidate_id": f"c{i}", "source": "deezer_preview", "norm_artist": "a", "norm_title": f"t{i}"}
        meta = {"arcname": f"dz_{i}.mp3", "bytes": 2048, "md5": "x", "sha256": "y", "duration_s": 30.0, "codec": "mp3", "samplerate": 44100, "channels": 2, "preserve_codec": True}
        assert packer.add_track(audio, cand, meta) is True
    packer.flush_shard(wait=True)
    packer.close()
    # tar + sidecar uploaded, local shard deleted
    names = sorted(drive.files)
    assert any(n.endswith(".tar") for n in names)
    assert any(n.endswith(".tar.json") for n in names)
    assert not list(work.glob("*.tar"))
    # tar contains manifest.json + audio members (shard flushed at target size: 2 + 1 tracks)
    import io

    n_mp3 = 0
    for tar_name in (n for n in names if n.endswith(".tar")):
        with tarfile.open(fileobj=io.BytesIO(drive.files[tar_name])) as tf:
            members = tf.getnames()
        assert "manifest.json" in members
        n_mp3 += sum(1 for m in members if m.endswith(".mp3"))
    assert n_mp3 == 3
    # resume state persisted with completed ids
    resume = json.loads((work / "resume_state_0000.json").read_text())
    assert set(resume["completed_candidate_ids"]) == {"c0", "c1", "c2"}
    # re-open: completed ids are skipped (resume), and drive sync merges sidecars
    stats2 = H.HarvesterStats()
    packer2 = H.PreviewShardPacker(work, drive, "folder", shard_index=0, target_shard_bytes=4096, min_free_disk_gib=0.0, stats=stats2, upload_workers=1)
    added = packer2.sync_resume_from_drive()
    assert added >= 0
    audio = _make_audio(tmp_path, "a9.mp3")
    cand = {"candidate_id": "c0", "source": "deezer_preview"}
    meta = {"arcname": "dz_9.mp3", "bytes": 2048, "md5": "x", "sha256": "y", "duration_s": 30.0}
    assert packer2.add_track(audio, cand, meta) is False  # already completed
    assert stats2.tracks_skip_resume == 1
    packer2.close()


def test_shard_packer_upload_cap_fails_closed(tmp_path: Path) -> None:
    drive = _FakeDrive()
    work = tmp_path / "work2"
    stats = H.HarvesterStats()
    packer = H.PreviewShardPacker(
        work, drive, "folder", shard_index=0, target_shard_bytes=1024,
        min_free_disk_gib=0.0, max_upload_bytes=1, stats=stats, upload_workers=1,
    )
    audio = _make_audio(tmp_path, "b0.mp3")
    cand = {"candidate_id": "b0", "source": "deezer_preview"}
    meta = {"arcname": "dz_b0.mp3", "bytes": 2048, "md5": "x", "sha256": "y", "duration_s": 30.0}
    packer.add_track(audio, cand, meta)
    packer.flush_shard(wait=True)  # first upload completes and trips the cap
    assert stats.bytes_uploaded > 0
    # the cap is enforced fail-closed on the next add
    audio2 = _make_audio(tmp_path, "b1.mp3")
    with pytest.raises(H.DailyUploadCapReached):
        packer.add_track(audio2, {"candidate_id": "b1", "source": "deezer_preview"}, {**meta, "arcname": "dz_b1.mp3"})
    packer.close()


# ---------------------------------------------------------------------------
# bandcamp tail: pure parsing / policy functions (no network)
# ---------------------------------------------------------------------------


def test_bandcamp_slugify_and_challenge_policy() -> None:
    assert H.bandcamp_slugify("Wolves in the Throne Room") == "wolvesinthethroneroom"
    assert H.bandcamp_slugify("!!") == ""
    # DNS label limit: long transliterated names must not crash URL construction
    assert len(H.bandcamp_slugify("a" * 200)) == 63
    assert len(H.bandcamp_slugify("siyaahi dhanji acharya neil c k " * 10)) <= 63
    # hard gates and challenge pages are detected; normal pages are not
    assert H.bandcamp_challenge_detected(403, b"") is True
    assert H.bandcamp_challenge_detected(429, b"") is True
    assert H.bandcamp_challenge_detected(200, b"<html>Please verify you are human</html>") is True
    assert H.bandcamp_challenge_detected(200, b"<html><body>normal album page</body></html>") is False


def test_preview_arcname_bandcamp() -> None:
    assert H.preview_arcname({"source": "bandcamp_preview", "bandcamp_track_id": "99", "preview_url": "https://t4.bcbits.com/stream/x/mp3-128/1"}) == "bc_99.mp3"


class _FakeBc:
    """Canned bandcamp pages: /music lists one album; album page carries data-tralbum."""

    def __init__(self, challenge_album: bool = False) -> None:
        self.challenge_album = challenge_album
        self.n_requests = 0
        self.n_429 = 0
        self.n_403 = 0
        self.n_challenges = 0
        import html as _html
        import json as _json

        tralbum = {
            "current": {"title": "Demo", "artist": "Tail Artist"},
            "trackinfo": [
                {"title": "Song One", "duration": 200.0, "track_id": 11, "file": {"mp3-128": "https://t4.bcbits.com/stream/aaa/mp3-128/11"}},
                {"title": "Song Two", "duration": 180.0, "track_id": 12, "file": {"mp3-128": "https://t4.bcbits.com/stream/bbb/mp3-128/12"}},
                {"title": "No Stream", "duration": 100.0, "track_id": 13, "file": {}},
            ],
        }
        self.album_html = (
            '<html><div data-tralbum="' + _html.escape(_json.dumps(tralbum), quote=True) + '"></div></html>'
        ).encode()
        self.music_html = b'<html><a href="/album/demo">Demo</a><a href="/album/demo2">Demo2</a></html>'

    def get(self, url: str):
        self.n_requests += 1
        if url.endswith("/music"):
            return 200, self.music_html, False
        if "/album/" in url:
            if self.challenge_album:
                self.n_challenges += 1
                return 403, b"<html>captcha challenge</html>", True
            return 200, self.album_html, False
        return 404, b"", False


def test_bandcamp_artist_streams_parsing_and_caps() -> None:
    bc = _FakeBc()
    streams, stats = H.bandcamp_artist_streams(bc, "Tail Artist", max_albums=1, max_tracks=40)
    assert stats["challenge"] == 0
    assert stats["albums"] == 1  # capped by max_albums
    assert len(streams) == 2  # track without mp3-128 file is skipped
    assert streams[0]["source"] == "bandcamp_preview"
    assert streams[0]["bandcamp_track_id"] == "11"
    assert streams[0]["preview_url"].startswith("https://t4.bcbits.com/stream/")
    assert streams[0]["artist"] == "Tail Artist"


def test_bandcamp_artist_streams_aborts_on_challenge() -> None:
    bc = _FakeBc(challenge_album=True)
    streams, stats = H.bandcamp_artist_streams(bc, "Tail Artist")
    assert streams == []
    assert stats["challenge"] == 1


def test_bandcamp_artist_streams_miss_and_search_fallback() -> None:
    class _MissBc(_FakeBc):
        def get(self, url: str):
            self.n_requests += 1
            if "bandcamp.com/search" in url:
                return 200, b'<a href="https://realslug.bandcamp.com/music">x</a>', False
            if url.startswith("https://realslug.bandcamp.com/music"):
                return 200, self.music_html, False
            if "/album/" in url:
                return 200, self.album_html, False
            return 404, b"", False

    bc = _MissBc()
    streams, stats = H.bandcamp_artist_streams(bc, "No Such Slug Artist")
    assert stats["page_miss"] == 1
    # found via search-page fallback subdomain; fake /music lists 2 albums x 2 streams
    assert len(streams) == 4


# ---------------------------------------------------------------------------
# real-data read-only smoke probe (skipped when local data/ is absent)
# ---------------------------------------------------------------------------


def test_build_targets_bounded_heap_keeps_top_n_deterministic() -> None:
    """max_targets caps emitted rows via a bounded heap: exactly the top-N by
    (-priority_score, target_key) survive, deterministically."""
    catalog = _fake_catalog(set())
    phase1 = _fake_phase1(set())
    signals = {}
    for i in range(10):
        signals[f"artist{i}||song{i}"] = {
            "norm_artist": f"artist{i}",
            "norm_title": f"song{i}",
            "freqs": {"mpd": 100 - i},  # descending scores
            "raw": {},
            "mbids": {},
        }
    kwargs = dict(
        catalog=catalog,
        phase1=phase1,
        artist_signals={},
        track_signals=signals,
        mega=None,
        blocklist=ZeroLeakageBlocklist(),
    )
    rows1, stats1 = T.build_targets(max_targets=3, **kwargs)
    rows2, _ = T.build_targets(max_targets=3, **kwargs)
    assert len(rows1) == 3
    assert stats1["emitted_rows"] == 3
    keys1 = [r["target_key"] for r in rows1]
    assert keys1 == ["artist0||song0", "artist1||song1", "artist2||song2"]
    assert [r["target_key"] for r in rows2] == keys1
    # unlimited mode emits everything
    rows_all, _ = T.build_targets(max_targets=0, **kwargs)
    assert len(rows_all) == 10


def test_load_catalog_coverage_maps_artist_ids_via_stems(tmp_path: Path) -> None:
    """Regression: embeddings `track_ids` are stems (fma_000002), manifest rows key by
    track_id (fma:000002) -- the artist-id -> norm-artist map must resolve via stems."""
    data = tmp_path / "data"
    (data / "wave3_dataprep").mkdir(parents=True)
    (data / "wave3_vocal_boost").mkdir(parents=True)
    (data / "wave4_expansion").mkdir(parents=True)
    (data / "wave3_hygiene").mkdir(parents=True)
    emb = tmp_path / "emb"
    emb.mkdir()
    rows = [
        {"track_id": "fma:000001", "stem": "fma_000001", "norm_artist": "artist one", "norm_title": "song one", "source": "fma_large", "duration_s": 30.0},
        {"track_id": "fma:000002", "stem": "fma_000002", "norm_artist": "artist two", "norm_title": "song two", "source": "fma_large", "duration_s": 30.0},
    ]
    (data / "wave3_dataprep/wave3_audio_manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    (data / "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl").write_text("", encoding="utf-8")
    (data / "wave4_expansion/wave4_manifest.jsonl").write_text("", encoding="utf-8")
    (data / "wave3_hygiene/wave3_audio_clean_mask.json").write_text(
        json.dumps({"keep_stems": ["fma_000001", "fma_000002"]}), encoding="utf-8"
    )
    (emb / "manifest.json").write_text(json.dumps({"track_ids": ["fma_000001", "fma_000002"]}), encoding="utf-8")
    cat = T.load_catalog_coverage(data, emb)
    assert cat["n_tracks"] == 2
    assert cat["covered_keys"] == {"artist one||song one", "artist two||song two"}
    assert set(cat["artist_id_to_norm"].values()) == {"artist one", "artist two"}
    assert len(cat["artist_id_to_norm"]) == 2


@pytest.mark.skipif(not (DATA_DIR / "wave3_dataprep/wave3_audio_manifest.jsonl").is_file(), reason="local data/ not present")
def test_real_data_catalog_coverage_smoke_readonly() -> None:
    """Read-only smoke probe against the real local catalog (AGENTS guardrail #3)."""
    cat = T.load_catalog_coverage(DATA_DIR, DATA_DIR / "wave4_v231_polish_embeddings")
    assert cat["n_tracks"] == 141_782
    assert len(cat["covered_keys"]) > 100_000
    assert len(cat["covered_artists"]) > 10_000


@pytest.mark.skipif(not (OUTPUTS_DIR / "harvest_731/harvest_731_manifest.jsonl.zst").is_file(), reason="local outputs/ not present")
def test_real_data_phase1_coverage_smoke_readonly() -> None:
    """Read-only smoke probe against the real phase-1 harvest manifest."""
    ph = T.load_phase1_coverage(OUTPUTS_DIR)
    assert ph["n_track_rows"] == 160_229
    assert ph["n_artist_target_rows"] == 65_619
    assert len(ph["covered_keys"]) > 90_000


# ---------------------------------------------------------------------------
# concurrent pipeline: token bucket, client backoff, dedup atomicity, e2e
# ---------------------------------------------------------------------------


def test_token_bucket_burst_then_rate() -> None:
    import time as _time

    tb = H.TokenBucket(rate_per_s=50.0, capacity=2.0)
    t0 = _time.monotonic()
    assert tb.acquire() is True
    assert tb.acquire() is True  # burst up to capacity is instant
    assert _time.monotonic() - t0 < 0.5
    t1 = _time.monotonic()
    for _ in range(10):
        assert tb.acquire() is True
    dt = _time.monotonic() - t1
    assert 0.1 <= dt <= 3.0  # 10 tokens at 50/s ~= 0.2s (with scheduling slack)


def test_token_bucket_timeout_fails_closed() -> None:
    import time as _time

    tb = H.TokenBucket(rate_per_s=1.0, capacity=1.0)
    assert tb.acquire() is True
    t0 = _time.monotonic()
    assert tb.acquire(timeout_s=0.05) is False
    assert _time.monotonic() - t0 < 1.0


class _FakeResp:
    def __init__(self, status: int, doc: object) -> None:
        self.status_code = status
        self._doc = doc

    def json(self) -> object:
        if isinstance(self._doc, Exception):
            raise self._doc
        return self._doc


class _FakeSession:
    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.calls = 0

    def get(self, url: str, headers: object = None, timeout: object = None, stream: bool = False) -> _FakeResp:
        self.calls += 1
        return self._responses.pop(0)


def test_session_client_quota_backoff_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(H.time, "sleep", lambda s: None)
    sess = _FakeSession([
        _FakeResp(200, {"error": {"code": 4, "message": "Quota limit exceeded"}}),
        _FakeResp(200, {"error": {"code": 4}}),
        _FakeResp(200, {"data": [{"id": 1}]}),
    ])
    c = H.SessionJsonClient(session=sess, max_retries=5)
    doc = c.get_json("https://x/y")
    assert doc == {"data": [{"id": 1}]}
    assert c.n_quota == 2 and c.n_requests == 3 and c.n_429 == 0


def test_session_client_429_exhaustion_raises_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(H.time, "sleep", lambda s: None)
    sess = _FakeSession([_FakeResp(429, None), _FakeResp(429, None)])
    c = H.SessionJsonClient(session=sess, max_retries=2)
    with pytest.raises(H.ApiError):
        c.get_json("https://x/y")
    assert c.n_429 == 2 and c.n_requests == 2


def test_session_client_hard_4xx_fails_closed_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(H.time, "sleep", lambda s: None)
    sess = _FakeSession([_FakeResp(403, {"error": {"code": 999}})])
    c = H.SessionJsonClient(session=sess, max_retries=5)
    with pytest.raises(H.ApiError):
        c.get_json("https://x/y")
    assert sess.calls == 1  # non-quota 4xx fails closed without retries


def _make_ctx(tmp_path: Path, *extra_args: str, resolve_only: bool = True) -> H.PipelineContext:
    argv = ["--targets", str(tmp_path / "t.zst"), *extra_args]
    if resolve_only:
        argv.append("--resolve-only")
    args = H.parse_args(argv)
    return H.PipelineContext(
        args=args,
        artist_rows=[],
        track_rows=[],
        covered_keys=set(),
        blocklist=ZeroLeakageBlocklist(),
        target_track_keys=set(),
        target_artist_keys=set(),
        artist_track_keys={},
        packer=None,
        stats=H.HarvesterStats(),
        work_dir=tmp_path,
        resolve_only=resolve_only,
    )


def test_accept_candidate_dedup_atomic_under_concurrency(tmp_path: Path) -> None:
    import threading as _th

    ctx = _make_ctx(tmp_path)
    ctx.target_artist_keys.add("new artist")
    cand = {
        "source": "deezer_preview",
        "artist": "New Artist",
        "title": "New Song",
        "preview_url": "https://x/p.mp3",
        "deezer_track_id": "1",
    }
    results: list[bool] = []
    lock = _th.Lock()

    def worker() -> None:
        ok = H.accept_candidate(ctx, dict(cand))
        with lock:
            results.append(ok)

    threads = [_th.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(1 for r in results if r) == 1
    assert ctx.stats.tracks_ok == 1
    assert ctx.stats.tracks_skip_duplicate == 15


def test_offer_bounded_queue_aborts_on_stop(tmp_path: Path) -> None:
    import time as _time

    ctx = _make_ctx(tmp_path, "--download-queue-max", "1", resolve_only=False)
    ctx.dl_q.put({"x": 1})  # fill the bounded queue
    ctx.stop.set()
    t0 = _time.monotonic()
    assert H._offer(ctx, ctx.dl_q, ctx.dl_tracker, {"y": 2}) is False
    assert _time.monotonic() - t0 < 2.0
    assert ctx.dl_tracker.pending == 0  # tracker stays balanced


def test_pipeline_end_to_end_with_fakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive = _FakeDrive()
    stats = H.HarvesterStats()
    work = tmp_path / "work"
    packer = H.PreviewShardPacker(
        work, drive, "folder", shard_index=0, target_shard_bytes=1 << 20,
        min_free_disk_gib=0.0, stats=stats, upload_workers=1,
    )
    args = H.parse_args([
        "--targets", "x", "--deezer-workers", "4", "--itunes-workers", "4", "--download-workers", "4",
        "--download-queue-max", "8", "--task-queue-max", "8",
    ])
    artist_rows = [
        {"record_type": "artist_target", "artist": "Alpha", "norm_artist": "alpha", "deezer_artist_id": "1"},
        {"record_type": "artist_target", "artist": "Beta", "norm_artist": "beta", "deezer_artist_id": "2"},
        {"record_type": "artist_target", "artist": "Gamma", "norm_artist": "gamma", "deezer_artist_id": "3"},
    ]
    ctx = H.PipelineContext(
        args=args,
        artist_rows=artist_rows,
        track_rows=[],
        covered_keys=set(),
        blocklist=ZeroLeakageBlocklist(),
        target_track_keys=set(),
        target_artist_keys={"alpha", "beta", "gamma"},
        artist_track_keys={},
        packer=packer,
        stats=stats,
        work_dir=work,
        resolve_only=False,
    )

    def fake_dz_artist(client: object, name: str, hint: str, max_albums: int) -> list[dict]:
        # Alpha: 2 tracks (Shared Song overlaps with itunes, Dz Only Song is deezer-only)
        # Beta: 0 tracks (deezer miss -> itunes covers)
        # Gamma: 1 track (Shared Song overlaps with itunes)
        n = {"Alpha": 2, "Beta": 0, "Gamma": 1}[name]
        titles = {"Alpha": ["Shared Song", "Dz Only Song"], "Beta": [], "Gamma": ["Shared Song"]}[name]
        return [
            {
                "source": "deezer_preview", "artist": name, "title": titles[i],
                "preview_url": f"https://x/{name}{i}.mp3", "deezer_track_id": f"{name}{i}",
                "duration_s": 30.0,
            }
            for i in range(n)
        ]

    def fake_it_artist(client: object, name: str, limit: int, country: str) -> list[dict]:
        # Every artist gets Shared Song (overlaps deezer for Alpha/Gamma) + It Only Song
        return [
            {
                "source": "itunes_preview", "artist": name, "title": "Shared Song",
                "preview_url": f"https://x/it{name}0.m4a", "itunes_track_id": f"it{name}0",
                "duration_s": 30.0,
            },
            {
                "source": "itunes_preview", "artist": name, "title": "It Only Song",
                "preview_url": f"https://x/it{name}1.m4a", "itunes_track_id": f"it{name}1",
                "duration_s": 30.0,
            },
        ]

    monkeypatch.setattr(H, "_deezer_artist_candidates", fake_dz_artist)
    monkeypatch.setattr(H, "_itunes_artist_candidates", fake_it_artist)

    def fake_download(sess: object, url: str, dest: Path, *, timeout_s: float = 60.0, max_bytes: int = 0) -> tuple[int, float]:
        dest.write_bytes(b"\xab" * 2048)
        return 2048, 0.001

    ctx.download_fn = fake_download
    ctx.probe_fn = lambda path: {"ok": True, "duration_s": 30.0, "codec": "mp3", "samplerate": 44100, "channels": 2}

    H.run_pipeline(ctx)
    packer.flush_shard(wait=True)
    packer.close()

    # Both pools resolve every artist in parallel; dedup by norm key in accept_candidate.
    # Alpha: dz={Shared Song, Dz Only Song} + it={Shared Song, It Only Song} -> 3 unique
    # Beta:  dz={} + it={Shared Song, It Only Song} -> 2 unique
    # Gamma: dz={Shared Song} + it={Shared Song, It Only Song} -> 2 unique
    # Total: 7 unique tracks; Shared Song deduped once each for Alpha + Gamma = 2 dups
    assert stats.tracks_ok == 7, f"expected 7 unique tracks, got {stats.tracks_ok}"
    assert stats.tracks_ok_deezer + stats.tracks_ok_itunes == 7
    assert stats.tracks_skip_duplicate >= 2  # Shared Song deduped for Alpha + Gamma
    assert stats.tracks_err == 0
    names = sorted(drive.files)
    assert any(n.endswith(".tar") for n in names)
    assert any(n.endswith(".tar.json") for n in names)
    resume = json.loads((work / "resume_state_0000.json").read_text())
    assert len(resume["completed_candidate_ids"]) == 7


# ---------------------------------------------------------------------------
# in-process header probe (mp3 frame header / m4a atoms) + ffprobe fallback
# ---------------------------------------------------------------------------


def _mp3_frame_header(bitrate_idx: int = 9, sr_idx: int = 0, channel_mode: int = 0) -> bytes:
    # MPEG1 Layer III, no CRC: 0xFF 0xFB; bitrate/sr byte; channel mode byte
    return bytes([0xFF, 0xFB, (bitrate_idx << 4) | (sr_idx << 2), channel_mode << 6])


def test_mp3_header_parser_cbr_duration(tmp_path: Path) -> None:
    p = tmp_path / "a.mp3"
    size = 479827
    p.write_bytes(_mp3_frame_header() + b"\x00" * (size - 4))
    r = H.probe_audio_header(p)
    assert r["ok"] and r["codec"] == "mp3"
    assert r["samplerate"] == 44100 and r["channels"] == 2
    assert r["bitrate"] == 128000
    # cbr estimate: bytes * 8 / 128000
    assert abs(r["duration_s"] - size * 8 / 128000) < 1e-6
    assert 20.0 <= r["duration_s"] <= 40.0


def test_mp3_header_parser_skips_id3v2_tag(tmp_path: Path) -> None:
    p = tmp_path / "b.mp3"
    tag_payload = b"\x00" * 100
    syncsafe = bytes([0x00, 0x00, 0x00, 100])  # 100 in 4x7-bit syncsafe
    id3 = b"ID3\x04\x00\x00" + syncsafe + tag_payload
    audio = _mp3_frame_header() + b"\x00" * (479827 - 4)
    p.write_bytes(id3 + audio)
    r = H.probe_audio_header(p)
    assert r["ok"] and r["codec"] == "mp3" and r["samplerate"] == 44100
    total = len(id3) + len(audio)
    assert abs(r["duration_s"] - (total - len(id3)) * 8 / 128000) < 1e-6


def test_mp3_header_parser_xing_frame_count_exact_duration(tmp_path: Path) -> None:
    p = tmp_path / "c.mp3"
    frames = 1148  # 1148 * 1152 / 44100 = 29.98s
    side_info = b"\x00" * 32  # MPEG1 stereo
    xing = b"Xing" + (1).to_bytes(4, "big") + frames.to_bytes(4, "big") + b"\x00" * 4
    p.write_bytes(_mp3_frame_header() + side_info + xing + b"\x00" * 1000)
    r = H.probe_audio_header(p)
    assert r["ok"] and r["codec"] == "mp3"
    assert abs(r["duration_s"] - frames * 1152 / 44100) < 1e-9


def _atom(typ: bytes, content: bytes) -> bytes:
    return (8 + len(content)).to_bytes(4, "big") + typ + content


def _make_m4a(duration_units: int = 1323000, timescale: int = 44100, channels: int = 2, samplerate: int = 44100) -> bytes:
    mvhd_content = b"\x00\x00\x00\x00" + b"\x00" * 8 + timescale.to_bytes(4, "big") + duration_units.to_bytes(4, "big")
    mp4a_content = (
        b"\x00" * 6 + (1).to_bytes(2, "big")          # reserved + data_reference_index
        + b"\x00" * 2 + b"\x00" * 2 + b"\x00" * 4     # version + revision + vendor
        + channels.to_bytes(2, "big")                 # channelcount (entry content +16)
        + (16).to_bytes(2, "big") + b"\x00" * 4       # samplesize + pre_defined + reserved
        + (samplerate << 16).to_bytes(4, "big")       # samplerate 16.16 fixed (entry content +24)
    )
    mp4a_entry = (8 + len(mp4a_content)).to_bytes(4, "big") + b"mp4a" + mp4a_content
    stsd = _atom(b"stsd", b"\x00" * 4 + (1).to_bytes(4, "big") + mp4a_entry)
    moov = _atom(b"moov", _atom(b"mvhd", mvhd_content) + _atom(b"trak", _atom(b"mdia", _atom(b"minf", _atom(b"stbl", stsd)))))
    ftyp = _atom(b"ftyp", b"M4A " + b"\x00" * 4 + b"M4A mp42")
    return ftyp + moov


def test_m4a_header_parser_duration_codec_channels(tmp_path: Path) -> None:
    p = tmp_path / "a.m4a"
    p.write_bytes(_make_m4a())
    r = H.probe_audio_header(p)
    assert r["ok"] and r["codec"] == "aac"
    assert abs(r["duration_s"] - 1323000 / 44100) < 1e-9
    assert r["samplerate"] == 44100 and r["channels"] == 2
    assert r["brand"] == "M4A "


def test_probe_audio_header_unrecognized_container(tmp_path: Path) -> None:
    p = tmp_path / "garbage.bin"
    p.write_bytes(b"\x01\x02\x03\x04" * 100)
    r = H.probe_audio_header(p)
    assert not r["ok"] and r["error"] == "unrecognized_container"


def test_probe_audio_auto_falls_back_to_ffprobe_on_ambiguous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "garbage.bin"
    p.write_bytes(b"\x01\x02\x03\x04" * 100)
    calls = []

    def fake_ffprobe(path: Path, *, ffprobe_bin: str = "ffprobe") -> dict:
        calls.append(str(path))
        return {"ok": True, "duration_s": 30.0, "codec": "mp3", "samplerate": 44100, "channels": 2}

    monkeypatch.setattr(H, "probe_audio_duration", fake_ffprobe)
    r = H.probe_audio_auto(p)
    assert r["ok"] and r["verify_method"] == "ffprobe_fallback"
    assert len(calls) == 1


def test_probe_audio_auto_header_path_never_calls_ffprobe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "a.mp3"
    p.write_bytes(_mp3_frame_header() + b"\x00" * (479827 - 4))

    def boom(path: Path, *, ffprobe_bin: str = "ffprobe") -> dict:
        raise AssertionError("ffprobe must not be called when the header parses")

    monkeypatch.setattr(H, "probe_audio_duration", boom)
    r = H.probe_audio_auto(p)
    assert r["ok"] and r["verify_method"] == "header" and r["codec"] == "mp3"


def test_probe_audio_auto_force_ffprobe_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "a.mp3"
    p.write_bytes(_mp3_frame_header() + b"\x00" * (479827 - 4))
    calls = []

    def fake_ffprobe(path: Path, *, ffprobe_bin: str = "ffprobe") -> dict:
        calls.append(str(path))
        return {"ok": True, "duration_s": 29.99, "codec": "mp3", "samplerate": 44100, "channels": 2}

    monkeypatch.setattr(H, "probe_audio_duration", fake_ffprobe)
    r = H.probe_audio_auto(p, force_ffprobe=True)
    assert r["verify_method"] == "ffprobe" and len(calls) == 1


def test_accept_candidate_large_target_set_no_materialized_union(tmp_path: Path) -> None:
    """Regression: accept_keys must not materialize set(per_artist) | target_track_keys
    per candidate (measured 39.7 ms per 680k-element union -> gil convoy collapse)."""
    import time as _time

    ctx = _make_ctx(tmp_path)
    ctx.target_track_keys = {f"artist{i}||song{i}" for i in range(200000)}
    ctx.artist_track_keys = {"new artist": {"new artist||song x"}}
    base = {"source": "deezer_preview", "artist": "New Artist", "preview_url": "https://x/p.mp3"}

    t0 = _time.perf_counter()
    n = 300
    for i in range(n):
        cand = dict(base, title=f"Song {i}", deezer_track_id=str(i))
        H.accept_candidate(ctx, cand)
    dt = _time.perf_counter() - t0
    assert dt < 5.0, f"300 accept_candidate calls took {dt:.1f}s (materialized union regression)"

    # semantics preserved: per_artist member accepted
    assert H.accept_candidate(ctx, dict(base, title="Song X", deezer_track_id="x1")) is True
    # target_track_keys member accepted (artist without explicit track targets)
    assert H.accept_candidate(ctx, {"source": "deezer_preview", "artist": "Artist0", "title": "Song0",
                                    "preview_url": "https://x/p.mp3", "deezer_track_id": "y1"}) is True
    # outsider rejected
    assert H.accept_candidate(ctx, {"source": "deezer_preview", "artist": "Nobody", "title": "Nothing",
                                     "preview_url": "https://x/p.mp3", "deezer_track_id": "z1"}) is False


def _http_error(status: int) -> Exception:
    import requests

    resp = requests.Response()
    resp.status_code = status
    return requests.exceptions.HTTPError(f"http {status}", response=resp)


def test_is_retryable_dl_exc_classification() -> None:
    import requests

    exc_mod = requests.exceptions
    assert H._is_retryable_dl_exc(_http_error(429)) is True
    assert H._is_retryable_dl_exc(_http_error(500)) is True
    assert H._is_retryable_dl_exc(_http_error(503)) is True
    assert H._is_retryable_dl_exc(_http_error(404)) is False
    assert H._is_retryable_dl_exc(_http_error(403)) is False
    assert H._is_retryable_dl_exc(exc_mod.ConnectionError("reset")) is True
    assert H._is_retryable_dl_exc(exc_mod.Timeout("slow")) is True
    assert H._is_retryable_dl_exc(exc_mod.ChunkedEncodingError("bad chunk")) is True
    assert H._is_retryable_dl_exc(ValueError("nope")) is False
    assert H._is_http_status(_http_error(429), 429) is True
    assert H._is_http_status(_http_error(404), 429) is False
    assert H._is_http_status(ValueError("x"), 429) is False


def _fast_pacer_args() -> tuple[str, ...]:
    return (
        "--pacer-start-rate", "1000", "--pacer-max-rate", "1000", "--pacer-burst", "1000",
        "--pacer-cooldown-s", "0.05", "--pacer-clean-window-s", "0.05",
        "--dl-defer-delay-s", "0.05", "--dl-backoff-base-s", "0.01",
    )


def _make_dl_worker_ctx(tmp_path: Path, *extra_args: str) -> tuple[H.PipelineContext, H.PreviewShardPacker]:
    drive = _FakeDrive()
    stats = H.HarvesterStats()
    work = tmp_path / "work"
    packer = H.PreviewShardPacker(
        work, drive, "folder", shard_index=0, target_shard_bytes=1 << 20,
        min_free_disk_gib=0.0, stats=stats, upload_workers=1,
    )
    ctx = _make_ctx(tmp_path, *_fast_pacer_args(), *extra_args, resolve_only=False)
    ctx.packer = packer
    ctx.stats = stats
    ctx.probe_fn = lambda path: {"ok": True, "duration_s": 30.0, "codec": "mp3", "samplerate": 44100, "channels": 2}
    return ctx, packer


def _dl_cand(url: str = "https://cdnt-preview.dzcdn.net/api/1/p0.mp3") -> dict:
    return {
        "source": "deezer_preview", "artist": "Alpha", "title": "Song 0",
        "preview_url": url, "deezer_track_id": "t0", "duration_s": 30.0,
        "candidate_id": "deezer_preview:t0",
    }


def _run_worker_and_requeue(ctx: H.PipelineContext, packer: H.PreviewShardPacker, rounds: int = 2) -> None:
    """Run download_worker + defer_requeue_worker alternately until queues drain."""
    import threading as _th

    ctx.producers_done.set()
    for _ in range(rounds):
        H.download_worker(ctx, 0)
        t = _th.Thread(target=H.defer_requeue_worker, args=(ctx,), daemon=True)
        t.start()
        t.join(timeout=10.0)
        assert not t.is_alive()
    H.download_worker(ctx, 0)


def test_download_worker_defers_429_then_succeeds_on_reoffer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(H.random, "uniform", lambda a, b: 0.0)
    ctx, packer = _make_dl_worker_ctx(tmp_path, "--dl-max-defers", "3")
    calls = {"n": 0}

    def flaky_download(sess: object, url: str, dest: Path, *, timeout_s: float = 60.0, max_bytes: int = 0) -> tuple[int, float]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _http_error(429)
        dest.write_bytes(b"\xab" * 2048)
        return 2048, 0.001

    ctx.download_fn = flaky_download
    assert H._offer(ctx, ctx.dl_q, ctx.dl_tracker, _dl_cand())
    try:
        _run_worker_and_requeue(ctx, packer)
    finally:
        packer.close()
    assert calls["n"] == 2
    assert ctx.stats.dl_deferred == 1
    assert ctx.stats.tracks_err == 0
    assert ctx.stats.tracks_ok_deezer == 1
    assert ctx.defer_tracker.pending == 0
    assert ctx.dl_tracker.pending == 0


def test_download_worker_429_defer_budget_exhausted_counts_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(H.random, "uniform", lambda a, b: 0.0)
    ctx, packer = _make_dl_worker_ctx(tmp_path, "--dl-max-defers", "1")

    def always_429(sess: object, url: str, dest: Path, *, timeout_s: float = 60.0, max_bytes: int = 0) -> tuple[int, float]:
        raise _http_error(429)

    ctx.download_fn = always_429
    assert H._offer(ctx, ctx.dl_q, ctx.dl_tracker, _dl_cand())
    try:
        _run_worker_and_requeue(ctx, packer, rounds=3)
    finally:
        packer.close()
    assert ctx.stats.dl_deferred == 1
    assert ctx.stats.tracks_err == 1
    assert ctx.stats.tracks_ok_deezer == 0
    assert not list(ctx.tmp_dir.glob("w0_*"))  # partial file cleaned up


def test_download_worker_retries_non429_transient_immediately(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    monkeypatch.setattr(H.random, "uniform", lambda a, b: 0.0)
    ctx, packer = _make_dl_worker_ctx(tmp_path, "--dl-max-attempts", "3")
    calls = {"n": 0}

    def flaky_reset(sess: object, url: str, dest: Path, *, timeout_s: float = 60.0, max_bytes: int = 0) -> tuple[int, float]:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise requests.exceptions.ConnectionError("reset")
        dest.write_bytes(b"\xab" * 2048)
        return 2048, 0.001

    ctx.download_fn = flaky_reset
    assert H._offer(ctx, ctx.dl_q, ctx.dl_tracker, _dl_cand())
    try:
        _run_worker_and_requeue(ctx, packer, rounds=1)
    finally:
        packer.close()
    assert calls["n"] == 3
    assert ctx.stats.dl_retries == 2
    assert ctx.stats.dl_deferred == 0
    assert ctx.stats.tracks_err == 0
    assert ctx.stats.tracks_ok_deezer == 1


def test_download_worker_does_not_retry_permanent_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(H.random, "uniform", lambda a, b: 0.0)
    ctx, packer = _make_dl_worker_ctx(tmp_path, "--dl-max-attempts", "4")
    calls = {"n": 0}

    def always_404(sess: object, url: str, dest: Path, *, timeout_s: float = 60.0, max_bytes: int = 0) -> tuple[int, float]:
        calls["n"] += 1
        raise _http_error(404)

    ctx.download_fn = always_404
    assert H._offer(ctx, ctx.dl_q, ctx.dl_tracker, _dl_cand())
    try:
        _run_worker_and_requeue(ctx, packer, rounds=1)
    finally:
        packer.close()
    assert calls["n"] == 1
    assert ctx.stats.dl_retries == 0
    assert ctx.stats.dl_deferred == 0
    assert ctx.stats.tracks_err == 1


def test_aimd_pacer_multiplicative_decrease_and_cooldown() -> None:
    import threading as _th
    import time as _time

    pacer = H.AIMDPacer(start_rate=8.0, max_rate=24.0, min_rate=1.0, burst=4.0,
                        cooldown_s=30.0, clean_window_s=15.0, additive_step=1.0)
    stop = _th.Event()
    rate, cd, n429 = pacer.snapshot()
    assert rate == 8.0 and cd == 0.0 and n429 == 0
    pacer.on_429()
    rate, cd, n429 = pacer.snapshot()
    assert rate == 4.0 and n429 == 1
    assert 29.0 < cd <= 30.0
    # acquire blocks through the cooldown, then fails fast once stop is set
    stop.set()
    t0 = _time.monotonic()
    assert pacer.acquire(stop) is False
    assert _time.monotonic() - t0 < 2.0


def test_aimd_pacer_additive_ramp_on_clean_window() -> None:
    import threading as _th
    import time as _time

    pacer = H.AIMDPacer(start_rate=5.0, max_rate=24.0, min_rate=1.0, burst=100.0,
                        cooldown_s=0.05, clean_window_s=0.05, additive_step=2.0)
    stop = _th.Event()
    _time.sleep(0.12)
    assert pacer.acquire(stop) is True
    rate, _cd, _n = pacer.snapshot()
    assert rate > 5.0, f"expected additive ramp, got rate={rate}"


def test_aimd_pacer_token_bucket_bounds_rate() -> None:
    import threading as _th
    import time as _time

    pacer = H.AIMDPacer(start_rate=5.0, max_rate=24.0, min_rate=1.0, burst=2.0,
                        cooldown_s=10.0, clean_window_s=1000.0, additive_step=1.0)
    stop = _th.Event()
    assert pacer.acquire(stop) is True
    assert pacer.acquire(stop) is True
    t0 = _time.monotonic()
    assert pacer.acquire(stop) is True  # third token must wait for refill (~0.2s at 5/s)
    assert _time.monotonic() - t0 >= 0.15


def test_accept_candidate_early_resume_skip(tmp_path: Path) -> None:
    """Already-uploaded candidates must be skipped at accept time (no re-download)."""
    ctx, packer = _make_dl_worker_ctx(tmp_path)
    try:
        ctx.target_artist_keys.add("alpha")
        packer.completed_ids.add("deezer_preview:t0")
        done = _dl_cand()
        assert H.accept_candidate(ctx, dict(done)) is False
        assert ctx.stats.tracks_skip_resume == 1
        assert ctx.dl_q.empty()
        # a fresh candidate is still accepted and offered for download
        fresh = _dl_cand(url="https://cdnt-preview.dzcdn.net/api/1/p1.mp3")
        fresh["deezer_track_id"] = "t1"
        fresh["candidate_id"] = "deezer_preview:t1"
        fresh["title"] = "Song 1"
        assert H.accept_candidate(ctx, fresh) is True
        assert ctx.dl_q.qsize() == 1
        assert ctx.dl_tracker.pending == 1
        ctx.dl_q.get()
        ctx.dl_q.task_done()
        ctx.dl_tracker.done()
    finally:
        packer.close()


# ---------------------------------------------------------------------------
# run 3: pure-itunes mode, decoupled partitioning, cross-shard resume seeding,
# itunes aimd api pacer
# ---------------------------------------------------------------------------


def test_parse_args_run3_flags(tmp_path: Path) -> None:
    args = H.parse_args([
        "--targets", str(tmp_path / "t.zst"),
        "--shard-index", "1", "--partition-index", "0", "--num-partitions", "2",
        "--resume-from-shards", "0",
        "--disable-deezer", "--itunes-aimd",
        "--itunes-req-per-s", "0.7", "--itunes-bucket-capacity", "1.0",
    ])
    assert args.shard_index == 1
    assert args.partition_index == 0
    assert args.num_partitions == 2
    assert args.resume_from_shards == "0"
    assert args.disable_deezer is True
    assert args.itunes_aimd is True
    assert args.itunes_req_per_s == 0.7
    # defaults keep prior behavior
    d = H.parse_args(["--targets", "x"])
    assert d.partition_index is None and d.num_partitions is None
    assert d.disable_deezer is False and d.itunes_aimd is False
    assert d.resume_from_shards == ""


def test_partition_targets_decoupled_index_matches_shard_index_math() -> None:
    """partition index is independent of the drive shard filename index."""
    rows = [{"target_key": f"k{i}", "norm_artist": f"a{i}"} for i in range(200)]
    p0 = H.partition_targets(rows, shard_index=0, num_shards=2)
    p1 = H.partition_targets(rows, shard_index=1, num_shards=2)
    assert p0 and p1
    assert {r["target_key"] for r in p0}.isdisjoint({r["target_key"] for r in p1})
    assert len(p0) + len(p1) == len(rows)


def test_partition_targets_keeps_artist_rows_with_their_track_rows() -> None:
    """artist-consistent partitioning: an artist row and its track rows co-locate."""
    rows = []
    for i in range(50):
        rows.append({"record_type": "artist_target", "norm_artist": f"artist {i}", "target_key": f"artist {i}"})
        for j in range(3):
            rows.append({"record_type": "track", "norm_artist": f"artist {i}",
                         "target_key": f"artist {i}||song {j}"})
    for side in (0, 1):
        part = H.partition_targets(rows, shard_index=side, num_shards=2)
        artists = {r["norm_artist"] for r in part if r["record_type"] == "artist_target"}
        track_artists = {r["norm_artist"] for r in part if r["record_type"] == "track"}
        assert track_artists <= artists, f"side {side}: track rows without their artist row"


def test_disable_deezer_accept_drops_dzcdn_before_seen_keys(tmp_path: Path) -> None:
    ctx, packer = _make_dl_worker_ctx(tmp_path, "--disable-deezer")
    try:
        ctx.target_artist_keys.add("alpha")
        dz = _dl_cand()  # dzcdn url
        assert H.accept_candidate(ctx, dict(dz)) is False
        assert ctx.stats.tracks_skip_deezer_disabled == 1
        assert ctx.dl_q.empty()
        assert not ctx.seen_keys  # dropped before dedup: an itunes twin is still eligible
        # apple cdn candidate for the same track is still accepted
        it = _dl_cand(url="https://audio-ssl.itunes.apple.com/x/p.m4a")
        it["source"] = "itunes_preview"
        assert H.accept_candidate(ctx, it) is True
        assert ctx.dl_q.qsize() == 1
        ctx.dl_q.get()
        ctx.dl_q.task_done()
        ctx.dl_tracker.done()
    finally:
        packer.close()


def test_disable_deezer_producer_feeds_only_itunes_queue(tmp_path: Path) -> None:
    import threading as _th
    import time as _time

    ctx = _make_ctx(tmp_path, "--disable-deezer")
    ctx.artist_rows = [{"record_type": "artist_target", "artist": "Alpha", "norm_artist": "alpha"}]
    t = _th.Thread(target=H.producer, args=(ctx,), daemon=True)
    t.start()
    deadline = _time.monotonic() + 5.0
    while ctx.it_task_q.empty() and _time.monotonic() < deadline:
        _time.sleep(0.01)
    assert not ctx.it_task_q.empty()
    assert ctx.task_q.empty()
    ctx.stop.set()
    t.join(timeout=5.0)
    assert not t.is_alive()


def test_run_pipeline_disable_deezer_starts_no_deezer_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"dz": 0, "it": 0}

    def fake_dz(ctx: H.PipelineContext, wid: int) -> None:
        called["dz"] += 1

    def fake_it(ctx: H.PipelineContext, wid: int) -> None:
        called["it"] += 1

    monkeypatch.setattr(H, "deezer_resolver_worker", fake_dz)
    monkeypatch.setattr(H, "itunes_resolver_worker", fake_it)
    ctx = _make_ctx(tmp_path, "--disable-deezer", "--deezer-workers", "3", "--itunes-workers", "2")
    H.run_pipeline(ctx)
    assert called["dz"] == 0
    assert called["it"] == 2
    # without the flag the deezer pool starts as before
    called["dz"] = called["it"] = 0
    ctx2 = _make_ctx(tmp_path, "--deezer-workers", "3", "--itunes-workers", "2")
    H.run_pipeline(ctx2)
    assert called["dz"] == 3
    assert called["it"] == 2


def test_resume_from_shards_seeds_ids_without_advancing_part_idx(tmp_path: Path) -> None:
    drive = _FakeDrive()
    tar0 = "wave0_preview_shard_0000_0003.tar"
    drive.files[tar0] = b"fake-tar-bytes"
    drive.files[tar0 + ".json"] = json.dumps({
        "completed_candidate_ids": ["itunes_preview:1", "itunes_preview:2"],
    }).encode()
    # fail-closed pairing: an orphaned sidecar (no matching .tar) is never trusted
    drive.files["wave0_preview_shard_0000_0009.tar.json"] = json.dumps({
        "completed_candidate_ids": ["itunes_preview:orphan"],
    }).encode()
    work = tmp_path / "work"
    packer = H.PreviewShardPacker(
        work, drive, "folder", shard_index=1, resume_from_shards=(0,),
        target_shard_bytes=1 << 20, min_free_disk_gib=0.0, upload_workers=1,
    )
    added = packer.sync_resume_from_drive()
    assert added == 2
    assert packer.completed_ids == {"itunes_preview:1", "itunes_preview:2"}
    assert packer.part_idx == 0  # seed sidecars must not move this shard's filename counter
    packer.close()
    # own-shard sidecar still advances part_idx and merges ids
    drive.files["wave0_preview_shard_0001_0005.tar"] = b"x"
    drive.files["wave0_preview_shard_0001_0005.tar.json"] = json.dumps({
        "completed_candidate_ids": ["itunes_preview:9"],
    }).encode()
    packer2 = H.PreviewShardPacker(
        work, drive, "folder", shard_index=1, resume_from_shards=(0,),
        target_shard_bytes=1 << 20, min_free_disk_gib=0.0, upload_workers=1,
    )
    added2 = packer2.sync_resume_from_drive()
    assert added2 == 1
    assert packer2.part_idx == 6
    assert "itunes_preview:9" in packer2.completed_ids
    packer2.close()


def test_itunes_pacer_disabled_by_default(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    assert ctx.itunes_pacer is None


def test_itunes_aimd_pacer_wiring_halves_rate_on_429(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, "--itunes-aimd", "--itunes-req-per-s", "0.7",
                    "--itunes-bucket-capacity", "1.0", "--itunes-pacer-min-rate", "0.2",
                    "--itunes-pacer-cooldown-s", "60")
    assert ctx.itunes_pacer is not None
    rate, _cd, n = ctx.itunes_pacer.snapshot()
    assert rate == 0.7 and n == 0
    sess = _FakeSession([_FakeResp(429, None)])
    c = H.SessionJsonClient(session=sess, pacer=ctx.itunes_pacer, stop_event=ctx.stop,
                            on_429=ctx.itunes_pacer.on_429, max_retries=1)
    with pytest.raises(H.ApiError):
        c.get_json("https://itunes.apple.com/search?term=x")
    rate2, cd2, n2 = ctx.itunes_pacer.snapshot()
    assert n2 == 1
    assert rate2 == pytest.approx(0.35)  # multiplicative decrease, above the 0.2 floor
    assert cd2 > 0.0
    assert c.n_429 == 1


def test_session_client_pacer_acquire_interrupted_on_stop(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, "--itunes-aimd", "--itunes-req-per-s", "0.7",
                    "--itunes-bucket-capacity", "1.0", "--itunes-pacer-cooldown-s", "60")
    assert ctx.itunes_pacer is not None
    ctx.itunes_pacer.on_429()  # zeroes tokens + 60s cooldown
    ctx.stop.set()
    c = H.SessionJsonClient(session=_FakeSession([_FakeResp(200, {})]), pacer=ctx.itunes_pacer,
                            stop_event=ctx.stop, on_429=ctx.itunes_pacer.on_429)
    with pytest.raises(H.ApiError):
        c.get_json("https://x/y")
