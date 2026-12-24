"""Deterministic adversarial unit tests for Wave 0.3 Multi-Source Taste Packer & ZeroLeakageBlocklist."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from build_shards_4096_v2 import (  # noqa: E402
    CAUSAL_HISTORY_KEYS,
    TARGET_SUPERVISION_KEYS,
    V1_ARRAY_FILES,
    build_causal_history_completion,
)
from eigenrhythm.data.zero_leakage_blocklist import (  # noqa: E402
    AUDIT_ID_FIELDS,
    MB_SPECIAL_PURPOSE_ARTIST_MBIDS,
    ZeroLeakageBlocklist,
    ZeroLeakageViolationError,
    canonical_catalog_meta,
)
from eigenrhythm.data.zstd_fast import decompress_zstd  # noqa: E402
from pack_mega_taste_graph import _save_chunk_npz, merge_chunks_streaming  # noqa: E402
from pack_multi_source_taste_v2 import (  # noqa: E402
    SOURCE_LB,
    SOURCE_MLHD,
    SOURCE_MPD,
    _parse_feedback_score,
    _write_csr_and_v2_signals,
    build_or_load_canonical_mbid_map,
    build_or_load_msid_mbid_map,
    collapse_double_scrobbles_arrays,
    compute_graded_engagement_v2,
    is_bot_or_spam_user,
    resolve_causal_feedback_for_event,
    stream_lb_feedback_dump,
)
from train_tastexfmr_causal22k import Causal22kDataset  # noqa: E402


def _make_synthetic_blocklist() -> ZeroLeakageBlocklist:
    bl = ZeroLeakageBlocklist()
    bl.add_blocked_user(username="EvalUser_Alpha", mpd_pid=424242, mpd_slice="data/mpd.slice.2000-2999.json")
    bl.add_blocked_user(user_hash=b"\x01" * 12)
    bl.add_blocked_track_meta(
        {
            "deezer_track_id": "999001",
            "deezer_artist_id": "888001",
            "recording_mbid": "11111111-1111-1111-1111-111111111111",
            "artist_mbid": "22222222-2222-2222-2222-222222222222",
            "artist": "The Eval Band",
            "title": "Hidden Track",
        }
    )
    bl.add_blocked_track_meta({"artist": "Bill Laurance Trio", "title": "Swag Times"})
    bl.final_test_artist_ids.add(7777)
    bl.final_test_track_indices.add(6666)
    return bl


def test_zero_leakage_blocklist_catches_every_leak_vector() -> None:
    bl = _make_synthetic_blocklist()

    # 1. Username raw & normalized
    assert bl.is_user_blocked(username="EvalUser_Alpha")[0]
    assert bl.is_user_blocked(username="  evaluser_alpha  ")[0]
    assert not bl.is_user_blocked(username="CleanTrainUser_99")[0]

    # 2. User hash
    assert bl.is_user_blocked(user_hash=b"\x01" * 12)[0]
    assert not bl.is_user_blocked(user_hash=b"\x02" * 12)[0]

    # 3. Sealed MPD PID & sealed MPD slice
    assert bl.is_user_blocked(mpd_pid=424242)[0]
    assert not bl.is_user_blocked(mpd_pid=999999)[0]
    assert bl.is_user_blocked(mpd_slice="data/mpd.slice.2000-2999.json")[0]
    assert bl.is_user_blocked(mpd_slice="mpd.slice.2000-2999.json")[0]
    assert not bl.is_user_blocked(mpd_slice="data/mpd.slice.500000-500999.json")[0]

    # 4. Every one of the 7 track/artist ID fields + ensemble base + final_test
    vectors = [
        {"deezer_track_id": "999001"},
        {"deezer_artist_id": "888001"},
        {"recording_mbid": "11111111-1111-1111-1111-111111111111"},
        {"artist_mbid": "22222222-2222-2222-2222-222222222222"},
        {"artist": "the eval band", "title": "Completely Different Song"},
        {"artist": "EvAlBaNd", "title": "Another Song"},  # art_coll match ("evalband")
        {"artist": "Bill Laurance Quartet", "title": "Other"},  # ensemble base ("bill laurance")
    ]
    for vec in vectors:
        blocked, reason = bl.is_track_blocked(meta=vec)
        assert blocked, f"Failed to block leak vector: {vec}"
        assert reason

    assert bl.is_track_blocked(artist_id=7777)[0]
    assert bl.is_track_blocked(track_idx=6666)[0]

    # Clean track must pass
    clean_blocked, _ = bl.is_track_blocked(
        track_idx=10,
        artist_id=10,
        meta={
            "deezer_track_id": "12345",
            "deezer_artist_id": "54321",
            "recording_mbid": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            "artist_mbid": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
            "artist": "Totally Clean Artist",
            "title": "Clean Song",
        },
    )
    assert not clean_blocked


def test_audit_packed_shards_fails_closed_on_any_mutant_leak() -> None:
    bl = _make_synthetic_blocklist()
    clean_meta = {
        0: canonical_catalog_meta(
            {
                "deezer_track_id": "101",
                "deezer_artist_id": "201",
                "recording_mbid": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                "artist_mbid": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
                "artist": "Clean Artist One",
                "title": "Track One",
            }
        ),
        1: canonical_catalog_meta(
            {
                "deezer_track_id": "999001",  # leaked deezer_track_id!
                "artist": "Clean Artist Two",
                "title": "Track Two",
            }
        ),
    }

    # Clean audit passes
    rep = bl.audit_packed_shards(
        kept_track_indices=[0],
        cat_meta_by_idx=clean_meta,
        kept_artist_ids=[10],
        kept_usernames=["clean_user_1"],
        kept_user_hashes=[b"\x02" * 12],
        kept_mpd_pids=[12345],
        kept_mpd_slices=["data/mpd.slice.500000-500999.json"],
        raise_on_violation=True,
    )
    assert rep["zero_overlap_verified"] is True
    assert rep["total_violations"] == 0
    for k in AUDIT_ID_FIELDS:
        assert rep["global_id_field_overlaps"][k] == 0

    # Mutant 1: leaked track
    with pytest.raises(ZeroLeakageViolationError):
        bl.audit_packed_shards(kept_track_indices=[0, 1], cat_meta_by_idx=clean_meta)

    # Mutant 2: leaked username
    with pytest.raises(ZeroLeakageViolationError):
        bl.audit_packed_shards(
            kept_track_indices=[0],
            cat_meta_by_idx=clean_meta,
            kept_usernames=["evaluser_alpha"],
        )

    # Mutant 3: leaked sealed MPD PID
    with pytest.raises(ZeroLeakageViolationError):
        bl.audit_packed_shards(
            kept_track_indices=[0],
            cat_meta_by_idx=clean_meta,
            kept_mpd_pids=[424242],
        )

    # Mutant 4: leaked final_test artist
    with pytest.raises(ZeroLeakageViolationError):
        bl.audit_packed_shards(
            kept_track_indices=[0],
            cat_meta_by_idx=clean_meta,
            kept_artist_ids=[7777],
        )


def test_graded_engagement_strict_causality_and_signals() -> None:
    # Build a 65-event sequence spanning >100 days with:
    # - Track 10 played 3 times across 2 sessions >=24h apart -> sticky on 3rd play ONLY
    # - Track 20 played once at t=0, never replayed -> one_and_done on train, 0 on val
    # - Track 30 rapidly skipped (dt_next = 25s within session) -> rapid_advance_skip_flag=1
    # - Track 40 explicit hate (-1) -> completion_v2=0.0, engagement_tier=-2
    # - Track 50 explicit love (+1) -> completion_v2=1.0, engagement_tier=2
    t0 = 1_700_000_000
    items = [20, 10, 10, 30, 40, 50, 10]
    arts = [2, 1, 1, 3, 4, 5, 1]
    ts = [
        t0,
        t0 + 200,
        t0 + 400,            # 2nd play of track 10 (same session) -> NOT sticky
        t0 + 600,            # track 30
        t0 + 625,            # 25s later -> track 30 is rapid advance skip!
        t0 + 1000,           # track 50 explicit love
        t0 + 90_000,         # >24h later, 3rd play of track 10 across 2 sessions -> STICKY!
    ]
    fb = [0, 0, 0, 0, -1, 1, 0]
    # Append 55 more filler plays over 100 days so track 20 qualifies as one_and_done
    for k in range(55):
        items.append(100 + k)
        arts.append(100 + k)
        ts.append(t0 + 100_000 + k * 200_000)  # ~127 days total
        fb.append(0)

    items_a = np.array(items, dtype=np.int32)
    arts_a = np.array(arts, dtype=np.int32)
    ts_a = np.array(ts, dtype=np.int64)
    src_a = np.full(len(items), SOURCE_LB, dtype=np.uint8)
    fb_a = np.array(fb, dtype=np.int8)

    sig_train = compute_graded_engagement_v2(items_a, arts_a, ts_a, src_a, fb_a, is_train=True)
    sig_val = compute_graded_engagement_v2(items_a, arts_a, ts_a, src_a, fb_a, is_train=False)

    # Check play_count_prior (strictly causal: 0, 1, 2 for track 10)
    assert sig_train["play_count_prior"][1] == 0
    assert sig_train["play_count_prior"][2] == 1
    assert sig_train["play_count_prior"][6] == 2

    # Check sticky_flag: 0 on 1st & 2nd play, 1 on 3rd play (>=2 sessions & >=24h)
    assert sig_train["sticky_flag"][1] == 0
    assert sig_train["sticky_flag"][2] == 0
    assert sig_train["sticky_flag"][6] == 1

    # Check strictly causal rapid_advance_skip_flag (prev_is_skip_proxy) vs target label
    assert sig_train["target_rapid_advance_skip_flag"][3] == 1
    assert sig_train["rapid_advance_skip_flag"][3] == 0
    assert sig_train["rapid_advance_skip_flag"][4] == 1
    assert sig_train["prev_is_skip_proxy"][3] == 0
    assert sig_train["prev_is_skip_proxy"][4] == 1

    # Check explicit hate (-1) & love (+1)
    assert float(sig_train["completion_v2"][4]) == 0.0
    assert int(sig_train["engagement_tier"][4]) == -2
    assert float(sig_train["completion_v2"][5]) == 1.0
    assert int(sig_train["engagement_tier"][5]) == 2

    # Check one_and_done_flag: 1 on train for track 20, strictly 0 everywhere on val!
    assert sig_train["one_and_done_flag"][0] == 1
    assert int(sig_val["one_and_done_flag"].sum()) == 0
    assert int(sig_val["is_one_and_done_90d_target"].sum()) == 0

    # CAUSALITY MUTANT: perturb everything after t_cut = 5 and assert ZERO diff on all causal keys <= 5
    t_cut = 5
    items_mut = items_a.copy()
    arts_mut = arts_a.copy()
    ts_mut = ts_a.copy()
    fb_mut = fb_a.copy()
    items_mut[t_cut + 1 :] = 20  # replay track 20 fifty times in the future!
    arts_mut[t_cut + 1 :] = 2
    ts_mut[t_cut + 1 :] = ts_a[t_cut] + np.arange(1, len(items) - t_cut, dtype=np.int64) * 15
    fb_mut[t_cut + 1 :] = -1

    sig_mut = compute_graded_engagement_v2(items_mut, arts_mut, ts_mut, src_a, fb_mut, is_train=True)
    causal_keys = list(CAUSAL_HISTORY_KEYS) + [
        "play_count_prior",
        "sticky_flag",
        "rapid_advance_skip_flag",
    ]
    for k in causal_keys:
        np.testing.assert_array_equal(
            sig_train[k][: t_cut + 1],
            sig_mut[k][: t_cut + 1],
            err_msg=f"CAUSALITY LEAK in {k} at <= {t_cut}",
        )

    # Explicit feedback causality: future fb_ts > ts[t] must NOT overwrite earlier history at t
    assert resolve_causal_feedback_for_event(ts_event=1000, fb_entry=(-1, 2000)) == 0
    assert resolve_causal_feedback_for_event(ts_event=1999, fb_entry=(1, 2000)) == 0
    assert resolve_causal_feedback_for_event(ts_event=2000, fb_entry=(-1, 2000)) == -1
    assert resolve_causal_feedback_for_event(ts_event=2500, fb_entry=(1, 2000)) == 1
    assert resolve_causal_feedback_for_event(ts_event=1000, fb_entry=(-1, 0)) == 0
    assert resolve_causal_feedback_for_event(ts_event=1000, fb_entry=(-1, -1)) == 0


def test_mpd_playlist_disables_sequential_skip_and_sticky() -> None:
    assert _parse_feedback_score("hate") == -1
    assert _parse_feedback_score("dislike") == -1
    assert _parse_feedback_score("bad_recommendation") == -1
    assert _parse_feedback_score(-1) == -1
    assert _parse_feedback_score("love") == 1
    assert _parse_feedback_score("like") == 1
    assert _parse_feedback_score(1) == 1
    assert _parse_feedback_score("neutral") == 0
    assert _parse_feedback_score(None) == 0

    items = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    arts = np.array([10, 20, 30, 40, 50], dtype=np.int32)
    ts = np.full(5, 1_700_000_000, dtype=np.int64)
    src = np.full(5, SOURCE_MPD, dtype=np.uint8)
    sig = compute_graded_engagement_v2(items, arts, ts, src, is_train=True)
    assert int(sig["sticky_flag"].sum()) == 0
    assert int(sig["rapid_advance_skip_flag"].sum()) == 0
    assert int(sig["one_and_done_flag"].sum()) == 0


def test_shard_parity_with_shards_4096_v2_loader(tmp_path: Path) -> None:
    # 2 users: 1 train (LB + MLHD), 1 val (LB)
    u_ptr = np.array([0, 5, 9], dtype=np.int64)
    u_split = np.array([0, 1], dtype=np.uint8)
    u_hash = np.zeros((2, 12), dtype=np.uint8)
    item_idx = np.array([1, 2, 1, 3, 1, 10, 11, 12, 13], dtype=np.int32)
    artist_id = np.array([1, 2, 1, 3, 1, 10, 11, 12, 13], dtype=np.int32)
    timestamp = np.array(
        [1000, 1200, 90000, 90200, 180000, 2000, 2030, 2500, 5000], dtype=np.int64
    )
    delta_prev_sec = np.array([0, 200, 88800, 200, 89800, 0, 30, 470, 2500], dtype=np.float32)
    session_boundary = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
    completion = np.full(9, 0.7598, dtype=np.float16)
    source_id = np.array([SOURCE_LB, SOURCE_LB, SOURCE_MLHD, SOURCE_MLHD, SOURCE_MLHD, SOURCE_LB, SOURCE_LB, SOURCE_LB, SOURCE_LB], dtype=np.uint8)
    explicit_feedback = np.array([0, -1, 0, 1, 0, 0, 0, 0, 0], dtype=np.int8)

    agg = _write_csr_and_v2_signals(
        tmp_path,
        u_ptr=u_ptr,
        u_split=u_split,
        u_hash=u_hash,
        item_idx=item_idx,
        artist_id=artist_id,
        timestamp=timestamp,
        delta_prev_sec=delta_prev_sec,
        session_boundary=session_boundary,
        completion=completion,
        source_id=source_id,
        explicit_feedback=explicit_feedback,
    )
    assert agg["explicit_hate_events"] == 1
    assert agg["explicit_love_events"] == 1
    assert agg["sticky_events"] == 1
    assert agg["val_one_and_done_zero_verified"] is True

    # Verify 100% of shards_4096_v2 files + Wave 0.3 files exist and match lengths/finiteness
    expected_v2 = (
        list(V1_ARRAY_FILES)
        + [f"{k}.npy" for k in CAUSAL_HISTORY_KEYS]
        + [f"{k}.npy" for k in TARGET_SUPERVISION_KEYS]
        + [
            "source_id.npy",
            "explicit_feedback.npy",
            "play_count_prior.npy",
            "sticky_flag.npy",
            "one_and_done_flag.npy",
            "rapid_advance_skip_flag.npy",
            "target_rapid_advance_skip_flag.npy",
        ]
    )
    for fname in expected_v2:
        p = tmp_path / fname
        assert p.is_file(), f"Missing expected shard file: {fname}"
        arr = np.load(p, mmap_mode="r")
        if np.issubdtype(arr.dtype, np.floating):
            assert np.all(np.isfinite(arr)), f"Non-finite values in {fname}"

    # Verify causal history completion helper parity
    comp_v2 = np.load(tmp_path / "completion_v2.npy")
    ccomp_v2 = np.load(tmp_path / "causal_completion_v2.npy")
    hist_comp = build_causal_history_completion(comp_v2[:5], ccomp_v2[:5])
    assert hist_comp.shape == (5,)
    assert float(hist_comp[1]) == 0.0  # explicit hate preserved


def test_real_data_ro_blocklist_smoke() -> None:
    """Read-only (?mode=ro) smoke test against local data/ when present."""
    main_data = Path("/home/q/Development/Projects/music-discovery/data")
    if not (main_data / "bench_p6/corpus.sqlite").is_file():
        pytest.skip("Local data/ not present in this environment")

    bl = ZeroLeakageBlocklist.from_data_dir(
        main_data,
        require_sealed_mpd=True,
        require_s2026_final_test=False,
    )
    assert len(bl.blocked_mpd_pids) >= 3000
    assert len(bl.blocked_usernames_norm) >= 1900
    assert len(bl.blocked_art_norm) >= 10000

    # Synthetic clean track audited against real production blocklist -> 0 violations
    clean_meta = {
        0: canonical_catalog_meta(
            {
                "deezer_track_id": "999999999999",
                "artist": "Zz_Nonexistent_Synthetic_Artist_Wave03",
                "title": "Zz_Nonexistent_Synthetic_Track_Wave03",
            }
        )
    }
    rep = bl.audit_packed_shards(
        kept_track_indices=[0],
        cat_meta_by_idx=clean_meta,
        kept_usernames=["zz_nonexistent_user_wave03"],
        kept_mpd_pids=[999_999_999],
        raise_on_violation=True,
    )
    assert rep["zero_overlap_verified"] is True
    assert rep["total_violations"] == 0


def test_fail_closed_missing_and_empty_eval_artifacts(tmp_path: Path) -> None:
    """Fix #1: fail-closed raises on missing/empty eval files and lb_dir=None with require_s2026_final_test."""
    # Missing required eval files raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        ZeroLeakageBlocklist.from_data_dir(tmp_path, require_sealed_mpd=True)

    # Create minimal required files but leave lb_dir=None with require_s2026_final_test=True
    (tmp_path / "library.db").write_bytes(b"")
    (tmp_path / "bench_p6").mkdir()
    (tmp_path / "bench_p6/fast_pack_p6f.npz").write_bytes(b"")
    (tmp_path / "wave3_dataprep").mkdir()
    (tmp_path / "wave3_dataprep/wave3_blocklist.json").write_text("{}", encoding="utf-8")
    (tmp_path / "wave4_expansion").mkdir()
    (tmp_path / "wave4_expansion/wave4_blocklist.json").write_text("{}", encoding="utf-8")
    (tmp_path / "academic_suite/spotify_mpd_sealed").mkdir(parents=True)
    (tmp_path / "academic_suite/spotify_mpd_sealed/sealed_mpd_split.npz").write_bytes(b"")
    (tmp_path / "academic_suite/spotify_mpd_sealed/sealed_mpd_manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="require_s2026_final_test"):
        ZeroLeakageBlocklist.from_data_dir(
            tmp_path, lb_dir=None, require_sealed_mpd=True, require_s2026_final_test=True
        )

    # Empty SQLite users/catalog_tracks table must fail closed with ValueError
    from eigenrhythm.data.zero_leakage_blocklist import _load_sqlite_eval_suite_meta

    empty_db = tmp_path / "empty_corpus.sqlite"
    con = sqlite3.connect(empty_db)
    con.execute("CREATE TABLE users (user_name TEXT)")
    con.execute("CREATE TABLE catalog_tracks (artist TEXT, title TEXT)")
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="empty users"):
        _load_sqlite_eval_suite_meta(empty_db)


def test_blocked_recording_mbid_scrubbed_on_cached_json_reload(tmp_path: Path) -> None:
    """Fix #2: blocked recording_mbids (incl. c1bf99f1-...) are scrubbed on cached JSON reload and rewritten."""
    blocked_mbid = "c1bf99f1-1893-4e96-8473-b07158df5978"
    clean_mbid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    cache_path = tmp_path / "canonical_mbid_to_catalog_idx.json"
    cache_path.write_text(json.dumps({blocked_mbid: 42, clean_mbid: 99}), encoding="utf-8")

    loaded = build_or_load_canonical_mbid_map(
        cache_path,
        art_title_norm_to_idx={},
        art_title_coll_to_idx={},
        blocked_recording_mbids={blocked_mbid},
        skip_download=True,
    )
    assert blocked_mbid not in loaded
    assert loaded == {clean_mbid: 99}
    # Verify on-disk cache was also scrubbed
    on_disk = json.loads(cache_path.read_text(encoding="utf-8"))
    assert blocked_mbid not in on_disk
    assert on_disk == {clean_mbid: 99}


def test_causal22k_dataset_loads_packed_wave0_shards(tmp_path: Path) -> None:
    """Fix #4: real Causal22kDataset loads packed shards cleanly with load_v2_signals=True and False."""
    # Build 1 train user + 6 val users (6 distinct val target artists so eval_n_neg=4 samples cleanly)
    n_val = 6
    n_users = 1 + n_val
    u_ptr = np.arange(0, n_users * 6 + 1, 6, dtype=np.int64)
    u_split = np.array([0] + [1] * n_val, dtype=np.uint8)
    u_hash = np.zeros((n_users, 12), dtype=np.uint8)

    items_list = [1, 2, 3, 4, 5, 6]
    arts_list = [1, 2, 3, 4, 5, 6]
    ts_list = [1000, 1020, 90000, 90200, 180000, 180500]
    for v in range(n_val):
        base_t = 10 + v * 6
        items_list.extend([base_t + k for k in range(6)])
        arts_list.extend([base_t + k for k in range(6)])
        ts_list.extend([2000, 2030, 2500, 5000, 90000, 90500])

    n_ev = len(items_list)
    item_idx = np.array(items_list, dtype=np.int32)
    artist_id = np.array(arts_list, dtype=np.int32)
    timestamp = np.array(ts_list, dtype=np.int64)
    delta_prev_sec = np.zeros(n_ev, dtype=np.float32)
    session_boundary = np.zeros(n_ev, dtype=np.uint8)
    for u in range(n_users):
        s, e = int(u_ptr[u]), int(u_ptr[u + 1])
        session_boundary[s] = 1
        diffs = np.maximum(timestamp[s + 1 : e] - timestamp[s : e - 1], 0).astype(np.float32)
        delta_prev_sec[s + 1 : e] = diffs
        session_boundary[s + 1 : e] = (diffs >= 1800.0).astype(np.uint8)
    completion = np.full(n_ev, 0.7598, dtype=np.float16)
    source_id = np.full(n_ev, SOURCE_LB, dtype=np.uint8)
    explicit_feedback = np.zeros(n_ev, dtype=np.int8)

    _write_csr_and_v2_signals(
        tmp_path,
        u_ptr=u_ptr,
        u_split=u_split,
        u_hash=u_hash,
        item_idx=item_idx,
        artist_id=artist_id,
        timestamp=timestamp,
        delta_prev_sec=delta_prev_sec,
        session_boundary=session_boundary,
        completion=completion,
        source_id=source_id,
        explicit_feedback=explicit_feedback,
    )
    leak_compat = {
        "zero_overlap_verified": True,
        "final_test_user_overlap_train": 0,
        "final_test_user_overlap_val": 0,
        "final_test_unseen_artist_overlap_all_kept": 0,
        "blocked_track_overlap_all_kept": 0,
    }
    manifest = {
        "schema_version": "lb_causal22k_csr_v2",
        "wave0_schema_version": "wave0_multi_source_csr_v2",
        "n_users": n_users,
        "n_events": n_ev,
        "leakage_audit": leak_compat,
        "v1_leakage_audit_ref": leak_compat,
        "checks": {
            "unique_user_splits": [0, 1],
            "final_test_touched": False,
            "all_finite_verified": True,
            "val_one_and_done_90d_zero": True,
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    ds_v1 = Causal22kDataset(tmp_path, n_catalog=64, hist_len=8, eval_n_neg=4, load_v2_signals=False)
    ds_v2 = Causal22kDataset(tmp_path, n_catalog=64, hist_len=8, eval_n_neg=4, load_v2_signals=True)
    assert len(ds_v1.train_users) == 1
    assert len(ds_v1.val_users_all) == n_val
    assert len(ds_v2.train_users) == 1
    assert len(ds_v2.val_users_all) == n_val
    assert ds_v2.load_v2_signals is True
    assert ds_v2.causal_completion_v2 is not None


def test_msid_mbid_resolution_blocklist_scrub_and_causal_gate(tmp_path: Path) -> None:
    """Verify msid->mbid scrub on reload, LB feedback msid resolution, blocklist scrub, and causal gate."""
    blocked_mbid = "c1bf99f1-1893-4e96-8473-b07158df5978"
    clean_mbid = "11111111-2222-3333-4444-555555555555"
    msid_clean = "aaaa0000-0000-0000-0000-000000000001"
    msid_blocked = "bbbb0000-0000-0000-0000-000000000002"

    # 1. Cached msid_to_mbid scrub drops blocked_mbid and rewrites cache
    msid_cache = tmp_path / "msid_to_mbid_clean.json"
    msid_cache.write_text(
        json.dumps({msid_clean: clean_mbid, msid_blocked: blocked_mbid}), encoding="utf-8"
    )
    msid_map = build_or_load_msid_mbid_map(
        msid_cache,
        clean_mbid_to_idx={clean_mbid: 7, blocked_mbid: 8},
        blocked_recording_mbids={blocked_mbid},
        skip_download=True,
    )
    assert msid_map == {msid_clean: clean_mbid}
    assert msid_blocked not in json.loads(msid_cache.read_text(encoding="utf-8"))

    # 2. Build a tiny synthetic .tar.zst LB feedback archive with msid listens + blocked user/mbid
    dl_dir = tmp_path / "downloads"
    dl_dir.mkdir()
    tar_path = tmp_path / "fb.tar"
    zst_path = dl_dir / "synthetic-feedback.tar.zst"
    lines = [
        # Clean user, msid resolves to clean_mbid, explicit hate (-1) at ts=2000
        json.dumps({"user_name": "clean_u", "recording_msid": msid_clean, "feedback": -1, "created": "1970-01-01T00:33:20+00:00"}),
        # Blocked user -> must be dropped
        json.dumps({"user_name": "EvalUser_Alpha", "recording_msid": msid_clean, "feedback": 1, "created": "1970-01-01T00:33:20+00:00"}),
        # Blocked MBID directly -> must be dropped
        json.dumps({"user_name": "clean_u", "recording_mbid": blocked_mbid, "feedback": -1, "created": "1970-01-01T00:33:20+00:00"}),
    ]
    data_json = tmp_path / "data.json"
    data_json.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with tarfile.open(tar_path, "w") as tf:
        tf.add(data_json, arcname="lbdump/feedback/listens/2026/01/01/data.json")
    subprocess.run(["zstd", "-q", "-f", str(tar_path), "-o", str(zst_path)], check=True)

    bl = _make_synthetic_blocklist()
    bl.blocked_recording_mbids.add(blocked_mbid)
    user_fb, fb_stats = stream_lb_feedback_dump(
        dl_dir,
        mbid_to_idx={clean_mbid: 7, blocked_mbid: 8},
        blocklist=bl,
        blocked_tracks=set(),
        val_artist_tracks=set(),
        msid_to_mbid=msid_map,
        feedback_url="https://example.invalid/synthetic-feedback.tar.zst",
        skip_download=True,
    )
    assert fb_stats["matched_via_msid"] == 1
    assert fb_stats["hate_events"] == 1
    assert fb_stats["blocked_users_dropped"] == 1
    assert fb_stats["blocked_tracks_dropped"] == 1
    assert "clean_u" in user_fb
    fb_score, fb_ts = user_fb["clean_u"][7]
    assert fb_score == -1 and fb_ts == 2000
    # Causal gate: listen before fb_ts=2000 must NOT get tagged; listen at >= 2000 DOES
    assert resolve_causal_feedback_for_event(1500, (fb_score, fb_ts)) == 0
    assert resolve_causal_feedback_for_event(2000, (fb_score, fb_ts)) == -1


def test_fast_zstd_and_chunked_streaming_merge(tmp_path: Path) -> None:
    """Verify in-process libzstd decompression and chunked streaming memmap merge."""
    payload = b"1700000000\tart\trel\t11111111-2222-3333-4444-555555555555\n" * 50
    comp = subprocess.run(["zstd", "-c"], input=payload, stdout=subprocess.PIPE, check=True).stdout
    assert decompress_zstd(comp) == payload

    c1 = tmp_path / "part_1.npz"
    c2 = tmp_path / "part_2.npz"
    _save_chunk_npz(
        c1,
        u_len=[4],
        u_split=[0],
        u_hash=[b"\x01" * 12],
        item_chunks=[np.array([1, 2, 1, 1], dtype=np.int32)],
        art_chunks=[np.array([1, 2, 1, 1], dtype=np.int32)],
        ts_chunks=[np.array([1000, 1200, 90000, 180000], dtype=np.int64)],
        dp_chunks=[np.array([0, 200, 88800, 90000], dtype=np.float32)],
        sb_chunks=[np.array([1, 0, 1, 1], dtype=np.uint8)],
        comp_chunks=[np.full(4, 0.7598, dtype=np.float16)],
        src_chunks=[np.full(4, SOURCE_LB, dtype=np.uint8)],
        fb_chunks=[np.array([0, -1, 0, 0], dtype=np.int8)],
        meta={"source_label": "LB"},
    )
    _save_chunk_npz(
        c2,
        u_len=[4],
        u_split=[1],
        u_hash=[b"\x02" * 12],
        item_chunks=[np.array([10, 11, 12, 13], dtype=np.int32)],
        art_chunks=[np.array([10, 11, 12, 13], dtype=np.int32)],
        ts_chunks=[np.array([2000, 2500, 5000, 90000], dtype=np.int64)],
        dp_chunks=[np.array([0, 500, 2500, 85000], dtype=np.float32)],
        sb_chunks=[np.array([1, 0, 1, 1], dtype=np.uint8)],
        comp_chunks=[np.full(4, 0.7598, dtype=np.float16)],
        src_chunks=[np.full(4, SOURCE_MLHD, dtype=np.uint8)],
        fb_chunks=[np.zeros(4, dtype=np.int8)],
        meta={"source_label": "MLHD+"},
    )
    shards_dir = tmp_path / "shards"
    agg = merge_chunks_streaming([c1, c2], shards_dir)
    assert agg["n_users"] == 2
    assert agg["n_train_users"] == 1
    assert agg["n_val_users"] == 1
    assert agg["n_events"] == 8
    assert agg["explicit_hate_events"] == 1
    assert agg["sticky_events"] == 1
    assert agg["val_one_and_done_zero_verified"] is True
    assert np.load(shards_dir / "item_idx.npy").tolist() == [1, 2, 1, 1, 10, 11, 12, 13]


def test_audit2_p03_hygiene_skip_double_scrobble_and_bot_quarantine(tmp_path: Path) -> None:
    """Verify Audit #2 P0-3: same-track/artist skip fix, <10s double-scrobble collapse, and bot quarantine."""
    # 1. Same-track & same-artist rapid transitions (dt=20s) must NOT be tagged as skips
    items = np.array([10, 10, 11, 20, 30], dtype=np.int32)
    arts = np.array([1, 1, 1, 2, 3], dtype=np.int32)
    ts = np.array([1000, 1020, 1040, 1060, 1080], dtype=np.int64)
    src = np.full(5, SOURCE_LB, dtype=np.uint8)
    sig = compute_graded_engagement_v2(items, arts, ts, src, is_train=True)
    # t=0->1 same track, t=1->2 same artist -> NOT skips
    assert sig["is_skip_proxy"][0] == 0
    assert sig["is_skip_proxy"][1] == 0
    # t=2->3 (artist 1 -> artist 2, dt=20s) and t=3->4 (artist 2 -> artist 3, dt=20s) -> REAL skips!
    assert sig["is_skip_proxy"][2] == 1
    assert sig["is_skip_proxy"][3] == 1
    assert sig["rapid_advance_skip_flag"][3] == 1
    assert sig["rapid_advance_skip_flag"][4] == 1
    assert sig["rapid_advance_skip_flag"][1] == 0
    assert sig["rapid_advance_skip_flag"][2] == 0

    # 2. Double-scrobble collapse (<10s consecutive same-track)
    d_it = np.array([5, 5, 5, 6, 6], dtype=np.int32)
    d_ar = np.array([1, 1, 1, 2, 2], dtype=np.int32)
    d_ts = np.array([1000, 1003, 1008, 1050, 1070], dtype=np.int64)  # 1003 & 1008 collapsed (<10s from 1000)
    d_cp = np.full(5, 0.75, dtype=np.float16)
    d_sr = np.full(5, SOURCE_LB, dtype=np.uint8)
    d_fb = np.array([0, -1, 0, 0, 0], dtype=np.int8)
    c_it, c_ar, c_ts, c_cp, c_sr, c_fb, n_col = collapse_double_scrobbles_arrays(
        d_it, d_ar, d_ts, d_cp, d_sr, d_fb
    )
    assert n_col == 2
    assert c_it.tolist() == [5, 6, 6]
    assert int(c_fb[0]) == -1  # explicit feedback preserved on collapsed duplicate

    # 3. Bot/spam quarantine rules (all 4 triggers)
    # 3a. plays_per_day > 200 over >= 1 day
    bot_a_ts = np.arange(0, 250, dtype=np.int64) * 360  # 250 plays in 90,000s (1.04 days => 240/day)
    bot_a_it = np.arange(250, dtype=np.int32)
    is_b, r = is_bot_or_spam_user(bot_a_it, bot_a_ts, np.full(250, SOURCE_LB, dtype=np.uint8))
    assert is_b and r == "bot_plays_per_day_gt_200"

    # 3b. dt == 0 fraction > 0.25
    bot_b_ts = np.array([1000, 1000, 1000, 1000, 5000, 9000], dtype=np.int64)
    is_b, r = is_bot_or_spam_user(np.arange(6, dtype=np.int32), bot_b_ts, np.full(6, SOURCE_LB, dtype=np.uint8))
    assert is_b and r == "bot_dt0_frac_gt_025"

    # 3c. unbroken session >= 500 events (dt=1000s < 1800s => 86 plays/day, 1 unbroken session of 500)
    bot_c_ts = np.arange(500, dtype=np.int64) * 1000
    is_b, r = is_bot_or_spam_user(np.arange(500, dtype=np.int32), bot_c_ts, np.full(500, SOURCE_LB, dtype=np.uint8))
    assert is_b and r == "bot_session_len_ge_500"

    # 3d. adj-duplicate fraction > 0.50 on >= 20 events
    bot_d_it = np.array([7] * 15 + list(range(10, 15)), dtype=np.int32)
    bot_d_ts = np.arange(20, dtype=np.int64) * 3600
    is_b, r = is_bot_or_spam_user(bot_d_it, bot_d_ts, np.full(20, SOURCE_LB, dtype=np.uint8))
    assert is_b and r == "bot_adj_dup_frac_gt_050"

    # Normal human user & MPD playlist pass
    hum_ts = np.arange(20, dtype=np.int64) * 7200
    assert not is_bot_or_spam_user(np.arange(20, dtype=np.int32), hum_ts, np.full(20, SOURCE_LB, dtype=np.uint8))[0]
    assert not is_bot_or_spam_user(np.arange(20, dtype=np.int32), np.zeros(20, dtype=np.int64), np.full(20, SOURCE_MPD, dtype=np.uint8))[0]


def test_audit4_p05_spa_artist_mbids_excluded_from_blocklist() -> None:
    """Verify Audit #4 P0-5: MusicBrainz SPA MBIDs never enter blocked_artist_mbids or falsely block."""
    bl = ZeroLeakageBlocklist()
    assert len(MB_SPECIAL_PURPOSE_ARTIST_MBIDS) == 4
    for spa_mbid in MB_SPECIAL_PURPOSE_ARTIST_MBIDS:
        bl.add_blocked_track_meta({"artist_mbid": spa_mbid, "artist": "Some Eval Track Artist", "title": "Eval Song"})
        assert spa_mbid not in bl.blocked_artist_mbids
        # An unrelated clean artist sharing an SPA MBID must NOT be falsely blocked by artist_mbid
        blocked, _ = bl.is_track_blocked(
            meta={"artist_mbid": spa_mbid, "artist": "Totally Unrelated Clean Artist", "title": "Clean Song"}
        )
        assert not blocked




