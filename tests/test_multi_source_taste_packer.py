"""Deterministic adversarial unit tests for Wave 0.3 Multi-Source Taste Packer & ZeroLeakageBlocklist."""

from __future__ import annotations

import sys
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
    ZeroLeakageBlocklist,
    ZeroLeakageViolationError,
    canonical_catalog_meta,
)
from pack_multi_source_taste_v2 import (  # noqa: E402
    SOURCE_LB,
    SOURCE_MLHD,
    SOURCE_MPD,
    _parse_feedback_score,
    _write_csr_and_v2_signals,
    compute_graded_engagement_v2,
)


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

    # Check rapid_advance_skip_flag & causal prev_is_skip_proxy
    assert sig_train["rapid_advance_skip_flag"][3] == 1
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
    causal_keys = list(CAUSAL_HISTORY_KEYS) + ["play_count_prior", "sticky_flag"]
    for k in causal_keys:
        np.testing.assert_array_equal(
            sig_train[k][: t_cut + 1],
            sig_mut[k][: t_cut + 1],
            err_msg=f"CAUSALITY LEAK in {k} at <= {t_cut}",
        )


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
        [1000, 1020, 90000, 90200, 180000, 2000, 2030, 2500, 5000], dtype=np.int64
    )
    delta_prev_sec = np.array([0, 20, 88980, 200, 89800, 0, 30, 470, 2500], dtype=np.float32)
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
