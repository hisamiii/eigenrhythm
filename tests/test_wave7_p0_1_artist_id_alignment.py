"""Deterministic adversarial regression tests for Wave 7 p0-1: artist-ID space alignment.

Covers the shared `align_final_test_artist_ids_to_catalog` helper in
`src/eigenrhythm/data/zero_leakage_blocklist.py` and its wiring into
`build_catalog_lookup` (pack_multi_source_taste_v2.py) and pack_mega_taste_graph.py.

Bug class: cross-ID-space comparison passes vacuously. `reconstruct_s2026_artist_splits`
emits final_test/val artist IDs in wave34-manifest space while packers compare them
against current-catalog-space artist_ids_cat. When the two spaces are disjoint or
overlapping-by-coincidence, artist-level blocking, train/val splits, and overlap audits
all silently pass or fail spuriously.

Test categories:
  - happy path: correct translation with distinct synthetic id spaces
  - missing manifest: old-space IDs present but wave34 manifest absent -> fail closed
  - unmappable artists: old-space artist ID absent from wave34 manifest -> fail closed
  - out-of-range wave34 manifest rows -> fail closed (partial coverage)
  - out-of-range track indices (ft + val) -> fail closed
  - empty alignment: raw non-empty but aligned becomes empty -> fail closed
  - empty catalog with non-empty blocklist -> fail closed
  - val track coverage gaps -> fail closed
  - mutant: disjoint id spaces that previously passed vacuously -> now fail closed
  - mutant: coincidental id collision across spaces -> correctly translated, not vacuous
  - mutant: build_catalog_lookup without manifest path + non-empty blocklist -> fail closed
  - mutant: negative artist IDs (catalog / wave34 / final_test / val) -> fail closed
  - mutant: fractional or bool IDs in any input (catalog array, wave34 orig_idx /
    artist_id, final_test/val artist IDs, final_test/val track indices) -> fail closed
    BEFORE any int() conversion; failed calls leave the blocklist sets and the
    one-shot guard untouched
  - mutant: repeat alignment call on an aligned blocklist (incl. coincidental id
    collision old 0->current 1, old 1->current 0) -> fail closed (one-shot guard)
  - synthetic post-mapping-change harvest regression modeling the harvest_731 id-space
    mismatch (synthetic only; packed-shard impact remains unproven)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.data.zero_leakage_blocklist import (  # noqa: E402
    ZeroLeakageBlocklist,
    align_final_test_artist_ids_to_catalog,
)


# ---------------------------------------------------------------------------
# Synthetic fixtures: distinct wave34 and current id spaces
# ---------------------------------------------------------------------------

def _make_blocklist(
    *,
    ft_artists: set[int] | None = None,
    ft_tracks: set[int] | None = None,
    val_artists: set[int] | None = None,
    val_tracks: set[int] | None = None,
) -> ZeroLeakageBlocklist:
    bl = ZeroLeakageBlocklist()
    if ft_artists:
        bl.final_test_artist_ids.update(ft_artists)
    if ft_tracks:
        bl.final_test_track_indices.update(ft_tracks)
    if val_artists:
        bl.val_artist_ids.update(val_artists)
    if val_tracks:
        bl.val_track_indices.update(val_tracks)
    return bl


def _write_wave34_manifest(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def _snapshot_blocklist(bl: ZeroLeakageBlocklist) -> tuple[set, set, set, set]:
    """Capture all four ID sets so failed calls can be verified as fully atomic."""
    return (
        set(bl.final_test_artist_ids),
        set(bl.final_test_track_indices),
        set(bl.val_artist_ids),
        set(bl.val_track_indices),
    )


def _assert_blocklist_untouched(bl: ZeroLeakageBlocklist, before: tuple[set, set, set, set]) -> None:
    """A failed alignment call must leave every ID set and the one-shot guard untouched."""
    ft_a, ft_t, val_a, val_t = before
    assert bl.final_test_artist_ids == ft_a, f"final_test_artist_ids mutated: {bl.final_test_artist_ids}"
    assert bl.final_test_track_indices == ft_t, f"final_test_track_indices mutated: {bl.final_test_track_indices}"
    assert bl.val_artist_ids == val_a, f"val_artist_ids mutated: {bl.val_artist_ids}"
    assert bl.val_track_indices == val_t, f"val_track_indices mutated: {bl.val_track_indices}"
    assert bl.artist_id_space_aligned is False, "one-shot guard armed by a failed call"


# Current catalog space: 10 tracks, 5 artists (ids 0..4)
# Wave34 space: artist ids 100..104 (deliberately disjoint from 0..4)
CUR_ARTIST_IDS = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)

# wave34 manifest maps orig_idx (track idx in current space) -> wave34-space artist_id
W34_ROWS = [
    {"orig_idx": 0, "artist_id": 100},
    {"orig_idx": 1, "artist_id": 100},
    {"orig_idx": 2, "artist_id": 101},
    {"orig_idx": 3, "artist_id": 101},
    {"orig_idx": 4, "artist_id": 102},
    {"orig_idx": 5, "artist_id": 102},
    {"orig_idx": 6, "artist_id": 103},
    {"orig_idx": 7, "artist_id": 103},
    {"orig_idx": 8, "artist_id": 104},
    {"orig_idx": 9, "artist_id": 104},
]


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_align_happy_path_distinct_spaces(tmp_path: Path) -> None:
    """Old-space artist IDs (100..104) correctly translate to current-space (0..4)."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100, 102}, val_artists={101})
    info = align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {0, 2}, f"expected {{0,2}}, got {bl.final_test_artist_ids}"
    assert bl.val_artist_ids == {1}, f"expected {{1}}, got {bl.val_artist_ids}"
    assert info["raw_final_test_artist_ids"] == 2
    assert info["aligned_final_test_artist_ids"] == 2
    assert info["aligned_val_artist_ids"] == 1
    assert info["wave34_manifest_available"] is True


def test_align_happy_path_with_track_indices(tmp_path: Path) -> None:
    """Track-index-based translation also works and merges with artist-based."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100}, ft_tracks={4, 5})
    align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {0, 2}, f"expected {{0,2}}, got {bl.final_test_artist_ids}"


def test_align_empty_blocklist_noop(tmp_path: Path) -> None:
    """Empty blocklist with no wave34 manifest is a no-op (nothing to align)."""
    bl = _make_blocklist()
    info = align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=None)
    assert bl.final_test_artist_ids == set()
    assert bl.val_artist_ids == set()
    assert info["wave34_manifest_available"] is False


def test_align_empty_blocklist_with_manifest(tmp_path: Path) -> None:
    """Empty blocklist with a wave34 manifest present is still a no-op."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist()
    info = align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == set()
    assert info["wave34_manifest_available"] is True


# ---------------------------------------------------------------------------
# Missing manifest -> fail closed
# ---------------------------------------------------------------------------

def test_align_missing_manifest_fails_closed(tmp_path: Path) -> None:
    """Old-space IDs present but wave34 manifest is None -> must raise."""
    bl = _make_blocklist(ft_artists={100, 101})
    with pytest.raises(ValueError, match="wave34 manifest missing"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=None)


def test_align_missing_manifest_file_fails_closed(tmp_path: Path) -> None:
    """Old-space IDs present but wave34 manifest file does not exist -> must raise."""
    bl = _make_blocklist(ft_artists={100})
    missing = tmp_path / "nonexistent" / "w34.json"
    with pytest.raises(ValueError, match="wave34 manifest missing"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=missing)


def test_align_missing_manifest_val_only_fails_closed(tmp_path: Path) -> None:
    """Val-only old-space IDs with missing manifest -> must raise."""
    bl = _make_blocklist(val_artists={103})
    with pytest.raises(ValueError, match="wave34 manifest missing"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=None)


# ---------------------------------------------------------------------------
# Unmappable artists -> fail closed
# ---------------------------------------------------------------------------

def test_align_unmappable_ft_artist_fails_closed(tmp_path: Path) -> None:
    """Old-space artist ID 999 not present in wave34 manifest -> must raise."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100, 999})
    with pytest.raises(ValueError, match="unmappable"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)


def test_align_unmappable_val_artist_fails_closed(tmp_path: Path) -> None:
    """Old-space val artist ID 999 not present in wave34 manifest -> must raise."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(val_artists={999})
    with pytest.raises(ValueError, match="unmappable"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)


def test_align_partially_unmappable_fails_closed(tmp_path: Path) -> None:
    """Some old artists mappable, some not -> must raise (not silently drop)."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100, 101, 998, 999})
    with pytest.raises(ValueError, match="unmappable"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)


# ---------------------------------------------------------------------------
# Out-of-range wave34 manifest rows -> fail closed (partial coverage)
# ---------------------------------------------------------------------------

def test_align_out_of_range_orig_idx_fails_closed(tmp_path: Path) -> None:
    """Wave34 rows with orig_idx >= n_tracks must raise (not silently skip).

    Previously these were silently skipped, allowing partial artist coverage
    when an artist had both valid and out-of-range rows.
    """
    rows = [
        {"orig_idx": 0, "artist_id": 100},
        {"orig_idx": 9999, "artist_id": 200},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={100, 200})
    with pytest.raises(ValueError, match="out-of-range orig_idx"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)


def test_align_negative_orig_idx_fails_closed(tmp_path: Path) -> None:
    """Wave34 rows with negative orig_idx must raise (not silently skip)."""
    rows = [
        {"orig_idx": 0, "artist_id": 100},
        {"orig_idx": -1, "artist_id": 200},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={200})
    with pytest.raises(ValueError, match="out-of-range orig_idx"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)


def test_align_partial_out_of_range_manifest_rows_fails_closed(tmp_path: Path) -> None:
    """MUTANT: artist has both valid and out-of-range manifest rows.

    Previously the out-of-range rows were silently skipped, allowing partial
    coverage. Now must raise even though the artist has valid rows too.
    """
    rows = [
        {"orig_idx": 0, "artist_id": 100},
        {"orig_idx": 1, "artist_id": 100},
        {"orig_idx": 9999, "artist_id": 100},  # same artist, out of range
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={100})
    with pytest.raises(ValueError, match="out-of-range orig_idx"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)


# ---------------------------------------------------------------------------
# Out-of-range track indices -> fail closed
# ---------------------------------------------------------------------------

def test_align_ft_track_indices_out_of_range_fails_closed(tmp_path: Path) -> None:
    """MUTANT: out-of-range final_test track indices must raise, not be silently skipped."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_tracks={0, 9999})
    with pytest.raises(ValueError, match="out of range"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)


def test_align_val_track_indices_out_of_range_fails_closed(tmp_path: Path) -> None:
    """MUTANT: out-of-range val track indices must raise, not be silently skipped."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(val_tracks={0, 9999})
    with pytest.raises(ValueError, match="out of range"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)


def test_align_negative_track_index_fails_closed(tmp_path: Path) -> None:
    """MUTANT: negative track indices must raise."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_tracks={-1})
    with pytest.raises(ValueError, match="out of range"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)


# ---------------------------------------------------------------------------
# Empty catalog with non-empty blocklist -> fail closed
# ---------------------------------------------------------------------------

def test_align_empty_catalog_with_ft_artists_fails_closed(tmp_path: Path) -> None:
    """MUTANT: empty catalog (n_tracks=0) with non-empty ft artists -> fail closed."""
    empty_aids = np.array([], dtype=np.int64)
    rows = [{"orig_idx": 0, "artist_id": 100}]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={100})
    # orig_idx=0 is out of range for empty catalog -> out-of-range manifest row error
    with pytest.raises(ValueError, match="out-of-range orig_idx"):
        align_final_test_artist_ids_to_catalog(bl, empty_aids, wave34_manifest_path=w34)


def test_align_empty_catalog_with_ft_tracks_fails_closed(tmp_path: Path) -> None:
    """MUTANT: empty catalog with ft track indices -> fail closed (out of range).

    Uses an empty wave34 manifest so the manifest-row check doesn't fire first;
    the track-index out-of-range check in _translate_set must catch it.
    """
    empty_aids = np.array([], dtype=np.int64)
    w34 = _write_wave34_manifest(tmp_path / "w34.json", [])  # empty manifest
    bl = _make_blocklist(ft_tracks={0})
    with pytest.raises(ValueError, match="out of range"):
        align_final_test_artist_ids_to_catalog(bl, empty_aids, wave34_manifest_path=w34)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_align_all_negative_cur_aids_fails_closed(tmp_path: Path) -> None:
    """MUTANT (review blocker 1): all-negative cur_aids must FAIL CLOSED.

    Artist IDs are indices, so a negative catalog ID is invalid. Previously this edge
    case enshrined the fail-open behavior: catalog [-1, ...] aligned final_test_artist_ids
    to {-1} while reporting n_artists_catalog=0.
    """
    cur_aids_neg = np.array([-1, -1, -1, -1, -1], dtype=np.int64)
    rows = [
        {"orig_idx": 0, "artist_id": 100},
        {"orig_idx": 1, "artist_id": 100},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={100})
    with pytest.raises(ValueError, match="negative"):
        align_final_test_artist_ids_to_catalog(bl, cur_aids_neg, wave34_manifest_path=w34)
    # fail-closed: blocklist must be left untouched
    assert bl.final_test_artist_ids == {100}
    assert bl.artist_id_space_aligned is False


def test_mutant_single_negative_catalog_aid_fails_closed(tmp_path: Path) -> None:
    """MUTANT: one negative catalog artist ID among valid ones must raise, not be skipped."""
    cur_aids = np.array([0, 1, -1, 2, 3], dtype=np.int64)
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100})
    with pytest.raises(ValueError, match="negative"):
        align_final_test_artist_ids_to_catalog(bl, cur_aids, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {100}


def test_mutant_negative_wave34_artist_id_fails_closed(tmp_path: Path) -> None:
    """MUTANT: negative wave34 manifest artist_id must raise (indices must be >= 0)."""
    rows = [
        {"orig_idx": 0, "artist_id": 100},
        {"orig_idx": 1, "artist_id": -7},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={100})
    with pytest.raises(ValueError, match="negative"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {100}


def test_mutant_negative_final_test_artist_id_fails_closed(tmp_path: Path) -> None:
    """MUTANT: negative final_test_artist_ids in the blocklist must raise."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100, -1})
    with pytest.raises(ValueError, match="negative"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {100, -1}
    assert bl.artist_id_space_aligned is False


def test_mutant_negative_val_artist_id_fails_closed(tmp_path: Path) -> None:
    """MUTANT: negative val_artist_ids in the blocklist must raise."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(val_artists={-1})
    with pytest.raises(ValueError, match="negative"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.val_artist_ids == {-1}
    assert bl.artist_id_space_aligned is False


# ---------------------------------------------------------------------------
# Strict integer typing: fractional/bool IDs fail closed BEFORE any int() conversion
# ---------------------------------------------------------------------------

def test_mutant_fractional_catalog_aids_fail_closed(tmp_path: Path) -> None:
    """MUTANT (verified accepted case): float catalog ids [0.9, 1.9, ...] previously
    aligned after silent int() truncation. Must now raise before any conversion."""
    cur_aids_float = np.array([0.9, 1.9, 0.1, 1.1, 2.9], dtype=np.float64)
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, cur_aids_float, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)


def test_mutant_bool_catalog_aids_fail_closed(tmp_path: Path) -> None:
    """MUTANT: bool catalog ids must raise (bool dtype is not a genuine integer array)."""
    cur_aids_bool = np.array([True, False, True, False, True])
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, cur_aids_bool, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)


def test_mutant_2d_catalog_fails_closed_via_shared_validator(tmp_path: Path) -> None:
    """MUTANT (f1 follow-up): a 2-D catalog must raise via the SHARED validator's 1-D guard
    (the ndim guard moved from this helper into validate_integer_ids). Previously the shared
    validator silently flattened 2-D input via reshape(-1), reinterpreting the track axis."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="1-D"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS.reshape(2, 5), wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)


def test_mutant_0d_and_generator_catalog_fail_closed(tmp_path: Path) -> None:
    """MUTANT (f1 follow-up): 0-d scalar arrays and generators (asarray -> 0-d object array)
    must raise via the shared 1-D guard, leaving the blocklist untouched."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="1-D"):
        align_final_test_artist_ids_to_catalog(bl, np.asarray(5), wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)
    bl2 = _make_blocklist(ft_artists={100})
    before2 = _snapshot_blocklist(bl2)
    with pytest.raises(ValueError, match="1-D"):
        align_final_test_artist_ids_to_catalog(bl2, (x for x in [0, 1, 2]), wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl2, before2)


def test_mutant_fractional_wave34_orig_idx_fails_closed(tmp_path: Path) -> None:
    """MUTANT: fractional wave34 orig_idx must raise, not be truncated via int()."""
    rows = [
        {"orig_idx": 0, "artist_id": 100},
        {"orig_idx": 1.9, "artist_id": 100},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={100})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)


def test_mutant_bool_wave34_orig_idx_fails_closed(tmp_path: Path) -> None:
    """MUTANT: bool wave34 orig_idx must raise (int(True) == 1 truncation is invalid)."""
    rows = [
        {"orig_idx": 0, "artist_id": 100},
        {"orig_idx": True, "artist_id": 100},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={100})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)


def test_mutant_fractional_wave34_artist_id_fails_closed(tmp_path: Path) -> None:
    """MUTANT (verified accepted case): wave34 artist_id=100.9 must raise, not truncate."""
    rows = [
        {"orig_idx": 0, "artist_id": 100},
        {"orig_idx": 1, "artist_id": 100.9},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={100})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)


def test_mutant_bool_wave34_artist_id_fails_closed(tmp_path: Path) -> None:
    """MUTANT: bool wave34 artist_id must raise."""
    rows = [
        {"orig_idx": 0, "artist_id": 100},
        {"orig_idx": 1, "artist_id": True},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={100})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)


def test_mutant_fractional_final_test_artist_id_fails_closed(tmp_path: Path) -> None:
    """MUTANT (verified accepted case): final_test_artist_ids={100.9} previously aligned
    to {0} via int() truncation. Must now raise and leave the set untouched."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100.9})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)
    assert bl.final_test_artist_ids == {100.9}


def test_mutant_bool_final_test_artist_id_fails_closed(tmp_path: Path) -> None:
    """MUTANT: bool final_test artist IDs must raise (int(True) == 1 is invalid)."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={True})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)
    # {True} == {1} under set equality, so also verify the bool object itself survived
    assert all(isinstance(x, bool) for x in bl.final_test_artist_ids)


def test_mutant_fractional_val_artist_id_fails_closed(tmp_path: Path) -> None:
    """MUTANT: fractional val artist IDs must raise, not be truncated."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(val_artists={101.9})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)
    assert bl.val_artist_ids == {101.9}


def test_mutant_bool_val_artist_id_fails_closed(tmp_path: Path) -> None:
    """MUTANT: bool val artist IDs must raise."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(val_artists={True})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)
    assert all(isinstance(x, bool) for x in bl.val_artist_ids)


def test_mutant_fractional_final_test_track_index_fails_closed(tmp_path: Path) -> None:
    """MUTANT: fractional final_test track indices must raise, not be truncated."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_tracks={0.9})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)
    assert bl.final_test_track_indices == {0.9}


def test_mutant_bool_final_test_track_index_fails_closed(tmp_path: Path) -> None:
    """MUTANT: bool final_test track indices must raise."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_tracks={True})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)
    assert all(isinstance(x, bool) for x in bl.final_test_track_indices)


def test_mutant_fractional_val_track_index_fails_closed(tmp_path: Path) -> None:
    """MUTANT: fractional val track indices must raise, not be truncated."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(val_tracks={1.9})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)
    assert bl.val_track_indices == {1.9}


def test_mutant_bool_val_track_index_fails_closed(tmp_path: Path) -> None:
    """MUTANT: bool val track indices must raise."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(val_tracks={False})
    before = _snapshot_blocklist(bl)
    with pytest.raises(ValueError, match="integer"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    _assert_blocklist_untouched(bl, before)
    assert all(isinstance(x, bool) for x in bl.val_track_indices)


def test_align_numpy_integer_inputs_preserved(tmp_path: Path) -> None:
    """Valid numpy-integer inputs must still be accepted: int32 catalog arrays and
    np.integer scalars in the blocklist sets translate exactly like python ints."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    cur_aids_i32 = CUR_ARTIST_IDS.astype(np.int32)
    bl = _make_blocklist(
        ft_artists={np.int64(100), np.int32(102)},
        ft_tracks={np.int64(4)},
        val_artists={np.int64(101)},
        val_tracks={np.int32(2)},
    )
    info = align_final_test_artist_ids_to_catalog(bl, cur_aids_i32, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {0, 2}, f"got {bl.final_test_artist_ids}"
    assert bl.val_artist_ids == {1}, f"got {bl.val_artist_ids}"
    assert info["aligned_final_test_artist_ids"] == 2
    assert info["aligned_val_artist_ids"] == 1
    assert bl.artist_id_space_aligned is True


def test_align_python_int_list_catalog_accepted(tmp_path: Path) -> None:
    """A plain python list of ints is a valid genuine-integer catalog input."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100})
    align_final_test_artist_ids_to_catalog(
        bl, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], wave34_manifest_path=w34
    )
    assert bl.final_test_artist_ids == {0}
    assert bl.artist_id_space_aligned is True


def test_align_track_indices_only(tmp_path: Path) -> None:
    """When only track indices are present (no artist IDs), translation uses tracks."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_tracks={0, 1, 2, 3})
    align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {0, 1}


# ---------------------------------------------------------------------------
# One-shot guard: repeat alignment calls must fail closed
# ---------------------------------------------------------------------------

def test_align_repeat_call_fails_closed(tmp_path: Path) -> None:
    """MUTANT (review blocker 2): alignment is one-shot; a repeat call must raise."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100, 102}, val_artists={101})
    align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {0, 2}
    assert bl.artist_id_space_aligned is True
    with pytest.raises(ValueError, match="ONE-SHOT"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    # fail-closed: the failed repeat call must not mutate anything
    assert bl.final_test_artist_ids == {0, 2}
    assert bl.val_artist_ids == {1}


def test_mutant_collision_repeat_call_fails_closed(tmp_path: Path) -> None:
    """MUTANT (review blocker 2, verified probe): coincidental id collision old 0->current 1
    and old 1->current 0. Without the one-shot guard, the first call maps {0} -> {1} and a
    second identical call silently maps {1} back -> {0}. The repeat call must now raise and
    leave the aligned set untouched.
    """
    # current space: tracks 0,1 -> artist 1; tracks 2,3 -> artist 0
    cur_aids = np.array([1, 1, 0, 0], dtype=np.int64)
    # wave34 space: old artist 0 owns tracks 0,1 (current artist 1);
    #               old artist 1 owns tracks 2,3 (current artist 0)
    rows = [
        {"orig_idx": 0, "artist_id": 0},
        {"orig_idx": 1, "artist_id": 0},
        {"orig_idx": 2, "artist_id": 1},
        {"orig_idx": 3, "artist_id": 1},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={0})

    align_final_test_artist_ids_to_catalog(bl, cur_aids, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {1}, f"expected {{1}}, got {bl.final_test_artist_ids}"
    assert bl.artist_id_space_aligned is True

    with pytest.raises(ValueError, match="ONE-SHOT"):
        align_final_test_artist_ids_to_catalog(bl, cur_aids, wave34_manifest_path=w34)
    # the refused repeat call must NOT silently flip {1} back to {0}
    assert bl.final_test_artist_ids == {1}, (
        f"repeat call mutated the aligned set: {bl.final_test_artist_ids}"
    )


def test_align_failed_call_does_not_arm_guard(tmp_path: Path) -> None:
    """A call that raises before applying must not arm the one-shot guard; a corrected
    retry on the same blocklist must succeed (fail closed, but recoverable)."""
    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl = _make_blocklist(ft_artists={100})
    with pytest.raises(ValueError, match="wave34 manifest missing"):
        align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=None)
    assert bl.artist_id_space_aligned is False
    assert bl.final_test_artist_ids == {100}

    info = align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {0}
    assert info["one_shot_guard_armed"] is True


def test_align_empty_noop_does_not_arm_guard(tmp_path: Path) -> None:
    """A pure no-op call (all input sets empty) changes nothing and leaves the guard
    disarmed, so a blocklist populated later can still be aligned on its first real call."""
    bl = _make_blocklist()
    info = align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=None)
    assert info["one_shot_guard_armed"] is False
    assert bl.artist_id_space_aligned is False

    w34 = _write_wave34_manifest(tmp_path / "w34.json", W34_ROWS)
    bl.final_test_artist_ids.update({100})
    align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {0}
    assert bl.artist_id_space_aligned is True


# ---------------------------------------------------------------------------
# Mutant: disjoint id spaces that previously passed vacuously
# ---------------------------------------------------------------------------

def test_mutant_disjoint_spaces_previously_vacuous(tmp_path: Path) -> None:
    """MUTANT: wave34 space (1000+) and current space (0..4) are completely disjoint."""
    rows = [
        {"orig_idx": 0, "artist_id": 1000},
        {"orig_idx": 1, "artist_id": 1000},
        {"orig_idx": 2, "artist_id": 1001},
        {"orig_idx": 3, "artist_id": 1001},
        {"orig_idx": 4, "artist_id": 1002},
        {"orig_idx": 5, "artist_id": 1002},
        {"orig_idx": 6, "artist_id": 1003},
        {"orig_idx": 7, "artist_id": 1003},
        {"orig_idx": 8, "artist_id": 1004},
        {"orig_idx": 9, "artist_id": 1004},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={1000, 1002}, val_artists={1001, 1003})
    align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {0, 2}
    assert bl.val_artist_ids == {1, 3}
    ft_tracks = {i for i in range(10) if int(CUR_ARTIST_IDS[i]) in bl.final_test_artist_ids}
    assert ft_tracks == {0, 1, 4, 5}, f"expected tracks {{0,1,4,5}}, got {ft_tracks}"
    val_tracks = {i for i in range(10) if int(CUR_ARTIST_IDS[i]) in bl.val_artist_ids}
    assert val_tracks == {2, 3, 6, 7}, f"expected tracks {{2,3,6,7}}, got {val_tracks}"


def test_mutant_coincidental_collision_not_vacuous(tmp_path: Path) -> None:
    """MUTANT: wave34 artist id 2 coincidentally equals current artist id 2."""
    rows = [
        {"orig_idx": 0, "artist_id": 3},
        {"orig_idx": 1, "artist_id": 3},
        {"orig_idx": 8, "artist_id": 2},
        {"orig_idx": 9, "artist_id": 2},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(ft_artists={2})
    align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.final_test_artist_ids == {4}, (
        f"expected {{4}} (old artist 2 -> current artist 4), got {bl.final_test_artist_ids}. "
        "Coincidental collision with current artist 2 must NOT cause false blocking."
    )


def test_mutant_overlap_assert_would_pass_vacuously(tmp_path: Path) -> None:
    """MUTANT: end-of-run train/val overlap check previously passed vacuously."""
    rows = [
        {"orig_idx": 0, "artist_id": 500},
        {"orig_idx": 1, "artist_id": 500},
        {"orig_idx": 2, "artist_id": 501},
        {"orig_idx": 3, "artist_id": 501},
    ]
    w34 = _write_wave34_manifest(tmp_path / "w34.json", rows)
    bl = _make_blocklist(val_artists={500})
    align_final_test_artist_ids_to_catalog(bl, CUR_ARTIST_IDS, wave34_manifest_path=w34)
    assert bl.val_artist_ids == {0}
    kept_train_artists = {0, 2}
    overlap = len(kept_train_artists & bl.val_artist_ids)
    assert overlap == 1, "overlap check must now be able to detect real overlaps"


# ---------------------------------------------------------------------------
# build_catalog_lookup integration
# ---------------------------------------------------------------------------

def _make_fake_packer_env(tmp_path: Path, cur_aids: np.ndarray, n_tracks: int):
    """Set up fake data files and monkeypatched CatalogManifestIndex for packer tests."""
    import scripts.pack_multi_source_taste_v2 as packer

    data_dir = tmp_path / "data"
    emb_dir = tmp_path / "emb"
    data_dir.mkdir(exist_ok=True)
    emb_dir.mkdir(exist_ok=True)
    (emb_dir / "manifest.json").write_text(
        json.dumps({"track_ids": [f"t{i}" for i in range(n_tracks)]})
    )

    class FakeCatalogIndex:
        def __init__(self):
            self.artist_ids = cur_aids.copy()
            self.n_tracks = n_tracks

        def apply_zero_leakage_blocklist(self, *args, **kwargs):
            pass

    original = packer.CatalogManifestIndex.from_manifests
    packer.CatalogManifestIndex.from_manifests = classmethod(lambda cls, *a, **kw: FakeCatalogIndex())
    return packer, data_dir, emb_dir, original


def test_build_catalog_lookup_applies_alignment(tmp_path: Path) -> None:
    """Integration: build_catalog_lookup aligns artist IDs before computing ft/val tracks."""
    packer, data_dir, emb_dir, original = _make_fake_packer_env(tmp_path, CUR_ARTIST_IDS, 10)

    w34_dir = tmp_path / "lb" / "stage2_wide_pairs"
    w34_dir.mkdir(parents=True, exist_ok=True)
    (w34_dir / "wave34_train_manifest.json").write_text(json.dumps(W34_ROWS))

    bl = _make_blocklist(ft_artists={100, 102}, val_artists={101})

    try:
        cat = packer.build_catalog_lookup(
            data_dir, emb_dir, bl,
            wave34_manifest_path=w34_dir / "wave34_train_manifest.json",
        )
    finally:
        packer.CatalogManifestIndex.from_manifests = original

    assert bl.final_test_artist_ids == {0, 2}, f"got {bl.final_test_artist_ids}"
    assert bl.val_artist_ids == {1}, f"got {bl.val_artist_ids}"
    assert cat["ft_artist_tracks"] == {0, 1, 4, 5}, f"got {cat['ft_artist_tracks']}"
    assert cat["val_artist_tracks"] == {2, 3}, f"got {cat['val_artist_tracks']}"
    assert cat["artist_id_align_info"] is not None
    assert cat["artist_id_align_info"]["wave34_manifest_available"] is True


def test_build_catalog_lookup_without_manifest_fails_closed_when_ids_present(tmp_path: Path) -> None:
    """MUTANT (review blocker 1): build_catalog_lookup without wave34_manifest_path must
    fail closed when final_test/val IDs are present, not skip alignment vacuously.

    Previously this test enshrined the fail-open behavior. Now it must raise.
    """
    packer, data_dir, emb_dir, original = _make_fake_packer_env(tmp_path, CUR_ARTIST_IDS, 10)

    bl = _make_blocklist(ft_artists={100, 102})

    try:
        with pytest.raises(ValueError, match="wave34 manifest missing"):
            packer.build_catalog_lookup(data_dir, emb_dir, bl, wave34_manifest_path=None)
    finally:
        packer.CatalogManifestIndex.from_manifests = original


def test_build_catalog_lookup_without_manifest_empty_blocklist_noop(tmp_path: Path) -> None:
    """When blocklist is empty, build_catalog_lookup without manifest path is a no-op."""
    packer, data_dir, emb_dir, original = _make_fake_packer_env(tmp_path, CUR_ARTIST_IDS, 10)

    bl = _make_blocklist()  # empty

    try:
        cat = packer.build_catalog_lookup(data_dir, emb_dir, bl, wave34_manifest_path=None)
    finally:
        packer.CatalogManifestIndex.from_manifests = original

    assert cat["ft_artist_tracks"] == set()
    assert cat["val_artist_tracks"] == set()
    assert cat["artist_id_align_info"] is not None
    assert cat["artist_id_align_info"]["wave34_manifest_available"] is False


# ---------------------------------------------------------------------------
# Synthetic post-mapping-change harvest regression (models the harvest_731 id-space
# mismatch; synthetic only -- packed-shard impact remains unproven, the approved
# exclusion-count audit stands)
# ---------------------------------------------------------------------------

def _simulate_mapping_change_scenario(tmp_path: Path):
    """Build a synthetic post-mapping-change scenario modeling the harvest_731 id-space
    mismatch (synthetic regressions only; packed-shard impact remains unproven)."""
    w34_rows = [
        {"orig_idx": 0, "artist_id": 1000},
        {"orig_idx": 1, "artist_id": 1000},
        {"orig_idx": 2, "artist_id": 1001},
        {"orig_idx": 3, "artist_id": 1001},
        {"orig_idx": 4, "artist_id": 1002},
        {"orig_idx": 5, "artist_id": 1002},
        {"orig_idx": 6, "artist_id": 1003},
        {"orig_idx": 7, "artist_id": 1003},
        {"orig_idx": 8, "artist_id": 1004},
        {"orig_idx": 9, "artist_id": 1004},
        {"orig_idx": 10, "artist_id": 1005},
        {"orig_idx": 11, "artist_id": 1005},
    ]
    w34_path = _write_wave34_manifest(tmp_path / "w34.json", w34_rows)

    cur_aids_new = np.array(
        [0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3],
        dtype=np.int64,
    )

    old_test_ids = {1001, 1003}
    old_by_track = np.array([r["artist_id"] for r in w34_rows], dtype=np.int64)

    harvest_rows = [
        {"catalog_idx": i, "catalog_artist_id": int(cur_aids_new[i])}
        for i in range(12)
    ]

    expected_direct = 4
    expected_group_only = 4

    return w34_path, cur_aids_new, old_test_ids, harvest_rows, old_by_track, expected_direct, expected_group_only


def test_post_mapping_change_harvest_vacuous_without_alignment(tmp_path: Path) -> None:
    """SYNTHETIC regression (harvest_731 id-space scenario): raw cross-space comparison
    passes vacuously (0 hits)."""
    w34_path, cur_aids_new, old_test_ids, harvest_rows, old_by_track, _, _ = (
        _simulate_mapping_change_scenario(tmp_path)
    )
    bl = _make_blocklist(ft_artists=old_test_ids)
    raw_hits = sum(1 for r in harvest_rows if r["catalog_artist_id"] in bl.final_test_artist_ids)
    assert raw_hits == 0, (
        f"expected vacuous 0 raw hits without alignment, got {raw_hits}. "
        "This reproduces the synthetic harvest_731 id-space scenario: raw hits=0 despite mapped overlap."
    )


def test_post_mapping_change_harvest_overlap_detected_with_alignment(tmp_path: Path) -> None:
    """SYNTHETIC regression (harvest_731 id-space scenario): alignment detects the overlap
    that raw cross-space comparison misses."""
    w34_path, cur_aids_new, old_test_ids, harvest_rows, old_by_track, exp_direct, exp_group = (
        _simulate_mapping_change_scenario(tmp_path)
    )
    bl = _make_blocklist(ft_artists=old_test_ids)
    align_final_test_artist_ids_to_catalog(bl, cur_aids_new, wave34_manifest_path=w34_path)

    assert bl.final_test_artist_ids == {0, 2}
    aligned_hits = sum(1 for r in harvest_rows if r["catalog_artist_id"] in bl.final_test_artist_ids)
    assert aligned_hits == 8, f"expected 8 aligned hits, got {aligned_hits}"

    direct = 0
    group_only = 0
    for r in harvest_rows:
        if r["catalog_artist_id"] in bl.final_test_artist_ids:
            old_at_track = int(old_by_track[r["catalog_idx"]])
            if old_at_track in old_test_ids:
                direct += 1
            else:
                group_only += 1
    assert direct == exp_direct, f"expected {exp_direct} direct same-track, got {direct}"
    assert group_only == exp_group, f"expected {exp_group} canonical-group-only, got {group_only}"


def test_post_mapping_change_build_catalog_lookup_catches_overlap(tmp_path: Path) -> None:
    """SYNTHETIC regression: build_catalog_lookup with wave34 path catches the modeled
    overlap; without path fails closed."""
    packer, data_dir, emb_dir, original = _make_fake_packer_env(
        tmp_path, _simulate_mapping_change_scenario(tmp_path)[1], 12
    )
    w34_path, cur_aids_new, old_test_ids, _, _, _, _ = _simulate_mapping_change_scenario(tmp_path)

    try:
        # WITHOUT wave34 path + non-empty blocklist: must FAIL CLOSED (review blocker 1)
        bl_no_align = _make_blocklist(ft_artists=old_test_ids)
        with pytest.raises(ValueError, match="wave34 manifest missing"):
            packer.build_catalog_lookup(data_dir, emb_dir, bl_no_align, wave34_manifest_path=None)

        # WITH wave34 path: modeled overlap detected
        bl_align = _make_blocklist(ft_artists=old_test_ids)
        cat_align = packer.build_catalog_lookup(
            data_dir, emb_dir, bl_align, wave34_manifest_path=w34_path
        )
        expected_ft_tracks = {0, 1, 2, 3, 6, 7, 8, 9}
        assert cat_align["ft_artist_tracks"] == expected_ft_tracks, (
            f"expected ft_artist_tracks={expected_ft_tracks}, got {cat_align['ft_artist_tracks']}"
        )
        assert cat_align["artist_id_align_info"] is not None
    finally:
        packer.CatalogManifestIndex.from_manifests = original


def test_stored_vs_current_mapping_mismatch_wave0_case(tmp_path: Path) -> None:
    """SYNTHETIC regression (wave0-style scenario): simulates stored artist IDs coming from
    an OLD catalog mapping. Synthetic only -- real packed-shard impact remains unproven."""
    cur_aids_old = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.int64)
    cur_aids_new = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3], dtype=np.int64)

    w34_rows = [{"orig_idx": i, "artist_id": i // 2} for i in range(12)]
    w34_path = _write_wave34_manifest(tmp_path / "w34.json", w34_rows)

    stored_artist_ids = cur_aids_old.copy()
    old_test_ids = {1, 3}

    old_by_track = np.array([r["artist_id"] for r in w34_rows], dtype=np.int64)
    assert np.array_equal(stored_artist_ids, old_by_track)

    mismatch_count = int((stored_artist_ids != cur_aids_new).sum())
    assert mismatch_count > 0

    raw_old_hits = sum(1 for a in stored_artist_ids if int(a) in old_test_ids)
    assert raw_old_hits == 4, f"expected 4 raw old-space hits, got {raw_old_hits}"

    bl = _make_blocklist(ft_artists=old_test_ids)
    align_final_test_artist_ids_to_catalog(bl, cur_aids_new, wave34_manifest_path=w34_path)
    assert bl.final_test_artist_ids == {0, 2}
    new_space_hits = sum(1 for a in cur_aids_new if int(a) in bl.final_test_artist_ids)
    assert new_space_hits == 8, f"expected 8 new-space hits, got {new_space_hits}"


def test_canonical_group_only_vs_direct_same_track_distinction(tmp_path: Path) -> None:
    """SYNTHETIC regression: distinguish direct same-track overlap from canonical-group-only
    exposure in the modeled scenario."""
    w34_path, cur_aids_new, old_test_ids, harvest_rows, old_by_track, exp_direct, exp_group = (
        _simulate_mapping_change_scenario(tmp_path)
    )
    bl = _make_blocklist(ft_artists=old_test_ids)
    align_final_test_artist_ids_to_catalog(bl, cur_aids_new, wave34_manifest_path=w34_path)

    direct_rows = []
    group_only_rows = []
    for r in harvest_rows:
        if r["catalog_artist_id"] in bl.final_test_artist_ids:
            old_at_track = int(old_by_track[r["catalog_idx"]])
            if old_at_track in old_test_ids:
                direct_rows.append(r)
            else:
                group_only_rows.append(r)

    assert len(direct_rows) == 4
    direct_tracks = {r["catalog_idx"] for r in direct_rows}
    assert direct_tracks == {2, 3, 6, 7}

    assert len(group_only_rows) == 4
    group_tracks = {r["catalog_idx"] for r in group_only_rows}
    assert group_tracks == {0, 1, 8, 9}

    for r in group_only_rows:
        old_at_track = int(old_by_track[r["catalog_idx"]])
        assert old_at_track not in old_test_ids
