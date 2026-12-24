"""Deterministic CPU & adversarial mutant regression tests for Plane-1 P0 data/leakage fixes."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import build_700k_lake_manifest as lake  # noqa: E402
import build_731_harvest_manifest as b731  # noqa: E402
import eval_731_v3_hstu as ev731  # noqa: E402
import extract_731_v3_stores_v6e1 as ex731  # noqa: E402
import extract_aut_vocal_teachers as aut  # noqa: E402
import harvest_wave0_previews_colab as hw0  # noqa: E402
import pack_multi_source_taste_v2 as pv2  # noqa: E402
import repack_wave0_filter as rw0  # noqa: E402
from eigenrhythm.audio_hstu import AudioHSTUColBERT, AudioHSTUConfig  # noqa: E402
from eigenrhythm.data.zero_leakage_blocklist import AUDIT_ID_FIELDS, ZeroLeakageBlocklist  # noqa: E402
from eigenrhythm.harvest.leakage_gate import ZeroLeakageViolationError  # noqa: E402
from eigenrhythm.taste_xfmr.data_packer import ZeroLeakageBlocklist as BaseZeroLeakageBlocklist  # noqa: E402


# ---------------------------------------------------------------------------
# Killer #3: iTunes ID fields + Jamendo missing-identity drop & coverage gate
# ---------------------------------------------------------------------------


def test_itunes_ids_in_audit_fields_and_blocklist_mutant() -> None:
    assert "itunes_track_id" in AUDIT_ID_FIELDS
    assert "itunes_artist_id" in AUDIT_ID_FIELDS

    bl = ZeroLeakageBlocklist()
    bl.blocked_itunes_track_ids.add("123456789")
    bl.blocked_itunes_artist_ids.add("987654321")

    cand_t = {
        "source": "itunes_preview",
        "itunes_track_id": "123456789",
        "itunes_artist_id": "111",
        "artist": "Totally Clean Name",
        "title": "Totally Clean Title",
        "preview_url": "https://audio-ssl.itunes.apple.com/preview.m4a",
    }
    ok_t, r_t = hw0.filter_candidate(cand_t, covered_keys=set(), blocklist=bl)
    assert not ok_t and r_t == "blocked:blocked_itunes_track_id"

    cand_a = {
        "source": "itunes_preview",
        "itunes_track_id": "555",
        "itunes_artist_id": "987654321",
        "artist": "Totally Clean Name 2",
        "title": "Totally Clean Title 2",
        "preview_url": "https://audio-ssl.itunes.apple.com/preview.m4a",
    }
    ok_a, r_a = hw0.filter_candidate(cand_a, covered_keys=set(), blocklist=bl)
    assert not ok_a and r_a == "blocked:blocked_itunes_artist_id"


def test_jamendo_missing_artist_dropped_and_meta_map_recovers(tmp_path: Path) -> None:
    tsv = tmp_path / "jamendo.tsv"
    tsv.write_text(
        "TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n"
        "track_1\tartist_1\talbum_1\t01/1.mp3\t180.0\tgenre---rock\n"
        "track_2\tartist_2\talbum_2\t02/2.mp3\t190.0\tgenre---jazz\n",
        encoding="utf-8",
    )
    cat = {"jamendo_by_id": {}, "cat_idx_to_mbid": {}}
    mega = {
        "track_plays": np.zeros(4, dtype=np.int64),
        "track_users": np.zeros(4, dtype=np.int64),
        "track_sticky": np.zeros(4, dtype=np.int64),
        "track_ext_users": np.zeros(4, dtype=np.int64),
        "artist_plays": np.zeros(4, dtype=np.int64),
        "artist_users": np.zeros(4, dtype=np.int64),
    }

    rows_empty, st_empty = b731._build_jamendo_candidates(tsv, cat, mega, min_dur_s=45.0, max_dur_s=900.0)
    assert rows_empty == []
    assert st_empty["dropped_missing_artist_identity"] == 2

    rows_meta, st_meta = b731._build_jamendo_candidates(
        tsv,
        cat,
        mega,
        min_dur_s=45.0,
        max_dur_s=900.0,
        jamendo_meta_map={"track_2": {"artist": "Safe Jazz Trio", "title": "Blue Pine", "artist_mbid": ""}},
    )
    assert len(rows_meta) == 1
    assert rows_meta[0]["candidate_id"] == "jamendo_full:track_2"
    assert rows_meta[0]["artist"] == "Safe Jazz Trio"
    assert st_meta["dropped_missing_artist_identity"] == 1


# ---------------------------------------------------------------------------
# Killer #4 & #13: 700k lake joiner + full-length decode + multi-window + fp16 guard
# ---------------------------------------------------------------------------


def test_lake_joiner_all_prefixes_priority_dedup_and_fail_closed(tmp_path: Path) -> None:
    for required in ("wave0_previews", "raw_audio_731", "raw_audio_788_netlabels"):
        assert required in lake.LAKE_TAR_PREFIXES
        assert required in ex731.TAR_PREFIXES

    ordered = lake.filter_and_order_lake_tars(
        [
            "wave0_previews/shard_0.tar",
            "raw_audio_731/shard_0.tar",
            "raw_audio_788_netlabels/shard_0.tar",
            "wave3_pack/audio_shards/s0.tar",
            "wave4_expansion/audio_shards/s0.tar",
            "unrelated/ignore.tar",
        ]
    )
    assert [r["source_prefix"] for r in ordered] == [
        "raw_audio_731",
        "raw_audio_788_netlabels",
        "wave3_pack/audio_shards",
        "wave4_expansion/audio_shards",
        "wave0_previews",
    ]

    bl = ZeroLeakageBlocklist()
    bl.add_blocked_track_meta({"artist": "Blocked Band", "title": "Song"})
    rows, rep = lake.join_lake_entries(
        [
            {"stem": "trk1", "source_prefix": "wave0_previews", "duration_s": 30.0, "artist": "Clean Artist", "title": "A"},
            {"stem": "trk1", "source_prefix": "raw_audio_731", "duration_s": 210.0, "artist": "Clean Artist", "title": "A"},
            {"stem": "trk_bad", "source_prefix": "raw_audio_731", "duration_s": 180.0, "artist": "Blocked Band", "title": "X"},
            {"stem": "trk_noart", "source_prefix": "raw_audio_731", "duration_s": 180.0, "artist": "", "title": "Y"},
        ],
        blocklist=bl,
    )
    assert len(rows) == 1
    assert rows[0]["stem"] == "trk1"
    assert rows[0]["source_prefix"] == "raw_audio_731"
    assert rows[0]["is_full_length"] is True
    assert rep["stats"]["dropped_blocked"] == 1
    assert rep["stats"]["dropped_missing_artist"] == 1

    with pytest.raises(ZeroLeakageViolationError):
        lake.join_lake_entries(
            [{"stem": "trk_bad", "source_prefix": "raw_audio_731", "artist": "Blocked Band", "title": "X"}],
            blocklist=bl,
            raise_on_violation=True,
        )

    # Scan local tar headers without extracting audio bytes
    tar_p = tmp_path / "shard_0.tar"
    with tarfile.open(tar_p, "w") as tf:
        man_b = json.dumps({"tracks": [{"arcname": "abc.opus", "artist": "Clean", "duration_s": 120.0}]}).encode()
        ti = tarfile.TarInfo("manifest.json")
        ti.size = len(man_b)
        tf.addfile(ti, io.BytesIO(man_b))
        aud_b = b"OggS" + b"0" * 64
        ta = tarfile.TarInfo("abc.opus")
        ta.size = len(aud_b)
        tf.addfile(ta, io.BytesIO(aud_b))
    scanned = lake.scan_local_tar_members(tar_p, source_prefix="raw_audio_731")
    assert len(scanned) == 1 and scanned[0]["stem"] == "abc" and scanned[0]["duration_s"] == 120.0


def test_full_length_decode_multi_window_and_fp16_overflow_fail_closed(tmp_path: Path) -> None:
    sr = ex731.SAMPLE_RATE
    # 75 seconds audio must NOT be silently truncated to 30 seconds
    n_samples = int(75 * sr)
    wav_in = np.full((n_samples, 2), 0.1, dtype=np.float32)
    wav_p = tmp_path / "full_75s.wav"
    sf.write(wav_p, wav_in, sr)
    decoded = ex731.decode_stereo_24k(wav_p.read_bytes())
    assert decoded.shape == (2, n_samples)

    win, mask = ex731.slice_multi_windows(decoded, max_windows=8)
    assert win.shape[0] == 8
    assert int(mask.sum()) == 5  # ceil(75/15) == 5 windows > old 2-window cap!

    # Killer #13 mutant: finite in fp32 (1e5) overflows to +Inf in fp16 -> MUST fail closed
    overflow_arr = np.array([1.0, 1e5], dtype=np.float32)
    assert np.isfinite(overflow_arr).all()
    with pytest.raises(RuntimeError, match="fp16 overflow"):
        ex731.safe_cast_fp16(overflow_arr, label="test_overflow")

    # Finite in both fp32 and fp16 passes
    ok = ex731.safe_cast_fp16(np.array([0.5, -0.25], dtype=np.float32), label="ok")
    assert ok.dtype == np.float16 and np.isfinite(ok).all()


# ---------------------------------------------------------------------------
# Stage-1 vocal-gated Qwen3-ASR-1.7B AuT extractor (continuous p_vocal gate)
# ---------------------------------------------------------------------------


def test_aut_vocal_gated_extractor_continuous_gate_and_mutants(tmp_path: Path) -> None:
    w = aut.compute_continuous_vocal_gate([0.0, 0.2, 0.45, 0.7, 1.0], low=0.2, high=0.7)
    np.testing.assert_allclose(w, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-5)

    for bad in ([float("nan")], [float("inf")], [-0.1], [1.1]):
        with pytest.raises(ValueError):
            aut.compute_continuous_vocal_gate(bad)

    calls: list[int] = []
    vad_map = {0: 0.05, 1: 0.45, 2: 0.90}
    items = [(i, np.full((2, 100), float(i + 1) * 0.1, dtype=np.float32)) for i in range(3)]

    def _vad(wav: np.ndarray) -> float:
        key = int(round(float(wav[0, 0]) * 10.0)) - 1
        return vad_map[key]

    def _enc(wavs: list[np.ndarray]) -> np.ndarray:
        calls.append(len(wavs))
        rng = np.random.default_rng(7)
        return rng.standard_normal((len(wavs), 16)).astype(np.float32)

    out_dir = tmp_path / "aut"
    summary = aut.extract_aut_vocal_teachers(
        items, n_items=4, out_dir=out_dir, vad_fn=_vad, encoder_fn=_enc, teacher_dim=16, batch_size=8
    )
    assert summary["n_extracted"] == 2
    assert summary["n_gated_skip"] == 1
    assert calls == [2]  # instrumental item 0 never entered AuT encoder

    emb = np.load(out_dir / "vocal_teacher_emb.npy")
    msk = np.load(out_dir / "vocal_teacher_mask.npy")
    wgt = np.load(out_dir / "vocal_teacher_weight.npy")
    assert emb.dtype == np.float16 and np.isfinite(emb).all()
    assert msk.tolist() == [False, True, True, False]
    np.testing.assert_allclose(wgt, [0.0, 0.5, 1.0, 0.0], atol=1e-5)

    # Zero-norm mutant fails closed
    with pytest.raises(RuntimeError, match="zero-norm"):
        aut.extract_aut_vocal_teachers(
            [(0, np.ones((2, 10), dtype=np.float32))],
            n_items=2,
            out_dir=tmp_path / "aut_bad",
            vad_fn=lambda _w: 0.9,
            encoder_fn=lambda ws: np.zeros((len(ws), 16), dtype=np.float32),
            teacher_dim=16,
        )


# ---------------------------------------------------------------------------
# Killer #9: eval leakage holes (ZCA mask, union allow mask, CSLS, content hash)
# ---------------------------------------------------------------------------


def test_eval_killer9_zca_requires_allow_mask_union_r6_and_csls_isolation(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    asp = rng.standard_normal((20, 8, 16)).astype(np.float32)

    # 1. Fallback ZCA without allow_mask MUST fail closed
    with pytest.raises(ValueError, match="requires an explicit allow_mask"):
        ev731.prepare_eval_aspects_for_hstu(
            asp, {}, is_phase2_encoder_npz=False, fallback_apply_p01_zca=True, allow_mask=None
        )

    # 2. build_eval_allow_mask UNIONS c_test_tracks, test_tracks, AND r6_test_tracks (+ artist siblings)
    arts = np.repeat(np.arange(10, dtype=np.int64), 2)  # [0,0,1,1,...,9,9]
    mask = ev731.build_eval_allow_mask(
        20,
        suite="bench_p6",
        eval_users=[{"c_test_tracks": [2], "test_tracks": [6], "r6_test_tracks": [10]}],
        track_artist_ids=arts,
    )
    for bad in (2, 3, 6, 7, 10, 11):
        assert not mask[bad]
    assert mask[0] and mask[4] and mask[12]

    # ug1k c_splits union includes r6_test_tracks too
    corpus = {"c_splits": [SimpleNamespace(test_tracks=[2], r6_test_tracks=[14])]}
    ug_mask = ev731.build_eval_allow_mask(20, suite="ug1k", corpus=corpus, track_artist_ids=arts)
    for bad in (2, 3, 14, 15):
        assert not ug_mask[bad]

    # 3. CSLS mutant: perturbing held-out rows gives EXACT 0.0 diff on allowed rows' hubness
    x = rng.standard_normal((20, 16)).astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    x_mut = x.copy()
    held_idx = np.flatnonzero(~mask)
    x_mut[held_idx] = -x_mut[held_idx] * 0.5 + 3.0
    x_mut[held_idx] /= np.maximum(np.linalg.norm(x_mut[held_idx], axis=-1, keepdims=True), 1e-8)

    r1 = ev731._compute_csls_r_cpu(x, k=5, allow_mask=mask)
    r2 = ev731._compute_csls_r_cpu(x_mut, k=5, allow_mask=mask)
    np.testing.assert_array_equal(r1[mask], r2[mask])

    # 4. score_hstu_catalog CSLS isolation under held-out aspect perturbation
    cfg = AudioHSTUConfig.tiny()
    hstu = AudioHSTUColBERT(cfg).eval()
    N, M, D = 20, cfg.n_aspects, cfg.d_aspect
    cat_asp = rng.standard_normal((N, M, D)).astype(np.float32)
    cat_asp_mut = cat_asp.copy()
    cat_asp_mut[held_idx] = 5.0
    cat_arc = rng.standard_normal((N, cfg.n_arc_tokens, D)).astype(np.float32)
    cat_dyn = rng.standard_normal((N, 16)).astype(np.float32)
    ub = {
        "h_idx": np.array([[0, 1, 4, 5]], dtype=np.int64),
        "h_mask": np.ones((1, 4), dtype=bool),
        "h_tier": np.zeros((1, 4), dtype=np.int64),
        "h_dt": np.full((1, 4), 120.0, dtype=np.float32),
        "h_sess": np.zeros((1, 4), dtype=np.int64),
        "h_plays": np.ones((1, 4), dtype=np.float32),
        "h_comp": np.full((1, 4), 0.8, dtype=np.float32),
        "s_idx": np.array([[0, 1]], dtype=np.int64),
        "s_plays": np.ones((1, 2), dtype=np.float32),
        "s_sticky": np.zeros((1, 2), dtype=np.float32),
        "s_mask": np.ones((1, 2), dtype=bool),
    }
    o1 = ev731.score_hstu_catalog(hstu, cat_asp, cat_arc, cat_dyn, ub, device=torch.device("cpu"), allow_mask=mask)
    o2 = ev731.score_hstu_catalog(hstu, cat_asp_mut, cat_arc, cat_dyn, ub, device=torch.device("cpu"), allow_mask=mask)
    np.testing.assert_allclose(o1["scores_csls"][:, mask], o2["scores_csls"][:, mask], atol=1e-6)

    # 5. Content-hash fingerprint catches same-size, mtime-preserving replacement
    ck = tmp_path / "ckpt.pt"
    ck.write_bytes(b"AAAA" * 100)
    st = ck.stat()
    fp1 = ev731._ckpt_fingerprint(ck)
    ck.write_bytes(b"BBBB" * 100)
    os.utime(ck, ns=(st.st_atime_ns, st.st_mtime_ns))
    fp2 = ev731._ckpt_fingerprint(ck)
    assert fp1.startswith("sha256:") and fp1 != fp2


# ---------------------------------------------------------------------------
# Plane-1 P0-CORRUPT cluster
# ---------------------------------------------------------------------------


def test_data_packer_imports_wave4_artists_and_stopword_closure(tmp_path: Path) -> None:
    w4_dir = tmp_path / "wave4_expansion"
    w4_dir.mkdir(parents=True)
    (w4_dir / "wave4_blocklist.json").write_text(
        json.dumps(
            {
                "blocked_artists": ["Rare Wave4 Only"],
                "blocked_artists_collapsed": ["gluedband"],
                "blocked_ensemble_bases": ["Solo Jazz Guy"],
                "blocked_artist_mbids": ["22222222-3333-4444-5555-666666666666"],
                "blocked_deezer_artist_ids": ["777"],
                "blocked_itunes_artist_ids": ["888"],
            }
        ),
        encoding="utf-8",
    )
    bl = BaseZeroLeakageBlocklist.from_data_dir(tmp_path, block_ug1k_metadata=True)
    assert bl.is_track_blocked(artist="The Rare Wave4 Only")[0]
    assert bl.is_track_blocked(artist="The GluedBand")[0]
    assert bl.is_track_blocked(artist="GluedBand The")[0]
    assert bl.is_track_blocked(art_mbid="22222222-3333-4444-5555-666666666666")[0]
    assert "777" in bl.blocked_deezer_artist_ids
    assert "888" in bl.blocked_itunes_artist_ids

    # Foreign-only mode (block_ug1k_metadata=False, block_ug1k_eval_tracks=False) must NOT import wave4 union blocklist
    bl_no_ug = BaseZeroLeakageBlocklist.from_data_dir(
        tmp_path, block_ug1k_metadata=False, block_ug1k_eval_tracks=False
    )
    assert not bl_no_ug.is_track_blocked(artist="Rare Wave4 Only")[0]


def test_preview_harvester_resume_integrity_and_orphan_tar_guard(tmp_path: Path) -> None:
    class _Drive:
        def __init__(self) -> None:
            self.files: dict[str, bytes] = {}

        def list_files(self, folder_id: str, *, suffix: str | None = None):
            out = []
            for k, v in self.files.items():
                if suffix is None or k.endswith(suffix):
                    out.append({"id": k, "name": k, "size": len(v), "md5Checksum": hashlib.md5(v).hexdigest()})
            return out

        def download_bytes(self, fid: str) -> bytes:
            return self.files[fid]

    drv = _Drive()
    good_tar = b"good-tar-bytes"
    bad_tar = b"tampered-tar-bytes"
    drv.files["wave0_preview_shard_0000_0000.tar"] = good_tar
    drv.files["wave0_preview_shard_0000_0000.tar.json"] = json.dumps(
        {
            "tar_bytes": len(good_tar),
            "tar_md5": hashlib.md5(good_tar).hexdigest(),
            "tar_sha256": hashlib.sha256(good_tar).hexdigest(),
            "completed_candidate_ids": ["itunes_preview:ok"],
        }
    ).encode()
    # Mismatched tar_bytes + tar_md5 MUST be rejected
    drv.files["wave0_preview_shard_0000_0001.tar"] = bad_tar
    drv.files["wave0_preview_shard_0000_0001.tar.json"] = json.dumps(
        {
            "tar_bytes": len(bad_tar) + 99,
            "tar_md5": "0" * 32,
            "completed_candidate_ids": ["itunes_preview:bad"],
        }
    ).encode()
    # Orphan tar with NO sidecar MUST NOT advance part_idx
    drv.files["wave0_preview_shard_0000_0007.tar"] = b"orphan"

    packer = hw0.PreviewShardPacker(
        tmp_path / "w", drv, "f", shard_index=0, target_shard_bytes=1 << 20, min_free_disk_gib=0.0, upload_workers=1
    )
    added = packer.sync_resume_from_drive()
    assert added == 1
    assert packer.completed_ids == {"itunes_preview:ok"}
    assert packer.part_idx == 1  # NOT 8 (orphan tar ignored) and NOT 2 (corrupt pair rejected)
    packer.close()

    # _default_work_dir rejects unreachable capacity requirement cleanly
    wd = hw0._default_work_dir(min_free_gib=1e9)
    assert wd == Path.cwd() / "wave0_preview_tmp"


def test_repack_wave0_recomputes_causal_signals_and_drops_short_users(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    # User 0: events [0, 1(BLOCKED), 0, 2, 3, 4] -> after dropping 1, 5 events remain and delta_prev_sec must update!
    # User 1: events [0, 1(BLOCKED), 2] -> after dropping 1, only 2 events remain (<4) -> MUST be dropped!
    u0_it = np.array([0, 1, 0, 2, 3, 4], dtype=np.int32)
    u0_ts = np.array([1000, 1020, 1200, 1400, 1600, 1800], dtype=np.int64)
    u1_it = np.array([0, 1, 2], dtype=np.int32)
    u1_ts = np.array([2000, 2020, 2200], dtype=np.int64)
    it = np.concatenate([u0_it, u1_it])
    ts = np.concatenate([u0_ts, u1_ts])
    ar = it.copy()
    n = len(it)
    np.save(src / "user_ptr.npy", np.array([0, 6, 9], dtype=np.int64))
    np.save(src / "user_split.npy", np.array([0, 0], dtype=np.uint8))
    np.save(src / "user_hash.npy", np.zeros((2, 12), dtype=np.uint8))
    np.save(src / "item_idx.npy", it)
    np.save(src / "artist_id.npy", ar)
    np.save(src / "timestamp.npy", ts)
    np.save(src / "source_id.npy", np.zeros(n, dtype=np.uint8))
    # Poison stale derived arrays with sentinel values to prove they are recomputed
    np.save(src / "delta_prev_sec.npy", np.full(n, 999999.0, dtype=np.float32))
    np.save(src / "plays_so_far_track.npy", np.full(n, 99, dtype=np.int32))
    np.save(src / "session_boundary.npy", np.full(n, 1, dtype=np.uint8))

    info = rw0.filter_and_repack_arrays(
        src,
        dst,
        artist_ids_cat=np.arange(10, dtype=np.int32),
        all_blocked_tracks={1},
        train_only_blocked=set(),
        aligned_ft_artists=set(),
        aligned_val_artists=set(),
        ft_track_indices=set(),
        min_seq_len=4,
    )
    assert info["n_users"] == 1
    assert info["n_dropped_short_users"] == 1
    assert info["derived_signals_recomputed"] is True

    dp = np.load(dst / "delta_prev_sec.npy")
    sb = np.load(dst / "session_boundary.npy")
    ps = np.load(dst / "plays_so_far_track.npy")
    np.testing.assert_allclose(dp, [0.0, 200.0, 200.0, 200.0, 200.0])
    np.testing.assert_array_equal(sb, [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(ps, [1, 2, 1, 1, 1])


def test_feedback_timestamp_fail_closed() -> None:
    assert pv2._parse_iso_ts(None) == -1
    assert pv2._parse_iso_ts("") == -1
    assert pv2._parse_iso_ts("not-a-timestamp") == -1
    assert pv2._parse_iso_ts(float("nan")) == -1
    assert pv2._parse_iso_ts(True) == -1
    assert pv2._parse_iso_ts(0) == -1
    assert pv2._parse_iso_ts("2025-01-01T00:00:00Z") > 0

    # Unparseable/zero fb_ts MUST NOT apply to any event
    assert pv2.resolve_causal_feedback_for_event(1_700_000_000, (-1, 0)) == 0
    assert pv2.resolve_causal_feedback_for_event(1_700_000_000, (-1, -1)) == 0
    # Future feedback MUST NOT apply to earlier event
    assert pv2.resolve_causal_feedback_for_event(1_700_000_000, (-1, 1_700_000_100)) == 0
    # Past/contemporary valid feedback applies
    assert pv2.resolve_causal_feedback_for_event(1_700_000_100, (-1, 1_700_000_000)) == -1
