"""Deterministic CPU + adversarial mutant tests for Audit-2 Data / Plane-1 / Stage-1-2 blockers (B1, B2, B5, B7)."""

from __future__ import annotations

import hashlib
import io
import json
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
import extract_731_v3_stores_v6e1 as ex731  # noqa: E402
import extract_aut_vocal_teachers as aut  # noqa: E402
import repack_wave0_filter as rw0  # noqa: E402
from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist  # noqa: E402

MAIN_REPO = Path("/home/q/Development/Projects/music-discovery")


def _make_wav_bytes(wav_stereo: np.ndarray, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav_stereo.T.astype(np.float32), sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def _make_vocal_like_signal(dur_s: float = 4.0, sr: int = 24000) -> np.ndarray:
    """Center-panned harmonic vocal-band (500/1000/1500/2000 Hz) signal with 4 Hz syllabic modulation."""
    t = np.linspace(0.0, dur_s, int(dur_s * sr), endpoint=False, dtype=np.float32)
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 4.0 * t)) ** 2
    carrier = (
        0.45 * np.sin(2.0 * np.pi * 520.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 1040.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 1560.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 2080.0 * t)
    )
    mono = (0.3 * env * carrier).astype(np.float32)
    return np.stack([mono, mono], axis=0)


def _make_subbass_signal(dur_s: float = 4.0, sr: int = 24000) -> np.ndarray:
    """Pure 60 Hz sub-bass drone (no vocal formant energy)."""
    t = np.linspace(0.0, dur_s, int(dur_s * sr), endpoint=False, dtype=np.float32)
    s = (0.3 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
    return np.stack([s, s], axis=0)


# ---------------------------------------------------------------------------
# B2: repack_wave0_filter strict causal-signal verifier + repack_version=2
# ---------------------------------------------------------------------------


def _build_tiny_repacked_shards(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    u0_it = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    u0_ts = np.array([1000, 1100, 1200, 5000, 5120], dtype=np.int64)
    u1_it = np.array([2, 3, 4, 5], dtype=np.int32)
    u1_ts = np.array([2000, 2050, 2100, 2150], dtype=np.int64)
    it = np.concatenate([u0_it, u1_it])
    ts = np.concatenate([u0_ts, u1_ts])
    n = len(it)
    np.save(src / "user_ptr.npy", np.array([0, 5, 9], dtype=np.int64))
    np.save(src / "user_split.npy", np.array([0, 1], dtype=np.uint8))  # u0 train, u1 val
    np.save(src / "user_hash.npy", np.zeros((2, 12), dtype=np.uint8))
    np.save(src / "item_idx.npy", it)
    np.save(src / "artist_id.npy", it.copy())
    np.save(src / "timestamp.npy", ts)
    np.save(src / "source_id.npy", np.zeros(n, dtype=np.uint8))
    info = rw0.filter_and_repack_arrays(
        src,
        dst,
        artist_ids_cat=np.arange(10, dtype=np.int32),
        all_blocked_tracks=set(),
        train_only_blocked=set(),
        aligned_ft_artists=set(),
        aligned_val_artists={5},
        ft_track_indices=set(),
        min_seq_len=4,
    )
    assert info["repack_version"] == rw0.REPACK_SCHEMA_VERSION == 2
    assert info["causal_signals_verified"] is True
    (dst / "manifest.json").write_text(
        json.dumps(
            {
                "zero_overlap_verified": True,
                "repack_version": rw0.REPACK_SCHEMA_VERSION,
                "causal_signals_verified": True,
            }
        ),
        encoding="utf-8",
    )
    return dst


def test_b2_repack_causal_verifier_passes_and_catches_all_mutants(tmp_path: Path) -> None:
    dst = _build_tiny_repacked_shards(tmp_path)
    rep = rw0.verify_repacked_shards(dst, min_seq_len=4, require_manifest_v2=True)
    assert rep["causal_signals_verified"] is True
    assert rep["n_users_verified"] == 2
    assert rep["delta_prev_mismatched_events"] == 0
    assert rep["users_lt_min_seq"] == 0

    # Mutant 1: stale manifest (zero_overlap_verified=True but missing repack_version=2) MUST fail closed
    (dst / "manifest.json").write_text(json.dumps({"zero_overlap_verified": True}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="repack_version"):
        rw0.verify_repacked_shards(dst, min_seq_len=4, require_manifest_v2=True)

    # Restore manifest v2 for array-level mutants
    (dst / "manifest.json").write_text(
        json.dumps({"zero_overlap_verified": True, "repack_version": 2, "causal_signals_verified": True}),
        encoding="utf-8",
    )

    # Mutant 2: stale delta_prev_sec on a single event
    dp_orig = np.load(dst / "delta_prev_sec.npy").copy()
    dp_bad = dp_orig.copy()
    dp_bad[1] += 1.0
    np.save(dst / "delta_prev_sec.npy", dp_bad)
    with pytest.raises(RuntimeError, match="causal signal invariant"):
        rw0.verify_repacked_shards(dst, min_seq_len=4, require_manifest_v2=True)

    # Mutant 3: NaN in delta_prev_sec
    dp_nan = dp_orig.copy()
    dp_nan[2] = np.nan
    np.save(dst / "delta_prev_sec.npy", dp_nan)
    with pytest.raises(RuntimeError, match="causal signal invariant"):
        rw0.verify_repacked_shards(dst, min_seq_len=4, require_manifest_v2=True)
    np.save(dst / "delta_prev_sec.npy", dp_orig)

    # Mutant 4: val user with nonzero is_one_and_done_90d_target
    oad_orig = np.load(dst / "is_one_and_done_90d_target.npy").copy()
    oad_bad = oad_orig.copy()
    oad_bad[6] = 1  # belongs to val user u1
    np.save(dst / "is_one_and_done_90d_target.npy", oad_bad)
    np.save(dst / "one_and_done_flag.npy", oad_bad)
    with pytest.raises(RuntimeError, match="causal signal invariant"):
        rw0.verify_repacked_shards(dst, min_seq_len=4, require_manifest_v2=True)
    np.save(dst / "is_one_and_done_90d_target.npy", oad_orig)
    np.save(dst / "one_and_done_flag.npy", oad_orig)

    # Mutant 5: short user (< 4 events)
    up_orig = np.load(dst / "user_ptr.npy").copy()
    np.save(dst / "user_ptr.npy", np.array([0, 6, 9], dtype=np.int64))  # u1 now len 3 < 4
    with pytest.raises(RuntimeError, match="causal signal invariant"):
        rw0.verify_repacked_shards(dst, min_seq_len=4, require_manifest_v2=True)
    np.save(dst / "user_ptr.npy", up_orig)


def test_b1_main_repo_and_worktree_harvest_manifest_sha256_and_audit_ro() -> None:
    main_man = MAIN_REPO / "outputs/harvest_731/harvest_731_manifest.jsonl.zst"
    main_aud = MAIN_REPO / "outputs/harvest_731/zero_leakage_audit.json"
    if not main_man.is_file() or not main_aud.is_file():
        pytest.skip("main repo harvest_731 manifest not present")
    aud = json.loads(main_aud.read_text(encoding="utf-8"))
    assert aud["zero_overlap_verified"] is True
    assert int(aud["total_violations"]) == 0
    assert int(aud["n_rows_audited"]) > 100_000
    wt_man = _REPO_ROOT / "outputs/harvest_731/harvest_731_manifest.jsonl.zst"
    if wt_man.is_file():
        h_main = hashlib.sha256(main_man.read_bytes()).hexdigest()
        h_wt = hashlib.sha256(wt_man.read_bytes()).hexdigest()
        assert h_main == h_wt, f"manifest sha256 drift between worktree ({h_wt}) and main repo ({h_main})"


def test_b2_real_main_repo_mega_shards_manifest_v2_ro() -> None:
    man_p = MAIN_REPO / "outputs/wave0_multi_source_mega/shards/manifest.json"
    if not man_p.is_file():
        pytest.skip("main repo mega shards not present")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert int(man.get("repack_version", 0)) >= 2
    assert man.get("causal_signals_verified") is True
    assert man.get("zero_overlap_verified") is True
    cv = man.get("causal_verification") or {}
    assert cv.get("users_lt_min_seq") == 0
    assert cv.get("delta_prev_mismatched_events") == 0
    assert cv.get("delta_prev_mismatched_users") == 0
    assert int(cv.get("n_users_verified", 0)) == int(man["n_users"])


# ---------------------------------------------------------------------------
# B5-a: extract_aut_vocal_teachers CLI, 24k->16k resampler, VAD scorer
# ---------------------------------------------------------------------------


def test_b5_aut_resample_24k_to_16k_and_spectral_vad_mutants() -> None:
    # 24 kHz stereo -> 16 kHz mono exact length ratio 2/3
    voc = _make_vocal_like_signal(dur_s=3.0, sr=24000)
    r16 = aut.resample_to_16k_mono(voc, src_sr=24000, target_sr=16000)
    assert r16.ndim == 1 and r16.dtype == np.float32
    assert r16.shape == (48000,)
    assert np.isfinite(r16).all()

    # Non-finite input fails closed
    bad = voc.copy()
    bad[0, 10] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        aut.resample_to_16k_mono(bad)
    with pytest.raises(RuntimeError, match="non-finite"):
        aut.estimate_vocal_presence(bad)

    # Spectral VAD distinguishes silence/sub-bass from modulated vocal formants
    p_sil = aut.estimate_vocal_presence(np.zeros((2, 24000), dtype=np.float32), sr=24000)
    p_sub = aut.estimate_vocal_presence(_make_subbass_signal(dur_s=3.0, sr=24000), sr=24000)
    p_voc = aut.estimate_vocal_presence(voc, sr=24000)
    assert p_sil == 0.0
    assert p_sub < 0.20, f"sub-bass should gate skip, got p_vocal={p_sub}"
    assert p_voc > 0.50, f"vocal-like signal should pass gate, got p_vocal={p_voc}"


def test_b5_aut_cli_tar_streaming_end_to_end_and_fail_closed(tmp_path: Path) -> None:
    # Still fail-closed when --lake-manifest is omitted
    with pytest.raises(SystemExit, match="--lake-manifest is required"):
        aut.main(["--out-dir", str(tmp_path / "fail_out")])

    # Build a local tar with 2 tracks: 1 sub-bass (gated skip) + 1 vocal-like (encoded)
    tar_root = tmp_path / "tars"
    tar_dir = tar_root / "raw_audio_731"
    tar_dir.mkdir(parents=True)
    tar_p = tar_dir / "shard_0.tar"
    with tarfile.open(tar_p, "w") as tf:
        for name, sig in (("trk_sub.wav", _make_subbass_signal(3.0)), ("trk_voc.wav", _make_vocal_like_signal(3.0))):
            raw = _make_wav_bytes(sig, sr=24000)
            ti = tarfile.TarInfo(name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    lake_man = tmp_path / "lake_manifest.json"
    lake_man.write_text(
        json.dumps(
            {
                "report": {"zero_overlap_verified": True},
                "tars": [{"tar_path": "raw_audio_731/shard_0.tar", "source_prefix": "raw_audio_731"}],
                "tracks": [
                    {"stem": "trk_sub", "tar_path": "raw_audio_731/shard_0.tar", "archive_member": "trk_sub.wav"},
                    {"stem": "trk_voc", "tar_path": "raw_audio_731/shard_0.tar", "archive_member": "trk_voc.wav"},
                ],
            }
        ),
        encoding="utf-8",
    )

    seen_16k_lens: list[int] = []

    def _fake_aut_encoder(wavs: list[np.ndarray]) -> np.ndarray:
        for w in wavs:
            r16 = aut.resample_to_16k_mono(w, src_sr=24000, target_sr=16000)
            seen_16k_lens.append(int(r16.shape[0]))
        rng = np.random.default_rng(19)
        return rng.standard_normal((len(wavs), 32)).astype(np.float32)

    out_dir = tmp_path / "aut_out"
    rc = aut.main(
        [
            "--lake-manifest",
            str(lake_man),
            "--local-tar-root",
            str(tar_root),
            "--out-dir",
            str(out_dir),
            "--teacher-dim",
            "32",
            "--batch-size",
            "4",
        ],
        encoder_fn=_fake_aut_encoder,
    )
    assert rc == 0
    assert seen_16k_lens == [48000]  # only vocal track entered encoder!
    emb = np.load(out_dir / "vocal_teacher_emb.npy")
    msk = np.load(out_dir / "vocal_teacher_mask.npy")
    wgt = np.load(out_dir / "vocal_teacher_weight.npy")
    assert emb.shape == (2, 32) and emb.dtype == np.float16 and np.isfinite(emb).all()
    assert msk.tolist() == [False, True]
    assert wgt[0] == 0.0 and wgt[1] > 0.5
    stems_doc = json.loads((out_dir / "item_stems.json").read_text(encoding="utf-8"))
    assert stems_doc["stems"] == ["trk_sub", "trk_voc"]

    # Unverified lake manifest fails closed
    bad_man = tmp_path / "bad_lake.json"
    bad_man.write_text(json.dumps({"report": {"zero_overlap_verified": False}, "tracks": [{"stem": "x"}]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="zero_overlap_verified=False"):
        aut.load_lake_manifest_for_aut(bad_man)


# ---------------------------------------------------------------------------
# B5-b: build_700k_lake_manifest 0-row fail-closed, .tar.json sidecar, alignment
# ---------------------------------------------------------------------------


def test_b5_lake_manifest_zero_row_fail_closed_and_sidecar_support(tmp_path: Path) -> None:
    bl = ZeroLeakageBlocklist()
    bl.add_blocked_track_meta({"artist": "Blocked Band", "title": "Song"})

    # 0 rows MUST NEVER claim zero_overlap_verified=True
    rows_0, rep_0 = lake.join_lake_entries([], blocklist=bl)
    assert rows_0 == []
    assert rep_0["zero_overlap_verified"] is False
    with pytest.raises(RuntimeError, match="0 kept lake entries"):
        lake.join_lake_entries([], blocklist=bl, fail_on_empty=True)

    # External `.tar.json` sidecar metadata recovery (no internal manifest.json inside tar!)
    tar_dir = tmp_path / "wave0_previews"
    tar_dir.mkdir(parents=True)
    tar_p = tar_dir / "shard_0.tar"
    with tarfile.open(tar_p, "w") as tf:
        raw = b"OggS" + b"X" * 128
        ti = tarfile.TarInfo("preview_42.opus")
        ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))

    sidecar_p = Path(f"{tar_p}.json")
    sidecar_p.write_text(
        json.dumps(
            {
                "tar_bytes": tar_p.stat().st_size,
                "tracks": [
                    {
                        "arcname": "preview_42.opus",
                        "artist": "Clean Preview Artist",
                        "title": "Sidecar Song",
                        "duration_s": 30.0,
                        "itunes_track_id": "999888",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    scanned = lake.scan_local_tar_members(tar_p, source_prefix="wave0_previews")
    assert len(scanned) == 1
    assert scanned[0]["artist"] == "Clean Preview Artist"
    assert scanned[0]["itunes_track_id"] == "999888"

    kept, rep = lake.join_lake_entries(scanned, blocklist=bl, fail_on_empty=True)
    assert len(kept) == 1 and rep["zero_overlap_verified"] is True

    # Corrupt sidecar tar_bytes fails closed
    sidecar_p.write_text(json.dumps({"tar_bytes": 1, "tracks": []}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="tar_bytes"):
        lake.scan_local_tar_members(tar_p, source_prefix="wave0_previews")


def test_b5_lake_manifest_aligns_final_test_artist_ids(tmp_path: Path) -> None:
    # Build minimal synthetic catalog + wave34 manifest where wave34 artist_id 77 maps to current catalog artist_id 0
    data_dir = tmp_path / "data"
    emb_dir = data_dir / "wave4_v231_polish_embeddings"
    w3_dir = data_dir / "wave3_dataprep"
    emb_dir.mkdir(parents=True)
    w3_dir.mkdir(parents=True)
    (emb_dir / "manifest.json").write_text(json.dumps({"track_ids": ["trk_0", "trk_1"]}), encoding="utf-8")
    (w3_dir / "wave3_audio_manifest.jsonl").write_text(
        json.dumps({"track_id": "trk_0", "artist": "FT Artist", "title": "S0"}) + "\n"
        + json.dumps({"track_id": "trk_1", "artist": "Clean Artist", "title": "S1"}) + "\n",
        encoding="utf-8",
    )
    w34_p = tmp_path / "wave34_train_manifest.json"
    w34_p.write_text(
        json.dumps([{"orig_idx": 0, "artist_id": 77}, {"orig_idx": 1, "artist_id": 88}]),
        encoding="utf-8",
    )

    bl = ZeroLeakageBlocklist()
    bl.final_test_artist_ids.add(77)
    bl.final_test_track_indices.add(0)
    info = lake.align_lake_blocklist_to_catalog(
        bl, data_dir=data_dir, catalog_emb_dir=emb_dir, wave34_manifest_path=w34_p
    )
    assert bl.artist_id_space_aligned is True
    assert 0 in bl.final_test_artist_ids and 77 not in bl.final_test_artist_ids
    assert info["aligned_final_test_artist_ids"] == 1

    rows, rep = lake.join_lake_entries(
        [
            {"stem": "a", "source_prefix": "raw_audio_731", "artist": "Unrelated", "catalog_artist_id": 0},
            {"stem": "b", "source_prefix": "raw_audio_731", "artist": "Safe", "catalog_artist_id": 1},
        ],
        blocklist=bl,
        fail_on_empty=True,
    )
    assert [r["stem"] for r in rows] == ["b"]
    assert rep["stats"]["dropped_blocked"] == 1


# ---------------------------------------------------------------------------
# B5-c: extract_731_v3_stores_v6e1 decoupled 700k lake, local tars, compact store
# ---------------------------------------------------------------------------


def test_b5_extract_v3_footprint_math_and_blowup_fail_closed(tmp_path: Path) -> None:
    fp_otf = ex731.estimate_store_footprint_bytes(700_000, max_windows=8, d_aspect=256, window_storage_mode="on_the_fly")
    fp_u8 = ex731.estimate_store_footprint_bytes(700_000, max_windows=8, d_aspect=256, window_storage_mode="sharded_u8")
    fp_16 = ex731.estimate_store_footprint_bytes(700_000, max_windows=8, d_aspect=256, window_storage_mode="memmap_fp16")

    assert fp_otf["projected_700k_total_gb"] < 5.0  # ~4.44 GB fits Colab SSD + Drive <750 GB/day
    assert fp_16["projected_700k_windows_gb"] > 3800.0  # proves 3.87 TB blowup
    assert fp_u8["windows_bytes_per_track"] < fp_16["windows_bytes_per_track"]

    # Quantization round-trip + NaN fail-closed
    rng = np.random.default_rng(7)
    wf = rng.standard_normal((2, 2, 240, 1440)).astype(np.float32)
    q, lo, sc = ex731.quantize_windows_u8(wf)
    rec = ex731.dequantize_windows_u8(q, lo, sc, out_dtype=np.float32)
    assert np.max(np.abs(rec - wf)) < 0.08
    wf_nan = wf.copy()
    wf_nan[0, 0, 0, 0] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        ex731.quantize_windows_u8(wf_nan)

    # Attempting memmap_fp16 over the disk budget fails closed BEFORE writing memmap
    lake_man = tmp_path / "huge_lake.json"
    lake_man.write_text(
        json.dumps(
            {
                "report": {"zero_overlap_verified": True},
                "tracks": [{"stem": f"t{i}", "tar_path": "x.tar", "archive_member": f"t{i}.wav"} for i in range(100)],
            }
        ),
        encoding="utf-8",
    )
    args = SimpleNamespace(
        ckpt_622b=str(tmp_path / "unused.pt"),
        catalog_manifest="",
        mega_shard_dir="",
        out_dir=str(tmp_path / "out_blowup"),
        hf_repo=ex731.HF_REPO,
        lake_manifest=str(lake_man),
        local_tar_root=str(tmp_path),
        tar_source="local",
        window_storage_mode="memmap_fp16",
        max_window_store_gb=0.1,  # 100 tracks x 8 windows fp16 = ~0.56 GB > 0.1 GB
        shard_tracks=64,
        max_windows=8,
        max_decode_s=15.0,
        stream_batch_size=4,
        preset="tiny",
        batch_size=2,
        decode_workers=2,
        pool_cf_temperature=3.0,
        device="cpu",
        max_tars=0,
        synthetic_smoke=False,
        seed=42,
    )
    with pytest.raises(RuntimeError, match="exceeds --max-window-store-gb"):
        ex731.run_extraction(args)
    assert not (tmp_path / "out_blowup/v3_windows/window_feats.npy").exists()


@pytest.mark.parametrize("storage_mode", ["on_the_fly", "sharded_u8"])
def test_b5_extract_v3_decoupled_lake_local_tars_and_store_readers(tmp_path: Path, storage_mode: str) -> None:
    # Create 3 local tars across wave0_previews, raw_audio_731, raw_audio_788_netlabels (NOT in 141k catalog!)
    tar_root = tmp_path / "lake_tars"
    tracks = []
    tar_paths = []
    for prefix, stem in (
        ("wave0_previews", "w0_prev_1"),
        ("raw_audio_731", "r731_full_1"),
        ("raw_audio_788_netlabels", "r788_net_1"),
    ):
        tdir = tar_root / prefix
        tdir.mkdir(parents=True, exist_ok=True)
        tp = tdir / "shard_0.tar"
        raw = _make_wav_bytes(_make_vocal_like_signal(dur_s=2.0, sr=24000), sr=24000)
        with tarfile.open(tp, "w") as tf:
            ti = tarfile.TarInfo(f"{stem}.wav")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
        rel = f"{prefix}/shard_0.tar"
        tar_paths.append(tp)
        tracks.append(
            {
                "stem": stem,
                "tar_path": rel,
                "archive_member": f"{stem}.wav",
                "source_prefix": prefix,
            }
        )

    lake_man = tmp_path / "lake.json"
    lake_man.write_text(
        json.dumps({"report": {"zero_overlap_verified": True}, "tracks": tracks}),
        encoding="utf-8",
    )

    out_dir = tmp_path / f"out_{storage_mode}"
    rc = ex731.main(
        [
            "--lake-manifest",
            str(lake_man),
            "--local-tar-root",
            str(tar_root),
            "--tar-source",
            "local",
            "--window-storage-mode",
            storage_mode,
            "--shard-tracks",
            "2",
            "--max-windows",
            "2",
            "--preset",
            "tiny",
            "--batch-size",
            "2",
            "--decode-workers",
            "2",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    # Local/Drive source tars MUST NOT be deleted!
    for tp in tar_paths:
        assert tp.is_file(), f"local tar was unexpectedly deleted: {tp}"

    summary = json.loads((out_dir / "extract_731_summary.json").read_text(encoding="utf-8"))
    assert summary["index_mode"] == "lake_manifest_full"
    assert summary["window_storage_mode"] == storage_mode
    assert summary["covered"] == 3 and summary["n_slots"] == 3

    asp = np.load(out_dir / "v3_aspects/aspects.npy")
    assert asp.shape[0] == 3 and np.isfinite(asp).all()

    # Verify RawAudioWindowStore-compatible readers
    if storage_mode == "on_the_fly":
        store = ex731.OnTheFlyTarWindowStore(out_dir / "v3_windows", local_tar_root=tar_root)
    else:
        store = ex731.ShardedCompactWindowStore(out_dir / "v3_windows")
    batch = store.fetch_windows(
        np.array([0, 2, 0], dtype=np.int64),
        np.array([True, True, False], dtype=bool),
        device=torch.device("cpu"),
    )
    assert batch["window_feats"].shape == (3, 2, 240, 1440)
    assert batch["window_aux"].shape == (3, 2, 1440, 4)
    assert batch["window_mask"].shape == (3, 2)
    assert torch.isfinite(batch["window_feats"]).all()
    assert float(batch["window_feats"][2].abs().max().item()) == 0.0
    assert bool(batch["window_mask"][0, 0].item()) is True
    assert bool(batch["window_mask"][2].any().item()) is False
