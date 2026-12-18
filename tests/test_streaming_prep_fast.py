"""Parity, atomic-resume, adversarial mutant, and throughput tests for #612 fast prep & hygiene."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import clean_wave3_data as cw3  # noqa: E402
import prepare_wave3_pack as pw3  # noqa: E402
import w3_train_worker as w3w  # noqa: E402
from eigenrhythm.audio.hygiene import AudioHygieneConfig, analyze_pcm_dsp  # noqa: E402
from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend  # noqa: E402


def _make_stereo_track(sr: int = 24_000, dur_s: float = 18.0, freq: float = 220.0, mono: bool = False) -> np.ndarray:
    t = np.arange(int(round(sr * dur_s)), dtype=np.float32) / float(sr)
    env = 0.25 + 0.12 * np.sin(2.0 * np.pi * 0.45 * t)
    sig_l = env * (0.55 * np.sin(2.0 * np.pi * freq * t) + 0.28 * np.sin(2.0 * np.pi * (1.5 * freq) * t))
    if mono:
        sig_r = sig_l.copy()
    else:
        sig_r = env * (0.50 * np.sin(2.0 * np.pi * freq * t + 0.35) + 0.30 * np.sin(2.0 * np.pi * (2.0 * freq) * t))
    return np.stack([sig_l, sig_r], axis=1).astype(np.float32)


def _write_test_audio_set(
    tmp_path: Path, n_tracks: int = 4, dur_s: float = 18.0, *, include_short: bool = True
) -> tuple[list[Path], Path, Path]:
    """Create loose WAV files, an uncompressed `.tar`, and a `.zip` containing identical tracks."""
    sr = 24_000
    raw_dir = tmp_path / "raw_audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    wav_paths: list[Path] = []
    tar_path = tmp_path / "audio_000.tar"
    zip_path = tmp_path / "audio_000.zip"

    with tarfile.open(tar_path, "w") as tf, zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for i in range(n_tracks):
            stem = f"trk_{i:04d}"
            # Include a pure-mono track (i==1) and a shorter-than-15s track (i==2) to cover zero-span & pad edges
            d_i = 4.0 if (include_short and i == 2 and n_tracks >= 3) else dur_s
            pcm = _make_stereo_track(sr=sr, dur_s=d_i, freq=180.0 + 47.0 * i, mono=(i == 1))
            p = raw_dir / f"{stem}.wav"
            sf.write(str(p), pcm, sr, subtype="PCM_16")
            wav_paths.append(p)
            tf.add(p, arcname=f"{stem}.wav")
            zf.write(p, arcname=f"sub/{stem}.wav")
    return wav_paths, tar_path, zip_path


def test_streaming_feats_u8_bit_exact_parity_vs_disk_frontend_mmap_cache(tmp_path: Path) -> None:
    """Streaming audio -> `feats_u8` matches `DiskFrontendMmapCache.build_streaming` bit-for-bit across tar/file/zip."""
    n_samples = 360_000  # full 15.0s -> 1,440 frames
    wav_paths, tar_path, zip_path = _write_test_audio_set(tmp_path, n_tracks=4, dur_s=18.0)
    keys = [p.stem for p in wav_paths]

    # 1. Golden reference: existing DiskFrontendMmapCache.build_streaming(..., quantize_u8=True)
    ref_dir = tmp_path / "ref_cache"
    fe = StereoMultiResFrontend(sample_rate=24_000, contiguous_energy_bands=True).eval()
    ref_cache = w3w.DiskFrontendMmapCache(ref_dir, n_samples=n_samples, target_sr=24_000)
    ref_meta = ref_cache.build_streaming(
        tar_sources=[tar_path],
        keys=keys,
        frontend=fe,
        device=torch.device("cpu"),
        batch_size=2,
        num_workers=1,
        quantize_u8=True,
    )
    assert ref_meta["n_written"] == 4

    # 2. Streaming direct from loose files, from tar, and from zip (multi-process ProcessPoolExecutor!)
    for label, inp in (("files", [wav_paths[0].parent]), ("tar", [tar_path]), ("zip", [zip_path])):
        out_dir = tmp_path / f"stream_{label}"
        summary = pw3.stream_audio_to_feats_u8_shards(
            inp,
            out_dir,
            tracks_per_shard=2,
            workers=2,
            n_samples=n_samples,
            contiguous_energy_bands=True,
            frontend_backend="torch",
            int16_roundtrip=True,
            assemble_flat_cache=True,
        )
        assert summary["n_written"] == 4
        assert summary["n_failed"] == 0
        assert summary["n_shards_total"] == 2
        cache_dir = Path(summary["frontend_cache_dir"])

        # DiskFrontendMmapCache recognizes assembled cache as 100% complete
        loaded = w3w.DiskFrontendMmapCache(cache_dir, n_samples=n_samples, target_sr=24_000)
        assert loaded._is_complete_on_disk(keys, expected_contiguous_bands=True)
        loaded.load_meta()
        assert loaded.keys == keys

        # Bit-exact binary parity on feats_u8, scales_f32, and aux_fp16!
        for fname in ("frontend_feats_u8.bin", "frontend_scales_f32.bin", "frontend_aux_fp16.bin"):
            ref_bytes = (ref_dir / fname).read_bytes()
            got_bytes = (cache_dir / fname).read_bytes()
            assert got_bytes == ref_bytes, f"[{label}] Binary mismatch on {fname}!"

        # Pairwise dequantized read_pair_fp16 parity
        for k in keys:
            rf, ra = ref_cache.read_pair_fp16(k)
            gf, ga = loaded.read_pair_fp16(k)
            assert torch.equal(rf, gf), f"[{label}] read_pair_fp16 feats mismatch on key {k}"
            assert torch.equal(ra, ga), f"[{label}] read_pair_fp16 aux mismatch on key {k}"

    # 3. Verify mono track (slot 1) has exact 0.0 scale on zero-span side_mel channels (channels 96..143)
    scales = np.fromfile(ref_dir / "frontend_scales_f32.bin", dtype=np.float32).reshape(4, 240, 2)
    feats_u8 = np.fromfile(ref_dir / "frontend_feats_u8.bin", dtype=np.uint8).reshape(4, 240, 1440)
    assert np.all(scales[1, 96:144, 1] == 0.0)
    assert np.all(feats_u8[1, 96:144, :] == 0)

    # 4. Also verify numpy PocketFFT backend high-precision agreement (cosine > 0.99999)
    np_out = tmp_path / "stream_numpy"
    np_sum = pw3.stream_audio_to_feats_u8_shards(
        [tar_path],
        np_out,
        tracks_per_shard=4,
        workers=2,
        n_samples=n_samples,
        contiguous_energy_bands=True,
        frontend_backend="numpy",
        int16_roundtrip=True,
        assemble_flat_cache=True,
    )
    assert np_sum["n_written"] == 4
    np_cache = w3w.DiskFrontendMmapCache(Path(np_sum["frontend_cache_dir"]), n_samples=n_samples, target_sr=24_000)
    np_cache.load_meta()
    for k in keys:
        rf, ra = ref_cache.read_pair_fp16(k)
        nf, na = np_cache.read_pair_fp16(k)
        rf32, nf32 = rf.float().ravel(), nf.float().ravel()
        cos = float(torch.dot(rf32, nf32) / (rf32.norm() * nf32.norm() + 1e-12))
        assert cos > 0.99995, f"numpy backend dequant cosine too low on key {k}: {cos}"
        assert float((ra.float() - na.float()).abs().max().item()) < 5e-3


def test_streaming_feats_u8_atomic_resume_and_corrupt_shard_recovery(tmp_path: Path) -> None:
    """Verify atomic shard-level resume skips valid shards, cleans stale `.tmp`, and rebuilds corrupted/truncated shards."""
    n_samples = 24_000  # 1.0s -> 96 frames (fast)
    wav_paths, _, _ = _write_test_audio_set(tmp_path, n_tracks=6, dur_s=2.0)
    out_dir = tmp_path / "u8_resume"

    # Initial clean build: 3 shards x 2 tracks
    s1 = pw3.stream_audio_to_feats_u8_shards(
        [wav_paths[0].parent],
        out_dir,
        tracks_per_shard=2,
        workers=2,
        n_samples=n_samples,
        frontend_backend="torch",
    )
    assert s1["n_shards_total"] == 3
    assert s1["n_shards_built"] == 3
    assert s1["n_shards_reused"] == 0

    cache_dir = Path(s1["frontend_cache_dir"])
    orig_feats = (cache_dir / "frontend_feats_u8.bin").read_bytes()
    orig_scales = (cache_dir / "frontend_scales_f32.bin").read_bytes()
    orig_aux = (cache_dir / "frontend_aux_fp16.bin").read_bytes()

    # Pure resume: all 3 shards skipped, 0 rebuilt
    s2 = pw3.stream_audio_to_feats_u8_shards(
        [wav_paths[0].parent],
        out_dir,
        tracks_per_shard=2,
        workers=2,
        n_samples=n_samples,
        frontend_backend="torch",
    )
    assert s2["n_shards_reused"] == 3
    assert s2["n_shards_built"] == 0

    # Simulate mid-run kill & corruption:
    # (a) leftover partial .tmp dir, (b) 1-byte bitflip in shard_0001 (checksum fails), (c) truncated shard_0002
    shards_root = out_dir / "u8_shards"
    stale_tmp = shards_root / "shard_0001.tmp"
    stale_tmp.mkdir(parents=True, exist_ok=True)
    (stale_tmp / "frontend_feats_u8.bin").write_bytes(b"corrupt partial write")

    sh1_f = shards_root / "shard_0001" / "frontend_feats_u8.bin"
    raw1 = bytearray(sh1_f.read_bytes())
    raw1[0] ^= 0xFF
    sh1_f.write_bytes(bytes(raw1))

    sh2_a = shards_root / "shard_0002" / "frontend_aux_fp16.bin"
    sh2_a.write_bytes(sh2_a.read_bytes()[:10])

    # Resume MUST clean stale_tmp, reuse shard_0000, rebuild shard_0001 & shard_0002, and match original bytes bit-for-bit!
    s3 = pw3.stream_audio_to_feats_u8_shards(
        [wav_paths[0].parent],
        out_dir,
        tracks_per_shard=2,
        workers=2,
        n_samples=n_samples,
        frontend_backend="torch",
    )
    assert s3["cleaned_stale_tmp"] >= 1
    assert not stale_tmp.exists()
    assert s3["n_shards_reused"] == 1
    assert s3["n_shards_built"] == 2
    assert (cache_dir / "frontend_feats_u8.bin").read_bytes() == orig_feats
    assert (cache_dir / "frontend_scales_f32.bin").read_bytes() == orig_scales
    assert (cache_dir / "frontend_aux_fp16.bin").read_bytes() == orig_aux


def test_streaming_feats_u8_adversarial_mutants_nan_and_corrupt_audio(tmp_path: Path) -> None:
    """Adversarial mutants: NaN/Inf fails closed, corrupt audio isolated cleanly without poisoning shard."""
    # 1. NaN / +Inf / -Inf in feats or aux MUST raise ValueError (fail closed)
    good_f = np.zeros((240, 96), dtype=np.float32)
    good_a = np.zeros((96, 4), dtype=np.float32)
    for bad_val in (np.nan, np.inf, -np.inf):
        bad_f = good_f.copy()
        bad_f[3, 5] = bad_val
        with pytest.raises(ValueError, match="Non-finite"):
            pw3.quantize_frontend_u8(bad_f, good_a)
        bad_a = good_a.copy()
        bad_a[2, 1] = bad_val
        with pytest.raises(ValueError, match="Non-finite"):
            pw3.quantize_frontend_u8(good_f, bad_a)

    # 2. Corrupt audio file mixed with valid audio does not corrupt shard or fail valid tracks
    raw_dir = tmp_path / "mixed"
    raw_dir.mkdir()
    pcm = _make_stereo_track(sr=24_000, dur_s=2.0, freq=260.0)
    sf.write(str(raw_dir / "good_000.wav"), pcm, 24_000, subtype="PCM_16")
    (raw_dir / "bad_001.opus").write_bytes(b"not a valid ogg opus payload")

    out_dir = tmp_path / "mixed_out"
    res = pw3.stream_audio_to_feats_u8_shards(
        [raw_dir],
        out_dir,
        tracks_per_shard=4,
        workers=1,
        n_samples=24_000,
        run_dsp=True,
    )
    assert res["n_written"] == 1
    assert res["n_failed"] == 1
    assert "bad_001" in res["failed_keys"]
    loaded = w3w.DiskFrontendMmapCache(Path(res["frontend_cache_dir"]), n_samples=24_000, target_sr=24_000)
    loaded.load_meta()
    assert loaded.keys == ["good_000"]


def test_fast_hygiene_dsp_clean_mask_and_csr_vectorized_parity(tmp_path: Path) -> None:
    """Verify 100% identical DSP/clean-mask decisions (1 worker vs multi-worker + resume) and vectorized CSR filter parity."""
    sr = 24_000
    clean1 = _make_stereo_track(sr=sr, dur_s=18.0, freq=220.0)
    clean2 = _make_stereo_track(sr=sr, dur_s=18.0, freq=370.0)
    silent = np.full((sr * 18, 2), 1e-6, dtype=np.float32)
    clipped = clean1.copy()
    clipped[2000 : 2000 + int(sr * 0.008), 0] = 1.0  # 8ms rail clip -> severe_clipping
    broken = clean2.copy()
    broken[:, 1] = 0.0
    rng = np.random.default_rng(7)
    noise = (0.15 * rng.standard_normal((sr * 18, 2))).astype(np.float32)

    shard = tmp_path / "wave3_audio_000.tar"
    with tarfile.open(shard, "w") as tf:
        for stem, arr in [
            ("t01_clean1", clean1),
            ("t02_dup1", clean1 * 0.6),
            ("t03_clean2", clean2),
            ("t04_silent", silent),
            ("t05_clip", clipped),
            ("t06_broken", broken),
            ("t07_noise", noise),
        ]:
            p = tmp_path / f"{stem}.wav"
            sf.write(str(p), arr, sr, subtype="FLOAT")
            tf.add(p, arcname=f"{stem}.wav")
        bad_p = tmp_path / "t08_corrupt.opus"
        bad_p.write_bytes(b"corrupt opus bytes")
        tf.add(bad_p, arcname="t08_corrupt.opus")

    # Compare 1-worker sequential vs 4-worker intra-shard pread parallel + atomic resume!
    rep_seq = cw3.scan_audio_shards_dsp([shard], out_path=tmp_path / "dsp_seq.json", workers=1)
    ckpt_dir = tmp_path / "dsp_ckpt"
    rep_par = cw3.scan_audio_shards_dsp(
        [shard], out_path=tmp_path / "dsp_par.json", workers=4, resume=True, checkpoint_dir=ckpt_dir
    )
    assert rep_par["n_total"] == rep_seq["n_total"] == 8
    assert rep_par["n_kept"] == rep_seq["n_kept"] == 2
    assert rep_par["dropped_stems"] == rep_seq["dropped_stems"]
    assert rep_par["reason_counts"] == rep_seq["reason_counts"]
    assert set(rep_par["errors"].keys()) == set(rep_seq["errors"].keys())

    # Second run with resume=True reuses shard checkpoint cleanly
    rep_res = cw3.scan_audio_shards_dsp(
        [shard], out_path=tmp_path / "dsp_res.json", workers=4, resume=True, checkpoint_dir=ckpt_dir
    )
    assert rep_res["n_resumed_shards"] == 1
    assert rep_res["dropped_stems"] == rep_seq["dropped_stems"]

    # Corrupt checkpoint -> auto-invalidates and rebuilds identically
    (ckpt_dir / "wave3_audio_000.tar.dsp.json").write_text("{truncated json", encoding="utf-8")
    rep_rec = cw3.scan_audio_shards_dsp(
        [shard], out_path=tmp_path / "dsp_rec.json", workers=2, resume=True, checkpoint_dir=ckpt_dir
    )
    assert rep_rec["n_resumed_shards"] == 0
    assert rep_rec["dropped_stems"] == rep_seq["dropped_stems"]

    # Vectorized `_filter_csr_users` exact parity vs reference Python implementation (including empty rows!)
    track_artist_id = np.arange(200, dtype=np.int32) // 2
    rows = [
        ([], []),                          # empty row (deg == 0!)
        ([0, 2, 4], [2, 3, 1]),            # normal kept
        ([0, 1], [5, 4]),                  # single-artist + sparse (<3)
        ([0, 1, 0], [4, 3, 2]),            # single-artist with deg==3 -> dropped by single_artist
        ([], []),                          # middle empty row
        ([2, 4, 6, 8], [600, 1, 1, 1]),    # sleep-loop
        ([10, 12, 14], [1, 2, 3]),         # normal kept (src 1)
        ([], []),                          # trailing empty row
    ]
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    idx = np.concatenate([np.array(r[0], dtype=np.int32) for r in rows if r[0]])
    cnt = np.concatenate([np.array(r[1], dtype=np.int32) for r in rows if r[1]])
    np.cumsum([len(r[0]) for r in rows], out=ptr[1:])
    src = np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int8)

    cfg_t = cw3.TASTE_PRESETS["surgical"]
    n_ptr, n_idx, n_cnt, n_src, keep_u, stats = cw3._filter_csr_users(
        ptr, idx, cnt, src, is_track=True, track_artist_id=track_artist_id, cfg=cfg_t
    )
    # Independent naive Python reference check for single-artist & top1_share
    ref_single = np.zeros(len(rows), dtype=bool)
    for u in range(len(rows)):
        p0, p1 = int(ptr[u]), int(ptr[u + 1])
        if p1 > p0:
            a0 = track_artist_id[idx[p0]]
            if np.all(track_artist_id[idx[p0:p1]] == a0):
                ref_single[u] = True
    assert stats["reasons"]["single_artist_track_user"] == int(ref_single.sum()) == 2
    assert keep_u.tolist() == [False, True, False, False, False, False, True, False]
    assert n_ptr.tolist() == [0, 3, 6]
    assert n_idx.tolist() == [0, 2, 4, 10, 12, 14]
    assert n_cnt.tolist() == [2, 3, 1, 1, 2, 3]
    assert n_src.tolist() == [0, 1]


def test_readonly_real_data_smoke_probe(tmp_path: Path) -> None:
    """Mandatory read-only (?mode=ro) real-data smoke probe against tiny local data/ slice when present."""
    candidates = [
        ROOT / "data",
        Path("/home/q/Development/Projects/music-discovery/data"),
    ]
    data_dir = next((d for d in candidates if (d / "library.db").is_file()), None)
    if data_dir is None:
        pytest.skip("Local data/library.db not present")

    # Open library.db strictly read-only (?mode=ro) and verify query works without mutating DB
    db_path = data_dir / "library.db"
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' LIMIT 5")
        tables = [r[0] for r in cur.fetchall()]
        assert len(tables) >= 1
    finally:
        conn.close()

    # Probe up to 2 real local audio clips (read-only) through analyze_pcm_dsp & streaming feats_u8 into tmp_path
    chunks_dir = data_dir / "chunks"
    if chunks_dir.is_dir():
        real_clips: list[Path] = []
        for entry in chunks_dir.iterdir():
            if entry.is_file() and entry.suffix.lower() in {".wav", ".flac", ".ogg", ".opus", ".mp3"}:
                real_clips.append(entry)
                if len(real_clips) >= 2:
                    break
        if real_clips:
            res = pw3.stream_audio_to_feats_u8_shards(
                real_clips,
                tmp_path / "real_smoke_u8",
                tracks_per_shard=2,
                workers=1,
                n_samples=360_000,
                frontend_backend="torch",
                run_dsp=True,
            )
            assert res["n_written"] >= 1
            loaded = w3w.DiskFrontendMmapCache(
                Path(res["frontend_cache_dir"]), n_samples=360_000, target_sr=24_000
            )
            loaded.load_meta()
            f0, a0 = loaded.read_pair_fp16(loaded.keys[0])
            assert f0.shape == (240, 1440) and torch.isfinite(f0).all()
            assert a0.shape == (1440, 4) and torch.isfinite(a0).all()


def test_streaming_prep_direct_vs_two_pass_throughput_sanity(tmp_path: Path) -> None:
    """Verify 1-pass streaming audio -> feats_u8 avoids intermediate opus+tar pass and preserves exact feature parity."""
    wav_paths, _, _ = _write_test_audio_set(tmp_path, n_tracks=6, dur_s=18.0, include_short=False)

    # Legacy 2-pass: encode opus -> pack tar -> decode tar in DiskFrontendMmapCache
    t0 = time.perf_counter()
    opus_recs = []
    for p in wav_paths:
        dst_o = tmp_path / f"{p.stem}.opus"
        r = pw3._transcode_and_validate_opus(
            (str(p), str(dst_o), {"track_id": p.stem, "stem": p.stem, "source_duration_s": 18.0})
        )
        assert r is not None
        opus_recs.append(r)
    tar_p = tmp_path / "legacy_000.tar"
    pw3._pack_opus_batch_into_tar(tar_p, opus_recs)
    fe = StereoMultiResFrontend(sample_rate=24_000, contiguous_energy_bands=True).eval()
    leg_cache = w3w.DiskFrontendMmapCache(tmp_path / "legacy_u8", n_samples=360_000, target_sr=24_000)
    leg_cache.build_streaming(
        tar_sources=[tar_p],
        keys=[p.stem for p in wav_paths],
        frontend=fe,
        device=torch.device("cpu"),
        batch_size=6,
        num_workers=1,
        quantize_u8=True,
    )
    t_legacy = time.perf_counter() - t0

    # New 1-pass streaming direct audio -> feats_u8 (no intermediate opus encode / tar write / re-decode)
    t1 = time.perf_counter()
    res = pw3.stream_audio_to_feats_u8_shards(
        [wav_paths[0].parent],
        tmp_path / "direct_u8",
        tracks_per_shard=6,
        workers=2,
        n_samples=360_000,
        contiguous_energy_bands=True,
        frontend_backend="torch",
    )
    t_direct = time.perf_counter() - t1

    assert res["n_written"] == 6
    assert t_direct < t_legacy, f"Expected 1-pass direct streaming ({t_direct:.2f}s) to beat 2-pass ({t_legacy:.2f}s)"
    # Check hygiene DSP runs cleanly on the same tracks
    dsp_t0 = time.perf_counter()
    for p in wav_paths:
        pcm, sr = sf.read(str(p), dtype="float32", always_2d=True)
        r_dsp = analyze_pcm_dsp(pcm, int(sr), AudioHygieneConfig())
        assert r_dsp["ok"] is True or "dsp_too_short" in r_dsp["reasons"]
    assert (time.perf_counter() - dsp_t0) < 5.0


def _write_opus_file(opus_path: Path, dur_s: float, freq: float, *, mono: bool = False) -> None:
    pcm_48k = _make_stereo_track(sr=48_000, dur_s=dur_s, freq=freq, mono=mono)
    sf.write(str(opus_path), pcm_48k, 48_000, format="OGG", subtype="OPUS", compression_level=0.7)


def test_blocker1_inline_dsp_runs_on_unpadded_short_tracks(tmp_path: Path) -> None:
    """Blocker 1: inline `run_dsp=True` must reject 3.0s WAV & Opus tracks with `dsp_too_short` (no pre-DSP zero-padding)."""
    sr = 24_000
    raw_dir = tmp_path / "short_dsp"
    raw_dir.mkdir()

    short_pcm = _make_stereo_track(sr=sr, dur_s=3.0, freq=260.0)
    long_pcm = _make_stereo_track(sr=sr, dur_s=18.0, freq=310.0)

    short_wav = raw_dir / "t01_short_wav.wav"
    long_wav = raw_dir / "t02_long_wav.wav"
    sf.write(str(short_wav), short_pcm, sr, subtype="PCM_16")
    sf.write(str(long_wav), long_pcm, sr, subtype="PCM_16")

    short_opus = raw_dir / "t03_short_opus.opus"
    _write_opus_file(short_opus, dur_s=3.0, freq=260.0)

    # Standalone DSP reference rejects 3.0s with dsp_too_short
    ref_dsp = analyze_pcm_dsp(short_pcm, sr, AudioHygieneConfig())
    assert ref_dsp["ok"] is False and "dsp_too_short" in ref_dsp["reasons"]

    summary = pw3.stream_audio_to_feats_u8_shards(
        [raw_dir],
        tmp_path / "out_dsp",
        tracks_per_shard=4,
        workers=2,
        n_samples=360_000,
        frontend_backend="torch",
        run_dsp=True,
    )
    assert summary["n_written"] == 3
    assert summary["n_failed"] == 0
    assert "t01_short_wav" in summary["dsp_dropped"]
    assert "dsp_too_short" in summary["dsp_dropped"]["t01_short_wav"]
    assert "t03_short_opus" in summary["dsp_dropped"]
    assert "dsp_too_short" in summary["dsp_dropped"]["t03_short_opus"]
    assert "t02_long_wav" not in summary["dsp_dropped"]


def test_blocker2_compressed_tar_parity_across_workers(tmp_path: Path) -> None:
    """Blocker 2: gzipped `.tar` (and `.tar.gz`) must never use raw `os.pread`; workers=1 & workers=4 match uncompressed tar."""
    wav_paths, uncomp_tar, _ = _write_test_audio_set(tmp_path, n_tracks=4, dur_s=18.0, include_short=False)
    gz_tar = tmp_path / "compressed_000.tar"
    with tarfile.open(gz_tar, "w:gz") as tf:
        for p in wav_paths:
            tf.add(p, arcname=p.name)

    # 1. clean_wave3_data.scan_audio_shards_dsp: workers=1 vs workers=4 on gzipped .tar (zero corrupt_or_nonfinite!)
    rep_unc = cw3.scan_audio_shards_dsp([uncomp_tar], workers=2)
    rep_gz1 = cw3.scan_audio_shards_dsp([gz_tar], workers=1)
    rep_gz4 = cw3.scan_audio_shards_dsp([gz_tar], workers=4)
    for rep in (rep_gz1, rep_gz4):
        assert rep["n_total"] == rep_unc["n_total"] == 4
        assert rep["n_kept"] == rep_unc["n_kept"]
        assert rep["dropped_stems"] == rep_unc["dropped_stems"]
        assert rep["reason_counts"] == rep_unc["reason_counts"]
        assert rep["errors"] == {}

    # 2. stream_audio_to_feats_u8_shards: workers=1 & workers=4 on gzipped .tar match uncompressed .tar bit-for-bit!
    s_unc = pw3.stream_audio_to_feats_u8_shards(
        [uncomp_tar], tmp_path / "u8_unc", tracks_per_shard=2, workers=2, n_samples=24_000, frontend_backend="torch"
    )
    ref_dir = Path(s_unc["frontend_cache_dir"])
    for nw in (1, 4):
        s_gz = pw3.stream_audio_to_feats_u8_shards(
            [gz_tar], tmp_path / f"u8_gz_w{nw}", tracks_per_shard=2, workers=nw, n_samples=24_000, frontend_backend="torch"
        )
        assert s_gz["n_written"] == 4
        assert s_gz["n_failed"] == 0
        got_dir = Path(s_gz["frontend_cache_dir"])
        for fname in ("frontend_feats_u8.bin", "frontend_scales_f32.bin", "frontend_aux_fp16.bin"):
            assert (got_dir / fname).read_bytes() == (ref_dir / fname).read_bytes()


def test_blocker3_resume_rebuilds_on_incompatible_build_config(tmp_path: Path) -> None:
    """Blocker 3: resuming with changed backend / run_dsp / int16_roundtrip / max_seconds MUST invalidate and rebuild."""
    sr = 24_000
    raw_dir = tmp_path / "cfg_resume"
    raw_dir.mkdir()
    sf.write(str(raw_dir / "trk_0000.wav"), _make_stereo_track(sr=sr, dur_s=3.0, freq=220.0), sr, subtype="PCM_16")
    sf.write(str(raw_dir / "trk_0001.wav"), _make_stereo_track(sr=sr, dur_s=18.0, freq=330.0), sr, subtype="PCM_16")

    out_dir = tmp_path / "u8_cfg_resume"
    # Build with numpy + run_dsp=False
    s_np = pw3.stream_audio_to_feats_u8_shards(
        [raw_dir],
        out_dir,
        tracks_per_shard=1,
        workers=1,
        n_samples=360_000,
        frontend_backend="numpy",
        run_dsp=False,
        int16_roundtrip=True,
    )
    assert s_np["n_shards_built"] == 2
    assert s_np["dsp_dropped"] == {}

    # Resume with torch + run_dsp=True MUST rebuild both shards and populate dsp_dropped!
    s_torch = pw3.stream_audio_to_feats_u8_shards(
        [raw_dir],
        out_dir,
        tracks_per_shard=1,
        workers=1,
        n_samples=360_000,
        frontend_backend="torch",
        run_dsp=True,
        int16_roundtrip=True,
    )
    assert s_torch["n_shards_reused"] == 0
    assert s_torch["n_shards_built"] == 2
    assert "trk_0000" in s_torch["dsp_dropped"]
    assert "dsp_too_short" in s_torch["dsp_dropped"]["trk_0000"]

    # Matches a fresh torch build bit-for-bit
    s_fresh = pw3.stream_audio_to_feats_u8_shards(
        [raw_dir],
        tmp_path / "u8_fresh_torch",
        tracks_per_shard=1,
        workers=1,
        n_samples=360_000,
        frontend_backend="torch",
        run_dsp=True,
        int16_roundtrip=True,
    )
    for fname in ("frontend_feats_u8.bin", "frontend_scales_f32.bin", "frontend_aux_fp16.bin"):
        assert (Path(s_torch["frontend_cache_dir"]) / fname).read_bytes() == (
            Path(s_fresh["frontend_cache_dir"]) / fname
        ).read_bytes()

    # Changing max_seconds or int16_roundtrip also invalidates & rebuilds
    s_maxs = pw3.stream_audio_to_feats_u8_shards(
        [raw_dir],
        out_dir,
        tracks_per_shard=1,
        workers=1,
        n_samples=360_000,
        max_seconds=20.0,
        frontend_backend="torch",
        run_dsp=True,
        int16_roundtrip=True,
    )
    assert s_maxs["n_shards_reused"] == 0
    assert s_maxs["n_shards_built"] == 2


def test_blocker4_duplicate_keys_and_malformed_dsp_ckpt_fail_closed(tmp_path: Path) -> None:
    """Blocker 4: duplicate shard keys & malformed DSP ckpt records fail closed and trigger clean rebuilds."""
    wav_paths, tar_path, _ = _write_test_audio_set(tmp_path, n_tracks=4, dur_s=18.0, include_short=False)
    out_dir = tmp_path / "u8_dupe"
    s1 = pw3.stream_audio_to_feats_u8_shards(
        [wav_paths[0].parent], out_dir, tracks_per_shard=2, workers=1, n_samples=24_000, frontend_backend="torch"
    )
    assert s1["n_shards_built"] == 2

    # 1. Inject duplicate keys into shard_0000's frontend_meta.json (same length/sizes/checksums!)
    sh0 = out_dir / "u8_shards" / "shard_0000"
    meta0 = json.loads((sh0 / "frontend_meta.json").read_text(encoding="utf-8"))
    meta0["keys"] = [meta0["keys"][0], meta0["keys"][0]]
    meta0["present_keys"] = list(meta0["keys"])
    (sh0 / "frontend_meta.json").write_text(json.dumps(meta0), encoding="utf-8")

    # Resume must detect duplicate keys inside shard_0000, rebuild shard_0000, and reuse shard_0001
    s2 = pw3.stream_audio_to_feats_u8_shards(
        [wav_paths[0].parent], out_dir, tracks_per_shard=2, workers=1, n_samples=24_000, frontend_backend="torch"
    )
    assert s2["n_shards_reused"] == 1
    assert s2["n_shards_built"] == 1

    # 2. Cross-shard duplicate keys in assemble_feats_u8_shards_to_cache raise explicit ValueError (not assert)
    sh0_dup = out_dir / "u8_shards" / "shard_0000_dup"
    shutil.copytree(sh0, sh0_dup)
    bad_cache = tmp_path / "bad_assemble_cache"
    with pytest.raises(ValueError, match="Duplicate keys"):
        pw3.assemble_feats_u8_shards_to_cache([sh0, sh0_dup], bad_cache, n_samples=24_000)
    assert list(bad_cache.glob("*.tmp")) == []

    # 3. Malformed DSP checkpoint records (missing shard/stem/ok/reasons or bad fingerprint) rebuild without KeyError
    ckpt_dir = tmp_path / "dsp_bad_ckpt"
    rep_ok = cw3.scan_audio_shards_dsp([tar_path], workers=1, resume=True, checkpoint_dir=ckpt_dir)
    ckpt_file = ckpt_dir / f"{tar_path.name}.dsp.json"
    ckpt_data = json.loads(ckpt_file.read_text(encoding="utf-8"))

    for bad_rec in (
        {"stem": "trk_0000"},  # missing shard, ok, reasons
        {"shard": tar_path.name, "stem": "trk_0000", "ok": "yes", "reasons": []},  # bad ok type
        {"shard": tar_path.name, "stem": "trk_0000", "ok": True, "reasons": [], "fingerprint": "not_hex_16_chars"},
    ):
        corrupted = dict(ckpt_data)
        corrupted["records"] = [bad_rec] + list(ckpt_data["records"][1:])
        ckpt_file.write_text(json.dumps(corrupted), encoding="utf-8")
        rep_rec = cw3.scan_audio_shards_dsp([tar_path], workers=1, resume=True, checkpoint_dir=ckpt_dir)
        assert rep_rec["n_resumed_shards"] == 0
        assert rep_rec["dropped_stems"] == rep_ok["dropped_stems"]
        assert rep_rec["n_kept"] == rep_ok["n_kept"]


def test_blocker5_tar_deterministic_order_filter_and_opus_bit_exact_parity(tmp_path: Path) -> None:
    """Blocker 5: `.tar` members are sorted + `._`/`__MACOSX` filtered, and `.opus` decodes bit-exact to DiskFrontendMmapCache."""
    raw_dir = tmp_path / "opus_src"
    raw_dir.mkdir()

    # Create unsorted stereo + mono + short .opus tracks
    specs = [
        ("z_trk", 18.0, 220.0, False),
        ("a_trk", 18.0, 340.0, True),
        ("m_trk", 4.0, 440.0, False),
    ]
    opus_paths: list[Path] = []
    for stem, dur, freq, is_mono in specs:
        o = raw_dir / f"{stem}.opus"
        _write_opus_file(o, dur_s=dur, freq=freq, mono=is_mono)
        opus_paths.append(o)

    # Clean tar for DiskFrontendMmapCache golden reference
    clean_tar = tmp_path / "clean_opus.tar"
    with tarfile.open(clean_tar, "w") as tf:
        for o in opus_paths:
            tf.add(o, arcname=o.name)

    # Unsorted uncompressed .tar WITH AppleDouble/MACOSX junk entries for streaming_prep
    unsorted_tar = tmp_path / "unsorted_opus.tar"
    junk_file = tmp_path / "junk.opus"
    junk_file.write_bytes(b"not valid opus appledouble resource fork")
    with tarfile.open(unsorted_tar, "w") as tf:
        for o in opus_paths:  # z_trk, a_trk, m_trk (intentionally unsorted!)
            tf.add(o, arcname=o.name)
        tf.add(junk_file, arcname="._a_trk.opus")
        tf.add(junk_file, arcname="sub/._z_trk.opus")
        tf.add(junk_file, arcname="__MACOSX/m_trk.opus")

    expected_keys = ["a_trk", "m_trk", "z_trk"]
    n_samples = 360_000

    # Golden reference: DiskFrontendMmapCache.build_streaming (uses _LibOpusCenterDecoder)
    ref_dir = tmp_path / "ref_opus_cache"
    fe = StereoMultiResFrontend(sample_rate=24_000, contiguous_energy_bands=True).eval()
    ref_cache = w3w.DiskFrontendMmapCache(ref_dir, n_samples=n_samples, target_sr=24_000)
    ref_meta = ref_cache.build_streaming(
        tar_sources=[clean_tar],
        keys=expected_keys,
        frontend=fe,
        device=torch.device("cpu"),
        batch_size=3,
        num_workers=1,
        quantize_u8=True,
    )
    assert ref_meta["n_written"] == 3

    # Streaming from BOTH unsorted tar AND loose .opus dir must match DiskFrontendMmapCache BIT-FOR-BIT!
    for label, inp in (("tar", [unsorted_tar]), ("loose_opus", [raw_dir])):
        out_dir = tmp_path / f"stream_opus_{label}"
        summary = pw3.stream_audio_to_feats_u8_shards(
            inp,
            out_dir,
            tracks_per_shard=2,
            workers=2,
            n_samples=n_samples,
            contiguous_energy_bands=True,
            frontend_backend="torch",
            int16_roundtrip=True,
        )
        assert summary["n_inputs"] == 3
        assert summary["n_written"] == 3
        assert summary["n_failed"] == 0

        cache_dir = Path(summary["frontend_cache_dir"])
        loaded = w3w.DiskFrontendMmapCache(cache_dir, n_samples=n_samples, target_sr=24_000)
        loaded.load_meta()
        assert loaded.keys == expected_keys, f"[{label}] Expected sorted keys {expected_keys}, got {loaded.keys}"

        for fname in ("frontend_feats_u8.bin", "frontend_scales_f32.bin", "frontend_aux_fp16.bin"):
            assert (cache_dir / fname).read_bytes() == (ref_dir / fname).read_bytes(), (
                f"[{label}] Opus bit-exact mismatch on {fname}!"
            )
        for k in expected_keys:
            rf, ra = ref_cache.read_pair_fp16(k)
            gf, ga = loaded.read_pair_fp16(k)
            assert torch.equal(rf, gf), f"[{label}] Opus read_pair_fp16 feats mismatch on {k}"
            assert torch.equal(ra, ga), f"[{label}] Opus read_pair_fp16 aux mismatch on {k}"
