"""Unit tests for deterministic Wave 3 data-hygiene scrub (`scripts/clean_wave3_data.py`)."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from clean_wave3_data import (  # noqa: E402
    TASTE_PRESETS,
    AudioHygieneConfig,
    TasteHygieneConfig,
    _fp_pigeonhole_keys,
    _strip_users_from_npz,
    analyze_pcm_dsp,
    assert_r6_zero_leakage,
    build_audio_clean_mask,
    clean_taste_matrix,
    compute_compact_fingerprint,
    scan_audio_shards_dsp,
)


def _make_clean_music_pcm(sr: int = 24000, dur_s: float = 18.0, freq: float = 220.0) -> np.ndarray:
    """Synthesize a clean stereo harmonic musical signal with dynamic amplitude envelope."""
    t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
    env = 0.25 + 0.15 * np.sin(2.0 * np.pi * 0.5 * t)
    sig_l = env * (0.6 * np.sin(2.0 * np.pi * freq * t) + 0.3 * np.sin(2.0 * np.pi * (1.5 * freq) * t))
    sig_r = env * (0.55 * np.sin(2.0 * np.pi * freq * t + 0.3) + 0.35 * np.sin(2.0 * np.pi * (2.0 * freq) * t))
    return np.stack([sig_l, sig_r], axis=1).astype(np.float32)


def test_dsp_clean_music_passes_and_fingerprint_is_gain_invariant() -> None:
    sr = 24000
    pcm = _make_clean_music_pcm(sr=sr, dur_s=18.0, freq=220.0)
    res = analyze_pcm_dsp(pcm, sr)
    assert res["ok"] is True
    assert res["reasons"] == []
    assert len(res["fingerprint"]) == 16

    fp1 = compute_compact_fingerprint(pcm.mean(axis=1), sr)
    fp2 = compute_compact_fingerprint((0.5 * pcm).mean(axis=1), sr)
    fp_other = compute_compact_fingerprint(_make_clean_music_pcm(sr=sr, dur_s=18.0, freq=660.0).mean(axis=1), sr)
    assert fp1 == fp2
    assert fp1 != fp_other


def test_dsp_flags_all_corrupt_and_low_snr_failure_modes() -> None:
    sr = 24000
    n = sr * 18

    # 1. Corrupt / NaN
    bad_nan = np.zeros((n, 2), dtype=np.float32)
    bad_nan[100, 0] = np.nan
    assert "corrupt_or_nonfinite" in analyze_pcm_dsp(bad_nan, sr)["reasons"]

    # 2. Too short (< 15s) AND sub-1-second clip (must not crash reshape!)
    short_pcm = _make_clean_music_pcm(sr=sr, dur_s=8.0)
    assert "dsp_too_short" in analyze_pcm_dsp(short_pcm, sr)["reasons"]
    sub_1s_pcm = _make_clean_music_pcm(sr=sr, dur_s=0.2)
    res_sub1 = analyze_pcm_dsp(sub_1s_pcm, sr)
    assert res_sub1["ok"] is False
    assert "dsp_too_short" in res_sub1["reasons"]

    # 3. Dead silence
    silent = np.full((n, 2), 1e-6, dtype=np.float32)
    assert "dead_silence" in analyze_pcm_dsp(silent, sr)["reasons"]

    # 4. Severe digital clipping (continuous rail >= 5ms vs short 3ms transient)
    short_clip = _make_clean_music_pcm(sr=sr, dur_s=18.0)
    short_clip[1000 : 1000 + int(sr * 0.003), 0] = 1.0  # 3 ms (< 5 ms) -> passes
    assert "severe_clipping" not in analyze_pcm_dsp(short_clip, sr)["reasons"]

    long_clip = _make_clean_music_pcm(sr=sr, dur_s=18.0)
    long_clip[1000 : 1000 + int(sr * 0.006), 0] = 1.0  # 6 ms (>= 5 ms) -> flagged
    assert "severe_clipping" in analyze_pcm_dsp(long_clip, sr)["reasons"]

    # 5. DC offset
    dc_bad = _make_clean_music_pcm(sr=sr, dur_s=18.0) + 0.15
    assert "dc_offset" in analyze_pcm_dsp(dc_bad, sr)["reasons"]

    # 6. Broken stereo channel (dead right channel)
    dead_r = _make_clean_music_pcm(sr=sr, dur_s=18.0)
    dead_r[:, 1] = 0.0
    assert "broken_channel" in analyze_pcm_dsp(dead_r, sr)["reasons"]

    # 7. Broken stereo channel (anti-phase L = -R)
    anti = _make_clean_music_pcm(sr=sr, dur_s=18.0)
    anti[:, 1] = -anti[:, 0]
    assert "broken_channel" in analyze_pcm_dsp(anti, sr)["reasons"]

    # 8. Constant white-noise static (PCM)
    rng = np.random.default_rng(42)
    white = (0.15 * rng.standard_normal((n, 2))).astype(np.float32)
    assert "white_noise_static" in analyze_pcm_dsp(white, sr)["reasons"]


def test_dsp_white_noise_detected_after_real_48khz_ogg_opus_roundtrip() -> None:
    """Real libsndfile OGG/OPUS round-trip at 48 kHz must still flag white-noise static."""
    sr = 48000
    rng = np.random.default_rng(123)
    white = np.clip(0.15 * rng.standard_normal((sr * 18, 2)), -0.95, 0.95).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, white, sr, format="OGG", subtype="OPUS", compression_level=0.85)
    buf.seek(0)
    decoded, dec_sr = sf.read(buf, dtype="float32", always_2d=True)
    res = analyze_pcm_dsp(decoded, int(dec_sr))
    assert "white_noise_static" in res["reasons"], f"Opus round-trip missed white noise: {res['metrics']}"


def test_scan_audio_shards_dsp_hamming_dedup_and_error_recording(tmp_path: Path) -> None:
    sr = 24000
    clean = _make_clean_music_pcm(sr=sr, dur_s=18.0, freq=261.6)
    silent = np.zeros((sr * 18, 2), dtype=np.float32)

    shard = tmp_path / "wave3_audio_000.tar"
    with tarfile.open(shard, "w") as tf:
        for stem, arr in [("trk_a", clean), ("trk_b_dup", clean * 0.7), ("trk_c_silent", silent)]:
            wav_p = tmp_path / f"{stem}.wav"
            sf.write(str(wav_p), arr, sr, subtype="FLOAT")
            tf.add(wav_p, arcname=f"{stem}.wav")
        # Add corrupt bytes file to verify error is recorded instead of silently swallowed
        bad_p = tmp_path / "trk_d_corrupt.opus"
        bad_p.write_bytes(b"not a valid ogg opus stream")
        tf.add(bad_p, arcname="trk_d_corrupt.opus")

    rep = scan_audio_shards_dsp([shard], out_path=tmp_path / "dsp_rep.json", workers=1)
    assert rep["n_total"] == 4
    assert rep["n_kept"] == 1
    assert rep["n_dropped"] == 3
    assert "dsp_spectral_duplicate" in rep["dropped_stems"]["trk_b_dup"]
    assert "dead_silence" in rep["dropped_stems"]["trk_c_silent"]
    assert "corrupt_or_nonfinite" in rep["dropped_stems"]["trk_d_corrupt"]
    assert "trk_d_corrupt" in rep["errors"] and rep["errors"]["trk_d_corrupt"]
    assert "trk_c_silent" in rep["dropped_metrics"]

    # Pigeonhole bucket guarantee for Hamming distance <= 4 bits
    h1 = 0xA5A5_5A5A_F0F0_0F0F
    h2 = h1 ^ ((1 << 2) | (1 << 17) | (1 << 35) | (1 << 60))  # exactly 4 flipped bits
    assert (h1 ^ h2).bit_count() == 4
    assert set(_fp_pigeonhole_keys(h1)) & set(_fp_pigeonhole_keys(h2))


def test_build_audio_clean_mask_rescues_musical_genres_and_30s_albums(tmp_path: Path) -> None:
    genres_csv = tmp_path / "genres.csv"
    genres_csv.write_text(
        "genre_id,parent,title,top_level\n"
        "1,0,Rock,1\n"
        "2,0,Spoken,2\n"
        "3,0,Field Recordings,3\n"
        "4,0,Noise,4\n"
        "5,1,Noise-Rock,1\n"
        "6,0,Experimental,6\n"
        "7,0,Ambient,7\n"
        "8,0,Electroacoustic,8\n"
        "9,0,Sound Art,9\n",
        encoding="utf-8",
    )
    tracks_csv = tmp_path / "tracks.csv"
    tracks_csv.write_text(
        ",album,track,track,track\n"
        ",title,duration,genre_top,genres\n"
        "track_id,,,,\n"
        "1,Album One,180,Rock,\"[1]\"\n"
        "2,Talk Show,120,Spoken,\"[2]\"\n"
        "3,Field Tape,200,,\"[3]\"\n"
        "4,Static Tape,150,,\"[4]\"\n"
        "5,Ambient Field,240,,\"[7, 3]\"\n"
        "6,Electroacoustic Art,300,,\"[8, 9]\"\n"
        "7,Exp Spoken,210,,\"[6, 2]\"\n"
        "8,Album One,180,Rock,\"[1]\"\n"
        "9,Live Album,180,Rock,\"[1]\"\n"
        "10,Short EP,9,Rock,\"[1]\"\n",
        encoding="utf-8",
    )
    jam_tsv = tmp_path / "jamendo.tsv"
    jam_tsv.write_text(
        "TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n"
        "track_100\ta1\tal1\t00/100.mp3\t30.0\tgenre---noise\n"
        "track_101\ta2\tal2\t00/101.mp3\t30.0\tgenre---ambient\tmood/theme---rain\n"
        "track_102\ta3\tal3\t00/102.mp3\t30.0\tgenre---experimental\tgenre---noise\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"track_id": "fma:000001", "stem": "fma_000001", "source": "fma_large", "norm_artist": "band a", "norm_title": "song one", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000002", "stem": "fma_000002", "source": "fma_large", "norm_artist": "talker", "norm_title": "podcast", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000003", "stem": "fma_000003", "source": "fma_large", "norm_artist": "field", "norm_title": "street", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000004", "stem": "fma_000004", "source": "fma_large", "norm_artist": "static", "norm_title": "harsh", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000005", "stem": "fma_000005", "source": "fma_large", "norm_artist": "amb", "norm_title": "drift", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000006", "stem": "fma_000006", "source": "fma_large", "norm_artist": "ea", "norm_title": "piece", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000007", "stem": "fma_000007", "source": "fma_large", "norm_artist": "exp", "norm_title": "voice piece", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000008", "stem": "fma_000008", "source": "fma_large", "norm_artist": "band a", "norm_title": "song one", "duration_s": 30.0, "opus_bytes": 295000},  # exact same album+dur -> dup
        {"track_id": "fma:000009", "stem": "fma_000009", "source": "fma_large", "norm_artist": "band a", "norm_title": "song one", "duration_s": 30.0, "opus_bytes": 299000},  # different album -> KEPT!
        {"track_id": "fma:000010", "stem": "fma_000010", "source": "fma_large", "norm_artist": "band c", "norm_title": "jingle", "duration_s": 9.5, "opus_bytes": 100000},
        {"track_id": "jamendo:track_100", "stem": "jam_00_100", "source": "mtg_jamendo_raw30s", "norm_artist": "", "norm_title": "", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "jamendo:track_101", "stem": "jam_00_101", "source": "mtg_jamendo_raw30s", "norm_artist": "", "norm_title": "", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "jamendo:track_102", "stem": "jam_00_102", "source": "mtg_jamendo_raw30s", "norm_artist": "", "norm_title": "", "duration_s": 30.0, "opus_bytes": 300000},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    res = build_audio_clean_mask(
        manifest,
        tmp_path / "mask.json",
        fma_tracks_csv=tracks_csv,
        fma_genres_csv=genres_csv,
        jamendo_tsv=jam_tsv,
        cfg=AudioHygieneConfig(),
    )
    kept = set(res["keep_stems"])
    # Rescued: Ambient+Field (000005), Electroacoustic+SoundArt (000006), Experimental+Spoken (000007),
    # different-album 30s track (000009), Jamendo ambient+rain (jam_00_101), Jamendo experimental+noise (jam_00_102)
    assert kept == {
        "fma_000001",
        "fma_000005",
        "fma_000006",
        "fma_000007",
        "fma_000009",
        "jam_00_101",
        "jam_00_102",
    }
    assert "fma_non_music_speech_radio" in res["drop_reasons_by_stem"]["fma_000002"]
    assert "fma_non_music_field_collage_sfx" in res["drop_reasons_by_stem"]["fma_000003"]
    assert "fma_pure_noise_only" in res["drop_reasons_by_stem"]["fma_000004"]
    assert "near_duplicate_meta_duration" in res["drop_reasons_by_stem"]["fma_000008"]
    assert "short_duration_lt_15s" in res["drop_reasons_by_stem"]["fma_000010"]
    assert "jamendo_pure_noise_only" in res["drop_reasons_by_stem"]["jam_00_100"]


def test_clean_taste_matrix_surgical_hard_caps_min3_and_zero_leakage(tmp_path: Path) -> None:
    # 1600 tracks across 800 artists so we can test deg > 1500 hard cap directly
    track_artist_id = np.arange(1600, dtype=np.int32) // 2

    # 10 normal src=0 users (deg=3 across 3 artists)
    t_rows = [([0, 2, 4], [2, 3, 1]) for _ in range(10)]
    t_rows.append(([0, 2], [2, 3]))  # u10: deg==2 (ultra-sparse -> dropped by min_deg=3)
    t_rows.append(([0, 1, 0], [5, 4, 1]))  # placeholder replaced below
    t_rows[-1] = ([0, 1], [5, 4])  # u11: single-artist track user
    t_rows.append(([0, 2, 4], [500, 1, 1]))  # u12: sleep-loop (top1 >= 0.95 & plays >= 50)
    t_rows.append(([0, 2, 4], [40000, 40000, 40000]))  # u13: hard plays > 100k bot
    t_rows.append((list(range(1505)), [1] * 1505))  # u14: hard deg > 1500 bot

    t_ptr = np.zeros(len(t_rows) + 1, dtype=np.int64)
    t_idx = np.concatenate([np.array(r[0], dtype=np.int32) for r in t_rows])
    t_cnt = np.concatenate([np.array(r[1], dtype=np.int32) for r in t_rows])
    np.cumsum([len(r[0]) for r in t_rows], out=t_ptr[1:])
    t_src = np.zeros(len(t_rows), dtype=np.int8)

    a_rows = [([0, 1, 2], [5, 4, 3]) for _ in range(10)]
    a_rows.append(([0, 1], [5, 4]))  # deg==2 -> dropped by min_deg=3
    a_rows.append(([0, 1, 2], [1000, 1, 1]))  # sleep-loop
    a_ptr = np.zeros(len(a_rows) + 1, dtype=np.int64)
    a_idx = np.concatenate([np.array(r[0], dtype=np.int32) for r in a_rows])
    a_cnt = np.concatenate([np.array(r[1], dtype=np.int32) for r in a_rows])
    np.cumsum([len(r[0]) for r in a_rows], out=a_ptr[1:])
    a_src = np.zeros(len(a_rows), dtype=np.int8)

    train_orig_ids = np.arange(100, 100 + len(t_rows), dtype=np.int64)
    eval_orig_ids = np.array([9001, 9002, 9003], dtype=np.int64)
    in_npz = tmp_path / "raw.npz"
    out_npz = tmp_path / "clean.npz"
    np.savez_compressed(
        in_npz,
        t_ptr=t_ptr,
        t_idx=t_idx,
        t_cnt=t_cnt,
        t_source_id=t_src,
        a_ptr=a_ptr,
        a_idx=a_idx,
        a_cnt=a_cnt,
        a_source_id=a_src,
        track_artist_id=track_artist_id,
        train_orig_ids=train_orig_ids,
        eval_orig_ids=eval_orig_ids,
        meta_json=np.frombuffer(json.dumps({"zero_overlap_verified": True}).encode("utf-8"), dtype=np.uint8),
    )

    meta = clean_taste_matrix(in_npz, out_npz, cfg=TASTE_PRESETS["surgical"])
    assert meta["track_stats"]["u_before"] == 15
    assert meta["track_stats"]["u_after"] == 10
    assert meta["track_stats"]["reasons"]["ultra_sparse_lt_min_deg"] == 2  # u10 + u11
    assert meta["track_stats"]["reasons"]["single_artist_track_user"] == 1
    assert meta["track_stats"]["reasons"]["sleep_loop_single_item_spam"] == 1
    assert meta["track_stats"]["reasons"]["bot_high_plays"] == 1
    assert meta["track_stats"]["reasons"]["bot_high_degree"] == 1
    assert meta["artist_stats"]["u_after"] == 10

    with np.load(out_npz, allow_pickle=False) as d:
        assert len(d["train_orig_ids"]) == 10
        assert set(d["train_orig_ids"].tolist()).isdisjoint(set(eval_orig_ids.tolist()))
        assert np.array_equal(d["eval_orig_ids"], eval_orig_ids)
        assert int(d["train_user_pop"][0]) == 10
        assert int(d["t_ptr"][-1]) == len(d["t_idx"])


def test_assert_r6_zero_leakage_catches_mask_prec_and_gram_leaks() -> None:
    allow_ok = np.array([True, False, True, False], dtype=bool)
    held = {1, 3}
    p_non = np.eye(4)
    p_r6 = np.eye(4)
    g_non = np.eye(4)
    g_r6 = np.eye(4)

    # Clean case passes
    assert_r6_zero_leakage(allow_ok, held, [p_r6], [g_r6], [p_non], [g_non])

    # Leaked allow mask fails
    allow_bad = np.array([True, True, True, False], dtype=bool)
    with pytest.raises(AssertionError, match="allow_r6"):
        assert_r6_zero_leakage(allow_bad, held, [p_r6], [g_r6], [p_non], [g_non])

    # Reused non-R6 eb_prec fails
    with pytest.raises(AssertionError, match="eb_prec"):
        assert_r6_zero_leakage(allow_ok, held, [p_non], [g_r6], [p_non], [g_non])

    # Reused non-R6 bg_gram fails
    with pytest.raises(AssertionError, match="bg_gram"):
        assert_r6_zero_leakage(allow_ok, held, [p_r6], [g_non], [p_non], [g_non])

    # Confirm TasteHygieneConfig default dataclass still constructs cleanly
    assert TasteHygieneConfig().drop_single_artist_track_users is True


def test_strip_users_from_npz_zero_leakage_on_track_and_artist_graphs(tmp_path: Path) -> None:
    """_strip_users_from_npz must clear unaligned a_* by default and support aligned a_* stripping."""
    track_artist_id = np.array([0, 0, 1, 2, 3], dtype=np.int32)
    t_ptr = np.array([0, 2, 4, 6], dtype=np.int64)
    t_idx = np.array([0, 2, 1, 3, 2, 4], dtype=np.int32)
    t_cnt = np.array([5, 3, 10, 7, 2, 4], dtype=np.int32)
    t_src = np.array([0, 0, 0], dtype=np.int8)
    a_ptr = np.array([0, 2, 4, 6, 8], dtype=np.int64)
    a_idx = np.array([0, 1, 0, 2, 1, 3, 2, 3], dtype=np.int32)
    a_cnt = np.array([5, 3, 10, 7, 2, 4, 1, 1], dtype=np.int32)
    a_src = np.array([0, 0, 0, 1], dtype=np.int8)
    train_orig_ids = np.array([10, 20, 30], dtype=np.int64)

    in_npz = tmp_path / "in.npz"
    np.savez_compressed(
        in_npz,
        t_ptr=t_ptr,
        t_idx=t_idx,
        t_cnt=t_cnt,
        t_source_id=t_src,
        a_ptr=a_ptr,
        a_idx=a_idx,
        a_cnt=a_cnt,
        a_source_id=a_src,
        track_artist_id=track_artist_id,
        train_orig_ids=train_orig_ids,
        train_user_pop=np.array([1, 1, 2, 1, 1], dtype=np.int64),
        train_play_sum=np.array([5.0, 10.0, 5.0, 7.0, 4.0], dtype=np.float64),
    )

    # 1. Default (unaligned a_*): strips user 1 from t_* AND clears a_* completely
    out_unaligned = tmp_path / "out_unaligned.npz"
    _strip_users_from_npz(in_npz, out_unaligned, np.array([False, True, False], dtype=bool))
    with np.load(out_unaligned, allow_pickle=False) as d:
        assert len(d["t_ptr"]) - 1 == 2
        assert np.array_equal(d["t_idx"], np.array([0, 2, 2, 4], dtype=np.int32))
        assert np.array_equal(d["train_orig_ids"], np.array([10, 30], dtype=np.int64))
        assert np.array_equal(d["train_user_pop"], np.array([1, 0, 2, 0, 1], dtype=np.int64))
        assert np.array_equal(d["train_play_sum"], np.array([5.0, 0.0, 5.0, 0.0, 4.0], dtype=np.float64))
        assert len(d["a_ptr"]) == 1 and int(d["a_ptr"][0]) == 0
        assert len(d["a_idx"]) == 0 and len(d["a_cnt"]) == 0 and len(d["a_source_id"]) == 0

    # 2. Explicit aligned drop_a_user_mask: strips specified rows from both t_* and a_*
    out_aligned = tmp_path / "out_aligned.npz"
    _strip_users_from_npz(
        in_npz,
        out_aligned,
        np.array([False, True, False], dtype=bool),
        drop_a_user_mask=np.array([False, True, False, True], dtype=bool),
    )
    with np.load(out_aligned, allow_pickle=False) as d:
        assert len(d["t_ptr"]) - 1 == 2
        assert len(d["a_ptr"]) - 1 == 2
        assert np.array_equal(d["a_idx"], np.array([0, 1, 1, 3], dtype=np.int32))
        assert np.array_equal(d["a_cnt"], np.array([5, 3, 2, 4], dtype=np.int32))


def test_scan_audio_shards_dsp_catches_nonzero_hamming_opus_duplicate(tmp_path: Path) -> None:
    """Real OGG/OPUS re-encode with 1..4-bit Hamming drift must still be caught as duplicate (kills M15)."""
    sr = 48000
    t = np.arange(sr * 18, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(7)
    sig = (
        0.20 * np.sin(2.0 * np.pi * (180.0 + 40.0 * np.sin(0.3 * t)) * t)
        + 0.15 * np.sin(2.0 * np.pi * (440.0 + 25.0 * np.cos(0.7 * t)) * t)
        + 0.10 * np.sin(2.0 * np.pi * (920.0 + 60.0 * np.sin(1.1 * t)) * t)
        + 0.06 * np.sin(2.0 * np.pi * (1850.0 + 90.0 * np.cos(0.4 * t)) * t)
        + 0.03 * rng.standard_normal(len(t)).astype(np.float32)
    )
    pcm = np.stack([sig, sig * 0.9], axis=1).astype(np.float32)

    wav_p = tmp_path / "trk_a_orig.wav"
    opus_p = tmp_path / "trk_b_opus_dup.opus"
    sf.write(str(wav_p), pcm, sr, subtype="FLOAT")
    sf.write(str(opus_p), pcm, sr, format="OGG", subtype="OPUS", compression_level=0.7)

    dec_opus, dec_sr = sf.read(str(opus_p), dtype="float32", always_2d=True)
    h_wav = int(compute_compact_fingerprint(pcm.mean(axis=1), sr), 16)
    h_opus = int(compute_compact_fingerprint(dec_opus.mean(axis=1), int(dec_sr)), 16)
    ham_dist = (h_wav ^ h_opus).bit_count()
    assert 0 <= ham_dist <= 4, f"Expected <=4-bit Hamming distance on Opus re-encode, got {ham_dist}"

    # Also construct a lightly trimmed/noisy duplicate with strictly non-zero 1..4-bit Hamming drift (kills M15)
    trim_samples = int(sr * 0.45)
    pcm_trim = pcm[trim_samples:].copy()
    pcm_trim += 0.025 * np.random.default_rng(19).standard_normal(pcm_trim.shape).astype(np.float32)
    opus_drift_p = tmp_path / "trk_c_drift_dup.opus"
    sf.write(str(opus_drift_p), np.clip(pcm_trim, -0.98, 0.98), sr, format="OGG", subtype="OPUS", compression_level=0.7)
    dec_drift, dec_drift_sr = sf.read(str(opus_drift_p), dtype="float32", always_2d=True)
    h_drift = int(compute_compact_fingerprint(dec_drift.mean(axis=1), int(dec_drift_sr)), 16)
    drift_dist = (h_wav ^ h_drift).bit_count()
    assert 0 <= drift_dist <= 4, f"Expected <=4-bit Hamming distance on trimmed Opus dup, got {drift_dist}"

    shard = tmp_path / "wave3_audio_ham.tar"
    with tarfile.open(shard, "w") as tf:
        tf.add(wav_p, arcname="trk_a_orig.wav")
        tf.add(opus_p, arcname="trk_b_opus_dup.opus")
        tf.add(opus_drift_p, arcname="trk_c_drift_dup.opus")

    rep = scan_audio_shards_dsp([shard], out_path=tmp_path / "dsp_ham.json", workers=1)
    assert rep["n_total"] == 3
    assert rep["n_kept"] == 1
    assert "dsp_spectral_duplicate" in rep["dropped_stems"]["trk_b_opus_dup"]
    assert "dsp_spectral_duplicate" in rep["dropped_stems"]["trk_c_drift_dup"]


def test_build_audio_clean_mask_preserves_empty_album_30s_tracks(tmp_path: Path) -> None:
    """Two 30s-clamped tracks with identical artist/title and empty album must NOT be collapsed (kills M16)."""
    genres_csv = tmp_path / "genres.csv"
    genres_csv.write_text("genre_id,parent,title,top_level\n1,0,Rock,1\n", encoding="utf-8")
    tracks_csv = tmp_path / "tracks.csv"
    tracks_csv.write_text(
        ",album,track,track,track\n"
        ",title,duration,genre_top,genres\n"
        "track_id,,,,\n"
        "1,,30,Rock,\"[1]\"\n"
        "2,,30,Rock,\"[1]\"\n",
        encoding="utf-8",
    )
    jam_tsv = tmp_path / "jamendo.tsv"
    jam_tsv.write_text("TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"track_id": "fma:000001", "stem": "fma_000001", "source": "fma_large", "norm_artist": "same band", "norm_title": "epoch symbol", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000002", "stem": "fma_000002", "source": "fma_large", "norm_artist": "same band", "norm_title": "epoch symbol", "duration_s": 30.0, "opus_bytes": 299000},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    res = build_audio_clean_mask(
        manifest,
        tmp_path / "mask_empty_album.json",
        fma_tracks_csv=tracks_csv,
        fma_genres_csv=genres_csv,
        jamendo_tsv=jam_tsv,
        cfg=AudioHygieneConfig(),
    )
    assert set(res["keep_stems"]) == {"fma_000001", "fma_000002"}
    assert res["n_dropped"] == 0
