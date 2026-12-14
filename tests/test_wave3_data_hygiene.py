"""Unit tests for deterministic Wave 3 data-hygiene scrub (`scripts/clean_wave3_data.py`)."""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from clean_wave3_data import (  # noqa: E402
    AudioHygieneConfig,
    TasteHygieneConfig,
    analyze_pcm_dsp,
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

    # Gain-shifted copy collides on compact spectral fingerprint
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

    # 2. Too short (< 15s)
    short_pcm = _make_clean_music_pcm(sr=sr, dur_s=8.0)
    assert "dsp_too_short" in analyze_pcm_dsp(short_pcm, sr)["reasons"]

    # 3. Dead silence
    silent = np.full((n, 2), 1e-6, dtype=np.float32)
    assert "dead_silence" in analyze_pcm_dsp(silent, sr)["reasons"]

    # 4. Severe digital clipping
    clipped = np.clip(_make_clean_music_pcm(sr=sr, dur_s=18.0) * 20.0, -1.0, 1.0)
    assert "severe_clipping" in analyze_pcm_dsp(clipped, sr)["reasons"]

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

    # 8. Constant white-noise static
    rng = np.random.default_rng(42)
    white = (0.15 * rng.standard_normal((n, 2))).astype(np.float32)
    assert "white_noise_static" in analyze_pcm_dsp(white, sr)["reasons"]


def test_scan_audio_shards_dsp_detects_duplicates_and_bad_tracks(tmp_path: Path) -> None:
    sr = 24000
    clean = _make_clean_music_pcm(sr=sr, dur_s=18.0, freq=261.6)
    silent = np.zeros((sr * 18, 2), dtype=np.float32)

    shard = tmp_path / "wave3_audio_000.tar"
    with tarfile.open(shard, "w") as tf:
        for stem, arr in [("trk_a", clean), ("trk_b_dup", clean * 0.7), ("trk_c_silent", silent)]:
            wav_p = tmp_path / f"{stem}.wav"
            sf.write(str(wav_p), arr, sr, subtype="FLOAT")
            tf.add(wav_p, arcname=f"{stem}.wav")

    rep = scan_audio_shards_dsp([shard], out_path=tmp_path / "dsp_rep.json", workers=1)
    assert rep["n_total"] == 3
    assert rep["n_kept"] == 1
    assert rep["n_dropped"] == 2
    assert "dsp_spectral_duplicate" in rep["dropped_stems"]["trk_b_dup"]
    assert "dead_silence" in rep["dropped_stems"]["trk_c_silent"]


def test_build_audio_clean_mask_filters_non_music_and_dedups_safely(tmp_path: Path) -> None:
    # Minimal FMA genres.csv
    genres_csv = tmp_path / "genres.csv"
    genres_csv.write_text(
        "genre_id,parent,title,top_level\n"
        "1,0,Rock,1\n"
        "2,0,Spoken,2\n"
        "3,0,Field Recordings,3\n"
        "4,0,Noise,4\n"
        "5,1,Noise-Rock,1\n"
        "6,0,Experimental,6\n",
        encoding="utf-8",
    )
    # Minimal FMA 3-header tracks.csv
    tracks_csv = tmp_path / "tracks.csv"
    tracks_csv.write_text(
        ",track,track\n"
        ",genre_top,genres\n"
        "track_id,,\n"
        "1,Rock,\"[1]\"\n"
        "2,Spoken,\"[2]\"\n"
        "3,,\"[3]\"\n"
        "4,,\"[4, 6]\"\n"
        "5,Rock,\"[1, 4, 5]\"\n"
        "6,Rock,\"[1]\"\n"
        "7,Rock,\"[1]\"\n"
        "8,Rock,\"[1]\"\n"
        "9,Rock,\"[1]\"\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"track_id": "fma:000001", "stem": "fma_000001", "source": "fma_large", "norm_artist": "band a", "norm_title": "song one", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000002", "stem": "fma_000002", "source": "fma_large", "norm_artist": "talker", "norm_title": "podcast", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000003", "stem": "fma_000003", "source": "fma_large", "norm_artist": "field", "norm_title": "street", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000004", "stem": "fma_000004", "source": "fma_large", "norm_artist": "static", "norm_title": "harsh", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000005", "stem": "fma_000005", "source": "fma_large", "norm_artist": "sonic", "norm_title": "noise rock anthem", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000006", "stem": "fma_000006", "source": "fma_large", "norm_artist": "band a", "norm_title": "song one", "duration_s": 30.0, "opus_bytes": 295000},  # dup of 000001
        {"track_id": "fma:000007", "stem": "fma_000007", "source": "fma_large", "norm_artist": "band b", "norm_title": "untitled", "duration_s": 30.0, "opus_bytes": 300000},
        {"track_id": "fma:000008", "stem": "fma_000008", "source": "fma_large", "norm_artist": "band b", "norm_title": "untitled", "duration_s": 30.0, "opus_bytes": 300000},  # generic untitled kept
        {"track_id": "fma:000009", "stem": "fma_000009", "source": "fma_large", "norm_artist": "band c", "norm_title": "jingle", "duration_s": 9.5, "opus_bytes": 100000},  # too short
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_mask = tmp_path / "mask.json"
    res = build_audio_clean_mask(
        manifest,
        out_mask,
        fma_tracks_csv=tracks_csv,
        fma_genres_csv=genres_csv,
        cfg=AudioHygieneConfig(),
    )
    kept = set(res["keep_stems"])
    # Kept: 000001 (clean rock), 000005 (Noise-Rock rescued!), 000007 & 000008 (generic 'untitled' not deduped)
    assert kept == {"fma_000001", "fma_000005", "fma_000007", "fma_000008"}
    assert "fma_non_music_speech_radio" in res["drop_reasons_by_stem"]["fma_000002"]
    assert "fma_non_music_field_collage_sfx" in res["drop_reasons_by_stem"]["fma_000003"]
    assert "fma_pure_noise_only" in res["drop_reasons_by_stem"]["fma_000004"]
    assert "near_duplicate_meta_duration" in res["drop_reasons_by_stem"]["fma_000006"]
    assert "short_duration_lt_15s" in res["drop_reasons_by_stem"]["fma_000009"]


def test_clean_taste_matrix_drops_bots_loops_single_artist_and_preserves_zero_leakage(tmp_path: Path) -> None:
    # 10 tracks across 5 artists (2 tracks per artist)
    track_artist_id = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int32)

    # Build 20 normal src=0 users + 3 pathological src=0 users:
    #  - u20: single-artist track user (tracks 0, 1 both artist 0)
    #  - u21: sleep-loop user (track 0 = 500 plays, track 2 = 1 play -> top1_share=0.998)
    #  - u22: bot high-plays outlier (50,000 plays across 6 tracks)
    t_rows = [([0, 2, 4], [2, 3, 1]) for _ in range(20)]
    t_rows.append(([0, 1], [5, 4]))  # u20 single-artist
    t_rows.append(([0, 2], [500, 1]))  # u21 sleep-loop
    t_rows.append(([0, 2, 4, 6, 8], [10000, 10000, 10000, 10000, 10000]))  # u22 bot plays

    t_ptr = np.zeros(len(t_rows) + 1, dtype=np.int64)
    t_idx = np.concatenate([np.array(r[0], dtype=np.int32) for r in t_rows])
    t_cnt = np.concatenate([np.array(r[1], dtype=np.int32) for r in t_rows])
    np.cumsum([len(r[0]) for r in t_rows], out=t_ptr[1:])
    t_src = np.zeros(len(t_rows), dtype=np.int8)

    # Artist matrix: 20 normal users + 1 loop user
    a_rows = [([0, 1, 2], [5, 4, 3]) for _ in range(20)]
    a_rows.append(([0, 1], [1000, 1]))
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

    cfg = TasteHygieneConfig(
        drop_single_artist_track_users=True,
        bot_deg_quantile=0.99,
        bot_plays_quantile=0.95,
        bot_deg_min_floor=10,
        loop_top1_share=0.90,
        loop_min_plays=50,
        min_deg_track=2,
        min_deg_artist=2,
    )
    meta = clean_taste_matrix(in_npz, out_npz, cfg=cfg)
    assert meta["track_stats"]["u_before"] == 23
    assert meta["track_stats"]["u_after"] == 20
    assert meta["track_stats"]["reasons"]["single_artist_track_user"] == 1
    assert meta["track_stats"]["reasons"]["sleep_loop_single_item_spam"] == 1
    assert meta["track_stats"]["reasons"]["bot_high_plays"] >= 1
    assert meta["artist_stats"]["u_after"] == 20

    with np.load(out_npz, allow_pickle=False) as d:
        assert len(d["train_orig_ids"]) == 20
        assert set(d["train_orig_ids"].tolist()).isdisjoint(set(eval_orig_ids.tolist()))
        assert np.array_equal(d["eval_orig_ids"], eval_orig_ids)
        assert int(d["train_user_pop"][0]) == 20
        assert int(d["t_ptr"][-1]) == len(d["t_idx"])
