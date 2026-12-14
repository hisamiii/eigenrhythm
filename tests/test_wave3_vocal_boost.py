"""Unit & invariant tests for Wave 3 additive vocal/modern boost pack (`scripts/prepare_wave3_vocal_boost.py`)."""

from __future__ import annotations

import json
import sqlite3
import tarfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from scripts.clean_wave3_data import AudioHygieneConfig, compute_compact_fingerprint
from scripts.prepare_wave3_vocal_boost import (
    OPUS_SAMPLE_RATE,
    BlocklistIndex,
    SpectralFingerprintIndex,
    build_vocal_boost_blocklist,
    extract_candidate_artists,
    extract_title_featured_artists,
    is_non_vocal_or_spam_title,
    load_wave3_pack_dedup_index,
    norm_artist_nfkd,
    strip_diacritics_nfkd,
    transcode_and_dsp_check_opus,
    verify_vocal_boost_pack,
)


def _make_synthetic_music_pcm(sr: int = 24000, duration_s: float = 18.0, base_hz: float = 220.0) -> np.ndarray:
    """Create a rich time-varying broadband harmonic stereo signal that passes DSP and has stable 2D deltas."""
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, dtype=np.float32)
    # Distinct per-band temporal envelopes so 2D time-frequency deltas are strong and well above codec noise
    freqs_l = [base_hz * k for k in (0.5, 1.0, 1.5, 2.2, 3.3, 5.1, 8.0, 12.5, 20.0)]
    freqs_r = [f * 1.015 for f in freqs_l]
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    for idx, (fl, fr) in enumerate(zip(freqs_l, freqs_r)):
        mod = (0.55 + 0.45 * np.sin(2.0 * np.pi * (0.25 + 0.13 * idx) * t + idx * 0.7)).astype(np.float32)
        amp = np.float32(0.14 / (1.0 + 0.12 * idx))
        left += amp * mod * np.sin(2.0 * np.pi * fl * t + idx * 0.3).astype(np.float32)
        right += amp * mod * np.sin(2.0 * np.pi * fr * t + idx * 0.5).astype(np.float32)
    return np.clip(np.column_stack([left, right]), -0.85, 0.85).astype(np.float32)


def _build_fixture_data_dir(root: Path) -> Path:
    """Create a realistic miniature fixture with all 5 exclusion datasets + wave3_pack manifest."""
    data_dir = root / "data"
    (data_dir / "bench_p6" / "embeddings_v2").mkdir(parents=True)
    (data_dir / "bench_underground_1k").mkdir(parents=True)
    (data_dir / "academic_suite" / "mtt").mkdir(parents=True)
    (data_dir / "academic_suite" / "spotify_mpd_sealed").mkdir(parents=True)
    (data_dir / "wave3_dataprep").mkdir(parents=True)

    # 1. bench_p6 corpus.sqlite + keys.json
    con_p6 = sqlite3.connect(data_dir / "bench_p6" / "corpus.sqlite")
    con_p6.execute(
        "CREATE TABLE catalog_tracks (track_id INT, artist TEXT, norm_artist TEXT, title TEXT, "
        "norm_title TEXT, recording_mbid TEXT, artist_mbid TEXT, deezer_artist_id INT)"
    )
    con_p6.execute(
        "CREATE TABLE raw_listens (artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT, "
        "recording_mbid TEXT, artist_mbid TEXT)"
    )
    con_p6.execute(
        "INSERT INTO catalog_tracks VALUES (1, 'The Weeknd', 'weeknd', 'Blinding Lights', 'blinding lights', "
        "'rec-mbid-p6-1', 'art-mbid-p6-1', 4050205)"
    )
    con_p6.execute(
        "INSERT INTO catalog_tracks VALUES (2, 'Sisqó', 'sisqó', 'Thong Song', 'thong song', "
        "'rec-mbid-sisqo', 'art-mbid-sisqo', 12345)"
    )
    con_p6.execute(
        "INSERT INTO catalog_tracks VALUES (3, '長沼英樹', '長沼英樹', 'The Concept of Love', 'concept of love', "
        "'rec-mbid-naganuma', 'art-mbid-naganuma', 67890)"
    )
    con_p6.execute(
        "INSERT INTO raw_listens VALUES ('SZA & Kendrick Lamar', 'sza kendrick lamar', 'All The Stars', "
        "'all the stars', 'rec-mbid-p6-raw', 'art-mbid-p6-raw')"
    )
    con_p6.commit()
    con_p6.close()
    (data_dir / "bench_p6" / "embeddings_v2" / "keys.json").write_text(json.dumps(["t:1", "t:2", "t:3"]), encoding="utf-8")

    # 2. ug1k corpus.sqlite
    con_ug = sqlite3.connect(data_dir / "bench_underground_1k" / "corpus.sqlite")
    con_ug.execute(
        "CREATE TABLE catalog_tracks (track_id INT, artist TEXT, norm_artist TEXT, title TEXT, "
        "norm_title TEXT, recording_mbid TEXT, artist_mbid TEXT, deezer_artist_id INT)"
    )
    con_ug.execute(
        "INSERT INTO catalog_tracks VALUES (10, 'Underground Vocalist', 'underground vocalist', 'Night Echo', "
        "'night echo', 'rec-mbid-ug-1', 'art-mbid-ug-1', 998877)"
    )
    con_ug.commit()
    con_ug.close()

    # 3. MagnaTagATune clip_info_final.csv
    mtt_csv = data_dir / "academic_suite" / "mtt" / "clip_info_final.csv"
    mtt_csv.write_text(
        '"clip_id"\t"track_number"\t"title"\t"artist"\t"album"\n'
        '"2"\t"01"\t"BWV54 Aria"\t"American Bach Soloists"\t"Cantatas"\n',
        encoding="utf-8",
    )

    # 4. Spotify MPD sealed eval (aligned to bench_p6 3-track catalog)
    (data_dir / "academic_suite" / "spotify_mpd_sealed" / "sealed_mpd_manifest.json").write_text(
        json.dumps({"n_catalog_tracks": 3, "n_test_users": 1000}),
        encoding="utf-8",
    )
    np.savez(
        data_dir / "academic_suite" / "spotify_mpd_sealed" / "sealed_mpd_split.npz",
        track_artist_id=np.array([0, 1, 2], dtype=np.int32),
        zero_train_artist_mask=np.array([True, False, True], dtype=bool),
    )

    # 5. Personal library.db
    con_lib = sqlite3.connect(data_dir / "library.db")
    con_lib.execute("CREATE TABLE tracks (artist TEXT, album_artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT)")
    con_lib.execute("CREATE TABLE quodlibet_tracks (mb_artist_id TEXT, mb_track_id TEXT)")
    con_lib.execute("CREATE TABLE ytm_plays (artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT)")
    con_lib.execute("CREATE TABLE lastfm_scrobbles (artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT, mbid TEXT)")
    con_lib.execute("INSERT INTO tracks VALUES ('Personal Fav Singer', 'Personal Fav Singer', 'personal fav singer', 'Fav Song', 'fav song')")
    con_lib.execute("INSERT INTO quodlibet_tracks VALUES ('lib-art-mbid-1', 'lib-rec-mbid-1')")
    con_lib.execute("INSERT INTO ytm_plays VALUES ('YTM Secret Artist', 'ytm secret artist', 'Secret Track', 'secret track')")
    con_lib.execute("INSERT INTO lastfm_scrobbles VALUES ('Scrobble Duo', 'scrobble duo', 'Track X', 'track x', 'lfm-rec-mbid-1')")
    con_lib.commit()
    con_lib.close()

    # 6. Existing wave3_pack audio manifest (for cross-pack dedup)
    (data_dir / "wave3_dataprep" / "wave3_audio_manifest.jsonl").write_text(
        json.dumps(
            {
                "track_id": "jamendo:track_12345",
                "stem": "jam_12_12345",
                "source": "mtg_jamendo_raw30s",
                "norm_artist": "existing cc artist",
                "norm_title": "already packed track",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return data_dir


def test_artist_normalization_splitting_and_featured_extraction() -> None:
    # Collaboration splitting + featured title extraction
    toks = extract_candidate_artists("Alpha Singer & Beta Rapper", "Neon Lights (feat. Gamma Vocalist)")
    assert "alpha singer" in toks
    assert "beta rapper" in toks
    assert "gamma vocalist" in toks

    # Protected band name must NOT be shattered
    prot = extract_candidate_artists("Simon & Garfunkel", "Bridge Over Troubled Water")
    assert "simon garfunkel" in prot
    assert "simon" not in prot
    assert "garfunkel" not in prot

    # Title featured artists with ft. / with
    feat_toks = extract_title_featured_artists("Midnight Drive (with Delta Guest)")
    assert "delta guest" in feat_toks

    # NFKD diacritic stripping & Latin stroke/ligature folding (#530 gate hygiene)
    assert norm_artist_nfkd("Sisqó") == "sisqo"
    assert norm_artist_nfkd("Beyoncé") == "beyonce"
    assert norm_artist_nfkd("Röyksopp") == "royksopp"
    assert norm_artist_nfkd("Måneskin") == "maneskin"
    assert strip_diacritics_nfkd("Łukasz Østergaard") == "Lukasz Ostergaard"


def test_diacritic_and_mbid_romanization_exclusion(tmp_path: Path) -> None:
    """Verify #530 gate audit cases: diacritic variants (`Sisqó`/`Sisqo`) and CJK/romanized MBID overlap."""
    data_dir = _build_fixture_data_dir(tmp_path)
    out_dir = tmp_path / "out"
    payload = build_vocal_boost_blocklist(data_dir, out_dir)
    bl = BlocklistIndex(payload)

    # Diacritic variant in blocklist (`Sisqó`) MUST block plain-ASCII candidate (`Sisqo`) and vice versa
    blocked, reason = bl.is_blocked("Sisqo", "Unseen Track")
    assert blocked is True and reason == "blocked_artist"
    blocked_feat, _ = bl.is_blocked("Clean Rapper", "Party (feat. Sisqo)")
    assert blocked_feat is True

    # Cross-script romanization (`長沼英樹` in eval vs `Hideki Naganuma` in candidate):
    # blocked via artist_mbid, multi-artist artist_mbids list, recording_mbid, or deezer_artist_id!
    b_amb, r_amb = bl.is_blocked("Hideki Naganuma", "Jet Set Groove", artist_mbid="ART-MBID-NAGANUMA")
    assert b_amb is True and r_amb == "blocked_artist_mbid"
    b_ambs, r_ambs = bl.is_blocked("Hideki Naganuma", "Jet Set Groove", artist_mbids=["other-mbid", "art-mbid-naganuma"])
    assert b_ambs is True and r_ambs == "blocked_artist_mbid"
    b_rmb, r_rmb = bl.is_blocked("Hideki Naganuma", "Concept Remix", recording_mbid="rec-mbid-naganuma")
    assert b_rmb is True and r_rmb == "blocked_recording_mbid"
    b_dz, r_dz = bl.is_blocked("Hideki Naganuma", "Jet Set Groove", deezer_artist_id=67890)
    assert b_dz is True and r_dz == "blocked_deezer_artist_id"


def test_non_vocal_and_spam_title_filter() -> None:
    assert is_non_vocal_or_spam_title("Blinding Lights (Karaoke Version)")
    assert is_non_vocal_or_spam_title("Beat 12 - Instrumental")
    assert is_non_vocal_or_spam_title("Deep Rain Sounds for Sleep")
    assert is_non_vocal_or_spam_title("Song X (Sped Up)")
    assert is_non_vocal_or_spam_title("Album Crossfade Digest XFD")
    assert not is_non_vocal_or_spam_title("Neon Heartbeat (Acoustic Vocal Mix)")
    assert not is_non_vocal_or_spam_title("Supernova")


def test_zero_leakage_blocklist_across_all_five_sources(tmp_path: Path) -> None:
    data_dir = _build_fixture_data_dir(tmp_path)
    out_dir = tmp_path / "out"
    payload = build_vocal_boost_blocklist(data_dir, out_dir)
    bl = BlocklistIndex(payload)

    assert payload["spotify_mpd_eval_verification"]["verified"] is True
    assert (out_dir / "wave3_vocal_boost_blocklist.json").exists()
    assert (out_dir / "wave3_vocal_boost_blocklist_summary.json").exists()

    # 1. bench_p6 direct artist, atomic split artist from raw_listens, featured in title, MBID, Deezer ID
    assert bl.is_blocked("The Weeknd", "Some Other Song")[0] is True
    assert bl.is_blocked("Kendrick Lamar", "Brand New Track")[0] is True
    assert bl.is_blocked("Totally Clean Artist", "Collab (feat. SZA)")[0] is True
    assert bl.is_blocked("Alias Name", "Track", recording_mbid="REC-MBID-P6-1")[0] is True
    assert bl.is_blocked("Alias Name", "Track", artist_mbid="art-mbid-p6-1")[0] is True
    assert bl.is_blocked("Alias Name", "Track", deezer_artist_id=4050205)[0] is True

    # 2. ug1k direct artist & deezer ID
    assert bl.is_blocked("Underground Vocalist", "Anything")[0] is True
    assert bl.is_blocked("New Alias", "Anything", deezer_artist_id=998877)[0] is True

    # 3. MagnaTagATune artist
    assert bl.is_blocked("American Bach Soloists", "Any Cantata")[0] is True

    # 4. Personal library.db across tracks, quodlibet MBIDs, ytm_plays, lastfm_scrobbles
    assert bl.is_blocked("Personal Fav Singer", "Unheard Song")[0] is True
    assert bl.is_blocked("YTM Secret Artist", "Other Song")[0] is True
    assert bl.is_blocked("Scrobble Duo", "Other")[0] is True
    assert bl.is_blocked("Other", "Other", artist_mbid="lib-art-mbid-1")[0] is True
    assert bl.is_blocked("Other", "Other", recording_mbid="lfm-rec-mbid-1")[0] is True

    # 5. Clean unseen artist must pass!
    assert bl.is_blocked("Completely Unseen Vocalist", "Fresh Vocal Track")[0] is False

    # 6. Cross-pack wave3_pack dedup index
    w3 = load_wave3_pack_dedup_index(data_dir)
    assert "jamendo:track_12345" in w3["track_ids"]
    assert "existing cc artist|||already packed track" in w3["artist_titles"]


def test_transcode_dsp_gate_and_spectral_fp_dedup(tmp_path: Path) -> None:
    cfg = AudioHygieneConfig()
    cfg_dict = asdict(cfg)

    # A. Clean vocal-like harmonic clip -> passes 24kHz stereo OGG/OPUS 48k_vbr + DSP
    clean_wav = tmp_path / "clean.wav"
    pcm_clean = _make_synthetic_music_pcm(OPUS_SAMPLE_RATE, 20.0, base_hz=261.63)
    sf.write(str(clean_wav), pcm_clean, OPUS_SAMPLE_RATE, subtype="PCM_16")

    dst_opus = tmp_path / "clean.opus"
    meta = {
        "track_id": "test:clean_1",
        "stem": "test_clean_1",
        "source": "deezer_preview",
        "norm_artist": "unseen singer",
        "norm_title": "clean melody",
    }
    res_ok = transcode_and_dsp_check_opus((str(clean_wav), str(dst_opus), meta, cfg_dict))
    assert res_ok["ok"] is True
    rec = res_ok["record"]
    assert rec["samplerate"] == 24000
    assert rec["channels"] == 2
    assert rec["duration_s"] >= 19.5
    assert rec["opus_bytes"] >= cfg.min_opus_bytes
    assert len(rec["fingerprint"]) == 16

    # B. Dead silence clip -> rejected by DSP gate
    silent_wav = tmp_path / "silent.wav"
    sf.write(str(silent_wav), np.full((OPUS_SAMPLE_RATE * 18, 2), 1e-6, dtype=np.float32), OPUS_SAMPLE_RATE)
    res_sil = transcode_and_dsp_check_opus((str(silent_wav), str(tmp_path / "sil.opus"), dict(meta, stem="sil"), cfg_dict))
    assert res_sil["ok"] is False

    # C. Too short (<15s) clip -> rejected
    short_wav = tmp_path / "short.wav"
    sf.write(str(short_wav), _make_synthetic_music_pcm(OPUS_SAMPLE_RATE, 8.0), OPUS_SAMPLE_RATE)
    res_short = transcode_and_dsp_check_opus((str(short_wav), str(tmp_path / "short.opus"), dict(meta, stem="short"), cfg_dict))
    assert res_short["ok"] is False
    assert "short_duration_lt_15s" in res_short["reasons"]

    # D. Spectral-delta fingerprint dedup catches re-encoded / gain-scaled duplicate, preserves distinct track
    fp_idx = SpectralFingerprintIndex(max_hamming=4)
    is_dup_1, _ = fp_idx.check_and_add(rec["fingerprint"], "test_clean_1")
    assert is_dup_1 is False

    # Gain-scaled copy of same signal
    scaled_wav = tmp_path / "scaled.wav"
    sf.write(str(scaled_wav), pcm_clean * 0.6, OPUS_SAMPLE_RATE, subtype="PCM_16")
    res_scaled = transcode_and_dsp_check_opus((str(scaled_wav), str(tmp_path / "scaled.opus"), dict(meta, stem="scaled"), cfg_dict))
    assert res_scaled["ok"] is True
    is_dup_2, matched = fp_idx.check_and_add(res_scaled["record"]["fingerprint"], "scaled")
    assert is_dup_2 is True
    assert matched == "test_clean_1"

    # Distinct musical content must NOT collide
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 20.0, OPUS_SAMPLE_RATE * 20, dtype=np.float32)
    # Time-varying melody with completely different temporal-spectral pattern
    freq_t = 310.0 + 180.0 * np.sin(2.0 * np.pi * 0.23 * t)
    phase = np.cumsum(2.0 * np.pi * freq_t / OPUS_SAMPLE_RATE)
    distinct_mono = (0.4 * np.sin(phase) * (0.5 + 0.5 * np.cos(2.0 * np.pi * 0.41 * t)) + 0.02 * rng.standard_normal(t.size)).astype(np.float32)
    fp_distinct = compute_compact_fingerprint(distinct_mono, OPUS_SAMPLE_RATE)
    is_dup_3, _ = fp_idx.check_and_add(fp_distinct, "distinct")
    assert is_dup_3 is False


def test_verify_pack_passes_clean_and_fails_on_leaked_artist(tmp_path: Path) -> None:
    data_dir = _build_fixture_data_dir(tmp_path)
    out_dir = tmp_path / "vocal_boost"
    build_vocal_boost_blocklist(data_dir, out_dir)
    bl_path = out_dir / "wave3_vocal_boost_blocklist.json"

    # Produce one clean opus track inside a tar shard
    wav_p = tmp_path / "good.wav"
    sf.write(str(wav_p), _make_synthetic_music_pcm(OPUS_SAMPLE_RATE, 20.0, 293.66), OPUS_SAMPLE_RATE, subtype="PCM_16")
    opus_p = tmp_path / "good.opus"
    meta = {
        "track_id": "deezer:777001",
        "stem": "dz_777001",
        "source": "deezer_preview",
        "artist_tokens": ["brand new artist"],
        "norm_artist": "brand new artist",
        "norm_title": "fresh vocal song",
    }
    res = transcode_and_dsp_check_opus((str(wav_p), str(opus_p), meta, asdict(AudioHygieneConfig())))
    assert res["ok"] is True

    shards_dir = out_dir / "audio_shards"
    shards_dir.mkdir(parents=True)
    shard_p = shards_dir / "wave3_vocal_boost_000.tar"
    with tarfile.open(shard_p, "w") as tf:
        tf.add(opus_p, arcname="dz_777001.opus")

    row = {k: v for k, v in res["record"].items() if k != "opus_path"}
    row["shard"] = shard_p.name
    row["arcname"] = "dz_777001.opus"
    manifest_p = out_dir / "wave3_vocal_boost_manifest.jsonl"
    manifest_p.write_text(json.dumps(row) + "\n", encoding="utf-8")

    # Clean pack must pass 100%
    ver = verify_vocal_boost_pack(data_dir, out_dir, bl_path, dsp_workers=1)
    assert ver["ok"] is True
    assert ver["zero_leakage"]["passed"] is True
    assert ver["zero_leakage"]["total_overlap_hits"] == 0
    assert ver["dsp_hygiene"]["n_dropped"] == 0

    # Inject a leaked featured eval artist -> MUST raise AssertionError!
    leaked_row = dict(row)
    leaked_row["artist_tokens"] = ["brand new artist", "weeknd"]
    manifest_p.write_text(json.dumps(leaked_row) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
        verify_vocal_boost_pack(data_dir, out_dir, bl_path, dsp_workers=1)

    # Inject a romanized CJK artist leaking via artist_mbid -> MUST raise AssertionError!
    leaked_mbid_row = dict(row)
    leaked_mbid_row["norm_artist"] = "hideki naganuma"
    leaked_mbid_row["artist_tokens"] = ["hideki naganuma"]
    leaked_mbid_row["artist_mbids"] = ["art-mbid-naganuma"]
    manifest_p.write_text(json.dumps(leaked_mbid_row) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
        verify_vocal_boost_pack(data_dir, out_dir, bl_path, dsp_workers=1)

    # Inject a diacritic-stripped eval artist (`sisqo` vs `Sisqó`) -> MUST raise AssertionError!
    leaked_diac_row = dict(row)
    leaked_diac_row["norm_artist"] = "sisqo"
    leaked_diac_row["artist_tokens"] = ["sisqo"]
    manifest_p.write_text(json.dumps(leaked_diac_row) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
        verify_vocal_boost_pack(data_dir, out_dir, bl_path, dsp_workers=1)
