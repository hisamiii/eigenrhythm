"""Unit, adversarial mutant, parity, and read-only real-data smoke tests for Wave-4 harvest (#598)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE, StereoMultiResFrontend
from eigenrhythm.harvest.wave4 import (
    HarvestStateDB,
    Wave3DedupIndex,
    Wave4Blocklist,
    Wave4PackWriter,
    ai_slop_or_spam_reason,
    extract_center_15s_stereo,
    process_and_verify_pcm,
    prune_blocked_tracks,
    quantize_feats_u8,
    rms_normalize_m18_dbfs,
    verify_and_export_wave4_pack,
    verify_manifest_zero_overlap,
)
from eigenrhythm.harvest.leakage_gate import ZeroLeakageViolationError, strip_ensemble_suffixes
from scripts.w3_train_worker import DiskFrontendMmapCache


def _synth_music_stereo(
    duration_s: float = 16.0,
    sr: int = SAMPLE_RATE,
    rms_dbfs: float = -12.0,
    seed: int = 0,
    mono: bool = False,
) -> np.ndarray:
    """Synthesize a rich multi-harmonic time-varying stereo music-like waveform."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(seed)
    f0 = 110.0 + 35.0 * (seed % 5)
    # Time-varying chord progression + rhythmic amplitude envelope so spectral flatness & RMS CV look musical
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 2.1 * t) * np.cos(2.0 * np.pi * 0.35 * t)
    sig_l = np.zeros(n, dtype=np.float32)
    sig_r = np.zeros(n, dtype=np.float32)
    for k, amp in ((1, 0.50), (2, 0.35), (3, 0.25), (4, 0.18), (5, 0.12), (7, 0.08)):
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        w = np.sin(2.0 * np.pi * (f0 * k) * t + ph)
        sig_l += amp * w * env
        sig_r += amp * np.sin(2.0 * np.pi * (f0 * k * (1.0 if mono else 1.003)) * t + ph + (0.0 if mono else 0.4)) * env
    st = np.stack([sig_l, sig_l if mono else sig_r], axis=-1).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean((0.5 * (st[:, 0] + st[:, 1])) ** 2) + 1e-12))
    target_rms = 10.0 ** (rms_dbfs / 20.0)
    return np.clip(st * (target_rms / cur_rms), -0.95, 0.95).astype(np.float32)


def _make_synthetic_eval_data_dir(tmp_path: Path) -> Path:
    """Create tiny synthetic bench_p6, ug1k, personal library.db, and MTT fixtures."""
    (tmp_path / "bench_p6").mkdir(parents=True)
    (tmp_path / "bench_underground_1k").mkdir(parents=True)
    (tmp_path / "academic_suite" / "mtt").mkdir(parents=True)

    with sqlite3.connect(tmp_path / "bench_p6/corpus.sqlite") as con:
        con.execute(
            "CREATE TABLE catalog_tracks (artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT, "
            "artist_mbid TEXT, recording_mbid TEXT, deezer_artist_id INTEGER, deezer_track_id INTEGER)"
        )
        con.executemany(
            "INSERT INTO catalog_tracks VALUES (?,?,?,?,?,?,?,?)",
            [
                ("Beck", "beck", "Loser", "loser", "11111111-1111-1111-1111-111111111111", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", 777001, 5550001),
                ("OFFICIAL HIGE DANDISM", "official hige dandism", "Pretender", "pretender", "", "", 777002, 5550002),
                ("I Am", "i am", "Shadow", "shadow", "", "", None, None),
                ("Penguin Cafe Orchestra", "penguin cafe orchestra", "Telephone and Rubber Band", "telephone and rubber band", "", "", None, None),
                ("The Band", "the band", "The Weight", "the weight", "", "", None, None),
            ],
        )

    with sqlite3.connect(tmp_path / "bench_underground_1k/corpus.sqlite") as con:
        con.execute(
            "CREATE TABLE catalog_tracks (artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT, "
            "artist_mbid TEXT, recording_mbid TEXT, deezer_artist_id INTEGER, deezer_track_id INTEGER, itunes_track_id INTEGER)"
        )
        con.executemany(
            "INSERT INTO catalog_tracks VALUES (?,?,?,?,?,?,?,?,?)",
            [
                ("Aphex Twin", "aphex twin", "Xtal", "xtal", "22222222-2222-2222-2222-222222222222", "", 580, 6660001, 99887766),
                ("スピッツ", "スピッツ", "チェリー", "チェリー", "", "", None, None, None),
                ("Bill Laurance", "bill laurance", "The Good Things", "the good things", "", "", 5832768, 822134512, None),
                ("Yaron Herman Trio", "yaron herman trio", "No Surprises", "no surprises", "", "", 162182, 42386841, None),
                ("Mame Khan", "mame khan", "Chaudhary", "chaudhary", "", "", 3575621, 3156725211, None),
            ],
        )

    with sqlite3.connect(tmp_path / "library.db") as con:
        con.execute("CREATE TABLE tracks (artist TEXT, album_artist TEXT, title TEXT)")
        con.execute("INSERT INTO tracks VALUES ('t+pazolite', 't+pazolite', 'Oshama Scramble')")
        con.execute("CREATE TABLE candidates (artist TEXT, title TEXT, link TEXT, query TEXT)")
        con.execute("INSERT INTO candidates VALUES ('Camellia', 'Ghost', 'https://cametek.bandcamp.com/track/ghost', '')")
        con.execute("CREATE TABLE listenbrainz_listens (artist TEXT, title TEXT, recording_mbid TEXT)")
        con.execute(
            "INSERT INTO listenbrainz_listens VALUES ('LB Eval Artist', 'LB Song', 'bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb')"
        )

    (tmp_path / "academic_suite/mtt/clip_info_final.csv").write_text(
        "clip_id\tartist\ttitle\n1\tMTT Eval Artist\tMTT Piece\n",
        encoding="utf-8",
    )

    return tmp_path


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Blocklist & Fail-Closed Mutants
# ---------------------------------------------------------------------------


def test_zero_leakage_blocklist_mutants_and_fail_closed(tmp_path: Path) -> None:
    """Every leakage vector (direct, collab, feat, remixer, CJK, 3-char collapse, URL slug, IDs) fails closed."""
    ddir = _make_synthetic_eval_data_dir(tmp_path)
    bl = Wave4Blocklist.build_from_data_dir(ddir, include_wave3_blocklist_json=False)
    bl.blocked_itunes_artist_ids.add(999888)

    # Mutants that MUST be blocked
    assert bl.block_reason("Beck", "Brand New Song") is not None
    assert bl.block_reason("Clean Artist", "Track (feat. Beck)") is not None
    assert bl.block_reason("Clean Artist", "Track (with Beck)") is not None
    assert bl.block_reason("Clean Artist", "Track (t+pazolite Remix)") is not None
    assert bl.block_reason("Official髭男dism", "Cry Baby") is not None
    assert bl.block_reason("Spitz", "Robinson") is not None
    assert bl.block_reason("IAM", "Marseille") is not None
    assert bl.block_reason("Unknown Alias", "Track", item_url="https://aphextwin.bandcamp.com/track/foo") is not None
    assert bl.block_reason("Unknown Alias", "Track", item_url="https://cametek.bandcamp.com/track/bar") is not None
    assert bl.block_reason("Clean Name", "Clean Title", deezer_artist_id=580) is not None
    assert bl.block_reason("Clean Name", "Clean Title", itunes_artist_id=999888) is not None
    assert bl.block_reason("Clean Name", "Clean Title", artist_mbid="11111111-1111-1111-1111-111111111111") is not None
    assert bl.block_reason("Clean Name", "Clean Title", recording_mbid="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa") is not None
    # listenbrainz_listens.recording_mbid from library.db MUST be blocked
    assert bl.block_reason("Clean Name", "Clean Title", recording_mbid="bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb") is not None
    # Exact deezer_track_id & itunes_track_id from ug1k/p6 MUST be blocked
    assert bl.block_reason("Jubin Nautiyal", "Chaudhary", track_id="deezer:3156725211") is not None
    assert bl.block_reason("Unrelated Name", "Unrelated Title", track_id="itunes:99887766") is not None
    assert bl.block_reason("Unrelated Name", "Unrelated Title", track_id="deezer:5550001") is not None
    # Bidirectional ensemble-suffix matching MUST block both directions without over-blocking stopwords
    assert bl.block_reason("Bill Laurance Trio", "Madeleine") is not None
    assert bl.block_reason("Yaron Herman", "Different Song") is not None
    assert bl.block_reason("Penguin Cafe", "Another Piece") is not None
    assert strip_ensemble_suffixes("the band") == ""
    assert bl.block_reason("The Midnight", "Sunset") is None

    # 2-hop CJK romaji & normalized-separator mutants MUST be caught identically at harvest time
    bl.blocked_artists.update({"chocho", "coast"})
    assert bl.block_reason("ChouCho", "DreamRiser") is not None
    assert bl.block_reason("X-Coast", "Boing Trak") is not None
    # Wave-7 triage #16: separator variants (dash/underscore/slash) of blocked artists
    # must be caught at harvest time (real leakage-gate weakness, fixed in
    # extract_leakage_artist_tokens via separator-part expansion).
    assert bl.block_reason("X_Coast", "Boing Trak") is not None
    assert bl.block_reason("X/Coast", "Boing Trak") is not None
    # Accepted over-blocking trade-off (nekomata sign-off 2026-12-23): a separator
    # segment of a blocked artist matches even inside longer hyphenated names.
    assert bl.block_reason("Port-Coast", "Boing Trak") is not None
    # Substring lookalikes must NOT match (exact token match, no substring blocking).
    assert bl.block_reason("Coastline", "Boing Trak") is None
    # Short ASCII fragments are guarded out by the len>=3 guard: blocked "al" must not
    # match via the separator parts of "X-Al-Y" (all parts < 3 ASCII chars).
    bl.blocked_artists.add("al")
    assert bl.block_reason("X-Al-Y", "Boing Trak") is None

    # Clean artist MUST pass
    assert bl.block_reason("Completely Clean Artist", "Dance With Me") is None

    # verify_manifest_zero_overlap PASSES on clean rows
    clean_rows = [
        {"track_id": "deezer:1", "artist_raw": "Clean Synthwave Duo", "title_raw": "Night Drive"},
        {"track_id": "bandcamp:2", "artist_raw": "Underground Folk Band", "title_raw": "Autumn Wind"},
    ]
    rep = verify_manifest_zero_overlap(clean_rows, blocklist=bl, fail_closed=True)
    assert rep["ok"] is True
    assert rep["zero_artist_overlap"] == 0
    assert rep["zero_track_overlap"] == 0

    # Canonical artist cluster propagation: sibling track of an artist whose other track collides
    # on ug1k deezer_track_id=3156725211 MUST ALSO be flagged via canonicalize_entity_artist_ids!
    cluster_rows = [
        {"track_id": "deezer:3156725211", "artist_raw": "Jubin Nautiyal", "primary_artist": "jubin nautiyal", "deezer_artist_id": 8419888, "title_raw": "Chaudhary"},
        {"track_id": "deezer:3180008251", "artist_raw": "Jubin Nautiyal", "primary_artist": "jubin nautiyal", "deezer_artist_id": 8419888, "title_raw": "Humnava Mere"},
    ]
    cluster_rep = verify_manifest_zero_overlap(cluster_rows, blocklist=bl, fail_closed=False)
    assert cluster_rep["ok"] is False
    assert cluster_rep["zero_track_overlap"] == 1
    assert cluster_rep["zero_artist_overlap"] == 1
    assert "blocked_canonical_artist_cluster:" in cluster_rep["sample_artist_overlaps"][0]["reason"]

    # Injecting a single leaked row MUST raise ZeroLeakageViolationError (fail closed!)
    leaked_rows = clean_rows + [
        {"track_id": "deezer:999", "artist_raw": "Other Artist", "title_raw": "Song (t+pazolite Remix)"},
    ]
    with pytest.raises(ZeroLeakageViolationError):
        verify_manifest_zero_overlap(leaked_rows, blocklist=bl, fail_closed=True)


def test_fail_closed_missing_dbs_wave3_keys_and_no_script_inversion(tmp_path: Path) -> None:
    """Empty data_dir, missing/malformed Wave-3 blocklists, and missing wave4_blocklist.json MUST fail closed."""
    empty_dir = tmp_path / "empty_data"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        Wave4Blocklist.build_from_data_dir(empty_dir, include_wave3_blocklist_json=False)
    with pytest.raises(FileNotFoundError):
        verify_manifest_zero_overlap([], data_dir=empty_dir, fail_closed=True)

    # Missing Wave-3 blocklist JSON when include_wave3_blocklist_json=True MUST fail closed
    ddir = _make_synthetic_eval_data_dir(tmp_path / "partial_data")
    with pytest.raises(FileNotFoundError):
        Wave4Blocklist.build_from_data_dir(ddir, include_wave3_blocklist_json=True)

    # Valid Wave-3 JSON with audio_blocked_art_mbids, audio_blocked_rec_mbids, ug1k_catalog_artist_titles
    (ddir / "wave3_vocal_boost").mkdir(parents=True)
    (ddir / "wave3_dataprep").mkdir(parents=True)
    (ddir / "wave3_vocal_boost/mb_cjk_aliases_cache.json").write_text("{}", encoding="utf-8")
    (ddir / "wave3_vocal_boost/wave3_vocal_boost_blocklist.json").write_text("{}", encoding="utf-8")
    (ddir / "wave3_dataprep/wave3_blocklist.json").write_text(
        json.dumps(
            {
                "audio_blocked_art_mbids": ["cccccccc-cccc-cccc-cccc-cccccccccccc"],
                "audio_blocked_rec_mbids": ["dddddddd-dddd-dddd-dddd-dddddddddddd"],
                "ug1k_catalog_artist_titles": ["ug1k pair artist|||secret song"],
            }
        ),
        encoding="utf-8",
    )
    bl_w3 = Wave4Blocklist.build_from_data_dir(ddir, include_wave3_blocklist_json=True)
    assert bl_w3.block_reason("Clean", "Title", artist_mbid="cccccccc-cccc-cccc-cccc-cccccccccccc") is not None
    assert bl_w3.block_reason("Clean", "Title", recording_mbid="dddddddd-dddd-dddd-dddd-dddddddddddd") is not None
    assert bl_w3.block_reason("UG1K Pair Artist", "Secret Song") is not None

    # Malformed Wave-3 JSON MUST fail closed
    (ddir / "wave3_dataprep/wave3_blocklist.json").write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(RuntimeError):
        Wave4Blocklist.build_from_data_dir(ddir, include_wave3_blocklist_json=True)

    # verify_and_export_wave4_pack MUST fail closed if wave4_blocklist.json is missing
    out_missing_bl = tmp_path / "out_missing_bl"
    db_empty = HarvestStateDB(out_missing_bl / "harvest_state.sqlite")
    try:
        with pytest.raises(FileNotFoundError):
            verify_and_export_wave4_pack(out_missing_bl, db_empty, blocklist=bl_w3)
    finally:
        db_empty.close()

    # Verify src/eigenrhythm/harvest/wave4.py has ZERO `scripts.` imports or `sys.path` mutations
    wave4_src = (_REPO_ROOT / "src/eigenrhythm/harvest/wave4.py").read_text(encoding="utf-8")
    assert "from scripts." not in wave4_src
    assert "import scripts." not in wave4_src
    assert "sys.path" not in wave4_src


# ---------------------------------------------------------------------------
# 2. AI-Slop & Spam Filter Mutants
# ---------------------------------------------------------------------------


def test_ai_slop_and_spam_filter_mutants() -> None:
    """AI-music generators, sleep/noise/karaoke/XFD spam are rejected; real music passes."""
    rejected_cases = [
        ("Suno AI Collective", "Neon Dreams", None, None, None),
        ("Clean Artist", "Track (Made with Udio)", None, None, None),
        ("Boomy Beats", "Chill Loop", None, None, None),
        ("Indie Guy", "My Track", None, ["electronic", "ai-generated"], "bandcamp_preview"),
        ("Sleep Waves", "White Noise 10 Hours", None, None, None),
        ("Healing Studio", "432 Hz Deep Sleep Music", None, None, None),
        ("Pop Covers", "Hit Song (Sped Up)", None, None, None),
        ("Some Artist", "Album XFD Crossfade", None, None, None),
        ("Justice", "Grand Theft Auto VI (GTAVI) Score", None, None, None),
        ("Podcast Host", "Episode 42 Podcast", None, None, None),
    ]
    for art, tit, alb, tags, src in rejected_cases:
        assert ai_slop_or_spam_reason(art, tit, album=alb, tags=tags, source=src) is not None, (art, tit)

    # Duration bounds for Bandcamp mixes / snippets
    assert ai_slop_or_spam_reason("DJ", "2 Hour Mix", source="bandcamp_preview", duration_s=3600.0) is not None
    assert ai_slop_or_spam_reason("Artist", "Tiny Intro", source="bandcamp_preview", duration_s=8.0) is not None

    # Legitimate music (including words containing substring 'ai' like Rain/Saints/Main) MUST pass
    clean_cases = [
        ("Saints of Autumn", "Rain on Main Street", "Midnight Trains", ["indie", "shoegaze"], "bandcamp_preview", 215.0),
        ("Boards of Canada", "Dayvan Cowboy", "The Campfire Headphase", ["electronic"], "deezer_preview", 30.0),
        ("Rina Sawayama", "Dance With Me", "Hold The Girl", None, "itunes_preview", 30.0),
    ]
    for art, tit, alb, tags, src, dur in clean_cases:
        assert ai_slop_or_spam_reason(art, tit, album=alb, tags=tags, source=src, duration_s=dur) is None, (art, tit)


# ---------------------------------------------------------------------------
# 3. Audio DSP, -18 dBFS Normalization, & `feats_u8` Parity + Mutants
# ---------------------------------------------------------------------------


def test_audio_dsp_m18_norm_and_feats_u8_mutants() -> None:
    """NaN/Inf, silence, short clips, and white noise fail closed; valid music preserves raw loudness & matches PyTorch frontend."""
    # Mutant 1: NaN / Inf waveform -> fail closed
    nan_pcm = _synth_music_stereo(16.0, rms_dbfs=-14.0, seed=1)
    nan_pcm[1000, 0] = np.nan
    clip, err = process_and_verify_pcm(nan_pcm)
    assert clip is None and err == "non_finite_pcm"
    with pytest.raises(ValueError):
        rms_normalize_m18_dbfs(nan_pcm)

    # Mutant 2: Silence (-70 dBFS) -> fail closed
    silent_pcm = _synth_music_stereo(16.0, rms_dbfs=-70.0, seed=2)
    clip, err = process_and_verify_pcm(silent_pcm)
    assert clip is None and err is not None
    with pytest.raises(ValueError):
        rms_normalize_m18_dbfs(silent_pcm)

    # Mutant 3: Short clip (< 10s) -> fail closed
    short_pcm = _synth_music_stereo(7.5, rms_dbfs=-14.0, seed=3)
    clip, err = process_and_verify_pcm(short_pcm, min_duration_s=10.0)
    assert clip is None and err is not None and err.startswith("duration_short:")

    # Mutant 4: White noise static -> fail closed
    rng = np.random.default_rng(42)
    noise_pcm = rng.uniform(-0.25, 0.25, size=(SAMPLE_RATE * 16, 2)).astype(np.float32)
    clip, err = process_and_verify_pcm(noise_pcm)
    assert clip is None and err is not None and "white_noise_static" in err

    # Mutant 5: NaN in quantize_feats_u8 -> fail closed
    bad_f = np.zeros((240, 1440), dtype=np.float32)
    bad_f[0, 0] = np.inf
    with pytest.raises(ValueError):
        quantize_feats_u8(bad_f, np.zeros((1440, 4), dtype=np.float32))

    # Happy path stereo music (-10 dBFS raw): preserves raw loudness in Opus, verifies -18 dBFS norm, matches PyTorch frontend
    valid_pcm = _synth_music_stereo(18.0, rms_dbfs=-10.0, seed=7)
    clip, err = process_and_verify_pcm(valid_pcm, contiguous_energy_bands=True)
    assert err is None and clip is not None
    assert abs(clip.raw_rms_dbfs - (-10.0)) < 0.8
    assert -18.5 <= clip.norm_m18_rms_dbfs <= -17.5
    assert clip.feats_u8.shape == (240, 1440) and clip.feats_u8.dtype == np.uint8
    assert clip.scales_f32.shape == (240, 2) and clip.scales_f32.dtype == np.float32
    assert clip.aux_fp16.shape == (1440, 4) and clip.aux_fp16.dtype == np.float16
    assert len(clip.fingerprint) == 16

    # Check raw loudness preserved in stored Opus bytes (`dynamics[:, 8] == mix_db` contract)
    pcm_rt, rt_sr = sf.read(
        __import__("io").BytesIO(clip.opus_bytes), dtype="float32", always_2d=True
    )
    assert rt_sr == SAMPLE_RATE
    rt_mono = 0.5 * (pcm_rt[:, 0] + pcm_rt[:, 1])
    rt_db = 20.0 * np.log10(float(np.sqrt(np.mean(rt_mono**2))) + 1e-12)
    assert abs(rt_db - (-10.0)) < 1.2, f"Raw loudness should stay ~-10 dBFS in Opus, got {rt_db:.2f}"

    # Check exact parity between dequantized `feats_u8` and PyTorch `StereoMultiResFrontend(contiguous_energy_bands=True)`
    fe_torch = StereoMultiResFrontend(contiguous_energy_bands=True).eval()
    center_st = extract_center_15s_stereo(pcm_rt, target_samples=CHUNK_SAMPLES)
    with torch.no_grad():
        f_ref, a_ref = fe_torch(torch.from_numpy(center_st[None, :, :]))
    f_ref_np = f_ref[0].numpy()
    deq = clip.feats_u8.astype(np.float32) * clip.scales_f32[:, 1:2] + clip.scales_f32[:, 0:1]
    cos = float(np.sum(f_ref_np * deq) / (np.linalg.norm(f_ref_np) * np.linalg.norm(deq) + 1e-12))
    assert cos > 0.9995, f"Expected cos > 0.9995 vs PyTorch frontend, got {cos:.6f}"
    assert np.allclose(a_ref[0].numpy(), clip.aux_fp16.astype(np.float32), atol=2e-2)

    # Exact constant channel -> scale must be exact 0.0 (no NaN/subnormal)
    const_f = np.ones((240, 1440), dtype=np.float32) * 3.5
    const_f[96:144, :] = 0.0
    cq, csc, _ = quantize_feats_u8(const_f, np.zeros((1440, 4), dtype=np.float32))
    assert np.all(csc[:, 1] == 0.0)
    assert np.all(cq == 0)

    # Mono clip after Opus round-trip: tiny near-mono side_mel scale stays finite in float32 (no fp16 underflow)
    mono_pcm = _synth_music_stereo(16.0, rms_dbfs=-14.0, seed=9, mono=True)
    m_clip, m_err = process_and_verify_pcm(mono_pcm, contiguous_energy_bands=True)
    assert m_err is None and m_clip is not None
    assert np.all(np.isfinite(m_clip.scales_f32))
    assert float(np.max(m_clip.scales_f32[96:144, 1])) < 1e-4


# ---------------------------------------------------------------------------
# 4. PackWriter, Crash-Resume, `DiskFrontendMmapCache` Compatibility & Verification
# ---------------------------------------------------------------------------


def test_pack_writer_resume_and_disk_frontend_cache_compat(tmp_path: Path) -> None:
    """Packed `.tar` + `feats_u8` resumes cleanly, passes `DiskFrontendMmapCache._is_complete_on_disk`, and verifies zero overlap."""
    ddir = _make_synthetic_eval_data_dir(tmp_path / "data")
    out_dir = tmp_path / "out_w4"
    bl = Wave4Blocklist.build_from_data_dir(ddir, include_wave3_blocklist_json=False)
    bl.save_json(out_dir / "wave4_blocklist.json")

    db = HarvestStateDB(out_dir / "harvest_state.sqlite")
    writer = Wave4PackWriter(out_dir, db, tracks_per_shard=2, contiguous_energy_bands=True, min_free_disk_bytes=1024)
    dedup = Wave3DedupIndex()

    for idx in range(3):
        pcm = _synth_music_stereo(16.0, rms_dbfs=-12.0 - idx, seed=10 + idx)
        clip, err = process_and_verify_pcm(pcm, contiguous_energy_bands=True)
        assert err is None and clip is not None
        assert dedup.fingerprint_dup_reason(clip.fingerprint) is None
        dedup.add(track_id=f"deezer:{100 + idx}", stem=f"dz_{100 + idx}", artist=f"Clean Artist {idx}", title=f"Track {idx}", fingerprint_hex=clip.fingerprint)
        writer.add_verified(
            {
                "track_id": f"deezer:{100 + idx}",
                "stem": f"dz_{100 + idx}",
                "source": "deezer_preview",
                "source_tier": "deezer_taste_graph_direct",
                "genre_bucket": "electronic",
                "artist_raw": f"Clean Artist {idx}",
                "title_raw": f"Track {idx}",
                "album": "Album",
            },
            clip,
        )
    writer.close()

    # Simulate resume in a fresh writer instance and append 1 more track
    writer2 = Wave4PackWriter(out_dir, db, tracks_per_shard=2, contiguous_energy_bands=True, min_free_disk_bytes=1024)
    pcm4 = _synth_music_stereo(16.0, rms_dbfs=-15.0, seed=99)
    clip4, err4 = process_and_verify_pcm(pcm4, contiguous_energy_bands=True)
    assert err4 is None and clip4 is not None
    writer2.add_verified(
        {
            "track_id": "bandcamp:555",
            "stem": "bc_555",
            "source": "bandcamp_preview",
            "source_tier": "bandcamp_underground",
            "genre_bucket": "bc_ambient",
            "artist_raw": "Ambient Explorer",
            "title_raw": "Glacier Drift",
            "album": "Ice",
        },
        clip4,
    )
    writer2.close()

    # Verify DiskFrontendMmapCache recognizes our `feats_u8` directory directly!
    expected_keys = ["dz_100", "dz_101", "dz_102", "bc_555"]
    cache = DiskFrontendMmapCache(out_dir / "feats_u8")
    assert cache._is_complete_on_disk(expected_keys, expected_contiguous_bands=True) is True
    assert cache._is_complete_on_disk(expected_keys, expected_contiguous_bands=False) is False
    cache.load_meta()
    assert cache.use_u8 is True
    assert cache.scales_dtype == "float32"

    # Full verification + export
    ver = verify_and_export_wave4_pack(out_dir, db, data_dir=ddir, blocklist=bl, spot_check_n=4)
    assert ver["ok"] is True
    assert ver["total_tracks"] == 4
    assert ver["audio_shards_count"] == 3  # shard0(2) + shard1(1 flushed on close) + shard2(1 resumed)
    assert ver["leakage_check"]["zero_artist_overlap"] == 0
    assert ver["leakage_check"]["zero_track_overlap"] == 0
    assert ver["feats_u8_min_cosine"] > 0.9995
    # Duplicate track_id/stem guard: re-adding an existing track_id MUST NOT desync slot_idx or binary sizes
    writer_dup = Wave4PackWriter(out_dir, db, tracks_per_shard=2, contiguous_energy_bands=True, min_free_disk_bytes=1024)
    writer_dup.add_verified(
        {
            "track_id": "deezer:100",
            "stem": "dz_100",
            "source": "deezer_preview",
            "source_tier": "deezer_taste_graph_direct",
            "genre_bucket": "electronic",
            "artist_raw": "Clean Artist 0",
            "title_raw": "Track 0",
            "album": "Album",
        },
        clip4,
    )
    writer_dup.close()
    assert db.packed_count() == 4
    assert db.next_slot_idx() == 4
    assert cache._is_complete_on_disk(expected_keys, expected_contiguous_bands=True) is True

    # Inject blocked tracks (direct + canonical-cluster sibling) and verify prune_blocked_tracks
    # atomically removes ALL of them from .tar, feats_u8, SQLite, frontend_meta.json, AND wave4_manifest.jsonl!
    writer3 = Wave4PackWriter(out_dir, db, tracks_per_shard=4, contiguous_energy_bands=True, min_free_disk_bytes=1024)
    for tid, stem, art, tit, seed in (
        ("deezer:3156725211", "dz_3156725211", "Jubin Nautiyal", "Chaudhary", 77),
        ("deezer:3180008251", "dz_3180008251", "Jubin Nautiyal", "Humnava Mere", 78),
        ("deezer:822134542", "dz_822134542", "Bill Laurance Trio", "Madeleine", 79),
    ):
        pcm_leak = _synth_music_stereo(16.0, rms_dbfs=-13.0, seed=seed)
        clip_leak, err_leak = process_and_verify_pcm(pcm_leak, contiguous_energy_bands=True)
        assert err_leak is None and clip_leak is not None
        writer3.add_verified(
            {
                "track_id": tid,
                "stem": stem,
                "source": "deezer_preview",
                "source_tier": "deezer_taste_graph_direct",
                "genre_bucket": "electronic",
                "artist_raw": art,
                "title_raw": tit,
                "deezer_artist_id": 8419888 if art == "Jubin Nautiyal" else 80095752,
                "album": "Leak",
            },
            clip_leak,
        )
    writer3.close()
    assert db.packed_count() == 7

    prune_rep = prune_blocked_tracks(out_dir, db, data_dir=ddir, blocklist=bl, contiguous_energy_bands=True)
    assert prune_rep["n_before"] == 7
    assert prune_rep["n_pruned"] == 3
    assert prune_rep["n_after"] == 4
    assert prune_rep["manifest_refreshed"] is True
    assert db.packed_count() == 4
    assert cache._is_complete_on_disk(expected_keys, expected_contiguous_bands=True) is True
    # Confirm wave4_manifest.jsonl was refreshed directly by prune_blocked_tracks (before verify!)
    manifest_lines = [
        json.loads(line)
        for line in (out_dir / "wave4_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(manifest_lines) == 4
    assert [m["slot_idx"] for m in manifest_lines] == [0, 1, 2, 3]
    assert [m["stem"] for m in manifest_lines] == expected_keys

    ver_after_prune = verify_and_export_wave4_pack(out_dir, db, data_dir=ddir, blocklist=bl, spot_check_n=4)
    assert ver_after_prune["ok"] is True
    assert ver_after_prune["total_tracks"] == 4
    assert ver_after_prune["leakage_check"]["zero_artist_overlap"] == 0
    assert ver_after_prune["leakage_check"]["zero_track_overlap"] == 0
    assert ver_after_prune["feats_u8_min_cosine"] > 0.9995
    db.close()


# ---------------------------------------------------------------------------
# 5. Real-Data Read-Only (`?mode=ro`) Smoke Probe (AGENTS.md Rule 3)
# ---------------------------------------------------------------------------


def test_real_data_ro_blocklist_smoke_probe() -> None:
    """Smoke probe against real local `data/` (strictly `?mode=ro`) verifies real eval artists are blocked."""
    real_data = Path("/home/q/Development/Projects/music-discovery/data")
    p6_db = real_data / "bench_p6/corpus.sqlite"
    ug1k_db = real_data / "bench_underground_1k/corpus.sqlite"
    lib_db = real_data / "library.db"
    if not (p6_db.is_file() and ug1k_db.is_file() and lib_db.is_file()):
        pytest.skip("Real local data/ DBs not present")

    bl = Wave4Blocklist.build_from_data_dir(real_data, include_wave3_blocklist_json=False)
    assert len(bl.p6_artists) > 3_000
    assert len(bl.ug1k_artists) > 10_000
    assert len(bl.personal_artists) > 500

    # Sample real tracks from each read-only DB and assert strict block + fail-closed gate
    sampled_rows: list[dict[str, str]] = []
    for db_path, sql in (
        (p6_db, "SELECT artist, title FROM catalog_tracks WHERE artist != '' LIMIT 3"),
        (ug1k_db, "SELECT artist, title FROM catalog_tracks WHERE artist != '' LIMIT 3"),
        (lib_db, "SELECT artist, title FROM tracks WHERE artist != '' LIMIT 3"),
    ):
        with sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True) as con:
            for art, tit in con.execute(sql).fetchall():
                assert bl.block_reason(art, tit) is not None, f"Failed to block real eval row: {art!r} - {tit!r}"
                sampled_rows.append({"track_id": "probe", "artist_raw": art, "title_raw": tit})

    with pytest.raises(ZeroLeakageViolationError):
        verify_manifest_zero_overlap(sampled_rows, blocklist=bl, fail_closed=True)
