"""Unit tests for Wave 3 data-prep zero-leakage invariants and audio shard packing."""

from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_wave3_pack.py"


def _load_w3_module():
    spec = importlib.util.spec_from_file_location("prepare_wave3_pack", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prepare_wave3_pack"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_audio_blocklist_matching_and_normalization():
    w3 = _load_w3_module()
    blocked_artists = {"aphex twin", "burial"}
    blocked_at = {"boards of canada|||roygbiv"}

    assert w3.is_audio_blocked("Aphex Twin", "Xtal", blocked_artists, blocked_at) is True
    assert w3.is_audio_blocked("BURIAL", "Archangel", blocked_artists, blocked_at) is True
    assert w3.is_audio_blocked("Boards of Canada", "Roygbiv", blocked_artists, blocked_at) is True
    assert w3.is_audio_blocked("Boards of Canada", "Dayvan Cowboy", blocked_artists, blocked_at) is False
    assert w3.is_audio_blocked("Clean CC Artist", "Open Track", blocked_artists, blocked_at) is False


def test_csr_concat_and_artist_derivation():
    w3 = _load_w3_module()
    b0 = w3._csr_from_rows(
        [
            (np.array([0, 2], dtype=np.int32), np.array([3, 1], dtype=np.int32)),
            (np.array([1, 3], dtype=np.int32), np.array([2, 4], dtype=np.int32)),
        ],
        source_id=0,
    )
    b1 = w3._csr_from_rows(
        [
            (np.array([0, 1, 2], dtype=np.int32), np.array([1, 5, 2], dtype=np.int32)),
        ],
        source_id=1,
    )
    ptr, idx, cnt, src = w3._concat_csr_blocks([b0, b1])
    assert len(ptr) == 4
    assert ptr.tolist() == [0, 2, 4, 7]
    assert idx.tolist() == [0, 2, 1, 3, 0, 1, 2]
    assert cnt.tolist() == [3, 1, 2, 4, 1, 5, 2]
    assert src.tolist() == [0, 0, 1]

    # Track -> artist aggregation: tracks 0,1 -> art 0; tracks 2,3 -> art 1
    track_artist_id = np.array([0, 0, 1, 1], dtype=np.int32)
    a_ptr, a_idx, a_cnt = w3._derive_artist_csr_from_track_csr(ptr, idx, cnt, track_artist_id, min_artists=2)
    assert len(a_ptr) == 4
    assert a_idx.tolist() == [0, 1, 0, 1, 0, 1]
    assert a_cnt.tolist() == [3, 1, 2, 4, 6, 2]


def test_transcode_validate_and_sharded_tar_compat(tmp_path: Path):
    w3 = _load_w3_module()
    from eigenrhythm.encoder_v1.datasets import ShardedTarDistillDataset

    # Create a clean 8-second stereo sine WAV and a corrupt file
    sr = 24000
    t = np.linspace(0.0, 8.0, sr * 8, endpoint=False, dtype=np.float32)
    wav = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    good_wav = tmp_path / "good.wav"
    sf.write(str(good_wav), wav, sr)

    bad_wav = tmp_path / "corrupt.mp3"
    bad_wav.write_bytes(b"not valid audio bytes")

    opus_ok = tmp_path / "fma_000001.opus"
    opus_bad = tmp_path / "fma_000002.opus"

    res_ok = w3._transcode_and_validate_opus(
        (str(good_wav), str(opus_ok), {"track_id": "fma:000001", "stem": "fma_000001"})
    )
    assert res_ok is not None
    assert res_ok["channels"] == 2
    assert res_ok["duration_s"] >= 7.5
    assert opus_ok.exists()

    res_bad = w3._transcode_and_validate_opus(
        (str(bad_wav), str(opus_bad), {"track_id": "fma:000002", "stem": "fma_000002"})
    )
    assert res_bad is None
    assert not opus_bad.exists()

    # Pack into tar shard and verify ShardedTarDistillDataset streams it cleanly
    shard_p = tmp_path / "wave3_audio_000.tar"
    rows = w3._pack_opus_batch_into_tar(shard_p, [res_ok])
    assert len(rows) == 1
    assert not opus_ok.exists()  # cleaned up after atomic tar pack

    ds = ShardedTarDistillDataset([shard_p], random_crop=False)
    items = list(ds)
    assert len(items) == 1
    assert items[0]["track_id"] == "fma_000001"
    assert items[0]["audio"].shape[0] == 2


def test_verify_zero_leakage_catches_injected_overlap(tmp_path: Path):
    w3 = _load_w3_module()

    bl = {
        "schema_version": "wave3_blocklist_v1",
        "counts": {},
        "checksums_sha256": {},
        "p6_corpus_usernames": ["corp_u1"],
        "p6_eval_1k_orig_ids": [10, 20],
        "ug1k_eval_1k_usernames": ["ug_u1"],
        "lb_blocked_usernames": ["corp_u1", "ug_u1"],
        "p6_held_r6_artists": ["held artist"],
        "p6_held_r6_artist_titles": ["held artist|||held song"],
        "ug1k_catalog_artists": ["ug artist"],
        "ug1k_catalog_artist_titles": ["ug artist|||ug song"],
        "audio_blocked_artists": ["held artist", "ug artist"],
        "audio_blocked_artist_titles": ["held artist|||held song", "ug artist|||ug song"],
    }
    bl_p = tmp_path / "wave3_blocklist.json"
    bl_p.write_text(json.dumps(bl), encoding="utf-8")

    # Write clean audio shard + manifest
    sr = 24000
    t = np.linspace(0.0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
    wav = np.stack([0.1 * np.sin(2 * np.pi * 330 * t)] * 2, axis=1)
    src_w = tmp_path / "c.wav"
    sf.write(str(src_w), wav, sr)
    dst_o = tmp_path / "fma_000010.opus"
    rec = w3._transcode_and_validate_opus(
        (str(src_w), str(dst_o), {"track_id": "fma:000010", "stem": "fma_000010", "norm_artist": "clean artist", "norm_title": "clean song"})
    )
    assert rec is not None
    shards_dir = tmp_path / "audio_shards"
    shards_dir.mkdir()
    with tarfile.open(shards_dir / "wave3_audio_000.tar", "w") as tf:
        tf.add(dst_o, arcname="fma_000010.opus")

    man_p = tmp_path / "wave3_audio_manifest.jsonl"
    man_p.write_text(
        json.dumps({"track_id": "fma:000010", "norm_artist": "clean artist", "norm_title": "clean song"}) + "\n",
        encoding="utf-8",
    )
    rep = w3.verify_wave3_zero_leakage(tmp_path, bl_p)
    assert rep["ok"] is True
    assert rep["checks"]["audio_pack"]["blocked_artist_overlap"] == 0

    # Inject a leaked ug1k artist -> verifier MUST fail with AssertionError
    man_p.write_text(
        json.dumps({"track_id": "fma:000011", "norm_artist": "ug artist", "norm_title": "other"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="LEAKAGE"):
        w3.verify_wave3_zero_leakage(tmp_path, bl_p)
