"""Deterministic CPU + adversarial mutant tests for #731 harvest manifest & Colab harvester."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import build_731_harvest_manifest as b731  # noqa: E402
import harvest_731_audio_colab as h731  # noqa: E402
from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist  # noqa: E402
from eigenrhythm.harvest.leakage_gate import ZeroLeakageViolationError  # noqa: E402

MAIN_REPO = Path("/home/q/Development/Projects/music-discovery")


def _make_synthetic_blocklist() -> ZeroLeakageBlocklist:
    bl = ZeroLeakageBlocklist()
    bl.add_blocked_track_meta(
        {
            "artist": "Bill Laurance",
            "title": "Flint",
            "recording_mbid": "11111111-2222-3333-4444-555555555555",
            "artist_mbid": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            "deezer_track_id": "999001",
            "deezer_artist_id": "888001",
        }
    )
    bl.add_blocked_track_meta({"artist": "The Chills", "title": "Pink Frost"})
    bl.add_blocked_track_meta({"artist": "My Bloody Valentine", "title": "Soon"})
    bl.add_blocked_user(mpd_pid=424242, mpd_slice="mpd.slice.0-999.json")
    bl.final_test_artist_ids.add(7777)
    bl.final_test_track_indices.add(12345)
    return bl


def test_mutant_eval_leak_injection_all_vectors_caught() -> None:
    bl = _make_synthetic_blocklist()
    mutants = [
        # 1. Exact recording MBID leak
        {
            "candidate_id": "mut:rec_mbid",
            "artist": "Unrelated Clean Artist",
            "title": "Unrelated Track",
            "recording_mbid": "11111111-2222-3333-4444-555555555555",
        },
        # 2. Exact artist MBID leak
        {
            "candidate_id": "mut:art_mbid",
            "artist": "Alias Name",
            "title": "Other Song",
            "artist_mbid": "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE",
        },
        # 3. Exact normalized artist leak
        {
            "candidate_id": "mut:art_norm",
            "artist": "The Chills",
            "title": "Different Song",
        },
        # 4. Collapsed artist leak (spaces removed)
        {
            "candidate_id": "mut:art_coll",
            "artist": "MyBloodyValentine",
            "title": "Other",
        },
        # 5. Ensemble suffix mutant
        {
            "candidate_id": "mut:ensemble_trio",
            "artist": "Bill Laurance Trio",
            "title": "New Live Cut",
        },
        {
            "candidate_id": "mut:ensemble_orch",
            "artist": "Bill Laurance Orchestra",
            "title": "Symphonic",
        },
        # 6. Bandcamp subdomain URL slug mutant
        {
            "candidate_id": "mut:bc_slug",
            "artist": "Totally Different Label",
            "title": "Track X",
            "item_url": "https://mybloodyvalentine.bandcamp.com/track/track-x",
        },
        # 7. Sealed MPD PID mutant
        {
            "candidate_id": "mut:mpd_pid",
            "artist": "Clean MPD Artist",
            "title": "Clean Track",
            "mpd_pid": 424242,
        },
        # 8. Sealed s2026 final_test artist_id / track_idx mutants
        {
            "candidate_id": "mut:s2026_artist",
            "artist": "Clean FT Artist",
            "title": "Clean Track",
            "catalog_artist_id": 7777,
        },
        {
            "candidate_id": "mut:s2026_track",
            "artist": "Clean FT Track",
            "title": "Clean Track",
            "catalog_idx": 12345,
        },
    ]
    clean = {
        "candidate_id": "clean:001",
        "artist": "Zzyzx Imaginary Folk Project",
        "title": "Quiet Mountain Stream",
        "norm_artist": "zzyzx imaginary folk project",
        "norm_title": "quiet mountain stream",
        "catalog_idx": 999999,
        "catalog_artist_id": 999999,
    }

    kept, drop_reasons = b731.filter_candidates_zero_leakage(mutants + [clean], bl)
    assert [r["candidate_id"] for r in kept] == ["clean:001"], (
        f"mutant leaked through filter gate: {[r['candidate_id'] for r in kept]}"
    )
    assert sum(drop_reasons.values()) == len(mutants)

    # Fail-closed post-build audit MUST raise on any single mutant
    for m in mutants:
        with pytest.raises(ZeroLeakageViolationError):
            b731.audit_manifest_rows([clean, m], bl, raise_on_violation=True)

    # Clean row passes audit with 0 violations
    rep = b731.audit_manifest_rows([clean], bl, raise_on_violation=True)
    assert rep["zero_overlap_verified"] is True
    assert rep["total_violations"] == 0


def test_real_data_ro_blocklist_smoke_check() -> None:
    data_dir = MAIN_REPO / "data"
    lb_dir = MAIN_REPO / "outputs/lb_user_scale"
    p6_db = data_dir / "bench_p6/corpus.sqlite"
    if not p6_db.is_file():
        pytest.skip("local main repo data/ not present")

    bl = ZeroLeakageBlocklist.from_data_dir(
        data_dir,
        lb_dir=lb_dir,
        require_sealed_mpd=True,
        require_s2026_final_test=True,
    )
    # Grab 1 real eval artist/mbid read-only (?mode=ro) and confirm mutant injection fails closed
    con = sqlite3.connect(f"file:{p6_db.resolve()}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT artist, title, recording_mbid FROM catalog_tracks "
            "WHERE length(artist) > 5 AND recording_mbid != '' LIMIT 1"
        ).fetchone()
    finally:
        con.close()
    assert row is not None
    eval_art, eval_title, eval_mbid = row
    mutant = {
        "candidate_id": "real_mut:p6",
        "artist": f"{eval_art} Quartet",
        "title": "Synthetic Unseen Track",
        "recording_mbid": eval_mbid,
    }
    with pytest.raises(ZeroLeakageViolationError):
        b731.audit_manifest_rows([mutant], bl, raise_on_violation=True)

    # Also smoke-check generated manifest (full file audit in aligned catalog artist space!) if built
    man_zst = _REPO_ROOT / "outputs/harvest_731/harvest_731_manifest.jsonl.zst"
    if man_zst.is_file():
        emb_dir = data_dir / "wave4_v231_polish_embeddings"
        w34_man = lb_dir / "stage2_wide_pairs/wave34_train_manifest.json"
        if (emb_dir / "manifest.json").is_file() and w34_man.is_file():
            cat = b731._load_catalog_index_and_manifests(
                data_dir,
                emb_dir,
                MAIN_REPO / "outputs/wave0_multi_source_v2/canonical_mbid_to_catalog_idx.json",
            )
            b731.align_final_test_artist_ids_to_catalog(bl, cat["artist_ids"], wave34_manifest_path=w34_man)
        rows = h731.load_manifest_zst(man_zst)
        assert len(rows) > 100_000
        rep = b731.audit_manifest_rows(rows, bl, raise_on_violation=True)
        assert rep["total_violations"] == 0
        # Verify strictly non-increasing priority_score sort
        scores = [float(r["priority_score"]) for r in rows]
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


def test_ffmpeg_cmd_forbids_truncation_flags(tmp_path: Path) -> None:
    cmd = h731.build_ffmpeg_cmd(tmp_path / "in.mp3", tmp_path / "out.opus")
    assert not (set(cmd) & h731.FORBIDDEN_FFMPEG_TRUNCATION_FLAGS)
    assert all("atrim" not in str(tok).lower() for tok in cmd)
    assert "-c:a" in cmd and "libopus" in cmd
    assert "-ar" in cmd and "24000" in cmd


def test_duration_filter_and_non_30s_crop_preservation(tmp_path: Path) -> None:
    sr = 24000
    t_axis = lambda s: np.linspace(0.0, s, int(sr * s), endpoint=False, dtype=np.float32)  # noqa: E731
    wav = lambda s: np.stack([0.2 * np.sin(2 * np.pi * 440.0 * t_axis(s)), 0.2 * np.sin(2 * np.pi * 554.37 * t_axis(s))], axis=1)  # noqa: E731

    short_20 = tmp_path / "short_20s.wav"
    clip_30 = tmp_path / "clip_30s.wav"
    full_65 = tmp_path / "full_65s.wav"
    sf.write(short_20, wav(20.0), sr)
    sf.write(clip_30, wav(30.0), sr)
    sf.write(full_65, wav(65.0), sr)

    enc_dir = tmp_path / "enc"
    p1, _m1, st1 = h731.verify_and_transcode_audio(short_20, enc_dir, "s20", min_duration_s=45.0)
    assert p1 is None and st1 == "skip_short"

    p2, _m2, st2 = h731.verify_and_transcode_audio(clip_30, enc_dir, "s30", min_duration_s=45.0)
    assert p2 is None and st2 == "skip_short"

    p3, m3, st3 = h731.verify_and_transcode_audio(full_65, enc_dir, "f65", min_duration_s=45.0)
    assert st3 == "ok" and p3 is not None and p3.is_file()
    assert m3["duration_s"] >= 64.0, f"audio unexpectedly truncated: {m3}"
    assert m3["cropped_to_30s"] is False
    # Per RFC 7845, ffprobe reports Opus stream clock rate as 48000 Hz even for 24 kHz input
    assert m3["codec"] == "opus"
    assert m3["samplerate"] in (24000, 48000)
    assert m3["channels"] == 2


class _FakeDrive:
    def __init__(self, *, corrupt_md5: bool = False) -> None:
        self.corrupt_md5 = corrupt_md5
        self.files: dict[str, tuple[str, bytes]] = {}
        self.uploads: list[str] = []
        self._seq = 0

    def upload_file_verified(
        self,
        local_path: Path,
        folder_id: str,
        *,
        remote_name: str | None = None,
        mime_type: str = "application/x-tar",
    ) -> dict[str, Any]:
        raw = local_path.read_bytes()
        local_md5 = hashlib.md5(raw).hexdigest()
        local_sha = hashlib.sha256(raw).hexdigest()
        if self.corrupt_md5:
            raise RuntimeError("FAIL-CLOSED DRIVE MD5 MISMATCH")
        self._seq += 1
        fid = f"fake_id_{self._seq}"
        name = remote_name or local_path.name
        self.files[fid] = (name, raw)
        self.uploads.append(name)
        return {
            "id": fid,
            "name": name,
            "size": len(raw),
            "md5": local_md5,
            "sha256": local_sha,
            "verified": True,
        }

    def list_files(self, folder_id: str, *, suffix: str | None = None) -> list[dict[str, Any]]:
        out = []
        for fid, (name, raw) in self.files.items():
            if suffix is None or name.endswith(suffix):
                out.append({"id": fid, "name": name, "size": len(raw), "md5Checksum": hashlib.md5(raw).hexdigest()})
        return out

    def download_bytes(self, file_id: str) -> bytes:
        return self.files[file_id][1]


def test_shard_packer_md5_delete_and_resume_idempotency(tmp_path: Path) -> None:
    drive = _FakeDrive()
    work_dir = tmp_path / "work"
    packer = h731.ShardPacker(
        work_dir=work_dir,
        drive_client=drive,
        drive_folder_id="folder_1",
        shard_index=0,
        target_shard_bytes=1024 * 1024,
        min_free_disk_gib=0.01,
    )

    audio_a = tmp_path / "a.opus"
    audio_b = tmp_path / "b.opus"
    audio_a.write_bytes(b"OggS" + b"A" * 1024)
    audio_b.write_bytes(b"OggS" + b"B" * 2048)

    meta_a = {
        "duration_s": 182.5,
        "samplerate": 24000,
        "channels": 2,
        "codec": "opus",
        "bytes": audio_a.stat().st_size,
        "md5": hashlib.md5(audio_a.read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(audio_a.read_bytes()).hexdigest(),
        "arcname": "a.opus",
        "cropped_to_30s": False,
    }
    meta_b = {
        **meta_a,
        "duration_s": 241.0,
        "bytes": audio_b.stat().st_size,
        "md5": hashlib.md5(audio_b.read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(audio_b.read_bytes()).hexdigest(),
        "arcname": "b.opus",
    }
    cand_a = {"candidate_id": "fma_full:000002", "source": "fma_full", "source_tier": "fma_full_taste_upgrade"}
    cand_b = {"candidate_id": "jamendo_full:track_0000214", "source": "mtg_jamendo_full", "source_tier": "mtg_jamendo_full_new"}

    assert packer.add_track(audio_a, cand_a, meta_a) is True
    assert packer.add_track(audio_b, cand_b, meta_b) is True
    sidecar = packer.flush_shard()
    assert sidecar is not None
    assert sidecar["n_tracks"] == 2
    assert sorted(sidecar["completed_candidate_ids"]) == ["fma_full:000002", "jamendo_full:track_0000214"]

    # Local tar + sidecar MUST be deleted immediately after verified upload
    assert list(work_dir.glob("*.tar")) == []
    assert list(work_dir.glob("*.tar.json")) == []

    # Verify manifest inside uploaded tar preserves full durations & cropped_to_30s == False
    tar_bytes = drive.download_bytes(sidecar["tar_drive_id"])
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        man = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
        assert man["n_tracks"] == 2
        assert all(t["cropped_to_30s"] is False and t["duration_s"] >= 180.0 for t in man["tracks"])

    # Second fresh packer instance syncing from Drive MUST skip already-completed IDs
    work_dir_2 = tmp_path / "work2"
    packer_2 = h731.ShardPacker(
        work_dir=work_dir_2,
        drive_client=drive,
        drive_folder_id="folder_1",
        shard_index=0,
        target_shard_bytes=1024 * 1024,
        min_free_disk_gib=0.01,
    )
    added = packer_2.sync_resume_from_drive()
    assert added == 2
    assert packer_2.part_idx == 1
    assert packer_2.add_track(audio_a, cand_a, meta_a) is False
    assert packer_2.add_track(audio_b, cand_b, meta_b) is False
    assert packer_2.flush_shard() is None

    # MD5 mismatch MUST fail closed and RETAIN local tar shard
    bad_drive = _FakeDrive(corrupt_md5=True)
    work_dir_bad = tmp_path / "work_bad"
    packer_bad = h731.ShardPacker(
        work_dir=work_dir_bad,
        drive_client=bad_drive,
        drive_folder_id="folder_1",
        shard_index=0,
        target_shard_bytes=1024 * 1024,
        min_free_disk_gib=0.01,
    )
    assert packer_bad.add_track(audio_a, cand_a, meta_a) is True
    with pytest.raises(RuntimeError, match="MD5 MISMATCH"):
        packer_bad.flush_shard()
    retained = list(work_dir_bad.glob("*.tar"))
    assert len(retained) == 1, "local tar must NOT be deleted when Drive MD5 verification fails"


def test_partition_candidates_and_disk_guard_and_no_rclone(tmp_path: Path) -> None:
    cands = [
        {"candidate_id": f"jamendo_full:t_{i}", "source": "mtg_jamendo_full", "jamendo_shard": f"{i % 10:02d}"}
        for i in range(40)
    ] + [
        {"candidate_id": f"fma_full:{i:06d}", "source": "fma_full"}
        for i in range(40)
    ]
    parts = [h731.partition_candidates(cands, shard_index=k, num_shards=4) for k in range(4)]
    all_ids = [c["candidate_id"] for p in parts for c in p]
    assert len(all_ids) == len(cands)
    assert len(set(all_ids)) == len(cands)
    # Same jamendo_shard stays in exact same worker partition
    for k, p in enumerate(parts):
        for c in p:
            if c["source"] == "mtg_jamendo_full":
                assert int(c["jamendo_shard"]) % 4 == k

    # Disk guard triggers False when requested free space exceeds actual disk
    ok, _free_g = h731.check_disk_guard(tmp_path, min_free_gib=1e9)
    assert ok is False

    # Static guardrail: NEVER reference rclone in Colab harvester script
    colab_src = (_REPO_ROOT / "scripts/harvest_731_audio_colab.py").read_text(encoding="utf-8")
    assert "rclone" not in colab_src.lower()
