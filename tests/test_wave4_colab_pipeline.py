"""Adversarial mutant & unit tests for Wave-4 teacher extraction, Wave-3+4 union,
warm-start head reset / ZCA refit, and v2.3 Colab orchestration (#598).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import scripts.extract_w3_teachers_colab as ext_colab
import scripts.train_encoder_v2_colab as train_colab
import scripts.w3_teacher_worker as tw
import scripts.w3_train_worker as trw
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.harvest.leakage_gate import ZeroLeakageViolationError, assert_zero_eval_overlap


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _write_blocklist(path: Path, *, artists: list[str] | None = None, pairs: list[str] | None = None) -> Path:
    doc = {
        "blocked_artists": artists or [],
        "blocked_artist_titles": pairs or [],
        "artist_mbids": [],
        "recording_mbids": [],
        "deezer_artist_ids": [],
        "itunes_artist_ids": [],
        "deezer_track_ids": [],
        "itunes_track_ids": [],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_single_pack_manifest_and_fail_closed_leakage_mutant(tmp_path: Path) -> None:
    man = _write_jsonl(
        tmp_path / "w4.jsonl",
        [
            {"track_id": "dz:1", "stem": "dz_1", "shard": "w4_0000.tar", "arcname": "dz_1.opus", "norm_artist": "clean band", "norm_title": "song one"},
            {"track_id": "dz:1", "stem": "dz_1", "shard": "w4_0000.tar", "arcname": "dz_1.opus", "norm_artist": "clean band", "norm_title": "song one"},
            {"track_id": "dz:2", "stem": "dz_2", "shard": "w4_0000.tar", "arcname": "dz_2.opus", "norm_artist": "Eval Artist", "norm_title": "leaked song"},
        ],
    )
    bl = _write_blocklist(tmp_path / "bl.json", artists=["eval artist"])

    rows, summary = tw.build_single_pack_manifest(
        man,
        pack_name="wave4_expansion",
        hf_audio_prefix="wave4_expansion/audio_shards",
        filter_blocklist_paths=[bl],
        strict_collapsed=True,
    )
    assert summary["n_raw"] == 3
    assert summary["n_kept"] == 1
    assert summary["n_dups_skipped"] == 1
    assert summary["n_blocklist_filtered"] == 1
    assert rows[0]["hf_shard_path"] == "wave4_expansion/audio_shards/w4_0000.tar"
    rep = assert_zero_eval_overlap(rows, [bl], strict_collapsed=True)
    assert rep["passed"] is True and rep["n_overlaps"] == 0

    # Adversarial mutant: unfiltered leaked artist MUST fail closed
    unfiltered_rows, _ = tw.build_single_pack_manifest(man, filter_blocklist_paths=None)
    with pytest.raises(ZeroLeakageViolationError):
        assert_zero_eval_overlap(unfiltered_rows, [bl], strict_collapsed=True)


def test_wave34_combined_union_dedups_artist_title_and_scrubs_hardened_blocklist(tmp_path: Path) -> None:
    w3_pack = _write_jsonl(
        tmp_path / "w3_pack.jsonl",
        [
            {"track_id": "fma:1", "stem": "fma_1", "shard": "w3_000.tar", "arcname": "fma_1.opus", "norm_artist": "alpha", "norm_title": "track a"},
            {"track_id": "fma:2", "stem": "fma_2", "shard": "w3_000.tar", "arcname": "fma_2.opus", "norm_artist": "new eval hit", "norm_title": "should drop"},
        ],
    )
    mask = tmp_path / "mask.json"
    mask.write_text(json.dumps({"keep_stems": ["fma_1", "fma_2"]}), encoding="utf-8")
    vb = _write_jsonl(
        tmp_path / "vb.jsonl",
        [
            {"track_id": "vb:1", "stem": "vb_1", "shard": "vb_000.tar", "arcname": "vb_1.opus", "norm_artist": "shared artist", "norm_title": "same title"},
        ],
    )
    w4 = _write_jsonl(
        tmp_path / "w4.jsonl",
        [
            # Exact (norm_artist, norm_title) overlap with vocal_boost -> MUST be deduplicated
            {"track_id": "dz:99", "stem": "dz_99", "shard": "w4_0000.tar", "arcname": "dz_99.opus", "norm_artist": "shared artist", "norm_title": "same title"},
            {"track_id": "dz:100", "stem": "dz_100", "shard": "w4_0000.tar", "arcname": "dz_100.opus", "norm_artist": "fresh w4 artist", "norm_title": "fresh song"},
        ],
    )
    bl_w3 = _write_blocklist(tmp_path / "bl_w3.json", artists=[])
    bl_w4 = _write_blocklist(tmp_path / "bl_w4.json", artists=["new eval hit"])

    rows, summary = tw.build_wave3_union_manifest(
        w3_pack,
        mask,
        vb,
        filter_blocklist_paths=[bl_w3, bl_w4],
        strict_collapsed=True,
        extra_pack_manifests=[("wave4_expansion", w4, "wave4_expansion/audio_shards")],
    )
    stems = [r["stem"] for r in rows]
    assert set(stems) == {"fma_1", "vb_1", "dz_100"}
    assert "fma_2" not in stems
    assert "dz_99" not in stems
    assert summary["n_artist_title_dups_skipped"] == 1
    assert summary["n_blocklist_filtered"] == 1
    assert summary["n_extra_packs_kept"] == 1
    assert assert_zero_eval_overlap(rows, [bl_w3, bl_w4], strict_collapsed=True)["passed"] is True


def test_one_batch_gate_fails_closed_on_nan_mutant(tmp_path: Path) -> None:
    man = _write_jsonl(
        tmp_path / "w4.jsonl",
        [
            {"track_id": "dz:1", "stem": "dz_1", "shard": "w4_0000.tar", "arcname": "dz_1.opus", "norm_artist": "clean", "norm_title": "ok"},
        ],
    )
    bl = _write_blocklist(tmp_path / "bl.json", artists=["other"])

    class _NanExtractor:
        batch_size = 1

        def extract_batch(self, pcms):
            n = len(pcms)
            arr = np.zeros((n, 512), dtype=np.float32)
            arr[0, 0] = np.nan
            return {
                "mulan": arr,
                "clap2_mid": np.zeros((n, 1024), dtype=np.float32),
                "mert_ep_alf": np.zeros((n, 1024), dtype=np.float32),
                "mert_groups": np.zeros((n, 3, 1024), dtype=np.float32),
                "omar_mix_k": np.zeros((n, 6, 1024), dtype=np.float32),
                "omar_mix_g": np.zeros((n, 3, 1024), dtype=np.float32),
                "omar_stems": np.zeros((n, 4, 1024), dtype=np.float32),
                "dynamics": np.zeros((n, 16), dtype=np.float32),
                "stem_active": np.zeros((n, 6, 4), dtype=np.float32),
            }

    t = np.linspace(0.0, 15.0, 15 * 24_000, endpoint=False, dtype=np.float32)
    wave = np.stack([0.2 * np.sin(2 * np.pi * 440.0 * t), 0.2 * np.sin(2 * np.pi * 554.0 * t)], axis=-1)

    cfg = tw.ExtractionConfig(
        single_manifest_jsonl=str(man),
        blocklist_paths=(str(bl),),
        work_dir=str(tmp_path / "work"),
        auto_download_metadata=False,
        upload_to_hf=False,
        evict_downloaded_tars=False,
        one_batch_gate=True,
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="ONE_BATCH_GATE FAILED"):
        tw.run_teacher_extraction(
            cfg,
            extractor=_NanExtractor(),
            audio_resolver=lambda _row: (wave, 24_000),
        )


def test_teacher_shard_index_multi_dir_dedup(tmp_path: Path) -> None:
    d1 = tmp_path / "w3"
    d2 = tmp_path / "w4"
    d1.mkdir()
    d2.mkdir()

    def _save_dummy(d: Path, stems: list[str], tids: list[str]) -> None:
        n = len(stems)
        emb = {
            "mulan": np.ones((n, 512), dtype=np.float32),
            "clap2_mid": np.ones((n, 1024), dtype=np.float32),
            "mert_ep_alf": np.ones((n, 1024), dtype=np.float32),
            "mert_groups": np.ones((n, 3, 1024), dtype=np.float32),
            "omar_mix_k": np.ones((n, 6, 1024), dtype=np.float32),
            "omar_mix_g": np.ones((n, 3, 1024), dtype=np.float32),
            "omar_stems": np.ones((n, 4, 1024), dtype=np.float32),
            "dynamics": np.ones((n, 16), dtype=np.float32),
            "stem_active": np.ones((n, 6, 4), dtype=np.float32),
        }
        masks = tw.compute_teacher_quality_masks(emb, dsp_ok=np.ones(n, dtype=bool))
        tw.save_teacher_shard(d, 0, track_ids=tids, stems=stems, packs=["p"] * n, embeddings=emb, masks=masks)

    _save_dummy(d1, ["s1", "s2"], ["t1", "t2"])
    _save_dummy(d2, ["s2", "s3"], ["t2", "t3"])

    idx = trw.Wave3TeacherShardIndex([d1, d2])
    assert idx.stems == ["s1", "s2", "s3"]
    assert idx.n_duplicate_stems_skipped == 1


def test_v23_colab_namespace_isolation_and_cli_forwarding() -> None:
    for bad in ("wave3_v2_checkpoints", "wave3_v22_checkpoints", "wave3_v22_clean_checkpoints"):
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            train_colab._validate_hf_ckpt_prefix("v2.3", bad)
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            trw.validate_hf_ckpt_prefix("v2.3", bad)

    cfg = train_colab.TrainColabConfig.v23_defaults(
        hf_ckpt_prefix="wave4_v23_clean_checkpoints",
        preflight_only=True,
    )
    script = train_colab._build_remote_train_script(cfg)
    assert '--version "v2.3"' in script
    assert '--arch-preset "v2.3-w4-wide"' in script
    assert "--include-wave4" in script
    assert "--preflight-only" in script
    assert '--hf-ckpt-prefix "wave4_v23_clean_checkpoints"' in script

    tcfg = ext_colab.TeacherColabConfig(
        manifest_jsonl="wave4_expansion/wave4_manifest.jsonl",
        hf_out_prefix="wave4_v2_teachers",
        blocklist_paths=("wave4_expansion/wave4_blocklist.json",),
        one_batch_gate=True,
    )
    t_script = ext_colab._build_remote_launch_script(tcfg)
    assert "--manifest-jsonl wave4_expansion/wave4_manifest.jsonl" in t_script
    assert "--one-batch-gate" in t_script


def test_warm_start_reset_heads_preserves_backbone_and_resets_teacher_heads() -> None:
    m_cfg = EncoderV2BaseConfig(d_model=64, n_layers=2, n_early_layers=1, n_heads=4, n_kv_heads=2, ffn_dim=128)
    m_src = EncoderV2Base(m_cfg)
    with torch.no_grad():
        for p in m_src.parameters():
            p.fill_(0.1234)
    m_dst = EncoderV2Base(m_cfg)
    m_dst.load_state_dict(m_src.state_dict(), strict=True)

    for h_name in ("teacher_proj", "mulan_head", "clap2_head", "mert_head", "dynamics_head"):
        sub = getattr(m_dst, h_name, None)
        if sub is not None:
            for mod in sub.modules():
                if hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()

    # Backbone preserved exactly
    assert torch.allclose(m_dst.layers[0].ln_attn.weight, torch.full_like(m_dst.layers[0].ln_attn.weight, 0.1234))
    # Teacher head reset away from constant 0.1234
    assert not torch.allclose(m_dst.mulan_head[1].weight, torch.full_like(m_dst.mulan_head[1].weight, 0.1234))


def test_real_data_wave4_manifest_readonly_smoke() -> None:
    """Real-data read-only smoke probe against a tiny slice of local wave4_expansion."""
    man = Path("/home/q/Development/Projects/music-discovery/data/wave4_expansion/wave4_manifest.jsonl")
    bl = Path("/home/q/Development/Projects/music-discovery/data/wave4_expansion/wave4_blocklist.json")
    if not (man.is_file() and bl.is_file()):
        pytest.skip("local data/wave4_expansion not present")
    sample = []
    with man.open("r", encoding="utf-8") as fh:
        for _, ln in zip(range(32), fh):
            sample.append(json.loads(ln))
    assert len(sample) == 32
    assert all("shard" in r and "arcname" in r and "stem" in r for r in sample)
    rep = assert_zero_eval_overlap(sample, [bl], strict_collapsed=True)
    assert rep["passed"] is True and rep["n_overlaps"] == 0
