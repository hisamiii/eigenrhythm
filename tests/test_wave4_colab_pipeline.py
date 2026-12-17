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
from eigenrhythm.encoder_v2.distill import (
    CompiledPostBackwardStep,
    EncoderV2Stage1Loss,
    UnwrappedModelEMA,
    build_v2_adamw,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
)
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


def test_warm_start_stage1_weights_real_checkpoint_ema_cpu_staging_and_trajectory_delta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocker 2 regression: real save_v2_checkpoint -> warm_start_stage1_weights unwraps ema_state['shadow'],
    loads via CPU staging, preserves backbone, resets heads, re-zeros disabled trajectory_delta, and fails closed."""
    m_cfg = EncoderV2BaseConfig(
        d_model=64,
        n_layers=2,
        n_early_layers=1,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        use_trajectory_delta=False,
    )
    m_src = EncoderV2Base(m_cfg)
    with torch.no_grad():
        for p in m_src.parameters():
            p.fill_(0.1111)
    m_src.disable_trajectory_delta()

    ema_src = UnwrappedModelEMA(m_src, decay=0.99, skip_prefixes=("cf_branch.",))
    with torch.no_grad():
        for k, v in ema_src.shadow.items():
            if v.is_floating_point():
                v.fill_(0.2222)
    ema_src.num_updates = 42

    ckpt_p = save_v2_checkpoint(
        tmp_path / "src_stage1.pt",
        model=m_src,
        ema=ema_src,
        step=42,
        stage="stage1",
    )

    m_dst = EncoderV2Base(m_cfg)
    seen_map_locations: list[object] = []
    real_torch_load = torch.load

    def _spy_torch_load(*args, **kwargs):
        seen_map_locations.append(kwargs.get("map_location"))
        return real_torch_load(*args, **kwargs)

    monkeypatch.setattr(trw.torch, "load", _spy_torch_load)
    ws_info = trw.warm_start_stage1_weights(m_dst, ckpt_p, reset_heads=True)
    monkeypatch.undo()

    assert seen_map_locations == ["cpu"]
    assert ws_info["used_ema_shadow"] is True
    assert ws_info["n_loaded"] == ws_info["n_expected"] and ws_info["n_loaded"] > 0
    assert ws_info["n_missing"] == 0
    assert ws_info["n_reset_mods"] > 0
    assert ws_info["trajectory_delta_disabled"] is True

    # Backbone received EMA shadow weights (0.2222), not raw model_state (0.1111) and not random init
    assert torch.allclose(
        m_dst.layers[0].ln_attn.weight,
        torch.full_like(m_dst.layers[0].ln_attn.weight, 0.2222),
    )
    # Teacher heads were reset away from constant 0.2222
    assert not torch.allclose(
        m_dst.mulan_head[1].weight,
        torch.full_like(m_dst.mulan_head[1].weight, 0.2222),
    )
    # Disabled trajectory_delta MUST be re-zeroed after head reset
    assert m_dst.cfg.use_trajectory_delta is False
    assert m_dst.is_trajectory_delta_untrained() is True
    out_lin = m_dst.trajectory_delta[-1]
    assert float(out_lin.weight.detach().abs().max().item()) == 0.0
    if out_lin.bias is not None:
        assert float(out_lin.bias.detach().abs().max().item()) == 0.0

    # `_orig_mod.` prefixed checkpoint keys also unwrap cleanly
    prefixed_blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    prefixed_blob["model_state"] = {f"_orig_mod.{k}": v for k, v in prefixed_blob["model_state"].items()}
    prefixed_blob["ema_state"]["shadow"] = {
        f"_orig_mod.{k}": v for k, v in prefixed_blob["ema_state"]["shadow"].items()
    }
    pref_p = tmp_path / "prefixed.pt"
    torch.save(prefixed_blob, pref_p)
    m_pref = EncoderV2Base(m_cfg)
    pref_info = trw.warm_start_stage1_weights(m_pref, pref_p, reset_heads=True)
    assert pref_info["n_loaded"] == pref_info["n_expected"]
    assert torch.allclose(
        m_pref.layers[0].ln_attn.weight,
        torch.full_like(m_pref.layers[0].ln_attn.weight, 0.2222),
    )

    # Adversarial mutants: empty/wrapper-only ema_state, missing backbone keys, and NaN weights MUST fail closed
    empty_p = tmp_path / "empty.pt"
    torch.save({"ema_state": {"decay": 0.999, "num_updates": 5, "shadow": {}}}, empty_p)
    with pytest.raises(RuntimeError, match="missing tensor weights"):
        trw.warm_start_stage1_weights(EncoderV2Base(m_cfg), empty_p, reset_heads=True)

    missing_bb_blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    for d in (missing_bb_blob["model_state"], missing_bb_blob["ema_state"]["shadow"]):
        for k in [k for k in list(d.keys()) if k.startswith("layers.0.")]:
            del d[k]
    missing_bb_p = tmp_path / "missing_bb.pt"
    torch.save(missing_bb_blob, missing_bb_p)
    with pytest.raises(RuntimeError, match="failed to load backbone weights"):
        trw.warm_start_stage1_weights(EncoderV2Base(m_cfg), missing_bb_p, reset_heads=True)

    nan_blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    nan_blob["ema_state"]["shadow"]["layers.0.ln_attn.weight"] = torch.full_like(
        nan_blob["ema_state"]["shadow"]["layers.0.ln_attn.weight"], float("nan")
    )
    nan_p = tmp_path / "nan_bb.pt"
    torch.save(nan_blob, nan_p)
    with pytest.raises(RuntimeError, match="non-finite"):
        trw.warm_start_stage1_weights(EncoderV2Base(m_cfg), nan_p, reset_heads=True)


def test_compiled_post_bwd_step_preflight_restore_rebinds_live_ema_and_opt_state(tmp_path: Path) -> None:
    """Blocker 1 regression: after preflight steps + checkpoint/EMA restore, CompiledPostBackwardStep
    fails closed if not reset, and after ema.to(device) + reset() updates live ema.shadow, live opt.state,
    and exact post-restore step_t / ema.num_updates."""
    torch.manual_seed(1234)
    m_cfg = EncoderV2BaseConfig(
        d_model=64,
        n_layers=2,
        n_early_layers=1,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        use_trajectory_delta=False,
    )
    model = EncoderV2Base(m_cfg)
    crit = EncoderV2Stage1Loss()
    opt = build_v2_adamw(model, crit, lr=1e-3, stage="stage1", exclude_cf_in_stage1=True)
    ema = UnwrappedModelEMA(model, decay=0.95, skip_prefixes=("cf_branch.",))
    post_bwd = CompiledPostBackwardStep(
        opt,
        model,
        ema=ema,
        grad_clip=1.0,
        skip_ema_prefixes=("cf_branch.",),
        compile_backend=None,
    )

    def _make_batch(seed: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        g = torch.Generator().manual_seed(seed)
        b_sz = 2
        feats = torch.randn((b_sz, 240, 32), generator=g)
        aux = torch.randn((b_sz, 32, 4), generator=g)
        valid = torch.ones((b_sz,), dtype=torch.bool)
        targets = {
            "mulan": torch.randn((b_sz, m_cfg.mulan_dim), generator=g),
            "valid_mulan": valid,
            "clap2": torch.randn((b_sz, m_cfg.clap2_dim), generator=g),
            "clap2_mid": torch.randn((b_sz, m_cfg.teacher_clap2_mid_dim), generator=g),
            "valid_clap2": valid,
            "mert_whitened": torch.randn((b_sz, m_cfg.mert_dim), generator=g),
            "mert_ep_alf": torch.randn((b_sz, m_cfg.teacher_mert_dim), generator=g),
            "mert_groups": torch.randn((b_sz, m_cfg.teacher_mert_groups, m_cfg.teacher_mert_dim), generator=g),
            "valid_mert": valid,
            "omar_mix": torch.randn((b_sz, m_cfg.temporal_k, m_cfg.teacher_n_groups, m_cfg.teacher_omar_dim), generator=g),
            "valid_omar_mix": valid,
            "omar_stems": torch.randn((b_sz, 4, m_cfg.temporal_k, m_cfg.teacher_n_groups, m_cfg.teacher_omar_dim), generator=g),
            "valid_omar_stems": valid,
            "stem_active": torch.rand((b_sz, m_cfg.temporal_k, 4), generator=g),
            "dynamics": torch.randn((b_sz, m_cfg.dynamics_dim), generator=g),
            "valid_dynamics": valid,
            "trajectory": torch.rand((b_sz, m_cfg.trajectory_dim), generator=g),
        }
        return feats, aux, targets

    # Snapshot pristine pre-preflight state (exact pattern used in w3_train_worker.py)
    init_ckpt = save_v2_checkpoint(
        tmp_path / "init_pre_pf.pt",
        model=model,
        optimizer=opt,
        criterion=crit,
        ema=ema,
        step=0,
        stage="stage1",
    )
    pre_pf_ema_state = {
        "decay": ema.decay,
        "num_updates": ema.num_updates,
        "shadow": {k: v.detach().cpu().clone() for k, v in ema.shadow.items()},
    }

    # Simulate 3 preflight steps using CompiledPostBackwardStep
    for s in range(3):
        f_b, a_b, t_b = _make_batch(100 + s)
        stage1_v2_train_step(
            model,
            crit,
            opt,
            targets=t_b,
            feats=f_b,
            aux_stats=a_b,
            ema=ema,
            grad_clip=1.0,
            return_metrics=False,
            post_bwd_step=post_bwd,
        )
    assert post_bwd._initialized is True
    assert all(float(sp["step_t"].item()) == 3.0 for sp in post_bwd._group_specs)
    assert post_bwd._ema_step_t is not None and float(post_bwd._ema_step_t.item()) == 3.0

    # Restore pristine initial snapshot (replaces opt.state and ema.shadow with fresh tensors!)
    load_v2_checkpoint(
        init_ckpt,
        model=model,
        optimizer=opt,
        criterion=crit,
        restore_rng=True,
        map_location="cpu",
    )
    ema.load_state_dict(pre_pf_ema_state)
    assert ema.to(torch.device("cpu")) is ema

    # Adversarial mutant: calling step() or sync_optimizer_state_steps() WITHOUT reset() MUST fail closed!
    with pytest.raises(RuntimeError, match="orphaned"):
        post_bwd.sync_optimizer_state_steps()
    f_m, a_m, t_m = _make_batch(999)
    with pytest.raises(RuntimeError, match="orphaned"):
        stage1_v2_train_step(
            model,
            crit,
            opt,
            targets=t_m,
            feats=f_m,
            aux_stats=a_m,
            ema=ema,
            grad_clip=1.0,
            return_metrics=False,
            post_bwd_step=post_bwd,
        )
    opt.zero_grad(set_to_none=True)

    # Real fix: reset() clears cached refs/steps so next real step rebinds to live opt.state & ema.shadow
    post_bwd.reset()
    assert post_bwd._initialized is False
    ema_before = {k: v.detach().clone() for k, v in ema.shadow.items()}

    n_real_steps = 2
    for s in range(n_real_steps):
        f_b, a_b, t_b = _make_batch(200 + s)
        stage1_v2_train_step(
            model,
            crit,
            opt,
            targets=t_b,
            feats=f_b,
            aux_stats=a_b,
            ema=ema,
            grad_clip=1.0,
            return_metrics=False,
            post_bwd_step=post_bwd,
        )

    assert post_bwd._initialized is True
    # 1. Live ema.shadow tensors are bound identically and actually updated (delta > 0)
    assert len(post_bwd._ema_names) > 0
    max_ema_delta = 0.0
    for name, dst in zip(post_bwd._ema_names, post_bwd._ema_dsts, strict=True):
        assert ema.shadow[name] is dst, f"EMA shadow tensor for {name} is orphaned!"
        d = float((ema.shadow[name].detach() - ema_before[name]).abs().max().item())
        if d > max_ema_delta:
            max_ema_delta = d
    assert max_ema_delta > 0.0

    # 2. Live opt.state tensors match exact refs in post_bwd._group_specs and have non-zero state
    max_exp_avg = 0.0
    for sp in post_bwd._group_specs:
        assert float(sp["step_t"].item()) == float(n_real_steps)
        for p, ea, eas in zip(sp["params"], sp["exp_avgs"], sp["exp_avg_sqs"], strict=True):
            st = opt.state[p]
            assert st["exp_avg"] is ea
            assert st["exp_avg_sq"] is eas
            max_exp_avg = max(max_exp_avg, float(ea.detach().abs().max().item()))
    assert max_exp_avg > 0.0

    # 3. step_t / ema.num_updates match exact post-restore step count (2, NOT 3+2=5)
    assert post_bwd._ema_step_t is not None
    assert float(post_bwd._ema_step_t.item()) == float(n_real_steps)
    post_bwd.sync_optimizer_state_steps()
    assert ema.num_updates == n_real_steps
    for sp in post_bwd._group_specs:
        for p in sp["params"]:
            assert float(opt.state[p]["step"].item()) == float(n_real_steps)


def test_single_pack_wave4_teacher_out_prefix_default_and_fail_closed_guard(tmp_path: Path) -> None:
    """Blocker 3 regression: single-pack extraction defaults to wave4_v2_teachers and fails closed on wave3_v2_teachers."""
    # Defaults: Wave-3 multi-pack keeps wave3_v2_teachers; single-pack defaults to wave4_v2_teachers
    assert tw.ExtractionConfig().hf_out_prefix == "wave3_v2_teachers"
    assert tw.ExtractionConfig(single_manifest_jsonl="wave4_expansion/wave4_manifest.jsonl").hf_out_prefix == "wave4_v2_teachers"
    assert tw.parse_args([]).hf_out_prefix == "wave3_v2_teachers"
    assert tw.parse_args(["--manifest-jsonl", "wave4_expansion/wave4_manifest.jsonl"]).hf_out_prefix == "wave4_v2_teachers"

    assert ext_colab.TeacherColabConfig().hf_out_prefix == "wave3_v2_teachers"
    w4_colab = ext_colab.TeacherColabConfig(manifest_jsonl="wave4_expansion/wave4_manifest.jsonl")
    assert w4_colab.hf_out_prefix == "wave4_v2_teachers"
    script = ext_colab._build_remote_launch_script(w4_colab)
    assert '--hf-out-prefix "wave4_v2_teachers"' in script
    assert ext_colab.parse_args([]).hf_out_prefix == "wave3_v2_teachers"
    assert ext_colab.parse_args(["--manifest-jsonl", "wave4_expansion/wave4_manifest.jsonl"]).hf_out_prefix == "wave4_v2_teachers"

    # Custom non-Wave-3 prefix is allowed
    custom_cfg = tw.ExtractionConfig(
        single_manifest_jsonl="wave4_expansion/wave4_manifest.jsonl",
        hf_out_prefix="wave4_custom_teachers",
    )
    assert custom_cfg.hf_out_prefix == "wave4_custom_teachers"

    # Fail-closed rejection across exact match, subpaths, slashes, and case variants
    for bad_prefix in (
        "wave3_v2_teachers",
        "wave3_v2_teachers/",
        "/wave3_v2_teachers",
        "wave3_v2_teachers/sub",
        "WAVE3_V2_TEACHERS/shards",
    ):
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            tw.ExtractionConfig(single_manifest_jsonl="w4.jsonl", hf_out_prefix=bad_prefix)
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            tw.parse_args(["--manifest-jsonl", "w4.jsonl", "--hf-out-prefix", bad_prefix])
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            ext_colab.TeacherColabConfig(manifest_jsonl="w4.jsonl", hf_out_prefix=bad_prefix)
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            ext_colab.parse_args(["--manifest-jsonl", "w4.jsonl", "--hf-out-prefix", bad_prefix])

        # Post-init mutation MUST also fail closed in run_teacher_extraction & _build_remote_launch_script / run_extract_colab
        mut_ecfg = tw.ExtractionConfig(
            single_manifest_jsonl="w4.jsonl",
            work_dir=str(tmp_path / "w"),
            auto_download_metadata=False,
            upload_to_hf=False,
        )
        mut_ecfg.hf_out_prefix = bad_prefix
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            tw.run_teacher_extraction(mut_ecfg, dry_run=True)

        mut_ccfg = ext_colab.TeacherColabConfig(manifest_jsonl="w4.jsonl")
        mut_ccfg.hf_out_prefix = bad_prefix
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            ext_colab._build_remote_launch_script(mut_ccfg)
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            ext_colab.run_extract_colab(mut_ccfg, dry_run=True)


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
