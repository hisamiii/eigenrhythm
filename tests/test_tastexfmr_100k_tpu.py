"""CPU-only verification & adversarial mutant tests for `#610` / `#581` 100k+ TasteXfmr & TorchTPU."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eigenrhythm.encoder_v2.distill import save_v2_checkpoint
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.taste_xfmr.data_packer import (
    CatalogManifestIndex,
    InteractionEvent,
    PackerConfig,
    UserSequenceRecord,
    ZeroLeakageBlocklist,
    ZeroLeakagePackError,
    inventory_local_user_datasets,
    iter_lfm2b_tsv,
    iter_listenbrainz_jsonl,
    iter_spotify_mpd_slices,
    pack_user_sequences,
)
from eigenrhythm.taste_xfmr.dpo import (
    TasteDPOForwardLossModule,
    TasteXfmrDPOConfig,
    TasteXfmrDPOLoss,
    mine_dpo_preference_indices,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.train import (
    CatalogAudioStore,
    TasteForwardLossModule,
    TasteLossConfig,
    TasteXfmrLoss,
    compute_null_safe_ranking_metrics,
    maybe_compile_taste_module,
)


def _load_script_module(rel_path: str, mod_name: str):
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_frontend_u8_cache(
    cache_dir: Path,
    keys: list[str],
    *,
    n_channels: int = 240,
    n_frames: int = 144,
    aux_dim: int = 4,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    """Write a DiskFrontendMmapCache (`uint8_per_channel` + `float32` scales) and return dequantized `(feats, aux)`."""
    rng = np.random.default_rng(seed)
    cache_dir.mkdir(parents=True, exist_ok=True)
    n = len(keys)
    raw_feats = rng.normal(loc=0.0, scale=1.5, size=(n, n_channels, n_frames)).astype(np.float32)
    lo = raw_feats.min(axis=-1, keepdims=True)
    hi = raw_feats.max(axis=-1, keepdims=True)
    span = hi - lo
    scale = np.where(span > 0.0, np.maximum(span, 1e-6) / 255.0, 0.0).astype(np.float32)
    q_u8 = np.where(
        span > 0.0,
        np.clip(np.rint((raw_feats - lo) / np.maximum(scale, 1e-12)), 0, 255),
        0,
    ).astype(np.uint8)
    lo_sc = np.concatenate([lo.astype(np.float32), scale.astype(np.float32)], axis=-1)  # (N, C, 2)
    aux_f16 = rng.normal(loc=-12.0, scale=2.0, size=(n, n_frames, aux_dim)).astype(np.float16)

    q_u8.tofile(cache_dir / "frontend_feats_u8.bin")
    lo_sc.tofile(cache_dir / "frontend_scales_f32.bin")
    aux_f16.tofile(cache_dir / "frontend_aux_fp16.bin")
    meta = {
        "n_tracks": n,
        "n_requested": n,
        "n_written": n,
        "n_missing": 0,
        "n_channels": n_channels,
        "n_frames": n_frames,
        "aux_dim": aux_dim,
        "n_samples": n_frames * 250,
        "target_sr": 24000,
        "contiguous_energy_bands": True,
        "dtype": "uint8_per_channel",
        "scales_dtype": "float32",
        "keys": keys,
        "present_keys": keys,
    }
    (cache_dir / "frontend_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    deq_feats = q_u8.astype(np.float32) * lo_sc[..., 1:2] + lo_sc[..., 0:1]
    return deq_feats, aux_f16.astype(np.float32)


def _tiny_v23_w4_wide_model(*, use_trajectory_delta: bool = True) -> EncoderV2Base:
    """Small CPU-fast EncoderV2Base preserving v2.3-w4-wide stem/heads/CF-side-adapter contracts."""
    cfg = EncoderV2BaseConfig(
        tier="base",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        arch_version="v2.3-w4-wide",
        d_model=64,
        n_early_layers=0,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        dropout=0.0,
        readout_heads=4,
        use_qk_norm=True,
        use_subln=True,
        drop_ratio=0.0,
        mxu_align_tokens=0,
        attn_impl="diff_fused_math",
        fused_layer_weighting=True,
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        contiguous_energy_bands=True,
        with_acoustic_mrl_head=True,
        acoustic_mrl_dim=256,
        cf_side_adapter=True,
        cf_side_adapter_layers=2,
        cf_side_adapter_dim=32,
        cf_side_adapter_ffn_dim=64,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=2,
        cf_per_group_norm=True,
        isolate_dynamics_trunk=True,
        use_trajectory_delta=use_trajectory_delta,
        with_teacher_heads=False,
    )
    return EncoderV2Base(cfg)


# ---------------------------------------------------------------------------
# (a) 100k+ Catalog Sequence Packing & Strict P6 + UG1K Zero-Leakage Tests
# ---------------------------------------------------------------------------


def test_catalog_manifest_index_matching_and_strict_p6_ug1k_blocklist(tmp_path: Path):
    """Multi-source 100k+ catalog matching enforces BOTH p6 held_r6 and ug1k zero-leakage blocklists."""
    # Order manifest (like extract_v2_catalog_embeddings.py output) + JSONL track metadata
    order_keys = [f"dz_{i}" for i in range(12)]
    order_manifest = tmp_path / "emb_manifest.json"
    order_manifest.write_text(json.dumps({"track_ids": order_keys}), encoding="utf-8")

    meta_rows = []
    for i in range(12):
        if i == 10:
            art, tit, rmb = "Held R6 Unseen Artist", "Secret R6 Track", "mbid-r6-secret"
        elif i == 11:
            art, tit, rmb = "UG1K Eval Band", "Underground Eval Song", "mbid-ug1k-secret"
        else:
            art, tit, rmb = f"Clean Artist {i}", f"Clean Song {i}", f"mbid-clean-{i}"
        meta_rows.append({
            "track_id": f"deezer:{i}",
            "stem": f"dz_{i}",
            "artist_raw": art,
            "title_raw": tit,
            "recording_mbid": rmb,
        })
    meta_jsonl = tmp_path / "catalog_meta.jsonl"
    meta_jsonl.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")

    cidx = CatalogManifestIndex.from_manifests(
        [meta_jsonl],
        order_manifest=order_manifest,
        catalog_name="wave34_100k",
    )
    assert cidx.n_tracks == 12
    assert cidx.resolve(track_id="dz_3") == 3
    assert cidx.resolve(rec_mbid="MBID-CLEAN-4") == 4
    assert cidx.resolve(artist="clean artist 5", title="Clean Song 5") == 5

    # Strict blocklist covering BOTH p6 held_r6 AND ug1k eval artists/tracks + eval user
    bl = ZeroLeakageBlocklist()
    bl.add_blocked_user(username="eval_leaked_user")
    bl.add_blocked_track(artist="Held R6 Unseen Artist", title="Secret R6 Track", rec_mbid="mbid-r6-secret")
    bl.add_blocked_track(artist="UG1K Eval Band", title="Underground Eval Song", rec_mbid="mbid-ug1k-secret")

    audit = cidx.apply_zero_leakage_blocklist(bl, catalog_name="wave34_100k")
    assert audit["n_catalog_tracks"] == 12
    assert audit["n_blocked_tracks"] == 2
    assert audit["n_clean_tracks"] == 10
    assert {10, 11}.issubset(bl.blocked_track_indices["wave34_100k"])

    # Multi-source inputs: ListenBrainz JSONL (canonical artist+title), LFM-2b TSV, Spotify MPD slice
    lb_path = tmp_path / "lb.jsonl"
    lb_rows = [
        # Blocked user (must be dropped)
        {"user_name": "eval_leaked_user", "listened_at": 1000, "track_metadata": {"artist_name": "Clean Artist 0", "track_name": "Clean Song 0"}},
        # Clean user listening to clean tracks + leaked p6 r6 + leaked ug1k (leaked tracks must be dropped)
        {"user_name": "lb_clean_u1", "listened_at": 1000, "track_metadata": {"artist_name": "Clean Artist 0", "track_name": "Clean Song 0"}, "completion_ratio": 0.95},
        {"user_name": "lb_clean_u1", "listened_at": 1200, "track_metadata": {"artist_name": "Held R6 Unseen Artist", "track_name": "Secret R6 Track"}, "completion_ratio": 1.0},
        {"user_name": "lb_clean_u1", "listened_at": 1400, "track_metadata": {"artist_name": "Clean Artist 1", "track_name": "Clean Song 1"}, "completion_ratio": 0.12},
        {"user_name": "lb_clean_u1", "listened_at": 1600, "track_metadata": {"artist_name": "UG1K Eval Band", "track_name": "Underground Eval Song"}, "completion_ratio": 1.0},
        {"user_name": "lb_clean_u1", "listened_at": 1800, "track_metadata": {"artist_name": "Clean Artist 2", "track_name": "Clean Song 2"}, "completion_ratio": 0.90},
        {"user_name": "lb_clean_u1", "listened_at": 2000, "track_metadata": {"artist_name": "Clean Artist 3", "track_name": "Clean Song 3"}, "completion_ratio": 0.99},
    ]
    lb_path.write_text("\n".join(json.dumps(r) for r in lb_rows) + "\n", encoding="utf-8")

    lfm_path = tmp_path / "lfm2b.tsv"
    lfm_path.write_text(
        "user_id\ttrack_id\ttimestamp\tcompletion_ratio\n"
        "lfm_u1\tdz_4\t1000\t0.9\n"
        "lfm_u1\tdz_5\t1300\t0.8\n"
        "lfm_u1\tdz_10\t1500\t1.0\n"
        "lfm_u1\tdz_6\t1700\t0.2\n"
        "lfm_u1\tdz_7\t1900\t0.95\n",
        encoding="utf-8",
    )

    mpd_dir = tmp_path / "mpd"
    mpd_dir.mkdir()
    (mpd_dir / "mpd.slice.999000-999999.json").write_text(
        json.dumps({
            "playlists": [{
                "pid": 999001,
                "tracks": [
                    {"track_uri": "spotify:track:x", "artist_name": "Clean Artist 1", "track_name": "Clean Song 1"},
                    {"track_uri": "spotify:track:y", "artist_name": "Clean Artist 2", "track_name": "Clean Song 2"},
                    {"track_uri": "spotify:track:z", "artist_name": "Clean Artist 8", "track_name": "Clean Song 8"},
                    {"track_uri": "spotify:track:w", "artist_name": "Clean Artist 9", "track_name": "Clean Song 9"},
                    {"track_uri": "spotify:track:bad", "artist_name": "UG1K Eval Band", "track_name": "Underground Eval Song"},
                ],
            }]
        }),
        encoding="utf-8",
    )

    records = (
        list(iter_listenbrainz_jsonl(lb_path, catalog_index=cidx))
        + list(iter_lfm2b_tsv(lfm_path, catalog_index=cidx))
        + list(iter_spotify_mpd_slices(mpd_dir, catalog_index=cidx))
    )
    out_dir = tmp_path / "packed_100k"
    manifest = pack_user_sequences(
        records,
        out_dir,
        blocklist=bl,
        cfg=PackerConfig(min_history_len=3, n_targets=1, n_catalog_items=12, strict_zero_leakage=True),
        catalog_track_artist_ids={"wave34_100k": cidx.artist_ids},
        catalog_manifest_audit=audit,
    )
    assert manifest["counts"]["total_users"] == 3
    assert manifest["leakage_audit"]["zero_overlap_verified"] is True
    assert manifest["leakage_audit"]["overlap_eval_users"] == 0
    assert manifest["leakage_audit"]["overlap_eval_tracks"] == 0
    assert manifest["blocked_catalog_track_indices"] == [10, 11]
    assert len(manifest["leakage_audit"]["blocklist_fingerprint"]["sha256"]["blocked_artists_norm"]) == 64

    # Adversarial mutant 1: bypassing --block-p6-held-r6 in CLI for --catalog custom must fail closed
    pack_cli = _load_script_module("scripts/pack_taste_sequences.py", "_test_pack_cli")
    with pytest.raises(ValueError, match="zero-leakage invariant"):
        pack_cli.main([
            "--catalog", "custom",
            "--catalog-manifest", str(order_manifest),
            "--catalog-meta-jsonl", str(meta_jsonl),
            "--no-block-p6-held-r6",
            "--output-dir", str(tmp_path / "should_fail"),
        ])

    # Adversarial mutant 2: post-pack audit raises ZeroLeakagePackError if a leaked track slips in
    class _LeakyFilterMutantBlocklist(ZeroLeakageBlocklist):
        def is_track_blocked(self, **kwargs):  # type: ignore[override]
            return False, ""

    mutant_bl = _LeakyFilterMutantBlocklist()
    mutant_bl.blocked_track_indices["wave34_100k"].add(10)
    mutant_bl.add_blocked_track(artist="Held R6 Unseen Artist", title="Secret R6 Track")
    mutant_rec = UserSequenceRecord(
        user_key="mutant_user",
        source_name="listenbrainz_full_stream",
        catalog="wave34_100k",
        events=[
            InteractionEvent(item_idx=0, timestamp=1.0),
            InteractionEvent(item_idx=1, timestamp=2.0),
            InteractionEvent(item_idx=10, timestamp=3.0, artist="Held R6 Unseen Artist", title="Secret R6 Track"),
            InteractionEvent(item_idx=2, timestamp=4.0),
        ],
        has_real_timestamps=True,
    )
    with pytest.raises(ZeroLeakagePackError, match="zero-leakage audit FAILED"):
        pack_user_sequences(
            [mutant_rec],
            tmp_path / "mutant_out",
            blocklist=mutant_bl,
            cfg=PackerConfig(min_history_len=3, n_targets=1, strict_zero_leakage=True),
        )


def test_real_data_ro_smoke_wave4_manifest_and_inventory():
    """Read-only smoke probe on real local data/ (when present): inventory + Wave-4 manifest zero-leakage."""
    data_dir = Path("/home/q/Development/Projects/music-discovery/data")
    w4_manifest = data_dir / "wave4_expansion/wave4_manifest.jsonl"
    if not w4_manifest.is_file():
        pytest.skip("Local data/wave4_expansion not present")

    inv = inventory_local_user_datasets(data_dir)
    assert "wave3_wave4_catalog_manifests" in inv
    assert inv["wave3_wave4_catalog_manifests"]["wave4_expansion"]["n_clean_tracks"] == 34820

    # Tiny read-only 128-track slice from wave4_manifest.jsonl checked against full p6+ug1k blocklist
    rows = []
    with w4_manifest.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 128:
                break
            rows.append(json.loads(line))
    bl = ZeroLeakageBlocklist.from_data_dir(
        data_dir,
        block_p6_held_r6_tracks=True,
        block_ug1k_eval_tracks=True,
        block_ug1k_metadata=True,
    )
    for r in rows:
        is_blk, rsn = bl.is_track_blocked(
            artist=r.get("artist_raw") or r.get("norm_artist"),
            title=r.get("title_raw") or r.get("norm_title"),
            rec_mbid=r.get("recording_mbid") or None,
            art_mbid=r.get("artist_mbid") or None,
        )
        assert not is_blk, f"Unexpected leak in Wave-4 track {r.get('track_id')}: {rsn}"


# ---------------------------------------------------------------------------
# (b) Canonical v2.3-w4-wide Embedding Extractor Parity & Mutant Tests
# ---------------------------------------------------------------------------


def test_extract_v2_catalog_embeddings_parity_ema_trajectory_and_padded_tail(tmp_path: Path):
    """Verify exact forward parity, --use-ema, --strip-untrained-trajectory, padded-tail invariance, and CatalogAudioStore load."""
    ext_mod = _load_script_module("scripts/extract_v2_catalog_embeddings.py", "_test_extract_v2")

    torch.manual_seed(7)
    model = _tiny_v23_w4_wide_model(use_trajectory_delta=True).eval()
    assert model.is_trajectory_delta_untrained()

    # Build a distinct EMA shadow (scaled weights except untrained trajectory_delta) so --use-ema is exercised
    ema_shadow = {
        k: (
            v.detach().clone() * 0.85
            if (v.is_floating_point() and not k.startswith("trajectory_delta."))
            else v.detach().clone()
        )
        for k, v in model.state_dict().items()
    }
    ckpt_path = tmp_path / "v23_w4_wide_test.pt"
    fake_ema = SimpleNamespace(state_dict=lambda: {"decay": 0.999, "shadow": ema_shadow})
    save_v2_checkpoint(
        ckpt_path,
        model=model,
        step=100,
        stage="stage2",
        ema=fake_ema,
    )

    keys = [f"dz_{i}" for i in range(5)]
    cache_dir = tmp_path / "feats_u8"
    deq_feats, aux_f32 = _write_synthetic_frontend_u8_cache(cache_dir, keys, n_frames=144, seed=42)

    # Extract with batch_size=3 (forces 2nd batch of size 2 padded to 3) & --use-ema --strip-untrained-trajectory
    out_ema_pad = tmp_path / "out_ema_b3"
    man_pad = ext_mod.extract_catalog_embeddings(
        [cache_dir],
        out_ema_pad,
        ckpt_path=ckpt_path,
        device="cpu",
        batch_size=3,
        use_ema=True,
        strip_untrained_trajectory=True,
        include_cf=True,
        use_bf16=False,
        use_compile=False,
        storage_format="npy_dir",
    )
    assert man_pad["n_tracks"] == 5
    assert man_pad["arch_preset"] == "v2.3-w4-wide"
    assert man_pad["use_ema"] is True
    assert man_pad["ema_applied"] is True
    assert man_pad["trajectory_delta_stripped"] is True
    assert man_pad["zero_nonfinite_verified"] is True
    assert man_pad["ckpt_sha256"] == ext_mod.sha256_file(ckpt_path)
    assert man_pad["track_ids"] == keys
    assert man_pad["global_acoustic_order"] == ["mulan_emb", "clap2_emb", "mert_emb"]
    assert "mix_db_col8" in man_pad["norms_health_stats"]["dynamics_16"]

    # Padded-tail invariance: batch_size=5 (no padding) must match batch_size=3 (padded tail) identically!
    out_ema_full = tmp_path / "out_ema_b5"
    ext_mod.extract_catalog_embeddings(
        [cache_dir],
        out_ema_full,
        ckpt_path=ckpt_path,
        device="cpu",
        batch_size=5,
        use_ema=True,
        strip_untrained_trajectory=True,
        include_cf=True,
        use_bf16=False,
        use_compile=False,
        storage_format="npy_dir",
    )
    for hname in ("stream_compact", "stem_active", "dynamics_16", "trajectory", "global_acoustic", "acoustic_mrl_emb", "cf_emb"):
        a = np.load(out_ema_pad / f"{hname}.npy")
        b = np.load(out_ema_full / f"{hname}.npy")
        assert a.dtype == np.float16
        np.testing.assert_allclose(a.astype(np.float32), b.astype(np.float32), atol=1e-4, rtol=1e-4)

    # Direct forward parity against EncoderV2Base loaded with EMA weights & stripped trajectory delta
    ref_model = _tiny_v23_w4_wide_model(use_trajectory_delta=True).eval()
    ref_model.load_state_dict(ema_shadow, strict=True)
    ref_model.set_trajectory_delta_enabled(False)
    with torch.inference_mode():
        ref_out = ref_model.forward_features(
            torch.from_numpy(deq_feats),
            torch.from_numpy(aux_f32),
            return_teacher=False,
            include_cf=True,
        )
    ref_global = torch.cat([ref_out["mulan_emb"], ref_out["clap2_emb"], ref_out["mert_emb"]], dim=-1).numpy()
    ext_global = np.load(out_ema_pad / "global_acoustic.npy").astype(np.float32)
    np.testing.assert_allclose(ext_global, ref_global, atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(
        np.load(out_ema_pad / "stream_compact.npy").astype(np.float32),
        ref_out["stream_compact"].numpy(),
        atol=2e-3,
        rtol=2e-3,
    )
    np.testing.assert_allclose(
        np.load(out_ema_pad / "cf_emb.npy").astype(np.float32),
        ref_out["cf_emb"].numpy(),
        atol=2e-3,
        rtol=2e-3,
    )

    # Verify --no-use-ema produces measurably different embeddings from --use-ema
    out_no_ema = tmp_path / "out_no_ema"
    man_no_ema = ext_mod.extract_catalog_embeddings(
        [cache_dir],
        out_no_ema,
        ckpt_path=ckpt_path,
        device="cpu",
        batch_size=5,
        use_ema=False,
        strip_untrained_trajectory=True,
        include_cf=True,
        use_bf16=False,
        use_compile=False,
        storage_format="npz",
    )
    assert man_no_ema["ema_applied"] is False
    assert (out_no_ema / "catalog_embeddings.npz").is_file()
    with np.load(out_no_ema / "catalog_embeddings.npz", allow_pickle=False) as z:
        diff_ema = np.abs(z["global_acoustic"].astype(np.float32) - ext_global).max()
        assert diff_ema > 1e-3

    # Verify CatalogAudioStore.from_path loads extracted npy_dir and feeds UserTasteTransformer cleanly!
    store = CatalogAudioStore.from_path(out_ema_pad, temporal_k=6, include_global_heads=True, include_acoustic_mrl=True, include_cf=True)
    assert store.n_items == 5
    feats = store.gather(np.array([[0, 1, 2]]), include_cf=True)
    mcfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True)
    tx = UserTasteTransformer(mcfg).eval()
    eng = ImplicitEngagement(
        completion_ratio=torch.ones(1, 3),
        play_count=torch.ones(1, 3),
        recency_sec=torch.tensor([[300.0, 200.0, 100.0]]),
        delta_prev_sec=torch.tensor([[0.0, 100.0, 100.0]]),
        session_boundary=torch.tensor([[1.0, 0.0, 0.0]]),
    )
    with torch.no_grad():
        out_tx = tx(feats, eng, torch.ones(1, 3, dtype=torch.bool), cand_audio=store.gather(np.array([[3, 4]]), include_cf=True))
    assert out_tx["logits"].shape == (1, 2)
    assert torch.isfinite(out_tx["logits"]).all()


def test_extract_v2_catalog_embeddings_fail_closed_nan_mutant(tmp_path: Path):
    """Fail-closed NaN mutant: non-finite head output raises RuntimeError and leaves no valid manifest."""
    ext_mod = _load_script_module("scripts/extract_v2_catalog_embeddings.py", "_test_extract_v2_nan")
    model = _tiny_v23_w4_wide_model(use_trajectory_delta=False).eval()
    with torch.no_grad():
        for p in model.cf_branch.parameters():
            p.fill_(float("nan"))
            break

    cache_dir = tmp_path / "feats_u8"
    _write_synthetic_frontend_u8_cache(cache_dir, ["k0", "k1", "k2"], n_frames=144, seed=9)
    out_dir = tmp_path / "out_nan"
    with pytest.raises(RuntimeError, match="Fail-closed NaN/Inf guard"):
        ext_mod.extract_catalog_embeddings(
            [cache_dir],
            out_dir,
            model=model,
            device="cpu",
            batch_size=2,
            include_cf=True,
            use_bf16=False,
            use_compile=False,
        )
    assert not (out_dir / "manifest.json").exists()


def test_extract_real_wave4_feats_u8_ro_smoke():
    """Read-only smoke probe on real local data/wave4_expansion/feats_u8 (4 tracks)."""
    fe_dir = Path("/home/q/Development/Projects/music-discovery/data/wave4_expansion/feats_u8")
    if not (fe_dir / "frontend_meta.json").is_file():
        pytest.skip("Local data/wave4_expansion/feats_u8 not present")
    ext_mod = _load_script_module("scripts/extract_v2_catalog_embeddings.py", "_test_extract_v2_ro")
    with ext_mod.FrontendMmapReader(fe_dir) as reader:
        assert reader.n_channels == 240
        assert reader.n_frames == 1440
        assert reader.use_u8 is True
        assert len(reader.keys) == 34820
        for slot in range(4):
            f_u8, lo_sc, aux = reader.read_slot_raw(slot)
            assert f_u8.shape == (240, 1440) and f_u8.dtype == np.uint8
            assert lo_sc is not None and lo_sc.shape == (240, 2) and lo_sc.dtype == np.float32
            assert aux.shape == (1440, 4) and aux.dtype == np.float16
            deq = f_u8.astype(np.float32) * lo_sc[:, 1:2] + lo_sc[:, 0:1]
            assert np.isfinite(deq).all()
            assert np.isfinite(aux.astype(np.float32)).all()


# ---------------------------------------------------------------------------
# (c) TorchTPU Support, Dry-Run, SFT+DPO CPU Parity, 0 Dynamo Breaks & Mutants
# ---------------------------------------------------------------------------


def test_p9_worker_tpu_device_plan_and_dry_run(monkeypatch: pytest.MonkeyPatch):
    """Verify TorchTPU device plan (bf16=True, AdamW fused=False, backend='tpu', drop_last=True) + dry-run."""
    worker = _load_script_module("scripts/p9_tastexfmr_worker.py", "_test_p9_worker")

    # Mock TorchTPU PrivateUse1 device without touching real TPU hardware
    fake_tpu_dev = SimpleNamespace(type="tpu", __str__=lambda self: "tpu")
    monkeypatch.setattr(worker, "resolve_torch_device", lambda _req: fake_tpu_dev)
    monkeypatch.setattr(worker, "is_tpu_device", lambda d: getattr(d, "type", "") == "tpu")
    monkeypatch.setattr(worker, "is_xla_device", lambda d: getattr(d, "type", "") == "xla")

    wcfg_tpu = worker.P9WorkerConfig(
        preset="tiny",
        device="auto",
        use_bf16=True,
        use_compile=True,
        max_catalog_size=141_782,
        enable_dpo=True,
    )
    tpu_plan = worker.resolve_worker_device_plan(wcfg_tpu)
    assert tpu_plan["device_type"] == "tpu"
    assert tpu_plan["is_tpu"] is True
    assert tpu_plan["use_bf16"] is True
    assert tpu_plan["adamw_fused"] is False  # CUDA-only fused AdamW MUST be disabled on TPU
    assert tpu_plan["clip_grad_foreach"] is False
    assert tpu_plan["compile_backend"] == "tpu"
    assert tpu_plan["drop_last_train"] is True
    assert tpu_plan["gather_bf16"] is True
    assert tpu_plan["max_catalog_size"] == 141_782

    dry = worker.run_p9_worker(wcfg_tpu, dry_run=True)
    assert dry["dry_run"] is True
    assert dry["zero_item_id_tables"] is True
    assert dry["compile_backend"] == "tpu"
    assert dry["device_plan"]["adamw_fused"] is False
    assert dry["enable_dpo"] is True
    assert dry["max_catalog_size"] == 141_782

    # Verify CUDA & CPU backward compatibility
    cuda_plan = worker.resolve_worker_device_plan(
        worker.P9WorkerConfig(preset="tiny", use_bf16=True),
        device_override="cuda",
    )
    assert cuda_plan["adamw_fused"] is True
    assert cuda_plan["compile_backend"] is None
    assert cuda_plan["drop_last_train"] is False

    cpu_plan = worker.resolve_worker_device_plan(
        worker.P9WorkerConfig(preset="tiny", use_bf16=False),
        device_override="cpu",
    )
    assert cpu_plan["adamw_fused"] is False
    assert cpu_plan["use_bf16"] is False


def test_p9_worker_sft_plus_dpo_cpu_end_to_end_and_max_catalog_size(tmp_path: Path):
    """End-to-end CPU SFT + Phase 3b DPO run verifying max_catalog_size, bf16 gather, and KL==0 parity."""
    worker = _load_script_module("scripts/p9_tastexfmr_worker.py", "_test_p9_worker_e2e")

    rng = np.random.default_rng(17)
    n_cat_full = 40
    cat_dir = tmp_path / "cat_npy"
    cat_dir.mkdir()
    np.save(cat_dir / "stream_compact.npy", rng.normal(0, 0.2, (n_cat_full, 5, 6, 256)).astype(np.float16))
    np.save(cat_dir / "stem_active.npy", rng.uniform(0, 1, (n_cat_full, 6, 4)).astype(np.float16))
    np.save(cat_dir / "dynamics_16.npy", rng.normal(-10, 2, (n_cat_full, 16)).astype(np.float16))
    np.save(cat_dir / "trajectory.npy", rng.normal(0, 0.5, (n_cat_full, 6)).astype(np.float16))
    np.save(cat_dir / "global_acoustic.npy", rng.normal(0, 0.2, (n_cat_full, 1536)).astype(np.float16))
    np.save(cat_dir / "acoustic_mrl_emb.npy", rng.normal(0, 0.2, (n_cat_full, 256)).astype(np.float16))
    np.save(cat_dir / "cf_emb.npy", rng.normal(0, 0.2, (n_cat_full, 256)).astype(np.float16))

    # Verify max_catalog_size & bf16 gather directly on CatalogAudioStore
    store_capped = CatalogAudioStore.from_path(cat_dir, max_catalog_size=32, gather_dtype=torch.bfloat16)
    assert store_capped.n_items == 32
    g = store_capped.gather(np.array([0, 31]), include_cf=True)
    assert g.stream_compact.dtype == torch.bfloat16

    # Build clean packed shards over items 0..31 (so max_catalog_size=32 covers every packed item)
    recs = []
    for u in range(28):
        items = rng.choice(32, size=8, replace=False).tolist()
        evs = [
            InteractionEvent(
                item_idx=int(it),
                play_count=float(1 + (i % 3)),
                timestamp=float(1000 + i * 220),
                completion_ratio=0.10 if i == 1 else 0.92,
            )
            for i, it in enumerate(items)
        ]
        recs.append(
            UserSequenceRecord(
                user_key=f"u_{u}",
                source_name="listenbrainz_full_stream",
                catalog="wave34_100k",
                events=evs,
                has_real_timestamps=True,
            )
        )
    shard_dir = tmp_path / "shards"
    pack_user_sequences(
        recs,
        shard_dir,
        blocklist=ZeroLeakageBlocklist(),
        cfg=PackerConfig(min_history_len=3, n_targets=1, val_user_frac=0.2, test_user_frac=0.0, n_catalog_items=32),
    )

    wcfg = worker.P9WorkerConfig(
        preset="tiny",
        v22_all_heads=True,
        cf_mode="s1_cf",
        shard_dir=str(shard_dir),
        catalog_audio_path=str(cat_dir),
        catalog_name="wave34_100k",
        work_dir=str(tmp_path / "work"),
        batch_size=8,
        hist_len=6,
        n_candidates=12,
        steps=3,
        warmup_steps=1,
        eval_every=3,
        eval_max_batches=2,
        ckpt_every=3,
        log_every=1,
        use_bf16=False,
        use_compile=False,
        run_preflight=False,
        device="cpu",
        max_catalog_size=32,
        drop_last=True,
        enable_dpo=True,
        dpo_steps=2,
        dpo_warmup_steps=1,
        dpo_eval_every=2,
    )
    out = worker.run_p9_worker(wcfg, dry_run=False)
    assert out["sft"]["steps_completed"] == 3
    assert np.isfinite(out["sft"]["final_loss"])
    assert out["dpo"]["steps_completed"] == 2
    assert np.isfinite(out["dpo"]["final_loss"])
    assert Path(out["dpo"]["ckpt_dpo_latest"]).is_file()


def test_dpo_tpu_safe_quantile_parity_and_policy_eq_ref_kl_zero():
    """Verify TPU-safe sort+gather quantile matches torch.nanquantile & policy==ref under train() has KL==0."""
    # 1. Quantile parity with NaN/Inf/masked slots
    logits = torch.randn(4, 8)
    pos_mask = torch.zeros(4, 8, dtype=torch.bool)
    pos_mask[:, 0] = True
    cand_valid = torch.tensor([
        [1, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
    ], dtype=torch.bool)
    cand_pop = torch.tensor([
        [0.1, 0.2, 0.9, 0.4, 0.8, 0.5, 99.0, 99.0],
        [0.1, float("nan"), 0.3, float("inf"), 0.5, 0.6, 0.7, -1.0],
        [0.2, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        [0.3, 0.3, 0.3, 0.3, 0.9, 0.9, 0.9, 0.9],
    ], dtype=torch.float32)
    mined = mine_dpo_preference_indices(
        logits,
        pos_mask,
        cand_valid_mask=cand_valid,
        cand_pop=cand_pop,
        pop_trap_quantile=0.75,
    )
    assert torch.isfinite(mined["chosen_pop"]).all()
    assert mined["pair_valid_mask"].all()

    # Compare sort+gather quantile directly against torch.nanquantile
    cp_finite = torch.isfinite(cand_pop) & (cand_pop >= 0.0)
    cp_valid = cand_valid & cp_finite
    ref_q = torch.nanquantile(torch.where(cp_valid, cand_pop, torch.full_like(cand_pop, float("nan"))), 0.75, dim=-1, keepdim=True)
    cp_sort, _ = torch.sort(torch.where(cp_valid, cand_pop, torch.full_like(cand_pop, float("inf"))), dim=-1)
    cnt = cp_valid.sum(dim=-1, keepdim=True)
    pos = 0.75 * (cnt.clamp(min=1).float() - 1.0)
    lo, hi = pos.floor().long(), pos.ceil().long()
    got_q = cp_sort.gather(-1, lo) + (pos - lo.float()) * (cp_sort.gather(-1, hi) - cp_sort.gather(-1, lo))
    torch.testing.assert_close(got_q, ref_q, atol=1e-6, rtol=1e-6)

    # 2. policy == ref under train() -> KL == 0.0 (AGENTS.md mandatory mutant check)
    torch.manual_seed(0)
    mcfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True, dropout=0.2, cf_dropout_prob=0.5)
    pol = UserTasteTransformer(mcfg)
    ref = UserTasteTransformer(mcfg)
    ref.load_state_dict(pol.state_dict(), strict=True)
    dpo_mod = TasteDPOForwardLossModule(pol, ref, TasteXfmrDPOLoss(TasteXfmrDPOConfig()), match_eval_stochasticity=True)
    dpo_mod.train()

    def _mk_audio(b: int, n: int) -> TrackAudioFeatures:
        return TrackAudioFeatures(
            stream_compact=torch.randn(b, n, 5, 6, 256) * 0.1,
            trajectory=torch.randn(b, n, 6) * 0.1,
            dynamics_16=torch.randn(b, n, 16) * 0.1,
            stem_active=torch.rand(b, n, 6, 4),
            global_acoustic=torch.randn(b, n, 1536) * 0.1,
            acoustic_mrl_emb=torch.randn(b, n, 256) * 0.1,
            cf_emb=torch.randn(b, n, 256) * 0.1,
        )

    ha = _mk_audio(2, 4)
    ca = _mk_audio(2, 6)
    eng = ImplicitEngagement(
        completion_ratio=torch.ones(2, 4),
        play_count=torch.ones(2, 4),
        recency_sec=torch.ones(2, 4) * 100.0,
        delta_prev_sec=torch.ones(2, 4) * 100.0,
        session_boundary=torch.zeros(2, 4),
    )
    loss, metrics = dpo_mod(
        ha,
        eng,
        torch.ones(2, 4, dtype=torch.bool),
        ca,
        torch.zeros(2, dtype=torch.long),
        torch.ones(2, dtype=torch.long),
        return_metrics=True,
    )
    assert torch.isfinite(loss)
    assert metrics["loss_kl"] == pytest.approx(0.0, abs=1e-6)


def test_tastexfmr_zero_dynamo_graph_breaks_and_tpu_compile_selection(monkeypatch: pytest.MonkeyPatch):
    """Verify 0 Dynamo graph breaks on TasteForwardLossModule and backend='tpu' auto-selection."""
    torch.manual_seed(11)
    mcfg = TasteXfmrConfig.with_v22_heads("tiny", include_cf=True)
    model = UserTasteTransformer(mcfg)
    crit = TasteXfmrLoss(TasteLossConfig())
    step_mod = TasteForwardLossModule(model, crit)

    # 1. Verify backend='tpu' selected automatically for device.type == 'tpu'
    compile_calls: list[dict] = []

    def _fake_compile(mod, **kwargs):
        compile_calls.append(kwargs)
        return mod

    orig_device = torch.device
    monkeypatch.setattr(torch, "compile", _fake_compile)
    fake_tpu = SimpleNamespace(type="tpu")
    import eigenrhythm.taste_xfmr.train as train_mod

    monkeypatch.setattr(train_mod, "is_tpu_device", lambda d: getattr(d, "type", "") == "tpu")
    monkeypatch.setattr(train_mod, "is_xla_device", lambda d: getattr(d, "type", "") == "xla")
    monkeypatch.setattr(train_mod.torch, "device", lambda d: d if isinstance(d, SimpleNamespace) else orig_device(d))

    maybe_compile_taste_module(step_mod, enable_compile=True, device=fake_tpu)
    assert len(compile_calls) == 1
    assert compile_calls[0]["backend"] == "tpu"
    assert compile_calls[0]["dynamic"] is False
    monkeypatch.undo()

    # 2. Verify 0 Dynamo graph breaks on fused TasteForwardLossModule
    B, T, C = 2, 4, 6
    args = (
        torch.randn(B, T, 5, 6, 256) * 0.1,
        torch.randn(B, T, 6) * 0.1,
        torch.randn(B, T, 16) * 0.1,
        torch.rand(B, T, 6, 4),
        torch.randn(B, C, 5, 6, 256) * 0.1,
        torch.randn(B, C, 6) * 0.1,
        torch.randn(B, C, 16) * 0.1,
        torch.rand(B, C, 6, 4),
        torch.ones(B, T),
        torch.ones(B, T),
        torch.ones(B, T) * 100.0,
        torch.ones(B, T) * 100.0,
        torch.zeros(B, T),
        torch.ones(B, T, dtype=torch.bool),
        torch.tensor([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=torch.bool),
    )
    kwargs = dict(
        cand_valid_mask=torch.ones(B, C, dtype=torch.bool),
        hist_global_acoustic=torch.randn(B, T, 1536) * 0.1,
        cand_global_acoustic=torch.randn(B, C, 1536) * 0.1,
        hist_acoustic_mrl_emb=torch.randn(B, T, 256) * 0.1,
        cand_acoustic_mrl_emb=torch.randn(B, C, 256) * 0.1,
        hist_cf_emb=torch.randn(B, T, 256) * 0.1,
        cand_cf_emb=torch.randn(B, C, 256) * 0.1,
    )
    torch._dynamo.reset()
    exp = torch._dynamo.explain(step_mod)(*args, **kwargs)
    assert exp.graph_break_count == 0, f"Unexpected Dynamo graph breaks: {exp.break_reasons}"


def test_tastexfmr_gaussian_noise_and_nan_ranking_mutants():
    """Mandatory AGENTS.md mutant checks: Gaussian noise -> AUC~0.50; NaN/Inf -> fail closed never AUC=1.0."""
    rng = np.random.default_rng(2026)
    n_users, n_cands = 500, 64
    noise_scores = rng.standard_normal((n_users, n_cands)).astype(np.float32)
    pos_mask = np.zeros((n_users, n_cands), dtype=bool)
    pos_mask[:, 0] = True

    m_noise = compute_null_safe_ranking_metrics(noise_scores, pos_mask)
    assert m_noise["nonfinite_logits"] is False
    assert 0.45 <= m_noise["roc_auc"] <= 0.55

    nan_scores = noise_scores.copy()
    nan_scores[0, 0] = np.nan
    m_nan = compute_null_safe_ranking_metrics(nan_scores, pos_mask)
    assert m_nan["nonfinite_logits"] is True
    assert m_nan["roc_auc"] == 0.5
    assert m_nan["ndcg@20"] == 0.0
