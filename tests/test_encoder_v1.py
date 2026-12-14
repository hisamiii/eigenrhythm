"""Unit tests for Phase 7 Foundation Model (`src/eigenrhythm/encoder_v1/`).

Covers:
  - `base` (~100-130M) and `nano` (~15-20M) parameter budgets, forward/backward passes
  - Stereo vs mono invariance & stereo width / CQT / energy front-end properties
  - Stage 1 AM-RADIO multi-teacher distillation loss, silent-stem masking, uncertainty weighting
  - Stage 2 ListenBrainz SigLIP loss, same-artist masking, SVD anchor, Stage 1 acoustic anchor
  - Domain-invariance audio augmentations (codec 64k-192k, loudness, EQ tilt, stereo jitter, crop)
  - Zero-gate open CC dataset manifests & loaders (FMA-large, MTG-Jamendo, embeddings_v2, tar shards, CF pairs)
  - Colab runner safety invariants (dry-run, disallowed GPU/session rejection, finite ckpt check)
  - Drop-in `SignedMaxSimMember` & `eigenrhythm.find.find_tracks` compatibility + compact INT8 store
  - ONNX FP32 / FP16 / INT8 export, dynamic batching, and numerical parity (>0.999 FP32, >0.99 INT8)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from eigenrhythm.config import config_from_dict
from eigenrhythm.db import connect
from eigenrhythm.encoder_v1.augs import (
    DomainAugConfig,
    DomainInvarianceAugmentor,
    apply_eq_tilt,
    apply_loudness_jitter,
    apply_stereo_width_jitter,
    random_crop_or_shift,
    simulate_lossy_codec,
)
from eigenrhythm.encoder_v1.compat import (
    EncoderV1Store,
    compute_storage_footprint,
    dequantize_int8_symmetric,
    make_signed_maxsim_for_encoder_v1,
    pool_sections_to_track_compact,
    quantize_int8_symmetric,
    to_signed_maxsim_inputs,
)
from eigenrhythm.encoder_v1.datasets import (
    AudioTrackRecord,
    EmbeddingsV2TeacherDataset,
    FMALargeDataset,
    MTGJamendoDataset,
    ShardedTarDistillDataset,
    Stage2CFPairAudioDataset,
    build_fma_manifest,
    build_mtg_jamendo_manifest,
    build_stage2_pairs_from_db,
    load_manifest_jsonl,
    pack_audio_teacher_shards,
    save_manifest_jsonl,
)
from eigenrhythm.encoder_v1.distill import (
    AMRadioMultiTeacherLoss,
    Stage2SigLIPTasteLoss,
    stage1_train_step,
    stage2_train_step,
)
from eigenrhythm.encoder_v1.export_onnx import (
    ONNX_OUTPUT_NAMES,
    convert_fp32_to_fp16_weights_onnx,
    export_fp32_onnx,
    quantize_dynamic_int8_onnx,
    verify_onnx_parity,
)
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE, StereoMultiResFrontend
from eigenrhythm.encoder_v1.model import (
    EigenRhythmEncoderV1,
    EncoderV1Config,
    build_encoder_v1,
)
from eigenrhythm.encoder_v1.train_colab import (
    ColabTrainConfig,
    build_colab_train_plan,
    generate_remote_train_script,
    run_colab_encoder_train,
    verify_checkpoint_finite,
)
from eigenrhythm.find import find_tracks


def _tiny_cfg(*, with_teacher_heads: bool = True) -> EncoderV1Config:
    """Fast tiny config with identical v1.2 interfaces for rapid CPU gradient/ONNX unit tests."""
    return EncoderV1Config(
        tier="tiny_test",
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=96,
        conv_kernel=7,
        stem_c2d=8,
        stem_c_aux=16,
        subsampling_mid=48,
        dropout=0.0,
        with_teacher_heads=with_teacher_heads,
    )


def _write_test_wav(path: Path, seconds: float = 2.0, stereo: bool = True, freq_l: float = 220.0, freq_r: float = 330.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(SAMPLE_RATE * seconds)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    l = 0.25 * np.sin(2.0 * math.pi * freq_l * t)
    if stereo:
        r = 0.25 * np.sin(2.0 * math.pi * freq_r * t)
        data = np.stack([l, r], axis=1)
    else:
        data = l[:, None]
    sf.write(path, data, SAMPLE_RATE)


# ---------------------------------------------------------------------------
# 1. Architecture, Parameter Budgets, Forward/Backward, Stereo/Mono Invariance
# ---------------------------------------------------------------------------


def test_base_and_nano_parameter_budgets_and_forward_shapes():
    base = build_encoder_v1("base", with_teacher_heads=True)
    nano = build_encoder_v1("nano", with_teacher_heads=True)

    bp = base.count_parameters()
    np_ = nano.count_parameters()
    assert 100_000_000 <= bp["serving"] <= 130_000_000, f"base serving params out of range: {bp}"
    assert 15_000_000 <= np_["serving"] <= 20_000_000, f"nano serving params out of range: {np_}"

    # Verify full 15s stereo forward pass on nano (fast) and 1.5s stereo forward on base
    x15 = torch.randn(1, 2, CHUNK_SAMPLES)
    with torch.no_grad():
        out_n = nano.eval()(x15, return_teacher=True)
    assert out_n["stream_compact"].shape == (1, 5, 6, 256)
    assert out_n["stream_teacher_groups"].shape == (1, 5, 6, 3, 1024)
    assert out_n["stream_teacher"].shape == (1, 5, 6, 1024)
    assert out_n["stem_active"].shape == (1, 6, 4)
    assert out_n["stem_active_chunk"].shape == (1, 4)
    assert out_n["mulan_emb"].shape == (1, 512)
    assert out_n["clap2_emb"].shape == (1, 512)
    assert out_n["mert_teacher_groups"].shape == (1, 3, 1024)
    assert out_n["cf_emb"].shape == (1, 256)
    assert out_n["cf_svd"].shape == (1, 64)
    assert out_n["dynamics_16"].shape == (1, 16)
    assert out_n["trajectory"].shape == (1, 6)
    assert ((out_n["stem_active"] >= 0.0) & (out_n["stem_active"] <= 1.0)).all()
    assert all(torch.isfinite(v).all() for v in out_n.values())

    # Base forward check on 1.5s clip (exact 144 frames -> 24 tokens = 6 * 4)
    x_short = torch.randn(1, 2, SAMPLE_RATE * 3 // 2)
    with torch.no_grad():
        out_b = base.eval()(x_short, return_teacher=True)
    assert out_b["stream_compact"].shape == (1, 5, 6, 256)
    assert out_b["stream_teacher_groups"].shape == (1, 5, 6, 3, 1024)
    assert all(torch.isfinite(v).all() for v in out_b.values())


def test_nano_and_tiny_backward_pass_gradients():
    model = EigenRhythmEncoderV1(_tiny_cfg(with_teacher_heads=True))
    x = torch.randn(2, 2, SAMPLE_RATE)  # 1s stereo
    out = model(x, return_teacher=True)
    loss = (
        out["stream_compact"].pow(2).mean()
        + out["stream_teacher_groups"].pow(2).mean()
        + out["stem_active_logits"].pow(2).mean()
        + out["mulan_emb"].pow(2).mean()
        + out["clap2_emb"].pow(2).mean()
        + out["mert_teacher_groups"].pow(2).mean()
        + out["cf_emb"].pow(2).mean()
        + out["cf_svd"].pow(2).mean()
        + out["dynamics_16"].pow(2).mean()
        + out["trajectory"].pow(2).mean()
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_stereo_mono_invariance_and_stereo_width_sensitivity():
    fe = StereoMultiResFrontend().eval()
    model = EigenRhythmEncoderV1(_tiny_cfg(with_teacher_heads=False)).eval()

    t = torch.arange(SAMPLE_RATE * 2, dtype=torch.float32) / SAMPLE_RATE
    mono_1d = 0.3 * torch.sin(2.0 * math.pi * 440.0 * t)
    mono_2d = mono_1d.unsqueeze(0)                              # (1, T)
    mono_3d = mono_1d.unsqueeze(0).unsqueeze(0)                 # (1, 1, T)
    stereo_dup = torch.stack([mono_1d, mono_1d], dim=0).unsqueeze(0)  # (1, 2, T)
    stereo_wide = torch.stack(
        [0.3 * torch.sin(2.0 * math.pi * 440.0 * t), 0.3 * torch.cos(2.0 * math.pi * 660.0 * t)],
        dim=0,
    ).unsqueeze(0)

    with torch.no_grad():
        f_m2, aux_m2 = fe(mono_2d)
        f_m3, _aux_m3 = fe(mono_3d)
        f_dup, _aux_dup = fe(stereo_dup)
        _f_wide, aux_wide = fe(stereo_wide)

        out_m2 = model(mono_2d)
        out_dup = model(stereo_dup)
        out_wide = model(stereo_wide)

    # Mono (B, T), mono (B, 1, T), and duplicated stereo (B, 2, T) must produce identical outputs!
    assert torch.allclose(f_m2, f_m3, atol=1e-6)
    assert torch.allclose(f_m2, f_dup, atol=1e-6)
    assert torch.allclose(out_m2["stream_compact"], out_dup["stream_compact"], atol=1e-5)
    assert torch.allclose(out_m2["mulan_emb"], out_dup["mulan_emb"], atol=1e-5)

    # Pure mono must have ~0 stereo width, whereas genuinely wide stereo must have high stereo width!
    assert float(aux_m2[:, :, 3].mean()) < 1e-5
    assert float(aux_wide[:, :, 3].mean()) > 0.25
    assert not torch.allclose(out_m2["stream_compact"], out_wide["stream_compact"], atol=1e-3)


# ---------------------------------------------------------------------------
# 2. Stage 1 Multi-Teacher Distillation & Stage 2 SigLIP + Acoustic Anchor
# ---------------------------------------------------------------------------


def test_stage1_amradio_loss_silent_stem_masking_and_optimization():
    torch.manual_seed(0)
    model = EigenRhythmEncoderV1(_tiny_cfg(with_teacher_heads=True))
    crit = AMRadioMultiTeacherLoss(use_uncertainty_weighting=True)
    opt = torch.optim.AdamW(list(model.parameters()) + list(crit.parameters()), lr=2e-3)

    B = 2
    audio = torch.randn(B, 2, SAMPLE_RATE)
    # Item 0 is instrumental (vocals stem_active = 0); item 1 has active vocals
    stem_active = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    targets = {
        "omar_mix": torch.randn(B, 6, 3, 1024),
        "omar_stems": torch.randn(B, 4, 3, 1024),
        "stem_active": stem_active,
        "mulan": torch.randn(B, 512),
        "dynamics": torch.randn(B, 16),
        "trajectory": torch.rand(B, 6),
    }

    # Verify silent vocal teacher embedding does NOT alter loss when vocal stem_active=0!
    model.eval()
    with torch.no_grad():
        out = model(audio, return_teacher=True)
        l1, m1 = crit(out, targets)
        t_pert = {k: v.clone() for k, v in targets.items()}
        t_pert["omar_stems"][0, 3] = 999.0  # garbage in silent vocal slot of instrumental track
        l2, _ = crit(out, t_pert)
    assert torch.allclose(l1, l2, atol=1e-5), "silent stem must be strictly masked from stem distillation"
    assert all(f"weight_{k}" in m1 for k in AMRadioMultiTeacherLoss.TEACHER_KEYS)

    # Verify optimization reduces loss cleanly
    first_loss = None
    last_loss = None
    for _ in range(4):
        met = stage1_train_step(model, crit, opt, audio, targets)
        if first_loss is None:
            first_loss = met["loss_total"]
        last_loss = met["loss_total"]
    assert last_loss < first_loss, f"Stage 1 loss did not decrease: {first_loss} -> {last_loss}"


def test_stage2_siglip_loss_and_acoustic_anchor_regularization():
    torch.manual_seed(1)
    model = EigenRhythmEncoderV1(_tiny_cfg(with_teacher_heads=True))
    anchor = EigenRhythmEncoderV1(_tiny_cfg(with_teacher_heads=False))
    anchor.load_state_dict(model.state_dict(), strict=False)
    anchor.eval()

    crit = Stage2SigLIPTasteLoss(anchor_weight=1.0, svd_weight=0.25)
    audio_a = torch.randn(4, 2, SAMPLE_RATE)
    audio_b = torch.randn(4, 2, SAMPLE_RATE)
    weights = torch.tensor([1.0, 0.8, 0.5, 0.3])
    art_a = torch.tensor([0, 1, 2, 3])
    art_b = torch.tensor([10, 11, 2, 13])  # pair 2 shares artist_id=2 -> masked off-diag
    svd_a = torch.randn(4, 64)
    svd_b = torch.randn(4, 64)

    # When model == anchor, acoustic anchor loss should be ~0
    model.eval()
    with torch.no_grad():
        oa = model(audio_a, return_teacher=True)
        ob = model(audio_b, return_teacher=True)
        aa = anchor(audio_a, return_teacher=False)
        ab = anchor(audio_b, return_teacher=False)
        _, met_init = crit(
            oa, ob, pair_weights=weights, artist_a=art_a, artist_b=art_b,
            anchor_a=aa, anchor_b=ab, svd_target_a=svd_a, svd_target_b=svd_b,
        )
    assert met_init["loss_anchor"] < 1e-4
    assert met_init["loss_siglip"] > 0.0
    assert met_init["loss_svd"] > 0.0

    # Optimization step should reduce total Stage 2 loss while keeping anchor loss controlled
    opt = torch.optim.AdamW(list(model.parameters()) + list(crit.parameters()), lr=5e-4)
    losses = []
    for _ in range(6):
        met = stage2_train_step(
            model, crit, opt, audio_a, audio_b,
            pair_weights=weights, artist_a=art_a, artist_b=art_b,
            anchor_model=anchor, svd_target_a=svd_a, svd_target_b=svd_b,
        )
        losses.append(met["loss_total"])
    assert losses[-1] < losses[0], f"Stage 2 loss did not decrease: {losses}"


# ---------------------------------------------------------------------------
# 3. Domain-Invariance Audio Augmentations
# ---------------------------------------------------------------------------


def test_domain_invariance_augmentations():
    t = torch.arange(SAMPLE_RATE * 2, dtype=torch.float32) / SAMPLE_RATE
    # Mix low (300 Hz) + high (11 kHz) tones in stereo
    l = 0.2 * torch.sin(2.0 * math.pi * 300.0 * t) + 0.2 * torch.sin(2.0 * math.pi * 11_000.0 * t)
    r = 0.2 * torch.sin(2.0 * math.pi * 450.0 * t) + 0.2 * torch.cos(2.0 * math.pi * 11_000.0 * t)
    wav = torch.stack([l, r], dim=0)  # (2, 48000)

    # 1. Codec simulation: 64k should attenuate 11 kHz much more aggressively than 192k
    c64 = simulate_lossy_codec(wav, bitrate_kbps=64)
    c192 = simulate_lossy_codec(wav, bitrate_kbps=192)
    assert c64.shape == wav.shape and torch.isfinite(c64).all()
    freqs = torch.fft.rfftfreq(wav.shape[-1], d=1.0 / SAMPLE_RATE)
    hf = freqs > 10_000.0
    e64 = torch.fft.rfft(c64[0]).abs()[hf].mean()
    e192 = torch.fft.rfft(c192[0]).abs()[hf].mean()
    assert e64 < e192 * 0.5, f"64k codec should attenuate >10kHz more than 192k ({e64} vs {e192})"

    # 2. Loudness jitter + soft limiter stays finite & bounded
    loud = apply_loudness_jitter(wav, gain_db=12.0, soft_limit=True)
    quiet = apply_loudness_jitter(wav, gain_db=-6.0, soft_limit=True)
    assert loud.abs().max() <= 1.05
    assert quiet.pow(2).mean() < wav.pow(2).mean() * 0.4

    # 3. EQ tilt boosts HF on positive tilt and cuts HF on negative tilt
    bright = apply_eq_tilt(wav, tilt_db=6.0)
    dark = apply_eq_tilt(wav, tilt_db=-6.0)
    assert torch.fft.rfft(bright[0]).abs()[hf].mean() > torch.fft.rfft(dark[0]).abs()[hf].mean()

    # 4. Stereo width 0.0 yields exact mono fold-down
    folded = apply_stereo_width_jitter(wav, width=0.0)
    assert torch.allclose(folded[0], folded[1], atol=1e-6)

    # 5. Crop/pad handles longer & shorter clips
    cropped = random_crop_or_shift(wav, target_samples=SAMPLE_RATE, generator=torch.Generator().manual_seed(3))
    padded = random_crop_or_shift(wav[:, :4000], target_samples=SAMPLE_RATE)
    assert cropped.shape == (2, SAMPLE_RATE)
    assert padded.shape == (2, SAMPLE_RATE)

    # 6. Full composable pipeline deterministic under fixed seed
    cfg = DomainAugConfig(chunk_samples=SAMPLE_RATE, p_codec=1.0, p_loudness=1.0, p_eq_tilt=1.0)
    a1 = DomainInvarianceAugmentor(cfg, seed=77)(wav)
    a2 = DomainInvarianceAugmentor(cfg, seed=77)(wav)
    assert a1.shape == (2, SAMPLE_RATE)
    assert torch.allclose(a1, a2, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Open CC Datasets (FMA, MTG-Jamendo, embeddings_v2, Tar Shards, Stage 2 CF)
# ---------------------------------------------------------------------------


def test_fma_and_mtg_jamendo_manifests_and_datasets(tmp_path):
    # Synthetic FMA-large directory + official 3-header tracks.csv
    fma_dir = tmp_path / "fma_large"
    _write_test_wav(fma_dir / "000" / "000002.wav", seconds=1.2)
    _write_test_wav(fma_dir / "000" / "000005.wav", seconds=1.2, stereo=False)
    fma_csv = tmp_path / "tracks.csv"
    fma_csv.write_text(
        ",artist,track,track,set\n"
        ",id,duration,license,subset\n"
        "track_id,,,,\n"
        "2,101,30.0,CC-BY,large\n"
        "5,102,29.5,CC-BY-SA,small\n"
    )
    fma_recs = build_fma_manifest(fma_dir, tracks_csv=fma_csv, subset="large")
    assert len(fma_recs) == 2
    assert fma_recs[0].track_id == "fma:000002" and fma_recs[0].artist_id == "fma_artist:101"

    manifest_p = tmp_path / "manifest.jsonl"
    assert save_manifest_jsonl(fma_recs, manifest_p) == 2
    assert len(load_manifest_jsonl(manifest_p)) == 2

    fma_ds = FMALargeDataset(fma_recs, chunk_samples=SAMPLE_RATE, random_crop=True)
    item0 = fma_ds[0]
    item1 = fma_ds[1]
    assert item0["audio"].shape == (2, SAMPLE_RATE)
    assert item1["audio"].shape == (2, SAMPLE_RATE)  # mono wav cleanly broadcast to stereo

    # Synthetic MTG-Jamendo directory + autotagging.tsv
    jam_dir = tmp_path / "jamendo"
    _write_test_wav(jam_dir / "00" / "1000.wav", seconds=1.2)
    jam_tsv = tmp_path / "autotagging.tsv"
    jam_tsv.write_text(
        "TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n"
        "track_0001000\tartist_55\talbum_9\t00/1000.wav\t210.5\tmood/theme---energetic\n"
    )
    jam_recs = build_mtg_jamendo_manifest(jam_dir, tsv_path=jam_tsv)
    assert len(jam_recs) == 1
    assert jam_recs[0].track_id == "jamendo:track_0001000"
    jam_ds = MTGJamendoDataset(jam_recs, chunk_samples=SAMPLE_RATE, random_crop=False)
    assert jam_ds[0]["audio"].shape == (2, SAMPLE_RATE)


def test_embeddings_v2_teacher_dataset_and_tar_shards(tmp_path):
    v2_dir = tmp_path / "embeddings_v2"
    emb_dir = tmp_path / "embeddings"
    v2_dir.mkdir()
    emb_dir.mkdir()
    keys = ["track:1", "track:2"]
    (v2_dir / "keys.json").write_text(json.dumps(keys))
    np.save(v2_dir / "omar_temporal.npy", np.random.randn(2, 3, 6, 3, 1024).astype(np.float16))
    np.save(v2_dir / "omar_stems.npy", np.random.randn(2, 3, 4, 3, 1024).astype(np.float16))
    np.save(v2_dir / "stem_active.npy", np.ones((2, 3, 4), dtype=bool))
    np.save(v2_dir / "dynamics.npy", np.zeros((2, 3, 16), dtype=np.float16))
    np.savez(
        emb_dir / "library.npz",
        keys=np.array(keys),
        omar=np.zeros((2, 3, 3, 1024), dtype=np.float16),
        mulan=np.random.randn(2, 3, 512).astype(np.float16),
    )

    chunks = {}
    for tid in (1, 2):
        ps = []
        for s in range(3):
            p = tmp_path / f"t{tid}_s{s}.wav"
            _write_test_wav(p, seconds=1.1)
            ps.append(p)
        chunks[f"track:{tid}"] = ps

    ds = EmbeddingsV2TeacherDataset(v2_dir, emb_dir, chunks, chunk_samples=SAMPLE_RATE)
    assert len(ds) == 6  # 2 tracks x 3 sections
    s0 = ds[0]
    assert s0["audio"].shape == (2, SAMPLE_RATE)
    assert s0["teachers"]["omar_mix"].shape == (6, 3, 1024)
    assert s0["teachers"]["omar_stems"].shape == (4, 3, 1024)
    assert s0["teachers"]["stem_active"].shape == (4,)
    assert s0["teachers"]["mulan"].shape == (512,)

    # Pack into sequential tar shard and stream back
    t_npz = tmp_path / "teacher_1.npz"
    np.savez(
        t_npz,
        omar_mix=np.zeros((6, 3, 1024), dtype=np.float16),
        omar_stems=np.zeros((4, 3, 1024), dtype=np.float16),
        stem_active=np.ones((4,), dtype=np.float32),
        mulan=np.zeros((512,), dtype=np.float16),
        dynamics=np.zeros((16,), dtype=np.float16),
    )
    recs = [
        AudioTrackRecord("fma:000001", str(chunks["track:1"][0]), "fma_large", teacher_path=str(t_npz)),
        AudioTrackRecord("fma:000002", str(chunks["track:2"][0]), "fma_large", teacher_path=str(t_npz)),
    ]
    shards = pack_audio_teacher_shards(recs, tmp_path / "shards", items_per_shard=2)
    assert len(shards) == 1
    tar_ds = ShardedTarDistillDataset(shards, chunk_samples=SAMPLE_RATE)
    streamed = list(tar_ds)
    assert len(streamed) == 2
    assert streamed[0]["audio"].shape == (2, SAMPLE_RATE)
    assert streamed[0]["teachers"]["mulan"].shape == (512,)


def test_stage2_cf_pair_dataset_and_db_exclusion(tmp_path):
    db_p = tmp_path / "lib.db"
    con = connect(db_p)
    # 3 tracks by 3 distinct artists; link A <-> B and A <-> C via lb_similar_artists
    audio_map = {}
    for tid, art in ((1, "AlphaAct"), (2, "BetaAct"), (3, "HeldOutAct")):
        p = tmp_path / f"a{tid}.wav"
        _write_test_wav(p, seconds=1.1)
        audio_map[f"track:{tid}"] = p
        con.execute(
            "INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (tid, str(p), p.name, "f", art, f"Song{tid}", art.lower(), f"song{tid}"),
        )
    con.execute(
        "INSERT INTO lb_similar_artists (ref_mbid, ref_artist, sim_mbid, sim_artist, score) "
        "VALUES (?, ?, ?, ?, ?)",
        ("mb-1", "alphaact", "mb-2", "betaact", 100.0),
    )
    con.execute(
        "INSERT INTO lb_similar_artists (ref_mbid, ref_artist, sim_mbid, sim_artist, score) "
        "VALUES (?, ?, ?, ?, ?)",
        ("mb-1", "alphaact", "mb-3", "heldoutact", 90.0),
    )
    con.commit()
    con.close()

    pairs, _ = build_stage2_pairs_from_db(db_p, audio_map, exclude_artists={"HeldOutAct"})
    assert len(pairs) >= 1
    assert all("track:3" not in (pr.key_a, pr.key_b) for pr in pairs)

    ds = Stage2CFPairAudioDataset(
        pairs,
        audio_map,
        svd_by_key={k: np.ones(64, dtype=np.float32) for k in audio_map},
        chunk_samples=SAMPLE_RATE,
    )
    row = ds[0]
    assert row["audio_a"].shape == (2, SAMPLE_RATE)
    assert row["audio_b"].shape == (2, SAMPLE_RATE)
    assert row["svd_a"].shape == (64,)


# ---------------------------------------------------------------------------
# 5. Colab Training Driver Safety Invariants (ZERO Colab Calls)
# ---------------------------------------------------------------------------


def test_colab_train_safety_and_dry_run(tmp_path):
    tcfg = ColabTrainConfig(stage="stage1", tier="nano", session="eigenrhythm-p7", max_steps=100)
    plan = build_colab_train_plan(tcfg, tmp_path / "shards", tmp_path / "ckpts")
    assert plan["session"] == "eigenrhythm-p7"
    assert "never --all" in plan["cleanup_policy"]

    script = generate_remote_train_script(tcfg)
    compile(script, "<colab_train_worker>", "exec")
    assert "--all" not in script

    cfg = config_from_dict({}, tmp_path)
    dry = run_colab_encoder_train(cfg, tcfg, tmp_path / "shards", tmp_path / "ckpts", dry_run=True)
    assert dry["dry_run"] is True and dry["script_bytes"] > 500

    # Reject disallowed GPUs (T4, L4) and unsafe session names
    with pytest.raises(ValueError):
        ColabTrainConfig(gpus=("T4",)).validate()
    with pytest.raises(ValueError):
        ColabTrainConfig(gpus=("L4",)).validate()
    with pytest.raises(ValueError):
        ColabTrainConfig(session="--all").validate()
    with pytest.raises(ValueError):
        ColabTrainConfig(session="").validate()

    # Checkpoint finiteness verifier
    good_ck = tmp_path / "good.pt"
    torch.save({"step": 50, "stage": "stage1", "tier": "nano", "model": {"w": torch.ones(4)}}, good_ck)
    info = verify_checkpoint_finite(good_ck)
    assert info["ok"] is True and info["step"] == 50

    bad_ck = tmp_path / "bad.pt"
    torch.save({"step": 50, "model": {"w": torch.tensor([1.0, float("nan")])}}, bad_ck)
    with pytest.raises(RuntimeError):
        verify_checkpoint_finite(bad_ck)


# ---------------------------------------------------------------------------
# 6. Signed MaxSim & `find_tracks` Drop-in Compatibility + Compact INT8 Store
# ---------------------------------------------------------------------------


def test_signed_maxsim_and_find_cli_compatibility(tmp_path):
    torch.manual_seed(5)
    enc = EigenRhythmEncoderV1(_tiny_cfg(with_teacher_heads=False)).eval()
    maxsim = make_signed_maxsim_for_encoder_v1(n_sections=1, temporal_k=6, n_artists=4)

    # Encode 3 tracks -> convert to SignedMaxSim inputs -> verify forward + backward
    wav = torch.randn(3, 2, SAMPLE_RATE)
    with torch.no_grad():
        out = enc(wav, return_teacher=False)
    ms_in = to_signed_maxsim_inputs(
        out["stream_compact"],
        out["stem_active"],
        out["mulan_emb"],
        out["cf_emb"],
        out["dynamics_16"],
    )
    res = maxsim(**ms_in)
    assert res["score"].shape == (3,)
    assert res["h_surv"].shape == (3,)
    assert res["h_sticky"].shape == (3,)
    res["score"].sum().backward()

    # INT8 quantization round-trip fidelity (>0.999 cosine)
    x = out["stream_compact"].numpy()
    q, sc = quantize_int8_symmetric(x)
    x_hat = dequantize_int8_symmetric(q, sc)
    cos = float(np.sum(x * x_hat) / (np.linalg.norm(x) * np.linalg.norm(x_hat)))
    assert cos > 0.999

    # Compact storage footprint exact math
    fp_track = compute_storage_footprint(100_000, n_sections=1)
    assert fp_track["streams_bytes_per_track"] == 7680
    assert fp_track["streams_kib_per_track"] == 7.5
    assert fp_track["compression_ratio_vs_v2"] > 20.0

    # Pool 3 sections -> track_compact
    s3 = pool_sections_to_track_compact(
        np.repeat(out["stream_compact"][0:1].numpy(), 3, axis=0),
        np.repeat(out["stem_active"][0:1].numpy(), 3, axis=0),
        np.repeat(out["mulan_emb"][0:1].numpy(), 3, axis=0),
        np.repeat(out["cf_emb"][0:1].numpy(), 3, axis=0),
        np.repeat(out["dynamics_16"][0:1].numpy(), 3, axis=0),
        np.repeat(out["trajectory"][0:1].numpy(), 3, axis=0),
    )
    assert s3["stream_compact"].shape == (1, 5, 6, 256)

    # End-to-end `find_tracks` compatibility (--drums-like + --no-vocals + --vibe)!
    cfg = config_from_dict({"paths": {"db": str(tmp_path / "find.db")}}, tmp_path)
    con = connect(cfg.path("paths.db"))
    for cid, art, tit in (
        (1, "RefDrummer", "Breakbeat One"),
        (2, "InstrMatch", "Instrumental Groove"),
        (3, "VocalTrack", "Vocal Anthem"),
    ):
        con.execute(
            "INSERT INTO candidates (id, source, source_id, artist, title, bucket) "
            "VALUES (?, 'test', ?, ?, ?, 'outside')",
            (cid, f"src-{cid}", art, tit),
        )
        con.execute(
            "INSERT INTO scores (item_type, item_id, mean, std, best_section) VALUES ('candidate', ?, 0.5, 0.1, 0)",
            (cid,),
        )
    con.commit()
    con.close()

    # Craft deterministic embeddings: candidate:2 matches candidate:1's drums & has zero vocals; candidate:3 has loud vocals
    streams = np.zeros((3, 1, 5, 6, 256), dtype=np.float32)
    streams[0, 0, 1, :, 0] = 1.0  # ref drums along axis 0
    streams[1, 0, 1, :, 0] = 1.0  # match drums along axis 0
    streams[2, 0, 1, :, 1] = 1.0  # orthogonal drums
    streams[:, 0, 0, :, 2] = 1.0
    stem_act = np.array(
        [
            [[[1.0, 0.8, 0.7, 0.0]] * 6],  # ref: no vocals
            [[[1.0, 0.8, 0.7, 0.0]] * 6],  # match: no vocals
            [[[1.0, 0.8, 0.7, 0.95]] * 6], # vocal track: active vocals
        ],
        dtype=np.float32,
    )
    mulan = np.zeros((3, 1, 512), dtype=np.float32)
    mulan[:, 0, 0] = 1.0
    cf = np.zeros((3, 256), dtype=np.float32)
    cf[:, 0] = 1.0
    dyn = np.zeros((3, 1, 16), dtype=np.float32)
    dyn[0, 0, 4:8] = [0.45, 0.30, 0.25, 0.0]   # ref: instrumental
    dyn[1, 0, 4:8] = [0.45, 0.30, 0.25, 0.0]   # match: instrumental
    dyn[2, 0, 4:8] = [0.25, 0.20, 0.20, 0.35]  # vocal track: 35% vocal energy share
    traj = np.zeros((3, 1, 6), dtype=np.float32)

    store = EncoderV1Store.from_float_arrays(
        ["candidate:1", "candidate:2", "candidate:3"], streams, stem_act, mulan, cf, dyn, traj
    )
    store.save(tmp_path / "enc_v1_store")
    reloaded = EncoderV1Store.load(tmp_path / "enc_v1_store", mmap=False)

    found = find_tracks(
        cfg,
        drums_like="RefDrummer - Breakbeat One",
        no_vocals=True,
        vibe="punchy drums",
        store=reloaded,
        text_encoder=lambda _: np.eye(1, 512, dtype=np.float32),
    )
    assert found["total_matched"] == 1
    assert found["items"][0]["artist"] == "InstrMatch"


# ---------------------------------------------------------------------------
# 7. ONNX Export (FP32, FP16, Dynamic INT8) & Numerical Parity
# ---------------------------------------------------------------------------


def test_onnx_export_fp32_fp16_int8_parity_and_dynamic_batch(tmp_path):
    torch.manual_seed(11)
    model = EigenRhythmEncoderV1(_tiny_cfg(with_teacher_heads=True)).eval()
    chunk_n = SAMPLE_RATE * 3  # 3s clip (288 frames -> 48 tokens = 6 * 8) for ultra-fast CI parity test

    fp32_p = export_fp32_onnx(model, tmp_path / "tiny_fp32.onnx", chunk_samples=chunk_n)
    fp16_p = convert_fp32_to_fp16_weights_onnx(fp32_p, tmp_path / "tiny_fp16.onnx")
    int8_p = quantize_dynamic_int8_onnx(fp32_p, tmp_path / "tiny_int8.onnx")

    assert fp32_p.exists() and fp16_p.exists() and int8_p.exists()
    assert fp16_p.stat().st_size < fp32_p.stat().st_size
    assert int8_p.stat().st_size < fp32_p.stat().st_size

    # Verify v1.2 external-STFT graph contains ZERO STFT/DFT ops (Hexagon HTP static-shape native)
    import onnx

    proto = onnx.load(str(int8_p), load_external_data=False)
    op_types = {n.op_type for n in proto.graph.node}
    assert "STFT" not in op_types and "DFT" not in op_types

    gen = torch.Generator().manual_seed(123)
    x_b1 = torch.randn(1, 2, chunk_n, generator=gen)
    x_b2 = torch.randn(2, 2, chunk_n, generator=gen)

    p32 = verify_onnx_parity(model, fp32_p, test_audio=x_b1, min_cosine=0.999)
    p16 = verify_onnx_parity(model, fp16_p, test_audio=x_b1, min_cosine=0.999)
    p8 = verify_onnx_parity(model, int8_p, test_audio=x_b1, min_cosine=0.999)
    # Also verify dynamic batch B=2 on INT8 graph
    p8_b2 = verify_onnx_parity(model, int8_p, test_audio=x_b2, min_cosine=0.999)

    for rep, thresh in ((p32, 0.999), (p16, 0.999), (p8, 0.999), (p8_b2, 0.999)):
        assert set(rep.keys()) == set(ONNX_OUTPUT_NAMES)
        assert all(v["cosine"] >= thresh for v in rep.values())
        assert set(rep["cf_emb"]["mrl_cosines"].keys()) == {"d64", "d128", "d256"}
        assert all(c >= thresh for c in rep["cf_emb"]["mrl_cosines"].values())
