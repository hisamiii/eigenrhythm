"""Adversarial CPU mutant tests & read-only real-data smoke probes for Wave-5 audit (`12cc078b`) fixes."""

from __future__ import annotations

import io
import json
import sqlite3
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch


# ---------------------------------------------------------------------------
# Finding #1 (CRITICAL): Decoupled bench_p6 1k sampling & cache alignment
# ---------------------------------------------------------------------------


def test_audit5_finding1_sampling_decoupled_and_cache_alignment_mutants(tmp_path: Path) -> None:
    from eigenrhythm.bench.bench_1k_p6 import (
        compute_projector_cache_fingerprint,
        load_validated_projector_cache,
        sample_stratified_1k_users,
        write_filtered_external_train_npz,
    )
    from eigenrhythm.bench.eval_harness import verify_p6_cache_alignment
    from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids

    # Synthetic 20-user corpus where user 0 has 12 raw artists (tracks 0..11 + repeat tracks),
    # and canonicalization merges raw artists 0 & 1 -> 11 canonical artists (< min_artists=12)!
    # Raw sampling MUST still select the exact same users regardless of canonical override,
    # while canonical artist-disjointness is enforced strictly POST-SAMPLING.
    n_tracks = 40
    raw_arts = np.arange(n_tracks, dtype=np.int64)
    # Merge artist 0 & 1 (via shared MBID) and artist 2 & 3 (via shared MBID)
    mbids = ["mbid-01", "mbid-01", "mbid-23", "mbid-23"] + [None] * (n_tracks - 4)
    canon_arts = canonicalize_entity_artist_ids(raw_arts, artist_mbids=mbids)
    assert int(canon_arts[0]) == int(canon_arts[1])
    assert int(canon_arts[2]) == int(canon_arts[3])

    t_ptr = [0]
    t_idx_parts: list[np.ndarray] = []
    t_cnt_parts: list[np.ndarray] = []
    for u in range(20):
        # 26 tracks per user: user 0 has exactly 12 unique raw artists (0..11) -> 10 after merge (< 12!)
        if u == 0:
            idxs = np.array([i % 12 for i in range(26)], dtype=np.int32)
        else:
            start = (u % 10)
            idxs = np.array([start + (i % 15) for i in range(26)], dtype=np.int32)
        cnts = np.ones(26, dtype=np.int32) * 2
        t_idx_parts.append(idxs)
        t_cnt_parts.append(cnts)
        t_ptr.append(t_ptr[-1] + 26)

    ext_p = tmp_path / "ext_syn.npz"
    np.savez_compressed(
        ext_p,
        t_ptr=np.asarray(t_ptr, dtype=np.int64),
        t_idx=np.concatenate(t_idx_parts),
        t_cnt=np.concatenate(t_cnt_parts),
        track_artist_id=raw_arts.astype(np.int32),
        meta_json=np.frombuffer(json.dumps({"excluded_corpus_users": 0}).encode("utf-8"), dtype=np.uint8),
    )

    held_r6 = np.array([0], dtype=np.int64)
    ev_raw, ids_raw, _ = sample_stratified_1k_users(
        ext_p,
        held_r6,
        n_light=8,
        n_medium=0,
        n_heavy_mid=0,
        n_heavy_super=0,
        min_tracks=25,
        min_artists=12,
        seed=2026,
    )
    ev_can, ids_can, _ = sample_stratified_1k_users(
        ext_p,
        held_r6,
        n_light=8,
        n_medium=0,
        n_heavy_mid=0,
        n_heavy_super=0,
        min_tracks=25,
        min_artists=12,
        seed=2026,
        track_artist_id_override=canon_arts,
    )

    # 1) User selection & c_train_items MUST be 100% invariant to canonical artist override!
    assert np.array_equal(ids_raw, ids_can), "Canonical override shifted sampled eval_orig_ids!"
    for ur, uc in zip(ev_raw, ev_can):
        assert np.array_equal(ur["c_train_items"][0], uc["c_train_items"][0])
        # Post-sampling canonical disjointness MUST hold strictly
        assert uc["c_seen_artists"].isdisjoint(uc["c_held_artists"])
        for t in uc["c_test_tracks"]:
            assert int(canon_arts[t]) not in uc["c_seen_artists"]
        # R6 sibling track 1 (canonical sibling of held_r6 track 0) MUST be stripped from r6_train_items
        r6_tr = set(uc["r6_train_items"][0].tolist())
        assert 0 not in r6_tr and 1 not in r6_tr

    # 2) write_filtered_external_train_npz preserves raw_track_artist_id alongside canonical track_artist_id
    tr_p = tmp_path / "ext_train.npz"
    write_filtered_external_train_npz(ext_p, ids_can, tr_p, track_artist_id_override=canon_arts)
    with np.load(tr_p, allow_pickle=False) as dtr:
        assert "raw_track_artist_id" in dtr.files
        assert np.array_equal(dtr["raw_track_artist_id"], raw_arts)
        assert int(dtr["track_artist_id"][0]) == int(dtr["track_artist_id"][1])

    # 3) verify_p6_cache_alignment passes on aligned cache and FAILS CLOSED on mutated/misaligned caches
    s1_ok = {"base_s1_eval": np.zeros((len(ev_can), n_tracks), dtype=np.float32)}
    c_te_ok = np.zeros((len(ev_can), 5), dtype=np.int32)
    h_idx_ok = np.zeros((len(ev_can), 4), dtype=np.int32)
    h_msk_ok = np.zeros((len(ev_can), 4), dtype=bool)
    for ui, u in enumerate(ev_can):
        tr_set = set(u["c_train_items"][0].tolist())
        unseen = [t for t in range(n_tracks) if t not in tr_set][:5]
        c_te_ok[ui] = unseen
        tr_list = sorted(tr_set)[:4]
        h_idx_ok[ui, : len(tr_list)] = tr_list
        h_msk_ok[ui, : len(tr_list)] = True
    s2_ok = {"C_te": c_te_ok, "h_te_idx": h_idx_ok, "h_te_mask": h_msk_ok}
    verify_p6_cache_alignment(ev_can, ids_can, s1_ok, s2_ok, ext_40k_eval_orig_ids=ids_can)

    # Mutant A: shifted C_te contains a c_train_items track -> MUST raise ValueError
    c_te_bad = c_te_ok.copy()
    c_te_bad[0, 0] = int(ev_can[0]["c_train_items"][0][0])
    with pytest.raises(ValueError, match="c_train_items inside C_te"):
        verify_p6_cache_alignment(ev_can, ids_can, s1_ok, {**s2_ok, "C_te": c_te_bad})

    # Mutant B: h_te_idx history item not in c_train_items -> MUST raise ValueError
    h_idx_bad = h_idx_ok.copy()
    h_idx_bad[0, 0] = int(c_te_ok[0, 0])
    with pytest.raises(ValueError, match="h_te_idx outside c_train_items"):
        verify_p6_cache_alignment(ev_can, ids_can, s1_ok, {**s2_ok, "h_te_idx": h_idx_bad})

    # Mutant C: mismatched ext_40k_eval_orig_ids -> MUST raise ValueError
    with pytest.raises(ValueError, match="eval_orig_ids"):
        verify_p6_cache_alignment(ev_can, ids_can, s1_ok, s2_ok, ext_40k_eval_orig_ids=ids_can + 1)

    # 4) load_validated_projector_cache rejects legacy/unfingerprinted & mismatched caches
    val_ids = np.array([10, 11, 12], dtype=np.int64)
    fp = compute_projector_cache_fingerprint(ids_can, val_ids, canon_arts, held_r6)
    proj_p = tmp_path / "projectors_1k_val_disjoint.npz"
    dummy_arrs = {
        k: np.zeros((n_tracks, 4), dtype=np.float16)
        for k in (
            "cf_c2_main_s", "cf_c2_main_m", "cf_c2_r6_s", "cf_c2_r6_m",
            "cf_p6e_main_s", "cf_p6e_main_m", "cf_p6e_r6_s", "cf_p6e_r6_m",
        )
    }
    # Legacy cache without provenance -> rejected (None)
    np.savez_compressed(proj_p, **dummy_arrs)
    assert load_validated_projector_cache(
        proj_p, expected_fp=fp, expected_eval_orig_ids=ids_can, expected_val_user_ids=val_ids
    ) is None

    # Valid cache with provenance -> loaded
    np.savez_compressed(
        proj_p,
        **dummy_arrs,
        eval_orig_ids=ids_can,
        val_user_ids=val_ids,
        split_artist_fp=np.frombuffer(fp.encode("utf-8"), dtype=np.uint8),
    )
    loaded = load_validated_projector_cache(
        proj_p, expected_fp=fp, expected_eval_orig_ids=ids_can, expected_val_user_ids=val_ids
    )
    assert loaded is not None and loaded["cf_c2_main_s"].shape == (n_tracks, 4)

    # Mutated artist fingerprint -> rejected (None)
    fp_mut = compute_projector_cache_fingerprint(ids_can, val_ids, raw_arts, held_r6)
    assert load_validated_projector_cache(
        proj_p, expected_fp=fp_mut, expected_eval_orig_ids=ids_can, expected_val_user_ids=val_ids
    ) is None


def test_audit5_finding1_live_ro_p6_alignment_and_val_disjointness() -> None:
    """Real read-only probe on `data/bench_p6`: 1000/1000 aligned, 0/1000 train in C_te, 0/600 val/test overlap."""
    from eigenrhythm.bench.bench_1k_p6 import load_catalog_meta_and_genres, sample_stratified_1k_users
    from eigenrhythm.bench.eval_harness import load_p6_context
    from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids, load_fast_pack
    from eigenrhythm.model.phase8_wave2 import resolve_data_dir

    dd = resolve_data_dir(None)
    bdir = dd / "bench_p6"
    if not (
        (bdir / "external_lb_100k.npz").exists()
        and (bdir / "bench_1k_cache" / "ext_lb_train_40k.npz").exists()
        and (dd / "phase8_wave2" / "p6_s2_cache.npz").exists()
    ):
        pytest.skip("local read-only bench_p6 caches unavailable")

    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _, _ = load_catalog_meta_and_genres(bdir)
    can_arts = canonicalize_entity_artist_ids(
        np.asarray(pack.track_artist_id, dtype=np.int64),
        artist_mbids=[m.get("artist_mbid") for m in cat_meta],
        deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
    )
    _, ids_raw, _ = sample_stratified_1k_users(bdir / "external_lb_100k.npz", pack.held_r6_indices, seed=2026)
    ctx = load_p6_context(dd)  # runs verify_p6_cache_alignment internally!
    assert np.array_equal(ctx["eval_orig_ids"], ids_raw)
    assert np.array_equal(ctx["arts"], can_arts)

    n_train_in_cte = sum(
        1
        for ui, u in enumerate(ctx["eval_users"])
        if set(u["c_train_items"][0].tolist()) & set(ctx["cand_indices"][ui].tolist())
    )
    assert n_train_in_cte == 0

    # Verify eval_bridge 600 val users have 0/600 overlap with 1,000 test users
    ext_val_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    _, val_local_ids, _ = sample_stratified_1k_users(
        ext_val_npz,
        pack.held_r6_indices,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=9001,
        track_artist_id_override=can_arts,
    )
    with np.load(ext_val_npz, allow_pickle=False) as zv:
        val_orig_ids = zv["train_orig_ids"][val_local_ids]
    assert set(val_orig_ids.tolist()).isdisjoint(set(ctx["eval_orig_ids"].tolist()))


# ---------------------------------------------------------------------------
# Finding #2 (HIGH): needle_100k CPU 3D STFT batching + contiguous_energy_bands
# ---------------------------------------------------------------------------


def test_audit5_finding2_needle_100k_cpu_stft_shape_and_contiguous_bands(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from eigenrhythm.bench.needle_100k import SAMPLE_RATE, extract_tar_shards_embeddings_torch
    from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend

    # Build a synthetic tar shard with two 3 kHz stereo WAV/OGG clips (inside legacy 2.5-4 kHz gap!)
    t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / float(SAMPLE_RATE)
    wav_l = 0.25 * np.sin(2.0 * np.pi * 3000.0 * t)
    wav_r = 0.20 * np.sin(2.0 * np.pi * 3000.0 * t + 0.4)
    stereo = np.stack([wav_l, wav_r], axis=1)  # (T, 2)

    shard_p = tmp_path / "shard_000.tar"
    manifest_p = tmp_path / "manifest.jsonl"
    manifest_rows = []
    with tarfile.open(shard_p, "w") as tf:
        for tid in ("trk_a", "trk_b"):
            buf = io.BytesIO()
            sf.write(buf, stereo, SAMPLE_RATE, format="WAV", subtype="PCM_16")
            raw = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{tid}.opus")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
            manifest_rows.append({"shard": shard_p.name, "arcname": f"{tid}.opus", "track_id": tid})
    manifest_p.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    class _SpyEncoder(torch.nn.Module):
        def __init__(self, contiguous: bool) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(contiguous_energy_bands=contiguous)
            self.frontend = StereoMultiResFrontend(contiguous_energy_bands=contiguous)
            self.mert_head = torch.nn.Identity()
            self.captured_feats: list[torch.Tensor] = []
            self.captured_aux: list[torch.Tensor] = []

        def forward_features(self, feats: torch.Tensor, aux: torch.Tensor, return_teacher: bool = False):
            del return_teacher
            assert feats.ndim == 3 and feats.shape[1] == 240, f"Expected 3D (B, 240, T), got {tuple(feats.shape)}"
            assert aux.ndim == 3 and aux.shape[2] == 4, f"Expected 3D (B, T, 4), got {tuple(aux.shape)}"
            self.captured_feats.append(feats.detach().cpu().clone())
            self.captured_aux.append(aux.detach().cpu().clone())
            b = feats.shape[0]
            return {
                "cf_emb": torch.ones((b, 8), dtype=torch.float32),
                "clap2_emb": torch.ones((b, 8), dtype=torch.float32),
                "mulan_emb": torch.ones((b, 8), dtype=torch.float32),
                "mert_emb": torch.ones((b, 8), dtype=torch.float32),
                "stream_compact": torch.ones((b, 5, 2, 4), dtype=torch.float32),
                "stem_active": torch.ones((b, 2, 4), dtype=torch.float32),
                "dynamics_16": torch.ones((b, 16), dtype=torch.float32),
                "trajectory": torch.ones((b, 4), dtype=torch.float32),
            }

    m_contig = _SpyEncoder(contiguous=True)
    m_legacy = _SpyEncoder(contiguous=False)
    out_c = tmp_path / "out_contig.npz"
    out_l = tmp_path / "out_legacy.npz"
    extract_tar_shards_embeddings_torch(
        m_contig, [shard_p], manifest_p, out_npz=out_c, device="cpu", batch_size=2, n_chunks=1, num_workers=1
    )
    extract_tar_shards_embeddings_torch(
        m_legacy, [shard_p], manifest_p, out_npz=out_l, device="cpu", batch_size=2, n_chunks=1, num_workers=1
    )

    # Compare CPU numpy features extracted by needle_100k against PyTorch StereoMultiResFrontend(contiguous=True)
    # on the exact decoded 3 kHz stereo waveform!
    from eigenrhythm.bench.needle_100k import _decode_opus_bytes_to_chunks

    buf = io.BytesIO()
    sf.write(buf, stereo, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    dec = _decode_opus_bytes_to_chunks(buf.getvalue(), n_chunks=1)  # (1, 2, CHUNK_SAMPLES)
    with torch.no_grad():
        ref_feats_contig, _ = m_contig.frontend(torch.from_numpy(dec))
    got_contig = m_contig.captured_feats[0][:1]
    got_legacy = m_legacy.captured_feats[0][:1]

    diff_contig = float((got_contig - ref_feats_contig).abs().max().item())
    diff_legacy_vs_contig = float((got_legacy - ref_feats_contig).abs().max().item())
    assert diff_contig < 1e-2, f"v2.2 contiguous_energy_bands parity failed: max_abs={diff_contig}"
    assert diff_legacy_vs_contig > 1.0, (
        f"Expected legacy 2.5-4 kHz gap to diverge on 3 kHz tone (>1.0), got {diff_legacy_vs_contig}"
    )
    with np.load(out_c, allow_pickle=False) as d:
        assert d["cf_emb"].shape == (2, 1, 8)
        assert np.isfinite(d["cf_emb"]).all()


# ---------------------------------------------------------------------------
# Finding #3 (HIGH): data_packer single-source-of-truth textnorm parity
# ---------------------------------------------------------------------------


def test_audit5_finding3_data_packer_closes_all_5_textnorm_leakage_bypasses() -> None:
    from eigenrhythm.taste_xfmr.data_packer import ZeroLeakageBlocklist

    bypasses = [
        ("Official髭男dism", None, "Official Hige Dandism", "Pretender"),
        ("ブレッド", None, "ﾌﾞﾚｯﾄﾞ", "Track"),
        ("I A M", None, "IAM", "Track"),
        ("Guðrún", None, "Gudrun", "Track"),
        ("Burial", None, "Random Artist", "Some Track (Burial Remix)"),
        ("Bob Marley", None, "Bob Marley & The Wailers", "Three Little Birds"),
    ]
    for blocked_artist, blocked_title, probe_artist, probe_title in bypasses:
        bl = ZeroLeakageBlocklist()
        bl.add_blocked_track(artist=blocked_artist, title=blocked_title)
        blocked, reason = bl.is_track_blocked(artist=probe_artist, title=probe_title)
        assert blocked is True, (
            f"data_packer bypass detected: blocked=({blocked_artist!r}, {blocked_title!r}) "
            f"missed probe=({probe_artist!r}, {probe_title!r})"
        )
        assert reason

    # Negative mutant: unrelated clean artist & 2-char initial guard MUST NOT false-positive
    bl_clean = ZeroLeakageBlocklist()
    bl_clean.add_blocked_track(artist="Burial")
    bl_clean.add_blocked_track(artist="Jo")
    assert bl_clean.is_track_blocked(artist="Radiohead", title="Idioteque")[0] is False
    assert bl_clean.is_track_blocked(artist="DJ Shadow", title="Midnight")[0] is False


# ---------------------------------------------------------------------------
# Finding #4 (MEDIUM): whitener_per_slot wiring + stage2_best ema_applied
# ---------------------------------------------------------------------------


def test_audit5_finding4_whitener_per_slot_and_stage2_best_ema_metadata(tmp_path: Path) -> None:
    from eigenrhythm.encoder_v2.distill import TeacherZCAWhitener
    from scripts.w3_train_worker import TrainV2Config, fit_stage1_teacher_whitener

    # 1) Backward compatibility: default is False for both v2.1 and v2.2
    assert TrainV2Config().whitener_per_slot is False
    assert TrainV2Config.v22_defaults().whitener_per_slot is False
    assert TrainV2Config.v22_defaults(whitener_per_slot=True).whitener_per_slot is True

    # 2) fit_stage1_teacher_whitener forwards per_slot=True to TeacherZCAWhitener
    rng = np.random.default_rng(17)
    n, s_slots, d = 64, 4, 12
    # Give each slot a distinct mean shift so per-slot vs pooled stats are provably different
    slot_means = np.arange(s_slots, dtype=np.float32)[:, None] * 5.0
    omar_mix_g = rng.standard_normal((n, s_slots, d)).astype(np.float32) + slot_means[None, :, :]
    dynamics = np.zeros((n, 16), dtype=np.float32)
    dynamics[:, 8] = rng.uniform(-0.6, -0.1, size=n).astype(np.float32)

    class _FakeShardIndex:
        array_keys = ("omar_mix_g", "valid_omar_mix", "dynamics", "valid_dynamics")

        def gather_numpy(self, key: str, ids: list[int]) -> np.ndarray:
            idx = np.asarray(ids, dtype=np.int64)
            if key == "omar_mix_g":
                return omar_mix_g[idx]
            if key in ("valid_omar_mix", "valid_dynamics"):
                return np.ones(len(idx), dtype=bool)
            if key == "dynamics":
                return dynamics[idx]
            raise KeyError(key)

    w_per_slot = fit_stage1_teacher_whitener(
        _FakeShardIndex(),
        list(range(48)),
        val_indices=list(range(48, 64)),
        keys=("omar_mix_g",),
        whitener_mode="zca",
        remove_loudness_pc=True,
        per_slot=True,
    )
    w_pooled = fit_stage1_teacher_whitener(
        _FakeShardIndex(),
        list(range(48)),
        val_indices=list(range(48, 64)),
        keys=("omar_mix_g",),
        whitener_mode="zca",
        remove_loudness_pc=True,
        per_slot=False,
    )
    assert isinstance(w_per_slot, TeacherZCAWhitener) and w_per_slot.per_slot is True
    assert isinstance(w_pooled, TeacherZCAWhitener) and w_pooled.per_slot is False
    assert w_per_slot.stats["omar_mix_g"]["mean"].shape == (s_slots, d)
    assert w_pooled.stats["omar_mix_g"]["mean"].shape == (d,)

    # Round-trip save/load preserves per_slot=True
    wp = w_per_slot.save(tmp_path / "whitener_ps.npz")
    reloaded = TeacherZCAWhitener.load(wp)
    assert reloaded.per_slot is True
    assert reloaded.stats["omar_mix_g"]["mean"].shape == (s_slots, d)

    # 3) Verify post-EMA stage2_best call passes ema_applied_override=True in w3_train_worker.py
    src = Path("scripts/w3_train_worker.py").read_text(encoding="utf-8")
    assert "ema_applied_override=True" in src
    assert "ema_applied_override: bool | None = None" in src


# ---------------------------------------------------------------------------
# Finding #5 (MEDIUM): compute_chunk_dynamics silence & zero-padding invariance
# ---------------------------------------------------------------------------


def test_audit5_finding5_compute_chunk_dynamics_silence_and_padding_invariance() -> None:
    from eigenrhythm.audio.encoders_v2 import compute_chunk_dynamics

    sr = 24_000
    t_10s = 10 * sr
    t_15s = 15 * sr

    # 1) Pure silence mutant: spectral descriptors MUST be 0.0 and stem_active MUST be all-False!
    zero_mix = torch.zeros((1, t_10s), dtype=torch.float32)
    zero_stems = torch.zeros((1, 4, t_10s), dtype=torch.float32)
    dyn_z, act_z = compute_chunk_dynamics(zero_mix, zero_stems, sr=sr)
    assert torch.isfinite(dyn_z).all()
    assert not bool(act_z.any().item()), f"Pure silence marked a stem active: {act_z.tolist()}"
    assert float(dyn_z[0, 12:16].abs().max().item()) == 0.0, (
        f"Pure silence produced bogus spectral targets: {dyn_z[0, 12:16].tolist()}"
    )

    # 2) Zero-padding invariance mutant: 10s 440 Hz tone vs 10s tone + 5s zero padding
    t = torch.arange(t_10s, dtype=torch.float32) / float(sr)
    tone_10s = (0.25 * torch.sin(2.0 * np.pi * 440.0 * t)).unsqueeze(0)
    tone_15s = torch.cat([tone_10s, torch.zeros((1, t_15s - t_10s), dtype=torch.float32)], dim=-1)
    stems_10s = torch.zeros((1, 4, t_10s), dtype=torch.float32)
    stems_10s[:, 2, :] = tone_10s  # "other" stem carries the tone
    stems_15s = torch.zeros((1, 4, t_15s), dtype=torch.float32)
    stems_15s[:, 2, :t_10s] = tone_10s

    dyn_10, act_10 = compute_chunk_dynamics(tone_10s, stems_10s, sr=sr)
    dyn_15, act_15 = compute_chunk_dynamics(tone_15s, stems_15s, sr=sr)
    spec_diff = (dyn_10[0, 12:16] - dyn_15[0, 12:16]).abs()
    assert float(spec_diff.max().item()) < 0.015, (
        f"Zero-padding shifted spectral targets: 10s={dyn_10[0, 12:16].tolist()}, "
        f"15s={dyn_15[0, 12:16].tolist()}"
    )
    assert bool(act_10[0, 2].item()) is True and bool(act_15[0, 2].item()) is True

    # 3) Non-silent fallback still activates loudest stem when all stems fall below rel_rms_thresh
    quiet_stems = torch.full((1, 4, t_10s), 0.002, dtype=torch.float32)
    quiet_stems[:, 3, :] = 0.004  # vocals loudest, still < 0.08 * mix_rms
    _, act_fb = compute_chunk_dynamics(tone_10s, quiet_stems, sr=sr)
    assert act_fb[0].tolist() == [False, False, False, True]


# ---------------------------------------------------------------------------
# Finding #6 (MEDIUM): compute_whitened_atypicality silence_db unit contract
# ---------------------------------------------------------------------------


def test_audit5_finding6_whitened_atypicality_silence_db_unit_contract() -> None:
    from eigenrhythm.model.phase8_wave1 import compute_whitened_atypicality

    rng = np.random.default_rng(42)
    n_ok = 80
    emb = rng.standard_normal((n_ok + 1, 32)).astype(np.float32)
    # Last row is a silent outlier (-60 dB = -1.0 in dynamics[:, 8] units) with 25x off-manifold norm
    emb[-1] = rng.standard_normal(32).astype(np.float32) * 25.0

    # 1) Normalized dynamics[:, 8] in [-1.0, 0.0] with default silence_db=-50.0 (raw dB)
    mix_norm = np.concatenate([rng.uniform(-0.35, -0.08, size=n_ok), np.array([-1.0])]).astype(np.float32)
    z_default, _ = compute_whitened_atypicality(emb, mix_db=mix_norm, k=16, silence_db=-50.0, seed=7)
    z_explicit, _ = compute_whitened_atypicality(emb, mix_db=mix_norm, k=16, silence_db=-50.0 / 60.0, seed=7)
    assert np.isfinite(z_default).all()
    assert abs(float(z_default[-1])) < 0.35, f"Silent outlier was NOT gated! z_atyp[-1]={z_default[-1]}"
    assert float(np.max(np.abs(z_default - z_explicit))) < 1e-6

    # 2) Raw dB mix_db in [-60.0, 0.0] with silence_db=-50.0 ALSO gates the -60 dB outlier
    mix_raw_db = mix_norm * 60.0
    z_raw, _ = compute_whitened_atypicality(emb, mix_db=mix_raw_db, k=16, silence_db=-50.0, seed=7)
    assert float(np.max(np.abs(z_raw - z_default))) < 1e-6

    # 3) NaN in mix_db is gated safely without non-finite outputs
    mix_nan = mix_norm.copy()
    mix_nan[-1] = np.nan
    z_nan, _ = compute_whitened_atypicality(emb, mix_db=mix_nan, k=16, silence_db=-50.0, seed=7)
    assert np.isfinite(z_nan).all()
    assert abs(float(z_nan[-1])) < 0.35


# ---------------------------------------------------------------------------
# Finding #7 (MEDIUM): HeardIndex recomputes stale DB norm_artist/norm_title
# ---------------------------------------------------------------------------


def test_audit5_finding7_heard_index_recomputes_stale_db_norms(tmp_path: Path) -> None:
    from eigenrhythm.harvest.previews import HeardIndex
    from eigenrhythm.model.phase8_wave2 import resolve_data_dir

    db_p = tmp_path / "stale_norms.sqlite"
    con = sqlite3.connect(db_p)
    con.executescript(
        """
        CREATE TABLE tracks (artist TEXT, album_artist TEXT, title TEXT);
        CREATE TABLE ytm_plays (artist TEXT, norm_artist TEXT, norm_title TEXT, title TEXT, is_music INT);
        CREATE TABLE lastfm_scrobbles (artist TEXT, norm_artist TEXT, norm_title TEXT, title TEXT);
        CREATE TABLE spotify_plays (artist TEXT, norm_artist TEXT, norm_title TEXT, title TEXT);
        CREATE TABLE listenbrainz_listens (artist TEXT, norm_artist TEXT, norm_title TEXT, title TEXT);
        """
    )
    # Stale DB norms disagreeing with current textnorm.py across all 4 history tables
    con.execute(
        "INSERT INTO ytm_plays VALUES (?, ?, ?, ?, 1)",
        ("ﾌﾞﾚｯﾄﾞ - Topic", "stale_wrong_artist", "stale wrong title 2020 remaster", "Bread Song (2020 Remaster)"),
    )
    con.execute(
        "INSERT INTO lastfm_scrobbles VALUES (?, ?, ?, ?)",
        ("The Weeknd", "the weeknd", "blinding lights official video", "Blinding Lights (Official Video)"),
    )
    con.execute(
        "INSERT INTO spotify_plays VALUES (?, ?, ?, ?)",
        ("Beyoncé", "beyonc", "halo remastered 2012", "Halo (Remastered 2012)"),
    )
    con.execute(
        "INSERT INTO listenbrainz_listens VALUES (?, ?, ?, ?)",
        ("Mötley Crüe", "mtley cre", "kickstart my heart 2011 remastered version", "Kickstart My Heart (2011 Remastered Version)"),
    )
    # Fallback row where raw artist/title are empty -> must still use stored norm_artist/norm_title
    con.execute(
        "INSERT INTO lastfm_scrobbles VALUES (?, ?, ?, ?)",
        ("", "fallback artist", "fallback song", ""),
    )
    con.commit()
    con.close()

    con_ro = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True)
    con_ro.row_factory = sqlite3.Row
    try:
        hi = HeardIndex(con_ro)
    finally:
        con_ro.close()

    assert hi.heard("ブレッド", "Bread Song") is True
    assert hi.is_known_artist("ブレッド") is True
    assert hi.heard("Weeknd", "Blinding Lights") is True
    assert hi.heard("Beyonce", "Halo") is True
    assert hi.heard("Motley Crue", "Kickstart My Heart") is True
    assert hi.heard("Fallback Artist", "Fallback Song") is True
    # Negative mutant: unheard artist/title must return False
    assert hi.heard("Completely Unknown Artist", "Brand New Unheard Song") is False

    # Real read-only smoke probe on local data/library.db (when present, opened ?mode=ro)
    lib_db = resolve_data_dir(None) / "library.db"
    if lib_db.exists():
        con_lib = sqlite3.connect(f"file:{lib_db}?mode=ro", uri=True)
        con_lib.row_factory = sqlite3.Row
        try:
            hi_lib = HeardIndex(con_lib)
            # Pick a real ytm_plays row whose stored norm_artist disagreed with current norm_artist(artist)
            from eigenrhythm.textnorm import norm_artist, norm_title

            stale_row = None
            for r in con_lib.execute(
                "SELECT artist, norm_artist, title, norm_title FROM ytm_plays WHERE is_music > 0 LIMIT 2000"
            ):
                ra, rt = str(r["artist"] or ""), str(r["title"] or "")
                if ra.strip() and rt.strip() and norm_artist(ra) and norm_title(rt):
                    if norm_artist(ra) != str(r["norm_artist"] or "") or norm_title(rt) != str(r["norm_title"] or ""):
                        stale_row = (ra, rt)
                        break
            if stale_row is not None:
                assert hi_lib.heard(stale_row[0], stale_row[1]) is True
        finally:
            con_lib.close()
