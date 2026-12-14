"""Unit and failing-mutant tests for the Tier-2 academic & cold-start suite (#546).

Verifies:
  1. Deterministic splits and exact SHA-256 hash stability across reloads
     (MagnaTagATune official 12/1/3, MTG-Jamendo split-0, Spotify MPD disjoint split).
  2. Strict zero train/val/test user, clip, track, and artist overlap plus
     100% disjointness from Wave 3 Spotify MPD slices and Jamendo shards 00..19.
  3. Failing-mutant leakage rejection across all eval_harness hard gates:
     - Wave 3 MPD slice and PID overlap mutants
     - Train/test clip, artist, and user overlap mutants
     - Leaky scaler/popularity fitting over held-out partitions (Gate 1)
     - Unnormalized depth-inflated LOO artist coherence (`W1-BUG-2`, Gate 2)
     - Random/noise embeddings and `param=0` placebo matching candidate (Gate 3)
  4. Plug-in hooks (`--embeddings-npz` and `--encoder-onnx`) end-to-end.
"""

from __future__ import annotations

import csv
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from eigenrhythm.bench.academic_suite import (
    DISJOINT_MPD_SLICES_100,
    JAMENDO_TRAIN_USED_SHARDS,
    WAVE3_MPD_SLICES_100,
    CallableRankerPlugin,
    eval_external_coldstart_plugin,
    evaluate_audio_linear_probe,
    extract_embeddings_from_onnx,
    is_wave3_mpd_pid,
    is_wave3_mpd_slice,
    load_embeddings_npz,
    load_jamendo_split0,
    load_mtt_official_split,
    partition_user_artists_deterministic,
    verify_mpd_disjointness,
    verify_zero_split_overlap,
    verify_zero_within_user_artist_overlap,
)
from eigenrhythm.bench.eval_harness import (
    HardGateViolation,
    assert_beats_placebo_and_null,
    assert_depth_variance_flat,
    assert_zero_leakage,
)
from eigenrhythm.model.unified_v3 import combine_track_and_artist_coherence


# ---------------------------------------------------------------------------
# 1. Spotify MPD Disjointness & Split Determinism
# ---------------------------------------------------------------------------


def test_mpd_wave3_and_disjoint_slice_sets_are_strictly_disjoint() -> None:
    assert len(WAVE3_MPD_SLICES_100) == 100
    assert len(DISJOINT_MPD_SLICES_100) == 100
    assert set(WAVE3_MPD_SLICES_100).isdisjoint(set(DISJOINT_MPD_SLICES_100))

    rep = verify_mpd_disjointness(DISJOINT_MPD_SLICES_100, [189000, 19550, 99999, 199999])
    assert rep["passed"] is True
    assert rep["wave3_slice_overlap"] == 0
    assert rep["wave3_pid_overlap"] == 0

    # Wave 3 boundary checks
    assert is_wave3_mpd_slice("data/mpd.slice.0-999.json") is True
    assert is_wave3_mpd_slice("data/mpd.slice.188000-188999.json") is True
    assert is_wave3_mpd_slice("data/mpd.slice.189000-189999.json") is False
    assert is_wave3_mpd_pid(0) is True
    assert is_wave3_mpd_pid(188999) is True
    assert is_wave3_mpd_pid(189000) is False
    assert is_wave3_mpd_pid(2500) is False


def test_mutant_mpd_wave3_slice_overlap_rejected() -> None:
    mutant_slices = list(DISJOINT_MPD_SLICES_100[:5]) + ["data/mpd.slice.100000-100999.json"]
    with pytest.raises(HardGateViolation, match="Wave 3 training slices"):
        verify_mpd_disjointness(mutant_slices)


def test_mutant_mpd_wave3_pid_overlap_rejected() -> None:
    with pytest.raises(HardGateViolation, match="Wave 3 training ranges"):
        verify_mpd_disjointness(DISJOINT_MPD_SLICES_100[:2], pids=[189001, 10042, 19500])


def test_within_user_artist_partition_is_deterministic_and_disjoint() -> None:
    arts = np.array([i // 2 for i in range(40)], dtype=np.int64)
    tracks = list(range(24))  # 12 distinct artists
    u1 = partition_user_artists_deterministic(189123, tracks, arts)
    u2 = partition_user_artists_deterministic(189123, list(reversed(tracks)), arts)
    assert u1 is not None and u2 is not None
    assert np.array_equal(u1["seed_artists"], u2["seed_artists"])
    assert np.array_equal(u1["target_artists"], u2["target_artists"])
    assert np.array_equal(u1["seed_tracks"], u2["seed_tracks"])
    assert np.array_equal(u1["target_tracks"], u2["target_tracks"])
    assert verify_zero_within_user_artist_overlap([u1])["passed"] is True


def test_mutant_within_user_artist_leakage_rejected() -> None:
    leaky_user = {
        "pid": 189999,
        "seed_artists": np.array([1, 2, 3, 4, 5]),
        "target_artists": np.array([5, 6, 7]),  # artist 5 leaks!
    }
    with pytest.raises(HardGateViolation, match="Within-user artist leakage"):
        verify_zero_within_user_artist_overlap([leaky_user])


def test_mutant_split_overlap_rejected() -> None:
    assert verify_zero_split_overlap([1, 2], [3, 4], [5, 6], label="users")["passed"] is True
    with pytest.raises(HardGateViolation, match="Split overlap"):
        verify_zero_split_overlap([1, 2, 5], [3, 4], [5, 6], label="users")
    with pytest.raises(HardGateViolation, match="Split overlap"):
        verify_zero_split_overlap([1, 2], [3, 4], [4, 6], label="users")


# ---------------------------------------------------------------------------
# 2. Axis 1: MagnaTagATune & MTG-Jamendo Official Splits + Leakage Mutants
# ---------------------------------------------------------------------------


def _write_synthetic_mtt(root: Path, *, duplicate_clip_in_test: bool = False) -> None:
    mp3_dir = root / "mp3"
    tags = [f"tag_{i:02d}" for i in range(6)]
    rows = []
    specs = [
        ("1", "0/a.mp3", [1, 0, 1, 0, 0, 0]),
        ("2", "1/b.mp3", [0, 1, 0, 1, 0, 0]),
        ("3", "b/c.mp3", [1, 1, 0, 0, 0, 0]),
        ("4", "c/d.mp3", [0, 0, 1, 1, 0, 0]),
        ("5", "d/e.mp3", [1, 0, 0, 1, 0, 0]),
        ("1" if duplicate_clip_in_test else "6", "f/f.mp3", [0, 1, 1, 0, 0, 0]),
        ("7", "2/zero_tags.mp3", [0, 0, 0, 0, 0, 0]),
        ("8", "3/corrupt_small.mp3", [1, 0, 0, 0, 0, 0]),
    ]
    for cid, rel, y in specs:
        p = mp3_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"0" * (10 if "corrupt" in rel else 2048))
        rows.append([cid] + [str(v) for v in y] + [rel])

    with (root / "annotations_final.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["clip_id"] + tags + ["mp3_path"])
        w.writerows(rows)


def test_mtt_official_split_determinism_and_filtering(tmp_path: Path) -> None:
    _write_synthetic_mtt(tmp_path)
    ds1 = load_mtt_official_split(tmp_path, top_k_tags=4, check_audio_exists=True)
    ds2 = load_mtt_official_split(tmp_path, top_k_tags=4, check_audio_exists=True)

    assert ds1.split_hashes == ds2.split_hashes
    assert ds1.tags == ds2.tags
    assert ds1.audit["n_train"] == 3
    assert ds1.audit["n_val"] == 1
    assert ds1.audit["n_test"] == 2
    assert ds1.audit["dropped_untagged"] == 1
    assert ds1.audit["dropped_missing_or_corrupt"] == 1


def test_mutant_mtt_duplicate_clip_across_splits_rejected(tmp_path: Path) -> None:
    _write_synthetic_mtt(tmp_path, duplicate_clip_in_test=True)
    with pytest.raises(HardGateViolation, match="Split overlap"):
        load_mtt_official_split(tmp_path, top_k_tags=4, check_audio_exists=True)


def test_jamendo_split0_excludes_used_shards_and_rejects_artist_leak(tmp_path: Path) -> None:
    def _write_tsv(name: str, rows: list[tuple[str, str, str, str]]) -> None:
        lines = ["TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS"]
        for tid, aid, path, tag in rows:
            lines.append(f"{tid}\t{aid}\talbum_1\t{path}\t30.0\t{tag}")
        (tmp_path / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Clean case: shard 05 and 15 must be excluded automatically, shards >= 20 kept
    _write_tsv(
        "autotagging_top50tags-train.tsv",
        [
            ("t1", "a1", "05/t1.mp3", "genre---rock"),
            ("t2", "a2", "15/t2.mp3", "genre---pop"),
            ("t3", "a3", "20/t3.mp3", "genre---rock"),
        ],
    )
    _write_tsv("autotagging_top50tags-validation.tsv", [("t4", "a4", "25/t4.mp3", "genre---pop")])
    _write_tsv("autotagging_top50tags-test.tsv", [("t5", "a5", "30/t5.mp3", "genre---rock")])

    ds = load_jamendo_split0(tmp_path, exclude_shards=JAMENDO_TRAIN_USED_SHARDS)
    assert ds.clip_ids == ["t3", "t4", "t5"]
    assert ds.audit["n_train"] == 1 and ds.audit["n_val"] == 1 and ds.audit["n_test"] == 1

    # Mutant: artist a3 leaks into test split -> must fail loudly
    _write_tsv("autotagging_top50tags-test.tsv", [("t5", "a3", "30/t5.mp3", "genre---rock")])
    with pytest.raises(HardGateViolation, match="jamendo_artist_ids"):
        load_jamendo_split0(tmp_path, exclude_shards=JAMENDO_TRAIN_USED_SHARDS)


# ---------------------------------------------------------------------------
# 3. Axis 1 Linear Probe: Healthy Pass + Leaky & Noise Mutants
# ---------------------------------------------------------------------------


def _make_synthetic_probe_data(seed: int = 7, signal: float = 1.8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d, c = 360, 24, 6
    Z = rng.standard_normal((n, c)).astype(np.float32)
    W_true = rng.standard_normal((c, d)).astype(np.float32)
    X = (signal * (Z @ W_true) + rng.standard_normal((n, d))).astype(np.float32)
    Y = (Z > 0.25).astype(np.uint8)
    tr = np.arange(0, 220, dtype=np.int64)
    va = np.arange(220, 280, dtype=np.int64)
    te = np.arange(280, 360, dtype=np.int64)
    return X, Y, tr, va, te


@pytest.mark.parametrize("probe_type", ["ridge", "logistic"])
def test_audio_linear_probe_passes_hard_gates_on_clean_signal(probe_type: str) -> None:
    X, Y, tr, va, te = _make_synthetic_probe_data(seed=11, signal=1.8)
    res = evaluate_audio_linear_probe(
        X,
        Y,
        tr,
        va,
        te,
        model_name=f"synth_{probe_type}",
        probe_type=probe_type,
        reg_grid=(1e-3, 1e-2, 1e-1),
        n_boot=20,
        n_null=2,
        seed=11,
        enforce_gates=True,
    )
    assert res["test_macro_roc_auc"]["mean"] > 0.80
    assert res["hard_gates"]["passed"] is True
    assert res["hard_gates"]["gates"]["zero_leakage"]["max_abs_diff"] == 0.0
    assert res["hard_gates"]["gates"]["placebo_and_null"]["passed"] is True


def test_mutant_audio_probe_noise_rejected_by_placebo_null_gate() -> None:
    # Constant/uninformative embeddings cannot beat the param=0 prior placebo (ROC-AUC = 0.50)
    _, Y, tr, va, te = _make_synthetic_probe_data(seed=17, signal=0.0)
    X_const = np.ones((len(Y), 16), dtype=np.float32)
    with pytest.raises(HardGateViolation, match="beats_placebo_and_null"):
        evaluate_audio_linear_probe(
            X_const,
            Y,
            tr,
            va,
            te,
            model_name="mutant_uninformative",
            probe_type="ridge",
            reg_grid=(1e-2,),
            n_boot=10,
            n_null=2,
            seed=17,
            enforce_gates=True,
        )


def test_mutant_audio_probe_leaky_scaler_rejected_by_gate1() -> None:
    X, Y, tr, va, te = _make_synthetic_probe_data(seed=23, signal=1.5)
    held = np.ones(len(X), dtype=bool)
    held[tr] = False

    def leaky_scaler_fit(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        # BUG: includes held-out val+test rows in scaler mean/std!
        mu = data["X"].mean(axis=0)
        sd = data["X"].std(axis=0) + 1e-6
        return {"mu": mu, "sd": sd}

    with pytest.raises(HardGateViolation, match="zero_leakage"):
        assert_zero_leakage(leaky_scaler_fit, {"X": X, "Y": Y.astype(np.float32)}, held, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Axis 2 External Cold-Start: Depth-Variance, Leakage & Placebo Mutants
# ---------------------------------------------------------------------------


def test_axis2_depth_variance_gate_passes_varpres_and_rejects_raw_loo_mutant() -> None:
    rng = np.random.default_rng(31)
    arts = np.concatenate([
        np.arange(100),
        np.repeat(np.arange(100, 150), 2),
        np.repeat(np.arange(150, 160), 20),  # d=19 >= 16
    ]).astype(np.int64)
    U, N = 40, len(arts)
    # Correlated artist-level signal causes raw LOO ar_scores to have higher std on deep artists (W1-BUG-2)
    art_sig = rng.standard_normal((U, int(arts.max()) + 1)).astype(np.float32)
    tr_scores = (0.7 * art_sig[:, arts] + 0.7 * rng.standard_normal((U, N))).astype(np.float32)
    ar_scores = np.empty_like(tr_scores)
    for aid in np.unique(arts):
        idx = np.flatnonzero(arts == aid)
        if len(idx) == 1:
            ar_scores[:, idx] = tr_scores[:, idx]
        else:
            s_tot = tr_scores[:, idx].sum(axis=1, keepdims=True)
            ar_scores[:, idx] = (s_tot - tr_scores[:, idx]) / float(len(idx) - 1)
    # Normalize ar_scores unit-norm-style per artist depth (exact W1-BUG-2 variance inflation mechanism)
    ar_scores = np.where(
        (np.bincount(arts)[arts] >= 16)[None, :],
        ar_scores * 2.0,
        ar_scores,
    )

    # Healthy: variance_preserve=True stays <= 1.05
    clean = combine_track_and_artist_coherence(
        tr_scores, ar_scores, arts, beta=0.30, tau=0.0, variance_preserve=True
    )
    rep = assert_depth_variance_flat(clean, arts, max_ratio=1.05)
    assert rep["passed"] is True
    assert rep["ratio"] <= 1.05

    # Mutant: unnormalized artist coherence inflates std(d>=16)/std(d==0) > 1.05
    bad = combine_track_and_artist_coherence(
        tr_scores, ar_scores, arts, beta=0.80, tau=0.0, scale_preserve=False, variance_preserve=False
    )
    with pytest.raises(HardGateViolation, match="depth_variance_flat"):
        assert_depth_variance_flat(bad, arts, max_ratio=1.05)


def test_axis2_external_plugin_eval_and_placebo_mutant() -> None:
    rng = np.random.default_rng(37)
    arts = np.concatenate([
        np.arange(60),
        np.repeat(np.arange(60, 80), 2),
        np.repeat(np.arange(80, 85), 18),  # d=17 >= 16
    ]).astype(np.int64)
    N = len(arts)
    U = 16
    neutral = rng.standard_normal((N, 16)).astype(np.float32)
    neutral /= np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8

    users = []
    pools = []
    scores = rng.standard_normal((U, N)).astype(np.float32)
    for ui in range(U):
        seed_a = np.array([ui % 10, (ui + 1) % 10, (ui + 2) % 10], dtype=np.int64)
        pool = np.flatnonzero(~np.isin(arts, seed_a))
        tgt_idx = pool[:4]
        scores[ui, tgt_idx] += 3.5  # clear signal on unseen targets
        users.append(
            {
                "pid": 189000 + ui,
                "seed_tracks": np.flatnonzero(np.isin(arts, seed_a)),
                "target_tracks": set(int(x) for x in tgt_idx),
                "seed_artists": seed_a,
                "target_artists": set(int(arts[x]) for x in tgt_idx),
            }
        )
        pools.append(pool)

    zero_art_mask = np.zeros(int(arts.max()) + 1, dtype=bool)
    zero_art_mask[30:50] = True
    ctx = {
        "arts": arts,
        "neutral_emb": neutral,
        "zero_train_artist_mask": zero_art_mask,
        "test_users": users,
        "pools_te": pools,
        "test_eval_ctx": {"base_scores": scores},
    }
    pl = CallableRankerPlugin("synth_clean", lambda c: c["base_scores"])
    res = eval_external_coldstart_plugin(pl, ctx, cap=2, n_boot=10, enforce_depth_gate=True)
    assert res["cold_ndcg@20"]["mean"] > 0.4
    assert res["depth_gate"]["passed"] is True

    # Mutant: param=0 placebo matches candidate -> Gate 3 must reject
    with pytest.raises(HardGateViolation, match="beats_placebo_and_null"):
        assert_beats_placebo_and_null(
            candidate_score=res["cold_ndcg@20"]["mean"],
            baseline_score=0.05,
            placebo_score=res["cold_ndcg@20"]["mean"],
            null_scores=[0.05],
        )


# ---------------------------------------------------------------------------
# 5. Plugin Hooks: `--embeddings-npz` & `--encoder-onnx`
# ---------------------------------------------------------------------------


def test_load_embeddings_npz_modes_and_validation(tmp_path: Path) -> None:
    p = tmp_path / "enc_out.npz"
    rng = np.random.default_rng(41)
    np.savez(
        p,
        clip_ids=np.array(["c0", "c1", "c2", "c3"]),
        mulan_emb=rng.standard_normal((4, 16)).astype(np.float32),
        cf_emb=rng.standard_normal((4, 8)).astype(np.float32),
        stream_compact=rng.standard_normal((4, 5, 6, 12)).astype(np.float32),
    )

    emb, mask, meta = load_embeddings_npz(p, ["c2", "c0"], emb_key="stream_compact")
    assert emb.shape == (2, 12)
    assert np.all(mask)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    assert meta["emb_key"] == "stream_compact"

    emb_cat, _, _ = load_embeddings_npz(p, ["c0", "c1"], emb_key="concat")
    assert emb_cat.shape == (2, 16 + 8 + 12)

    # Missing ID fails unless allow_subset=True
    with pytest.raises(ValueError, match="missing"):
        load_embeddings_npz(p, ["c0", "missing_id"], emb_key="mulan_emb", allow_subset=False)
    sub_e, sub_m, _ = load_embeddings_npz(p, ["c0", "missing_id"], emb_key="mulan_emb", allow_subset=True)
    assert sub_e.shape == (1, 16)
    assert sub_m.tolist() == [True, False]

    # Non-finite values rejected loudly
    p_bad = tmp_path / "bad.npz"
    bad_arr = np.ones((2, 8), dtype=np.float32)
    bad_arr[0, 0] = np.nan
    np.savez(p_bad, clip_ids=np.array(["c0", "c1"]), embeddings=bad_arr)
    with pytest.raises(ValueError, match="Non-finite"):
        load_embeddings_npz(p_bad, ["c0", "c1"])


def test_encoder_onnx_plugin_hook_end_to_end(tmp_path: Path) -> None:
    """Export a tiny serving ONNX model matching `encoder_v1` signature and run plugin hook."""

    class _TinyServingEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_mu = nn.Linear(4, 16)
            self.proj_cf = nn.Linear(4, 8)

        def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # audio: (B, 2, T) -> simple deterministic acoustic summary
            mean_lr = audio.mean(dim=-1)  # (B, 2)
            std_lr = audio.std(dim=-1)  # (B, 2)
            feat = torch.cat([mean_lr, std_lr], dim=-1)  # (B, 4)
            mu = self.proj_mu(feat)
            cf = self.proj_cf(feat)
            st = mu.unsqueeze(1).unsqueeze(2).expand(-1, 5, 6, -1)
            return st, mu, cf

    torch.manual_seed(5)
    mod = _TinyServingEncoder().eval()
    onnx_path = tmp_path / "tiny_encoder_v1.onnx"
    dummy = torch.randn(1, 2, 24_000, dtype=torch.float32)
    batch_dim = torch.export.Dim("batch", min=1, max=32)
    torch.onnx.export(
        mod,
        (dummy,),
        str(onnx_path),
        opset_version=18,
        input_names=["audio"],
        output_names=["stream_compact", "mulan_emb", "cf_emb"],
        dynamic_shapes={"audio": {0: batch_dim}},
        dynamo=True,
        external_data=False,
    )

    # Create 3 tiny 1-second synthetic WAV files
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    rel_paths = []
    clip_ids = []
    t = np.linspace(0.0, 1.0, 24_000, endpoint=False)
    for i, freq in enumerate((220.0, 440.0, 880.0)):
        rp = f"clip_{i}.wav"
        wav_p = audio_dir / rp
        sig = (0.2 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
        with wave.open(str(wav_p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24_000)
            wf.writeframes(sig.tobytes())
        rel_paths.append(rp)
        clip_ids.append(f"c{i}")

    out_npz = tmp_path / "tiny_embs.npz"
    embs, meta = extract_embeddings_from_onnx(
        onnx_path,
        audio_dir,
        rel_paths,
        clip_ids,
        out_npz,
        output_name="concat",
        sample_rate=24_000,
        chunk_seconds=1,
        n_chunks=1,
        batch_size=2,
        intra_threads=2,
    )
    assert embs.shape == (3, 16 + 8 + 16)
    assert np.all(np.isfinite(embs))
    assert np.allclose(np.linalg.norm(embs, axis=1), 1.0, atol=1e-5)
    assert meta["n_clips"] == 3
    assert out_npz.exists()

    # Round-trip load via --embeddings-npz loader
    reloaded, mask, _ = load_embeddings_npz(out_npz, clip_ids)
    assert reloaded.shape == embs.shape
    assert np.all(mask)
