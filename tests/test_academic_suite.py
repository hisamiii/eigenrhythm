"""Unit and failing-mutant tests for the Tier-2 academic & cold-start suite (#546).

Verifies:
  1. Deterministic splits and exact SHA-256 hash stability across reloads
     (MagnaTagATune official 12/1/3 with artist-overlap audit, MTG-Jamendo split-0,
     Spotify MPD disjoint split).
  2. Strict zero train/val/test user, clip, track, and artist overlap plus
     100% disjointness from Wave 3 Spotify MPD slices and Jamendo shards 00..19
     (including cross-shard artist exclusion).
  3. Failing-mutant leakage rejection exercising real production functions:
     - Wave 3 MPD slice and PID overlap mutants
     - Train/test clip, artist, and user overlap mutants
     - Cross-shard Jamendo artist leakage mutant
     - Leaky scaler mutant inside `evaluate_audio_linear_probe` (Gate 1)
     - Unnormalized depth-inflated LOO mutant inside `eval_external_coldstart_plugin` (Gate 2)
     - Leaky popularity / background-Gram and `param=0` placebo mutants inside
       `verify_coldstart_hard_gates` (Gates 1 & 3)
  4. Plug-in hooks (`--embeddings-npz`, `--encoder-onnx` raw-audio and `(feats, aux_stats)`
     with trained `feat_norm` loading, raw `load_stereo_audio` parity without clipping,
     and `max_ort_batch <= 32` sub-batching).
"""

from __future__ import annotations

import csv
import json
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import eigenrhythm.bench.academic_suite as acad
from eigenrhythm.bench.academic_suite import (
    DISJOINT_MPD_SLICES_100,
    JAMENDO_TRAIN_USED_SHARDS,
    WAVE3_MPD_SLICES_100,
    CallableRankerPlugin,
    _build_user_track_count_matrix,
    _decode_audio_stereo_24k,
    eval_external_coldstart_plugin,
    evaluate_audio_linear_probe,
    extract_embeddings_from_onnx,
    is_wave3_mpd_pid,
    is_wave3_mpd_slice,
    load_embeddings_npz,
    load_jamendo_excluded_ids,
    load_jamendo_split0,
    load_mtt_official_split,
    partition_user_artists_deterministic,
    verify_coldstart_hard_gates,
    verify_jamendo_clean_against_excluded,
    verify_mpd_disjointness,
    verify_zero_split_overlap,
    verify_zero_within_user_artist_overlap,
)
from eigenrhythm.bench.eval_harness import HardGateViolation
from eigenrhythm.encoder_v1.datasets import load_stereo_audio
from eigenrhythm.encoder_v1.frontend import StereoMultiResFrontend
from eigenrhythm.model.unified_v3 import combine_track_and_artist_coherence, make_loo_artist_embeddings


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
    info_rows = []
    specs = [
        ("1", "0/a.mp3", "Artist Shared", [1, 0, 1, 0, 0, 0]),
        ("2", "1/b.mp3", "Artist TrainOnly", [0, 1, 0, 1, 0, 0]),
        ("3", "b/c.mp3", "Artist Shared", [1, 1, 0, 0, 0, 0]),
        ("4", "c/d.mp3", "Artist ValOnly", [0, 0, 1, 1, 0, 0]),
        ("5", "d/e.mp3", "Artist Shared", [1, 0, 0, 1, 0, 0]),
        ("1" if duplicate_clip_in_test else "6", "f/f.mp3", "Artist TestUnseen", [0, 1, 1, 0, 0, 0]),
        ("7", "2/zero_tags.mp3", "Artist Zero", [0, 0, 0, 0, 0, 0]),
        ("8", "3/corrupt_small.mp3", "Artist Small", [1, 0, 0, 0, 0, 0]),
    ]
    for cid, rel, artist, y in specs:
        p = mp3_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"0" * (10 if "corrupt" in rel else 2048))
        rows.append([cid] + [str(v) for v in y] + [rel])
        info_rows.append([cid, artist, rel])

    with (root / "annotations_final.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["clip_id"] + tags + ["mp3_path"])
        w.writerows(rows)

    with (root / "clip_info_final.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["clip_id", "artist", "mp3_path"])
        w.writerows(info_rows)


def test_mtt_official_split_determinism_and_artist_overlap_audit(tmp_path: Path) -> None:
    _write_synthetic_mtt(tmp_path)
    ds1 = load_mtt_official_split(tmp_path, top_k_tags=4, check_audio_exists=True)
    ds2 = load_mtt_official_split(tmp_path, top_k_tags=4, check_audio_exists=True)

    assert ds1.split_hashes == ds2.split_hashes
    assert "unseen_artist_test_clips_sha256" in ds1.split_hashes
    assert ds1.tags == ds2.tags
    assert ds1.audit["n_train"] == 3
    assert ds1.audit["n_val"] == 1
    assert ds1.audit["n_test"] == 2
    assert ds1.audit["dropped_untagged"] == 1
    assert ds1.audit["dropped_missing_or_corrupt"] == 1

    ao = ds1.audit["artist_overlap_audit"]
    assert ao["n_train_artists"] == 2
    assert ao["n_test_artists"] == 2
    assert ao["overlap_train_test"] == 1
    assert ao["n_test_artists_unseen_in_train"] == 1
    assert ao["n_test_clips_unseen_in_train"] == 1


def test_mutant_mtt_duplicate_clip_across_splits_rejected(tmp_path: Path) -> None:
    _write_synthetic_mtt(tmp_path, duplicate_clip_in_test=True)
    with pytest.raises(HardGateViolation, match="Split overlap"):
        load_mtt_official_split(tmp_path, top_k_tags=4, check_audio_exists=True)


def test_jamendo_split0_cross_shard_artist_exclusion_and_leak_mutant(tmp_path: Path) -> None:
    def _write_tsv(name: str, rows: list[tuple[str, str, str, str]]) -> None:
        lines = ["TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS"]
        for tid, aid, path, tag in rows:
            lines.append(f"{tid}\t{aid}\talbum_1\t{path}\t30.0\t{tag}")
        (tmp_path / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Synthetic Wave-3 audio manifest where artist_777 was trained in shard 12
    manifest_p = tmp_path / "wave3_audio_manifest.jsonl"
    manifest_p.write_text(
        json.dumps(
            {
                "track_id": "jamendo:track_00012",
                "artist_id": "jamendo:artist_777",
                "source": "mtg_jamendo_raw30s",
                "jamendo_shard": "12",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    excl_t, excl_a = load_jamendo_excluded_ids(tmp_path, extra_manifests=[manifest_p])
    assert "12" in excl_t and "777" in excl_a

    # Create real dummy audio files for clean tracks, omit one missing file
    audio_root = tmp_path / "audio"
    for rel in ("20/t3.mp3", "25/t_cross.mp3", "25/t4.mp3", "30/t5.mp3"):
        fp = audio_root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"0" * 2048)

    # Artist 777 from training shard 12 ALSO has a track in shard 25 (t_cross)
    _write_tsv(
        "autotagging_top50tags-train.tsv",
        [
            ("track_00001", "artist_1", "05/t1.mp3", "genre---rock"),
            ("track_00012", "artist_777", "12/t2.mp3", "genre---pop"),
            ("track_00020", "artist_3", "20/t3.mp3", "genre---rock"),
            ("track_00021", "artist_9", "21/missing.mp3", "genre---rock"),
        ],
    )
    _write_tsv(
        "autotagging_top50tags-validation.tsv",
        [
            ("track_00025", "artist_777", "25/t_cross.mp3", "genre---pop"),
            ("track_00026", "artist_4", "25/t4.mp3", "genre---pop"),
        ],
    )
    _write_tsv("autotagging_top50tags-test.tsv", [("track_00030", "artist_5", "30/t5.mp3", "genre---rock")])

    # Clean load with exclude_artist_ids + check_audio_exists strips shard 05/12, missing audio, AND cross-shard artist 777
    ds = load_jamendo_split0(
        tmp_path,
        exclude_shards=JAMENDO_TRAIN_USED_SHARDS,
        exclude_track_ids=excl_t,
        exclude_artist_ids=excl_a,
        check_audio_exists=True,
    )
    assert ds.clip_ids == ["track_00020", "track_00026", "track_00030"]
    assert ds.audit["dropped_excluded_artist"] == 1
    assert ds.audit["dropped_missing_audio"] == 1

    # Mutant 1: omitting exclude_artist_ids leaves cross-shard training artist 777 -> caught loudly by verifier
    ds_leaky = load_jamendo_split0(
        tmp_path,
        exclude_shards=JAMENDO_TRAIN_USED_SHARDS,
        exclude_track_ids=excl_t,
        exclude_artist_ids=None,
        check_audio_exists=True,
    )
    assert "track_00025" in ds_leaky.clip_ids
    with pytest.raises(HardGateViolation, match="cross-shard artist"):
        verify_jamendo_clean_against_excluded(ds_leaky, exclude_track_ids=excl_t, exclude_artist_ids=excl_a)

    # Mutant 2: artist_3 leaks from train into test split -> caught by split-overlap guard
    _write_tsv("autotagging_top50tags-test.tsv", [("track_00030", "artist_3", "30/t5.mp3", "genre---rock")])
    with pytest.raises(HardGateViolation, match="jamendo_artist_ids"):
        load_jamendo_split0(tmp_path, exclude_shards=JAMENDO_TRAIN_USED_SHARDS, exclude_artist_ids=excl_a)


# ---------------------------------------------------------------------------
# 3. Axis 1 Linear Probe: Production Gate-1/Gate-3 + Unseen-Artist + Mutants
# ---------------------------------------------------------------------------


def _make_synthetic_probe_data(
    seed: int = 7, signal: float = 1.8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    n, d, c = 360, 24, 6
    Z = rng.standard_normal((n, c)).astype(np.float32)
    W_true = rng.standard_normal((c, d)).astype(np.float32)
    X = (signal * (Z @ W_true) + rng.standard_normal((n, d))).astype(np.float32)
    Y = (Z > 0.25).astype(np.uint8)
    tr = np.arange(0, 220, dtype=np.int64)
    va = np.arange(220, 280, dtype=np.int64)
    te = np.arange(280, 360, dtype=np.int64)
    # First half of test shares artists with train, second half is strictly unseen artists
    artist_ids = [f"art_{i % 20}" for i in range(320)] + [f"unseen_art_{i}" for i in range(40)]
    return X, Y, tr, va, te, artist_ids


@pytest.mark.parametrize("probe_type", ["ridge", "logistic"])
def test_audio_linear_probe_passes_hard_gates_and_unseen_artist_slice(probe_type: str) -> None:
    X, Y, tr, va, te, artist_ids = _make_synthetic_probe_data(seed=11, signal=1.8)
    res = evaluate_audio_linear_probe(
        X,
        Y,
        tr,
        va,
        te,
        model_name=f"synth_{probe_type}",
        artist_ids=artist_ids,
        probe_type=probe_type,
        reg_grid=(1e-3, 1e-2, 1e-1),
        n_boot=20,
        n_null=2,
        seed=11,
        enforce_gates=True,
    )
    assert res["test_macro_roc_auc"]["mean"] > 0.80
    assert res["unseen_artist_test"] is not None
    assert res["unseen_artist_test"]["n_clips"] == 40
    assert res["unseen_artist_test"]["n_artists"] == 40
    assert res["unseen_artist_test"]["macro_roc_auc"]["mean"] > 0.75
    assert res["hard_gates"]["passed"] is True
    assert res["hard_gates"]["gates"]["zero_leakage"]["max_abs_diff"] == 0.0
    assert res["hard_gates"]["gates"]["placebo_and_null"]["passed"] is True


def test_mutant_audio_probe_noise_rejected_by_placebo_null_gate() -> None:
    _, Y, tr, va, te, _ = _make_synthetic_probe_data(seed=17, signal=0.0)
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


def test_mutant_audio_probe_leaky_scaler_rejected_by_production_gate1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real `evaluate_audio_linear_probe` Gate-1 wiring with a leaky-scaler mutant."""
    X, Y, tr, va, te, _ = _make_synthetic_probe_data(seed=23, signal=1.8)

    # Mutant A: leaking a test index into train_idx rejected by `evaluate_audio_linear_probe`
    with pytest.raises(HardGateViolation, match="Split overlap"):
        evaluate_audio_linear_probe(
            X, Y, np.append(tr, te[0]), va, te, model_name="mutant_idx_leak", probe_type="ridge", reg_grid=(1e-2,), n_boot=5, n_null=1
        )

    # Mutant B: corrupt `_fit_ridge_probe_train_only` to read global held-out rows inside Gate 1
    orig_fit = acad._fit_ridge_probe_train_only
    captured_full_X: list[np.ndarray] = []
    orig_rhg = acad.run_hard_gates

    def _spy_run_hard_gates(*, zero_leakage=None, **kw):
        # Wrap zero_leakage fit_fn so mutant can illegally peek at full data["X"]
        if zero_leakage is not None:
            inner_fn = zero_leakage["fit_fn"]

            def _leaky_entry(data):
                captured_full_X.clear()
                captured_full_X.append(data["X"])
                return inner_fn(data)

            zero_leakage = {**zero_leakage, "fit_fn": _leaky_entry}
        return orig_rhg(zero_leakage=zero_leakage, **kw)

    def _leaky_fit_ridge(x_tr: np.ndarray, y_tr: np.ndarray, reg: float):
        mu, sd, W, b = orig_fit(x_tr, y_tr, reg)
        if captured_full_X:
            # Deliberate bug: contaminate train scaler mean with full X (including val+test)
            mu = captured_full_X[0].mean(axis=0, keepdims=True).astype(np.float32)
        return mu, sd, W, b

    monkeypatch.setattr(acad, "run_hard_gates", _spy_run_hard_gates)
    monkeypatch.setattr(acad, "_fit_ridge_probe_train_only", _leaky_fit_ridge)

    with pytest.raises(HardGateViolation, match="zero_leakage"):
        evaluate_audio_linear_probe(
            X,
            Y,
            tr,
            va,
            te,
            model_name="mutant_leaky_scaler",
            probe_type="ridge",
            reg_grid=(1e-2,),
            n_boot=10,
            n_null=1,
            seed=23,
            enforce_gates=True,
        )


# ---------------------------------------------------------------------------
# 4. Axis 2 External Cold-Start: Production Gate 1, 2 & 3 + Real Mutants
# ---------------------------------------------------------------------------


def _make_axis2_fixture(seed: int = 31) -> dict:
    rng = np.random.default_rng(seed)
    arts = np.concatenate([
        np.arange(80),
        np.repeat(np.arange(80, 120), 2),
        np.repeat(np.arange(120, 130), 20),  # d=19 >= 16
    ]).astype(np.int64)
    N = len(arts)
    U_tr, U_va, U_te = 20, 8, 16
    U_all = U_tr + U_va + U_te
    emb = rng.standard_normal((N, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8

    art_sig = rng.standard_normal((U_te, int(arts.max()) + 1)).astype(np.float32)
    tr_scores = (0.7 * art_sig[:, arts] + 0.7 * rng.standard_normal((U_te, N))).astype(np.float32)

    all_users = []
    pools_te = []
    for ui in range(U_all):
        seed_a = np.array([ui % 12, (ui + 1) % 12, (ui + 2) % 12], dtype=np.int64)
        pool = np.flatnonzero(~np.isin(arts, seed_a))
        tgt_idx = pool[:4]
        if ui >= U_tr + U_va:
            te_i = ui - (U_tr + U_va)
            tr_scores[te_i, tgt_idx] += 3.5
            pools_te.append(pool)
        all_users.append(
            {
                "pid": 189000 + ui,
                "seed_tracks": np.flatnonzero(np.isin(arts, seed_a)),
                "target_tracks": set(int(x) for x in tgt_idx),
                "seed_artists": seed_a,
                "target_artists": set(int(arts[x]) for x in tgt_idx),
            }
        )

    zero_art_mask = np.zeros(int(arts.max()) + 1, dtype=bool)
    zero_art_mask[40:70] = True
    return {
        "arts": arts,
        "emb": emb,
        "tr_scores": tr_scores,
        "all_users": all_users,
        "n_train": U_tr,
        "test_users": all_users[U_tr + U_va :],
        "pools_te": pools_te,
        "zero_art_mask": zero_art_mask,
        "user_track_counts": _build_user_track_count_matrix(all_users, N),
        "raw_X_all": rng.standard_normal((U_all, 32, 8)).astype(np.float32),
    }


def test_axis2_depth_variance_gate_via_production_eval_plugin() -> None:
    """Exercise real `eval_external_coldstart_plugin` Gate-2 depth check on clean vs raw LOO mutant."""
    fx = _make_axis2_fixture(seed=31)
    arts = fx["arts"]

    # Use neutral un-boosted scores on d==0 vs d>=16 to test Gate 2 depth-variance inflation
    rng_g2 = np.random.default_rng(99)
    art_sig_g2 = rng_g2.standard_normal((len(fx["test_users"]), int(arts.max()) + 1)).astype(np.float32)
    base_tr = (0.7 * art_sig_g2[:, arts] + 0.7 * rng_g2.standard_normal((len(fx["test_users"]), len(arts)))).astype(np.float32)

    # Production LOO artist centroid + variance_preserve=True passes `eval_external_coldstart_plugin`
    loo_emb, _ = make_loo_artist_embeddings(fx["emb"], arts)
    assert loo_emb.shape == fx["emb"].shape

    ar_scores = np.empty_like(base_tr)
    for aid in np.unique(arts):
        idx = np.flatnonzero(arts == aid)
        if len(idx) == 1:
            ar_scores[:, idx] = base_tr[:, idx]
        else:
            s_tot = base_tr[:, idx].sum(axis=1, keepdims=True)
            ar_scores[:, idx] = (s_tot - base_tr[:, idx]) / float(len(idx) - 1)
    ar_inflated = np.where((np.bincount(arts)[arts] >= 16)[None, :], ar_scores * 2.0, ar_scores)

    clean_scores = combine_track_and_artist_coherence(
        base_tr, ar_inflated, arts, beta=0.30, tau=0.0, variance_preserve=True
    )
    bad_scores = combine_track_and_artist_coherence(
        base_tr, ar_inflated, arts, beta=0.80, tau=0.0, scale_preserve=False, variance_preserve=False
    )

    ctx = {
        "arts": arts,
        "neutral_emb": fx["emb"],
        "zero_train_artist_mask": fx["zero_art_mask"],
        "test_users": fx["test_users"],
        "pools_te": fx["pools_te"],
        "test_eval_ctx": {"base_scores": clean_scores},
    }
    clean_pl = CallableRankerPlugin("clean_varpres", lambda _c: clean_scores)
    res = eval_external_coldstart_plugin(clean_pl, ctx, cap=2, n_boot=10, enforce_depth_gate=True)
    assert res["depth_gate"]["passed"] is True
    assert res["depth_gate"]["ratio"] <= 1.05

    bad_pl = CallableRankerPlugin("mutant_raw_loo_depth_inflated", lambda _c: bad_scores)
    with pytest.raises(HardGateViolation, match="depth_variance_flat"):
        eval_external_coldstart_plugin(bad_pl, ctx, cap=2, n_boot=10, enforce_depth_gate=True)


def test_axis2_production_hard_gates_reject_placebo_and_leakage_mutants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real `verify_coldstart_hard_gates` on clean, placebo, leaky-pop, and leaky-Gram mutants."""
    fx = _make_axis2_fixture(seed=37)
    base_kwargs = {
        "view_embs": {"clap2": fx["emb"]},
        "arts": fx["arts"],
        "zero_train_artist_mask": fx["zero_art_mask"],
        "user_track_counts": fx["user_track_counts"],
        "raw_X_all": fx["raw_X_all"],
        "n_train_users": fx["n_train"],
        "scores": fx["tr_scores"],
        "pools_te": fx["pools_te"],
        "candidate_ndcg": 0.145,
        "baseline_ndcg": 0.040,
        "placebo_ndcg": 0.040,
        "null_ndcgs": [0.008, 0.010],
        "null_chance": None,
        "seed": 37,
    }

    rep = verify_coldstart_hard_gates(**base_kwargs)
    assert rep["passed"] is True
    assert rep["gates"]["zero_leakage"]["max_abs_diff"] == 0.0
    assert rep["gates"]["zero_leakage_bg_grams"]["max_abs_diff"] == 0.0

    # Mutant 1: param=0 placebo matches candidate -> rejected by production Gate 3
    with pytest.raises(HardGateViolation, match="beats_placebo_and_null"):
        verify_coldstart_hard_gates(**{**base_kwargs, "placebo_ndcg": 0.145})

    # Mutant 2: leaky popularity fitter sums over ALL users (ignoring held_user_mask) -> caught by Gate 1
    def _leaky_pop(counts: np.ndarray, _held_mask: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(counts.sum(axis=0), 0.0)).astype(np.float32)

    with monkeypatch.context() as mp:
        mp.setattr(acad, "fit_coldstart_train_pop_log", _leaky_pop)
        with pytest.raises(HardGateViolation, match="zero_leakage"):
            verify_coldstart_hard_gates(**base_kwargs)

    # Mutant 3: leaky background Gram includes held zero-train artists -> caught by Gate 1
    def _leaky_gram(view_embs: dict[str, np.ndarray], _held_mask: np.ndarray) -> dict[str, np.ndarray]:
        return {k: (E.astype(np.float64).T @ E.astype(np.float64)) / float(len(E)) for k, E in view_embs.items()}

    with monkeypatch.context() as mp:
        mp.setattr(acad, "fit_coldstart_bg_grams", _leaky_gram)
        with pytest.raises(HardGateViolation, match="zero_leakage"):
            verify_coldstart_hard_gates(**base_kwargs)


# ---------------------------------------------------------------------------
# 5. Plugin Hooks: `--embeddings-npz`, Audio Decode Parity & `--encoder-onnx`
# ---------------------------------------------------------------------------


def _write_wav_stereo(path: Path, left: np.ndarray, right: np.ndarray, sr: int = 24_000) -> None:
    st = np.stack([left, right], axis=1)
    pcm = np.clip(np.rint(st * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_decode_audio_stereo_24k_matches_load_stereo_audio_without_clipping(tmp_path: Path) -> None:
    """Verify raw 24 kHz decode matches `load_stereo_audio` and preserves `aux_stats[..., 0]` log_rms."""
    sr = 24_000
    chunk_samples = 24_000  # 1s
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)

    quiet_p = tmp_path / "quiet.wav"
    loud_p = tmp_path / "loud.wav"
    _write_wav_stereo(quiet_p, 0.02 * np.sin(2.0 * np.pi * 220.0 * t), 0.015 * np.sin(2.0 * np.pi * 330.0 * t), sr)
    _write_wav_stereo(loud_p, 0.70 * np.sin(2.0 * np.pi * 220.0 * t), 0.60 * np.sin(2.0 * np.pi * 330.0 * t), sr)

    dec_q = _decode_audio_stereo_24k(quiet_p, sample_rate=sr, chunk_samples=chunk_samples, n_chunks=1)
    ref_q = load_stereo_audio(quiet_p, target_sr=sr, chunk_samples=chunk_samples, random_crop=False).numpy()
    assert dec_q.shape == (1, 2, chunk_samples)
    assert np.allclose(dec_q[0], ref_q, atol=1e-5)

    dec_l = _decode_audio_stereo_24k(loud_p, sample_rate=sr, chunk_samples=chunk_samples, n_chunks=1)
    ref_l = load_stereo_audio(loud_p, target_sr=sr, chunk_samples=chunk_samples, random_crop=False).numpy()
    assert np.allclose(dec_l[0], ref_l, atol=1e-5)

    # Confirm raw loudness is preserved into StereoMultiResFrontend's aux_stats[..., 0] (log_rms)
    fe = StereoMultiResFrontend().eval()
    with torch.no_grad():
        _, aux_q = fe(torch.from_numpy(dec_q))
        _, aux_l = fe(torch.from_numpy(dec_l))
    assert float(aux_l[..., 0].mean()) > float(aux_q[..., 0].mean()) + 0.2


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

    with pytest.raises(ValueError, match="missing"):
        load_embeddings_npz(p, ["c0", "missing_id"], emb_key="mulan_emb", allow_subset=False)
    sub_e, sub_m, _ = load_embeddings_npz(p, ["c0", "missing_id"], emb_key="mulan_emb", allow_subset=True)
    assert sub_e.shape == (1, 16)
    assert sub_m.tolist() == [True, False]

    p_bad = tmp_path / "bad.npz"
    bad_arr = np.ones((2, 8), dtype=np.float32)
    bad_arr[0, 0] = np.nan
    np.savez(p_bad, clip_ids=np.array(["c0", "c1"]), embeddings=bad_arr)
    with pytest.raises(ValueError, match="Non-finite"):
        load_embeddings_npz(p_bad, ["c0", "c1"])


def test_encoder_onnx_plugin_hook_raw_audio_and_batch_cap(tmp_path: Path) -> None:
    """Export a raw-audio ONNX model (`Dim('batch', max=4)`) and verify sub-batching & round-trip."""

    class _TinyServingEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_mu = nn.Linear(4, 16)
            self.proj_cf = nn.Linear(4, 8)

        def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            feat = torch.cat([audio.mean(dim=-1), audio.std(dim=-1)], dim=-1)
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

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    rel_paths, clip_ids = [], []
    t = np.linspace(0.0, 2.0, 48_000, endpoint=False, dtype=np.float32)
    for i, freq in enumerate((220.0, 330.0, 440.0, 660.0, 880.0)):
        rp = f"clip_{i}.wav"
        _write_wav_stereo(audio_dir / rp, 0.25 * np.sin(2.0 * np.pi * freq * t), 0.20 * np.cos(2.0 * np.pi * freq * t))
        rel_paths.append(rp)
        clip_ids.append(f"c{i}")

    out_npz = tmp_path / "tiny_embs.npz"
    # batch_size=5 * n_chunks=2 = 10 > max_ort_batch=4 -> verifies safe sub-batching <= max_ort_batch
    embs, meta = extract_embeddings_from_onnx(
        onnx_path,
        audio_dir,
        rel_paths,
        clip_ids,
        out_npz,
        output_name="concat",
        sample_rate=24_000,
        chunk_seconds=1,
        n_chunks=2,
        batch_size=5,
        max_ort_batch=4,
        intra_threads=2,
    )
    assert embs.shape == (5, 16 + 8 + 16)
    assert np.all(np.isfinite(embs))
    assert np.allclose(np.linalg.norm(embs, axis=1), 1.0, atol=1e-5)
    assert meta["n_clips"] == 5
    assert meta["max_ort_batch"] == 4
    reloaded, mask, _ = load_embeddings_npz(out_npz, clip_ids)
    assert reloaded.shape == embs.shape and np.all(mask)


def test_encoder_onnx_frontend_ckpt_loading_and_guard(tmp_path: Path) -> None:
    """Verify `(feats, aux_stats)` ONNX rejects missing `feat_norm` unless opted in and loads trained ckpt."""

    class _TinyFeatOnnx(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(244, 16)

        def forward(self, feats: torch.Tensor, aux_stats: torch.Tensor) -> torch.Tensor:
            x = torch.cat([feats.mean(dim=-1), aux_stats.mean(dim=1)], dim=-1)
            return self.proj(x)

    torch.manual_seed(9)
    mod = _TinyFeatOnnx().eval()
    onnx_path = tmp_path / "split_encoder.onnx"
    fe = StereoMultiResFrontend().eval()
    with torch.no_grad():
        f_dum, a_dum = fe(torch.randn(1, 2, 24_000))
    bdim = torch.export.Dim("batch", min=1, max=32)
    torch.onnx.export(
        mod,
        (f_dum, a_dum),
        str(onnx_path),
        opset_version=18,
        input_names=["feats", "aux_stats"],
        output_names=["mulan_emb"],
        dynamic_shapes={"feats": {0: bdim}, "aux_stats": {0: bdim}},
        dynamo=True,
        external_data=False,
    )

    audio_dir = tmp_path / "wavs"
    audio_dir.mkdir()
    t = np.linspace(0.0, 1.0, 24_000, endpoint=False, dtype=np.float32)
    _write_wav_stereo(audio_dir / "a.wav", 0.3 * np.sin(2.0 * np.pi * 440.0 * t), 0.2 * np.sin(2.0 * np.pi * 550.0 * t))

    # 1. Missing trained frontend weights must raise loudly by default
    with pytest.raises(ValueError, match="frontend.feat_norm"):
        extract_embeddings_from_onnx(
            onnx_path, audio_dir, ["a.wav"], ["a"], output_name="mulan_emb", chunk_seconds=1, intra_threads=2
        )

    # 2. Explicit smoke opt-in works and flags frontend_weights_loaded=False
    emb_untrained, meta_u = extract_embeddings_from_onnx(
        onnx_path,
        audio_dir,
        ["a.wav"],
        ["a"],
        output_name="mulan_emb",
        chunk_seconds=1,
        allow_untrained_frontend=True,
        intra_threads=2,
    )
    assert meta_u["external_frontend"] is True
    assert meta_u["frontend_weights_loaded"] is False

    # 3. Loading trained frontend.feat_norm from .pt checkpoint succeeds and changes output cleanly
    rng = np.random.default_rng(12)
    w_tr = torch.from_numpy(rng.uniform(0.5, 2.5, size=(240,)).astype(np.float32))
    b_tr = torch.from_numpy(rng.normal(scale=0.5, size=(240,)).astype(np.float32))
    ckpt_path = tmp_path / "encoder_v1_trained.pt"
    torch.save({"model": {"frontend.feat_norm.weight": w_tr, "frontend.feat_norm.bias": b_tr}}, ckpt_path)

    emb_trained, meta_t = extract_embeddings_from_onnx(
        onnx_path,
        audio_dir,
        ["a.wav"],
        ["a"],
        output_name="mulan_emb",
        chunk_seconds=1,
        frontend_ckpt=ckpt_path,
        intra_threads=2,
    )
    assert meta_t["frontend_weights_loaded"] is True
    assert meta_t["frontend_source"] == str(ckpt_path)
    assert not np.allclose(emb_trained, emb_untrained, atol=1e-4)
