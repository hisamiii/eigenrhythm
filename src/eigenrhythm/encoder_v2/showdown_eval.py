"""Zero-leakage evaluation, bits-per-play, hard-gate enforcement, and ONNX parity for #579 showdown.

All probes fit scalers/whiteners/Ridge/temperature strictly on disjoint train or calibration splits
and enforce all 4 mandatory pre-leaderboard hard gates from `eigenrhythm.bench.eval_harness`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from eigenrhythm.bench.eval_harness import (
    HardGateViolation,
    assert_beats_placebo_and_null,
    assert_depth_variance_flat,
    assert_zero_leakage,
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
    run_hard_gates,
)
from eigenrhythm.encoder_v1.export_onnx import (
    ONNX_INPUT_NAMES,
    ONNX_OUTPUT_NAMES,
    _make_ort_session,
    quantize_dynamic_int8_onnx,
)
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, HOP_LENGTH
from eigenrhythm.encoder_v2.backbone import EigenRhythmEncoderV2, EncoderV2ServingWrapper


def fit_shrinkage_zca_whitener(
    x_train: np.ndarray,
    *,
    drop_pc1: bool = True,
    power: float = 0.50,
    eps_ratio: float = 0.01,
) -> dict[str, np.ndarray]:
    """Fit train-only shrinkage ZCA whitener strictly on `x_train` (zero leakage)."""
    x = np.asarray(x_train, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean
    cov = (xc.T @ xc) / float(max(len(xc) - 1, 1))
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    eps = float(eps_ratio) * float(np.mean(evals) + 1e-12)
    scale = (evals + eps) ** (-float(power))
    if drop_pc1 and len(scale) > 1:
        scale[0] = 0.0
    proj = (evecs * scale[None, :]) @ evecs.T
    return {"mean": mean.astype(np.float64), "proj": proj.astype(np.float64)}


def apply_whitener(x: np.ndarray, whitener: dict[str, np.ndarray]) -> np.ndarray:
    """Apply fitted train-only ZCA whitener and L2-normalize rows."""
    z = (np.asarray(x, dtype=np.float64) - whitener["mean"]) @ whitener["proj"]
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return (z / np.maximum(norms, 1e-12)).astype(np.float32)


def fit_closed_form_ridge(z_train: np.ndarray, y_train: np.ndarray, *, alpha: float = 10.0) -> np.ndarray:
    """Closed-form multi-target Ridge regression weight matrix `(D, C)` fit strictly on train rows."""
    z = np.asarray(z_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    d = z.shape[1]
    gram = z.T @ z + float(alpha) * np.eye(d, dtype=np.float64)
    rhs = z.T @ y
    return np.linalg.solve(gram, rhs).astype(np.float64)


def fast_macro_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based macro ROC-AUC over binary label columns with >=1 positive and >=1 negative."""
    sc = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64) > 0.5
    aucs: list[float] = []
    for c in range(y.shape[1]):
        yc = y[:, c]
        n_pos = int(yc.sum())
        n_neg = int(len(yc) - n_pos)
        if n_pos == 0 or n_neg == 0:
            continue
        order = np.argsort(sc[:, c], kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(yc) + 1, dtype=np.float64)
        # Tie-averaged rank handling
        vals = sc[order, c]
        i = 0
        while i < len(vals):
            j = i + 1
            while j < len(vals) and vals[j] == vals[i]:
                j += 1
            if j > i + 1:
                avg_rank = 0.5 * (i + 1 + j)
                ranks[order[i:j]] = avg_rank
            i = j
        sum_pos_ranks = float(ranks[yc].sum())
        auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
        aucs.append(auc)
    return float(np.mean(aucs)) if aucs else 0.5


def fast_ndcg_at_k(scores: np.ndarray, labels: np.ndarray, *, k: int = 20) -> float:
    """Mean per-user binary NDCG@k over users with >=1 positive label."""
    sc = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64) > 0.5
    n_u, n_i = sc.shape
    kk = min(int(k), n_i)
    discounts = 1.0 / np.log2(np.arange(2, kk + 2, dtype=np.float64))
    ndcgs: list[float] = []
    for u in range(n_u):
        yu = y[u]
        n_pos = int(yu.sum())
        if n_pos == 0:
            continue
        top = np.argpartition(-sc[u], kk - 1)[:kk]
        top = top[np.argsort(-sc[u, top], kind="mergesort")]
        dcg = float(np.sum(yu[top].astype(np.float64) * discounts))
        idcg = float(np.sum(discounts[: min(n_pos, kk)]))
        ndcgs.append(dcg / max(idcg, 1e-12))
    return float(np.mean(ndcgs)) if ndcgs else 0.0


def select_trained_serving_emb(
    out: dict[str, torch.Tensor],
    trained_targets: set[str] | None = None,
) -> torch.Tensor:
    """Concatenate strictly trained serving embedding heads (`mulan`, `cf`, `clap2`), L2-normalized per head."""
    parts: list[torch.Tensor] = []
    if (trained_targets is None or "mulan" in trained_targets) and "mulan_emb" in out:
        parts.append(F.normalize(out["mulan_emb"].float(), dim=-1))
    if (trained_targets is None or "cf" in trained_targets) and "cf_emb" in out:
        parts.append(F.normalize(out["cf_emb"].float(), dim=-1))
    if (trained_targets is None or "clap2" in trained_targets) and "clap2_emb" in out:
        parts.append(F.normalize(out["clap2_emb"].float(), dim=-1))
    if not parts:
        fallback_k = "mulan_emb" if "mulan_emb" in out else next(iter(out))
        parts.append(F.normalize(out[fallback_k].float(), dim=-1))
    return torch.cat(parts, dim=-1)


def compute_empirical_val_cosine_and_null(
    preds: np.ndarray,
    targets: np.ndarray,
    *,
    n_perms: int = 5,
    seed: int = 7,
) -> tuple[float, float]:
    """Compute L2-normalized mean cosine similarity and permutation null mean."""
    p = np.asarray(preds, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    p = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    cos = float(np.mean(np.sum(p * t, axis=1)))
    rng = np.random.default_rng(int(seed))
    nulls = []
    for _ in range(max(1, int(n_perms))):
        perm = rng.permutation(len(t))
        nulls.append(float(np.mean(np.sum(p * t[perm], axis=1))))
    return cos, float(np.mean(nulls))


def evaluate_mtt_frozen_probe(
    emb: np.ndarray,
    train_mask: np.ndarray,
    labels: np.ndarray,
    *,
    placebo_emb: np.ndarray | None = None,
    alpha: float = 10.0,
    n_null_perms: int = 5,
    seed: int = 7,
    raise_on_gate3_fail: bool = True,
) -> dict[str, Any]:
    """Zero-leakage MagnaTagATune Top-50 ROC-AUC linear probe with Gate 1 + Gate 3 verification."""
    x = np.asarray(emb, dtype=np.float64)
    tr = np.asarray(train_mask, dtype=bool)
    ev = ~tr
    y = np.asarray(labels, dtype=np.float64)

    def _fit_probe(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        w = fit_shrinkage_zca_whitener(data["x"][tr])
        z_tr = apply_whitener(data["x"][tr], w)
        coef = fit_closed_form_ridge(z_tr, data["y"][tr], alpha=alpha)
        return {"mean": w["mean"], "proj": w["proj"], "coef": coef}

    gate1 = assert_zero_leakage(
        _fit_probe,
        {"x": x, "y": y},
        held_mask=ev,
        atol=1e-5,
        seed=seed + 11,
    )

    art = _fit_probe({"x": x, "y": y})
    z_ev = apply_whitener(x[ev], {"mean": art["mean"], "proj": art["proj"]})
    scores_ev = z_ev @ art["coef"]
    auc = fast_macro_roc_auc(scores_ev, y[ev])

    rng = np.random.default_rng(seed + 17)
    null_aucs = []
    y_ev = y[ev]
    for _ in range(max(1, int(n_null_perms))):
        perm = rng.permutation(len(y_ev))
        null_aucs.append(fast_macro_roc_auc(scores_ev, y_ev[perm]))
    null_mean = float(np.mean(null_aucs))

    placebo_auc: float | None = None
    if placebo_emb is not None:
        xp = np.asarray(placebo_emb, dtype=np.float64)
        ap = _fit_probe({"x": xp, "y": y})
        zp_ev = apply_whitener(xp[ev], {"mean": ap["mean"], "proj": ap["proj"]})
        placebo_auc = fast_macro_roc_auc(zp_ev @ ap["coef"], y_ev)

    try:
        gate3 = assert_beats_placebo_and_null(
            candidate_score=auc,
            baseline_score=placebo_auc if placebo_auc is not None else null_mean,
            placebo_score=placebo_auc,
            null_scores=null_aucs,
            min_delta=1e-4,
            null_chance=0.5,
            null_tol=0.08,
        )
    except HardGateViolation as exc:
        if raise_on_gate3_fail:
            raise
        gate3 = {"passed": False, "error": str(exc)}

    return {
        "mtt_roc_auc": round(float(auc), 5),
        "mtt_null_auc": round(null_mean, 5),
        "mtt_placebo_auc": round(float(placebo_auc), 5) if placebo_auc is not None else None,
        "n_train": int(tr.sum()),
        "n_eval": int(ev.sum()),
        "n_tags": int(y.shape[1]),
        "gate1_zero_leakage": gate1,
        "gate3_beats_placebo_and_null": gate3,
    }


def _score_p6_pure_audio_users(
    z_all: np.ndarray,
    train_mask: np.ndarray,
    user_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Pure-Audio cosine user scores `(U, N_eval)` using strictly `train_mask` user positives."""
    tr = np.asarray(train_mask, dtype=bool)
    ev = ~tr
    u_y = np.asarray(user_labels, dtype=bool)
    n_u = u_y.shape[0]
    z_ev = z_all[ev].astype(np.float64)
    scores = np.zeros((n_u, int(ev.sum())), dtype=np.float64)
    valid_user = np.zeros(n_u, dtype=bool)
    for ui in range(n_u):
        tr_pos = u_y[ui] & tr
        if not np.any(tr_pos):
            continue
        proto = z_all[tr_pos].astype(np.float64).mean(axis=0)
        norm = float(np.linalg.norm(proto))
        if norm <= 1e-12:
            continue
        proto /= norm
        scores[ui] = z_ev @ proto
        valid_user[ui] = True
    return scores, valid_user


def evaluate_p6_pure_audio_and_bits(
    emb: np.ndarray,
    train_mask: np.ndarray,
    user_labels: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    placebo_emb: np.ndarray | None = None,
    cal_user_frac: float = 0.40,
    n_null_perms: int = 5,
    seed: int = 7,
    raise_on_gate3_fail: bool = True,
) -> dict[str, Any]:
    """Zero-leakage `bench_p6` Pure-Audio NDCG@20 + `bits_per_play` + `bits_saved_vs_pop` + Gates 1/2/3.

    Disjointness guarantees:
      - Track whitener & user prototypes use strictly `train_mask` tracks (`ev = ~train_mask` untouched).
      - Softmax temperature `tau` and popularity prior `pop_prior` are fit strictly on `cal_users`
        (disjoint 40% user subset) and evaluated unchanged on `eval_users` (remaining 60% users).
    """
    x = np.asarray(emb, dtype=np.float64)
    tr = np.asarray(train_mask, dtype=bool)
    ev = ~tr
    u_y = np.asarray(user_labels, dtype=bool)
    arts = np.asarray(track_artist_id, dtype=np.int64)
    n_u = u_y.shape[0]

    # Deterministic disjoint user partition for temperature calibration & train-user pop prior
    rng_u = np.random.default_rng(seed + 101)
    u_perm = rng_u.permutation(n_u)
    n_cal = max(1, min(n_u - 1, int(round(n_u * float(cal_user_frac)))))
    cal_u_mask = np.zeros(n_u, dtype=bool)
    cal_u_mask[u_perm[:n_cal]] = True
    eval_u_mask = ~cal_u_mask

    # Gate 1a: Track-level zero leakage (perturbing held-out tracks must not change whitener)
    gate1_tracks = assert_zero_leakage(
        lambda d: fit_shrinkage_zca_whitener(d["x"][tr]),
        {"x": x},
        held_mask=ev,
        atol=1e-5,
        seed=seed + 23,
    )

    whitener = fit_shrinkage_zca_whitener(x[tr])
    z_all = apply_whitener(x, whitener)
    scores_ev, valid_u = _score_p6_pure_audio_users(z_all, tr, u_y)
    y_ev = u_y[:, ev]

    # Gate 1b: User-level zero leakage (perturbing eval_users must not change calibrated tau or pop_prior)
    def _fit_user_cal(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        sc_u = data["scores"]
        ym_u = data["y_ev"].astype(bool)
        vu = data["valid_u"].astype(bool)
        cal_valid = cal_u_mask & vu & (ym_u.sum(axis=1) > 0)
        cal_rep = calibrate_softmax_temperature(sc_u[cal_valid], ym_u[cal_valid])
        # Popularity prior fit strictly on calibration users (train-user play counts + smoothing)
        pop = ym_u[cal_u_mask].sum(axis=0).astype(np.float64) + 1.0
        pop = pop / np.sum(pop)
        return {"tau": np.array([cal_rep["tau"]], dtype=np.float64), "pop_prior": pop}

    gate1_users = assert_zero_leakage(
        _fit_user_cal,
        {"scores": scores_ev, "y_ev": y_ev, "valid_u": valid_u},
        held_mask=eval_u_mask,
        atol=1e-6,
        seed=seed + 29,
    )

    cal_art = _fit_user_cal({"scores": scores_ev, "y_ev": y_ev, "valid_u": valid_u})
    tau_cal = float(cal_art["tau"][0])
    pop_prior = cal_art["pop_prior"]

    # Evaluate NDCG@20 on all valid users (matching Wave 2B) AND strictly held-out eval_users
    active_all = valid_u & (y_ev.sum(axis=1) > 0)
    active_eval = eval_u_mask & active_all
    ndcg20_all = fast_ndcg_at_k(scores_ev[active_all], y_ev[active_all], k=20)
    ndcg20_eval_u = fast_ndcg_at_k(scores_ev[active_eval], y_ev[active_eval], k=20)

    # Canonical bits_per_play + bits_saved_vs_pop strictly on held-out eval_users with cal_users tau & pop_prior
    bits_metrics = compute_bits_per_play_metrics(
        scores_ev[active_eval],
        y_ev[active_eval],
        tau=tau_cal,
        pop_prior=pop_prior,
    )

    # Gate 2: Depth variance flatness on strictly held-out unseen-artist tracks
    gate2_depth = assert_depth_variance_flat(
        scores_ev[active_all],
        arts[ev],
        max_ratio=1.05,
        fallback_to_max_depth=True,
    )

    # Empirical label-shuffle null & step-0 placebo for Gate 3
    rng_n = np.random.default_rng(seed + 31)
    null_ndcgs = []
    sc_act = scores_ev[active_all]
    y_act = y_ev[active_all]
    for _ in range(max(1, int(n_null_perms))):
        perm = rng_n.permutation(y_act.shape[1])
        null_ndcgs.append(fast_ndcg_at_k(sc_act, y_act[:, perm], k=20))
    null_mean = float(np.mean(null_ndcgs))

    placebo_ndcg: float | None = None
    placebo_bpp: float | None = None
    if placebo_emb is not None:
        xp = np.asarray(placebo_emb, dtype=np.float64)
        wp = fit_shrinkage_zca_whitener(xp[tr])
        zp = apply_whitener(xp, wp)
        sp_ev, vp_u = _score_p6_pure_audio_users(zp, tr, u_y)
        act_p = vp_u & (y_ev.sum(axis=1) > 0)
        placebo_ndcg = fast_ndcg_at_k(sp_ev[act_p], y_ev[act_p], k=20)
        cal_p = _fit_user_cal({"scores": sp_ev, "y_ev": y_ev, "valid_u": vp_u})
        act_pe = eval_u_mask & act_p
        bp_p = compute_bits_per_play_metrics(
            sp_ev[act_pe], y_ev[act_pe], tau=float(cal_p["tau"][0]), pop_prior=cal_p["pop_prior"]
        )
        placebo_bpp = float(bp_p["bits_per_play"])

    try:
        gate3 = assert_beats_placebo_and_null(
            candidate_score=ndcg20_all,
            baseline_score=placebo_ndcg if placebo_ndcg is not None else null_mean,
            placebo_score=placebo_ndcg,
            null_scores=null_ndcgs,
            min_delta=1e-4,
        )
    except HardGateViolation as exc:
        if raise_on_gate3_fail:
            raise
        gate3 = {"passed": False, "error": str(exc)}

    return {
        "p6_ndcg20": round(float(ndcg20_all), 5),
        "p6_ndcg20_eval_users": round(float(ndcg20_eval_u), 5),
        "p6_null_ndcg20": round(null_mean, 5),
        "p6_placebo_ndcg20": round(float(placebo_ndcg), 5) if placebo_ndcg is not None else None,
        "bits_per_play": round(float(bits_metrics["bits_per_play"]), 5),
        "bits_per_play_micro": round(float(bits_metrics["bits_per_play_micro"]), 5),
        "bits_saved_vs_uniform": round(float(bits_metrics["bits_saved_vs_uniform"]), 5),
        "bits_saved_vs_pop": round(float(bits_metrics["bits_saved_vs_pop"]), 5),
        "pop_bits": round(float(bits_metrics["pop_bits"]), 5),
        "uniform_bits": round(float(bits_metrics["uniform_bits"]), 5),
        "calibrated_tau": round(tau_cal, 5),
        "placebo_bits_per_play": round(placebo_bpp, 5) if placebo_bpp is not None else None,
        "n_train_tracks": int(tr.sum()),
        "n_eval_tracks": int(ev.sum()),
        "n_cal_users": int(cal_u_mask.sum()),
        "n_eval_users": int(active_eval.sum()),
        "gate1_tracks_zero_leakage": gate1_tracks,
        "gate1_users_zero_leakage": gate1_users,
        "gate2_depth_variance_flat": gate2_depth,
        "gate3_beats_placebo_and_null": gate3,
    }


def verify_all_four_hard_gates(
    *,
    val_emb: np.ndarray,
    val_targets: np.ndarray,
    val_cos: float,
    val_placebo_cos: float,
    val_null_cos: float,
    p6_scores_for_depth: np.ndarray,
    p6_eval_artist_ids: np.ndarray,
    model_with_grads: torch.nn.Module,
    seed: int = 7,
) -> dict[str, Any]:
    """Execute unified `run_hard_gates(..., require_all=True)` covering all 4 mandatory gates."""
    n = len(val_emb)
    rng = np.random.default_rng(seed + 41)
    perm = rng.permutation(n)
    split = max(1, min(n - 1, int(0.65 * n)))
    held_mask = np.zeros(n, dtype=bool)
    held_mask[perm[split:]] = True

    def _fit_val_probe(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        tr = ~held_mask
        w = fit_shrinkage_zca_whitener(d["x"][tr])
        z_tr = apply_whitener(d["x"][tr], w)
        coef = fit_closed_form_ridge(z_tr, d["y"][tr], alpha=10.0)
        return {"mean": w["mean"], "proj": w["proj"], "coef": coef}

    return run_hard_gates(
        zero_leakage={
            "fit_fn": _fit_val_probe,
            "clean_data": {"x": np.asarray(val_emb, dtype=np.float64), "y": np.asarray(val_targets, dtype=np.float64)},
            "held_mask": held_mask,
            "atol": 1e-5,
            "seed": seed + 43,
        },
        depth_variance={
            "scores": p6_scores_for_depth,
            "track_artist_id": p6_eval_artist_ids,
            "max_ratio": 1.05,
            "fallback_to_max_depth": True,
        },
        placebo_and_null={
            "candidate_score": float(val_cos),
            "baseline_score": float(val_placebo_cos),
            "placebo_score": float(val_placebo_cos),
            "null_scores": [float(val_null_cos)],
            "min_delta": 1e-3,
            "null_chance": None,
        },
        neural_health={
            "model": model_with_grads,
            "max_dead_grad_frac": 0.05,
        },
        require_all=True,
    )


def export_and_verify_encoder_v2_onnx(
    model: EigenRhythmEncoderV2,
    out_dir: str | Path,
    *,
    chunk_samples: int = CHUNK_SAMPLES,
    opset: int = 18,
    export_int8: bool = True,
) -> dict[str, Any]:
    """Export `EigenRhythmEncoderV2` external-STFT serving graph to FP32 (+ optional INT8) ONNX and verify parity."""
    import os
    import onnx

    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    fp32_path = out_d / f"encoder_v2_{model.cfg.backbone_type}_fp32.onnx"

    m_cpu = model.eval().cpu()
    prev_drop = m_cpu.token_drop_ratio
    m_cpu.set_token_drop_ratio(0.0)
    try:
        wrapper = EncoderV2ServingWrapper(m_cpu, external_stft=True).eval()
        n_frames = int(chunk_samples) // int(m_cpu.cfg.hop_length if hasattr(m_cpu, "cfg") else HOP_LENGTH)
        n_channels = int(m_cpu.frontend.out_channels)
        rng = torch.Generator().manual_seed(123)
        # Use B=2 dummy input so Dynamo/torch.export never 0/1-specializes the batch dim to static 1
        dummy_feats = torch.randn(2, n_channels, n_frames, dtype=torch.float32, generator=rng)
        dummy_aux = torch.randn(2, n_frames, 4, dtype=torch.float32, generator=rng)

        batch_dim = torch.export.Dim("batch", min=1, max=32)
        torch.onnx.export(
            wrapper,
            (dummy_feats, dummy_aux),
            str(fp32_path),
            opset_version=opset,
            input_names=ONNX_INPUT_NAMES,
            output_names=ONNX_OUTPUT_NAMES,
            dynamic_shapes={"x": {0: batch_dim}, "aux_stats": {0: batch_dim}},
            dynamo=True,
            external_data=False,
        )
        sidecar = fp32_path.with_name(fp32_path.name + ".data")
        if sidecar.exists():
            proto = onnx.load(str(fp32_path), load_external_data=True)
            tmp = fp32_path.with_name(f".tmp_{fp32_path.name}")
            onnx.save_model(proto, str(tmp), save_as_external_data=False)
            os.replace(tmp, fp32_path)
            sidecar.unlink(missing_ok=True)

        # Verify parity on batch=2 unseen inputs
        test_feats = torch.randn(2, n_channels, n_frames, dtype=torch.float32, generator=rng)
        test_aux = torch.randn(2, n_frames, 4, dtype=torch.float32, generator=rng)
        with torch.no_grad():
            pt_outs = [t.numpy() for t in wrapper(test_feats, test_aux)]

        def _check_ort(path: Path) -> dict[str, dict[str, float]]:
            sess = _make_ort_session(path, intra_threads=2)
            ort_outs = sess.run(
                ONNX_OUTPUT_NAMES,
                {"feats": test_feats.numpy(), "aux_stats": test_aux.numpy()},
            )
            rep: dict[str, dict[str, float]] = {}
            for name, pt_a, ort_a in zip(ONNX_OUTPUT_NAMES, pt_outs, ort_outs):
                pf = np.asarray(pt_a, dtype=np.float64).reshape(-1)
                of = np.asarray(ort_a, dtype=np.float64).reshape(-1)
                denom = float(np.linalg.norm(pf) * np.linalg.norm(of))
                cos = 1.0 if denom < 1e-12 else float(np.dot(pf, of) / denom)
                max_abs = float(np.max(np.abs(pf - of)))
                rep[name] = {"cosine": round(cos, 6), "max_abs_diff": round(max_abs, 6)}
            return rep

        fp32_parity = _check_ort(fp32_path)
        result: dict[str, Any] = {
            "backbone_type": model.cfg.backbone_type,
            "fp32_onnx_path": str(fp32_path),
            "fp32_size_mb": round(fp32_path.stat().st_size / (1024.0 ** 2), 2),
            "fp32_parity": fp32_parity,
            "fp32_min_cosine": min(v["cosine"] for v in fp32_parity.values()),
            "fp32_max_abs_diff": max(v["max_abs_diff"] for v in fp32_parity.values()),
        }

        if export_int8:
            int8_path = out_d / f"encoder_v2_{model.cfg.backbone_type}_int8.onnx"
            quantize_dynamic_int8_onnx(fp32_path, int8_path)
            int8_parity = _check_ort(int8_path)
            result.update({
                "int8_onnx_path": str(int8_path),
                "int8_size_mb": round(int8_path.stat().st_size / (1024.0 ** 2), 2),
                "int8_parity": int8_parity,
                "int8_min_cosine": min(v["cosine"] for v in int8_parity.values()),
                "int8_max_abs_diff": max(v["max_abs_diff"] for v in int8_parity.values()),
            })
        return result
    finally:
        m_cpu.set_token_drop_ratio(prev_drop)
