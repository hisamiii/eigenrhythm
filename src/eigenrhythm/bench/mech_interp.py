"""Lightweight Mechanistic Interpretability Suite for `encoder_v1` / `encoder_v2` (`#578`).

Three fast, zero-leakage diagnostic pillars designed for local GPU execution (~2-3m on Radeon 8060S):
  1. **Top-k Sparse Autoencoder (SAE) Shortcut Auditor**:
     Trains a Top-k SAE with AuxK dead-latent revival strictly on a disjoint artist train split,
     then evaluates held-out reconstruction R^2, L0 sparsity, dead-latent %, and linear correlations
     of active latents against shortcut confounders (popularity, `dynamics_16` / `mix_db` loudness)
     and semantic targets (tempo/energy, genre/tag, vocal presence).
  2. **Layer-wise Linear CKA & Probes across Trunk Depth**:
     Extracts per-layer pooled representations across all trunk layers of `EigenRhythmEncoderV1`
     or `EncoderV2Base`, computes exact centered Linear CKA (self-matrix + optional Stage-1 vs Stage-2
     cross-CKA), and fits train-only disjoint-artist linear probes across depth for acoustic tags,
     loudness/popularity shortcuts, and vocal/instrumental presence.
  3. **Causal Head & Temporal Segment Ablation**:
     Zeroes or mean-ablates individual readout heads (`cf_emb`, `mulan_emb`, `clap2_emb`,
     `stream_mix`, `stream_stems`, optional `mert_emb`) and temporal chunks (`early`/`mid`/`late`)
     and measures exact `bench_p6` 1k `cold_ndcg@20` and disjoint-val calibrated `bits_per_play`
     deltas, plus live trunk `K=6` segment causal drift.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.bench.bench_1k_p6 import (
    MACRO_GENRES,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_harness import (
    _masks_from_pools_and_targets,
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
)
from eigenrhythm.bench.eval_suite import fast_roc_auc, rank_metrics_from_top
from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped, load_fast_pack
from eigenrhythm.bench.phase6g import make_p6g_v3_config
from eigenrhythm.bench.phase7_eval import _l2_norm, _pca_whiten_safe
from eigenrhythm.bench.underground_1k.evaluate import fast_pr_auc
from eigenrhythm.bench.v2_suite import _decode_chunk_to_stft, load_encoder_checkpoint
from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1, _build_rope_cache
from eigenrhythm.encoder_v2.model import EncoderV2Base
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
)

log = logging.getLogger(__name__)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{os.getpid()}_{path.name}")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def make_disjoint_artist_split(
    track_artist_id: np.ndarray,
    *,
    eval_frac: float = 0.20,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically partition tracks into disjoint train/eval masks by artist ID (zero leakage)."""
    arts = np.asarray(track_artist_id, dtype=np.int64)
    uniq = np.unique(arts)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(uniq)
    n_eval = max(1, int(round(float(eval_frac) * len(uniq))))
    eval_arts = set(int(a) for a in perm[:n_eval])
    eval_mask = np.array([int(a) in eval_arts for a in arts], dtype=bool)
    train_mask = ~eval_mask
    if not np.any(train_mask) or not np.any(eval_mask):
        raise ValueError("Disjoint artist split produced an empty train or eval partition")
    return train_mask, eval_mask


# ---------------------------------------------------------------------------
# 1. Top-k Sparse Autoencoder (SAE) Shortcut Auditor
# ---------------------------------------------------------------------------


class TopKSparseAutoencoder(nn.Module):
    """Top-k Sparse Autoencoder with unit-norm decoder columns and optional AuxK dead-latent loss."""

    def __init__(self, d_in: int, n_latents: int, k: int = 32):
        super().__init__()
        if int(k) <= 0 or int(k) > int(n_latents):
            raise ValueError(f"k={k} must be in [1, n_latents={n_latents}]")
        self.d_in = int(d_in)
        self.n_latents = int(n_latents)
        self.k = int(k)

        self.b_pre = nn.Parameter(torch.zeros(self.d_in, dtype=torch.float32))
        self.encoder = nn.Linear(self.d_in, self.n_latents, bias=True)
        self.decoder = nn.Linear(self.n_latents, self.d_in, bias=False)
        with torch.no_grad():
            # Tie initial encoder transpose to unit-norm decoder columns (Gao et al. 2024).
            nn.init.kaiming_uniform_(self.decoder.weight, a=math.sqrt(5))
            self.normalize_decoder_()
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Project decoder dictionary columns (`weight[:, j]`) onto the unit L2 sphere."""
        w = self.decoder.weight
        norms = w.norm(dim=0, keepdim=True).clamp(min=1e-8)
        w.div_(norms)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sparse Top-k `latents (B, M)` and raw pre-ReLU `pre_acts (B, M)`."""
        pre_acts = self.encoder(x - self.b_pre)
        relu_acts = F.relu(pre_acts)
        top_vals, top_idx = torch.topk(relu_acts, k=self.k, dim=-1, sorted=False)
        latents = torch.zeros_like(relu_acts)
        latents.scatter_(-1, top_idx, top_vals)
        return latents, pre_acts

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents) + self.b_pre

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latents, pre_acts = self.encode(x)
        recon = self.decode(latents)
        return recon, latents, pre_acts


def _ridge_r2_train_eval(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    lam: float = 10.0,
) -> tuple[float, float]:
    """Fit zero-leakage Ridge probe on `(X_tr, y_tr)` and return `(r2, pearson_r)` on `(X_ev, y_ev)`."""
    xtr = np.asarray(X_tr, dtype=np.float64)
    xev = np.asarray(X_ev, dtype=np.float64)
    ytr = np.asarray(y_tr, dtype=np.float64).reshape(-1)
    yev = np.asarray(y_ev, dtype=np.float64).reshape(-1)

    mu_x = xtr.mean(axis=0, keepdims=True)
    sd_x = xtr.std(axis=0, keepdims=True)
    sd_x = np.where(sd_x > 1e-8, sd_x, 1.0)
    xtr_z = (xtr - mu_x) / sd_x
    xev_z = (xev - mu_x) / sd_x

    mu_y = float(ytr.mean())
    ytr_c = ytr - mu_y
    n_tr, d = xtr_z.shape
    if d <= n_tr:
        A = xtr_z.T @ xtr_z + float(lam) * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(A, xtr_z.T @ ytr_c)
        pred = mu_y + xev_z @ w
    else:
        K = xtr_z @ xtr_z.T + float(lam) * np.eye(n_tr, dtype=np.float64)
        alpha = np.linalg.solve(K, ytr_c)
        pred = mu_y + (xev_z @ xtr_z.T) @ alpha

    ss_res = float(np.sum((yev - pred) ** 2))
    ss_tot = float(np.sum((yev - yev.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    p_std = float(pred.std())
    y_std = float(yev.std())
    if p_std > 1e-12 and y_std > 1e-12:
        r = float(np.corrcoef(pred, yev)[0, 1])
    else:
        r = 0.0
    return r2, r


def train_topk_sae_and_audit_shortcuts(
    embeddings: np.ndarray,
    targets: dict[str, np.ndarray],
    *,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    target_col_names: dict[str, Sequence[str]] | None = None,
    n_latents: int = 2048,
    k: int = 32,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 3e-3,
    auxk_coef: float = 0.03125,
    device: str | torch.device = "cpu",
    seed: int = 7,
) -> dict[str, Any]:
    """Train a Top-k SAE strictly on `train_mask` and audit reconstruction + shortcuts on `eval_mask`."""
    t0 = time.perf_counter()
    X = np.asarray(embeddings, dtype=np.float32)
    tr_m = np.asarray(train_mask, dtype=bool)
    ev_m = np.asarray(eval_mask, dtype=bool)
    if np.any(tr_m & ev_m):
        raise ValueError("SAE train_mask and eval_mask must be strictly disjoint (zero leakage)")
    if not np.any(tr_m) or not np.any(ev_m):
        raise ValueError("SAE train_mask and eval_mask must both be non-empty")

    X_tr = X[tr_m]
    X_ev = X[ev_m]
    d_in = int(X.shape[1])

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    sae = TopKSparseAutoencoder(d_in=d_in, n_latents=int(n_latents), k=int(k)).to(device)
    with torch.no_grad():
        sae.b_pre.copy_(torch.from_numpy(X_tr.mean(axis=0)).to(device))

    opt = torch.optim.Adam(sae.parameters(), lr=float(lr))
    x_tr_t = torch.from_numpy(X_tr).to(device)
    n_tr = x_tr_t.shape[0]
    bs = min(int(batch_size), n_tr)
    k_aux = min(int(n_latents) // 4, max(int(k) * 2, 16))
    steps_since_fired = torch.zeros(int(n_latents), device=device, dtype=torch.int64)
    dead_step_thresh = max(10, int(math.ceil(n_tr / max(bs, 1))))

    sae.train()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    for _ep in range(int(epochs)):
        perm = torch.randperm(n_tr, generator=gen)
        for i0 in range(0, n_tr, bs):
            idx = perm[i0 : i0 + bs]
            xb = x_tr_t[idx]
            recon, latents, pre_acts = sae(xb)
            err = xb - recon
            mse = err.pow(2).mean()

            fired = (latents > 0.0).any(dim=0)
            steps_since_fired = torch.where(fired, torch.zeros_like(steps_since_fired), steps_since_fired + 1)

            loss = mse
            if float(auxk_coef) > 0.0 and k_aux > 0:
                dead_mask = steps_since_fired >= dead_step_thresh
                n_dead_cur = int(dead_mask.sum().item())
                if n_dead_cur > 0:
                    k_eff = min(k_aux, n_dead_cur)
                    dead_pre = torch.where(dead_mask.unsqueeze(0), pre_acts, torch.full_like(pre_acts, -1e9))
                    av, ai = torch.topk(dead_pre, k=k_eff, dim=-1, sorted=False)
                    # Use smooth positive softplus on raw pre-ReLU dead activations so even strictly
                    # negative dead latents receive non-zero revival gradients (`sigmoid(av) > 0`).
                    av = F.softplus(av)
                    aux_lat = torch.zeros_like(pre_acts)
                    aux_lat.scatter_(-1, ai, av)
                    aux_recon = sae.decoder(aux_lat)
                    aux_loss = (err.detach() - aux_recon).pow(2).mean()
                    loss = loss + float(auxk_coef) * aux_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Remove gradient component parallel to decoder columns before step
            if sae.decoder.weight.grad is not None:
                with torch.no_grad():
                    w = sae.decoder.weight
                    g = w.grad
                    proj = (g * w).sum(dim=0, keepdim=True) * w
                    g.sub_(proj)
            opt.step()
            sae.normalize_decoder_()

    # Held-out evaluation (strictly on eval_mask)
    sae.eval()
    with torch.no_grad():
        def _infer(arr_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            recons, lats = [], []
            for i0 in range(0, len(arr_np), 512):
                xb = torch.from_numpy(arr_np[i0 : i0 + 512]).to(device)
                rc, lt, _ = sae(xb)
                recons.append(rc.cpu().numpy())
                lats.append(lt.cpu().numpy())
            return np.concatenate(recons, axis=0), np.concatenate(lats, axis=0)

        _, Z_tr = _infer(X_tr)
        X_ev_hat, Z_ev = _infer(X_ev)

    ss_res = float(np.sum((X_ev.astype(np.float64) - X_ev_hat.astype(np.float64)) ** 2))
    ss_tot = float(np.sum((X_ev.astype(np.float64) - X_ev.astype(np.float64).mean(axis=0, keepdims=True)) ** 2))
    recon_r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    x_ev_n = _l2_norm(X_ev, axis=1)
    x_hat_n = _l2_norm(X_ev_hat, axis=1)
    recon_cos = float(np.mean(np.sum(x_ev_n * x_hat_n, axis=1)))

    l0_per_sample = (Z_ev > 0.0).sum(axis=1).astype(np.float64)
    fire_rate = (Z_ev > 0.0).mean(axis=0)
    dead_mask_ev = fire_rate == 0.0
    # Strictly non-dead ultra-rare threshold (scales cleanly when N_ev < 10_000 so ultra_rare != dead)
    ultra_rare_thresh = max(1e-4, 2.0 / float(max(len(Z_ev), 1)))
    ultra_rare_mask_ev = (fire_rate > 0.0) & (fire_rate < ultra_rare_thresh)

    # Latent-to-target linear correlation audit on held-out eval_mask
    z_std = Z_ev.std(axis=0)
    active_idx = np.flatnonzero(z_std > 1e-10)
    Z_act = Z_ev[:, active_idx].astype(np.float64)
    Z_act_c = Z_act - Z_act.mean(axis=0, keepdims=True)
    Z_act_n = Z_act_c / np.maximum(np.linalg.norm(Z_act_c, axis=0, keepdims=True), 1e-12)

    col_names_map = target_col_names or {}
    shortcut_audit: dict[str, Any] = {}
    for tname, raw_t in targets.items():
        arr = np.asarray(raw_t, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] != X.shape[0]:
            raise ValueError(f"Target {tname!r} has {arr.shape[0]} rows, expected {X.shape[0]}")
        t_tr = arr[tr_m]
        t_ev = arr[ev_m]
        n_cols = t_ev.shape[1]
        cnames = list(col_names_map.get(tname, [f"{tname}_{j}" if n_cols > 1 else tname for j in range(n_cols)]))

        tc = t_ev - t_ev.mean(axis=0, keepdims=True)
        t_norms = np.linalg.norm(tc, axis=0, keepdims=True)
        valid_cols = t_norms.ravel() > 1e-12
        tc_n = np.zeros_like(tc)
        tc_n[:, valid_cols] = tc[:, valid_cols] / t_norms[:, valid_cols]

        if len(active_idx) > 0 and np.any(valid_cols):
            corr_mat = Z_act_n.T @ tc_n  # (n_active, n_cols)
            abs_corr = np.abs(corr_mat)
            max_per_latent = abs_corr.max(axis=1)
            best_col_per_latent = abs_corr.argmax(axis=1)
            order = np.argsort(-max_per_latent)
            top_latents = []
            for rank_i in order[:5]:
                li = int(active_idx[rank_i])
                ci = int(best_col_per_latent[rank_i])
                r_val = float(corr_mat[rank_i, ci])
                top_latents.append({
                    "latent_idx": li,
                    "target_col": cnames[ci] if ci < len(cnames) else f"col_{ci}",
                    "pearson_r": round(r_val, 5),
                    "abs_r": round(abs(r_val), 5),
                    "fire_rate": round(float(fire_rate[li]), 5),
                })
            max_abs_r = float(max_per_latent[order[0]])
            mean_top5 = float(np.mean(max_per_latent[order[: min(5, len(order))]]))
            frac_gt_30 = float(np.mean(max_per_latent > 0.30))
        else:
            top_latents = []
            max_abs_r = 0.0
            mean_top5 = 0.0
            frac_gt_30 = 0.0

        # Out-of-sample Ridge probe from sparse SAE latents to target(s)
        col_r2s, col_rs = [], []
        for cj in range(n_cols):
            if not valid_cols[cj]:
                continue
            r2_j, r_j = _ridge_r2_train_eval(Z_tr, t_tr[:, cj], Z_ev, t_ev[:, cj], lam=50.0)
            col_r2s.append(r2_j)
            col_rs.append(abs(r_j))
        shortcut_audit[tname] = {
            "n_cols": int(n_cols),
            "max_abs_r": round(max_abs_r, 5),
            "mean_top5_abs_r": round(mean_top5, 5),
            "frac_active_latents_abs_r_gt_0_30": round(frac_gt_30, 5),
            "sae_linear_probe_mean_r2": round(float(np.mean(col_r2s)), 5) if col_r2s else 0.0,
            "sae_linear_probe_max_r2": round(float(np.max(col_r2s)), 5) if col_r2s else 0.0,
            "sae_linear_probe_max_abs_r": round(float(np.max(col_rs)), 5) if col_rs else 0.0,
            "top_latents": top_latents,
        }

    return {
        "d_in": d_in,
        "n_latents": int(n_latents),
        "k_target": int(k),
        "n_train": int(tr_m.sum()),
        "n_eval": int(ev_m.sum()),
        "recon_r2": round(recon_r2, 5),
        "recon_cosine_sim": round(recon_cos, 5),
        "l0_mean": round(float(l0_per_sample.mean()), 4),
        "l0_std": round(float(l0_per_sample.std()), 4),
        "dead_latent_frac": round(float(dead_mask_ev.mean()), 5),
        "ultra_rare_latent_frac": round(float(ultra_rare_mask_ev.mean()), 5),
        "n_active_latents": int(len(active_idx)),
        "shortcut_audit": shortcut_audit,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Layer-wise Linear CKA & Probes across Trunk Depth
# ---------------------------------------------------------------------------


def linear_cka(X: np.ndarray, Y: np.ndarray, *, eps: float = 1e-30) -> float:
    """Compute exact centered Linear CKA (Kornblith et al., 2019) in `[0, 1]`.

    Symmetric (`CKA(X, Y) == CKA(Y, X)`), `CKA(X, X) == 1.0`, invariant to orthogonal
    transformations and isotropic scaling. Pre-normalizes centered matrices by their
    Frobenius norms in `float64` before squaring so small-variance layers do not suffer
    fourth-power underflow. Uses O(N*D^2) covariance formulation when D <= N.
    """
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    if Xa.ndim != 2 or Ya.ndim != 2 or Xa.shape[0] != Ya.shape[0]:
        raise ValueError(f"linear_cka requires 2D arrays with matching N, got {Xa.shape} vs {Ya.shape}")
    if Xa.shape[0] < 2:
        raise ValueError("linear_cka requires N >= 2 samples")

    Xc = Xa - Xa.mean(axis=0, keepdims=True)
    Yc = Ya - Ya.mean(axis=0, keepdims=True)

    thresh = float(eps)
    frob_x = float(np.linalg.norm(Xc, ord="fro"))
    frob_y = float(np.linalg.norm(Yc, ord="fro"))
    raw_x = float(np.linalg.norm(Xa, ord="fro"))
    raw_y = float(np.linalg.norm(Ya, ord="fro"))
    tol_x = max(thresh, 1e-13 * raw_x)
    tol_y = max(thresh, 1e-13 * raw_y)
    if not (math.isfinite(frob_x) and math.isfinite(frob_y)) or frob_x <= tol_x or frob_y <= tol_y:
        return 0.0
    Xc = Xc / frob_x
    Yc = Yc / frob_y

    n, dx = Xc.shape
    dy = Yc.shape[1]
    if max(dx, dy) <= n:
        cross = Yc.T @ Xc
        hsic_xy = float(np.sum(cross * cross))
        g_x = Xc.T @ Xc
        g_y = Yc.T @ Yc
        norm_x = math.sqrt(max(float(np.sum(g_x * g_x)), 0.0))
        norm_y = math.sqrt(max(float(np.sum(g_y * g_y)), 0.0))
    else:
        kx = Xc @ Xc.T
        ky = Yc @ Yc.T
        hsic_xy = float(np.sum(kx * ky))
        norm_x = math.sqrt(max(float(np.sum(kx * kx)), 0.0))
        norm_y = math.sqrt(max(float(np.sum(ky * ky)), 0.0))

    if norm_x <= thresh or norm_y <= thresh:
        return 0.0
    return float(min(1.0, max(0.0, hsic_xy / (norm_x * norm_y))))


def compute_layerwise_cka_matrix(
    layer_reps: Sequence[np.ndarray],
    other_layer_reps: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute full `L x L` self-CKA matrix, adjacent-layer CKA curve, and optional cross-model CKA."""
    L = len(layer_reps)
    mat = np.eye(L, dtype=np.float64)
    for i in range(L):
        for j in range(i + 1, L):
            v = linear_cka(layer_reps[i], layer_reps[j])
            mat[i, j] = v
            mat[j, i] = v
    adj = [round(float(mat[i, i + 1]), 5) for i in range(L - 1)]
    out: dict[str, Any] = {
        "n_layers": L,
        "self_cka_matrix": [[round(float(x), 5) for x in row] for row in mat],
        "adjacent_cka": adj,
        "first_to_last_cka": round(float(mat[0, L - 1]), 5) if L >= 2 else 1.0,
    }
    if other_layer_reps is not None:
        L2 = len(other_layer_reps)
        cmat = np.zeros((L, L2), dtype=np.float64)
        for i in range(L):
            for j in range(L2):
                cmat[i, j] = linear_cka(layer_reps[i], other_layer_reps[j])
        out["cross_cka_matrix"] = [[round(float(x), 5) for x in row] for row in cmat]
        if L == L2:
            out["cross_cka_diag"] = [round(float(cmat[i, i]), 5) for i in range(L)]
    return out


def extract_trunk_layer_representations(
    model: EigenRhythmEncoderV1 | EncoderV2Base,
    feats_arr: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 32,
) -> tuple[list[str], list[np.ndarray]]:
    """Extract mean-pooled `(N, D)` hidden states for every trunk layer of `encoder_v1` or `encoder_v2`."""
    if str(device).startswith("cuda") and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    model.eval()
    model.to(device)
    is_v2 = isinstance(model, EncoderV2Base)
    n = int(feats_arr.shape[0])

    if is_v2:
        layer_names = ["stem"] + [f"early_{i}" for i in range(len(model.early_layers))] + [
            f"upper_{i}" for i in range(model.cfg.effective_upper_layers)
        ]
    else:
        layer_names = ["stem"] + [f"layer_{i}" for i in range(len(model.layers))]

    per_layer_chunks: list[list[np.ndarray]] = [[] for _ in layer_names]

    with torch.no_grad():
        for i0 in range(0, n, int(batch_size)):
            fb = torch.from_numpy(feats_arr[i0 : i0 + int(batch_size)]).to(device=device, dtype=torch.float32)
            h = model.stem(fb)
            batch_reps: list[torch.Tensor] = [h.mean(dim=1)]

            if h.shape[1] <= model.rope_cos.shape[2]:
                cos, sin = model.rope_cos, model.rope_sin
            else:
                cos, sin = _build_rope_cache(h.shape[1], model.cfg.d_model // model.cfg.n_heads)
                cos, sin = cos.to(h.device, h.dtype), sin.to(h.device, h.dtype)

            if is_v2:
                for eblk in model.early_layers:
                    h = eblk(h)
                    batch_reps.append(h.mean(dim=1))
                upper_outs = model._run_upper_stack(h, cos, sin, pos_ids=None)
                for uo in upper_outs:
                    batch_reps.append(uo.mean(dim=1))
            else:
                for blk in model.layers:
                    h = blk(h, cos, sin)
                    batch_reps.append(h.mean(dim=1))

            for li, rep in enumerate(batch_reps):
                per_layer_chunks[li].append(rep.detach().cpu().float().numpy())

    reps = [np.concatenate(chunks, axis=0) for chunks in per_layer_chunks]
    return layer_names, reps


def _ridge_multilabel_auc(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_ev: np.ndarray,
    Y_ev: np.ndarray,
    *,
    lam: float = 50.0,
) -> dict[str, float]:
    """Zero-leakage train-only Ridge multi-label classifier returning macro ROC-AUC and PR-AUC."""
    xtr = np.asarray(X_tr, dtype=np.float64)
    xev = np.asarray(X_ev, dtype=np.float64)
    ytr = np.asarray(Y_tr, dtype=np.float64)
    yev = np.asarray(Y_ev, dtype=np.float64)
    if ytr.ndim == 1:
        ytr = ytr[:, None]
        yev = yev[:, None]

    mu = xtr.mean(axis=0, keepdims=True)
    sd = xtr.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    xtr_z = (xtr - mu) / sd
    xev_z = (xev - mu) / sd

    mu_y = ytr.mean(axis=0, keepdims=True)
    ytr_c = ytr - mu_y
    n_tr, d = xtr_z.shape
    if d <= n_tr:
        W = np.linalg.solve(xtr_z.T @ xtr_z + float(lam) * np.eye(d), xtr_z.T @ ytr_c)
        scores = mu_y + xev_z @ W
    else:
        A = np.linalg.solve(xtr_z @ xtr_z.T + float(lam) * np.eye(n_tr), ytr_c)
        scores = mu_y + (xev_z @ xtr_z.T) @ A

    rocs, prs = [], []
    for c in range(yev.shape[1]):
        yb = (yev[:, c] > 0.5).astype(np.int32)
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        rocs.append(float(fast_roc_auc(scores[:, c], yb)))
        prs.append(float(fast_pr_auc(scores[:, c], yb)))
    return {
        "macro_roc_auc": round(float(np.mean(rocs)), 5) if rocs else 0.5,
        "macro_pr_auc": round(float(np.mean(prs)), 5) if prs else 0.0,
    }


def run_layerwise_probes(
    layer_reps: Sequence[np.ndarray],
    layer_names: Sequence[str],
    *,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    regression_targets: dict[str, np.ndarray] | None = None,
    classification_targets: dict[str, np.ndarray] | None = None,
    lam: float = 50.0,
) -> dict[str, Any]:
    """Fit disjoint-artist train-only linear probes across all trunk layers."""
    tr_m = np.asarray(train_mask, dtype=bool)
    ev_m = np.asarray(eval_mask, dtype=bool)
    if np.any(tr_m & ev_m):
        raise ValueError("Probe train_mask and eval_mask must be strictly disjoint")

    out: dict[str, Any] = {"layer_names": list(layer_names), "regression": {}, "classification": {}}
    for tname, y in (regression_targets or {}).items():
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        curve = []
        for ln, H in zip(layer_names, layer_reps):
            r2, r = _ridge_r2_train_eval(H[tr_m], y_arr[tr_m], H[ev_m], y_arr[ev_m], lam=lam)
            curve.append({"layer": ln, "r2": round(r2, 5), "pearson_r": round(r, 5)})
        best = max(curve, key=lambda item: item["r2"])
        out["regression"][tname] = {"per_layer": curve, "peak_layer": best["layer"], "peak_r2": best["r2"]}

    for tname, y in (classification_targets or {}).items():
        y_arr = np.asarray(y, dtype=np.float64)
        curve = []
        for ln, H in zip(layer_names, layer_reps):
            m = _ridge_multilabel_auc(H[tr_m], y_arr[tr_m], H[ev_m], y_arr[ev_m], lam=lam)
            curve.append({"layer": ln, **m})
        best = max(curve, key=lambda item: item["macro_roc_auc"])
        out["classification"][tname] = {
            "per_layer": curve,
            "peak_layer": best["layer"],
            "peak_roc_auc": best["macro_roc_auc"],
        }
    return out


# ---------------------------------------------------------------------------
# 3. Causal Head & Temporal Segment Ablation
# ---------------------------------------------------------------------------


def _score_multihead_views_for_ablation(
    head_arrays: dict[str, np.ndarray],
    arts: np.ndarray,
    c_train_items: Sequence[Any],
    val_c_train_items: Sequence[Any],
    *,
    head_weights: dict[str, float] | None = None,
    precs: dict[str, np.ndarray] | None = None,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Score `(test_users, val_users)` cleanly from a multi-head embedding dict (3-chunk or 2D)."""
    cfg_v3 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)
    default_w = {
        "cf_emb": 0.40,
        "mulan_emb": 0.22,
        "clap2_emb": 0.22,
        "stream_mix": 0.08,
        "stream_stems": 0.08,
        "mert_emb": 0.16,
    }
    weights = dict(default_w if head_weights is None else head_weights)
    present = [k for k in ("cf_emb", "mulan_emb", "clap2_emb", "mert_emb", "stream_mix", "stream_stems") if k in head_arrays]
    w_sum = sum(weights.get(k, 0.1) for k in present)

    specs: list[UnifiedViewSpec] = []
    for k in present:
        arr = np.asarray(head_arrays[k], dtype=np.float32)
        if arr.ndim == 4:
            # stream_stems: (N, C, 4, D) -> (N, 4*D)
            arr = arr.mean(axis=1).reshape(arr.shape[0], -1)
        elif arr.ndim == 3:
            arr = arr.mean(axis=1)
        # Preserve exact-zero ablation cleanly without NaN
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        is_zero = float(norms.max()) < 1e-10
        if is_zero:
            emb_v = np.zeros_like(arr, dtype=np.float32)
            r_v = np.zeros(arr.shape[0], dtype=np.float32)
        else:
            emb_v = (arr / np.maximum(norms, 1e-8)).astype(np.float32)
            max_col_std = float(emb_v.std(axis=0).max()) if emb_v.size else 0.0
            if k in ("mulan_emb", "clap2_emb", "mert_emb", "stream_mix", "stream_stems") and emb_v.shape[0] > 32:
                # Check per-feature variance across tracks before whitening (mean-ablation collapses axis-0 std to 0!)
                if max_col_std > 1e-6:
                    k_dim = min(256 if k.startswith("stream") else 384, emb_v.shape[1], emb_v.shape[0] - 2)
                    emb_v = _pca_whiten_safe(emb_v, k=k_dim, eps_ratio=0.01, power=0.50, drop_pc1=False, seed=seed)
            r_v = compute_csls_hubness(emb_v, min(20, max(1, emb_v.shape[0] - 1)))

        w = weights.get(k, 0.1) / max(w_sum, 1e-8)
        eb_p = None if (precs is None or is_zero or float(emb_v.std(axis=0).max()) <= 1e-6) else precs.get(k)
        if eb_p is not None and eb_p.shape[0] != emb_v.shape[1]:
            eb_p = None
        specs.append(
            UnifiedViewSpec(
                k, emb_v, r_v,
                w_ridge=w * 0.88,
                w_csls=w * 0.12,
                ridge_lam=10.0,
                ridge_bg=3.0,
                eb_prec=eb_p,
            )
        )

    u = EigenRhythmUnifiedV3(specs, cfg_v3)
    s_test = combine_track_and_artist_coherence(
        *u.score_components(c_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    s_val = combine_track_and_artist_coherence(
        *u.score_components(val_c_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    return s_test, s_val


def run_causal_head_and_segment_ablation(
    head_arrays: dict[str, np.ndarray],
    arts: np.ndarray,
    test_train_items: Sequence[Any],
    test_pools: Sequence[np.ndarray],
    test_targets: Sequence[set[int] | Sequence[int]],
    val_train_items: Sequence[Any],
    val_pools: Sequence[np.ndarray],
    val_targets: Sequence[set[int] | Sequence[int]],
    *,
    pop_prior: np.ndarray | None = None,
    head_weights: dict[str, float] | None = None,
    cap: int | None = 2,
    modes: Sequence[str] = ("zero", "mean"),
    seed: int = 7,
) -> dict[str, Any]:
    """Measure exact causal `cold_ndcg@20` & `bits_per_play` deltas under head & temporal-segment ablation."""
    n_items = int(len(arts))
    test_pm, test_cm = _masks_from_pools_and_targets(n_items, test_pools, test_targets)
    val_pm, val_cm = _masks_from_pools_and_targets(n_items, val_pools, val_targets)

    def _eval_scores(s_te: np.ndarray, s_va: np.ndarray, fixed_tau: float | None = None) -> dict[str, Any]:
        ndcgs = []
        for i in range(len(test_pools)):
            top = (
                fast_rank_subset_artist_capped(s_te[i], test_pools[i], arts, top_k=20, max_per_artist=cap)
                if (cap and cap > 0)
                else np.argsort(-s_te[i][test_pools[i]])[:20]
            )
            if not (cap and cap > 0):
                top = test_pools[i][top]
            ndcgs.append(rank_metrics_from_top(top, test_targets[i])["ndcg"])
        ndcg_mean = float(np.mean(ndcgs))

        cal = calibrate_softmax_temperature(s_va, val_pm, val_cm)
        tau_recal = float(cal["tau"])
        bits_recal = compute_bits_per_play_metrics(s_te, test_pm, test_cm, tau=tau_recal, pop_prior=pop_prior)
        out_m: dict[str, Any] = {
            "cold_ndcg@20": round(ndcg_mean, 5),
            "bits_per_play_recal": round(float(bits_recal["bits_per_play"]), 5),
            "bits_saved_vs_uniform_recal": round(float(bits_recal["bits_saved_vs_uniform"]), 5),
            "bits_saved_vs_pop_recal": round(float(bits_recal["bits_saved_vs_pop"]), 5) if bits_recal.get("bits_saved_vs_pop") is not None else None,
            "val_tau_recal": round(tau_recal, 5),
        }
        if fixed_tau is not None:
            bits_fix = compute_bits_per_play_metrics(s_te, test_pm, test_cm, tau=float(fixed_tau), pop_prior=pop_prior)
            out_m["bits_per_play_fixed_tau"] = round(float(bits_fix["bits_per_play"]), 5)
            out_m["bits_saved_vs_uniform_fixed_tau"] = round(float(bits_fix["bits_saved_vs_uniform"]), 5)
            out_m["bits_saved_vs_pop_fixed_tau"] = (
                round(float(bits_fix["bits_saved_vs_pop"]), 5)
                if bits_fix.get("bits_saved_vs_pop") is not None
                else None
            )
        return out_m

    # Baseline (unablated)
    s_te_base, s_va_base = _score_multihead_views_for_ablation(
        head_arrays, arts, test_train_items, val_train_items, head_weights=head_weights, seed=seed
    )
    base_m = _eval_scores(s_te_base, s_va_base, fixed_tau=None)
    base_tau = float(base_m["val_tau_recal"])
    base_ndcg = float(base_m["cold_ndcg@20"])
    base_bpp = float(base_m["bits_per_play_recal"])

    # 1. Head ablations
    head_results: dict[str, dict[str, Any]] = {}
    perm_rng = np.random.default_rng(int(seed) + 4049)
    for mode in modes:
        head_results[mode] = {}
        for hk in sorted(head_arrays.keys()):
            abl = {k: v for k, v in head_arrays.items()}
            arr = np.asarray(head_arrays[hk], dtype=np.float32)
            if mode == "zero":
                abl[hk] = np.zeros_like(arr)
            elif mode in ("mean", "permute"):
                # Replacing an entire retrieval head with a constant mean vector collapses to a constant
                # unit vector under L2 normalization (rank-invariant no-op bit-identical to `zero`).
                # Permuting track rows preserves the exact marginal mean/norm/covariance while breaking
                # the causal track-to-head link!
                perm_idx = perm_rng.permutation(arr.shape[0])
                abl[hk] = arr[perm_idx].copy()
            else:
                raise ValueError(f"Unknown ablation mode {mode!r}; expected 'zero', 'mean', or 'permute'")
            s_te, s_va = _score_multihead_views_for_ablation(
                abl, arts, test_train_items, val_train_items, head_weights=head_weights, seed=seed
            )
            m = _eval_scores(s_te, s_va, fixed_tau=base_tau)
            m["delta_cold_ndcg@20"] = round(float(m["cold_ndcg@20"]) - base_ndcg, 5)
            m["delta_bits_per_play_fixed_tau"] = round(float(m["bits_per_play_fixed_tau"]) - base_bpp, 5)
            m["delta_bits_per_play_recal"] = round(float(m["bits_per_play_recal"]) - base_bpp, 5)
            head_results[mode][hk] = m

    # 2. Temporal segment ablations (when embeddings have a chunk/segment axis `ndim >= 3`)
    seg_results: dict[str, dict[str, Any]] = {}
    first_arr = next(iter(head_arrays.values()))
    n_segs = int(first_arr.shape[1]) if first_arr.ndim >= 3 else 0
    if n_segs >= 2:
        seg_labels = (
            ["early_chunk_0", "mid_chunk_1", "late_chunk_2"]
            if n_segs == 3
            else [f"segment_{s}" for s in range(n_segs)]
        )
        for mode in modes:
            seg_results[mode] = {}
            for si, slabel in enumerate(seg_labels):
                abl = {}
                for k, v in head_arrays.items():
                    arr = np.asarray(v, dtype=np.float32).copy()
                    if arr.ndim >= 3 and arr.shape[1] == n_segs:
                        if mode == "zero":
                            arr[:, si] = 0.0
                        elif mode == "mean":
                            arr[:, si] = arr[:, si].mean(axis=0, keepdims=True)
                    abl[k] = arr
                s_te, s_va = _score_multihead_views_for_ablation(
                    abl, arts, test_train_items, val_train_items, head_weights=head_weights, seed=seed
                )
                m = _eval_scores(s_te, s_va, fixed_tau=base_tau)
                m["delta_cold_ndcg@20"] = round(float(m["cold_ndcg@20"]) - base_ndcg, 5)
                m["delta_bits_per_play_fixed_tau"] = round(float(m["bits_per_play_fixed_tau"]) - base_bpp, 5)
                m["delta_bits_per_play_recal"] = round(float(m["bits_per_play_recal"]) - base_bpp, 5)
                seg_results[mode][slabel] = m

    return {
        "baseline": base_m,
        "head_ablation": head_results,
        "temporal_segment_ablation": seg_results,
    }


def ablate_trunk_segments_live(
    model: EigenRhythmEncoderV1 | EncoderV2Base,
    feats_arr: np.ndarray,
    aux_arr: np.ndarray,
    *,
    k_segments: int = 6,
    mode: str = "mean",
    device: str | torch.device = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Live causal intervention on input/trunk `K` temporal segments measuring per-head output cosine drift."""
    if str(device).startswith("cuda") and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    model.eval()
    model.to(device)
    n = int(feats_arr.shape[0])
    t_frames = int(feats_arr.shape[2])
    seg_w = t_frames // int(k_segments)
    heads_to_check = ["mulan_emb", "clap2_emb", "cf_emb", "stream_compact"]
    if isinstance(model, EncoderV2Base):
        heads_to_check.append("mert_emb")

    def _run(f_np: np.ndarray, a_np: np.ndarray) -> dict[str, np.ndarray]:
        acc: dict[str, list[np.ndarray]] = {h: [] for h in heads_to_check}
        with torch.no_grad():
            for i0 in range(0, n, int(batch_size)):
                fb = torch.from_numpy(f_np[i0 : i0 + int(batch_size)]).to(device=device, dtype=torch.float32)
                ab = torch.from_numpy(a_np[i0 : i0 + int(batch_size)]).to(device=device, dtype=torch.float32)
                out = model.forward_features(fb, ab, return_teacher=False)
                for h in heads_to_check:
                    v = out[h].detach().cpu().float().numpy()
                    if v.ndim > 2:
                        v = v.reshape(v.shape[0], -1)
                    acc[h].append(v)
        return {h: _l2_norm(np.concatenate(v, axis=0), axis=1) for h, v in acc.items()}

    base_out = _run(feats_arr, aux_arr)
    f_mean = feats_arr.mean(axis=(0, 2), keepdims=True)
    a_mean = aux_arr.mean(axis=(0, 1), keepdims=True)

    per_seg: dict[str, dict[str, float]] = {}
    for si in range(int(k_segments)):
        s0 = si * seg_w
        s1 = t_frames if si == int(k_segments) - 1 else (si + 1) * seg_w
        f_abl = feats_arr.copy()
        a_abl = aux_arr.copy()
        if mode == "zero":
            f_abl[:, :, s0:s1] = 0.0
            a_abl[:, s0:s1, :] = 0.0
        else:
            f_abl[:, :, s0:s1] = f_mean
            a_abl[:, s0:s1, :] = a_mean
        abl_out = _run(f_abl, a_abl)
        per_seg[f"window_{si}"] = {
            h: round(float(1.0 - np.mean(np.sum(base_out[h] * abl_out[h], axis=1))), 5)
            for h in heads_to_check
        }
    return {"k_segments": int(k_segments), "mode": str(mode), "n_samples": n, "cosine_drift_by_window": per_seg}


# ---------------------------------------------------------------------------
# 4. Full End-to-End `bench_p6` Mechanistic Interpretability Driver
# ---------------------------------------------------------------------------


def _resolve_chunk_path(chunks_dir: Path, key: str, chunk_idx: int = 1, prefix: str = "b") -> Path:
    """Resolve `track:1` or `b000001` catalog keys to their exact `.opus` chunk path."""
    direct = chunks_dir / f"{key}_{chunk_idx}.opus"
    if direct.exists():
        return direct
    if ":" in key:
        tail = key.rsplit(":", 1)[-1].strip()
        if tail.isdigit():
            cand = chunks_dir / f"{prefix}{int(tail):06d}_{chunk_idx}.opus"
            if cand.exists():
                return cand
    if key.isdigit():
        cand = chunks_dir / f"{prefix}{int(key):06d}_{chunk_idx}.opus"
        if cand.exists():
            return cand
    return direct


def run_mech_interp_suite(
    data_root: Path,
    out_dir: Path,
    *,
    model_name: str,
    ckpt_path: Path,
    emb_npz: Path,
    stage1_ckpt_path: Path | None = None,
    sae_heads: Sequence[str] = ("cf_emb", "mulan_emb", "clap2_emb", "stream_mix", "concat"),
    sae_n_latents: int = 2048,
    sae_k: int = 32,
    sae_epochs: int = 40,
    cka_n_tracks: int = 512,
    device: str = "cpu",
    seed: int = 7,
) -> dict[str, Any]:
    """Run all 3 mech-interp pillars on `bench_p6` and write JSON + markdown summary."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    bdir = data_root / "bench_p6"

    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
    dynamics_16 = np.asarray(pack.dynamics, dtype=np.float32)  # dynamics[:, 8] == mix_db
    mix_db = dynamics_16[:, 8]
    _, track_genre_probs, _ = load_catalog_meta_and_genres(bdir)

    train_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(train_npz, allow_pickle=False) as td:
        train_pop = np.asarray(td["train_user_pop"], dtype=np.float64)
        train_plays = np.asarray(td["train_play_sum"], dtype=np.float64)

    # Read deezer_rank strictly mode=ro from bench_p6/corpus.sqlite
    con = sqlite3.connect(f"file:{bdir / 'corpus.sqlite'}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT track_id, deezer_rank FROM catalog_tracks ORDER BY track_id").fetchall()
    finally:
        con.close()
    deezer_rank = np.array([float(r[1] or 0.0) for r in rows], dtype=np.float64)
    if len(deezer_rank) != len(arts):
        deezer_rank = np.zeros(len(arts), dtype=np.float64)

    with np.load(emb_npz, allow_pickle=False) as d:
        keys = [str(k) for k in d["keys"]]
        raw_heads: dict[str, np.ndarray] = {
            "cf_emb": np.asarray(d["cf_emb"], dtype=np.float32),
            "mulan_emb": np.asarray(d["mulan_emb"], dtype=np.float32),
            "clap2_emb": np.asarray(d["clap2_emb"], dtype=np.float32),
            "stream_mix": np.asarray(d["stream_mix"], dtype=np.float32),
            "stream_stems": np.asarray(d["stream_stems"], dtype=np.float32),
        }
        if "mert_emb" in d.files:
            raw_heads["mert_emb"] = np.asarray(d["mert_emb"], dtype=np.float32)

    # Disjoint artist train/eval split (zero artist leakage!)
    tr_mask, ev_mask = make_disjoint_artist_split(arts, eval_frac=0.20, seed=seed)

    # Targets for SAE shortcut auditing (strictly external ground-truth targets; NEVER circularly
    # probe the evaluated model's own `emb_npz` `stem_active` / `trajectory` predictions as ground truth!)
    pop_targets = np.column_stack([
        np.log1p(np.maximum(train_pop, 0.0)),
        np.log1p(np.maximum(train_plays, 0.0)),
        np.log1p(np.maximum(deezer_rank, 0.0)),
    ])
    # Independent DSP dynamics targets from `pack.dynamics` (excluding mix_db col 8, audited separately)
    dyn_non_loud_cols = [i for i in range(dynamics_16.shape[1]) if i != 8]
    tempo_energy_targets = dynamics_16[:, dyn_non_loud_cols]

    sae_targets = {
        "popularity": pop_targets,
        "loudness_mix_db": mix_db,
        "loudness_mastering_dyn16": dynamics_16,
        "tempo_energy": tempo_energy_targets,
        "genre_tag": track_genre_probs,
    }
    sae_col_names = {
        "popularity": ["log1p_train_user_pop", "log1p_train_plays", "log1p_deezer_rank"],
        "loudness_mix_db": ["mix_db"],
        "loudness_mastering_dyn16": [f"dyn16_{i}" + ("_mix_db" if i == 8 else "") for i in range(16)],
        "tempo_energy": [f"dsp_dyn16_{i}" for i in dyn_non_loud_cols],
        "genre_tag": list(MACRO_GENRES),
    }

    # --- Pillar 1: Top-k SAE Shortcut Auditor ---
    log.info("Pillar 1: Training Top-k SAE shortcut auditors on %s...", device)
    sae_results: dict[str, Any] = {}
    pooled_heads = {
        k: _l2_norm(v.mean(axis=1), axis=1)
        for k, v in raw_heads.items()
        if v.ndim == 3
    }
    concat_parts = [pooled_heads[k] for k in ("cf_emb", "mulan_emb", "clap2_emb", "stream_mix") if k in pooled_heads]
    if "mert_emb" in pooled_heads:
        concat_parts.append(pooled_heads["mert_emb"])
    pooled_heads["concat"] = _l2_norm(np.concatenate(concat_parts, axis=1), axis=1)

    for hk in sae_heads:
        if hk not in pooled_heads:
            continue
        emb_h = pooled_heads[hk]
        n_lat = int(sae_n_latents) if hk != "concat" else max(int(sae_n_latents), 2048)
        sae_results[hk] = train_topk_sae_and_audit_shortcuts(
            emb_h,
            sae_targets,
            train_mask=tr_mask,
            eval_mask=ev_mask,
            target_col_names=sae_col_names,
            n_latents=n_lat,
            k=int(sae_k),
            epochs=int(sae_epochs),
            device=device,
            seed=seed,
        )

    # --- Pillar 2: Layer-wise Linear CKA & Probes across Trunk Depth ---
    log.info("Pillar 2: Extracting trunk layer representations for CKA & depth probes (%d tracks)...", cka_n_tracks)
    model_main, meta_main = load_encoder_checkpoint(ckpt_path, device=device, with_teacher_heads=False)
    use_contiguous_bands = bool(
        getattr(
            getattr(model_main, "cfg", None),
            "contiguous_energy_bands",
            getattr(getattr(model_main, "frontend", None), "contiguous_energy_bands", False),
        )
    )
    rng = np.random.default_rng(int(seed) + 101)
    n_sub = min(int(cka_n_tracks), len(keys))
    sub_idx = np.sort(rng.choice(len(keys), size=n_sub, replace=False))
    chunks_dir = bdir / "chunks"
    chunk_paths: list[Path] = []
    feats_list, aux_list = [], []
    n_found = 0
    for ti in sub_idx:
        # Use middle chunk (chunk 1) for canonical 15s representation
        p = _resolve_chunk_path(chunks_dir, keys[int(ti)], chunk_idx=1, prefix="b")
        chunk_paths.append(p)
        if p.exists():
            n_found += 1
        fe, au = _decode_chunk_to_stft(p, contiguous_energy_bands=use_contiguous_bands)
        feats_list.append(fe)
        aux_list.append(au)
    if n_found < int(0.95 * n_sub):
        raise FileNotFoundError(
            f"Resolved only {n_found}/{n_sub} audio chunks under {chunks_dir} "
            f"(sample key={keys[int(sub_idx[0])]!r}); refusing silent zero-audio fallback."
        )
    feats_sub = np.stack(feats_list, axis=0)
    aux_sub = np.stack(aux_list, axis=0)

    layer_names, layer_reps = extract_trunk_layer_representations(model_main, feats_sub, device=device, batch_size=32)
    learned_layer_weights = model_main.get_layer_weights()

    other_reps = None
    if stage1_ckpt_path is not None and stage1_ckpt_path.exists():
        m_s1, _ = load_encoder_checkpoint(stage1_ckpt_path, device=device, with_teacher_heads=False)
        s1_contiguous_bands = bool(
            getattr(
                getattr(m_s1, "cfg", None),
                "contiguous_energy_bands",
                getattr(getattr(m_s1, "frontend", None), "contiguous_energy_bands", False),
            )
        )
        if s1_contiguous_bands == use_contiguous_bands:
            feats_s1 = feats_sub
        else:
            feats_s1 = np.stack(
                [_decode_chunk_to_stft(p, contiguous_energy_bands=s1_contiguous_bands)[0] for p in chunk_paths],
                axis=0,
            )
        _, other_reps = extract_trunk_layer_representations(m_s1, feats_s1, device=device, batch_size=32)
        del m_s1

    cka_report = compute_layerwise_cka_matrix(layer_reps, other_layer_reps=other_reps)
    cka_report["layer_names"] = layer_names
    cka_report["learned_layer_weights"] = learned_layer_weights

    sub_tr, sub_ev = make_disjoint_artist_split(arts[sub_idx], eval_frac=0.25, seed=seed + 17)
    probe_report = run_layerwise_probes(
        layer_reps,
        layer_names,
        train_mask=sub_tr,
        eval_mask=sub_ev,
        regression_targets={
            "loudness_mix_db": mix_db[sub_idx],
            "popularity_log": np.log1p(np.maximum(train_pop[sub_idx], 0.0)),
            "dsp_crest_punch": dynamics_16[sub_idx, 3],
        },
        classification_targets={
            "macro_genre_tags": (track_genre_probs[sub_idx] >= 0.20).astype(np.float32),
        },
        lam=50.0,
    )
    probe_report["self_probe_excluded"] = ["stem_active", "trajectory"]

    # Live K=6 internal temporal segment drift on a 64-track deterministic slice
    live_seg_drift = ablate_trunk_segments_live(
        model_main, feats_sub[: min(64, n_sub)], aux_sub[: min(64, n_sub)], k_segments=6, mode="mean", device=device, batch_size=32
    )
    del model_main

    # --- Pillar 3: Causal Head & Temporal Segment Ablation on bench_p6 1k ---
    log.info("Pillar 3: Running causal head & temporal segment ablations on bench_p6 1k...")
    eval_users, _, _ = sample_stratified_1k_users(bdir / "external_lb_100k.npz", held_r6, seed=2026)
    val_users, _, _ = sample_stratified_1k_users(
        train_npz, held_r6, n_light=200, n_medium=200, n_heavy_mid=100, n_heavy_super=100, seed=9001
    )
    test_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in eval_users
    ]
    val_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in val_users
    ]
    pop_prior = np.maximum(train_pop, 0.0) + 1e-6

    ablation_report = run_causal_head_and_segment_ablation(
        raw_heads,
        arts,
        [u["c_train_items"] for u in eval_users],
        test_pools,
        [u["c_test_tracks"] for u in eval_users],
        [u["c_train_items"] for u in val_users],
        val_pools,
        [u["c_test_tracks"] for u in val_users],
        pop_prior=pop_prior,
        cap=2,
        modes=("zero", "mean"),
        seed=seed,
    )
    ablation_report["live_trunk_k6_segment_drift"] = live_seg_drift

    result = {
        "model_name": str(model_name),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint_meta": meta_main,
        "sae_shortcut_audit": sae_results,
        "layerwise_cka": cka_report,
        "layerwise_probes": probe_report,
        "causal_ablation": ablation_report,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    json_path = out_dir / f"{model_name}_mech_interp.json"
    _atomic_write_json(json_path, result)
    result["artifact_json"] = str(json_path)
    return result


__all__ = [
    "TopKSparseAutoencoder",
    "ablate_trunk_segments_live",
    "compute_layerwise_cka_matrix",
    "extract_trunk_layer_representations",
    "linear_cka",
    "make_disjoint_artist_split",
    "run_causal_head_and_segment_ablation",
    "run_layerwise_probes",
    "run_mech_interp_suite",
    "train_topk_sae_and_audit_shortcuts",
]
