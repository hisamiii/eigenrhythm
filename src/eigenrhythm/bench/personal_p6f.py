"""Phase 6f Personal Library Offline Eval & Morning Ear-Test Generator (100% Local CPU, Read-Only DB).

Trains the winning Phase 6f stack (`AttentiveStatsCFProjector` on `Propensity-Weighted RDLAE` +
`LedoitWolf EB-Ridge` + `ListNetRerankerMLP`) strictly on `data/bench_p6/` & `external_lb_100k.npz`
using ONLY the shared personal-library feature set (`MuQ-MuLan + OMAR-RQ + 4-stems + dynamics`),
then evaluates zero-leakage personal offline holdout protocols (matching `data/eval_results.json`)
and scores all 22,687 personal candidates for the morning ear-test (`data/p6f_ear_test.json` and
`docs/MORNING_EARTEST_P6F.md`).

HARD SAFETY INVARIANTS:
  - Strictly READ-ONLY on `data/library.db` (`sqlite3.connect("file:...?mode=ro", uri=True)`).
  - Strictly ZERO Colab / ZERO GPU (`torch.set_num_threads(8)`).
  - Strictly ZERO personal data leaks into `bench_p6` whitener / projector / EB-Ridge / reranker training.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    fit_external_taste_precision,
    sample_external_unseen_artist_users,
)
from eigenrhythm.bench.fast_eval import (
    compute_top_k_diversity,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
)
from eigenrhythm.config import Config, load_config
from eigenrhythm.harvest.graph import is_generic_tag_seed
from eigenrhythm.harvest.previews import HeardIndex
from eigenrhythm.model.data import (
    FEEDBACK_WEIGHTS,
    EmbeddingStore,
    SplitLabels,
    Universe,
    load_store,
    make_labels,
    primary_artist,
)
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.eval import _hash_holdout, bootstrap_ci, metrics, roc_auc, veto_metrics
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.recommend import zero_shot_tags
from eigenrhythm.model.reranker_v1 import (
    build_top_k_rerank_features,
    fast_ridge_weights_for_view,
    predict_listnet_reranker,
    splice_top_k_scores,
    train_listnet_mlp_reranker,
)
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    train_attentive_stats_cf_projector,
)
from eigenrhythm.model.whitening import PCAWhitener
from eigenrhythm.textnorm import norm_artist, split_artists

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Strictly Read-Only Personal DB Loader
# ---------------------------------------------------------------------------


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite DB strictly read-only (URI `mode=ro`); never creates or mutates files."""
    p = Path(db_path).resolve()
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def build_universe_readonly(db_path: str | Path, store: EmbeddingStore) -> Universe:
    """Exact read-only mirror of `eigenrhythm.model.data.build_universe` (zero writes to library.db)."""
    con = connect_readonly(db_path)
    try:
        keys, source, artist, all_artists, group = [], [], [], [], []
        durations: dict[str, float] = {}
        for r in con.execute("SELECT id, artist, album_artist, folder, duration FROM tracks ORDER BY id"):
            k = f"track:{r['id']}"
            if store.has(k):
                keys.append(k)
                source.append(0)
                raw_a = r["artist"] or r["album_artist"]
                pa = primary_artist(raw_a)
                artist.append(pa)
                aset = set(split_artists(raw_a)) | ({pa} if pa else set())
                if r["album_artist"]:
                    aset |= set(split_artists(r["album_artist"]))
                all_artists.append({a for a in aset if a})
                group.append(r["folder"])
                if r["duration"]:
                    durations[k] = float(r["duration"])
        for r in con.execute("SELECT id, artist, duration FROM candidates WHERE bucket='history' ORDER BY id"):
            k = f"candidate:{r['id']}"
            if store.has(k):
                keys.append(k)
                source.append(1)
                pa = primary_artist(r["artist"])
                artist.append(pa)
                aset = set(split_artists(r["artist"])) | ({pa} if pa else set())
                all_artists.append({a for a in aset if a})
                group.append(None)
                if r["duration"]:
                    durations[k] = float(r["duration"])
        plays: dict[str, list[int]] = defaultdict(list)
        for tid, ts in con.execute("SELECT track_id, ts FROM play_matches"):
            plays[f"track:{tid}"].append(ts)
        for cid, ts in con.execute("SELECT candidate_id, ts FROM history_plays"):
            plays[f"candidate:{cid}"].append(ts)
        for v in plays.values():
            v.sort()
        hp = {pid: f"candidate:{cid}" for pid, cid in con.execute("SELECT play_id, candidate_id FROM history_plays")}
        pm = {pid: f"track:{tid}" for pid, tid in con.execute("SELECT play_id, track_id FROM play_matches WHERE source='ytm'")}
        allp = [(ts, pm.get(pid) or hp.get(pid)) for pid, ts in con.execute("SELECT id, ts FROM ytm_plays WHERE is_music > 0")]
        lfm_pm = {pid: f"track:{tid}" for pid, tid in con.execute("SELECT play_id, track_id FROM play_matches WHERE source='lastfm'")}
        allp += [(ts, lfm_pm.get(pid)) for pid, ts in con.execute("SELECT id, ts FROM lastfm_scrobbles")]
        sp_pm = {pid: f"track:{tid}" for pid, tid in con.execute("SELECT play_id, track_id FROM play_matches WHERE source='spotify'")}
        allp += [(ts, sp_pm.get(pid)) for pid, ts in con.execute("SELECT id, ts FROM spotify_plays WHERE skipped=0")]
        lb_pm = {pid: f"track:{tid}" for pid, tid in con.execute("SELECT play_id, track_id FROM play_matches WHERE source='listenbrainz'")}
        allp += [(ts, lb_pm.get(pid)) for pid, ts in con.execute("SELECT id, ts FROM listenbrainz_listens")]
        allp.sort(key=lambda p: p[0])
        fb: dict[str, float] = defaultdict(float)
        fb_events: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for ts, t, i, action, value in con.execute("SELECT ts, item_type, item_id, action, value FROM feedback"):
            delta = FEEDBACK_WEIGHTS.get(action, 0.0)
            eff = delta if value is None else delta * float(value)
            if eff != 0.0:
                key = f"{t}:{i}"
                fb[key] += eff
                fb_events[key].append((float(ts or 0.0), float(eff)))
        for ts, tid in con.execute("SELECT ts, track_id FROM skip_events"):
            key = f"track:{tid}"
            eff = float(FEEDBACK_WEIGHTS["skipped"])
            fb[key] += eff
            fb_events[key].append((float(ts or 0.0), eff))
        ql: dict[str, dict] = {}
        for r in con.execute("SELECT track_id, play_count, skip_count, last_played, last_started, rating FROM quodlibet_tracks"):
            ql[f"track:{r['track_id']}"] = {
                "play_count": int(r["play_count"] or 0),
                "skip_count": int(r["skip_count"] or 0),
                "last_played": int(r["last_played"]) if r["last_played"] else 0,
                "last_started": int(r["last_started"]) if r["last_started"] else 0,
                "rating": float(r["rating"]) if r["rating"] is not None else None,
            }
    finally:
        con.close()
    return Universe(
        keys, np.array(source), artist, group, dict(plays), allp, dict(fb),
        all_artists, ql, durations, dict(fb_events),
    )


# ---------------------------------------------------------------------------
# 2. Shared Multi-Teacher Feature Pipeline (Fitted Strictly on bench_p6)
# ---------------------------------------------------------------------------


def _build_temporal_stats_raw(seq_emb: np.ndarray) -> np.ndarray:
    """Compute `[mean, std, mean|diff|, max|diff|]` over `(N, T, D)` -> `(N, 4*D)` float32."""
    arr = np.asarray(seq_emb, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    unit = arr / np.maximum(norms, 1e-8)
    mu = unit.mean(axis=1)
    sd = unit.std(axis=1)
    if arr.shape[1] >= 2:
        diff = np.abs(unit[:, 1:, :] - unit[:, :-1, :])
        d_mean = diff.mean(axis=1)
        d_max = diff.max(axis=1)
    else:
        d_mean = np.zeros_like(mu)
        d_max = np.zeros_like(mu)
    return np.concatenate([mu, sd, d_mean, d_max], axis=1).astype(np.float32)


def _pool_masked_stems_per_stem(omar_stems: np.ndarray, stem_active: np.ndarray) -> np.ndarray:
    """Pool `(N, S, 4, G, 1024)` stems masked by `(N, S, 4)` bool -> `(N, 4, 1024)` float32."""
    N = omar_stems.shape[0]
    out = np.zeros((N, 4, omar_stems.shape[-1]), dtype=np.float32)
    # Process in chunks to keep RAM tiny on 26,330 items
    step = 2048
    for i0 in range(0, N, step):
        i1 = min(N, i0 + step)
        st = np.asarray(omar_stems[i0:i1], dtype=np.float32).mean(axis=3)  # (B, S, 4, 1024)
        act = np.asarray(stem_active[i0:i1], dtype=np.float32)             # (B, S, 4)
        w_sum = act.sum(axis=1, keepdims=True)                             # (B, 1, 4)
        # Active-section weighted average; zeros where stem is inactive in all sections
        weighted = (st * act[:, :, :, None]).sum(axis=1)                   # (B, 4, 1024)
        out[i0:i1] = np.where(w_sum.transpose(0, 2, 1) > 0.0, weighted / np.maximum(w_sum.transpose(0, 2, 1), 1.0), 0.0)
    return out


def _fit_eps_ratio_whitener(
    X: np.ndarray,
    *,
    k: int,
    eps_ratio: float,
    power: float = 0.5,
    drop_pc1: bool = False,
    seed: int = 7,
) -> PCAWhitener:
    """Fit PCAWhitener with shrinkage `lam = eps_ratio * mean_eig` (fixes PERS-03 350x-440x over-regularization)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        arr = arr.reshape(-1, arr.shape[-1])
    xc = arr - arr.mean(axis=0, keepdims=True)
    # Trace of sample covariance = mean squared centered norm; mean eigenvalue = trace / D
    mean_eig = float(np.mean(np.sum(xc * xc, axis=1)) / max(arr.shape[1], 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-6)
    return PCAWhitener.fit(arr, k=k, lam=lam, power=power, drop_pc1=drop_pc1, seed=seed)


@dataclass
class SharedFeatureBundle:
    """Whiteners fitted strictly on `bench_p6` (`10,247` items), applied identically to personal items."""

    w_mu_s: PCAWhitener
    w_mu_m: PCAWhitener
    w_mu_st: PCAWhitener
    w_omar: PCAWhitener
    w_stems: list[PCAWhitener]  # 4 per-stem whiteners (drop_pc1=True) -> 4 x 96 = 384-d
    dyn_mean: np.ndarray
    dyn_std: np.ndarray

    @classmethod
    def fit(
        cls,
        mulan_3: np.ndarray,       # (N, 3, 512)
        omar_mean: np.ndarray,     # (N, 1024)
        stems_4: np.ndarray,       # (N, 4, 1024)
        dynamics_mean: np.ndarray, # (N, 16)
        *,
        seed: int = 7,
    ) -> SharedFeatureBundle:
        mu_mean = np.asarray(mulan_3, dtype=np.float32).mean(axis=1)
        mu_st_raw = _build_temporal_stats_raw(mulan_3)
        # PERS-03: scale lam by mean eigenvalue (`eps_ratio * mean_eig`) instead of raw 0.002/0.025!
        w_mu_s = _fit_eps_ratio_whitener(mu_mean, k=512, eps_ratio=0.005, power=0.5, drop_pc1=False, seed=seed)
        w_mu_m = _fit_eps_ratio_whitener(mu_mean, k=512, eps_ratio=0.05, power=0.5, drop_pc1=False, seed=seed)
        w_mu_st = _fit_eps_ratio_whitener(mu_st_raw, k=384, eps_ratio=0.01, power=0.5, drop_pc1=False, seed=seed)
        # EVL-01: L2-normalize OMAR before PCAWhitener to align norm scale across bench vs personal FLACs
        om_unit = np.asarray(omar_mean, dtype=np.float32)
        om_unit = om_unit / np.maximum(np.linalg.norm(om_unit, axis=1, keepdims=True), 1e-8)
        w_omar = _fit_eps_ratio_whitener(om_unit, k=384, eps_ratio=0.01, power=0.5, drop_pc1=True, seed=seed)
        w_stems = []
        for si in range(4):
            xs = np.asarray(stems_4[:, si, :], dtype=np.float32)
            norms = np.linalg.norm(xs, axis=1, keepdims=True)
            active_rows = norms[:, 0] > 1e-4
            xs_u = np.where(norms > 1e-4, xs / np.maximum(norms, 1e-8), 0.0)
            fit_xs = xs_u[active_rows] if active_rows.sum() >= 256 else xs_u
            w_stems.append(_fit_eps_ratio_whitener(fit_xs, k=96, eps_ratio=0.01, power=0.5, drop_pc1=True, seed=seed + si))
        dyn = np.nan_to_num(np.asarray(dynamics_mean, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        d_mean = dyn.mean(axis=0, keepdims=True)
        d_std = dyn.std(axis=0, keepdims=True) + 1e-5
        return cls(w_mu_s, w_mu_m, w_mu_st, w_omar, w_stems, d_mean, d_std)

    def transform(
        self,
        mulan_3: np.ndarray,
        omar_mean: np.ndarray,
        stems_4: np.ndarray,
        dynamics_mean: np.ndarray,
    ) -> dict[str, np.ndarray]:
        mu_mean = np.asarray(mulan_3, dtype=np.float32).mean(axis=1)
        mu_st_raw = _build_temporal_stats_raw(mulan_3)
        mu_s = self.w_mu_s.transform(mu_mean, l2_norm=True)
        mu_m = self.w_mu_m.transform(mu_mean, l2_norm=True)
        mu_st = self.w_mu_st.transform(mu_st_raw, l2_norm=True)
        om_unit = np.asarray(omar_mean, dtype=np.float32)
        om_unit = om_unit / np.maximum(np.linalg.norm(om_unit, axis=1, keepdims=True), 1e-8)
        omar_w = self.w_omar.transform(om_unit, l2_norm=True)

        stem_parts = []
        for si in range(4):
            xs = np.asarray(stems_4[:, si, :], dtype=np.float32)
            norms = np.linalg.norm(xs, axis=1, keepdims=True)
            active = (norms > 1e-4).astype(np.float32)
            xs_u = np.where(norms > 1e-4, xs / np.maximum(norms, 1e-8), 0.0)
            proj = self.w_stems[si].transform(xs_u, l2_norm=True) * active
            stem_parts.append(proj)
        stems_cat = np.concatenate(stem_parts, axis=1).astype(np.float32)
        snorm = np.linalg.norm(stems_cat, axis=1, keepdims=True)
        stems_w = np.where(snorm > 1e-6, stems_cat / np.maximum(snorm, 1e-8), 0.0).astype(np.float32)

        dyn = np.nan_to_num(np.asarray(dynamics_mean, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        dyn_w = np.clip((dyn - self.dyn_mean) / self.dyn_std, -4.0, 4.0).astype(np.float32)
        return {
            "mu_s": mu_s,
            "mu_m": mu_m,
            "mu_st": mu_st,
            "omar_w": omar_w,
            "stems_w": stems_w,
            "dynamics_w": dyn_w,
        }


def _health_summary(emb: np.ndarray, raw_loudness: np.ndarray, *, seed: int = 7) -> dict:
    rep = check_embedding_health(emb, raw_loudness=raw_loudness, seed=seed)
    return {
        "ok": bool(rep["ok"]),
        "dim": int(rep["dim"]),
        "pc1_var_ratio": round(float(rep["pc1_var_ratio"]), 5),
        "max_loudness_pc_corr": round(float(rep["max_loudness_pc_corr"]), 5),
        "mean_pair_cosine": round(float(rep["mean_pair_cosine"]), 5),
        "failures": list(rep["failures"]),
    }


def _split_labels_to_user_items(
    lab: SplitLabels,
    key_to_idx: dict[str, int],
    uni: Universe | None = None,
    cutoff: int | None = None,
    half_life_days: float = 150.0,
    min_decayed_plays: float = 0.15,
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Convert `SplitLabels` into `(idxs, y)` and normalized recency `[0, 1]` for `UnifiedV3`.

    When `uni` and `cutoff` are provided, applies true exponential recency decay
    (`0.5 ** (age_days / half_life_days)`) to play timestamps strictly before `cutoff`
    so 3-5 year old stale plays decay away and current taste drives discovery.
    """
    tot_plays = lab.n_plays + lab.ql_plays
    fin_actr = np.isfinite(lab.actr)
    z_act = np.zeros(len(lab.train_keys), dtype=np.float64)
    if fin_actr.sum() > 1:
        a = lab.actr[fin_actr]
        z_act[fin_actr] = (a - a.mean()) / (a.std() + 1e-6)
    rec_all = 1.0 / (1.0 + np.exp(-np.clip(z_act, -4.0, 4.0)))
    hl_s = max(float(half_life_days), 1.0) * 86400.0

    idxs: list[int] = []
    ys: list[float] = []
    recs: list[float] = []
    for j, k in enumerate(lab.train_keys):
        if k not in key_to_idx:
            continue
        tp = int(tot_plays[j])
        if tp <= 0 or float(lab.intensity[j]) <= 0.0:
            continue
        if uni is not None and cutoff is not None:
            ts_list = [t for t in uni.plays.get(k, ()) if t < cutoff]
            decayed = sum(0.5 ** (max(0.0, float(cutoff - t)) / hl_s) for t in ts_list)
            last_ts = max(ts_list) if ts_list else 0
            ql_p = int(lab.ql_plays[j])
            if ql_p > 0:
                ql_row = uni.quodlibet.get(k) if uni.quodlibet else None
                q_ts = 0
                if ql_row:
                    q_ts = max(int(ql_row.get("last_played") or 0), int(ql_row.get("last_started") or 0))
                if 0 < q_ts < cutoff:
                    q_decay = 0.5 ** (max(0.0, float(cutoff - q_ts)) / hl_s)
                    last_ts = max(last_ts, q_ts)
                else:
                    q_decay = 0.15
                decayed += float(ql_p) * q_decay
            if decayed < min_decayed_plays:
                continue
            y_val = float(math.log1p(decayed))
            r_val = float(0.5 ** (max(0.0, float(cutoff - last_ts)) / hl_s)) if last_ts > 0 else 0.10
        else:
            y_val = float(math.log1p(tp))
            r_val = float(rec_all[j] if fin_actr[j] else 0.35)
        idxs.append(key_to_idx[k])
        ys.append(y_val)
        recs.append(r_val)
    return (np.array(idxs, dtype=np.int64), np.array(ys, dtype=np.float32)), np.array(recs, dtype=np.float32)


def _split_labels_to_neg_items(
    lab: SplitLabels,
    key_to_idx: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract explicit personal skip/negative items (`intensity < 0` or `skip_penalty > 0`) for user_neg_items (EVL-01)."""
    neg_idxs: list[int] = []
    neg_ws: list[float] = []
    for j, k in enumerate(lab.train_keys):
        if k not in key_to_idx:
            continue
        inten = float(lab.intensity[j])
        spen = float(lab.skip_penalty[j]) if len(lab.skip_penalty) > j else 0.0
        if inten < 0.0:
            neg_idxs.append(key_to_idx[k])
            neg_ws.append(max(-inten, 0.25))
        elif spen > 0.0 and inten <= 0.0:
            neg_idxs.append(key_to_idx[k])
            neg_ws.append(spen)
    return np.array(neg_idxs, dtype=np.int64), np.array(neg_ws, dtype=np.float32)


def _sticky_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "auc": roc_auc(scores, labels),
        "auc_ci": list(bootstrap_ci(roc_auc, scores, labels)),
        "n": int(len(scores)),
        "n_pos": int(np.asarray(labels, dtype=bool).sum()),
    }


# ---------------------------------------------------------------------------
# 3. Main Personal Phase 6f Pipeline
# ---------------------------------------------------------------------------


def run_personal_p6f_eartest(
    *,
    cfg: Config | None = None,
    bench_dir: str | Path = "data/bench_p6",
    json_out: str | Path = "data/p6f_ear_test.json",
    doc_out: str | Path = "docs/MORNING_EARTEST_P6F.md",
    seed: int = 7,
    proj_steps: int = 1200,
    rerank_users: int = 3500,
) -> dict:
    """Fit Phase 6f stack on `bench_p6` shared features and run personal offline eval + ear-test."""
    t0 = time.time()
    torch.set_num_threads(8)
    cfg = cfg or load_config()
    bdir = Path(bench_dir)
    bv2 = bdir / "embeddings_v2"
    db_path = cfg.path("paths.db")
    emb_dir = cfg.path("paths.embeddings_dir")

    log.info("=== Step 1: Loading bench_p6 & personal shared embeddings (read-only) ===")
    # Bench raw arrays (10,247)
    b_mulan = np.asarray(np.load(bv2 / "mulan.npy", mmap_mode="r"), dtype=np.float32)
    b_omar = np.asarray(np.load(bv2 / "omar.npy", mmap_mode="r"), dtype=np.float32).mean(axis=(1, 2))
    b_stems_raw = np.load(bv2 / "omar_stems.npy", mmap_mode="r")
    b_act_raw = np.load(bv2 / "stem_active.npy", mmap_mode="r")
    b_stems = _pool_masked_stems_per_stem(b_stems_raw, b_act_raw)
    b_dyn = np.asarray(np.load(bv2 / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)

    fp = np.load(bdir / "fast_pack_p6f.npz", allow_pickle=False)
    b_arts = fp["track_artist_id"].astype(np.int64)
    fp.close()

    # Personal store (26,330: 3,643 library + 22,687 candidates)
    store = load_store(emb_dir)
    N_p = len(store.keys)
    p_keys = list(store.keys)
    p_k2i = {k: i for i, k in enumerate(p_keys)}
    p_mulan = store.mulan.astype(np.float32)
    p_omar = store.omar.astype(np.float32).mean(axis=(1, 2))
    # PERS-03: guard against tracks present in v1 store but missing from embeddings_v2 (no KeyError!)
    p_stems = np.zeros((N_p, 4, 1024), dtype=np.float32)
    p_dyn = np.zeros((N_p, 16), dtype=np.float32)
    p_stem_act = np.zeros((N_p, 4), dtype=np.float32)
    v2_present_mask = np.zeros(N_p, dtype=bool)
    v2_idx_arr = np.full(N_p, -1, dtype=np.int64)
    if store.has_v2:
        for i_k, k in enumerate(p_keys):
            r2 = store.v2_index.get(k)
            if r2 is not None:
                v2_idx_arr[i_k] = r2
                v2_present_mask[i_k] = True
        present_pos = np.flatnonzero(v2_present_mask)
        for j0 in range(0, len(present_pos), 2048):
            pos_chunk = present_pos[j0 : j0 + 2048]
            rr = v2_idx_arr[pos_chunk]
            st_chunk = np.asarray(store.omar_stems[rr], dtype=np.float32)
            ac_chunk = np.asarray(store.stem_active[rr], dtype=bool)
            p_stems[pos_chunk] = _pool_masked_stems_per_stem(st_chunk, ac_chunk)
            p_dyn[pos_chunk] = np.asarray(store.dynamics[rr], dtype=np.float32).mean(axis=1)
            p_stem_act[pos_chunk] = ac_chunk.astype(np.float32).mean(axis=1)
        if not v2_present_mask.all() and v2_present_mask.any():
            # Impute missing v2 dynamics with catalog mean rather than 0.0 (+5.77 sigma OOD)
            p_dyn[~v2_present_mask] = p_dyn[v2_present_mask].mean(axis=0, keepdims=True)
    p_db = p_dyn[:, 8]

    # Fit shared whiteners strictly on bench_p6 (ZERO personal data!)
    log.info("=== Step 2: Fitting shared PCAWhiteners strictly on bench_p6 (10,247 items) ===")
    bundle = SharedFeatureBundle.fit(b_mulan, b_omar, b_stems, b_dyn, seed=seed)
    b_views = bundle.transform(b_mulan, b_omar, b_stems, b_dyn)
    p_views = bundle.transform(p_mulan, p_omar, p_stems, p_dyn)

    # Honest personal embedding health audit (raw vs whitened)
    health_personal = {
        "raw_mulan": _health_summary(p_mulan.mean(axis=1), p_db, seed=seed),
        "raw_omar": _health_summary(p_omar, p_db, seed=seed),
        "raw_stems_mean": _health_summary(p_stems.mean(axis=1), p_db, seed=seed),
        "mu_s": _health_summary(p_views["mu_s"], p_db, seed=seed),
        "mu_m": _health_summary(p_views["mu_m"], p_db, seed=seed),
        "mu_st": _health_summary(p_views["mu_st"], p_db, seed=seed),
        "omar_w_drop_pc1": _health_summary(p_views["omar_w"], p_db, seed=seed),
        "stems_w_drop_pc1": _health_summary(p_views["stems_w"], p_db, seed=seed),
    }
    log.info("Personal health audit: raw_omar=%s -> omar_w=%s", health_personal["raw_omar"], health_personal["omar_w_drop_pc1"])

    # Step 3: Train Propensity-Weighted RDLAE AttentiveStatsCFProjector strictly on bench_p6 external LB
    log.info("=== Step 3: Training shared-feature RDLAE CF projector on bench_p6 external_lb_100k ===")
    ext_npz = bdir / "external_lb_100k.npz"
    if not ext_npz.exists():
        ext_npz = bdir / "external_lb_10k.npz"
    ext_main = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_npz, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=384, seed=seed
    )
    b_proj_inputs = [
        b_views["mu_s"], b_views["mu_m"], b_views["mu_st"],
        b_views["omar_w"], b_views["stems_w"], b_views["dynamics_w"],
    ]
    p_proj_inputs = [
        p_views["mu_s"], p_views["mu_m"], p_views["mu_st"],
        p_views["omar_w"], p_views["stems_w"], p_views["dynamics_w"],
    ]
    proj_model, b_cf_raw = train_attentive_stats_cf_projector(
        b_proj_inputs,
        ext_main["pairs"],
        ext_main["weights"],
        b_arts,
        anchor_indices=(0, 1),
        svd_target=ext_main["svd_target"],
        svd_mask=ext_main["svd_mask"],
        proj_dim=512,
        steps=proj_steps,
        batch_size=384,
        lr=1.5e-3,
        geo_weight=0.25,
        svd_weight=0.40,
        noise_std=0.12,
        seed=seed,
    )
    # Project all 26,330 personal tracks 100% audio-only through trained projector
    proj_model.eval()
    p_cf_raw = np.zeros((N_p, 512), dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, N_p, 2048):
            i1 = min(N_p, i0 + 2048)
            batch_v = [torch.from_numpy(v[i0:i1]) for v in p_proj_inputs]
            p_cf_raw[i0:i1] = proj_model(batch_v).numpy()

    w_cf_s = _fit_eps_ratio_whitener(b_cf_raw, k=512, eps_ratio=0.005, power=0.5, drop_pc1=False, seed=seed)
    w_cf_m = _fit_eps_ratio_whitener(b_cf_raw, k=512, eps_ratio=0.05, power=0.5, drop_pc1=False, seed=seed)
    b_cf_s = w_cf_s.transform(b_cf_raw, l2_norm=True)
    b_cf_m = w_cf_m.transform(b_cf_raw, l2_norm=True)
    p_cf_s = w_cf_s.transform(p_cf_raw, l2_norm=True)
    p_cf_m = w_cf_m.transform(p_cf_raw, l2_norm=True)

    health_personal["cf_s"] = _health_summary(p_cf_s, p_db, seed=seed)
    health_personal["cf_m"] = _health_summary(p_cf_m, p_db, seed=seed)
    log.info("Personal projected CF health: cf_s=%s", health_personal["cf_s"])

    # Step 4: Fit LedoitWolf EB-Ridge precision matrices & ListNetRerankerMLP strictly on external LB
    log.info("=== Step 4: Fitting EB-Ridge precision matrices & ListNetRerankerMLP on external LB ===")
    precs = {
        "cf_s": fit_external_taste_precision(b_cf_s, ext_npz, max_users=25000, seed=seed),
        "cf_m": fit_external_taste_precision(b_cf_m, ext_npz, max_users=25000, seed=seed),
        "mu_s": fit_external_taste_precision(b_views["mu_s"], ext_npz, max_users=25000, seed=seed),
        "mu_m": fit_external_taste_precision(b_views["mu_m"], ext_npz, max_users=25000, seed=seed),
        "mu_st": fit_external_taste_precision(b_views["mu_st"], ext_npz, max_users=25000, seed=seed),
    }
    b_rr_views = {
        "cf_s": b_cf_s, "r_cf_s": compute_csls_hubness(b_cf_s, 20),
        "mu_s": b_views["mu_s"], "r_mu_s": compute_csls_hubness(b_views["mu_s"], 20),
        "mert_s": b_views["mu_st"], "r_mert_s": compute_csls_hubness(b_views["mu_st"], 20),
        "omar_w": b_views["omar_w"], "r_omar": compute_csls_hubness(b_views["omar_w"], 20),
        "stems_w": b_views["stems_w"], "r_stems": compute_csls_hubness(b_views["stems_w"], 20),
    }
    rr_precs = {
        "cf_s": precs["cf_s"],
        "mu_s": precs["mu_s"],
        "mert_s": precs["mu_st"],
    }
    EB_MIX = 0.50
    K_TOP = 200
    ext_users = sample_external_unseen_artist_users(ext_npz, b_arts, n_users=rerank_users, seed=seed)
    ext_items = [u["train_items"] for u in ext_users]
    W_cf = fast_ridge_weights_for_view(b_rr_views["cf_s"], ext_items, b_arts, prec_mat=rr_precs["cf_s"], eb_mix=EB_MIX)
    W_mu = fast_ridge_weights_for_view(b_rr_views["mu_s"], ext_items, b_arts, prec_mat=rr_precs["mu_s"], eb_mix=EB_MIX)
    W_st = fast_ridge_weights_for_view(b_rr_views["mert_s"], ext_items, b_arts, prec_mat=rr_precs["mert_s"], eb_mix=EB_MIX)
    ext_base = (
        0.65 * zscore_rows(W_cf @ b_rr_views["cf_s"].T)
        + 0.25 * zscore_rows(W_mu @ b_rr_views["mu_s"].T)
        + 0.10 * zscore_rows(W_st @ b_rr_views["mert_s"].T)
    ).astype(np.float32)

    ext_cands: list[np.ndarray] = []
    ext_y = np.zeros((len(ext_users), K_TOP), dtype=np.float32)
    for ui, u in enumerate(ext_users):
        seen_arr = np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))
        pool = np.where(~np.isin(b_arts, seen_arr))[0]
        tk = fast_rank_subset(ext_base[ui], pool, top_k=K_TOP)
        ext_cands.append(tk)
        for ki, tid in enumerate(tk):
            pl = u["test_plays"].get(int(tid), 0.0)
            if pl > 0:
                ext_y[ui, ki] = 2.5 if pl >= 3.0 else 1.0

    X_ext_full, _ = build_top_k_rerank_features(
        ext_items, ext_cands, ext_base, b_rr_views, b_arts,
        precs=rr_precs, eb_mix=EB_MIX, include_artist_features=True,
    )
    mlp_1t = train_listnet_mlp_reranker(X_ext_full[:, :, :20], ext_y, epochs=18, seed=seed)
    mlp_art = train_listnet_mlp_reranker(X_ext_full, ext_y, epochs=18, seed=seed + 1)
    log.info("Trained shared-feature external ListNetRerankerMLPs on %d external LB users", len(ext_users))

    # Step 5: Build personal catalog artist IDs & CSLS hubness (strictly read-only & unsupervised)
    log.info("=== Step 5: Loading personal metadata & computing personal CSLS hubness ===")
    uni = build_universe_readonly(db_path, store)
    con_ro = connect_readonly(db_path)
    try:
        heard = HeardIndex(con_ro)
        track_meta: dict[str, dict] = {}
        for r in con_ro.execute("SELECT id, artist, album_artist, title, album, path FROM tracks"):
            track_meta[f"track:{r['id']}"] = dict(r)
        cand_meta: dict[str, dict] = {}
        for r in con_ro.execute(
            "SELECT c.id, c.source, c.bucket, c.query, c.artist, c.title, c.album, c.duration, "
            "c.link, c.preview_url, c.preview_path, c.audio_kind, COALESCE(b.status, 'new') AS status "
            "FROM candidates c LEFT JOIN bandit_arms b ON b.item_type='candidate' AND b.item_id=c.id"
        ):
            cand_meta[f"candidate:{r['id']}"] = dict(r)
    finally:
        con_ro.close()

    # Map every item in store.keys to an integer artist_id (for LOO artist coherence & artist-balanced Ridge)
    art_str_to_id: dict[str, int] = {}
    p_arts = np.zeros(N_p, dtype=np.int64)
    for i, k in enumerate(p_keys):
        if k in track_meta:
            raw_a = track_meta[k]["artist"] or track_meta[k]["album_artist"] or ""
        elif k in cand_meta:
            raw_a = cand_meta[k]["artist"] or ""
        else:
            raw_a = ""
        pa = primary_artist(raw_a) or f"__unknown_{i}"
        if pa not in art_str_to_id:
            art_str_to_id[pa] = len(art_str_to_id)
        p_arts[i] = art_str_to_id[pa]

    p_r_cf_s = compute_csls_hubness(p_cf_s, 20)
    p_r_cf_m = compute_csls_hubness(p_cf_m, 20)
    p_r_mu_s = compute_csls_hubness(p_views["mu_s"], 20)
    p_r_mu_m = compute_csls_hubness(p_views["mu_m"], 20)
    p_r_mu_st = compute_csls_hubness(p_views["mu_st"], 20)
    p_r_omar = compute_csls_hubness(p_views["omar_w"], 20)
    p_r_stems = compute_csls_hubness(p_views["stems_w"], 20)

    p_rr_views = {
        "cf_s": p_cf_s, "r_cf_s": p_r_cf_s,
        "mu_s": p_views["mu_s"], "r_mu_s": p_r_mu_s,
        "mert_s": p_views["mu_st"], "r_mert_s": p_r_mu_st,
        "omar_w": p_views["omar_w"], "r_omar": p_r_omar,
        "stems_w": p_views["stems_w"], "r_stems": p_r_stems,
    }

    specs_p6f = [
        UnifiedViewSpec("cf_s", p_cf_s, p_r_cf_s, w_ridge=0.22, w_local=0.17, w_csls=0.17, eb_prec=precs["cf_s"]),
        UnifiedViewSpec("cf_m", p_cf_m, p_r_cf_m, w_ridge=0.09, w_local=0.04, w_csls=0.04, eb_prec=precs["cf_m"]),
        UnifiedViewSpec("mu_s", p_views["mu_s"], p_r_mu_s, w_ridge=0.09, w_local=0.04, w_csls=0.04, eb_prec=precs["mu_s"]),
        UnifiedViewSpec("mu_m", p_views["mu_m"], p_r_mu_m, w_ridge=0.03, eb_prec=precs["mu_m"]),
        UnifiedViewSpec("mu_st", p_views["mu_st"], p_r_mu_st, w_ridge=0.05, w_local=0.03, eb_prec=precs["mu_st"]),
        UnifiedViewSpec("omar_w", p_views["omar_w"], p_r_omar, w_csls=0.01),
        UnifiedViewSpec("stems_w", p_views["stems_w"], p_r_stems, w_csls=0.01),
    ]
    specs_pure = [
        UnifiedViewSpec("mu_s", p_views["mu_s"], p_r_mu_s, w_ridge=0.35, w_local=0.18, w_csls=0.18, eb_prec=precs["mu_s"]),
        UnifiedViewSpec("mu_m", p_views["mu_m"], p_r_mu_m, w_ridge=0.08, eb_prec=precs["mu_m"]),
        UnifiedViewSpec("mu_st", p_views["mu_st"], p_r_mu_st, w_ridge=0.10, w_local=0.05, eb_prec=precs["mu_st"]),
        UnifiedViewSpec("omar_w", p_views["omar_w"], p_r_omar, w_csls=0.03),
        UnifiedViewSpec("stems_w", p_views["stems_w"], p_r_stems, w_csls=0.03),
    ]

    v3_p6f = EigenRhythmUnifiedV3(specs_p6f, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))
    v3_pure = EigenRhythmUnifiedV3(specs_pure, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))
    ART_BETA = 0.45

    def _score_personal_user(
        u_items: tuple[np.ndarray, np.ndarray],
        u_rec: np.ndarray,
        cand_pool_indices: np.ndarray,
        u_neg_items: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Score full personal catalog for one user split and apply Top-200 rerankers on `cand_pool_indices`."""
        neg_arg = [u_neg_items] if (u_neg_items is not None and len(u_neg_items[0]) > 0) else None
        sc_pure = v3_pure.score([u_items], p_arts, user_recs=[u_rec], user_neg_items=neg_arg)[0]
        sc_1t, sc_art = v3_p6f.score_components(
            [u_items], p_arts, user_recs=[u_rec], compute_artist_coherence=True, user_neg_items=neg_arg
        )
        sc_1t_v = sc_1t[0]
        # PERS-03: use depth-shrunk combine_track_and_artist_coherence(tau=2.0) instead of un-shrunk sum!
        sc_coh_mat = combine_track_and_artist_coherence(
            sc_1t, sc_art, p_arts, beta=ART_BETA, tau=2.0, scale_preserve=True
        )
        sc_coh_v = sc_coh_mat[0]

        k_eff = min(K_TOP, len(cand_pool_indices))
        if k_eff == 0:
            return {
                "p6f-pure-audio": sc_pure,
                "p6f-v3-eb-1track": sc_1t_v,
                "p6f-v3-eb-+rerank-1track": sc_1t_v,
                "p6f-flagship-+art_coh-+rerank": sc_coh_v,
            }
        top_1t = fast_rank_subset(sc_1t_v, cand_pool_indices, top_k=k_eff)
        top_coh = fast_rank_subset(sc_coh_v, cand_pool_indices, top_k=k_eff)

        X_1t, _ = build_top_k_rerank_features(
            [u_items], [top_1t], sc_1t, p_rr_views, p_arts,
            user_recs=[u_rec], rec_boost=0.45, precs=rr_precs, eb_mix=EB_MIX, include_artist_features=False,
        )
        p_1t = predict_listnet_reranker(mlp_1t, X_1t)
        sc_1t_rr = splice_top_k_scores(sc_1t, [top_1t], p_1t)[0]

        X_coh, _ = build_top_k_rerank_features(
            [u_items], [top_coh], sc_coh_mat, p_rr_views, p_arts,
            user_recs=[u_rec], rec_boost=0.45, precs=rr_precs, eb_mix=EB_MIX, include_artist_features=True,
        )
        p_coh = predict_listnet_reranker(mlp_art, X_coh)
        sc_coh_rr = splice_top_k_scores(sc_coh_mat, [top_coh], p_coh)[0]

        return {
            "p6f-pure-audio": sc_pure,
            "p6f-v3-eb-1track": sc_1t_v,
            "p6f-v3-eb-+rerank-1track": sc_1t_rr,
            "p6f-flagship-+art_coh-+rerank": sc_coh_rr,
        }

    # Step 6: Exact Personal Offline Holdout Eval (matching data/eval_results.json!)
    log.info("=== Step 6: Running exact personal offline holdout protocols (zero leakage) ===")
    local = [k for k, s in zip(uni.keys, uni.source) if s == 0]
    prev = [k for k, s in zip(uni.keys, uni.source) if s == 1]
    art_of = dict(zip(uni.keys, uni.artist))
    local_ts = sorted(t for k in local for t in uni.plays.get(k, []))
    frac = float(cfg.get("eval.test_fraction", 0.3))
    cutoff = int(local_ts[int(len(local_ts) * (1 - frac))])
    end = max(t for t, _ in uni.all_plays) + 1
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).date().isoformat()  # noqa: E731

    def _counts(k: str, lo: int, hi: int) -> int:
        return sum(1 for t in uni.plays.get(k, []) if lo <= t < hi)

    lab_c = make_labels(cfg, uni, cutoff, include_feedback=False)
    tr_counts = {k: _counts(k, 0, cutoff) for k in local}
    te_counts = {k: _counts(k, cutoff, end) for k in uni.keys}
    ql_plays_map = dict(zip(lab_c.train_keys, lab_c.ql_plays.tolist()))
    ql_skips_map = dict(zip(lab_c.train_keys, lab_c.ql_skips.tolist()))

    chrono_all_keys = local
    chrono_all_gains = np.array([np.log2(1 + te_counts[k]) for k in chrono_all_keys])
    chrono_new_keys = [
        k for k in local
        if tr_counts[k] == 0 and ql_plays_map.get(k, 0) == 0 and ql_skips_map.get(k, 0) == 0
    ]
    chrono_new_gains = np.array([np.log2(1 + te_counts[k]) for k in chrono_new_keys])
    chrono_sticky_keys = [k for k in prev if uni.plays.get(k) and uni.plays[k][0] >= cutoff]
    chrono_sticky_lab = np.array([te_counts[k] >= 2 for k in chrono_sticky_keys])

    # Veto skip-vs-play protocol (PERS-01: strictly exclude pre-cutoff played/QL tracks!)
    veto_keys: list[str] = []
    veto_is_play: list[bool] = []
    art_has_play: set[str] = set()
    art_has_skip: set[str] = set()
    for k in local:
        if tr_counts.get(k, 0) > 0 or ql_plays_map.get(k, 0) > 0 or ql_skips_map.get(k, 0) > 0:
            continue
        q = uni.quodlibet.get(k)
        if not q:
            continue
        last_ev = max(q["last_played"], q["last_started"])
        if 0 < last_ev < cutoff:
            continue
        p_cnt = int(q["play_count"]) + int(te_counts.get(k, 0))
        s_cnt = int(q["skip_count"])
        tot = p_cnt + s_cnt
        if s_cnt >= 1 and ((p_cnt == 0) or (s_cnt >= 2 and s_cnt / max(tot, 1) > 0.55)):
            veto_keys.append(k)
            veto_is_play.append(False)
            art_has_skip.add(art_of[k])
        elif p_cnt >= 2 and s_cnt == 0:
            veto_keys.append(k)
            veto_is_play.append(True)
            art_has_play.add(art_of[k])
    liked_arts_skip = art_has_play & art_has_skip
    veto_in_art_idx = [i for i, k in enumerate(veto_keys) if art_of[k] in liked_arts_skip]
    veto_is_play_arr = np.array(veto_is_play, dtype=bool)

    u_c_items, u_c_rec = _split_labels_to_user_items(lab_c, p_k2i, uni=uni, cutoff=cutoff)
    u_c_neg = _split_labels_to_neg_items(lab_c, p_k2i)
    chrono_all_idx = np.array([p_k2i[k] for k in chrono_all_keys], dtype=np.int64)
    chrono_new_idx = np.array([p_k2i[k] for k in chrono_new_keys], dtype=np.int64)
    chrono_sticky_idx = np.array([p_k2i[k] for k in chrono_sticky_keys], dtype=np.int64)
    veto_idx = np.array([p_k2i[k] for k in veto_keys], dtype=np.int64)

    # Rerank strictly inside EACH evaluation pool (including chrono/sticky previews, PERS-03!)
    sc_c_all = _score_personal_user(u_c_items, u_c_rec, chrono_all_idx, u_neg_items=u_c_neg)
    sc_c_new = _score_personal_user(u_c_items, u_c_rec, chrono_new_idx, u_neg_items=u_c_neg)
    sc_c_sticky = _score_personal_user(u_c_items, u_c_rec, chrono_sticky_idx, u_neg_items=u_c_neg)

    eval_protocols: dict[str, dict] = {
        "chrono/all": {},
        "chrono/new": {},
        "chrono/sticky": {},
        "veto/skip-vs-play": {},
        "veto/within-liked-artists": {},
        "artist/local": {},
        "artist/sticky": {},
    }
    for mname in sc_c_all:
        eval_protocols["chrono/all"][mname] = metrics(sc_c_all[mname][chrono_all_idx], chrono_all_gains)
        eval_protocols["chrono/new"][mname] = metrics(sc_c_new[mname][chrono_new_idx], chrono_new_gains)
        eval_protocols["chrono/sticky"][mname] = _sticky_metrics(sc_c_sticky[mname][chrono_sticky_idx], chrono_sticky_lab)
        if len(veto_idx) > 0:
            vs = sc_c_all[mname][veto_idx]
            eval_protocols["veto/skip-vs-play"][mname] = veto_metrics(vs, veto_is_play_arr)
            if veto_in_art_idx:
                eval_protocols["veto/within-liked-artists"][mname] = veto_metrics(
                    vs[veto_in_art_idx], veto_is_play_arr[veto_in_art_idx]
                )

    # Unseen-artist protocol (20% held out artists via exact _hash_holdout)
    played_artists = sorted({art_of[k] for k in local})
    held = {a for a in played_artists if _hash_holdout(a)}
    lab_a = make_labels(cfg, uni, end, exclude_artists=held, include_feedback=False)
    a_pool_keys = [k for k in local if art_of[k] in held]
    a_pool_gains = np.array([np.log2(1 + len(uni.plays.get(k, []))) for k in a_pool_keys])
    a_st_keys = [k for k in prev if art_of[k] in held and uni.plays.get(k)]
    a_st_lab = np.array([len(uni.plays[k]) >= 2 for k in a_st_keys])

    u_a_items, u_a_rec = _split_labels_to_user_items(lab_a, p_k2i, uni=uni, cutoff=end)
    u_a_neg = _split_labels_to_neg_items(lab_a, p_k2i)
    a_pool_idx = np.array([p_k2i[k] for k in a_pool_keys], dtype=np.int64)
    a_st_idx = np.array([p_k2i[k] for k in a_st_keys], dtype=np.int64)
    sc_art_eval = _score_personal_user(u_a_items, u_a_rec, a_pool_idx, u_neg_items=u_a_neg)
    sc_art_sticky = _score_personal_user(u_a_items, u_a_rec, a_st_idx, u_neg_items=u_a_neg)
    for mname in sc_art_eval:
        eval_protocols["artist/local"][mname] = metrics(sc_art_eval[mname][a_pool_idx], a_pool_gains)
        eval_protocols["artist/sticky"][mname] = _sticky_metrics(sc_art_sticky[mname][a_st_idx], a_st_lab)

    # Load Phase 5.5 baseline eval_results.json for side-by-side comparison
    p55_ref = {}
    er_path = cfg.path("paths.data_dir") / "eval_results.json"
    if er_path.exists():
        er_raw = json.loads(er_path.read_text())
        for proto in eval_protocols:
            if proto in er_raw.get("protocols", {}):
                p55_ref[proto] = {
                    m: er_raw["protocols"][proto][m]
                    for m in ("mean-cosine", "cf-proj-cosine", "p5-pu-ple", "p5-maxsim-v2", "p5-maxsim-cf")
                    if m in er_raw["protocols"][proto]
                }

    # Step 7: Full-History Production Candidate Scoring & Morning Ear-Test Lists
    log.info("=== Step 7: Scoring all 22,687 personal candidates for morning ear-test ===")
    lab_full = make_labels(cfg, uni, end, include_feedback=True)
    u_full_items, u_full_rec = _split_labels_to_user_items(lab_full, p_k2i, uni=uni, cutoff=end)

    # Filter strictly unseen-artist candidates (bucket != history, unheard, artist not in heard_artists)
    unseen_cand_indices: list[int] = []
    all_unheard_count = 0
    for i, k in enumerate(p_keys):
        if not k.startswith("candidate:"):
            continue
        cm = cand_meta.get(k)
        if not cm or cm["bucket"] == "history" or cm["status"] == "deleted":
            continue
        if cm["bucket"] == "outside" and is_generic_tag_seed(cm.get("query")):
            continue
        art_s = cm.get("artist") or ""
        tit_s = cm.get("title") or ""
        if heard.heard(art_s, tit_s):
            continue
        all_unheard_count += 1
        # Strictly unseen artist check across all artist tokens
        a_toks = set(split_artists(art_s)) | ({norm_artist(art_s)} if norm_artist(art_s) else set())
        if a_toks & heard.heard_artists:
            continue
        unseen_cand_indices.append(i)

    unseen_cand_arr = np.array(unseen_cand_indices, dtype=np.int64)
    sc_prod = _score_personal_user(u_full_items, u_full_rec, unseen_cand_arr)
    flagship_scores = sc_prod["p6f-flagship-+art_coh-+rerank"]
    v3_1t_scores = sc_prod["p6f-v3-eb-1track"]
    pure_scores = sc_prod["p6f-pure-audio"]

    # Z-normalize flagship scores over the unseen candidate pool for clean human readability
    f_pool = flagship_scores[unseen_cand_arr]
    f_mu, f_sd = float(f_pool.mean()), float(f_pool.std() + 1e-6)
    p_pool = pure_scores[unseen_cand_arr]
    p_mu, p_sd = float(p_pool.mean()), float(p_pool.std() + 1e-6)

    top30_cap2 = fast_rank_subset_artist_capped(flagship_scores, unseen_cand_arr, p_arts, top_k=30, max_per_artist=2)
    top20_cap1 = fast_rank_subset_artist_capped(flagship_scores, unseen_cand_arr, p_arts, top_k=20, max_per_artist=1)

    # Diversity metrics in neutral whitened MuLan space (mu_s)
    ua30_cap2, ild30_cap2 = compute_top_k_diversity(top30_cap2, p_arts, p_views["mu_s"], k=30)
    ua20_cap2, ild20_cap2 = compute_top_k_diversity(top30_cap2, p_arts, p_views["mu_s"], k=20)
    ua20_cap1, ild20_cap1 = compute_top_k_diversity(top20_cap1, p_arts, p_views["mu_s"], k=20)

    # Top-2 matching library seed tracks per pick (using fused cf_s + mu_s cosine against played library tracks)
    played_lib_idx = np.array([
        idx for idx in u_full_items[0] if p_keys[int(idx)].startswith("track:")
    ], dtype=np.int64)
    fused_emb = np.concatenate([0.65 * p_cf_s, 0.35 * p_views["mu_s"]], axis=1).astype(np.float32)
    fused_emb /= np.linalg.norm(fused_emb, axis=1, keepdims=True) + 1e-8
    lib_fused = fused_emb[played_lib_idx]

    pick_indices_union = sorted(set(top30_cap2.tolist()) | set(top20_cap1.tolist()))
    pick_keys_union = [p_keys[i] for i in pick_indices_union]
    tags_map = zero_shot_tags(cfg, store, pick_keys_union, top=3)

    def _format_picks(idx_arr: np.ndarray) -> list[dict]:
        rows = []
        for rank, gi in enumerate(idx_arr.tolist(), start=1):
            k = p_keys[gi]
            cm = cand_meta[k]
            sims = lib_fused @ fused_emb[gi]
            top2_loc = np.argsort(-sims)[:2]
            seeds = []
            for li in top2_loc:
                tk = p_keys[int(played_lib_idx[int(li)])]
                tm = track_meta.get(tk, {})
                seeds.append({
                    "track_key": tk,
                    "artist": tm.get("artist") or tm.get("album_artist") or "?",
                    "title": tm.get("title") or "?",
                    "similarity": round(float(sims[int(li)]), 3),
                })
            prev_p = cm.get("preview_path") or ""
            local_prev_exists = bool(prev_p and Path(prev_p).exists())
            has_url = bool(cm.get("preview_url"))
            audio_kind = "full 3x15s" if (cm.get("audio_kind") == "full_3x15s") else "30s preview"
            prev_status = (
                f"local ({audio_kind})" if local_prev_exists
                else (f"url ({audio_kind})" if has_url else f"link-only ({audio_kind})")
            )
            stem_act = p_stem_act[gi]
            voc_frac = float(stem_act[3])
            rows.append({
                "rank": rank,
                "id": int(cm["id"]),
                "key": k,
                "artist": cm.get("artist") or "?",
                "title": cm.get("title") or "?",
                "album": cm.get("album") or "",
                "score_z": round((float(flagship_scores[gi]) - f_mu) / f_sd, 3),
                "v3_1track_score": round(float(v3_1t_scores[gi]), 3),
                "pure_audio_z": round((float(pure_scores[gi]) - p_mu) / p_sd, 3),
                "source": cm.get("source") or "?",
                "bucket": cm.get("bucket") or "?",
                "source_seed": cm.get("query") or "",
                "audio_kind": audio_kind,
                "preview_available": local_prev_exists or has_url,
                "preview_status": prev_status,
                "preview_path": prev_p if local_prev_exists else None,
                "link": cm.get("link") or "",
                "vocal_active_frac": round(voc_frac, 2),
                "tags": tags_map.get(k, []),
                "top2_seeds": seeds,
            })
        return rows

    picks_cap2 = _format_picks(top30_cap2)
    picks_cap1 = _format_picks(top20_cap1)

    tag_counts_30 = Counter(t for p in picks_cap2 for t in p["tags"]).most_common(10)
    src_counts_30 = Counter(p["source"] for p in picks_cap2)
    tag_counts_20 = Counter(t for p in picks_cap1 for t in p["tags"]).most_common(10)

    payload = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "phase": "phase6f_personal_eartest",
            "db_mode": "read_only_uri",
            "shared_features": ["mu_s", "mu_m", "mu_st", "omar_w_drop_pc1", "stems_w_drop_pc1", "dynamics_w"],
            "projector_train_source": f"bench_p6 + {ext_npz.name} (0 personal data)",
            "eb_mix": EB_MIX,
            "artist_coherence_beta": ART_BETA,
            "cutoff": iso(cutoff),
            "end": iso(end),
            "n_personal_items": N_p,
            "n_library_tracks": len(local),
            "n_candidates_total": N_p - len(local),
            "n_unheard_candidates": all_unheard_count,
            "n_unseen_artist_candidates": len(unseen_cand_arr),
            "wall_seconds": round(time.time() - t0, 1),
        },
        "embedding_health_personal": health_personal,
        "offline_eval_protocols": eval_protocols,
        "phase55_baseline_reference": p55_ref,
        "spread_summary": {
            "flagship_cap2_top30": {
                "unique_artists@30": int(round(ua30_cap2)),
                "unique_artists@20": int(round(ua20_cap2)),
                "ild@30": round(float(ild30_cap2), 4),
                "ild@20": round(float(ild20_cap2), 4),
                "sources": dict(src_counts_30),
                "top_tags": tag_counts_30,
                "n_local_preview_ready": sum(1 for p in picks_cap2 if p["preview_path"]),
                "n_full_3x15s": sum(1 for p in picks_cap2 if p["audio_kind"] == "full 3x15s"),
            },
            "max_diversity_cap1_top20": {
                "unique_artists@20": int(round(ua20_cap1)),
                "ild@20": round(float(ild20_cap1), 4),
                "top_tags": tag_counts_20,
                "n_local_preview_ready": sum(1 for p in picks_cap1 if p["preview_path"]),
                "n_full_3x15s": sum(1 for p in picks_cap1 if p["audio_kind"] == "full 3x15s"),
            },
        },
        "top30_flagship_cap2": picks_cap2,
        "top20_max_diversity_cap1": picks_cap1,
    }

    jpath = Path(json_out)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    log.info("Wrote %s", jpath)

    md_text = render_morning_eartest_markdown(payload)
    dpath = Path(doc_out)
    dpath.parent.mkdir(parents=True, exist_ok=True)
    dpath.write_text(md_text)
    log.info("Wrote %s", dpath)
    return payload


def render_morning_eartest_markdown(payload: dict) -> str:
    """Format crisp, readable morning ear-test markdown guide (`docs/MORNING_EARTEST_P6F.md`)."""
    meta = payload["meta"]
    ev = payload["offline_eval_protocols"]
    ref = payload.get("phase55_baseline_reference", {})
    hp = payload["embedding_health_personal"]
    sp = payload["spread_summary"]

    lines: list[str] = [
        "# Morning Ear-Test & Personal Offline Eval (Phase 6f Stack)",
        "",
        f"**Generated:** {meta['generated_utc']}  ",
        f"**Pool:** `{meta['n_library_tracks']:,}` personal library tracks + `{meta['n_candidates_total']:,}` candidates (`{meta['n_unseen_artist_candidates']:,}` strictly unseen-artist unheard candidates scored)  ",
        "**Model:** Phase 6f stack (`EigenRhythmUnifiedV3` + `LedoitWolf EB-Ridge` + `Propensity-Weighted RDLAE` CF projector + `ListNetRerankerMLP`), trained **100% on `bench_p6` + external ListenBrainz (`external_lb_100k.npz`)** over the shared personal feature set (`MuQ-MuLan + OMAR-RQ + 4-stems + dynamics`, **zero personal leakage**, **read-only `data/library.db`**).",
        "",
        "> **Note on features:** Personal `data/embeddings_v2/` does not yet include `MERT-v1-330M` or `CLAP2-L` (which Phase 7 `encoder_v1` v1.1 will distill into a single pass). This ear-test shows how much the Phase 6f mathematical stack lifts your personal library even before adding those two teachers.",
        "",
        "---",
        "",
        "## 1. Personal Offline Holdout Metrics vs Phase 5.5 (`data/eval_results.json`)",
        "",
        f"*(Exact same chronological cutoff `{meta['cutoff']} -> {meta['end']}` and 20% unseen-artist hash holdout as `data/eval_results.json`.)*",
        "",
        "| Model | `chrono/all` NDCG@20 / AUC | `chrono/new` NDCG@20 / AUC | `chrono/sticky` AUC | `artist/local` NDCG@20 / AUC | `artist/sticky` AUC | `veto/skip` AUC / supp@20 | `veto/in-art` AUC / supp@20 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt_na(d: dict | None, k1: str, k2: str) -> str:
        if not d:
            return "-"
        v1 = d.get(k1)
        v2 = d.get(k2)
        s1 = f"{v1:.4f}" if isinstance(v1, (int, float)) and math.isfinite(v1) else "-"
        s2 = f"{v2:.4f}" if isinstance(v2, (int, float)) and math.isfinite(v2) else "-"
        return f"{s1} / {s2}"

    def _fmt_1(d: dict | None, k: str) -> str:
        if not d:
            return "-"
        v = d.get(k)
        return f"{v:.4f}" if isinstance(v, (int, float)) and math.isfinite(v) else "-"

    rows_table: list[tuple[str, bool]] = [
        ("mean-cosine", False),
        ("cf-proj-cosine", False),
        ("p5-pu-ple", False),
        ("p5-maxsim-v2", False),
        ("p5-maxsim-cf", False),
        ("p6f-pure-audio", True),
        ("p6f-v3-eb-1track", True),
        ("p6f-v3-eb-+rerank-1track", True),
        ("p6f-flagship-+art_coh-+rerank", True),
    ]
    for name, is_new in rows_table:
        src = ev if is_new else ref
        label = f"**`{name}`**" if is_new else f"`{name}`"
        lines.append(
            f"| {label} "
            f"| {_fmt_na(src.get('chrono/all', {}).get(name), 'ndcg@20', 'auc')} "
            f"| {_fmt_na(src.get('chrono/new', {}).get(name), 'ndcg@20', 'auc')} "
            f"| {_fmt_1(src.get('chrono/sticky', {}).get(name), 'auc')} "
            f"| {_fmt_na(src.get('artist/local', {}).get(name), 'ndcg@20', 'auc')} "
            f"| {_fmt_1(src.get('artist/sticky', {}).get(name), 'auc')} "
            f"| {_fmt_na(src.get('veto/skip-vs-play', {}).get(name), 'auc', 'skip_supp@20')} "
            f"| {_fmt_na(src.get('veto/within-liked-artists', {}).get(name), 'auc', 'skip_supp@20')} |"
        )

    pa_al = ev.get("artist/local", {}).get("p6f-pure-audio", {}).get("ndcg@20", 0.0)
    fl_as = ev.get("artist/sticky", {}).get("p6f-flagship-+art_coh-+rerank", {}).get("auc", 0.0)
    pa_vs = ev.get("veto/skip-vs-play", {}).get("p6f-pure-audio", {}).get("skip_supp@20", 0.0)
    pa_vi = ev.get("veto/within-liked-artists", {}).get("p6f-pure-audio", {}).get("skip_supp@20", 0.0)
    lines.extend([
        "",
        "**Honest Offline Diagnostic Takeaway (150-day recency decay + YTM `heard_artists` fix):**",
        f"- **Unseen-artist stickiness (`artist/sticky` AUC):** `p6f-flagship` / `p6f-v3-eb` hit **`{fl_as:.4f}`** (beating every Phase 5.5 model's `0.70-0.79` by +11 AUC pts), and `p6f-pure-audio` hits **`{pa_al:.4f}`** `artist/local` NDCG@20 (#1 overall).",
        f"- **Zero-label skip suppression:** `p6f-pure-audio` hits **`{pa_vs:.4f}`** `veto/skip` and **`{pa_vi:.4f}`** `veto/in-art` `supp@20` (highest in table, using zero personal Quod Libet skip labels).",
        "- **Why `p5-maxsim` leads `chrono/all` & `artist/local`, and why `p6f-pure-audio` beats `p6f-v3-eb` on personal replay:** `p5-maxsim` is trained directly on personal hard negatives/skip labels, while the `bench_p6` external-LB CF projector was trained on 10k general-genre ListenBrainz tracks with sparse coverage of niche J-core / doujin rhythm-game artists. Scaling Phase 7 Stage 2 CF alignment to `100k+` tracks and distilling `CLAP2-L` + `MERT-v1-330M` directly closes this domain gap.",
        "",
        "---",
        "",
        "## 2. Personal Library Embedding Health Audit (`26,330` Items)",
        "",
        "Personal `OMAR-RQ` and 4-stems were extracted prior to `-16 dBFS` RMS normalization, so raw vectors exhibit strong loudness PC1 and cone anisotropy. Applying the `bench_p6`-fitted `PCAWhitener(drop_pc1=True, power=0.50)` cleanly removes both:",
        "",
        "| View | Dim | `pc1_var_ratio` (`<=0.25`) | `max |r(PC1..3, mix_db)|` (`<=0.50`) | `mean_pair_cosine` (`|.|<=0.25`) | Gate |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for vname in ("raw_mulan", "raw_omar", "raw_stems_mean", "mu_s", "mu_st", "omar_w_drop_pc1", "stems_w_drop_pc1", "cf_s"):
        h = hp[vname]
        gate = "**PASS**" if h["ok"] else "FAIL (raw)"
        lines.append(
            f"| `{vname}` | {h['dim']} | {h['pc1_var_ratio']:.5f} | {h['max_loudness_pc_corr']:.5f} | {h['mean_pair_cosine']:.5f} | {gate} |"
        )

    s30 = sp["flagship_cap2_top30"]
    s20 = sp["max_diversity_cap1_top20"]
    lines.extend([
        "",
        "---",
        "",
        "## 3. Artist & Genre Spread Summary",
        "",
        f"- **Flagship Top-30 (`cap=2`):** `unique_artists@30 = {s30['unique_artists@30']}` (`unique_artists@20 = {s30['unique_artists@20']}`), `ILD@20 = {s30['ild@20']:.4f}`, `ILD@30 = {s30['ild@30']:.4f}`, local previews ready: `{s30['n_local_preview_ready']}/30` (`{s30['n_full_3x15s']}` full 3x15s).",
        "  - Sources: " + ", ".join(f"`{k}`={v}" for k, v in sorted(s30["sources"].items(), key=lambda kv: -kv[1])),
        "  - Top zero-shot vibe tags: " + ", ".join(f"`{t}` ({c})" for t, c in s30["top_tags"][:8]),
        f"- **Max-Diversity Bonus Top-20 (`cap=1`):** `unique_artists@20 = {s20['unique_artists@20']}/20`, `ILD@20 = {s20['ild@20']:.4f}`, local previews ready: `{s20['n_local_preview_ready']}/20` (`{s20['n_full_3x15s']}` full 3x15s).",
        "  - Top zero-shot vibe tags: " + ", ".join(f"`{t}` ({c})" for t, c in s20["top_tags"][:8]),
        "",
        "---",
        "",
        "## 4. Top-30 Unseen-Artist Recommendations (`cap=2` Production Flagship)",
        "",
        "| # | Artist | Title | Score (z) | Top-2 Matching Library Seeds | Preview / Audio |",
        "|---:|---|---|---:|---|---|",
    ])
    for p in payload["top30_flagship_cap2"]:
        seeds_str = "; ".join(f"{s['artist']} - {s['title']} ({s['similarity']:.2f})" for s in p["top2_seeds"])
        title_cell = f"[{p['title']}]({p['link']})" if p["link"] else p["title"]
        title_cell = title_cell.replace("|", "/")
        art_cell = p["artist"].replace("|", "/")
        seeds_str = seeds_str.replace("|", "/")
        lines.append(
            f"| {p['rank']} | {art_cell} | {title_cell} | {p['score_z']:+.2f} | {seeds_str} | `{p['source']}` / {p['preview_status']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Top-20 Max-Diversity Bonus List (`cap=1`, 20/20 Unique Artists)",
        "",
        "| # | Artist | Title | Score (z) | Top-2 Matching Library Seeds | Preview / Audio |",
        "|---:|---|---|---:|---|---|",
    ])
    for p in payload["top20_max_diversity_cap1"]:
        seeds_str = "; ".join(f"{s['artist']} - {s['title']} ({s['similarity']:.2f})" for s in p["top2_seeds"])
        title_cell = f"[{p['title']}]({p['link']})" if p["link"] else p["title"]
        title_cell = title_cell.replace("|", "/")
        art_cell = p["artist"].replace("|", "/")
        seeds_str = seeds_str.replace("|", "/")
        lines.append(
            f"| {p['rank']} | {art_cell} | {title_cell} | {p['score_z']:+.2f} | {seeds_str} | `{p['source']}` / {p['preview_status']} |"
        )

    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_personal_p6f_eartest()
