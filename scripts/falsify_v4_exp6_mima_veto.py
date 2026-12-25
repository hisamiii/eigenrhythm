#!/usr/bin/env python3
"""$0 CU CPU-only falsification probe for V4 Experiments 6a (Gated-MIMA) & 6b (Signed MaxSim Veto + lb_2852_skips).

Hard invariants:
  - 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`), SQLite `?mode=ro` ONLY.
  - Zero access to sealed `final_test`, zero mutation of `data/` or `outputs/`.
  - Single source of truth: imports `v4.mima_veto`, `bench.v2_inductive_eval`, `model.eval.veto_metrics`,
    and `data.zero_leakage_blocklist.ZeroLeakageBlocklist`.
  - Strict zero-leakage: 5-fold user-disjoint CV on `bench_p6`, verified 0-violation audit on
    `outputs/lb_2852_skips`, and exact pre-cutoff chronological split on `docs/EVAL.md`'s 556-track
    explicit skip benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REPO = Path("/home/q/Development/Projects/music-discovery")
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT), str(MAIN_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eigenrhythm.encoder_v3.model import MIX_DB_DYNAMICS_INDEX  # noqa: E402
from eigenrhythm.ingest.matching import compute_actr  # noqa: E402
from eigenrhythm.model.data import load_store  # noqa: E402
from eigenrhythm.model.eval import roc_auc, veto_metrics  # noqa: E402
from eigenrhythm.v4.mima_veto import (  # noqa: E402
    GatedMIMAConfig,
    GatedMIMAMultiInterestResidual,
    SignedMaxSimVetoConfig,
    SignedMaxSimVetoHead,
    aggregate_catalog_skip_stats,
    compute_audio_spectral_entropy,
    extract_sinkhorn_prototypes,
    load_lb_2852_skips,
)


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _resolve_main_path(rel: str, root: Path) -> Path:
    p = root / rel
    if p.exists():
        return p
    alt = MAIN_REPO / rel
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Missing artifact {rel} under {root} or {MAIN_REPO}")


def _l2_norm_np(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return (x / np.maximum(n, eps)).astype(np.float32)


def _ndcg_at_k_cap(
    scores: np.ndarray,
    pool: np.ndarray,
    targets: set[int],
    arts: np.ndarray,
    *,
    k: int = 20,
    cap: int | None = 2,
) -> float:
    if not targets:
        return 0.0
    sc = scores[pool]
    # Fast top shortlist enough to fill cap=2
    n_short = min(len(pool), max(k * 6, 120))
    if n_short < len(pool):
        idx = np.argpartition(-sc, n_short - 1)[:n_short]
        idx = idx[np.argsort(-sc[idx], kind="mergesort")]
    else:
        idx = np.argsort(-sc, kind="mergesort")
    ranked = pool[idx]
    chosen: list[int] = []
    if cap is None:
        chosen = [int(t) for t in ranked[:k]]
    else:
        cnt: dict[int, int] = {}
        for t in ranked:
            ti = int(t)
            a = int(arts[ti])
            c = cnt.get(a, 0)
            if c >= cap:
                continue
            cnt[a] = c + 1
            chosen.append(ti)
            if len(chosen) >= k:
                break
    dcg = 0.0
    for r, ti in enumerate(chosen, start=1):
        if ti in targets:
            dcg += 1.0 / math.log2(r + 1.0)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(k, len(targets)) + 1))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def _per_user_cold_metrics(
    scores: np.ndarray,
    pools: list[np.ndarray],
    targets: list[set[int]],
    arts: np.ndarray,
    *,
    compute_auc: bool = True,
) -> dict[str, np.ndarray]:
    n_u = len(pools)
    cap2 = np.zeros(n_u, dtype=np.float64)
    peak = np.zeros(n_u, dtype=np.float64)
    aucs = np.zeros(n_u, dtype=np.float64)
    for i in range(n_u):
        pool = pools[i]
        tgts = targets[i]
        cap2[i] = _ndcg_at_k_cap(scores[i], pool, tgts, arts, k=20, cap=2)
        if compute_auc:
            peak[i] = _ndcg_at_k_cap(scores[i], pool, tgts, arts, k=20, cap=None)
            y = np.isin(pool, list(tgts))
            aucs[i] = roc_auc(scores[i, pool], y) if (y.any() and (~y).any()) else 0.5
    return {"cap2": cap2, "peak": peak, "auc": aucs}


# ============================================================================
# Part 1: Exp 6a Gated-MIMA on bench_p6 (Q1..Q4 Entropy Split, 5-Fold User CV)
# ============================================================================


def run_exp6a_gated_mima_bench_p6(data_root: Path, *, seed: int = 7) -> dict[str, Any]:
    from eigenrhythm.bench.v2_inductive_eval import (
        EigenRhythmUnifiedV3,
        UnifiedViewSpec,
        combine_track_and_artist_coherence,
        make_p6g_v3_config,
        zscore_rows,
    )

    t0 = time.perf_counter()
    fp_path = _resolve_main_path("data/bench_p6/fast_pack_p6f.npz", data_root)
    with np.load(fp_path, allow_pickle=False) as d:
        arts = np.asarray(d["track_artist_id"], dtype=np.int64)
        user_folds = np.asarray(d["user_folds"], dtype=np.int64)
        c_tr_ptr = np.asarray(d["c_tr_ptr"], dtype=np.int64)
        c_tr_idx = np.asarray(d["c_tr_idx"], dtype=np.int64)
        c_tr_w = np.asarray(d["c_tr_w"], dtype=np.float32)
        c_sa_ptr = np.asarray(d["c_sa_ptr"], dtype=np.int64)
        c_sa_id = np.asarray(d["c_sa_id"], dtype=np.int64)
        c_te_ptr = np.asarray(d["c_te_ptr"], dtype=np.int64)
        c_te_idx = np.asarray(d["c_te_idx"], dtype=np.int64)

        mu_s = np.asarray(d["mu_512_s"], dtype=np.float32)
        r_mu_s = np.asarray(d["r_mu_512_s"], dtype=np.float32)
        clap_s = np.asarray(d["clap_s"], dtype=np.float32)
        r_clap_s = np.asarray(d["r_clap_s"], dtype=np.float32)
        mert_s = np.asarray(d["mert_s"], dtype=np.float32)
        r_mert_s = np.asarray(d["r_mert_s"], dtype=np.float32)
        cf_s = np.asarray(d["cf_p6f_s"], dtype=np.float32)
        r_cf_s = np.asarray(d["r_cf_p6f_s"], dtype=np.float32)
        cf_m = np.asarray(d["cf_p6f_m"], dtype=np.float32)
        r_cf_m = np.asarray(d["r_cf_p6f_m"], dtype=np.float32)

    n_tracks = len(arts)
    n_users = len(user_folds)
    c_items: list[tuple[np.ndarray, np.ndarray]] = []
    pools: list[np.ndarray] = []
    targets: list[set[int]] = []
    for u in range(n_users):
        c_items.append((c_tr_idx[c_tr_ptr[u] : c_tr_ptr[u + 1]], c_tr_w[c_tr_ptr[u] : c_tr_ptr[u + 1]]))
        sa = c_sa_id[c_sa_ptr[u] : c_sa_ptr[u + 1]]
        pools.append(np.where(~np.isin(arts, sa))[0])
        targets.append(set(int(x) for x in c_te_idx[c_te_ptr[u] : c_te_ptr[u + 1]]))

    cfg_p6 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    # Evaluate on BOTH Pure Audio (0%-CF) and Inductive-CF (S1)
    regimes = {
        "pure_audio_0cf": (
            [
                UnifiedViewSpec("mu_s", mu_s, r_mu_s, w_ridge=0.45 * 0.88, w_csls=0.45 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("clap_s", clap_s, r_clap_s, w_ridge=0.35 * 0.88, w_csls=0.35 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("mert_s", mert_s, r_mert_s, w_ridge=0.20 * 0.88, w_csls=0.20 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
            ],
            _l2_norm_np(np.concatenate([0.67 * mu_s, 0.59 * clap_s, 0.45 * mert_s], axis=1)),
        ),
        "inductive_cf_s1": (
            [
                UnifiedViewSpec("cf_s", cf_s, r_cf_s, w_ridge=0.42 * 0.88, w_csls=0.42 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("cf_m", cf_m, r_cf_m, w_ridge=0.22 * 0.88, w_csls=0.22 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("mu_s", mu_s, r_mu_s, w_ridge=0.16 * 0.88, w_csls=0.16 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("clap_s", clap_s, r_clap_s, w_ridge=0.12 * 0.88, w_csls=0.12 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
                UnifiedViewSpec("mert_s", mert_s, r_mert_s, w_ridge=0.08 * 0.88, w_csls=0.08 * 0.12, ridge_lam=10.0, ridge_bg=3.0),
            ],
            _l2_norm_np(np.concatenate([0.65 * cf_s, 0.47 * cf_m, 0.40 * mu_s, 0.35 * clap_s, 0.28 * mert_s], axis=1)),
        ),
    }

    # Purely audio-inductive spectral entropy H_u computed from Pure Audio space (zero metadata, zero CF!)
    aud_vec_t = torch.from_numpy(regimes["pure_audio_0cf"][1])
    h_spec_np = np.zeros(n_users, dtype=np.float32)
    audio_disp_np = np.zeros(n_users, dtype=np.float32)
    for u in range(n_users):
        idxs, wts = c_items[u]
        hv = aud_vec_t[idxs]
        hw = torch.from_numpy(wts)
        h_spec_np[u] = float(compute_audio_spectral_entropy(hv, hw, top_k_eigs=8, normalize=True).item())
        # Mean pairwise cosine distance for reference
        g_hh = hv @ hv.T
        audio_disp_np[u] = float(1.0 - g_hh.mean().item())
    print(f"[exp6a] spectral entropy computed for {n_users} users ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Q1..Q4 quartiles by audio spectral entropy (primary) and audio dispersion
    qs = np.quantile(h_spec_np, [0.25, 0.50, 0.75])
    q_masks = {
        "Q1": h_spec_np <= qs[0],
        "Q2": (h_spec_np > qs[0]) & (h_spec_np <= qs[1]),
        "Q3": (h_spec_np > qs[1]) & (h_spec_np <= qs[2]),
        "Q4": h_spec_np > qs[2],
    }

    regime_out: dict[str, Any] = {}
    for rname, (specs, emb_mat) in regimes.items():
        u_v3 = EigenRhythmUnifiedV3(specs, cfg_p6, device="cpu")
        base_raw = combine_track_and_artist_coherence(
            *u_v3.score_components(c_items, arts, compute_artist_coherence=True),
            arts,
            beta=0.35,
            tau=2.0,
            variance_preserve=True,
        )
        base_z = zscore_rows(base_raw).astype(np.float32)
        base_m = _per_user_cold_metrics(base_z, pools, targets, arts)
        print(f"[exp6a:{rname}] baseline scored cap2={base_m['cap2'].mean():.5f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Pre-extract Sinkhorn multi-interest prototypes for K_m in (4, 6)
        emb_t = torch.from_numpy(emb_mat)
        proto_cache: dict[int, tuple[torch.Tensor, np.ndarray]] = {}
        for km in (4, 6):
            plist = []
            wpcs = np.zeros(n_users, dtype=np.float32)
            for u in range(n_users):
                idxs, wts = c_items[u]
                pu, wpc = extract_sinkhorn_prototypes(
                    emb_t[idxs], torch.from_numpy(wts), n_protos=km, n_em_steps=6, sinkhorn_eps=0.12, sinkhorn_iters=5
                )
                plist.append(pu)
                wpcs[u] = float(wpc.item())
            proto_cache[km] = (torch.stack(plist, dim=0), wpcs)

        # Precompute residual z-scored matrices for candidate (km, tau), BOTH raw AND CSLS hubness-corrected!
        # (Compute mean r_hub across regime's views for CSLS-corrected prototype similarity)
        mean_rhub = np.mean([sp.r_hub for sp in specs], axis=0).astype(np.float32)  # (N,)
        res_cache: dict[tuple[int, float], np.ndarray] = {}
        res_csls_cache: dict[tuple[int, float], np.ndarray] = {}
        for km in (4, 6):
            protos_all = proto_cache[km][0]
            for tau in (0.08, 0.14, 0.22):
                mod = GatedMIMAMultiInterestResidual(GatedMIMAConfig(n_protos=km, tau=tau))
                with torch.no_grad():
                    r_mat = mod.score_residual(protos_all, emb_t, zscore_per_user=True).numpy().astype(np.float32)
                    # CSLS-corrected prototype cosine: subtract 0.5 * r_hub[c] BEFORE smooth-max!
                    p_n = F.normalize(protos_all.float(), dim=-1)
                    v_n = F.normalize(emb_t.float(), dim=-1)
                    sim_ck = torch.matmul(p_n.reshape(n_users * km, -1), v_n.transpose(0, 1)).reshape(n_users, km, n_tracks).transpose(1, 2)
                    sim_csls = sim_ck - 0.5 * torch.from_numpy(mean_rhub)[None, :, None]
                    r_csls_raw = tau * (torch.logsumexp(sim_csls / tau, dim=-1) - math.log(float(km)))
                    mu_c = r_csls_raw.mean(dim=-1, keepdim=True)
                    sd_c = r_csls_raw.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
                    r_csls = ((r_csls_raw - mu_c) / sd_c).numpy().astype(np.float32)
                res_cache[(km, tau)] = r_mat
                res_csls_cache[(km, tau)] = r_csls
        print(f"[exp6a:{rname}] prototypes & raw+CSLS residuals cached ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Precompute cap2-only union top-300 shortlists strictly for fast inner CV grid search (final OOF uses FULL pool!)
        cv_pools: list[np.ndarray] = []
        for u in range(n_users):
            pl_u = pools[u]
            k_s = min(len(pl_u), 200)
            top_b = pl_u[np.argpartition(-base_z[u, pl_u], k_s - 1)[:k_s]]
            top_r = pl_u[np.argpartition(-res_cache[(4, 0.14)][u, pl_u], k_s - 1)[:k_s]]
            cv_pools.append(np.unique(np.concatenate([top_b, top_r])))

        # Strict 5-fold user-disjoint CV for: (a) ungated_mima, (b) gated_mima (raw), (c) gated_mima_csls
        oof_ungated = np.zeros_like(base_z)
        oof_gated = np.zeros_like(base_z)
        oof_gated_csls = np.zeros_like(base_z)
        oof_eta = np.zeros(n_users, dtype=np.float32)
        oof_wpc = np.zeros(n_users, dtype=np.float32)
        fold_cfgs: list[dict[str, Any]] = []

        for f in range(5):
            tr_m = user_folds != f
            te_m = user_folds == f
            tr_idx = np.where(tr_m)[0]
            te_idx = np.where(te_m)[0]
            h_tr = h_spec_np[tr_idx]
            h_te = h_spec_np[te_idx]
            q1_cut_tr = float(np.quantile(h_tr, 0.25))
            q1_tr_sub = h_tr <= q1_cut_tr

            # 1. Tune ungated_mima strictly on tr folds
            best_ug = (4, 0.14, 0.05)
            best_ug_sc = -1.0
            for km in (4, 6):
                for tau in (0.08, 0.14, 0.22):
                    rm = res_cache[(km, tau)]
                    for eta_c in (0.05, 0.10, 0.15, 0.25):
                        sc_tr = base_z[tr_idx] + eta_c * rm[tr_idx]
                        m_tr = _per_user_cold_metrics(
                            sc_tr, [cv_pools[i] for i in tr_idx], [targets[i] for i in tr_idx], arts, compute_auc=False
                        )
                        val = float(m_tr["cap2"].mean())
                        if val > best_ug_sc:
                            best_ug_sc = val
                            best_ug = (km, tau, eta_c)
            oof_ungated[te_idx] = base_z[te_idx] + best_ug[2] * res_cache[(best_ug[0], best_ug[1])][te_idx]

            # 2. Tune gated_mima strictly on tr folds using train-fold standardized z_H (fixes narrow whitened H_u span!)
            h_mu_tr = float(h_tr.mean())
            h_sd_tr = max(float(h_tr.std()), 1e-4)
            zh_tr = ((h_tr - h_mu_tr) / h_sd_tr).astype(np.float32)
            zh_te = ((h_te - h_mu_tr) / h_sd_tr).astype(np.float32)

            best_gm = (4, 0.14, 0.05, 0.5, 4.0, 0.25)
            best_gm_sc = -1.0
            base_q1_tr = float(base_m["cap2"][tr_idx][q1_tr_sub].mean())
            for km in (4, 6):
                for tau in (0.08, 0.14, 0.22):
                    rm = res_cache[(km, tau)]
                    for eta_max in (0.04, 0.08, 0.15, 0.25):
                        for z0 in (0.0, 0.4, 0.8):
                            mod = GatedMIMAMultiInterestResidual(
                                GatedMIMAConfig(
                                    n_protos=km,
                                    tau=tau,
                                    eta_max=eta_max,
                                    entropy_threshold=z0,
                                    entropy_sharpness=4.0,
                                    hard_q1_deadzone=0.25,
                                )
                            )
                            with torch.no_grad():
                                eta_tr = mod.compute_gate(torch.from_numpy(zh_tr)).numpy()
                            sc_tr = base_z[tr_idx] + eta_tr[:, None] * rm[tr_idx]
                            m_tr = _per_user_cold_metrics(
                                sc_tr,
                                [cv_pools[i] for i in tr_idx],
                                [targets[i] for i in tr_idx],
                                arts,
                                compute_auc=False,
                            )
                            q1_delta_bps = (float(m_tr["cap2"][q1_tr_sub].mean()) - base_q1_tr) * 1e4
                            if q1_delta_bps < -2.0:
                                continue
                            val = float(m_tr["cap2"].mean())
                            if val > best_gm_sc:
                                best_gm_sc = val
                                best_gm = (km, tau, eta_max, z0, 4.0, 0.25)

            km_b, tau_b, em_b, z0_b, sh_b, dz_b = best_gm
            mod_b = GatedMIMAMultiInterestResidual(
                GatedMIMAConfig(
                    n_protos=km_b,
                    tau=tau_b,
                    eta_max=em_b,
                    entropy_threshold=z0_b,
                    entropy_sharpness=sh_b,
                    hard_q1_deadzone=dz_b,
                )
            )
            with torch.no_grad():
                eta_te = mod_b.compute_gate(torch.from_numpy(zh_te)).numpy()
            oof_eta[te_idx] = eta_te
            oof_wpc[te_idx] = proto_cache[km_b][1][te_idx]
            oof_gated[te_idx] = base_z[te_idx] + eta_te[:, None] * res_cache[(km_b, tau_b)][te_idx]

            # 3. Also evaluate CSLS hubness-corrected gated MIMA (exact same CV protocol!)
            best_gmc = (4, 0.14, 0.05, 0.5)
            best_gmc_sc = -1.0
            for km in (4, 6):
                for tau in (0.08, 0.14, 0.22):
                    rmc = res_csls_cache[(km, tau)]
                    for eta_max in (0.04, 0.08, 0.15, 0.25):
                        for z0 in (0.0, 0.4, 0.8):
                            modc = GatedMIMAMultiInterestResidual(
                                GatedMIMAConfig(
                                    n_protos=km, tau=tau, eta_max=eta_max,
                                    entropy_threshold=z0, entropy_sharpness=4.0, hard_q1_deadzone=0.25,
                                )
                            )
                            with torch.no_grad():
                                eta_tr_c = modc.compute_gate(torch.from_numpy(zh_tr)).numpy()
                            sc_tr_c = base_z[tr_idx] + eta_tr_c[:, None] * rmc[tr_idx]
                            m_tr_c = _per_user_cold_metrics(
                                sc_tr_c, [cv_pools[i] for i in tr_idx], [targets[i] for i in tr_idx], arts, compute_auc=False
                            )
                            if (float(m_tr_c["cap2"][q1_tr_sub].mean()) - base_q1_tr) * 1e4 < -2.0:
                                continue
                            vc = float(m_tr_c["cap2"].mean())
                            if vc > best_gmc_sc:
                                best_gmc_sc = vc
                                best_gmc = (km, tau, eta_max, z0)
            mod_c = GatedMIMAMultiInterestResidual(
                GatedMIMAConfig(
                    n_protos=best_gmc[0], tau=best_gmc[1], eta_max=best_gmc[2],
                    entropy_threshold=best_gmc[3], entropy_sharpness=4.0, hard_q1_deadzone=0.25,
                )
            )
            with torch.no_grad():
                eta_te_c = mod_c.compute_gate(torch.from_numpy(zh_te)).numpy()
            oof_gated_csls[te_idx] = base_z[te_idx] + eta_te_c[:, None] * res_csls_cache[(best_gmc[0], best_gmc[1])][te_idx]

            fold_cfgs.append({
                "fold": f,
                "ungated": {"km": best_ug[0], "tau": best_ug[1], "eta": best_ug[2]},
                "gated": {"km": km_b, "tau": tau_b, "eta_max": em_b, "z0": round(z0_b, 4)},
                "gated_csls": {"km": best_gmc[0], "tau": best_gmc[1], "eta_max": best_gmc[2], "z0": round(best_gmc[3], 4)},
            })

        # Noise mutant: random Gaussian prototypes with same oof_eta
        rng = np.random.default_rng(seed + 777)
        noise_p = torch.from_numpy(_l2_norm_np(rng.standard_normal((n_users, 4, emb_mat.shape[1])).astype(np.float32)))
        with torch.no_grad():
            noise_res = GatedMIMAMultiInterestResidual(GatedMIMAConfig(n_protos=4, tau=0.14)).score_residual(
                noise_p, emb_t, zscore_per_user=True
            ).numpy()
        oof_noise = (base_z + oof_eta[:, None] * noise_res).astype(np.float32)

        ug_m = _per_user_cold_metrics(oof_ungated, pools, targets, arts)
        gm_m = _per_user_cold_metrics(oof_gated, pools, targets, arts)
        gmc_m = _per_user_cold_metrics(oof_gated_csls, pools, targets, arts)
        nm_m = _per_user_cold_metrics(oof_noise, pools, targets, arts)

        def _summ(m: dict[str, np.ndarray], ref: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
            d_out: dict[str, Any] = {
                "cap2": round(float(m["cap2"].mean()), 5),
                "peak": round(float(m["peak"].mean()), 5),
                "auc": round(float(m["auc"].mean()), 5),
            }
            if ref is not None:
                d_out["delta_cap2_bps"] = round((float(m["cap2"].mean()) - float(ref["cap2"].mean())) * 1e4, 2)
                d_out["delta_peak_bps"] = round((float(m["peak"].mean()) - float(ref["peak"].mean())) * 1e4, 2)
                d_out["delta_auc_bps"] = round((float(m["auc"].mean()) - float(ref["auc"].mean())) * 1e4, 2)
            for qk, qm in q_masks.items():
                d_out[f"{qk}_cap2"] = round(float(m["cap2"][qm].mean()), 5)
                if ref is not None:
                    d_out[f"delta_{qk}_cap2_bps"] = round(
                        (float(m["cap2"][qm].mean()) - float(ref["cap2"][qm].mean())) * 1e4, 2
                    )
                    d_out[f"delta_{qk}_peak_bps"] = round(
                        (float(m["peak"][qm].mean()) - float(ref["peak"][qm].mean())) * 1e4, 2
                    )
            return d_out

        gm_s = _summ(gm_m, base_m)
        gmc_s = _summ(gmc_m, base_m)
        mean_wpc = float(oof_wpc.mean())
        max_wpc = float(oof_wpc.max())
        wpc_ok = mean_wpc <= 0.45

        def _gate_for(s_d: dict[str, Any]) -> dict[str, bool]:
            q1_ok = s_d["delta_Q1_cap2_bps"] >= -2.0
            q4_ok = s_d["delta_Q4_cap2_bps"] >= 30.0
            return {
                "pass_q1_reg_le_2bps": bool(q1_ok),
                "pass_q4_lift_ge_30bps": bool(q4_ok),
                "pass_within_proto_cos_le_045": bool(wpc_ok),
                "ALL_GATES_PASSED": bool(q1_ok and q4_ok and wpc_ok),
            }

        regime_out[rname] = {
            "baseline_eb_ridge": _summ(base_m),
            "ungated_mima": _summ(ug_m, base_m),
            "gated_mima": gm_s,
            "gated_mima_csls": gmc_s,
            "noise_mutant_mima": _summ(nm_m, base_m),
            "within_proto_cos_mean": round(mean_wpc, 4),
            "within_proto_cos_p95": round(float(np.percentile(oof_wpc, 95)), 4),
            "within_proto_cos_max": round(max_wpc, 4),
            "eta_by_quartile": {qk: round(float(oof_eta[qm].mean()), 4) for qk, qm in q_masks.items()},
            "fold_cfgs": fold_cfgs,
            # P0-7: Report per-variant gates strictly without test-set max selection!
            "gates": _gate_for(gm_s),
            "gates_csls": _gate_for(gmc_s),
        }

    elapsed = time.perf_counter() - t0
    return {
        "n_users": n_users,
        "n_tracks": n_tracks,
        "spectral_entropy_quartiles": [round(float(x), 4) for x in qs],
        "regimes": regime_out,
        "elapsed_s": round(elapsed, 2),
        "tracks_per_s": round(n_tracks / max(elapsed, 1e-6), 1),
        "rss_gib": round(_rss_gib(), 3),
    }


# ============================================================================
# Part 2: Exp 6b Signed MaxSim Skip Veto + lb_2852_skips on 556-Track Benchmark
# ============================================================================


def _load_personal_556_skip_benchmark_ro(data_root: Path) -> dict[str, Any]:
    """Read-only (`?mode=ro`) exact reconstruction of `docs/EVAL.md`'s 556-track explicit skip benchmark."""
    db_path = _resolve_main_path("data/library.db", data_root)
    emb_dir = _resolve_main_path("data/embeddings", data_root)
    store = load_store(emb_dir)
    key_set = set(store.keys)

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        tracks = {
            f"track:{r['id']}": dict(r)
            for r in con.execute("SELECT id, artist, album_artist, album, folder, title, norm_artist, norm_title FROM tracks ORDER BY id")
            if f"track:{r['id']}" in key_set
        }
        cands = {
            f"candidate:{r['id']}": dict(r)
            for r in con.execute("SELECT id, artist, title, norm_artist, norm_title, bucket FROM candidates ORDER BY id")
            if f"candidate:{r['id']}" in key_set
        }
        plays: dict[str, list[int]] = defaultdict(list)
        all_plays: list[tuple[int, str]] = []
        for r in con.execute("SELECT track_id, ts FROM play_matches ORDER BY ts"):
            k = f"track:{r['track_id']}"
            if k in tracks:
                ts = int(r["ts"])
                plays[k].append(ts)
                all_plays.append((ts, k))
        for r in con.execute("SELECT candidate_id, ts FROM history_plays ORDER BY ts"):
            k = f"candidate:{r['candidate_id']}"
            if k in cands:
                ts = int(r["ts"])
                plays[k].append(ts)
                all_plays.append((ts, k))
        ql_map: dict[str, dict[str, int]] = {}
        for r in con.execute(
            "SELECT track_id, play_count, skip_count, last_played, last_started FROM quodlibet_tracks WHERE track_id IS NOT NULL"
        ):
            k = f"track:{r['track_id']}"
            if k in tracks:
                ql_map[k] = {
                    "play_count": int(r["play_count"] or 0),
                    "skip_count": int(r["skip_count"] or 0),
                    "last_played": int(r["last_played"] or 0),
                    "last_started": int(r["last_started"] or 0),
                }

    local = [k for k in store.keys if k.startswith("track:") and k in tracks]
    prev = [k for k in store.keys if k.startswith("candidate:") and k in cands and cands[k]["bucket"] == "history"]
    art_of: dict[str, str] = {}
    alb_of: dict[str, str] = {}
    for k, r in tracks.items():
        art_of[k] = (r["norm_artist"] or r["artist"] or "").strip().lower()
        alb_of[k] = (r["folder"] or r["album"] or "").strip().lower()
    for k, r in cands.items():
        art_of[k] = (r["norm_artist"] or r["artist"] or "").strip().lower()
        alb_of[k] = ""

    local_ts = sorted(t for k in local for t in plays.get(k, []))
    cutoff = int(local_ts[int(len(local_ts) * 0.7)])
    end = max(t for t, _ in all_plays) + 1

    def _cnt(k: str, lo: int, hi: int) -> int:
        return sum(1 for t in plays.get(k, []) if lo <= t < hi)

    tr_counts = {k: _cnt(k, 0, cutoff) for k in local}
    te_counts = {k: _cnt(k, cutoff, end) for k in set(local) | set(prev)}

    # Pre-cutoff train items (matches eval.py / make_labels strictly!)
    train_keys = [k for k in local] + [k for k in prev if _cnt(k, 0, cutoff) > 0]
    pre_plays_by_k = {k: [t for t in plays.get(k, []) if t < cutoff] for k in train_keys}
    # ACT-R pre-cutoff activation (exact active-clock formula from matching.py)
    key_to_ti = {k: i for i, k in enumerate(train_keys)}
    pre_play_pairs = [(int(t), key_to_ti[k]) for t, k in all_plays if t < cutoff and k in key_to_ti]
    actr_map = compute_actr(pre_play_pairs, cutoff, decay=0.5, gap_cap_h=12.0)
    actr = np.full(len(train_keys), -np.inf, dtype=np.float64)
    for ti, val in actr_map.items():
        actr[ti] = float(val)

    # Pre-cutoff QL stats (only rows strictly < cutoff)
    ql_pre_plays: dict[str, int] = {}
    ql_pre_skips: dict[str, int] = {}
    for k in local:
        q = ql_map.get(k)
        if q:
            last_ev = max(q["last_played"], q["last_started"])
            if 0 < last_ev < cutoff:
                ql_pre_plays[k] = q["play_count"]
                ql_pre_skips[k] = q["skip_count"]

    # In-album hard negatives strictly from pre-cutoff plays
    played_albums = {(art_of[k], alb_of[k]) for k in local if tr_counts[k] > 0 and alb_of[k]}
    in_album_hn = [k for k in local if tr_counts[k] == 0 and (art_of[k], alb_of[k]) in played_albums]

    # Exact 556-track explicit skip veto pool (`eval.py:349-375`)
    veto_keys: list[str] = []
    veto_is_play: list[bool] = []
    art_has_play: set[str] = set()
    art_has_skip: set[str] = set()
    for k in local:
        if tr_counts.get(k, 0) > 0 or ql_pre_plays.get(k, 0) > 0 or ql_pre_skips.get(k, 0) > 0:
            continue
        q = ql_map.get(k)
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

    liked_arts = art_has_play & art_has_skip
    within_idx = [i for i, k in enumerate(veto_keys) if art_of[k] in liked_arts]

    # Assert strict zero overlap between pre-cutoff played/QL-train and veto_keys
    veto_set = set(veto_keys)
    pre_played_set = {k for k in train_keys if len(pre_plays_by_k[k]) > 0}
    assert len(veto_set & pre_played_set) == 0, "FAIL-CLOSED: veto_keys overlapped pre-cutoff plays!"

    return {
        "store": store,
        "cutoff": cutoff,
        "local": local,
        "train_keys": train_keys,
        "pre_plays_by_k": pre_plays_by_k,
        "actr": actr,
        "in_album_hn": in_album_hn,
        "veto_keys": veto_keys,
        "veto_is_play": np.array(veto_is_play, dtype=bool),
        "within_idx": np.array(within_idx, dtype=np.int64),
        "art_of": art_of,
    }


def _extract_shared_audio_feats_library(store: Any, keys: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(mulan_512, stem_active_4, dynamics_15_nomix)` for personal library keys."""
    rows = store.rows(keys)
    mulan = _l2_norm_np(store.mulan[rows].astype(np.float32).mean(axis=1))  # (N, 512)
    v2 = store.get_v2_arrays(keys, fields=("stem_active", "dynamics"))
    sa = np.asarray(v2["stem_active"], dtype=np.float32).mean(axis=1)  # (N, 4)
    dyn = np.asarray(v2["dynamics"], dtype=np.float32).mean(axis=1)  # (N, 16)
    keep_cols = [i for i in range(dyn.shape[1]) if i != MIX_DB_DYNAMICS_INDEX]
    dyn_nomix = np.nan_to_num(dyn[:, keep_cols], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return mulan, sa, dyn_nomix


def run_exp6b_signed_maxsim_skip_veto(data_root: Path, *, seed: int = 7) -> dict[str, Any]:
    t0 = time.perf_counter()
    skips_dir = _resolve_main_path("outputs/lb_2852_skips", data_root)
    emb141_dir = _resolve_main_path("outputs/step2_gradcache_cotrain_v2/embeddings", data_root)

    # 1. Fail-closed zero-leakage load & audit of outputs/lb_2852_skips against real ZeroLeakageBlocklist!
    lb_dir_cand = data_root / "outputs" / "lb_user_scale"
    ds = load_lb_2852_skips(
        skips_dir,
        data_dir=data_root / "data",
        lb_dir=(lb_dir_cand if lb_dir_cand.is_dir() else None),
        require_sealed_mpd=True,
        require_s2026_final_test=False,
        fail_on_leak=True,
        scrub=False,
        load_feedback=True,
    )
    assert ds.audit["violations_detected"] == 0 and ds.audit["zero_overlap_verified"]
    agg = aggregate_catalog_skip_stats(ds, prior_strength=5.0)

    # 2. Load exact 556-track personal explicit skip benchmark (read-only!)
    bench = _load_personal_556_skip_benchmark_ro(data_root)
    store = bench["store"]
    veto_keys: list[str] = bench["veto_keys"]
    veto_is_play: np.ndarray = bench["veto_is_play"]
    within_idx: np.ndarray = bench["within_idx"]
    train_keys: list[str] = bench["train_keys"]
    actr: np.ndarray = bench["actr"]
    pre_plays_by_k: dict[str, list[int]] = bench["pre_plays_by_k"]
    in_album_hn: list[str] = bench["in_album_hn"]
    veto_set = set(veto_keys)

    # 3. Baseline 1: exact frozen mean-cosine from eval.py
    played_idx = [i for i in range(len(train_keys)) if np.isfinite(actr[i])]
    played_keys = [train_keys[i] for i in played_idx]
    w_actr = np.exp(actr[played_idx]).astype(np.float32)
    w_actr = w_actr / (w_actr.sum() + 1e-12)

    all_tr_rows = store.rows(train_keys)
    tr_om_ref = store.omar[all_tr_rows].astype(np.float32).mean(axis=(1, 2))
    om_mu, om_sd = tr_om_ref.mean(axis=0, keepdims=True), tr_om_ref.std(axis=0, keepdims=True) + 1e-6

    def _froz(keys: list[str]) -> np.ndarray:
        r = store.rows(keys)
        om = (store.omar[r].astype(np.float32).mean(axis=(1, 2)) - om_mu) / om_sd
        mu = store.mulan[r].astype(np.float32).mean(axis=1)
        return _l2_norm_np(np.concatenate([_l2_norm_np(om), _l2_norm_np(mu)], axis=1))

    V_play = _froz(played_keys)
    V_veto = _froz(veto_keys)
    c_play = _l2_norm_np((V_play * w_actr[:, None]).sum(axis=0, keepdims=True))[0]
    sc_mean_cos = V_veto @ c_play

    # 4. Inductive Audio-Only Skip-Veto Prior trained strictly on outputs/lb_2852_skips (141k catalog, 0 overlap!)
    # Common audio space: MuLan(512) + stem_active(4) + dynamics_15 (mix_db masked!)
    ga_141 = np.load(emb141_dir / "global_acoustic.npy", mmap_mode="r")  # (141782, 1536): [mulan, clap2, mert]
    sa_141 = np.load(emb141_dir / "stem_active.npy", mmap_mode="r")  # (141782, 6, 4)
    dyn_141 = np.load(emb141_dir / "dynamics_16.npy", mmap_mode="r")  # (141782, 16)

    # Select labeled catalog tracks from lb_2852_skips:
    # - Positive skip-prone: >= 2 exact skips & skip_share > 0.25
    # - Low-skip contrast: >= 3 OAD/abandoned/feedback-love tracks with 0 exact skips (or feedback love > 0 & 0 skips)
    skip_cnt = agg["skip_exact_cnt"]
    neg_tot = agg["total_neg_events"]
    skip_ratio = skip_cnt / np.maximum(neg_tot, 1.0)
    high_skip_idx = np.where((skip_cnt >= 2.0) & (skip_ratio >= 0.20))[0]
    low_skip_idx = np.where((skip_cnt == 0.0) & (neg_tot >= 4.0))[0]
    if ds.feedback is not None and len(ds.feedback["track_idx"]):
        love_tids = np.unique(ds.feedback["track_idx"][ds.feedback["score"] > 0])
        love_clean = love_tids[skip_cnt[love_tids] == 0.0]
        low_skip_idx = np.unique(np.concatenate([low_skip_idx, love_clean]))

    # Balance & subsample cleanly for CPU efficiency
    rng = np.random.default_rng(seed)
    n_pos_lb = min(len(high_skip_idx), 4500)
    n_neg_lb = min(len(low_skip_idx), 4500)
    sel_hi = rng.choice(high_skip_idx, size=n_pos_lb, replace=False) if len(high_skip_idx) > n_pos_lb else high_skip_idx
    sel_lo = rng.choice(low_skip_idx, size=n_neg_lb, replace=False) if len(low_skip_idx) > n_neg_lb else low_skip_idx
    sel_all = np.concatenate([sel_hi, sel_lo])
    y_is_low_skip = np.concatenate([np.zeros(len(sel_hi), dtype=np.float32), np.ones(len(sel_lo), dtype=np.float32)])

    keep_dyn_cols = [i for i in range(16) if i != MIX_DB_DYNAMICS_INDEX]
    mulan_141_sel = _l2_norm_np(np.asarray(ga_141[sel_all, :512], dtype=np.float32))
    sa_141_sel = np.asarray(sa_141[sel_all], dtype=np.float32).mean(axis=1)
    dyn_141_sel = np.nan_to_num(np.asarray(dyn_141[sel_all][:, keep_dyn_cols], dtype=np.float32), nan=0.0)

    # Standardize shared auxiliary features strictly on lb_2852_skips train slice
    aux_141 = np.concatenate([sa_141_sel, dyn_141_sel], axis=1)
    aux_mu = aux_141.mean(axis=0, keepdims=True)
    aux_sd = np.maximum(aux_141.std(axis=0, keepdims=True), 1e-4)
    aux_141_z = np.clip((aux_141 - aux_mu) / aux_sd, -5.0, 5.0) * 0.15
    X_lb = _l2_norm_np(np.concatenate([mulan_141_sel, aux_141_z], axis=1))

    # Fit closed-form Ridge + Signed MaxSim negative prototypes on lb_2852_skips audio space
    # Also validate on a held-out 20% split of lb_2852_skips tracks!
    perm_lb = rng.permutation(len(sel_all))
    cut_lb = int(0.8 * len(sel_all))
    tr_lb, va_lb = perm_lb[:cut_lb], perm_lb[cut_lb:]
    G_lb = X_lb[tr_lb].T @ X_lb[tr_lb] + 25.0 * np.eye(X_lb.shape[1], dtype=np.float64)
    y_sign = 2.0 * y_is_low_skip[tr_lb] - 1.0
    w_lb_ridge = np.linalg.solve(G_lb, X_lb[tr_lb].T @ y_sign).astype(np.float32)
    lb_val_auc = float(roc_auc(X_lb[va_lb] @ w_lb_ridge, y_is_low_skip[va_lb] > 0.5))

    # Mine 6 Sinkhorn-balanced negative skip prototypes from high-skip lb_2852 tracks
    hi_emb_t = torch.from_numpy(X_lb[: len(sel_hi)])
    neg_protos_lb, wpc_lb_neg = extract_sinkhorn_prototypes(hi_emb_t, n_protos=6, n_em_steps=6, sinkhorn_iters=5)
    veto_head_lb = SignedMaxSimVetoHead(
        SignedMaxSimVetoConfig(dim=X_lb.shape[1], n_neg_protos=6, max_veto_penalty=2.5, init_beta=5.0, init_margin=0.25)
    ).eval()

    # Transfer inductively to the 556 personal library tracks strictly via shared audio features!
    mu_v556, sa_v556, dyn_v556 = _extract_shared_audio_feats_library(store, veto_keys)
    aux_v556_z = np.clip((np.concatenate([sa_v556, dyn_v556], axis=1) - aux_mu) / aux_sd, -5.0, 5.0) * 0.15
    X_v556_shared = _l2_norm_np(np.concatenate([mu_v556, aux_v556_z], axis=1))

    sc_lb_ridge_556 = (X_v556_shared @ w_lb_ridge).astype(np.float32)
    with torch.no_grad():
        v_lb_556, _ = veto_head_lb.compute_veto(
            neg_protos_lb.unsqueeze(0),
            torch.from_numpy(X_v556_shared).unsqueeze(1),  # (556, 1, D)
            has_neg=torch.tensor([True]),
            check_finite=True,
        )
    sc_lb_signed_veto_556 = (sc_lb_ridge_556 + 0.35 * v_lb_556[0].numpy()).astype(np.float32)

    # 5. Personal Chrono-Train Signed MaxSim Veto (strictly pre-cutoff < 2025-11-12, ZERO post-cutoff leakage!)
    # P0-7: NEVER inspect or exclude post-cutoff `veto_set` when forming pre-cutoff negatives!
    # Every pre-cutoff positive/negative is defined strictly from `< cutoff` timestamps only.
    pos_tr_keys = [k for k in train_keys if len(pre_plays_by_k[k]) >= 1]
    hn_tr_keys = list(in_album_hn)
    unplayed_local = [k for k in bench["local"] if len(pre_plays_by_k.get(k, [])) == 0]
    neg_tr_keys = list(dict.fromkeys(hn_tr_keys + unplayed_local))
    assert len(set(pos_tr_keys) & veto_set) == 0

    def _build_stem_temporal_tokens(keys: list[str]) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        r = store.rows(keys)
        om = store.omar[r].astype(np.float32)  # (N, 3, 3, 1024)
        mu = store.mulan[r].astype(np.float32)  # (N, 3, 512)
        v2 = store.get_v2_arrays(keys, fields=("omar_stems", "stem_active", "dynamics"))
        st = np.asarray(v2["omar_stems"], dtype=np.float32).mean(axis=(1, 3))  # (N, 4, 1024)
        sa = np.asarray(v2["stem_active"], dtype=np.float32).mean(axis=1)  # (N, 4)
        dyn = np.asarray(v2["dynamics"], dtype=np.float32).mean(axis=1)  # (N, 16)
        dyn_nm = np.nan_to_num(dyn[:, keep_dyn_cols], nan=0.0, posinf=0.0, neginf=0.0)
        mix_mean = om.mean(axis=(1, 2))
        mu_mean = mu.mean(axis=1)
        intro_om = om[:, 0].mean(axis=1)
        stem_flat = (st * sa[:, :, None]).reshape(len(keys), -1)
        return (
            np.concatenate([_l2_norm_np(mix_mean), _l2_norm_np(mu_mean), _l2_norm_np(intro_om), 0.5 * _l2_norm_np(stem_flat)], axis=1),
            st,
            sa,
        ), dyn_nm

    (X_pos_raw, st_pos, sa_pos), dyn_pos = _build_stem_temporal_tokens(pos_tr_keys)
    (X_neg_raw, st_neg, sa_neg), dyn_neg = _build_stem_temporal_tokens(neg_tr_keys)
    (X_v556_raw, st_v556, sa_v556_2), dyn_v556_2 = _build_stem_temporal_tokens(veto_keys)

    all_tr_keys_concat = pos_tr_keys + neg_tr_keys
    X_raw_all = np.concatenate([X_pos_raw, X_neg_raw], axis=0)
    st_all = np.concatenate([st_pos, st_neg], axis=0)
    sa_all = np.concatenate([sa_pos, sa_neg], axis=0)
    dyn_all = np.concatenate([dyn_pos, dyn_neg], axis=0)

    w_p = np.array([math.log1p(len(pre_plays_by_k[k])) for k in pos_tr_keys], dtype=np.float32)
    hn_set = set(hn_tr_keys)
    w_n = np.array([2.0 if k in hn_set else 0.5 for k in neg_tr_keys], dtype=np.float32)
    w_p = w_p / (w_p.mean() + 1e-8)
    w_n = w_n / (w_n.mean() + 1e-8)
    y_all_tr = np.concatenate([np.ones(len(pos_tr_keys), dtype=np.float32), -np.ones(len(neg_tr_keys), dtype=np.float32)])
    sw_all = np.concatenate([w_p, w_n])

    # P0-7: Artist-disjoint 80/20 split BEFORE fitting ANY scaler, SVD, Ridge, or negative prototypes!
    art_of = bench["art_of"]
    tr_arts_all = np.array([art_of.get(k, "") for k in all_tr_keys_concat], dtype=object)
    uniq_arts = sorted(set(tr_arts_all.tolist()))
    perm_arts = rng.permutation(len(uniq_arts))
    val_art_set = {uniq_arts[i] for i in perm_arts[int(0.8 * len(uniq_arts)) :]}
    is_pva = np.array([a in val_art_set for a in tr_arts_all], dtype=bool)
    i_ptr = np.where(~is_pva)[0]
    i_pva = np.where(is_pva)[0]

    # Fit scalers, SVD, Ridge, and stem projection STRICTLY on i_ptr (zero i_pva leakage!)
    d_mu = dyn_all[i_ptr].mean(axis=0, keepdims=True)
    d_sd = np.maximum(dyn_all[i_ptr].std(axis=0, keepdims=True), 1e-4)

    def _pack_full(xr: np.ndarray, sa_m: np.ndarray, dn: np.ndarray) -> np.ndarray:
        dz = np.clip((dn - d_mu) / d_sd, -5.0, 5.0) * 0.12
        return _l2_norm_np(np.concatenate([xr, sa_m * 0.25, dz], axis=1))

    X_ptr_f = _pack_full(X_raw_all[i_ptr], sa_all[i_ptr], dyn_all[i_ptr])
    X_pva_f = _pack_full(X_raw_all[i_pva], sa_all[i_pva], dyn_all[i_pva])
    X_te_f = _pack_full(X_v556_raw, sa_v556_2, dyn_v556_2)

    _, S_s, Vt_s = np.linalg.svd(X_ptr_f, full_matrices=False)
    k_svd = min(256, len(S_s))
    proj = Vt_s[:k_svd].T.astype(np.float32)
    Z_ptr = X_ptr_f @ proj
    Z_pva = X_pva_f @ proj
    Z_te = X_te_f @ proj
    A_pr = (Z_ptr * sw_all[i_ptr, None]).T @ Z_ptr + 40.0 * np.eye(k_svd, dtype=np.float64)
    b_pr = (Z_ptr * (sw_all[i_ptr] * y_all_tr[i_ptr])[:, None]).sum(axis=0)
    w_pr = np.linalg.solve(A_pr, b_pr).astype(np.float32)
    sc_personal_ridge = (Z_te @ w_pr).astype(np.float32)

    st_ptr_flat = st_all[i_ptr].reshape(-1, 1024)
    _, _, Vt_st = np.linalg.svd(st_ptr_flat[::4], full_matrices=False)
    P_st = Vt_st[:128].T.astype(np.float32)

    def _make_veto_tokens(z_glob: np.ndarray, st_arr: np.ndarray, sa_arr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        g_tok = _l2_norm_np(z_glob[:, :128])[:, None, :]
        s_tok = _l2_norm_np(st_arr @ P_st)
        toks = np.concatenate([g_tok, s_tok], axis=1).astype(np.float32)
        gates = np.concatenate([np.ones((len(z_glob), 1), dtype=np.float32), np.clip(sa_arr, 0.0, 1.0)], axis=1)
        return torch.from_numpy(toks), torch.from_numpy(gates)

    tok_ptr, gate_ptr = _make_veto_tokens(Z_ptr, st_all[i_ptr], sa_all[i_ptr])
    tok_pva, gate_pva = _make_veto_tokens(Z_pva, st_all[i_pva], sa_all[i_pva])
    tok_te, gate_te = _make_veto_tokens(Z_te, st_v556, sa_v556_2)
    base_ptr_s = torch.from_numpy((Z_ptr @ w_pr).astype(np.float32))
    base_pva_s = torch.from_numpy((Z_pva @ w_pr).astype(np.float32))
    y_ptr_t = torch.from_numpy((y_all_tr[i_ptr] > 0).astype(np.float32))
    y_pva_t = torch.from_numpy((y_all_tr[i_pva] > 0).astype(np.float32))

    torch.manual_seed(seed)
    hn_idx_in_ptr = np.where(y_all_tr[i_ptr] < 0)[0]
    neg_p_init, wpc_pers_neg = extract_sinkhorn_prototypes(
        tok_ptr[hn_idx_in_ptr, 0, :], n_protos=6, n_em_steps=6, sinkhorn_iters=5
    )
    neg_protos_p = torch.nn.Parameter(neg_p_init.unsqueeze(0).clone())  # (1, 6, 128)
    veto_head_p = SignedMaxSimVetoHead(
        SignedMaxSimVetoConfig(dim=128, n_neg_protos=6, max_veto_penalty=2.5, init_beta=4.0, init_margin=0.25)
    )
    opt_v = torch.optim.AdamW([{"params": veto_head_p.parameters(), "lr": 2e-2}, {"params": [neg_protos_p], "lr": 1e-2}], weight_decay=1e-3)

    best_va_auc_p = -1.0
    best_v_state = None
    for ep in range(45):
        veto_head_p.train()
        opt_v.zero_grad()
        out_tr = veto_head_p(
            base_ptr_s.unsqueeze(0),
            neg_protos_p,
            tok_ptr,
            token_gate=gate_ptr,
            has_neg=torch.tensor([True]),
        )
        loss_v = F.binary_cross_entropy_with_logits(out_tr["scores"][0], y_ptr_t)
        loss_v.backward()
        opt_v.step()
        if (ep + 1) % 5 == 0:
            veto_head_p.eval()
            with torch.no_grad():
                out_va = veto_head_p(
                    base_pva_s.unsqueeze(0),
                    neg_protos_p,
                    tok_pva,
                    token_gate=gate_pva,
                    has_neg=torch.tensor([True]),
                )
                va_auc = roc_auc(out_va["scores"][0].numpy(), y_pva_t.numpy() > 0.5)
            if va_auc > best_va_auc_p:
                best_va_auc_p = va_auc
                best_v_state = (
                    {k: v.detach().clone() for k, v in veto_head_p.state_dict().items()},
                    neg_protos_p.detach().clone(),
                )

    assert best_v_state is not None
    veto_head_p.load_state_dict(best_v_state[0])
    neg_protos_p.data.copy_(best_v_state[1])
    veto_head_p.eval()
    with torch.no_grad():
        out_te_p = veto_head_p(
            torch.from_numpy(sc_personal_ridge).unsqueeze(0),
            neg_protos_p,
            tok_te,
            token_gate=gate_te,
            has_neg=torch.tensor([True]),
            check_finite=True,
        )
    sc_personal_signed = out_te_p["scores"][0].numpy().astype(np.float32)

    # Combine personal Signed MaxSim + inductive lb_2852_skips prior (weight tuned strictly on artist-disjoint i_pva!)
    mu_tr_sh, sa_tr_sh, dyn_tr_sh = _extract_shared_audio_feats_library(store, [all_tr_keys_concat[i] for i in i_pva])
    aux_tr_sh_z = np.clip((np.concatenate([sa_tr_sh, dyn_tr_sh], axis=1) - aux_mu) / aux_sd, -5.0, 5.0) * 0.15
    X_pva_sh = _l2_norm_np(np.concatenate([mu_tr_sh, aux_tr_sh_z], axis=1))
    with torch.no_grad():
        v_lb_pva, _ = veto_head_lb.compute_veto(
            neg_protos_lb.unsqueeze(0), torch.from_numpy(X_pva_sh).unsqueeze(1), has_neg=torch.tensor([True])
        )
        out_pva_fin = veto_head_p(
            base_pva_s.unsqueeze(0),
            neg_protos_p,
            tok_pva,
            token_gate=gate_pva,
            has_neg=torch.tensor([True]),
        )
    sc_lb_pva = (X_pva_sh @ w_lb_ridge + 0.35 * v_lb_pva[0].numpy()).astype(np.float32)
    sc_pers_pva = out_pva_fin["scores"][0].numpy().astype(np.float32)

    def _z1(v: np.ndarray) -> np.ndarray:
        return ((v - v.mean()) / (v.std() + 1e-6)).astype(np.float32)

    best_alpha_lb, best_comb_va = 0.0, -1.0
    for a_lb in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
        va_c = roc_auc((1.0 - a_lb) * _z1(sc_pers_pva) + a_lb * _z1(sc_lb_pva), y_pva_t.numpy() > 0.5)
        if va_c > best_comb_va:
            best_comb_va, best_alpha_lb = va_c, a_lb

    sc_combined_556 = ((1.0 - best_alpha_lb) * _z1(sc_personal_signed) + best_alpha_lb * _z1(sc_lb_signed_veto_556)).astype(np.float32)
    sc_noise_556 = rng.standard_normal(len(veto_keys)).astype(np.float32)

    # 6. Direct Multi-User Artist-Disjoint Play-vs-Skip probe inside verified-clean `outputs/lb_2852_skips`
    # P0-7: Enforce TRUE artist disjointness (using catalog_meta art_norm) AND use strictly the SAME user's
    # own non-rapid-skip listens (feedback love or user's own OAD/abandoned listens with 0 skips) vs future exact skips!
    art_norm_col = ds.catalog_meta_fields.index("art_norm") if "art_norm" in ds.catalog_meta_fields else -1

    def _art_of_tid(ti: int) -> str:
        vals = ds.catalog_meta.get(ti)
        if vals is not None and art_norm_col >= 0:
            return str(vals[art_norm_col]).strip().lower()
        return f"unknown_{ti}"

    u_skip_events: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for row in ds.skips_exact:
        u_skip_events[int(row["uid"])].append((int(row["ts"]), int(row["track_idx"])))
    u_nonskip_tracks: dict[int, list[int]] = defaultdict(list)
    for row in ds.oad_all:
        u_nonskip_tracks[int(row["uid"])].append(int(row["track_idx"]))
    uname_to_uid = {u.strip().lower(): uid for uid, u in ds.uid_to_username.items()}
    if ds.feedback is not None:
        for un_raw, tid_v, sc_v in zip(ds.feedback["users"].tolist(), ds.feedback["track_idx"].tolist(), ds.feedback["score"].tolist()):
            uid_m = uname_to_uid.get(str(un_raw).strip().lower())
            if uid_m is not None and int(sc_v) > 0:
                u_nonskip_tracks[uid_m].append(int(tid_v))

    eligible_uids = [u for u, evs in u_skip_events.items() if len({t for _, t in evs}) >= 6 and len(u_nonskip_tracks.get(u, [])) >= 4]
    rng_u = np.random.default_rng(seed + 555)
    if len(eligible_uids) > 400:
        eligible_uids = rng_u.choice(eligible_uids, size=400, replace=False).tolist()

    need_tids_set: set[int] = set()
    user_splits_lb: list[tuple[int, list[int], list[int], list[int]]] = []
    for uid_v in eligible_uids:
        evs = sorted(u_skip_events[uid_v], key=lambda x: x[0])
        uniq_ord: list[int] = []
        seen_t: set[int] = set()
        for _ts, ti in evs:
            if ti not in seen_t:
                seen_t.add(ti)
                uniq_ord.append(ti)
        if len(uniq_ord) < 6:
            continue
        cut_u = max(3, int(0.65 * len(uniq_ord)))
        past_skips = uniq_ord[:cut_u]
        past_arts = {_art_of_tid(t) for t in past_skips}
        # Strict artist disjointness between past_skips and eval targets (both future skips & same-user non-skips!)
        fut_skips = [t for t in uniq_ord[cut_u:] if _art_of_tid(t) not in past_arts]
        pos_eval = list(
            dict.fromkeys(
                t for t in u_nonskip_tracks.get(uid_v, [])
                if (t not in seen_t) and (_art_of_tid(t) not in past_arts)
            )
        )
        if len(fut_skips) < 2 or len(pos_eval) < 2:
            continue
        if len(pos_eval) > max(len(fut_skips) * 3, 12):
            pos_eval = pos_eval[: max(len(fut_skips) * 3, 12)]
        user_splits_lb.append((uid_v, past_skips, fut_skips, pos_eval))
        need_tids_set.update(past_skips)
        need_tids_set.update(fut_skips)
        need_tids_set.update(pos_eval)

    need_tids_arr = np.array(sorted(need_tids_set), dtype=np.int64)
    tid2loc = {int(t): i for i, t in enumerate(need_tids_arr)}
    ga_sub = _l2_norm_np(np.asarray(ga_141[need_tids_arr], dtype=np.float32)) if len(need_tids_arr) else np.zeros((0, 1536), dtype=np.float32)
    ga_sub_t = torch.from_numpy(ga_sub)
    veto_u_head = SignedMaxSimVetoHead(
        SignedMaxSimVetoConfig(dim=1536, n_neg_protos=4, max_veto_penalty=3.0, init_beta=5.0, init_margin=0.20)
    ).eval()

    per_u_aucs_mean: list[float] = []
    per_u_aucs_signed: list[float] = []
    per_u_aucs_noise: list[float] = []
    u_neg_wpcs: list[float] = []
    for _uid, p_sk, f_sk, pos_ev in user_splits_lb:
        p_idx = [tid2loc[t] for t in p_sk]
        eval_tids = pos_ev + f_sk
        e_idx = [tid2loc[t] for t in eval_tids]
        y_is_p = np.array([True] * len(pos_ev) + [False] * len(f_sk), dtype=bool)
        if not (y_is_p.any() and (~y_is_p).any()):
            continue
        past_v = ga_sub_t[p_idx]
        eval_v = ga_sub_t[e_idx]
        cent_sk = F.normalize(past_v.mean(dim=0, keepdim=True), dim=-1)
        sc_cent = -(eval_v @ cent_sk.T).squeeze(-1).numpy()
        per_u_aucs_mean.append(roc_auc(sc_cent, y_is_p))
        k_neg_u = min(4, len(p_idx))
        neg_p_u, wpc_u = extract_sinkhorn_prototypes(past_v, n_protos=k_neg_u, n_em_steps=5, sinkhorn_iters=5)
        if k_neg_u > 1:
            u_neg_wpcs.append(float(wpc_u.item()))
        with torch.no_grad():
            v_u, _ = veto_u_head.compute_veto(
                neg_p_u.unsqueeze(0), eval_v.unsqueeze(1), has_neg=torch.tensor([True])
            )
        per_u_aucs_signed.append(roc_auc(v_u[0].numpy(), y_is_p))
        per_u_aucs_noise.append(roc_auc(rng_u.standard_normal(len(y_is_p)), y_is_p))

    lb_track_auc_summary = {
        "n_high_skip_tracks": int(len(sel_hi)),
        "n_low_skip_tracks": int(len(sel_lo)),
        "heldout_20pct_track_roc_auc": round(lb_val_auc, 5),
        "lb_neg_protos_within_cos": round(float(wpc_lb_neg.item()), 4),
        "multi_user_artist_disjoint_lb_skips": {
            "n_users": len(per_u_aucs_signed),
            "single_centroid_skip_auc": round(float(np.mean(per_u_aucs_mean)), 5) if per_u_aucs_mean else None,
            "signed_maxsim_4proto_auc": round(float(np.mean(per_u_aucs_signed)), 5) if per_u_aucs_signed else None,
            "noise_mutant_auc": round(float(np.mean(per_u_aucs_noise)), 5) if per_u_aucs_noise else None,
            "neg_proto_within_cos_mean": round(float(np.mean(u_neg_wpcs)), 4) if u_neg_wpcs else None,
        },
    }

    def _eval_556(scores: np.ndarray) -> dict[str, Any]:
        m_all = veto_metrics(scores, veto_is_play, k=20, seed=seed)
        m_lik = veto_metrics(scores[within_idx], veto_is_play[within_idx], k=20, seed=seed)
        return {
            "all_pers01_clean": {
                "roc_auc": round(float(m_all["auc"]), 5),
                "pr_auc": round(float(m_all["pr_auc"]), 5),
                "skip_supp@20": round(float(m_all["skip_supp@20"]), 4),
                "n": int(m_all["n"]),
                "n_play": int(m_all["n_play"]),
                "n_skip": int(m_all["n_skip"]),
            },
            "within_liked": {
                "roc_auc": round(float(m_lik["auc"]), 5),
                "pr_auc": round(float(m_lik["pr_auc"]), 5),
                "skip_supp@20": round(float(m_lik["skip_supp@20"]), 4),
                "n": int(m_lik["n"]),
                "n_play": int(m_lik["n_play"]),
                "n_skip": int(m_lik["n_skip"]),
            },
        }

    evals = {
        "mean_cosine_baseline": _eval_556(sc_mean_cos),
        "lb_2852_inductive_ridge_only": _eval_556(sc_lb_ridge_556),
        "lb_2852_inductive_signed_veto": _eval_556(sc_lb_signed_veto_556),
        "personal_chrono_ridge_only": _eval_556(sc_personal_ridge),
        "personal_chrono_signed_maxsim": _eval_556(sc_personal_signed),
        "personal_plus_lb2852_val_tuned": _eval_556(sc_combined_556),
        "noise_mutant": _eval_556(sc_noise_556),
    }

    # P0-7: Gate evaluated strictly on val-selected primary candidate (NEVER test-set max!)
    primary_key = "personal_plus_lb2852_val_tuned"
    prim_auc = evals[primary_key]["all_pers01_clean"]["roc_auc"]
    prim_supp = evals[primary_key]["all_pers01_clean"]["skip_supp@20"]
    gate_auc = prim_auc >= 0.690
    gate_supp = prim_supp >= 0.900

    elapsed = time.perf_counter() - t0
    return {
        "lb_2852_skips_audit": ds.audit,
        "lb_2852_catalog_probe": lb_track_auc_summary,
        "personal_neg_protos_within_cos": round(float(wpc_pers_neg.item()), 4),
        "val_tuned_lb_alpha": best_alpha_lb,
        "docs_eval_baseline_ref": {"method": "p5-maxsim-v2", "roc_auc": 0.639, "pr_auc": 0.593, "skip_supp@20": 0.850},
        "metrics_pers01_clean": evals,
        "primary_val_selected_candidate": primary_key,
        "gates": {
            "primary_roc_auc": prim_auc,
            "delta_vs_0639_bps": round((prim_auc - 0.639) * 1e4, 1),
            "primary_skip_supp@20": prim_supp,
            "pass_roc_auc_ge_0690": bool(gate_auc),
            "pass_skip_supp_ge_090": bool(gate_supp),
            "ALL_GATES_PASSED": bool(gate_auc and gate_supp),
        },
        "elapsed_s": round(elapsed, 2),
        "rss_gib": round(_rss_gib(), 3),
    }


def main() -> int:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=MAIN_REPO)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_only": True,
        "final_test_touched": False,
    }
    print("[exp6a] running $0 CU CPU Gated-MIMA probe on bench_p6 (Q1..Q4, 5-fold CV)...", flush=True)
    out["exp6a_gated_mima"] = run_exp6a_gated_mima_bench_p6(args.data_root, seed=args.seed)
    print("[exp6a] done:", json.dumps(out["exp6a_gated_mima"], indent=2), flush=True)

    print("[exp6b] running $0 CU CPU Signed MaxSim Skip Veto + lb_2852_skips probe on 556-track benchmark...", flush=True)
    out["exp6b_signed_veto"] = run_exp6b_signed_maxsim_skip_veto(args.data_root, seed=args.seed)
    print("[exp6b] done:", json.dumps(out["exp6b_signed_veto"], indent=2), flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
