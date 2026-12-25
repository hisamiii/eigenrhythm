"""Artist-cap-aware (`cap=2`) slate reranker and eviction-recovery diagnostics.

Directly addresses `docs/V4_FRONTIER_RESEARCH.md` Section 0 #6 / Experiment #8 and
`docs/FAILURE_MODES_DEEP_AUDIT.md` FM-4 & FM-9:
  1. Greedy hard `cap=2` blindly hands both artist slots to near-duplicate remasters or
     correlated-error artist clusters (0 penalty on track 2, infinite cliff on track 3),
     evicting `1,138` hits (`629` sticky) across `31.7%` of users.
  2. Within-artist pair refinement resolves multi-track artist collisions (`m > cap`) by
     combining base relevance, within-artist pure-audio superiority (`within_art_audio_delta`),
     acoustic complementarity (`cos < hard_dup_cos_thresh`), and normalized-title dedup
     (`eigenrhythm.textnorm`), so distinct high-affinity tracks beat remaster/clone pairs.
  3. Cross-artist `Soft-Cap2` diminishing returns (`-soft_artist_decay * art_count`) +
     epistemic risk aversion (`-uncertainty_beta * post_sigma`) + hard `max_per_artist=2`
     prevents correlated false-positive artist clusters from double-evicting true hits
     of other artists.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
from eigenrhythm.textnorm import is_spam_or_digest_title, norm_title, primary_artist_key


@dataclass(frozen=True)
class CapAwareRerankConfig:
    """Hyperparameters for artist-cap-aware (`cap=2`) slate reranking."""

    top_k: int = 20
    max_per_artist: int = 2
    soft_artist_decay: float = 0.35
    within_art_audio_boost: float = 0.25
    within_art_diversity_weight: float = 0.30
    hard_dup_cos_thresh: float = 0.94
    uncertainty_beta: float = 0.0
    cross_art_redundancy_weight: float = 0.0
    cross_art_redundancy_thresh: float = 0.85
    normalize_scores: bool = True
    filter_spam_titles: bool = True


def _zscore_valid(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros(len(x), dtype=np.float64)
    if not np.any(valid):
        return out
    v = x[valid].astype(np.float64)
    sd = float(v.std())
    if not math.isfinite(sd) or sd <= 1e-8:
        out[valid] = 0.0
    else:
        out[valid] = (v - float(v.mean())) / (sd + 1e-6)
    return out


def _unit_rows(emb: np.ndarray) -> np.ndarray:
    e = np.asarray(emb, dtype=np.float64)
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    return e / np.maximum(norms, 1e-8)


def rerank_cap_aware_single(
    scores: np.ndarray,
    cand_arts: np.ndarray,
    *,
    pure_audio_scores: np.ndarray | None = None,
    cand_emb: np.ndarray | None = None,
    post_sigma: np.ndarray | None = None,
    artists_str: Sequence[str] | None = None,
    titles_str: Sequence[str] | None = None,
    cfg: CapAwareRerankConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select an artist-cap-aware Top-K slate over one user's `(M,)` candidate pool.

    Returns `(selected_positions (<= top_k,) int64, effective_scores (M,) float32)`.
    Guarantees:
      - Fail-closed on non-finite `scores`, `pure_audio_scores`, `cand_emb`, or `post_sigma`.
      - Strictly satisfies `count[artist] <= cfg.max_per_artist` for every non-negative artist ID.
      - Never selects invalid padding entries (`cand_arts < 0`).
    """
    rcfg = cfg or CapAwareRerankConfig()
    sc = np.asarray(scores, dtype=np.float64)
    arts = np.asarray(cand_arts, dtype=np.int64)
    if sc.ndim != 1 or arts.ndim != 1 or len(sc) != len(arts):
        raise ValueError(f"FAIL-CLOSED: scores ({sc.shape}) and cand_arts ({arts.shape}) must be matching 1D arrays")
    if not np.all(np.isfinite(sc)):
        raise ValueError("FAIL-CLOSED: non-finite values in scores")
    if rcfg.max_per_artist < 1:
        raise ValueError(f"FAIL-CLOSED: max_per_artist must be >= 1, got {rcfg.max_per_artist}")
    if rcfg.top_k <= 0 or len(sc) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(len(sc), dtype=np.float32)

    M = len(sc)
    valid = arts >= 0
    if rcfg.filter_spam_titles and titles_str is not None:
        for i in range(min(M, len(titles_str))):
            if valid[i] and is_spam_or_digest_title(str(titles_str[i])):
                valid[i] = False

    if not np.any(valid):
        return np.zeros(0, dtype=np.int64), np.full(M, -1e4, dtype=np.float32)

    u_base = _zscore_valid(sc, valid) if rcfg.normalize_scores else np.where(valid, sc, -1e9)

    if post_sigma is not None:
        sig = np.asarray(post_sigma, dtype=np.float64)
        if sig.shape != (M,) or not np.all(np.isfinite(sig)):
            raise ValueError("FAIL-CLOSED: invalid or non-finite post_sigma")
        if rcfg.uncertainty_beta != 0.0:
            sig_z = _zscore_valid(sig, valid) if rcfg.normalize_scores else sig
            u_base = u_base - float(rcfg.uncertainty_beta) * sig_z

    # Depth-free within-artist pure-audio superiority delta (0.0 for singleton artists!)
    within_aud_delta = np.zeros(M, dtype=np.float64)
    if pure_audio_scores is not None:
        pa = np.asarray(pure_audio_scores, dtype=np.float64)
        if pa.shape != (M,) or not np.all(np.isfinite(pa)):
            raise ValueError("FAIL-CLOSED: invalid or non-finite pure_audio_scores")
        pa_z = _zscore_valid(pa, valid)
        v_idx = np.flatnonzero(valid)
        v_arts = arts[v_idx]
        uniq_a, inv_a, cnt_a = np.unique(v_arts, return_inverse=True, return_counts=True)
        sum_pa = np.bincount(inv_a, weights=pa_z[v_idx], minlength=len(uniq_a))
        mean_pa = (sum_pa / np.maximum(cnt_a, 1))[inv_a]
        within_aud_delta[v_idx] = pa_z[v_idx] - mean_pa

    E_unit: np.ndarray | None = None
    if cand_emb is not None:
        ce = np.asarray(cand_emb, dtype=np.float64)
        if ce.ndim != 2 or ce.shape[0] != M or not np.all(np.isfinite(ce)):
            raise ValueError(f"FAIL-CLOSED: invalid or non-finite cand_emb of shape {ce.shape}")
        E_unit = _unit_rows(ce)

    title_keys: list[tuple[str, str] | None] | None = None
    if titles_str is not None:
        title_keys = []
        for i in range(M):
            if i < len(titles_str):
                nt = norm_title(str(titles_str[i]))
                ak = primary_artist_key(str(artists_str[i])) if (artists_str is not None and i < len(artists_str)) else str(int(arts[i]))
                title_keys.append((ak, nt) if nt else None)
            else:
                title_keys.append(None)

    # Phase A: Within-artist cap-feasible subset refinement.
    # For each artist with > 1 candidate, select up to `cap` non-duplicate, complementary tracks
    # combining base score + within-artist pure-audio superiority + acoustic diversity.
    cap = int(rcfg.max_per_artist)
    by_artist: dict[int, list[int]] = {}
    for pos in np.flatnonzero(valid).tolist():
        by_artist.setdefault(int(arts[pos]), []).append(pos)

    eligible: list[int] = []
    u_refined = u_base.copy()
    within_slot_rank = np.zeros(M, dtype=np.int32)

    for _aid, positions in by_artist.items():
        if len(positions) == 1:
            p0 = positions[0]
            eligible.append(p0)
            within_slot_rank[p0] = 0
            continue

        # Multi-track artist collision: score track 1 with within-artist audio boost
        p_arr = np.asarray(positions, dtype=np.int64)
        s_local = u_base[p_arr] + float(rcfg.within_art_audio_boost) * within_aud_delta[p_arr]
        ord1 = np.lexsort((p_arr, -s_local))
        best1 = int(p_arr[ord1[0]])
        picked_a = [best1]
        u_refined[best1] = float(s_local[ord1[0]])
        within_slot_rank[best1] = 0
        used_tkeys = {title_keys[best1]} if (title_keys is not None and title_keys[best1] is not None) else set()

        remaining = [int(p_arr[idx]) for idx in ord1[1:].tolist()]
        for slot in range(1, cap):
            best_p = -1
            best_val = -1e18
            for p in remaining:
                if title_keys is not None and title_keys[p] is not None and title_keys[p] in used_tkeys:
                    continue
                max_cos = 0.0
                if E_unit is not None:
                    sims = E_unit[picked_a] @ E_unit[p]
                    max_cos = float(np.max(sims))
                    if max_cos >= float(rcfg.hard_dup_cos_thresh):
                        continue
                val = (
                    u_base[p]
                    + float(rcfg.within_art_audio_boost) * within_aud_delta[p]
                    - float(rcfg.within_art_diversity_weight) * max(0.0, max_cos)
                )
                if val > best_val or (val == best_val and (best_p < 0 or p < best_p)):
                    best_val = val
                    best_p = p
            if best_p < 0:
                break
            picked_a.append(best_p)
            u_refined[best_p] = best_val
            within_slot_rank[best_p] = slot
            if title_keys is not None and title_keys[best_p] is not None:
                used_tkeys.add(title_keys[best_p])
            remaining.remove(best_p)

        eligible.extend(picked_a)

    # Phase B: Vectorized cross-artist Soft-Cap2 marginal-gain slate selection
    elig_arr = np.asarray(sorted(eligible), dtype=np.int64)
    n_elig = len(elig_arr)
    k_tgt = min(int(rcfg.top_k), n_elig)
    chosen: list[int] = []
    if k_tgt > 0:
        elig_arts = arts[elig_arr]
        elig_u = u_refined[elig_arr].copy()
        used_mask = np.zeros(n_elig, dtype=bool)
        art_cnt_arr = np.zeros(n_elig, dtype=np.int32)
        max_sim_to_slate = np.zeros(n_elig, dtype=np.float64)
        E_elig = E_unit[elig_arr] if (E_unit is not None and rcfg.cross_art_redundancy_weight > 0.0) else None
        decay_f = float(rcfg.soft_artist_decay)
        red_w = float(rcfg.cross_art_redundancy_weight)
        red_th = float(rcfg.cross_art_redundancy_thresh)

        for _step in range(k_tgt):
            gain = elig_u - decay_f * art_cnt_arr.astype(np.float64)
            if E_elig is not None and chosen:
                gain = gain - red_w * np.maximum(0.0, max_sim_to_slate - red_th)
            infeasible = used_mask | (art_cnt_arr >= cap)
            if bool(np.all(infeasible)):
                break
            gain = np.where(infeasible, -1e18, gain)
            # `argmax` picks the first index on exact ties; since `elig_arr` is ascending, ties break by smallest index!
            best_j = int(np.argmax(gain))
            if gain[best_j] <= -1e17:
                break
            p_sel = int(elig_arr[best_j])
            used_mask[best_j] = True
            chosen.append(p_sel)
            a_sel = int(elig_arts[best_j])
            if a_sel >= 0:
                art_cnt_arr[elig_arts == a_sel] += 1
            if E_elig is not None:
                sims_all = E_elig @ E_elig[best_j]
                max_sim_to_slate = np.maximum(max_sim_to_slate, sims_all)

    # Encode final reranked ordering as monotonically descending scores for plug-in evaluators
    eff_scores = np.where(valid, u_refined - 10.0, -1e4).astype(np.float32)
    for rank, p_sel in enumerate(chosen):
        eff_scores[p_sel] = np.float32(100.0 - float(rank))

    return np.asarray(chosen, dtype=np.int64), eff_scores


def rerank_cap_aware_batch(
    scores: np.ndarray,
    cand_arts: np.ndarray,
    *,
    pure_audio_scores: np.ndarray | None = None,
    cand_emb: np.ndarray | None = None,
    post_sigma: np.ndarray | None = None,
    cfg: CapAwareRerankConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run cap-aware reranking over a batch `(U, K)` of candidate pools.

    Returns `(selected_pos (U, top_k) int64 padded with -1, eff_scores (U, K) float32)`.
    """
    rcfg = cfg or CapAwareRerankConfig()
    sc = np.asarray(scores, dtype=np.float32)
    arts = np.asarray(cand_arts, dtype=np.int64)
    if sc.ndim != 2 or arts.shape != sc.shape:
        raise ValueError(f"FAIL-CLOSED: expected matching 2D (U, K) arrays, got {sc.shape} / {arts.shape}")
    U, K = sc.shape
    sel_out = np.full((U, int(rcfg.top_k)), -1, dtype=np.int64)
    eff_out = np.full((U, K), -1e4, dtype=np.float32)

    for u in range(U):
        pa_u = pure_audio_scores[u] if pure_audio_scores is not None else None
        emb_u = cand_emb[u] if cand_emb is not None else None
        sig_u = post_sigma[u] if post_sigma is not None else None
        sel_u, eff_u = rerank_cap_aware_single(
            sc[u],
            arts[u],
            pure_audio_scores=pa_u,
            cand_emb=emb_u,
            post_sigma=sig_u,
            cfg=rcfg,
        )
        sel_out[u, : len(sel_u)] = sel_u
        eff_out[u] = eff_u
    return sel_out, eff_out


def compute_cap_aware_metrics(
    selected_pos: np.ndarray,
    y_true: np.ndarray,
    cand_arts: np.ndarray,
    *,
    top_k: int = 20,
    max_per_artist: int = 2,
) -> dict[str, float]:
    """Compute raw `ndcg@k`, cap-feasible `ndcg@k`, `hit@k`, `unique_artists@k`, and cap violations."""
    sel = np.asarray(selected_pos, dtype=np.int64)
    y = np.asarray(y_true, dtype=np.float64)
    arts = np.asarray(cand_arts, dtype=np.int64)
    if not np.all(np.isfinite(y)):
        raise ValueError("FAIL-CLOSED: non-finite y_true in compute_cap_aware_metrics")
    U, _ = y.shape
    inv_log2 = 1.0 / np.log2(np.arange(int(top_k), dtype=np.float64) + 2.0)

    ndcg_raw: list[float] = []
    ndcg_cap_feas: list[float] = []
    hits: list[float] = []
    uniq_arts: list[float] = []
    cap_violations = 0
    max_art_count = 0

    for u in range(U):
        yu = y[u]
        au = arts[u]
        pos_sel = [int(p) for p in sel[u, :top_k].tolist() if int(p) >= 0]
        cnts: dict[int, int] = {}
        for p in pos_sel:
            a = int(au[p])
            if a >= 0:
                cnts[a] = cnts.get(a, 0) + 1
                if cnts[a] > max_art_count:
                    max_art_count = cnts[a]
                if cnts[a] > int(max_per_artist):
                    cap_violations += 1
        uniq_arts.append(float(len(cnts)))

        if not np.any(yu > 0.0):
            continue
        dcg = sum(float(yu[p]) * float(inv_log2[r]) for r, p in enumerate(pos_sel) if yu[p] > 0.0)
        hits.append(1.0 if any(yu[p] > 0.0 for p in pos_sel) else 0.0)

        # Unconstrained IDCG@top_k
        y_s = np.sort(yu[yu > 0.0])[::-1][:top_k]
        idcg_u = float(np.sum(y_s * inv_log2[: len(y_s)]))
        if idcg_u > 1e-8:
            ndcg_raw.append(dcg / idcg_u)

        # Exact cap-feasible IDCG@top_k (FM-11 fix)
        i_ord = np.argsort(-yu, kind="mergesort")
        i_cnts: dict[int, int] = {}
        idcg_c = 0.0
        ipos = 0
        for p in i_ord:
            if yu[p] <= 0.0:
                break
            a = int(au[p])
            c = i_cnts.get(a, 0) if a >= 0 else 0
            if a < 0 or c < int(max_per_artist):
                idcg_c += float(yu[p]) * float(inv_log2[ipos])
                if a >= 0:
                    i_cnts[a] = c + 1
                ipos += 1
                if ipos >= int(top_k):
                    break
        if idcg_c > 1e-8:
            ndcg_cap_feas.append(dcg / idcg_c)

    return {
        "ndcg_at_k": float(np.mean(ndcg_raw)) if ndcg_raw else 0.0,
        "cap_feasible_ndcg_at_k": float(np.mean(ndcg_cap_feas)) if ndcg_cap_feas else 0.0,
        "hit_at_k": float(np.mean(hits)) if hits else 0.0,
        "unique_artists_at_k": float(np.mean(uniq_arts)) if uniq_arts else 0.0,
        "max_tracks_per_artist": float(max_art_count),
        "cap_violations": float(cap_violations),
    }


def compare_against_greedy_cap2(
    scores: np.ndarray,
    y_true: np.ndarray,
    cand_arts: np.ndarray,
    *,
    pure_audio_scores: np.ndarray | None = None,
    cand_emb: np.ndarray | None = None,
    post_sigma: np.ndarray | None = None,
    cfg: CapAwareRerankConfig | None = None,
) -> dict[str, Any]:
    """Compare `rerank_cap_aware_batch` head-to-head against shared greedy `cap=2` (`fast_eval.py`)."""
    rcfg = cfg or CapAwareRerankConfig()
    sc = np.asarray(scores, dtype=np.float32)
    arts = np.asarray(cand_arts, dtype=np.int64)
    U, K = sc.shape

    greedy_sel = np.full((U, int(rcfg.top_k)), -1, dtype=np.int64)
    for u in range(U):
        valid_pos = np.flatnonzero(arts[u] >= 0)
        if len(valid_pos) == 0:
            continue
        top_u = fast_rank_subset_artist_capped(
            sc[u],
            valid_pos,
            arts[u],
            top_k=int(rcfg.top_k),
            max_per_artist=int(rcfg.max_per_artist),
        )
        greedy_sel[u, : len(top_u)] = top_u

    cap_sel, _ = rerank_cap_aware_batch(
        sc,
        arts,
        pure_audio_scores=pure_audio_scores,
        cand_emb=cand_emb,
        post_sigma=post_sigma,
        cfg=rcfg,
    )

    m_greedy = compute_cap_aware_metrics(
        greedy_sel, y_true, arts, top_k=rcfg.top_k, max_per_artist=rcfg.max_per_artist,
    )
    m_cap = compute_cap_aware_metrics(
        cap_sel, y_true, arts, top_k=rcfg.top_k, max_per_artist=rcfg.max_per_artist,
    )
    return {
        "greedy": m_greedy,
        "cap_aware": m_cap,
        "delta_ndcg_bps": round(10000.0 * (m_cap["ndcg_at_k"] - m_greedy["ndcg_at_k"]), 2),
        "delta_cap_feasible_ndcg_bps": round(
            10000.0 * (m_cap["cap_feasible_ndcg_at_k"] - m_greedy["cap_feasible_ndcg_at_k"]), 2,
        ),
        "delta_unique_artists": round(m_cap["unique_artists_at_k"] - m_greedy["unique_artists_at_k"], 4),
    }
