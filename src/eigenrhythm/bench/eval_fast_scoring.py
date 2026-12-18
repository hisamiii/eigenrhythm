"""Shared vectorized batched scoring, ranking, and whitening helpers for fast evaluation (`#611`).

Single source of truth imported by `underground_1k/evaluate.py` and `phase6g.py`.
Every vectorized routine is designed to match its scalar/per-user reference implementation
within `<= 1e-6` while eliminating redundant sorts, repeated catalog transforms, and Python
per-user loops.

Defaults strictly to vectorized BLAS CPU (`scoring_device="cpu"`). Optional GPU scoring
(`scoring_device="cuda"` or `"auto"`) uses PyTorch matmul/topk when CUDA/ROCm is available.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from eigenrhythm.bench.eval_p6b import rank_subset_tiebreak
from eigenrhythm.bench.fast_eval import (
    fast_rank_subset,
    fast_rank_subset_artist_capped,
)
from eigenrhythm.model.heads_v2 import zscore_rows

_LOG2_DISCOUNTS_100 = (1.0 / np.log2(np.arange(2, 102, dtype=np.float64))).astype(np.float64)
_IDCG_PREFIX_100 = np.cumsum(_LOG2_DISCOUNTS_100)


def resolve_scoring_device(scoring_device: str = "cpu") -> str:
    """Resolve scoring compute device (`cpu` default; optional `cuda`/`auto`)."""
    req = str(scoring_device or "cpu").strip().lower()
    if req == "cpu":
        return "cpu"
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested scoring_device={scoring_device!r} but CUDA/ROCm is unavailable")
        return req
    raise ValueError(f"Unsupported scoring_device={scoring_device!r}; expected 'cpu', 'cuda', or 'auto'")


def assert_scores_finite(scores: np.ndarray, *, label: str = "scores") -> None:
    """Runtime contract assertion: fail closed if any score is NaN/Inf."""
    arr = np.asarray(scores)
    if arr.size > 0 and not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"Non-finite values ({n_bad}) detected in {label}")


def batched_ease_score(
    B_mat: np.ndarray,
    items_list: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    n_tracks: int | None = None,
    batch_users: int = 128,
    device: str = "cpu",
) -> np.ndarray:
    """Vectorized batched BLAS scoring for EASE^R / linear item-item matrices.

    Replaces per-user `w @ B_mat[idxs]` loops by grouping batches of users over the union
    of their active history items (`M << N`) and executing a single batched GEMM
    `W_batch @ B_mat[active_cols]` (BLAS on CPU, or `torch.mm` on CUDA/ROCm when requested).
    """
    B = np.asarray(B_mat, dtype=np.float32)
    N = int(B.shape[1]) if n_tracks is None else int(n_tracks)
    U = len(items_list)
    out = np.zeros((U, N), dtype=np.float32)
    if U == 0 or N == 0:
        return out

    use_gpu = resolve_scoring_device(device).startswith("cuda")
    step = max(1, int(batch_users))
    for u0 in range(0, U, step):
        u1 = min(U, u0 + step)
        chunk = items_list[u0:u1]
        non_empty = [
            (loc_i, np.asarray(idxs, dtype=np.int64), np.asarray(w, dtype=np.float32))
            for loc_i, (idxs, w) in enumerate(chunk)
            if len(idxs) > 0
        ]
        if not non_empty:
            continue
        active_cols = np.unique(np.concatenate([idxs for _, idxs, _ in non_empty]))
        M = len(active_cols)
        W_sub = np.zeros((u1 - u0, M), dtype=np.float32)
        for loc_i, idxs, w in non_empty:
            pos = np.searchsorted(active_cols, idxs)
            np.add.at(W_sub[loc_i], pos, w)
        B_sub = np.ascontiguousarray(B[active_cols])
        if use_gpu:
            with torch.no_grad():
                w_t = torch.from_numpy(W_sub).to(device=device, dtype=torch.float32)
                b_t = torch.from_numpy(B_sub).to(device=device, dtype=torch.float32)
                res_chunk = torch.mm(w_t, b_t).cpu().numpy()
        else:
            res_chunk = (W_sub @ B_sub).astype(np.float32, copy=False)
        out[u0:u1] = res_chunk
    return out


def batched_top_k_indices(
    scores: np.ndarray,
    excluded_mask: np.ndarray | None = None,
    *,
    top_k: int = 20,
    device: str = "cpu",
) -> np.ndarray:
    """Vectorized batched descending top-k indices over `(U, N)` with optional boolean exclusion mask."""
    sc = np.asarray(scores, dtype=np.float32)
    assert_scores_finite(sc, label="batched_top_k_indices.scores")
    U, N = sc.shape
    k = min(int(top_k), N)
    if U == 0 or k == 0:
        return np.zeros((U, k), dtype=np.int64)

    if excluded_mask is not None:
        work = sc.copy()
        work[excluded_mask] = -np.inf
    else:
        work = sc

    use_gpu = resolve_scoring_device(device).startswith("cuda")
    if use_gpu:
        with torch.no_grad():
            t = torch.from_numpy(work).to(device=device, dtype=torch.float32)
            _, top_idx = torch.topk(t, k=k, dim=1, largest=True, sorted=True)
            return top_idx.cpu().numpy().astype(np.int64, copy=False)

    if k >= N:
        return np.argsort(-work, axis=1, kind="mergesort").astype(np.int64, copy=False)[:, :k]

    part_idx = np.argpartition(-work, k - 1, axis=1)[:, :k]
    row_ar = np.arange(U)[:, None]
    part_sc = work[row_ar, part_idx]
    local_ord = np.argsort(-part_sc, axis=1, kind="mergesort")
    out_idx = part_idx[row_ar, local_ord].astype(np.int64, copy=False)
    out_sc = part_sc[row_ar, local_ord]

    # Exact O(N) tie-breaking resolution matching `np.argsort(-work, axis=1, kind="mergesort")[:, :k]`:
    # resolves any ties at the k-th threshold or strictly inside top-k by ascending item index.
    thresh = out_sc[:, -1]
    ge_counts = (work >= thresh[:, None]).sum(axis=1)
    internal_ties = np.any(out_sc[:, 1:] == out_sc[:, :-1], axis=1) if k > 1 else np.zeros(U, dtype=bool)
    boundary_rows = np.flatnonzero(ge_counts > k)
    for r in boundary_rows:
        row_w = work[r]
        thr = thresh[r]
        gt_idx = np.flatnonzero(row_w > thr)
        gt_sorted = gt_idx[np.argsort(-row_w[gt_idx], kind="mergesort")] if len(gt_idx) > 0 else gt_idx
        eq_idx = np.flatnonzero(row_w == thr)[: k - len(gt_sorted)]
        out_idx[r] = np.concatenate([gt_sorted, eq_idx])
    internal_only_rows = np.flatnonzero(internal_ties & (ge_counts == k))
    for r in internal_only_rows:
        ord_r = np.lexsort((part_idx[r], -part_sc[r]))
        out_idx[r] = part_idx[r, ord_r]
    return out_idx


def ndcg_at_k_from_top_indices(top_indices: np.ndarray, targets: set[int], *, k: int = 20) -> float:
    """Compute exact NDCG@k from a user's top-k ranked catalog indices."""
    n_t = len(targets)
    if n_t == 0 or len(top_indices) == 0:
        return 0.0
    lim = min(int(k), len(top_indices))
    dcg = 0.0
    for r in range(lim):
        if int(top_indices[r]) in targets:
            dcg += float(_LOG2_DISCOUNTS_100[r])
    idcg = float(_IDCG_PREFIX_100[min(int(k), n_t) - 1])
    return dcg / max(idcg, 1e-8)


def batched_ndcg_at_k(
    top_k_indices: np.ndarray,
    targets_list: Sequence[set[int]],
    *,
    k: int = 20,
) -> np.ndarray:
    """Compute per-user NDCG@k for all users with non-empty target sets."""
    out = []
    for ui, tgts in enumerate(targets_list):
        if not tgts:
            continue
        out.append(ndcg_at_k_from_top_indices(top_k_indices[ui], tgts, k=k))
    return np.asarray(out, dtype=np.float64)


def capped_top_k_from_sorted(
    sorted_cand: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    top_k: int = 100,
    max_per_artist: int | None = None,
) -> np.ndarray:
    """Extract greedy artist-capped top-k directly from an already-sorted descending candidate array."""
    n = len(sorted_cand)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    k = min(int(top_k), n)
    if max_per_artist is None or max_per_artist <= 0:
        return np.asarray(sorted_cand[:k], dtype=np.int64)
    cap = int(max_per_artist)
    chosen: list[int] = []
    counts: dict[int, int] = {}
    for idx in sorted_cand:
        ii = int(idx)
        aid = int(track_artist_id[ii])
        c = counts.get(aid, 0)
        if c < cap:
            chosen.append(ii)
            counts[aid] = c + 1
            if len(chosen) >= k:
                break
    return np.asarray(chosen, dtype=np.int64)


def batched_tune_beta_shrunk(
    tr_val_scores: np.ndarray,
    ar_val_scores: np.ndarray,
    track_artist_id: np.ndarray,
    val_targets: Sequence[set[int]],
    val_seen: Sequence[set[int]],
    *,
    beta_grid: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55),
    tau: float = 2.0,
    device: str = "cpu",
) -> tuple[float, dict[float, float]]:
    """Vectorized exact-parity drop-in for `underground_1k.evaluate.tune_beta_shrunk_internal`.

    Precomputes z-scored track/artist matrices, rational artist-depth shrinkage weights,
    and per-user seen exclusion masks once outside the `beta_grid` loop.
    """
    tr = np.asarray(tr_val_scores, dtype=np.float32)
    ar = np.asarray(ar_val_scores, dtype=np.float32)
    U, N = tr.shape
    arts = np.asarray(track_artist_id, dtype=np.int64)
    assert_scores_finite(tr, label="batched_tune_beta_shrunk.tr_val_scores")
    assert_scores_finite(ar, label="batched_tune_beta_shrunk.ar_val_scores")

    # Precompute track z-score and shrunk LOO artist z-score ONCE (exact match to
    # `underground_1k.evaluate.combine_track_and_artist_coherence`: `tz + beta * (az * shrink)`).
    tr_z = zscore_rows(tr).astype(np.float32)
    _, inv, cnts = np.unique(arts, return_inverse=True, return_counts=True)
    n_other = (cnts[inv] - 1).astype(np.float32)
    has_sib = n_other > 0
    shrink = (n_other / (n_other + float(tau))).astype(np.float32)
    az = np.zeros_like(ar, dtype=np.float32)
    if np.any(has_sib):
        sub = np.asarray(ar[:, has_sib], dtype=np.float32)
        mu = sub.mean(axis=1, keepdims=True)
        sd = sub.std(axis=1, keepdims=True) + 1e-6
        az[:, has_sib] = (sub - mu) / sd
    az_shrunk = (az * shrink[None, :]).astype(np.float32)

    # Keep only users with non-empty validation targets and prebuild exclusion mask once
    active_u = [ui for ui in range(U) if val_targets[ui]]
    if not active_u:
        return float(beta_grid[0]), {float(b): 0.0 for b in beta_grid}

    tr_act = tr_z[active_u]
    ar_shrunk_act = az_shrunk[active_u]
    tgts_act = [val_targets[ui] for ui in active_u]
    excl = np.zeros((len(active_u), N), dtype=bool)
    for loc_i, ui in enumerate(active_u):
        if val_seen[ui]:
            excl[loc_i, list(val_seen[ui])] = True

    best_b = 0.0
    best_ndcg = -1.0
    scores_by_b: dict[float, float] = {}
    for b in beta_grid:
        bf = float(b)
        if bf <= 0.0:
            comb = tr_act
        else:
            comb = (tr_act + bf * ar_shrunk_act).astype(np.float32)
        top20 = batched_top_k_indices(comb, excluded_mask=excl, top_k=20, device=device)
        val_m = float(np.mean(batched_ndcg_at_k(top20, tgts_act, k=20)))
        scores_by_b[bf] = round(val_m, 5)
        if val_m > best_ndcg:
            best_ndcg = val_m
            best_b = bf
    return best_b, scores_by_b


def batched_tune_splice_alpha(
    base_val_scores: np.ndarray,
    val_cands: Sequence[np.ndarray],
    val_preds: np.ndarray,
    val_users: Sequence[dict[str, Any]],
    arts: np.ndarray,
    *,
    is_r6: bool = False,
    held_r6_indices: np.ndarray | None = None,
    max_per_artist: int | None = 2,
    alpha_grid: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80, 0.90, 1.00),
) -> tuple[float, dict[str, float]]:
    """Exact-parity vectorized drop-in for `phase6g._tune_splice_alpha_internal`.

    Because `splice_top_k_scores` leaves all tracks outside `val_cands[ui]` unchanged at
    `zscore_rows(base_val_scores)[ui]`, restricting per-user ranking to
    `union(val_cands[ui] ∩ cand, top_20_uncapped(outside), top_20_capped(outside))` in original
    `cand` order is mathematically exact for both uncapped and artist-capped top-20 regardless
    of artist prolificness or `held_r6_indices` ordering.
    """
    if is_r6 and held_r6_indices is None:
        raise ValueError("batched_tune_splice_alpha(is_r6=True) requires explicit held_r6_indices")

    z_base = zscore_rows(base_val_scores)
    assert_scores_finite(z_base, label="batched_tune_splice_alpha.base_val_scores")
    assert_scores_finite(val_preds, label="batched_tune_splice_alpha.val_preds")
    N = z_base.shape[1]
    arts_i64 = np.asarray(arts, dtype=np.int64)
    n_art_slots = int(arts_i64.max()) + 1 if len(arts_i64) else 1
    seen_art_mask = np.zeros(n_art_slots, dtype=bool)
    in_vc_mask = np.zeros(N, dtype=bool)
    keep_track_mask = np.zeros(N, dtype=bool)
    need_cap = max_per_artist is not None and int(max_per_artist) > 0
    cap_val = int(max_per_artist) if need_cap else None

    # Precompute per-user exact reduced pools and alpha-invariant splice z-scores once!
    # Tuple: (tgts, small_cand, base_small_scores, vc_local_pos, b_z, r_z, lo, span, vc_valid_mask)
    precomp: list[tuple[set[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]] = []

    for ui, u in enumerate(val_users):
        if is_r6:
            tgts = u["r6_test_tracks"]
            if not tgts:
                continue
            cand = np.asarray(held_r6_indices, dtype=np.int64)
        else:
            tgts = u["c_test_tracks"]
            seen_a = u["c_seen_artists"]
            if seen_a:
                valid_seen = [int(a_id) for a_id in seen_a if 0 <= int(a_id) < n_art_slots]
                if valid_seen:
                    seen_art_mask[valid_seen] = True
                    cand = np.flatnonzero(~seen_art_mask[arts_i64])
                    seen_art_mask[valid_seen] = False
                else:
                    cand = np.arange(N, dtype=np.int64)
            else:
                cand = np.arange(N, dtype=np.int64)

        zb_u = z_base[ui]
        vc = np.asarray(val_cands[ui], dtype=np.int64)
        k_act = len(vc)
        if k_act > 0:
            b_c = zb_u[vc]
            r_c = np.asarray(val_preds[ui, :k_act], dtype=np.float32)
            r_z = (r_c - r_c.mean()) / (r_c.std() + 1e-6)
            b_z = (b_c - b_c.mean()) / (b_c.std() + 1e-6)
            lo = float(b_c.min())
            hi = float(b_c.max())
            span = max(hi - lo, 0.5)

            in_vc_mask[vc] = True
            cand_in_vc_mask = in_vc_mask[cand]
            outside_cand = cand[~cand_in_vc_mask]
            in_vc_mask[vc] = False

            top_out_u = fast_rank_subset(zb_u, outside_cand, top_k=20)
            keep_track_mask[top_out_u] = True
            top_out_c: np.ndarray | None = None
            if need_cap:
                top_out_c = fast_rank_subset_artist_capped(
                    zb_u, outside_cand, arts_i64, top_k=20, max_per_artist=cap_val
                )
                keep_track_mask[top_out_c] = True
            keep_in_cand = cand_in_vc_mask | keep_track_mask[cand]
            keep_track_mask[top_out_u] = False
            if top_out_c is not None:
                keep_track_mask[top_out_c] = False

            small_cand = cand[keep_in_cand]
            ins_in_small = np.flatnonzero(cand_in_vc_mask[keep_in_cand])
            if len(ins_in_small) > 0:
                ins_vals = small_cand[ins_in_small]
                ins_ord = np.argsort(ins_vals, kind="mergesort")
                ins_sorted = ins_vals[ins_ord]
                pos = np.searchsorted(ins_sorted, vc)
                in_bounds = pos < len(ins_sorted)
                valid_vc = np.zeros(k_act, dtype=bool)
                if np.any(in_bounds):
                    valid_vc[in_bounds] = ins_sorted[pos[in_bounds]] == vc[in_bounds]
                vc_local_pos = ins_in_small[ins_ord[pos[valid_vc]]]
            else:
                valid_vc = np.zeros(k_act, dtype=bool)
                vc_local_pos = np.zeros(0, dtype=np.int64)
            base_small = zb_u[small_cand].astype(np.float32, copy=True)
            precomp.append((tgts, small_cand, base_small, vc_local_pos, b_z, r_z, lo, span, valid_vc))
        else:
            top_u = fast_rank_subset(zb_u, cand, top_k=20)
            keep_track_mask[top_u] = True
            top_c_init: np.ndarray | None = None
            if need_cap:
                top_c_init = fast_rank_subset_artist_capped(
                    zb_u, cand, arts_i64, top_k=20, max_per_artist=cap_val
                )
                keep_track_mask[top_c_init] = True
            small_cand = cand[keep_track_mask[cand]]
            keep_track_mask[top_u] = False
            if top_c_init is not None:
                keep_track_mask[top_c_init] = False
            base_small = zb_u[small_cand].astype(np.float32, copy=True)
            empty_i = np.zeros(0, dtype=np.int64)
            empty_f = np.zeros(0, dtype=np.float32)
            empty_b = np.zeros(0, dtype=bool)
            precomp.append((tgts, small_cand, base_small, empty_i, empty_f, empty_f, 0.0, 0.5, empty_b))

    best_a = float(alpha_grid[0])
    best_obj = -1.0
    res: dict[str, float] = {}

    for a in alpha_grid:
        af = float(a)
        nd_u: list[float] = []
        nd_c: list[float] = []
        for tgts, small_cand, base_small, vc_local_pos, b_z, r_z, lo, span, valid_vc in precomp:
            n_sc = len(small_cand)
            if n_sc == 0:
                nd_u.append(0.0)
                if need_cap:
                    nd_c.append(0.0)
                continue
            sc_local = base_small.copy()
            if len(b_z) > 0 and len(vc_local_pos) > 0:
                comb = (1.0 - af) * b_z + af * r_z
                c_min = float(comb.min())
                c_max = float(comb.max())
                scaled = (lo + (comb - c_min) / max(c_max - c_min, 1e-6) * span).astype(np.float32)
                sc_local[vc_local_pos] = scaled[valid_vc]

            # Exact full stable sort on tiny exact reduced pool (<= len(inside_cand) + 40).
            ord_p = np.argsort(-sc_local, kind="mergesort")
            ranked_pool = small_cand[ord_p]
            nd_u.append(ndcg_at_k_from_top_indices(ranked_pool[:20], tgts, k=20))
            if need_cap:
                top_c = capped_top_k_from_sorted(ranked_pool, arts_i64, top_k=20, max_per_artist=cap_val)
                nd_c.append(ndcg_at_k_from_top_indices(top_c, tgts, k=20))

        mu = float(np.mean(nd_u)) if nd_u else 0.0
        mc = float(np.mean(nd_c)) if nd_c else mu
        obj = 0.5 * mu + 0.5 * mc
        res[f"{af:.2f}"] = round(obj, 5)
        if obj > best_obj:
            best_obj = obj
            best_a = af
    return best_a, res


def batched_full_radio_grid_search(
    base_scores: np.ndarray,
    ka_scores: np.ndarray,
    kt_scores: np.ndarray,
    val_targets: Sequence[set[int]],
    *,
    ka_grid: tuple[float, ...] = (0.25, 0.50, 0.75),
    kt_grid: tuple[float, ...] = (2.0, 3.0, 3.5, 4.5),
    device: str = "cpu",
) -> tuple[float, float, float]:
    """Vectorized batched top-20 grid search for full-radio `(known_artist_boost, known_track_boost)`."""
    active_u = [ui for ui, tgts in enumerate(val_targets) if tgts]
    if not active_u:
        return 0.50, 3.50, 0.0
    b_act = np.asarray(base_scores[active_u], dtype=np.float32)
    ka_act = np.asarray(ka_scores[active_u], dtype=np.float32)
    kt_act = np.asarray(kt_scores[active_u], dtype=np.float32)
    tgts_act = [val_targets[ui] for ui in active_u]

    best_ka, best_kt, best_val = 0.50, 3.50, -1.0
    for ka_g in ka_grid:
        base_plus_ka = b_act + float(ka_g) * ka_act
        for kt_g in kt_grid:
            sc_v = base_plus_ka + float(kt_g) * kt_act
            top20 = batched_top_k_indices(sc_v, excluded_mask=None, top_k=20, device=device)
            mv = float(np.mean(batched_ndcg_at_k(top20, tgts_act, k=20)))
            if mv > best_val:
                best_val, best_ka, best_kt = mv, float(ka_g), float(kt_g)
    return best_ka, best_kt, best_val


__all__ = [
    "assert_scores_finite",
    "batched_ease_score",
    "batched_full_radio_grid_search",
    "batched_ndcg_at_k",
    "batched_top_k_indices",
    "batched_tune_beta_shrunk",
    "batched_tune_splice_alpha",
    "capped_top_k_from_sorted",
    "fast_rank_subset",
    "fast_rank_subset_artist_capped",
    "ndcg_at_k_from_top_indices",
    "rank_subset_tiebreak",
    "resolve_scoring_device",
]
