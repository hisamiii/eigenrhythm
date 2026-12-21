"""Teacher-hard negative mining and wide co-listen pair loading for Stage-2 encoder_v2 (#621).

Provides:
  - `build_multihead_teacher_embeddings`: L2-normalized single- or multi-head catalog embeddings.
  - `HardNegativeTable` + `mine_teacher_hard_negatives`: chunked exact cosine top-K mining of
    high-teacher-similarity tracks that have ZERO co-listening edge with the anchor, strictly
    excluding self, blocklisted tracks, optional duplicates/collabs, and (optionally) same-artist.
  - `verify_hard_negative_table`: fail-closed runtime invariant check for mined tables.
  - `WidePairTable` + `load_wide_stage2_pairs`: `.npz` / `.parquet` expanded ListenBrainz co-listen
    pair ingestion with strict zero-leakage alignment and popularity-temperature subsampling.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _normalize_rows_f32(arr: np.ndarray, *, name: str = "embeddings", eps: float = 1e-8) -> np.ndarray:
    """Validate finiteness and L2-normalize a 2D float32 array (zero-norm rows stay zero)."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] <= 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape={x.shape}")
    if not bool(np.isfinite(x).all()):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) values; failing closed")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe_norms = np.where(norms > float(eps), norms, 1.0).astype(np.float32, copy=False)
    out = x / safe_norms
    out = np.where(norms > float(eps), out, 0.0).astype(np.float32, copy=False)
    return out


def build_multihead_teacher_embeddings(
    embeddings: np.ndarray | Mapping[str, np.ndarray],
    *,
    head_weights: Mapping[str, float] | None = None,
    center_heads: bool = True,
    eps: float = 1e-8,
) -> np.ndarray:
    """Build unit-norm float32 catalog embeddings from a single matrix or multi-head dict.

    Audit3 P0-3: When `center_heads=True` (default) and `N >= 2`, centers each head by its
    catalog mean and re-L2-normalizes before weighted concatenation so cone-collapsed heads
    (e.g. `clap2`/`mert`) contribute balanced variance instead of being starved to `<0.5%`.
    """
    if isinstance(embeddings, Mapping):
        if not embeddings:
            raise ValueError("embeddings mapping must be non-empty")
        parts: list[np.ndarray] = []
        n_expected: int | None = None
        for key in sorted(embeddings.keys()):
            w = float(head_weights.get(key, 1.0)) if head_weights is not None else 1.0
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"head_weights[{key!r}] must be finite and >= 0, got {w}")
            if w == 0.0:
                continue
            normed = _normalize_rows_f32(embeddings[key], name=f"embeddings[{key!r}]", eps=eps)
            if center_heads and int(normed.shape[0]) >= 2:
                centered = normed - normed.mean(axis=0, keepdims=True)
                normed = _normalize_rows_f32(centered, name=f"centered_embeddings[{key!r}]", eps=eps)
            if n_expected is None:
                n_expected = int(normed.shape[0])
            elif int(normed.shape[0]) != n_expected:
                raise ValueError(
                    f"Head {key!r} row count {normed.shape[0]} != expected {n_expected}"
                )
            if w != 1.0:
                normed = normed * math.sqrt(w)
            parts.append(normed)
        if not parts:
            raise ValueError("All heads had zero weight in build_multihead_teacher_embeddings")
        cat = np.concatenate(parts, axis=1)
        return _normalize_rows_f32(cat, name="concat_embeddings", eps=eps)
    return _normalize_rows_f32(embeddings, name="embeddings", eps=eps)


def _build_exclusion_structures(
    n_tracks: int,
    *,
    co_listen_edges: np.ndarray | None = None,
    co_listen_adj: Mapping[int, Collection[int]] | None = None,
    user_item_csr: tuple[np.ndarray, np.ndarray] | None = None,
    extra_exclude_adj: Mapping[int, Collection[int]] | None = None,
) -> tuple[list[set[int]], list[set[int]] | None]:
    """Build per-track explicit neighbor sets and optional inverted track->users index."""
    adj_sets: list[set[int]] = [set() for _ in range(n_tracks)]

    if co_listen_edges is not None:
        edges = np.asarray(co_listen_edges, dtype=np.int64)
        if edges.size > 0:
            if edges.ndim != 2 or edges.shape[1] != 2:
                raise ValueError(f"co_listen_edges must have shape (E, 2), got {edges.shape}")
            for u, v in edges.tolist():
                if 0 <= u < n_tracks and 0 <= v < n_tracks and u != v:
                    adj_sets[u].add(v)
                    adj_sets[v].add(u)

    for mapping in (co_listen_adj, extra_exclude_adj):
        if mapping is None:
            continue
        for u_raw, nbrs in mapping.items():
            u = int(u_raw)
            if not (0 <= u < n_tracks):
                continue
            au = adj_sets[u]
            for v_raw in nbrs:
                v = int(v_raw)
                if 0 <= v < n_tracks and v != u:
                    au.add(v)
                    adj_sets[v].add(u)

    track_to_users: list[set[int]] | None = None
    if user_item_csr is not None:
        u_ptr, u_idx = user_item_csr
        ptr = np.asarray(u_ptr, dtype=np.int64)
        idx = np.asarray(u_idx, dtype=np.int64)
        if ptr.ndim != 1 or idx.ndim != 1 or len(ptr) < 1:
            raise ValueError("user_item_csr must be a tuple of 1D (indptr, indices) arrays")
        n_users = max(0, len(ptr) - 1)
        if n_users > 0 and idx.size > 0:
            t2u: list[set[int]] = [set() for _ in range(n_tracks)]
            for u in range(n_users):
                s0, s1 = int(ptr[u]), int(ptr[u + 1])
                if s1 - s0 < 2:
                    continue
                for tr in idx[s0:s1].tolist():
                    if 0 <= tr < n_tracks:
                        t2u[tr].add(u)
            track_to_users = t2u

    return adj_sets, track_to_users


def _resolve_blocked_mask(
    n_tracks: int,
    *,
    blocked_mask: np.ndarray | None = None,
    blocked_orig_ids: Collection[int] | None = None,
    orig_ids: np.ndarray | None = None,
) -> np.ndarray:
    mask = np.zeros(n_tracks, dtype=bool)
    if blocked_mask is not None:
        bm = np.asarray(blocked_mask, dtype=bool)
        if bm.shape != (n_tracks,):
            raise ValueError(f"blocked_mask must have shape ({n_tracks},), got {bm.shape}")
        mask |= bm
    if blocked_orig_ids is not None:
        blocked_set = {int(x) for x in blocked_orig_ids}
        if blocked_set:
            if orig_ids is None:
                raise ValueError("orig_ids must be provided when blocked_orig_ids is non-empty")
            oids = np.asarray(orig_ids, dtype=np.int64)
            if oids.shape != (n_tracks,):
                raise ValueError(f"orig_ids must have shape ({n_tracks},), got {oids.shape}")
            for i, oi in enumerate(oids.tolist()):
                if oi in blocked_set:
                    mask[i] = True
    return mask


@dataclass
class HardNegativeTable:
    """Pre-mined teacher-hard negative lookup table over `0..N-1` catalog tracks."""

    indices: np.ndarray  # (N, K) int64; -1 where invalid
    cosines: np.ndarray  # (N, K) float32; 0.0 where invalid
    valid: np.ndarray  # (N, K) bool
    orig_ids: np.ndarray | None = None  # (N,) int64 optional alignment verification
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.indices = np.asarray(self.indices, dtype=np.int64)
        self.cosines = np.asarray(self.cosines, dtype=np.float32)
        self.valid = np.asarray(self.valid, dtype=bool)
        if self.indices.ndim != 2:
            raise ValueError(f"indices must be 2D (N, K), got {self.indices.shape}")
        if self.cosines.shape != self.indices.shape or self.valid.shape != self.indices.shape:
            raise ValueError(
                f"Mismatched HardNegativeTable shapes: indices={self.indices.shape}, "
                f"cosines={self.cosines.shape}, valid={self.valid.shape}"
            )
        if not bool(np.isfinite(self.cosines).all()):
            raise ValueError("HardNegativeTable cosines contain NaN/Inf")
        if self.orig_ids is not None:
            self.orig_ids = np.asarray(self.orig_ids, dtype=np.int64)
            if self.orig_ids.shape != (self.indices.shape[0],):
                raise ValueError(
                    f"orig_ids shape {self.orig_ids.shape} != ({self.indices.shape[0]},)"
                )

    @property
    def n_tracks(self) -> int:
        return int(self.indices.shape[0])

    @property
    def top_k(self) -> int:
        return int(self.indices.shape[1])

    def sample_for_anchor(
        self,
        anchor_idx: int,
        k: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return static-shape `(k,)` safe int64 indices and `(k,)` float32 valid mask for one anchor."""
        kk = int(k)
        if kk <= 0:
            raise ValueError(f"k must be >= 1, got {k}")
        ai = int(anchor_idx)
        row_idx = self.indices[ai]
        row_val = self.valid[ai]
        pool_k = int(row_idx.shape[0])

        out_idx = np.zeros(kk, dtype=np.int64)
        out_mask = np.zeros(kk, dtype=np.float32)

        if rng is None or pool_k <= kk:
            take = min(kk, pool_k)
            sel_idx = row_idx[:take]
            sel_val = row_val[:take]
            out_idx[:take] = np.where(sel_val, sel_idx, 0)
            out_mask[:take] = sel_val.astype(np.float32)
            return out_idx, out_mask

        valid_pos = np.flatnonzero(row_val)
        n_valid = int(valid_pos.size)
        if n_valid == 0:
            return out_idx, out_mask
        if n_valid <= kk:
            out_idx[:n_valid] = row_idx[valid_pos]
            out_mask[:n_valid] = 1.0
            return out_idx, out_mask
        chosen = rng.choice(valid_pos, size=kk, replace=False)
        out_idx[:] = row_idx[chosen]
        out_mask[:] = 1.0
        return out_idx, out_mask

    def sample_for_anchors(
        self,
        anchor_indices: np.ndarray,
        k: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return static-shape `(B, k)` safe int64 indices and `(B, k)` float32 valid mask."""
        anchors = np.asarray(anchor_indices, dtype=np.int64)
        if anchors.ndim != 1:
            raise ValueError(f"anchor_indices must be 1D (B,), got {anchors.shape}")
        B = int(anchors.shape[0])
        kk = int(k)
        if kk <= 0:
            raise ValueError(f"k must be >= 1, got {k}")

        if rng is None or self.top_k <= kk:
            take = min(kk, self.top_k)
            raw_idx = self.indices[anchors, :take]
            raw_val = self.valid[anchors, :take]
            out_idx = np.zeros((B, kk), dtype=np.int64)
            out_mask = np.zeros((B, kk), dtype=np.float32)
            out_idx[:, :take] = np.where(raw_val, raw_idx, 0)
            out_mask[:, :take] = raw_val.astype(np.float32)
            return out_idx, out_mask

        out_idx = np.zeros((B, kk), dtype=np.int64)
        out_mask = np.zeros((B, kk), dtype=np.float32)
        for bi, ai in enumerate(anchors.tolist()):
            oi, om = self.sample_for_anchor(ai, kk, rng=rng)
            out_idx[bi] = oi
            out_mask[bi] = om
        return out_idx, out_mask

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.parent / f".tmp_{os.getpid()}_{p.name}"
        payload: dict[str, Any] = {
            "indices": self.indices.astype(np.int64),
            "cosines": self.cosines.astype(np.float32),
            "valid": self.valid.astype(bool),
            "metadata_json": np.array(json.dumps(self.metadata, sort_keys=True)),
        }
        if self.orig_ids is not None:
            payload["orig_ids"] = self.orig_ids.astype(np.int64)
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **payload)
        os.replace(tmp, p)
        return p

    @classmethod
    def load_npz(
        cls,
        path: str | Path,
        *,
        expected_orig_ids: np.ndarray | None = None,
        blocked_orig_ids: Collection[int] | None = None,
    ) -> HardNegativeTable:
        with np.load(Path(path), allow_pickle=False) as z:
            indices = z["indices"].astype(np.int64)
            cosines = z["cosines"].astype(np.float32)
            valid = z["valid"].astype(bool)
            orig_ids = z["orig_ids"].astype(np.int64) if "orig_ids" in z.files else None
            meta = (
                json.loads(str(z["metadata_json"].item()))
                if "metadata_json" in z.files
                else {}
            )
        if expected_orig_ids is not None:
            exp = np.asarray(expected_orig_ids, dtype=np.int64)
            if orig_ids is None:
                if indices.shape[0] != exp.shape[0]:
                    raise ValueError(
                        f"HardNegativeTable track count {indices.shape[0]} != expected {exp.shape[0]}"
                    )
            elif not np.array_equal(orig_ids, exp):
                raise ValueError(
                    "HardNegativeTable orig_ids do NOT match expected catalog orig_ids!"
                )
        if blocked_orig_ids is not None:
            blocked_set = {int(x) for x in blocked_orig_ids}
            check_orig = orig_ids if orig_ids is not None else (
                np.asarray(expected_orig_ids, dtype=np.int64) if expected_orig_ids is not None else None
            )
            if blocked_set and check_orig is not None:
                valid_targets = indices[valid]
                if valid_targets.size > 0:
                    leaked = {int(check_orig[j]) for j in np.unique(valid_targets).tolist()} & blocked_set
                    if leaked:
                        raise ValueError(
                            f"ZERO-LEAKAGE ABORT: {len(leaked)} blocked orig_ids found in HardNegativeTable!"
                        )
        return cls(indices=indices, cosines=cosines, valid=valid, orig_ids=orig_ids, metadata=meta)


def mine_teacher_hard_negatives(
    embeddings: np.ndarray | Mapping[str, np.ndarray],
    *,
    top_k: int = 8,
    co_listen_edges: np.ndarray | None = None,
    co_listen_adj: Mapping[int, Collection[int]] | None = None,
    user_item_csr: tuple[np.ndarray, np.ndarray] | None = None,
    extra_exclude_adj: Mapping[int, Collection[int]] | None = None,
    artist_ids: np.ndarray | None = None,
    exclude_same_artist: bool = True,
    blocked_mask: np.ndarray | None = None,
    blocked_orig_ids: Collection[int] | None = None,
    orig_ids: np.ndarray | None = None,
    head_weights: Mapping[str, float] | None = None,
    chunk_size: int = 1024,
    candidate_factor: int = 8,
    max_cosine: float = 1.0,
) -> HardNegativeTable:
    """Mine top-`K` teacher-hard negatives per catalog track `i`.

    For every anchor track `i`, selects the `top_k` highest-teacher-cosine tracks `j` satisfying:
      1. `j != i` (strict self exclusion),
      2. `(i, j)` has ZERO co-listening edge in `co_listen_edges`, `co_listen_adj`, `user_item_csr`,
         and `extra_exclude_adj`,
      3. `j` is NOT in `blocked_mask` / `blocked_orig_ids` (strict zero-leakage),
      4. `artist_ids[j] != artist_ids[i]` when `exclude_same_artist=True` and `artist_ids` provided.
    """
    K = int(top_k)
    if K <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    csize = max(1, int(chunk_size))
    cfac = max(2, int(candidate_factor))

    emb = build_multihead_teacher_embeddings(embeddings, head_weights=head_weights)
    N = int(emb.shape[0])

    art_arr: np.ndarray | None = None
    artist_to_tracks: dict[int, np.ndarray] = {}
    if artist_ids is not None:
        art_arr = np.asarray(artist_ids, dtype=np.int64)
        if art_arr.shape != (N,):
            raise ValueError(f"artist_ids must have shape ({N},), got {art_arr.shape}")
        if exclude_same_artist:
            grouped: dict[int, list[int]] = {}
            for idx_i, aid in enumerate(art_arr.tolist()):
                grouped.setdefault(aid, []).append(idx_i)
            artist_to_tracks = {aid: np.asarray(trs, dtype=np.int64) for aid, trs in grouped.items()}

    is_blocked = _resolve_blocked_mask(
        N,
        blocked_mask=blocked_mask,
        blocked_orig_ids=blocked_orig_ids,
        orig_ids=orig_ids,
    )

    adj_sets, track_to_users = _build_exclusion_structures(
        N,
        co_listen_edges=co_listen_edges,
        co_listen_adj=co_listen_adj,
        user_item_csr=user_item_csr,
        extra_exclude_adj=extra_exclude_adj,
    )

    out_idx = np.full((N, K), -1, dtype=np.int64)
    out_cos = np.zeros((N, K), dtype=np.float32)
    out_val = np.zeros((N, K), dtype=bool)
    emb_t = np.ascontiguousarray(emb.T)

    for start in range(0, N, csize):
        end = min(N, start + csize)
        sims = emb[start:end] @ emb_t  # (C, N) float32
        if bool(is_blocked.any()):
            sims[:, is_blocked] = -np.inf
        if float(max_cosine) < 1.0:
            sims[sims > float(max_cosine)] = -np.inf

        for r in range(end - start):
            i = start + r
            if is_blocked[i]:
                continue
            row = sims[r]
            row[i] = -np.inf

            nbrs = adj_sets[i]
            if nbrs:
                row[np.fromiter(nbrs, dtype=np.int64, count=len(nbrs))] = -np.inf

            if exclude_same_artist and art_arr is not None:
                same_art = artist_to_tracks.get(int(art_arr[i]))
                if same_art is not None:
                    row[same_art] = -np.inf

            users_i = track_to_users[i] if track_to_users is not None else None
            if users_i:
                # Fast path: scan top candidate_m neighbors, checking inverted user-set disjointness.
                cand_m = min(N, max(K * cfac, K + 64))
                if cand_m < N:
                    part = np.argpartition(row, N - cand_m)[N - cand_m :]
                else:
                    part = np.arange(N, dtype=np.int64)
                part = part[np.isfinite(row[part])]
                if part.size == 0:
                    continue
                order = part[np.argsort(-row[part], kind="mergesort")]
                picked: list[int] = []
                for j in order.tolist():
                    u_j = track_to_users[j]  # type: ignore[index]
                    if not u_j or users_i.isdisjoint(u_j):
                        picked.append(j)
                        if len(picked) == K:
                            break
                if len(picked) < K and cand_m < N:
                    # Fallback exact scan across all finite candidates so we never miss valid twins.
                    all_fin = np.flatnonzero(np.isfinite(row))
                    if all_fin.size > part.size:
                        full_order = all_fin[np.argsort(-row[all_fin], kind="mergesort")]
                        picked = []
                        for j in full_order.tolist():
                            u_j = track_to_users[j]  # type: ignore[index]
                            if not u_j or users_i.isdisjoint(u_j):
                                picked.append(j)
                                if len(picked) == K:
                                    break
                if picked:
                    n_p = len(picked)
                    p_arr = np.asarray(picked, dtype=np.int64)
                    out_idx[i, :n_p] = p_arr
                    out_cos[i, :n_p] = row[p_arr]
                    out_val[i, :n_p] = True
            else:
                if K < N:
                    part = np.argpartition(row, N - K)[N - K :]
                else:
                    part = np.arange(N, dtype=np.int64)
                part = part[np.isfinite(row[part])]
                if part.size == 0:
                    continue
                order = part[np.argsort(-row[part], kind="mergesort")][:K]
                n_p = int(order.size)
                out_idx[i, :n_p] = order
                out_cos[i, :n_p] = row[order]
                out_val[i, :n_p] = True

    n_valid_slots = int(out_val.sum())
    mean_cos = float(out_cos[out_val].mean()) if n_valid_slots > 0 else 0.0
    meta = {
        "n_tracks": N,
        "top_k": K,
        "exclude_same_artist": bool(exclude_same_artist and art_arr is not None),
        "n_blocked": int(is_blocked.sum()),
        "n_valid_slots": n_valid_slots,
        "n_invalid_slots": int(N * K - n_valid_slots),
        "mean_cosine": round(mean_cos, 6),
        "max_cosine": float(max_cosine),
    }
    return HardNegativeTable(
        indices=out_idx,
        cosines=out_cos,
        valid=out_val,
        orig_ids=np.asarray(orig_ids, dtype=np.int64) if orig_ids is not None else None,
        metadata=meta,
    )


def verify_hard_negative_table(
    table: HardNegativeTable,
    *,
    co_listen_edges: np.ndarray | None = None,
    co_listen_adj: Mapping[int, Collection[int]] | None = None,
    user_item_csr: tuple[np.ndarray, np.ndarray] | None = None,
    extra_exclude_adj: Mapping[int, Collection[int]] | None = None,
    artist_ids: np.ndarray | None = None,
    exclude_same_artist: bool = True,
    blocked_mask: np.ndarray | None = None,
    blocked_orig_ids: Collection[int] | None = None,
    orig_ids: np.ndarray | None = None,
) -> dict[str, int]:
    """Fail-closed invariant verifier for a mined `HardNegativeTable`."""
    N = table.n_tracks
    K = table.top_k
    adj_sets, track_to_users = _build_exclusion_structures(
        N,
        co_listen_edges=co_listen_edges,
        co_listen_adj=co_listen_adj,
        user_item_csr=user_item_csr,
        extra_exclude_adj=extra_exclude_adj,
    )
    is_blocked = _resolve_blocked_mask(
        N,
        blocked_mask=blocked_mask,
        blocked_orig_ids=blocked_orig_ids,
        orig_ids=orig_ids if orig_ids is not None else table.orig_ids,
    )
    art_arr = np.asarray(artist_ids, dtype=np.int64) if artist_ids is not None else None

    n_checked = 0
    for i in range(N):
        if is_blocked[i] and bool(table.valid[i].any()):
            raise AssertionError(f"Blocked anchor track {i} has valid hard negative entries")
        seen: set[int] = set()
        for slot in range(K):
            if not bool(table.valid[i, slot]):
                continue
            j = int(table.indices[i, slot])
            if not (0 <= j < N):
                raise AssertionError(f"Out-of-bounds hard neg index j={j} for anchor {i}")
            if j == i:
                raise AssertionError(f"Self hard negative leaked for anchor {i}")
            if j in seen:
                raise AssertionError(f"Duplicate hard negative j={j} for anchor {i}")
            seen.add(j)
            if is_blocked[j]:
                raise AssertionError(f"Blocked track j={j} leaked into hard negatives of anchor {i}")
            if j in adj_sets[i]:
                raise AssertionError(f"Co-listened pair ({i}, {j}) leaked into hard negatives")
            if track_to_users is not None and track_to_users[i] and track_to_users[j]:
                if not track_to_users[i].isdisjoint(track_to_users[j]):
                    raise AssertionError(
                        f"CSR co-listened pair ({i}, {j}) leaked into hard negatives"
                    )
            if exclude_same_artist and art_arr is not None and int(art_arr[i]) == int(art_arr[j]):
                raise AssertionError(
                    f"Same-artist pair ({i}, {j}, artist={art_arr[i]}) leaked with exclude_same_artist=True"
                )
            n_checked += 1

    return {"n_tracks": N, "top_k": K, "n_checked_slots": n_checked}


@dataclass
class WidePairTable:
    """Aligned Stage-2 co-listen pair table with popularity-temperature subsampling CDF."""

    track_a: np.ndarray  # (E,) int64 local indices
    track_b: np.ndarray  # (E,) int64 local indices
    weights: np.ndarray  # (E,) float32 positive edge weights
    sample_probs: np.ndarray  # (E,) float64 normalized sampling probabilities
    cdf: np.ndarray  # (E,) float64 monotonic CDF ending at 1.0
    pop_temp: float = 0.75
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_pairs(self) -> int:
        return int(self.track_a.shape[0])

    def sample_one(self, rng: np.random.Generator) -> tuple[int, int, float]:
        """Sample a single `(local_a, local_b, weight)` pair with random 50/50 direction swap."""
        idx = int(np.searchsorted(self.cdf, float(rng.random()), side="right"))
        if idx >= self.n_pairs:
            idx = self.n_pairs - 1
        a = int(self.track_a[idx])
        b = int(self.track_b[idx])
        w = float(self.weights[idx])
        if float(rng.random()) < 0.5:
            a, b = b, a
        return a, b, w

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch sampling of `(local_a, local_b, weights)` with random direction swap."""
        B = int(batch_size)
        u = rng.random(B)
        idx = np.searchsorted(self.cdf, u, side="right")
        np.clip(idx, 0, self.n_pairs - 1, out=idx)
        a = self.track_a[idx].copy()
        b = self.track_b[idx].copy()
        w = self.weights[idx].copy()
        swap = rng.random(B) < 0.5
        if bool(swap.any()):
            a_s = a[swap].copy()
            a[swap] = b[swap]
            b[swap] = a_s
        return a, b, w

    def edges_array(self) -> np.ndarray:
        """Return `(E, 2)` int64 array of local co-listen edges."""
        return np.stack([self.track_a, self.track_b], axis=1)

    def filter_to_allowed_locals(
        self,
        allowed_locals: set[int] | np.ndarray,
        *,
        n_tracks: int | None = None,
    ) -> WidePairTable | None:
        """Return a strictly disjoint view keeping ONLY pairs with both endpoints in `allowed_locals`."""
        if self.n_pairs == 0:
            return None
        if isinstance(allowed_locals, set):
            max_id = max(int(self.track_a.max()), int(self.track_b.max())) + 1
            allow_arr = np.zeros(max(max_id, int(n_tracks or 0)), dtype=bool)
            for li in allowed_locals:
                if 0 <= int(li) < len(allow_arr):
                    allow_arr[int(li)] = True
        else:
            al = np.asarray(allowed_locals, dtype=np.int64)
            max_id = max(int(self.track_a.max()), int(self.track_b.max()), int(al.max()) if al.size else 0) + 1
            allow_arr = np.zeros(max(max_id, int(n_tracks or 0)), dtype=bool)
            allow_arr[al[(al >= 0) & (al < len(allow_arr))]] = True
        keep = allow_arr[self.track_a] & allow_arr[self.track_b]
        if not bool(keep.any()):
            return None
        return _build_wide_pair_table(
            self.track_a[keep],
            self.track_b[keep],
            self.weights[keep],
            n_tracks=int(n_tracks) if n_tracks is not None else int(len(allow_arr)),
            pop_temp=self.pop_temp,
            extra_meta={**self.metadata, "filtered": True},
        )


def _read_raw_pair_columns(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None, np.ndarray | None]:
    """Load `(track_a, track_b, weight, index_space, orig_train_indices)` from a `.npz` or `.parquet` pair file."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            files = set(z.files)
            idx_space = (
                str(z["index_space"].item()) if "index_space" in files else None
            )
            file_orig_train_indices: np.ndarray | None = None
            if "orig_train_indices" in files:
                raw_oti = z["orig_train_indices"]
                if (
                    raw_oti.ndim != 1
                    or raw_oti.size == 0
                    or not np.issubdtype(raw_oti.dtype, np.integer)
                    or raw_oti.dtype == np.bool_
                ):
                    raise ValueError(
                        f"Malformed orig_train_indices in {path}: expected non-empty 1D integer array, "
                        f"got shape={raw_oti.shape} dtype={raw_oti.dtype}"
                    )
                file_orig_train_indices = raw_oti.astype(np.int64, copy=False)
                if int(file_orig_train_indices.min()) < 0:
                    raise ValueError(
                        f"Malformed orig_train_indices in {path}: negative index "
                        f"min={int(file_orig_train_indices.min())}; failing closed"
                    )
                if len(np.unique(file_orig_train_indices)) != len(file_orig_train_indices):
                    raise ValueError(
                        f"Malformed orig_train_indices in {path}: duplicate orig indices detected; failing closed"
                    )
            if "track_a" in files and "track_b" in files:
                ta = z["track_a"].astype(np.int64)
                tb = z["track_b"].astype(np.int64)
            elif "orig_a" in files and "orig_b" in files:
                ta = z["orig_a"].astype(np.int64)
                tb = z["orig_b"].astype(np.int64)
            elif "pairs" in files:
                pairs = z["pairs"].astype(np.int64)
                if pairs.ndim != 2 or pairs.shape[1] != 2:
                    raise ValueError(f"Expected pairs shape (E, 2) in {path}, got {pairs.shape}")
                ta = pairs[:, 0]
                tb = pairs[:, 1]
            else:
                raise ValueError(
                    f"Unsupported .npz pair schema in {path}: expected (track_a, track_b) or pairs, got {sorted(files)}"
                )
            if "weight" in files:
                tw = z["weight"].astype(np.float32)
            elif "weights" in files:
                tw = z["weights"].astype(np.float32)
            else:
                tw = np.ones(len(ta), dtype=np.float32)
            return ta, tb, tw, idx_space, file_orig_train_indices

    if suffix == ".parquet":
        cols_dict: dict[str, np.ndarray] | None = None
        last_err: Exception | None = None
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            tbl = pq.read_table(path)
            cols_dict = {name: tbl[name].to_numpy() for name in tbl.column_names}
        except ImportError as exc:
            last_err = exc
        if cols_dict is None:
            try:
                import pandas as pd  # type: ignore[import-not-found]

                df = pd.read_parquet(path)
                cols_dict = {str(c): df[c].to_numpy() for c in df.columns}
            except ImportError as exc:
                last_err = exc
        if cols_dict is None:
            try:
                import polars as pl  # type: ignore[import-not-found]

                df_pl = pl.read_parquet(path)
                cols_dict = {str(c): df_pl[c].to_numpy() for c in df_pl.columns}
            except ImportError as exc:
                last_err = exc
        if cols_dict is None:
            raise ImportError(
                f"Cannot read parquet pair file {path}: install pyarrow, pandas, or polars"
            ) from last_err

        if "track_a" in cols_dict and "track_b" in cols_dict:
            ta = np.asarray(cols_dict["track_a"], dtype=np.int64)
            tb = np.asarray(cols_dict["track_b"], dtype=np.int64)
        elif "orig_a" in cols_dict and "orig_b" in cols_dict:
            ta = np.asarray(cols_dict["orig_a"], dtype=np.int64)
            tb = np.asarray(cols_dict["orig_b"], dtype=np.int64)
        elif "item_a" in cols_dict and "item_b" in cols_dict:
            ta = np.asarray(cols_dict["item_a"], dtype=np.int64)
            tb = np.asarray(cols_dict["item_b"], dtype=np.int64)
        else:
            raise ValueError(
                f"Unsupported .parquet pair schema in {path}: expected (track_a, track_b), got {sorted(cols_dict)}"
            )
        if "weight" in cols_dict:
            tw = np.asarray(cols_dict["weight"], dtype=np.float32)
        elif "weights" in cols_dict:
            tw = np.asarray(cols_dict["weights"], dtype=np.float32)
        else:
            tw = np.ones(len(ta), dtype=np.float32)
        return ta, tb, tw, None, None

    raise ValueError(f"Unsupported wide pair file extension {suffix!r} for {path}; expected .npz or .parquet")


def _build_wide_pair_table(
    local_a: np.ndarray,
    local_b: np.ndarray,
    weights: np.ndarray,
    *,
    n_tracks: int,
    pop_temp: float,
    extra_meta: dict[str, Any] | None = None,
) -> WidePairTable:
    pt = float(pop_temp)
    if not math.isfinite(pt) or not (0.0 <= pt <= 1.0):
        raise ValueError(f"pop_temp must be finite and in [0.0, 1.0], got {pop_temp}")
    if len(local_a) == 0:
        raise ValueError("No valid wide co-listen pairs remained after alignment & filtering")

    w64 = np.asarray(weights, dtype=np.float64)
    if pt < 1.0:
        # Compute per-track weighted degree over kept pairs and dampen hubs by (deg_a * deg_b)^(0.5 * (pop_temp - 1)).
        # For uniform edge weights, total mass on a track of degree D scales as D * D^(pop_temp - 1) = D^pop_temp.
        deg = np.zeros(max(int(n_tracks), int(max(local_a.max(), local_b.max())) + 1), dtype=np.float64)
        np.add.at(deg, local_a, w64)
        np.add.at(deg, local_b, w64)
        deg = np.maximum(deg, 1e-8)
        exp = 0.5 * (pt - 1.0)
        adj_w = w64 * np.power(deg[local_a], exp) * np.power(deg[local_b], exp)
    else:
        adj_w = w64

    total = float(adj_w.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Wide pair sampling weights summed to non-positive or non-finite value")
    probs = adj_w / total
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0

    meta = dict(extra_meta or {})
    meta.update(
        {
            "n_pairs": int(len(local_a)),
            "pop_temp": pt,
            "n_unique_tracks": int(len(np.unique(np.concatenate([local_a, local_b])))),
        }
    )
    return WidePairTable(
        track_a=np.asarray(local_a, dtype=np.int64),
        track_b=np.asarray(local_b, dtype=np.int64),
        weights=np.asarray(weights, dtype=np.float32),
        sample_probs=probs,
        cdf=cdf,
        pop_temp=pt,
        metadata=meta,
    )


def load_wide_stage2_pairs(
    path: str | Path,
    *,
    orig_to_local: Mapping[int, int] | None = None,
    n_tracks: int | None = None,
    local_artist_id: np.ndarray | None = None,
    blocked_orig_ids: Collection[int] | None = None,
    exclude_same_artist_pos: bool = True,
    pop_temp: float = 0.75,
    index_space: str = "auto",
) -> WidePairTable:
    """Load expanded ListenBrainz co-listen pairs (`.npz` / `.parquet`) with strict alignment.

    Maps catalog `orig_idx` through `orig_to_local` (never wraps via `% n_tracks`!), drops self-pairs,
    blocked IDs, unaligned tracks, non-positive/non-finite weights, and optional same-artist positives,
    then builds a popularity-temperature subsampling CDF (`pop_temp` in `[0.0, 1.0]`).
    """
    p = Path(path)
    ta_raw, tb_raw, tw_raw, file_idx_space, file_orig_train_indices = _read_raw_pair_columns(p)
    if ta_raw.ndim != 1 or tb_raw.ndim != 1 or tw_raw.ndim != 1:
        raise ValueError(
            f"Wide pair columns must be 1D, got track_a={ta_raw.shape}, track_b={tb_raw.shape}, weight={tw_raw.shape}"
        )
    if not (len(ta_raw) == len(tb_raw) == len(tw_raw)):
        raise ValueError(
            f"Wide pair column length mismatch: {len(ta_raw)} vs {len(tb_raw)} vs {len(tw_raw)}"
        )
    if len(ta_raw) == 0:
        raise ValueError(f"Wide pair file {p} is empty")
    if not bool(np.isfinite(tw_raw).all()):
        raise ValueError(f"Wide pair file {p} contains NaN/Inf weights; failing closed")

    if index_space not in ("auto", "orig", "local"):
        raise ValueError(f"index_space must be 'auto', 'orig', or 'local', got {index_space!r}")
    if file_idx_space is not None and file_idx_space not in ("orig", "local"):
        raise ValueError(
            f"Wide pair file {p} has unsupported index_space={file_idx_space!r}; expected 'orig' or 'local'"
        )

    remapped_via_orig_train_indices = False
    if file_orig_train_indices is not None:
        if file_idx_space == "orig":
            if index_space == "local":
                raise ValueError(
                    f"Wide pair file {p} declares index_space='orig', which conflicts with caller index_space='local'"
                )
            # File explicitly declares pairs are already in orig space; fail closed if any endpoint is absent
            # from orig_train_indices (prevents silently treating local indices as orig).
            max_oti = int(file_orig_train_indices.max())
            if max_oti < 2_000_000:
                present = np.zeros(max_oti + 1, dtype=bool)
                present[file_orig_train_indices] = True
                ok_bounds = (
                    (ta_raw >= 0) & (ta_raw <= max_oti) & (tb_raw >= 0) & (tb_raw <= max_oti)
                )
                compat = bool(
                    ok_bounds.all() and present[ta_raw].all() and present[tb_raw].all()
                )
            else:
                compat = bool(
                    np.isin(ta_raw, file_orig_train_indices).all()
                    and np.isin(tb_raw, file_orig_train_indices).all()
                )
            if not compat:
                raise ValueError(
                    f"Wide pair file {p} declares index_space='orig' with orig_train_indices, "
                    "but contains pair endpoints absent from orig_train_indices; failing closed"
                )
            eff_space = "orig"
        else:
            if index_space == "orig":
                raise ValueError(
                    f"Wide pair file {p} carries orig_train_indices (file index_space={file_idx_space!r}), "
                    "which is incompatible with explicit index_space='orig'; "
                    "pass index_space='auto' to remap pairs through orig_train_indices into orig space first"
                )
            n_oti = int(len(file_orig_train_indices))
            min_idx = int(min(ta_raw.min(), tb_raw.min()))
            max_idx = int(max(ta_raw.max(), tb_raw.max()))
            if min_idx < 0 or max_idx >= n_oti:
                raise ValueError(
                    f"Wide pair file {p} has pair indices outside [0, len(orig_train_indices)={n_oti}): "
                    f"min={min_idx}, max={max_idx}; failing closed"
                )
            if index_space == "local" or (file_idx_space == "local" and orig_to_local is None):
                eff_space = "local"
            else:
                ta_raw = file_orig_train_indices[ta_raw]
                tb_raw = file_orig_train_indices[tb_raw]
                remapped_via_orig_train_indices = True
                eff_space = "orig"
    else:
        eff_space = index_space
        if eff_space == "auto":
            eff_space = file_idx_space if file_idx_space in ("orig", "local") else (
                "orig" if orig_to_local is not None else "local"
            )

    blocked_set = {int(x) for x in (blocked_orig_ids or ())}
    n_raw = int(len(ta_raw))
    n_dropped_unaligned = 0
    n_dropped_blocked = 0
    n_dropped_self = 0
    n_dropped_nonpos = 0

    if eff_space == "orig":
        if orig_to_local is None:
            raise ValueError("orig_to_local is required when index_space == 'orig'")
        in_n = int(n_tracks) if n_tracks is not None else (max(orig_to_local.values()) + 1 if orig_to_local else 0)
        # Fast vectorized lookup when orig_idx range is reasonable, otherwise dict lookup.
        max_orig = max(orig_to_local.keys()) if orig_to_local else -1
        min_orig = min(orig_to_local.keys()) if orig_to_local else 0
        if min_orig >= 0 and max_orig < 2_000_000:
            lut = np.full(max_orig + 1, -1, dtype=np.int64)
            for oi, li in orig_to_local.items():
                if oi not in blocked_set:
                    lut[int(oi)] = int(li)
            in_bounds = (ta_raw >= 0) & (ta_raw <= max_orig) & (tb_raw >= 0) & (tb_raw <= max_orig)
            if blocked_set:
                # Track blocked count explicitly for metadata.
                b_arr = np.zeros(max_orig + 1, dtype=bool)
                for bo in blocked_set:
                    if 0 <= bo <= max_orig:
                        b_arr[bo] = True
                is_blk = np.zeros(n_raw, dtype=bool)
                is_blk[in_bounds] = b_arr[ta_raw[in_bounds]] | b_arr[tb_raw[in_bounds]]
                n_dropped_blocked = int(is_blk.sum())
            la_all = np.full(n_raw, -1, dtype=np.int64)
            lb_all = np.full(n_raw, -1, dtype=np.int64)
            la_all[in_bounds] = lut[ta_raw[in_bounds]]
            lb_all[in_bounds] = lut[tb_raw[in_bounds]]
            valid_align = (la_all >= 0) & (lb_all >= 0)
            n_dropped_unaligned = int((~valid_align).sum()) - n_dropped_blocked
            la = la_all[valid_align]
            lb = lb_all[valid_align]
            lw = tw_raw[valid_align]
        else:
            la_list: list[int] = []
            lb_list: list[int] = []
            lw_list: list[float] = []
            for oa, ob, wv in zip(ta_raw.tolist(), tb_raw.tolist(), tw_raw.tolist()):
                if oa in blocked_set or ob in blocked_set:
                    n_dropped_blocked += 1
                    continue
                li_a = orig_to_local.get(oa)
                li_b = orig_to_local.get(ob)
                if li_a is None or li_b is None:
                    n_dropped_unaligned += 1
                    continue
                la_list.append(li_a)
                lb_list.append(li_b)
                lw_list.append(wv)
            la = np.asarray(la_list, dtype=np.int64)
            lb = np.asarray(lb_list, dtype=np.int64)
            lw = np.asarray(lw_list, dtype=np.float32)
    else:
        in_n = int(n_tracks) if n_tracks is not None else int(max(ta_raw.max(), tb_raw.max()) + 1)
        valid_rng = (ta_raw >= 0) & (ta_raw < in_n) & (tb_raw >= 0) & (tb_raw < in_n)
        n_dropped_unaligned = int((~valid_rng).sum())
        la = ta_raw[valid_rng]
        lb = tb_raw[valid_rng]
        lw = tw_raw[valid_rng]

    # Drop self-pairs and non-positive weights
    not_self = la != lb
    n_dropped_self = int((~not_self).sum())
    pos_w = lw > 0.0
    n_dropped_nonpos = int((not_self & (~pos_w)).sum())
    keep = not_self & pos_w
    la = la[keep]
    lb = lb[keep]
    lw = lw[keep]

    n_dropped_same_artist = 0
    if exclude_same_artist_pos and local_artist_id is not None and len(la) > 0:
        art = np.asarray(local_artist_id, dtype=np.int64)
        diff_art = art[la] != art[lb]
        n_dropped_same_artist = int((~diff_art).sum())
        la = la[diff_art]
        lb = lb[diff_art]
        lw = lw[diff_art]

    return _build_wide_pair_table(
        la,
        lb,
        lw,
        n_tracks=in_n,
        pop_temp=pop_temp,
        extra_meta={
            "source_path": str(p),
            "index_space": eff_space,
            "remapped_via_orig_train_indices": remapped_via_orig_train_indices,
            "n_raw_pairs": n_raw,
            "n_dropped_blocked": n_dropped_blocked,
            "n_dropped_unaligned": max(0, n_dropped_unaligned),
            "n_dropped_self": n_dropped_self,
            "n_dropped_nonpos": n_dropped_nonpos,
            "n_dropped_same_artist": n_dropped_same_artist,
        },
    )


__all__ = [
    "HardNegativeTable",
    "WidePairTable",
    "build_multihead_teacher_embeddings",
    "load_wide_stage2_pairs",
    "mine_teacher_hard_negatives",
    "verify_hard_negative_table",
]
