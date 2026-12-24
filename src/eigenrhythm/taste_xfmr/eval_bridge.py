"""Apples-to-Apples Local Eval Bridge for `#581` `UserTasteTransformer` on `bench_p6` and `ug1k`.

Evaluates a trained `TasteXfmr` checkpoint directly on the exact same frozen splits as:
  - `src/eigenrhythm/bench/v2_suite.py` (`encoder_v2` Pure-Audio, Stage-1 Cold, and `STRM` Stage-2), and
  - `data/phase8_wave2/results_unified_wave2a.json` (4-teacher `W2A` ensemble).

Protocols & invariants:
  1. **Zero leakage**: softmax temperature `tau` is calibrated strictly on disjoint validation users
     (`bench_p6`: 600 users from `ext_lb_train_40k.npz` `seed=9001`; `ug1k`: disjoint external LB val
     users from `external_lb_underground.npz`); never tuned on test users.
  2. **Read-only datasets**: opens `corpus.sqlite` strictly with `mode=ro` and never mutates any
     benchmark SQLite database, `.npz` pack, or `results_*.json`.
  3. **Regime separation**: evaluates both **`0%-CF`** (`cf_emb` stripped/zeroed, pure audio only)
     and **`S1+CF`** (all 8 `encoder_v2.2` acoustic heads including `acoustic_mrl_emb` + `cf_emb`).
  4. **Full metric parity + null-sanity**: reports `bits_per_play`, `bits_saved_vs_uniform`,
     `bits_saved_vs_pop`, `NDCG@20` (`cap=2` and `cap=None` peak), `Hit@20`, `Recall@100`, `MRR`,
     `ROC-AUC` (exact midpoint tie-breaking), `r6_ndcg@20`, `ultra_underground_ndcg@20`,
     `indie_underground_ndcg@20`, `latency_ms`, and 3-permutation null sanity checks.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.device import amp_device_type
from eigenrhythm.bench.eval_harness import (
    calibrate_softmax_temperature,
    compute_bits_per_play_metrics,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.stage1_contract import (
    extract_checkpoint_model_cfg,
    score_user_candidates_fp32,
)
from eigenrhythm.taste_xfmr.train import (
    CatalogAudioStore,
    assert_state_dict_finite,
    compute_null_safe_ranking_metrics,
)


def load_tastexfmr_from_checkpoint(
    ckpt_path: str | Path,
    *,
    use_ema: bool = True,
    device: str | torch.device = "cpu",
) -> UserTasteTransformer:
    """Load a `UserTasteTransformer` checkpoint (optionally applying EMA weights) with finite-weight checks."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"TasteXfmr checkpoint not found: {p}")
    dev = torch.device(device)
    ckpt = torch.load(p, map_location=dev, weights_only=False)
    cfg_dict = extract_checkpoint_model_cfg(ckpt)
    mcfg = TasteXfmrConfig(**cfg_dict)
    model = UserTasteTransformer(mcfg).to(dev)
    model.assert_no_item_id_tables()

    state = ckpt["model_state"]
    if use_ema and isinstance(ckpt.get("ema_state"), dict) and isinstance(ckpt["ema_state"].get("shadow"), dict):
        shadow = ckpt["ema_state"]["shadow"]
        assert_state_dict_finite(shadow, label="ema_state.shadow")
        cur_sd = model.state_dict()
        merged = {
            k: shadow[k].to(device=cur_sd[k].device, dtype=cur_sd[k].dtype) if k in shadow else cur_sd[k]
            for k in cur_sd
        }
        model.load_state_dict(merged)
    else:
        assert_state_dict_finite(state, label="model_state")
        model.load_state_dict(state)

    model.eval()
    return model


@torch.no_grad()
def encode_catalog_sections(
    model: UserTasteTransformer,
    catalog_store: CatalogAudioStore,
    *,
    include_cf: bool = True,
    chunk_size: int = 512,
    device: str | torch.device = "cpu",
    use_bf16: bool = False,
    device_catalog: TrackAudioFeatures | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Encode all `N_catalog` tracks once into `(N_catalog, K, d_section)` tokens.

    When `raw_model.aspect_head is not None` (Wave-0 `n_aspects > 0`), returns
    `(cand_sections, cand_aspects)` so `score_candidate_sections` never drops `aspect_head`.
    """
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.eval()
    dev = torch.device(device)
    has_aspects = getattr(raw_model, "aspect_head", None) is not None
    n_items = (
        int(device_catalog.stream_compact.shape[0])
        if device_catalog is not None
        else catalog_store.n_items
    )
    step = max(1, int(chunk_size))
    amp_ctx = (
        torch.amp.autocast(device_type=amp_device_type(dev), dtype=torch.bfloat16)
        if use_bf16 and dev.type in ("cuda", "tpu", "xla", "cpu")
        else nullcontext()
    )
    chunks: list[torch.Tensor] = []
    aspect_chunks: list[torch.Tensor] = []
    for start in range(0, n_items, step):
        end = min(start + step, n_items)
        if device_catalog is not None:
            idx_t = torch.arange(start, end, dtype=torch.int32, device=device_catalog.stream_compact.device)
            audio = device_catalog.gather_leading(idx_t)
            if not include_cf:
                audio = audio.with_cf_zeroed()
            if audio.stream_compact.device != dev:
                audio = audio.to(device=dev)
        else:
            idx = np.arange(start, end, dtype=np.int64)
            audio = catalog_store.gather(idx, include_cf=include_cf).to(device=dev)
        with amp_ctx:
            if has_aspects:
                sec, asp = raw_model.encode_candidates(audio, return_aspects=True)
                chunks.append(sec.float())
                aspect_chunks.append(asp.float())
            else:
                sec = raw_model.encode_candidates(audio)
                chunks.append(sec.float())
    cat_sec = torch.cat(chunks, dim=0)
    if has_aspects:
        return cat_sec, torch.cat(aspect_chunks, dim=0)
    return cat_sec


@torch.no_grad()
def score_user_histories_with_tastexfmr(
    model: UserTasteTransformer,
    catalog_store: CatalogAudioStore,
    user_histories: Sequence[tuple[Sequence[int], Sequence[float] | None]],
    *,
    include_cf: bool = True,
    hist_len: int = 64,
    batch_size: int = 64,
    cand_chunk_size: int = 2048,
    device: str | torch.device = "cpu",
    use_bf16: bool = False,
    device_catalog: TrackAudioFeatures | None = None,
) -> tuple[np.ndarray, float]:
    """Score full catalog `(N_users, N_catalog)` for a list of `(item_indices, play_counts)` histories.

    Args:
      model: Trained `UserTasteTransformer`.
      catalog_store: `CatalogAudioStore` aligned to `[0..N_catalog-1]`.
      user_histories: Sequence of `(items, plays_or_none)` per user (chronological or play-weighted).
      include_cf: `False` enforces strict `0%-CF` mode (`cf_emb=None`); `True` uses `S1+CF`.
      hist_len: Max history length `T` per user (takes most recent `T` tracks).

    Returns:
      `(scores, latency_ms_per_user)` where `scores` is fp32 `(N_users, N_catalog)`.
    """
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.eval()
    dev = torch.device(device)
    n_users = len(user_histories)
    n_items = catalog_store.n_items
    if device_catalog is not None and int(device_catalog.stream_compact.shape[0]) != n_items:
        raise ValueError(
            f"device_catalog length ({int(device_catalog.stream_compact.shape[0])}) != "
            f"catalog_store.n_items ({n_items})"
        )
    if n_users == 0:
        return np.zeros((0, n_items), dtype=np.float32), 0.0

    encoded_cat = encode_catalog_sections(
        raw_model,
        catalog_store,
        include_cf=include_cf,
        device=dev,
        use_bf16=use_bf16,
        device_catalog=device_catalog,
    )
    if isinstance(encoded_cat, tuple):
        cand_sections, cand_aspects = encoded_cat
    else:
        cand_sections, cand_aspects = encoded_cat, None

    T = max(1, int(hist_len))
    bs = max(1, int(batch_size))
    c_chunk = max(1, int(cand_chunk_size))
    scores_out = np.zeros((n_users, n_items), dtype=np.float32)

    amp_ctx = (
        torch.amp.autocast(device_type=amp_device_type(dev), dtype=torch.bfloat16)
        if use_bf16 and dev.type in ("cuda", "tpu", "xla", "cpu")
        else nullcontext()
    )

    t0 = time.perf_counter()
    for u_start in range(0, n_users, bs):
        u_end = min(u_start + bs, n_users)
        cur_b = u_end - u_start

        h_items = np.zeros((cur_b, T), dtype=np.int64)
        h_comp = np.zeros((cur_b, T), dtype=np.float32)
        h_plays = np.zeros((cur_b, T), dtype=np.float32)
        h_rec = np.zeros((cur_b, T), dtype=np.float32)
        h_dt = np.zeros((cur_b, T), dtype=np.float32)
        h_sb = np.zeros((cur_b, T), dtype=np.float32)
        h_mask = np.zeros((cur_b, T), dtype=np.bool_)

        for row_i, u_idx in enumerate(range(u_start, u_end)):
            raw_it, raw_pl = user_histories[u_idx]
            it_arr = np.asarray(raw_it, dtype=np.int64)
            if raw_pl is None:
                pl_arr = np.ones(len(it_arr), dtype=np.float32)
            else:
                pl_arr = np.asarray(raw_pl, dtype=np.float32)
            valid = (it_arr >= 0) & (it_arr < n_items)
            it_arr = it_arr[valid]
            pl_arr = pl_arr[valid]
            if raw_pl is not None and len(it_arr) > 0:
                # Count-only CSR histories are often sorted by track_id rather than time;
                # apply consistent ordering across ALL lengths (<= T and > T): ascending play count
                # (highest-play anchors most-recent) with deterministic item-hash tie-breaking so
                # there is neither a length-T ordering cliff nor raw track_id order bias.
                u_it = it_arr.astype(np.uint64)
                tie_key = (
                    (u_it * np.uint64(6364136223846793005) + np.uint64(1442695040888963407))
                    ^ (u_it >> np.uint64(17))
                )
                order = np.lexsort((tie_key, pl_arr))
                if len(order) > T:
                    order = order[-T:]
                it_arr = it_arr[order]
                pl_arr = pl_arr[order]
            elif len(it_arr) > T:
                it_arr = it_arr[-T:]
                pl_arr = pl_arr[-T:]
            n_h = len(it_arr)
            if n_h > 0:
                h_items[row_i, :n_h] = it_arr
                h_plays[row_i, :n_h] = np.clip(pl_arr, 1.0, 1e4)
                # Count-only completion prior matching data_packer.py
                h_comp[row_i, :n_h] = np.clip(0.68 + 0.12 * np.log1p(h_plays[row_i, :n_h]), 0.70, 1.0)
                # Monotonic recency & inter-play delta (240s per step)
                h_rec[row_i, :n_h] = np.arange(n_h, 0, -1, dtype=np.float32) * 240.0
                h_dt[row_i, :n_h] = 240.0
                h_dt[row_i, 0] = 0.0
                h_sb[row_i, 0] = 1.0
                h_mask[row_i, :n_h] = True

        if device_catalog is not None:
            h_idx_t = torch.from_numpy(h_items.astype(np.int32)).to(device=device_catalog.stream_compact.device)
            hist_audio = device_catalog.gather_leading(h_idx_t)
            if not include_cf:
                hist_audio = hist_audio.with_cf_zeroed()
            if hist_audio.stream_compact.device != dev:
                hist_audio = hist_audio.to(device=dev)
        else:
            hist_audio = catalog_store.gather(h_items, include_cf=include_cf).to(device=dev)
        hist_eng = ImplicitEngagement(
            completion_ratio=torch.from_numpy(h_comp).to(dev),
            play_count=torch.from_numpy(h_plays).to(dev),
            recency_sec=torch.from_numpy(h_rec).to(dev),
            delta_prev_sec=torch.from_numpy(h_dt).to(dev),
            session_boundary=torch.from_numpy(h_sb).to(dev),
        )
        hist_mask_t = torch.from_numpy(h_mask).to(dev)

        with amp_ctx:
            user_state = raw_model.encode_user_state(hist_audio, hist_eng, hist_mask_t)
            for c_start in range(0, n_items, c_chunk):
                c_end = min(c_start + c_chunk, n_items)
                scored = score_user_candidates_fp32(
                    raw_model,
                    user_state,
                    cand_sections[c_start:c_end],
                    cand_aspects=(cand_aspects[c_start:c_end] if cand_aspects is not None else None),
                    apply_temperature=True,
                )
                scores_out[u_start:u_end, c_start:c_end] = scored["logits"].float().cpu().numpy()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return scores_out, float(elapsed_ms / max(n_users, 1))


def _rank_top_artist_capped_tie_safe(
    scores_row: np.ndarray,
    cand_indices: np.ndarray,
    artist_ids: np.ndarray,
    *,
    top_k: int = 100,
    cap: int | None = 2,
    rng: np.random.Generator,
) -> np.ndarray:
    """Rank `cand_indices` descending with random tie-break and optional max `cap` tracks per artist."""
    sc = np.asarray(scores_row[cand_indices], dtype=np.float64)
    n = len(cand_indices)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    # Random tie-break prevents collapsed constant/zero scores from leaking catalog insertion order
    order = np.lexsort((rng.random(n), -sc))
    ranked_all = cand_indices[order]
    if cap is None:
        return ranked_all[:top_k]
    counts: dict[int, int] = {}
    picked: list[int] = []
    cap_i = int(cap)
    for item in ranked_all:
        aid = int(artist_ids[int(item)])
        c = counts.get(aid, 0)
        if c < cap_i:
            counts[aid] = c + 1
            picked.append(int(item))
            if len(picked) >= top_k:
                break
    return np.asarray(picked, dtype=np.int64)


def _compute_capped_ranking_metrics(
    scores: np.ndarray,
    cand_masks: np.ndarray,
    pos_masks: np.ndarray,
    artist_ids: np.ndarray,
    *,
    cap: int | None = 2,
    pop_prior: np.ndarray | None = None,
    hist_items_list: Sequence[np.ndarray] | None = None,
    seed: int = 2026,
) -> dict[str, float]:
    """Compute artist-capped (or peak `cap=None`) ranking, novelty, artist-diversity, and repeat diagnostics."""
    rng = np.random.default_rng(int(seed))
    ndcg20, hit20, rec100, mrr = [], [], [], []
    uniq_arts20: list[float] = []
    art_ent20: list[float] = []
    inv_pop_nov20: list[float] = []
    long_tail20: list[float] = []
    repeat20: list[float] = []
    seen_top20_items: set[int] = set()

    n_u, n_cat = scores.shape
    pop_vec: np.ndarray | None = None
    lt_mask: np.ndarray | None = None
    if pop_prior is not None and len(pop_prior) == n_cat:
        pp = np.asarray(pop_prior, dtype=np.float64)
        pp = np.where(np.isfinite(pp) & (pp >= 0.0), pp, 0.0)
        tot = float(pp.sum())
        if tot > 0.0:
            pop_vec = (pp + 1e-6) / (tot + 1e-6 * n_cat)
            # Bottom 50% of positive-count items (or median pop) defines long-tail novelty slice
            med = float(np.median(pop_vec))
            lt_mask = pop_vec <= med

    for u in range(n_u):
        cm = cand_masks[u]
        pm = pos_masks[u] & cm
        tgts = set(int(i) for i in np.flatnonzero(pm))
        if not tgts:
            continue
        c_idx = np.flatnonzero(cm)
        ranked = _rank_top_artist_capped_tie_safe(
            scores[u], c_idx, artist_ids, top_k=100, cap=cap, rng=rng
        )
        top20 = ranked[:20]
        # NDCG@20
        dcg = 0.0
        for rank_i, it in enumerate(top20):
            if int(it) in tgts:
                dcg += 1.0 / math.log2(rank_i + 2.0)
        ideal_k = min(len(tgts), 20)
        idcg = sum(1.0 / math.log2(i + 2.0) for i in range(ideal_k))
        ndcg20.append(dcg / idcg if idcg > 0 else 0.0)
        hit20.append(1.0 if any(int(it) in tgts for it in top20) else 0.0)
        rec100.append(sum(1 for it in ranked if int(it) in tgts) / float(len(tgts)))
        rr = 0.0
        for rank_i, it in enumerate(ranked):
            if int(it) in tgts:
                rr = 1.0 / float(rank_i + 1)
                break
        mrr.append(rr)

        if len(top20) > 0:
            for it in top20:
                seen_top20_items.add(int(it))
            a_top = [int(artist_ids[int(it)]) for it in top20]
            a_counts: dict[int, int] = {}
            for a in a_top:
                a_counts[a] = a_counts.get(a, 0) + 1
            uniq_arts20.append(float(len(a_counts)))
            ent = 0.0
            denom = float(len(a_top))
            for c in a_counts.values():
                p_a = c / denom
                ent -= p_a * math.log2(p_a)
            art_ent20.append(ent)
            if pop_vec is not None:
                # Self-information novelty: -log2(p(item)), higher = rarer / more novel
                inv_pop_nov20.append(float(np.mean(-np.log2(np.clip(pop_vec[top20], 1e-12, 1.0)))))
                if lt_mask is not None:
                    long_tail20.append(float(np.mean(lt_mask[top20])))
            if hist_items_list is not None and u < len(hist_items_list):
                h_set = set(int(x) for x in np.asarray(hist_items_list[u]).tolist())
                repeat20.append(sum(1 for it in top20 if int(it) in h_set) / float(len(top20)))

    out = {
        "ndcg@20": float(np.mean(ndcg20)) if ndcg20 else 0.0,
        "hit@20": float(np.mean(hit20)) if hit20 else 0.0,
        "recall@100": float(np.mean(rec100)) if rec100 else 0.0,
        "mrr": float(np.mean(mrr)) if mrr else 0.0,
        "unique_artists@20": float(np.mean(uniq_arts20)) if uniq_arts20 else 0.0,
        "artist_entropy@20": float(np.mean(art_ent20)) if art_ent20 else 0.0,
        "coverage@20": float(len(seen_top20_items) / max(n_cat, 1)),
    }
    if inv_pop_nov20:
        out["novelty_self_info@20"] = float(np.mean(inv_pop_nov20))
    if long_tail20:
        out["long_tail_frac@20"] = float(np.mean(long_tail20))
    if repeat20:
        out["repeat_rate@20"] = float(np.mean(repeat20))
    return out


def evaluate_scores_apples_to_apples(
    *,
    val_scores: np.ndarray,
    val_pos_mask: np.ndarray,
    val_cand_mask: np.ndarray,
    test_scores: np.ndarray,
    test_pos_mask: np.ndarray,
    test_cand_mask: np.ndarray,
    track_artist_id: np.ndarray,
    pop_prior: np.ndarray | None = None,
    r6_scores: np.ndarray | None = None,
    r6_pos_mask: np.ndarray | None = None,
    r6_cand_mask: np.ndarray | None = None,
    ultra_user_mask: np.ndarray | None = None,
    indie_user_mask: np.ndarray | None = None,
    ultra_item_mask: np.ndarray | None = None,
    test_hist_items: Sequence[np.ndarray] | None = None,
    latency_ms: float | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Full apples-to-apples evaluation (disjoint-val calibrated `bits_per_play`, `NDCG@20`, `Hit@20`, `Recall@100`, `MRR`, `ROC-AUC`)."""
    val_sc = np.asarray(val_scores, dtype=np.float64)
    test_sc = np.asarray(test_scores, dtype=np.float64)
    val_pm = np.asarray(val_pos_mask, dtype=bool)
    val_cm = np.asarray(val_cand_mask, dtype=bool)
    test_pm = np.asarray(test_pos_mask, dtype=bool)
    test_cm = np.asarray(test_cand_mask, dtype=bool)
    arts = np.asarray(track_artist_id, dtype=np.int64)

    # Fail-closed NaN/Inf check on both val and test valid candidates
    val_nonfinite = val_sc[val_cm].size > 0 and not bool(np.all(np.isfinite(val_sc[val_cm])))
    test_nonfinite = test_sc[test_cm].size > 0 and not bool(np.all(np.isfinite(test_sc[test_cm])))
    if val_nonfinite or test_nonfinite:
        return {
            "nonfinite_logits": True,
            "bits_per_play": float("inf"),
            "bits_saved_vs_uniform": float("-inf"),
            "bits_saved_vs_pop": float("-inf"),
            "val_tau": float("nan"),
            "ndcg@20_cap2": 0.0,
            "hit@20_cap2": 0.0,
            "recall@100_cap2": 0.0,
            "mrr_cap2": 0.0,
            "ndcg@20_peak": 0.0,
            "hit@20_peak": 0.0,
            "recall@100_peak": 0.0,
            "mrr_peak": 0.0,
            "roc_auc": 0.5,
            "beats_null": False,
            "latency_ms": float(latency_ms) if latency_ms is not None else None,
        }

    # 1. Calibrate softmax temperature strictly on disjoint validation users
    cal = calibrate_softmax_temperature(val_sc, val_pm, val_cm)
    tau = float(cal["tau"])
    pop_vec = None
    if pop_prior is not None:
        pp = np.asarray(pop_prior, dtype=np.float64) + 1e-6
        pop_vec = pp / float(pp.sum())
    bpp = compute_bits_per_play_metrics(test_sc, test_pm, test_cm, tau=tau, pop_prior=pop_vec)

    # 2. Exact null-safe peak ranking metrics (exact midpoint ROC-AUC + exact tie-group expectation)
    peak_exact = compute_null_safe_ranking_metrics(test_sc, test_pm, test_cm)

    # 3. Artist-capped (cap=2) & peak (cap=None) ranking + novelty/diversity diagnostics
    cap2_m = _compute_capped_ranking_metrics(
        test_sc, test_cm, test_pm, arts, cap=2, pop_prior=pop_prior, hist_items_list=test_hist_items, seed=seed
    )
    peak_diag = _compute_capped_ranking_metrics(
        test_sc, test_cm, test_pm, arts, cap=None, pop_prior=pop_prior, hist_items_list=test_hist_items, seed=seed
    )

    # 4. 3-permutation null sanity check
    rng_null = np.random.default_rng(int(seed) + 777)
    null_ndcgs: list[float] = []
    n_test = test_sc.shape[0]
    for p_i in range(3):
        perm = rng_null.permutation(n_test) if n_test > 1 else np.arange(n_test)
        nm = _compute_capped_ranking_metrics(test_sc[perm], test_cm, test_pm, arts, cap=2, seed=seed + 100 + p_i)
        null_ndcgs.append(nm["ndcg@20"])
    null_mean = float(np.mean(null_ndcgs)) if null_ndcgs else 0.0

    out: dict[str, Any] = {
        "nonfinite_logits": False,
        "n_val_users": int(val_sc.shape[0]),
        "n_test_users": int(n_test),
        "val_tau": tau,
        "bits_per_play": float(bpp["bits_per_play"]),
        "bits_per_play_micro": float(bpp["bits_per_play_micro"]),
        "uniform_bits": float(bpp["uniform_bits"]),
        "bits_saved_vs_uniform": float(bpp["bits_saved_vs_uniform"]),
        "pop_bits": float(bpp["pop_bits"]) if "pop_bits" in bpp and bpp["pop_bits"] is not None else None,
        "bits_saved_vs_pop": (
            float(bpp["bits_saved_vs_pop"])
            if "bits_saved_vs_pop" in bpp and bpp["bits_saved_vs_pop"] is not None
            else None
        ),
        "ndcg@20_cap2": float(cap2_m["ndcg@20"]),
        "hit@20_cap2": float(cap2_m["hit@20"]),
        "recall@100_cap2": float(cap2_m["recall@100"]),
        "mrr_cap2": float(cap2_m["mrr"]),
        "ndcg@20_peak": float(peak_exact["ndcg@20"]),
        "hit@20_peak": float(peak_exact["hit@20"]),
        "recall@100_peak": float(peak_exact["recall@100"]),
        "mrr_peak": float(peak_exact["mrr"]),
        "roc_auc": float(peak_exact["roc_auc"]),
        "unique_artists@20_cap2": float(cap2_m["unique_artists@20"]),
        "artist_entropy@20_cap2": float(cap2_m["artist_entropy@20"]),
        "coverage@20_cap2": float(cap2_m["coverage@20"]),
        "novelty_self_info@20_cap2": cap2_m.get("novelty_self_info@20"),
        "long_tail_frac@20_cap2": cap2_m.get("long_tail_frac@20"),
        "repeat_rate@20_cap2": cap2_m.get("repeat_rate@20"),
        "unique_artists@20_peak": float(peak_diag["unique_artists@20"]),
        "artist_entropy@20_peak": float(peak_diag["artist_entropy@20"]),
        "coverage@20_peak": float(peak_diag["coverage@20"]),
        "novelty_self_info@20_peak": peak_diag.get("novelty_self_info@20"),
        "long_tail_frac@20_peak": peak_diag.get("long_tail_frac@20"),
        "repeat_rate@20_peak": peak_diag.get("repeat_rate@20"),
        "null_ndcg@20_cap2_mean": null_mean,
        "beats_null": bool(cap2_m["ndcg@20"] > null_mean + 1e-4),
        "latency_ms": float(latency_ms) if latency_ms is not None else None,
    }

    if r6_scores is not None and r6_pos_mask is not None and r6_cand_mask is not None:
        r6_sc = np.asarray(r6_scores, dtype=np.float64)
        r6_pm = np.asarray(r6_pos_mask, dtype=bool)
        r6_cm = np.asarray(r6_cand_mask, dtype=bool)
        if not bool(np.isfinite(r6_sc).all()):
            out["nonfinite_r6_logits"] = True
            out["r6_ndcg@20_cap2"] = 0.0
            out["r6_ndcg@20_peak"] = 0.0
        else:
            r6_m = _compute_capped_ranking_metrics(r6_sc, r6_cm, r6_pm, arts, cap=2, seed=seed + 17)
            r6_peak = compute_null_safe_ranking_metrics(r6_sc, r6_pm, r6_cm)
            out["nonfinite_r6_logits"] = False
            out["r6_ndcg@20_cap2"] = float(r6_m["ndcg@20"])
            out["r6_ndcg@20_peak"] = float(r6_peak["ndcg@20"])

    if ultra_item_mask is not None:
        # Parity with underground_1k/evaluate.py: restrict BOTH candidates AND targets to the tier.
        u_items = np.asarray(ultra_item_mask, dtype=bool)
        if u_items.shape[0] == test_cm.shape[1]:
            u_cm = test_cm & u_items[None, :]
            u_pm = test_pm & u_items[None, :]
            u_rows = u_pm.any(axis=1) & u_cm.any(axis=1)
            if ultra_user_mask is not None:
                u_rows = u_rows & np.asarray(ultra_user_mask, dtype=bool)
            if np.any(u_rows):
                out["ultra_underground_ndcg@20_peak"] = float(
                    compute_null_safe_ranking_metrics(
                        test_sc[u_rows], u_pm[u_rows], u_cm[u_rows]
                    )["ndcg@20"]
                )
            i_items = ~u_items
            i_cm = test_cm & i_items[None, :]
            i_pm = test_pm & i_items[None, :]
            i_rows = i_pm.any(axis=1) & i_cm.any(axis=1)
            if indie_user_mask is not None:
                i_rows = i_rows & np.asarray(indie_user_mask, dtype=bool)
            if np.any(i_rows):
                out["indie_underground_ndcg@20_peak"] = float(
                    compute_null_safe_ranking_metrics(
                        test_sc[i_rows], i_pm[i_rows], i_cm[i_rows]
                    )["ndcg@20"]
                )
    else:
        if ultra_user_mask is not None:
            um = np.asarray(ultra_user_mask, dtype=bool)
            if np.any(um):
                out["ultra_underground_ndcg@20_peak"] = float(
                    compute_null_safe_ranking_metrics(test_sc[um], test_pm[um], test_cm[um])["ndcg@20"]
                )
        if indie_user_mask is not None:
            im = np.asarray(indie_user_mask, dtype=bool)
            if np.any(im):
                out["indie_underground_ndcg@20_peak"] = float(
                    compute_null_safe_ranking_metrics(test_sc[im], test_pm[im], test_cm[im])["ndcg@20"]
                )
    return out


def load_reference_baselines(data_dir: str | Path) -> dict[str, Any]:
    """Read-only loader for `encoder_v2` `STRM` and 4-teacher `W2A` ensemble reference metrics."""
    root = Path(data_dir)
    refs: dict[str, Any] = {}

    v2_json = root / "eval_v2_base/encoder_v2_base_eval_suite.json"
    if v2_json.is_file():
        d = json.loads(v2_json.read_text(encoding="utf-8"))
        refs["encoder_v2_base"] = {
            "source": str(v2_json),
            "bench_p6": d.get("bench_p6", {}),
            "ug1k": d.get("ug1k", {}),
        }

    w2a_json = root / "phase8_wave2/results_unified_wave2a.json"
    if w2a_json.is_file():
        d = json.loads(w2a_json.read_text(encoding="utf-8"))
        refs["w2a_4teacher_ensemble"] = {
            "source": str(w2a_json),
            "p6": d.get("p6_unified", d.get("p6", d.get("bench_p6", {}))),
            "ug1k": d.get("ug1k_unified", d.get("ug1k", {})),
        }
    return refs


def _build_bool_masks_from_pools(
    pools: Sequence[np.ndarray],
    targets: Sequence[Sequence[int]],
    n_catalog: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert per-user candidate index arrays & target index sets to `(U, N_catalog)` bool masks."""
    n_u = len(pools)
    cm = np.zeros((n_u, n_catalog), dtype=bool)
    pm = np.zeros((n_u, n_catalog), dtype=bool)
    for u, (pool, tgts) in enumerate(zip(pools, targets)):
        p_arr = np.asarray(pool, dtype=np.int64)
        p_ok = p_arr[(p_arr >= 0) & (p_arr < n_catalog)]
        cm[u, p_ok] = True
        t_arr = np.asarray(list(tgts), dtype=np.int64)
        t_ok = t_arr[(t_arr >= 0) & (t_arr < n_catalog)]
        pm[u, t_ok] = True
    pm &= cm
    return pm, cm


def evaluate_tastexfmr_on_bench_p6(
    model: UserTasteTransformer,
    catalog_npz: str | Path,
    data_dir: str | Path,
    *,
    modes: Sequence[str] = ("0pct_cf", "s1_cf"),
    hist_len: int = 64,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    use_bf16: bool = False,
    max_test_users: int | None = None,
    max_val_users: int | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate a `TasteXfmr` model apples-to-apples on `bench_p6` (`1,000` test + `600` disjoint val users)."""
    from eigenrhythm.bench.bench_1k_p6 import (
        canonicalize_entity_artist_ids,
        load_catalog_meta_and_genres,
        sample_stratified_1k_users,
    )

    root = Path(data_dir)
    bench_dir = root / "bench_p6"
    fp6 = bench_dir / "fast_pack_p6f.npz"
    ext_test_npz = bench_dir / "external_lb_100k.npz"
    ext_val_npz = bench_dir / "bench_1k_cache/ext_lb_train_40k.npz"

    with np.load(fp6, allow_pickle=False) as z:
        raw_arts = z["track_artist_id"].astype(np.int64)
        held_r6 = z["held_r6_indices"].astype(np.int64)
    if (bench_dir / "corpus.sqlite").is_file() and (bench_dir / "embeddings_v2/keys.json").is_file():
        cat_meta, _, _ = load_catalog_meta_and_genres(bench_dir)
        arts = canonicalize_entity_artist_ids(
            raw_arts,
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
        )
    else:
        arts = raw_arts
    n_cat = int(len(arts))

    # Exact same stratified 1,000 test users (seed=2026) and 600 disjoint val users (seed=9001) as bench_1k_p6.py
    test_users, test_orig_ids, _ = sample_stratified_1k_users(
        ext_test_npz,
        held_r6,
        seed=int(seed),
        track_artist_id_override=arts,
    )
    val_users, val_local_ids, _ = sample_stratified_1k_users(
        ext_val_npz,
        held_r6,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=9001,
        track_artist_id_override=arts,
    )
    if max_test_users is not None:
        test_users = test_users[: int(max_test_users)]
    if max_val_users is not None:
        val_users = val_users[: int(max_val_users)]

    with np.load(ext_val_npz, allow_pickle=False) as zv:
        pop_prior = zv["train_user_pop"].astype(np.float64) if "train_user_pop" in zv else None
        if "eval_orig_ids" in zv:
            cached_eval = set(int(x) for x in np.asarray(zv["eval_orig_ids"], dtype=np.int64).tolist())
            got_eval = set(int(x) for x in np.asarray(test_orig_ids, dtype=np.int64).tolist())
            if cached_eval != got_eval:
                raise RuntimeError(
                    f"ZERO-LEAKAGE ABORT: ext_val_npz eval_orig_ids mismatch ({len(cached_eval & got_eval)}/{len(got_eval)} match)!"
                )
        if "train_orig_ids" in zv:
            train_orig_ids = np.asarray(zv["train_orig_ids"], dtype=np.int64)
            val_orig_ids = train_orig_ids[np.asarray(val_local_ids, dtype=np.int64)]
            overlap = set(int(x) for x in val_orig_ids.tolist()) & set(
                int(x) for x in np.asarray(test_orig_ids, dtype=np.int64).tolist()
            )
            if overlap:
                raise RuntimeError(
                    f"ZERO-LEAKAGE ABORT: {len(overlap)}/{len(val_orig_ids)} val_users overlap test_users orig_ext_uid!"
                )

    def _unpack_items_plays(entry: Any, raw_counts: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
        if isinstance(entry, tuple) and len(entry) == 2:
            it = np.asarray(entry[0], dtype=np.int64)
            if raw_counts is not None:
                pl = np.asarray(raw_counts, dtype=np.float32)
            else:
                # entry[1] is log1p(plays) in bench_1k_p6
                pl = np.expm1(np.asarray(entry[1], dtype=np.float32)).clip(min=1.0)
            return it, pl
        it = np.asarray(entry, dtype=np.int64)
        pl = np.asarray(raw_counts, dtype=np.float32) if raw_counts is not None else None
        return it, pl

    def _extract_splits(users: list[dict[str, Any]]) -> tuple[list, list, list, list, list, list]:
        c_hist, c_pools, c_tgts = [], [], []
        r6_hist, r6_pools, r6_tgts = [], [], []
        all_idx = np.arange(n_cat, dtype=np.int64)
        for u in users:
            c_tr, c_pl = _unpack_items_plays(u["c_train_items"], u.get("c_train_counts"))
            seen_arts = set(int(a) for a in u.get("c_seen_artists", set())) or set(
                int(arts[int(i)]) for i in c_tr if 0 <= int(i) < n_cat
            )
            pool_c = all_idx[~np.isin(arts, list(seen_arts))]
            c_hist.append((c_tr, c_pl))
            c_pools.append(pool_c)
            c_tgts.append(list(u["c_test_tracks"]))

            r6_tr, r6_pl = _unpack_items_plays(u["r6_train_items"], u.get("r6_train_counts"))
            r6_seen_arts = {int(arts[int(i)]) for i in r6_tr if 0 <= int(i) < n_cat}
            r6_pool = held_r6[~np.isin(arts[held_r6], list(r6_seen_arts))] if r6_seen_arts else held_r6
            r6_pool_set = set(int(i) for i in r6_pool.tolist())
            r6_hist.append((r6_tr, r6_pl))
            r6_pools.append(r6_pool)
            r6_tgts.append([int(i) for i in u.get("r6_test_tracks", []) if int(i) in r6_pool_set])
        return c_hist, c_pools, c_tgts, r6_hist, r6_pools, r6_tgts

    val_c_hist, val_c_pools, val_c_tgts, _, _, _ = _extract_splits(val_users)
    test_c_hist, test_c_pools, test_c_tgts, test_r6_hist, test_r6_pools, test_r6_tgts = _extract_splits(test_users)

    val_pm, val_cm = _build_bool_masks_from_pools(val_c_pools, val_c_tgts, n_cat)
    test_pm, test_cm = _build_bool_masks_from_pools(test_c_pools, test_c_tgts, n_cat)
    r6_pm, r6_cm = _build_bool_masks_from_pools(test_r6_pools, test_r6_tgts, n_cat)

    raw_model = getattr(model, "_orig_mod", model)
    store = CatalogAudioStore.from_path(
        catalog_npz,
        temporal_k=int(raw_model.cfg.temporal_k),
        include_global_heads=(int(raw_model.cfg.global_acoustic_dim) > 0),
        include_acoustic_mrl=(int(raw_model.cfg.acoustic_mrl_dim) > 0),
        include_cf=(int(raw_model.cfg.cf_dim) > 0),
    )

    results_by_mode: dict[str, Any] = {}
    for mode in modes:
        include_cf = mode != "0pct_cf"
        val_sc, _ = score_user_histories_with_tastexfmr(
            raw_model, store, val_c_hist, include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
        )
        test_sc, lat_ms = score_user_histories_with_tastexfmr(
            raw_model, store, test_c_hist, include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
        )
        r6_sc, _ = score_user_histories_with_tastexfmr(
            raw_model, store, test_r6_hist, include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
        )
        results_by_mode[mode] = evaluate_scores_apples_to_apples(
            val_scores=val_sc,
            val_pos_mask=val_pm,
            val_cand_mask=val_cm,
            test_scores=test_sc,
            test_pos_mask=test_pm,
            test_cand_mask=test_cm,
            track_artist_id=arts,
            pop_prior=pop_prior,
            r6_scores=r6_sc,
            r6_pos_mask=r6_pm,
            r6_cand_mask=r6_cm,
            test_hist_items=[h[0] for h in test_c_hist],
            latency_ms=lat_ms,
            seed=seed,
        )

    return {
        "benchmark": "bench_p6",
        "n_catalog": n_cat,
        "n_val_users": len(val_users),
        "n_test_users": len(test_users),
        "modes": results_by_mode,
        "references": load_reference_baselines(root),
    }


def evaluate_tastexfmr_on_ug1k(
    model: UserTasteTransformer,
    catalog_npz: str | Path,
    data_dir: str | Path,
    *,
    modes: Sequence[str] = ("0pct_cf", "s1_cf"),
    hist_len: int = 64,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    use_bf16: bool = False,
    max_test_users: int | None = None,
    max_val_users: int | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Evaluate a `TasteXfmr` model apples-to-apples on `ug1k` (`corpus.sqlite` `mode=ro` + disjoint ext-LB val)."""
    from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus

    root = Path(data_dir)
    ug_dir = root / "bench_underground_1k"
    corpus = load_ug1k_corpus(ug_dir, r6_seed=int(seed))
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_cat = int(len(arts))
    n_total_u = int(corpus["U"])
    n_eval_u = min(n_total_u, int(max_test_users)) if max_test_users is not None else n_total_u

    # Build disjoint external-LB validation users from external_lb_underground.npz (last 18%, matching v2_suite.py)
    ext_ug = ug_dir / "external_lb_underground.npz"
    val_hist, val_pools, val_tgts = [], [], []
    pop_prior: np.ndarray | None = None
    all_idx = np.arange(n_cat, dtype=np.int64)
    if ext_ug.is_file():
        with np.load(ext_ug, allow_pickle=False) as z:
            t_ptr = z["t_ptr"]
            t_idx = z["t_idx"]
            t_cnt = z["t_cnt"]
            if "train_user_pop" in z:
                pop_prior = z["train_user_pop"].astype(np.float64)
            else:
                pop_prior = np.bincount(np.clip(t_idx, 0, n_cat - 1), minlength=n_cat).astype(np.float64)
            rng_v = np.random.default_rng(int(seed) + 700)
            n_ext_u = len(t_ptr) - 1
            cand_u: list[int] = []
            for ui in range(n_ext_u):
                s, e = int(t_ptr[ui]), int(t_ptr[ui + 1])
                ln = e - s
                if 15 <= ln <= 1200:
                    if len(set(int(arts[i]) for i in t_idx[s:e])) >= 8:
                        cand_u.append(ui)
            rng_v.shuffle(cand_u)
            cand_u = cand_u[:3400]
            split_at = int(0.82 * len(cand_u))
            val_u_ids = cand_u[split_at:]
            if max_val_users is not None:
                val_u_ids = val_u_ids[: int(max_val_users)]
            for idx_i, ui in enumerate(val_u_ids):
                s, e = int(t_ptr[ui]), int(t_ptr[ui + 1])
                items = t_idx[s:e].astype(np.int64)
                plays = t_cnt[s:e].astype(np.float32)
                u_arts = np.unique(arts[items])
                rng_u = np.random.default_rng(42 + idx_i)
                n_hold = min(max(2, round(0.20 * len(u_arts))), len(u_arts) - 3)
                held_a = set(int(a) for a in rng_u.choice(u_arts, size=n_hold, replace=False).tolist())
                tr_m = np.asarray([int(arts[it]) not in held_a for it in items], dtype=bool)
                te_m = ~tr_m
                if np.any(tr_m) and np.any(te_m):
                    seen_a = set(int(arts[it]) for it in items[tr_m])
                    val_hist.append((items[tr_m], plays[tr_m]))
                    val_pools.append(all_idx[~np.isin(arts, list(seen_a))])
                    val_tgts.append(items[te_m].tolist())

    test_c_hist, test_c_pools, test_c_tgts = [], [], []
    test_r6_hist, test_r6_pools, test_r6_tgts = [], [], []
    held_r6 = np.asarray(corpus["held_r6_arr"], dtype=np.int64)
    is_ultra_ug = np.asarray(corpus["is_ultra_ug"], dtype=bool)
    ultra_mask = np.zeros(n_eval_u, dtype=bool)
    indie_mask = np.zeros(n_eval_u, dtype=bool)

    c_train_all = corpus["c_train_items"]
    c_splits_all = corpus["c_splits"]
    r6_train_all = corpus["r6_train_items"]
    r6_test_all = corpus["r6_test_tracks"]

    for u_i in range(n_eval_u):
        c_entry = c_train_all[u_i]
        if isinstance(c_entry, tuple) and len(c_entry) == 2:
            c_tr = np.asarray(c_entry[0], dtype=np.int64)
            c_pl: np.ndarray | None = np.expm1(np.asarray(c_entry[1], dtype=np.float32)).clip(min=1.0)
        else:
            c_tr = np.asarray(c_entry, dtype=np.int64)
            c_pl = None
        cs = c_splits_all[u_i]
        seen_a = set(int(a) for a in cs.seen_artists) if getattr(cs, "seen_artists", None) else set(
            int(arts[int(it)]) for it in c_tr if 0 <= int(it) < n_cat
        )
        test_c_hist.append((c_tr, c_pl))
        test_c_pools.append(all_idx[~np.isin(arts, list(seen_a))])
        tgts = [int(t) for t in cs.test_tracks if 0 <= int(t) < n_cat]
        test_c_tgts.append(tgts)
        if is_ultra_ug.shape[0] == n_cat:
            if any(bool(is_ultra_ug[t]) for t in tgts):
                ultra_mask[u_i] = True
            if any(not bool(is_ultra_ug[t]) for t in tgts):
                indie_mask[u_i] = True

        r6_entry = r6_train_all[u_i]
        if isinstance(r6_entry, tuple) and len(r6_entry) == 2:
            r6_tr = np.asarray(r6_entry[0], dtype=np.int64)
            r6_pl: np.ndarray | None = np.expm1(np.asarray(r6_entry[1], dtype=np.float32)).clip(min=1.0)
        else:
            r6_tr = np.asarray(r6_entry, dtype=np.int64)
            r6_pl = None
        test_r6_hist.append((r6_tr, r6_pl))
        r6_seen_arts = {int(arts[int(it)]) for it in r6_tr if 0 <= int(it) < n_cat}
        r6_pool = held_r6[~np.isin(arts[held_r6], list(r6_seen_arts))] if r6_seen_arts else held_r6
        r6_pool_set = set(int(it) for it in r6_pool.tolist())
        test_r6_pools.append(r6_pool)
        test_r6_tgts.append([int(t) for t in r6_test_all[u_i] if int(t) in r6_pool_set])

    val_pm, val_cm = _build_bool_masks_from_pools(val_pools, val_tgts, n_cat)
    test_pm, test_cm = _build_bool_masks_from_pools(test_c_pools, test_c_tgts, n_cat)
    r6_pm, r6_cm = _build_bool_masks_from_pools(test_r6_pools, test_r6_tgts, n_cat)

    raw_model = getattr(model, "_orig_mod", model)
    store = CatalogAudioStore.from_path(
        catalog_npz,
        temporal_k=int(raw_model.cfg.temporal_k),
        include_global_heads=(int(raw_model.cfg.global_acoustic_dim) > 0),
        include_acoustic_mrl=(int(raw_model.cfg.acoustic_mrl_dim) > 0),
        include_cf=(int(raw_model.cfg.cf_dim) > 0),
    )

    results_by_mode: dict[str, Any] = {}
    for mode in modes:
        include_cf = mode != "0pct_cf"
        val_sc, _ = score_user_histories_with_tastexfmr(
            raw_model, store, val_hist, include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
        )
        test_sc, lat_ms = score_user_histories_with_tastexfmr(
            raw_model, store, test_c_hist, include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
        )
        r6_sc, _ = score_user_histories_with_tastexfmr(
            raw_model, store, test_r6_hist, include_cf=include_cf, hist_len=hist_len, batch_size=batch_size, device=device, use_bf16=use_bf16
        )
        results_by_mode[mode] = evaluate_scores_apples_to_apples(
            val_scores=val_sc,
            val_pos_mask=val_pm,
            val_cand_mask=val_cm,
            test_scores=test_sc,
            test_pos_mask=test_pm,
            test_cand_mask=test_cm,
            track_artist_id=arts,
            pop_prior=pop_prior,
            r6_scores=r6_sc,
            r6_pos_mask=r6_pm,
            r6_cand_mask=r6_cm,
            ultra_user_mask=ultra_mask if np.any(ultra_mask) else None,
            indie_user_mask=indie_mask if np.any(indie_mask) else None,
            ultra_item_mask=is_ultra_ug if is_ultra_ug.shape[0] == n_cat else None,
            test_hist_items=[h[0] for h in test_c_hist],
            latency_ms=lat_ms,
            seed=seed,
        )

    return {
        "benchmark": "ug1k",
        "n_catalog": n_cat,
        "n_val_users": len(val_hist),
        "n_test_users": n_eval_u,
        "modes": results_by_mode,
        "references": load_reference_baselines(root),
    }


def format_comparison_markdown(reports: dict[str, Any]) -> str:
    """Format apples-to-apples Markdown table comparing TasteXfmr (`0%-CF` & `S1+CF`) against `v2 STRM` & `W2A`."""
    lines = [
        "| Benchmark | Model / Mode | bits/play | NDCG@20 (cap=2) | NDCG@20 (peak) | Hit@20 | Recall@100 | MRR | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(val: Any) -> str:
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return "n/a"
        return f"{float(val):.4f}"

    for bench_key, rep in reports.items():
        if not isinstance(rep, dict) or "modes" not in rep:
            continue
        bname = rep.get("benchmark", bench_key)
        for mode, m in rep["modes"].items():
            label = "TasteXfmr (0%-CF)" if mode == "0pct_cf" else "TasteXfmr (S1+CF)"
            lines.append(
                f"| {bname} | {label} | {_fmt(m.get('bits_per_play'))} | {_fmt(m.get('ndcg@20_cap2'))} | "
                f"{_fmt(m.get('ndcg@20_peak'))} | {_fmt(m.get('hit@20_cap2'))} | "
                f"{_fmt(m.get('recall@100_cap2'))} | {_fmt(m.get('mrr_cap2'))} | {_fmt(m.get('roc_auc'))} |"
            )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local apples-to-apples TasteXfmr eval bridge for bench_p6 & ug1k.")
    p.add_argument("--ckpt", type=str, required=True, help="Path to trained TasteXfmr checkpoint (.pt).")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--p6-catalog-npz", type=str, default=None, help="v2/v2.2 catalog embeddings npz for bench_p6.")
    p.add_argument("--ug1k-catalog-npz", type=str, default=None, help="v2/v2.2 catalog embeddings npz for ug1k.")
    p.add_argument("--modes", type=str, default="0pct_cf,s1_cf")
    p.add_argument("--hist-len", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--no-ema", dest="use_ema", action="store_false", default=True)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--use-bf16", action="store_true", default=False)
    p.add_argument("--max-test-users", type=int, default=None)
    p.add_argument("--max-val-users", type=int, default=None)
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model = load_tastexfmr_from_checkpoint(args.ckpt, use_ema=bool(args.use_ema), device=args.device)
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    reports: dict[str, Any] = {}
    if args.p6_catalog_npz:
        reports["bench_p6"] = evaluate_tastexfmr_on_bench_p6(
            model,
            args.p6_catalog_npz,
            args.data_dir,
            modes=modes,
            hist_len=int(args.hist_len),
            batch_size=int(args.batch_size),
            device=args.device,
            use_bf16=bool(args.use_bf16),
            max_test_users=args.max_test_users,
            max_val_users=args.max_val_users,
        )
    if args.ug1k_catalog_npz:
        reports["ug1k"] = evaluate_tastexfmr_on_ug1k(
            model,
            args.ug1k_catalog_npz,
            args.data_dir,
            modes=modes,
            hist_len=int(args.hist_len),
            batch_size=int(args.batch_size),
            device=args.device,
            use_bf16=bool(args.use_bf16),
            max_test_users=args.max_test_users,
            max_val_users=args.max_val_users,
        )
    md = format_comparison_markdown(reports)
    print(md)
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
