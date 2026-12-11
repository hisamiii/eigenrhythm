"""self-contained remote GPU trainer + extractor for anchor-preserved cross-artist DoRA on OMAR-RQ.

shipped to a Colab GPU VM alongside `dora.py` and `encoders.py` by `colab_dora.py`.
deliberately has ZERO imports from `music_discovery` (only stdlib + numpy + torch + omar_rq + sibling dora/encoders).

key anti-collapse / anti-shortcut design (v2):
  - ZERO throwaway learnable head: 100% of gradients flow directly into DoRA weights (A, B, m)
    via a parameter-free metric/contrastive objective on centered/standardized group-2 unit embeddings:
      1. cross-artist graded prototype-cosine ranking directly against non-trainable (epoch-refreshed)
         positive taste centroid + K=8 spherical prototypes (plus same-artist Quod Libet skip hard negs)
      2. cross-artist multi-positive supervised contrastive (SupCon / InfoNCE) pulling liked tracks
         from DIFFERENT artists together while pushing unplayed / low-repeat / skipped tracks away
      3. light frozen-geometry preservation (pointwise cosine + Gram-matrix MSE) applied STRICTLY
         ONLY to unlabeled background items (never to labeled hi/lo pairs!)
  - adapts ALL 8 layers of group 2 (layers 16..23, r=16, alpha=32) with layers 0..15 frozen & cached once.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from dora import (
    dora_parameters,
    inject_dora,
    merge_dora,
    save_dora_adapter,
    set_dora_train_mode,
)
from encoders import GROUPS_DEFAULT, OMAR_DEFAULT, OmarEncoder, _save_npz_atomic, load_chunk


def _autocast(device: str, amp: str):
    if not device.startswith("cuda") or amp == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype)


def _choose_train_amp(device: str, requested: str) -> str:
    if not device.startswith("cuda"):
        return "fp32"
    # Turing (T4, sm_75) lacks native bf16 tensor cores; emulated bf16 is ~8x slower than native fp16!
    has_native_bf16 = torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    if requested == "bf16":
        return "bf16" if has_native_bf16 else "fp16"
    return requested


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    pos, neg = int(labels.sum()), int((~labels).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(scores))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def _ndcg_at_k(scores: np.ndarray, gains: np.ndarray, k: int = 20) -> float:
    if gains.sum() <= 0:
        return float("nan")
    order = np.argsort(-scores)[:k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains[order] * disc[: len(order)]).sum())
    ideal = np.sort(gains)[::-1][:k]
    idcg = float((ideal * disc[: len(ideal)]).sum())
    return dcg / max(idcg, 1e-12)


def _fit_prototypes(vecs: np.ndarray, weights: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """deterministic weighted centroid + spherical k-means++ prototypes (non-trainable buffers)."""
    X = vecs.astype(np.float32)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    w = np.maximum(weights.astype(np.float64), 1e-6)
    w = w / w.sum()
    centroid = (X * w[:, None]).sum(0)
    centroid = (centroid / (np.linalg.norm(centroid) + 1e-8)).astype(np.float32)

    K = max(1, min(k, len(X)))
    centers = [X[int(np.argmax(w))]]
    for _ in range(1, K):
        sims = np.max(X @ np.stack(centers).T, axis=1)
        dist = np.maximum(1.0 - sims, 1e-6) * w
        centers.append(X[int(np.argmax(dist))])
    C = np.stack(centers)
    for _ in range(12):
        assign = np.argmax(X @ C.T, axis=1)
        new_c = []
        for idx in range(K):
            m = assign == idx
            if m.any():
                ck = (X[m] * w[m, None]).sum(0)
                new_c.append(ck / (np.linalg.norm(ck) + 1e-8))
            else:
                new_c.append(C[idx])
        C = np.stack(new_c)
    if K < k:
        pad = np.repeat(centroid[None, :], k - K, axis=0)
        C = np.concatenate([C, pad], axis=0)
    return centroid, C.astype(np.float32)


def _proto_score(z: torch.Tensor, centroid: torch.Tensor, protos: torch.Tensor,
                 scale: float = 12.0, tau: float = 0.25) -> torch.Tensor:
    """parameter-free multi-prototype cosine score directly on unit embeddings `z`."""
    sg = z @ centroid
    sp = tau * (torch.logsumexp((z @ protos.T) / tau, dim=-1) - math.log(protos.shape[0]))
    return scale * (0.60 * sg + 0.40 * sp)


def _cross_artist_supcon_loss(
    z_hi: torch.Tensor,
    z_lo: torch.Tensor,
    art_hi: np.ndarray,
    art_lo: np.ndarray,
    src_hi: np.ndarray,
    src_lo: np.ndarray,
    temp: float = 0.15,
) -> torch.Tensor:
    """parameter-free cross-artist multi-positive supervised contrastive loss.

    pulls liked tracks from DIFFERENT artists (same audio source) together while pushing
    all lower-rated / unplayed / skipped partners away. masks out same-artist positives so
    DoRA cannot cheat by clustering artist identity."""
    n = z_hi.shape[0]
    if n < 4:
        return z_hi.new_tensor(0.0)
    dev = z_hi.device
    z_all = torch.cat([z_hi, z_lo], dim=0)                              # (2N, D)
    logits = (z_hi @ z_all.T) / temp                                    # (N, 2N)

    a_hi = torch.from_numpy(art_hi).to(dev)
    a_all = torch.from_numpy(np.concatenate([art_hi, art_lo])).to(dev)
    s_hi = torch.from_numpy(src_hi).to(dev)
    s_all = torch.from_numpy(np.concatenate([src_hi, src_lo])).to(dev)

    same_src = s_hi[:, None] == s_all[None, :]
    is_pos_col = torch.zeros((n, 2 * n), dtype=torch.bool, device=dev)
    is_pos_col[:, :n] = True
    diff_art = a_hi[:, None] != a_all[None, :]
    not_self = ~torch.eye(n, 2 * n, dtype=torch.bool, device=dev)

    # positive pairs: other liked tracks from DIFFERENT artists, SAME audio source
    pos_mask = is_pos_col & diff_art & same_src & not_self
    # denominator: all cross-artist positives + all same-source negatives (never same-artist positives or self)
    neg_mask = (~is_pos_col) & same_src
    valid_denom = pos_mask | neg_mask

    has_pos = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not has_pos.any():
        return z_hi.new_tensor(0.0)

    logits_m = logits.masked_fill(~valid_denom, -1e9)
    log_prob = logits_m - torch.logsumexp(logits_m, dim=1, keepdim=True)
    # mean log-prob over valid cross-artist positives per anchor
    pos_lp = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp_min(1.0)
    return -pos_lp[has_pos].mean()


class _DiskChunkStore:
    """fixed-record fp16 chunk store on disk using pread/pwrite + POSIX_FADV_DONTNEED.

    avoids Linux cgroup memory OOM kills on 12 GB VMs (like Colab T4) where a 14.6 GB
    np.memmap gets charged against container RSS when randomly accessed."""

    def __init__(self, path: str, n_chunks: int, seq_len: int, emb_dim: int,
                 drop_cache: bool = False, readonly: bool = False):
        self.path = path
        self.n_chunks = int(n_chunks)
        self.seq_len = int(seq_len)
        self.emb_dim = int(emb_dim)
        self.row_bytes = self.seq_len * self.emb_dim * 2  # fp16
        self.drop_cache = bool(drop_cache)
        if readonly:
            self.fd = os.open(path, os.O_RDONLY)
        else:
            self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            os.ftruncate(self.fd, self.n_chunks * self.row_bytes)

    def write_slice(self, start: int, arr: np.ndarray) -> None:
        buf = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        off = int(start) * self.row_bytes
        os.pwrite(self.fd, buf, off)
        if self.drop_cache and hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(self.fd, off, len(buf), os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def read_indices(self, indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        out = np.empty((len(idx), self.seq_len, self.emb_dim), dtype=np.float16)
        rb = self.row_bytes
        fd = self.fd
        for j, ci in enumerate(idx.tolist()):
            off = ci * rb
            raw = os.pread(fd, rb, off)
            out[j] = np.frombuffer(raw, dtype=np.float16).reshape(self.seq_len, self.emb_dim)
            if self.drop_cache and hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd, off, rb, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        return out

    def flush(self) -> None:
        if self.drop_cache and hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.n_chunks)
            return self.read_indices(np.arange(start, stop, step, dtype=np.int64))
        return self.read_indices(np.asarray(key, dtype=np.int64))


def _total_ram_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 32.0


def _forward_top_layers(
    top_layers: list[nn.Module],
    h_pre: torch.Tensor,
    g2_pre_sum: torch.Tensor,
    g2_len: int,
    device: str,
    amp: str,
    grad_ckpt: bool = False,
) -> torch.Tensor:
    """run conformer layers `start..23` on `h_pre` (B, T, C) -> group-2 time-mean (B, C) float32."""
    x = h_pre
    acc = None
    with _autocast(device, amp):
        for layer in top_layers:
            if grad_ckpt:
                x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
            m = x.float().mean(dim=1)
            acc = m if acc is None else (acc + m)
    return (g2_pre_sum.float() + acc) / float(g2_len)


@torch.inference_mode()
def extract_frozen_cache(
    omar_model: nn.Module,
    items: list[dict],
    chunks_root: str,
    groups: list[list[int]],
    top_layers: int,
    cache_path: str,
    device: str,
    amp: str,
    batch_items: int = 24,
) -> dict:
    """single frozen forward pass through OMAR-RQ over all items (3 chunks each).

    writes `h_pre` (N*3, T, C) fp16 memmap right before layer `start` (e.g. after layer 15 when
    `top_layers=8`), and caches frozen group 0 (0..7), group 1 (8..15), partial group 2, and frozen group 2."""
    t0 = time.time()
    n_items = len(items)
    n_chunks = n_items * 3
    depth = len(omar_model.net.layers)
    start = depth - top_layers
    g0_a, g0_b = groups[0]
    g1_a, g1_b = groups[1]
    g2_a, g2_b = groups[2]
    if start < g2_a:
        raise ValueError(f"top_layers={top_layers} (start={start}) crosses below group 2 start={g2_a}")
    g2_len = g2_b - g2_a + 1

    workers = min(16, max(4, os.cpu_count() or 4))

    def load_item(it: dict) -> np.ndarray:
        return np.stack([load_chunk(os.path.join(chunks_root, c)) for c in it["chunks"]])

    mm = None
    g0_arr = None
    g1_arr = None
    g2_pre_arr = None
    g2_frz_arr = None
    seq_len = None
    emb_dim = None

    pool = ThreadPoolExecutor(workers)
    try:
        prefetch = min(n_items, max(batch_items * 3, workers * 2))
        futs: list = [pool.submit(load_item, items[i]) for i in range(prefetch)]
        next_sub = prefetch
        for st in range(0, n_items, batch_items):
            en = min(n_items, st + batch_items)
            wav = np.concatenate([futs[i].result() for i in range(st, en)], axis=0)
            for i in range(st, en):
                futs[i] = None
            target = min(n_items, en + prefetch)
            while next_sub < target:
                futs.append(pool.submit(load_item, items[next_sub]))
                next_sub += 1

            x = torch.from_numpy(wav)
            if device.startswith("cuda"):
                x = x.pin_memory().to(device, non_blocking=True)
            rep = omar_model.input_rep(x)
            with _autocast(device, amp):
                tok, _ = omar_model.vit_tokenization(rep, omar_model.input_rep)
                h = omar_model.embedding_layer(tok)
                h = omar_model.net.input_dropout(h)

                g0_sum = None
                g1_sum = None
                g2_pre_sum = None
                g2_sum = None
                h_pre = None

                for li, layer in enumerate(omar_model.net.layers):
                    h = layer(h)
                    m = h.float().mean(dim=1)
                    if g0_a <= li <= g0_b:
                        g0_sum = m if g0_sum is None else (g0_sum + m)
                    if g1_a <= li <= g1_b:
                        g1_sum = m if g1_sum is None else (g1_sum + m)
                    if g2_a <= li < start:
                        g2_pre_sum = m if g2_pre_sum is None else (g2_pre_sum + m)
                    if g2_a <= li <= g2_b:
                        g2_sum = m if g2_sum is None else (g2_sum + m)
                    if li == start - 1:
                        h_pre = h.detach()

            if mm is None:
                seq_len, emb_dim = int(h_pre.shape[1]), int(h_pre.shape[2])
                ram_gb = _total_ram_gb()
                drop_cache = ram_gb < 28.0
                mm = _DiskChunkStore(cache_path, n_chunks, seq_len, emb_dim, drop_cache=drop_cache)
                print(f"[dora-remote] host RAM={ram_gb:.1f} GB -> DiskChunkStore drop_cache={drop_cache}", flush=True)
                g0_arr = np.empty((n_chunks, emb_dim), dtype=np.float16)
                g1_arr = np.empty((n_chunks, emb_dim), dtype=np.float16)
                g2_pre_arr = np.empty((n_chunks, emb_dim), dtype=np.float16)
                g2_frz_arr = np.empty((n_chunks, emb_dim), dtype=np.float16)

            c0, c1 = st * 3, en * 3
            mm.write_slice(c0, h_pre.half().cpu().numpy())
            g0_arr[c0:c1] = (g0_sum / float(g0_b - g0_a + 1)).cpu().numpy().astype(np.float16)
            g1_arr[c0:c1] = (g1_sum / float(g1_b - g1_a + 1)).cpu().numpy().astype(np.float16)
            if g2_pre_sum is None:
                g2_pre_arr[c0:c1] = 0.0
            else:
                g2_pre_arr[c0:c1] = g2_pre_sum.cpu().numpy().astype(np.float16)
            g2_frz_arr[c0:c1] = (g2_sum / float(g2_len)).cpu().numpy().astype(np.float16)
            del x, rep, tok, h, h_pre

            if (st // batch_items) % 20 == 0 or en == n_items:
                rate = en / max(time.time() - t0, 1e-6)
                print(f"[dora-remote] frozen cache {en}/{n_items} items ({rate:.1f} items/s)", flush=True)
    finally:
        pool.shutdown(wait=True)

    mm.flush()
    h_chk = torch.from_numpy(np.array(mm[:12])).to(device)
    pre_chk = torch.from_numpy(g2_pre_arr[:12].astype(np.float32)).to(device)
    rec = _forward_top_layers(list(omar_model.net.layers[start:]), h_chk, pre_chk, g2_len, device, amp).cpu()
    ref = torch.from_numpy(g2_frz_arr[:12].astype(np.float32))
    smoke_cos = float(F.cosine_similarity(rec, ref, dim=-1).mean().item())
    print(f"[dora-remote] frozen cache ready in {time.time() - t0:.1f}s | start_layer={start} | "
          f"shape=({n_chunks},{seq_len},{emb_dim}) | cache_cos={smoke_cos:.6f}", flush=True)
    if smoke_cos < 0.999:
        raise RuntimeError(f"frozen cache reconstruction mismatch: cos={smoke_cos:.6f}")

    return {
        "h_pre": mm,
        "g0": g0_arr,
        "g1": g1_arr,
        "g2_pre": g2_pre_arr,
        "g2_frz": g2_frz_arr,
        "seq_len": seq_len,
        "emb_dim": emb_dim,
        "start_layer": start,
        "g2_len": g2_len,
        "smoke_cos": smoke_cos,
    }


@torch.inference_mode()
def extract_adapted_g2(
    top_layers: list[nn.Module],
    cache: dict,
    item_indices: np.ndarray,
    device: str,
    amp: str,
    batch_chunks: int = 48,
    single_section: int | None = None,
) -> np.ndarray:
    """run adapted top layers on selected items -> (len(items), S, C) float32."""
    n = len(item_indices)
    if single_section is not None:
        c_idx = item_indices * 3 + int(single_section)
        n_sec = 1
    else:
        c_idx = (item_indices[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
        n_sec = 3
    h_pre = cache["h_pre"]
    g2_pre = cache["g2_pre"]
    g2_len = cache["g2_len"]
    out = np.empty((len(c_idx), cache["emb_dim"]), dtype=np.float32)
    for st in range(0, len(c_idx), batch_chunks):
        en = min(len(c_idx), st + batch_chunks)
        sl = c_idx[st:en]
        hb = torch.from_numpy(np.array(h_pre[sl])).to(device, non_blocking=True)
        pb = torch.from_numpy(g2_pre[sl].astype(np.float32)).to(device, non_blocking=True)
        g2 = _forward_top_layers(top_layers, hb, pb, g2_len, device, amp)
        out[st:en] = g2.cpu().numpy()
    return out.reshape(n, n_sec, cache["emb_dim"])


def _eval_and_refresh_prototypes(
    top_layers: list[nn.Module],
    cache: dict,
    tr_items: np.ndarray,
    tr_y: np.ndarray,
    tr_src: np.ndarray,
    val_items: np.ndarray,
    val_y: np.ndarray,
    bg_items: np.ndarray,
    g2_mu_np: np.ndarray,
    g2_sd_np: np.ndarray,
    n_protos: int,
    device: str,
    amp: str,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """evaluate PURE parameter-free embedding geometry on internal unseen-artist val fold,
    measure centered background drift vs frozen, and return refreshed non-trainable (centroid, protos).

    fits validation standardization and prototypes strictly on local tracks (`tr_src == 0`) so
    all-positive 30s-preview domain shift never contaminates the local-track taste centroid."""
    # use local tracks only for prototype fitting when available (fixes sec-1 preview domain shift!)
    loc_m = tr_src == 0
    if int((loc_m & (tr_y > 0)).sum()) >= 10:
        ref_items = tr_items[loc_m]
        ref_y = tr_y[loc_m]
    else:
        ref_items = tr_items
        ref_y = tr_y

    tr_g2 = extract_adapted_g2(top_layers, cache, ref_items, device, amp, single_section=1)
    val_g2 = extract_adapted_g2(top_layers, cache, val_items, device, amp, single_section=1)
    bg_g2 = extract_adapted_g2(top_layers, cache, bg_items, device, amp, single_section=1)

    tr_v = tr_g2.mean(axis=1)
    tr_mu = tr_v.mean(axis=0, keepdims=True)
    tr_sd = tr_v.std(axis=0, keepdims=True) + 1e-6
    tr_vn = (tr_v - tr_mu) / tr_sd
    tr_vn = tr_vn / (np.linalg.norm(tr_vn, axis=1, keepdims=True) + 1e-8)

    val_v = val_g2.mean(axis=1)
    val_vn = (val_v - tr_mu) / tr_sd
    val_vn = val_vn / (np.linalg.norm(val_vn, axis=1, keepdims=True) + 1e-8)

    pos_m = ref_y > 0
    centroid_np, protos_np = _fit_prototypes(tr_vn[pos_m], np.maximum(ref_y[pos_m], 0.1), k=n_protos)

    cos_scores = val_vn @ centroid_np

    with torch.inference_mode():
        z_val_t = torch.from_numpy(val_vn.astype(np.float32))
        c_t = torch.from_numpy(centroid_np)
        p_t = torch.from_numpy(protos_np)
        proto_scores = _proto_score(z_val_t, c_t, p_t, scale=8.0, tau=0.25).numpy()

    val_rel = val_y > 0
    val_gains = np.maximum(val_y, 0.0)
    cos_auc = _roc_auc(cos_scores, val_rel)
    cos_ndcg = _ndcg_at_k(cos_scores, val_gains, 20)
    proto_auc = _roc_auc(proto_scores, val_rel)
    proto_ndcg = _ndcg_at_k(proto_scores, val_gains, 20)

    bg_c = bg_items * 3 + 1
    bg_frz = cache["g2_frz"][bg_c].astype(np.float32).reshape(len(bg_items), 1, -1)
    a = ((bg_g2 - g2_mu_np[:, None, :]) / g2_sd_np[:, None, :]).reshape(-1, bg_g2.shape[-1])
    b = ((bg_frz - g2_mu_np[:, None, :]) / g2_sd_np[:, None, :]).reshape(-1, bg_frz.shape[-1])
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    bg_cos = float((a * b).sum(axis=-1).mean())

    # refresh training-space prototypes (centered with fixed g2_mu_np / g2_sd_np used in training batches)
    tr_pos_c = (tr_g2[pos_m].mean(axis=1) - g2_mu_np) / g2_sd_np
    c_tr, p_tr = _fit_prototypes(tr_pos_c, np.maximum(ref_y[pos_m], 0.1), k=n_protos)

    vals = [v for v in (cos_auc, cos_ndcg, proto_auc, proto_ndcg) if np.isfinite(v)]
    score = 0.0
    if all(np.isfinite(v) for v in (cos_auc, cos_ndcg, proto_auc, proto_ndcg)):
        score = 0.40 * cos_auc + 0.30 * cos_ndcg + 0.15 * proto_auc + 0.15 * proto_ndcg
    elif vals:
        score = float(np.mean(vals))

    metrics_d = {
        "val_score": round(float(score), 5),
        "cos_auc": round(float(cos_auc), 5) if np.isfinite(cos_auc) else None,
        "cos_ndcg20": round(float(cos_ndcg), 5) if np.isfinite(cos_ndcg) else None,
        "proto_auc": round(float(proto_auc), 5) if np.isfinite(proto_auc) else None,
        "proto_ndcg20": round(float(proto_ndcg), 5) if np.isfinite(proto_ndcg) else None,
        "bg_frozen_cos": round(bg_cos, 5),
    }
    return metrics_d, torch.from_numpy(c_tr).to(device), torch.from_numpy(p_tr).to(device)


def train_dora_split(
    omar_model: nn.Module,
    frozen_top_state: list[dict],
    cache: dict,
    key_to_item: dict[str, int],
    split_name: str,
    split_data: dict,
    cfg: dict,
    out_dir: Path,
    device: str,
    amp: str,
) -> dict:
    """train parameter-free anchor-preserved cross-artist DoRA on one split and save standalone adapter."""
    t0 = time.time()
    start = cache["start_layer"]
    depth = len(omar_model.net.layers)

    # restore exact clean frozen top layers before fresh DoRA injection
    for offset, st in enumerate(frozen_top_state):
        omar_model.net.layers[start + offset].load_state_dict(st, strict=True)
    omar_model.to(device).eval()

    adapted_names = inject_dora(
        omar_model,
        top_layers=cfg["top_layers"],
        rank=cfg["rank"],
        alpha=cfg["alpha"],
        dropout=cfg["dropout"],
    )
    omar_model.to(device)
    set_dora_train_mode(omar_model, True)
    top_layers = list(omar_model.net.layers[start:depth])
    n_dora_params = sum(p.numel() for p in dora_parameters(omar_model))
    print(f"[dora-remote] [{split_name}] injected {len(adapted_names)} DoRA layers ({n_dora_params:,} params)", flush=True)

    keys = split_data["keys"]
    intensity = np.array(split_data["intensity"], dtype=np.float32)
    skip_pen = np.array(split_data["skip_penalty"], dtype=np.float32)
    artists = split_data["artist"]
    sources = np.array(split_data["source"], dtype=np.int64)
    val_art_set = set(split_data["val_artists"])

    item_idx = np.array([key_to_item[k] for k in keys], dtype=np.int64)
    art_map = {a: i for i, a in enumerate(sorted(set(artists)))}
    art_codes = np.array([art_map[a] for a in artists], dtype=np.int64)

    is_val = np.array([a in val_art_set for a in artists], dtype=bool)
    is_tr = ~is_val
    tr_local = np.where(is_tr)[0]
    val_local = np.where(is_val & (sources == 0))[0]
    if len(val_local) < 20:
        val_local = np.where(is_val)[0]

    tr_items = item_idx[tr_local]
    tr_y = intensity[tr_local]
    tr_skip = skip_pen[tr_local]
    tr_art = art_codes[tr_local]
    tr_src = sources[tr_local]

    val_items = item_idx[val_local]
    val_y = intensity[val_local]

    bg_all = np.array([key_to_item[k] for k in split_data["unlabeled_keys"] if k in key_to_item], dtype=np.int64)
    if len(bg_all) < 64:
        bg_all = np.arange(len(key_to_item), dtype=np.int64)
    seed_off = {"chrono": 0, "artist": 53, "eval": 0, "prod": 101}.get(split_name, 17)
    rng = np.random.default_rng(int(cfg.get("seed", 42)) + seed_off)
    bg_eval_sample = rng.choice(bg_all, size=min(256, len(bg_all)), replace=False)

    pos_pos = np.where(tr_y > 0)[0]
    if len(pos_pos) < 10:
        raise RuntimeError(f"[{split_name}] too few training positives: {len(pos_pos)}")
    _, inv, counts = np.unique(tr_art[pos_pos], return_inverse=True, return_counts=True)
    pos_w = (0.25 + np.maximum(tr_y[pos_pos], 0.0)) / np.sqrt(counts[inv].astype(np.float64))
    pos_p = pos_w / pos_w.sum()

    liked_artists = set(tr_art[pos_pos].tolist())
    skip_neg_all = np.where(tr_skip > 0)[0]
    skip_neg_liked_art = np.array([i for i in skip_neg_all if tr_art[i] in liked_artists], dtype=np.int64)
    print(f"[dora-remote] [{split_name}] train={len(tr_local)} (pos={len(pos_pos)}, skip_neg={len(skip_neg_all)}, "
          f"same_liked_art_skips={len(skip_neg_liked_art)}), val_unseen={len(val_local)} ({len(val_art_set)} artists), "
          f"bg_unlabeled={len(bg_all)}", flush=True)

    # fit centering & standardization strictly on training frozen g2
    tr_all_c = (tr_items[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
    tr_frz_all = cache["g2_frz"][tr_all_c].astype(np.float32)
    g2_mu_np = tr_frz_all.mean(axis=0, keepdims=True)
    g2_sd_np = tr_frz_all.std(axis=0, keepdims=True) + 1e-6
    g2_mu_t = torch.from_numpy(g2_mu_np).to(device)
    g2_sd_t = torch.from_numpy(g2_sd_np).to(device)

    src_vals = sorted(set(tr_src.tolist()))
    by_src = {s: np.where(tr_src == s)[0] for s in src_vals}
    pos_by_src = {s: np.where((tr_src == s) & (tr_y > 0))[0] for s in src_vals}
    skip_by_src = {s: np.where((tr_src == s) & (tr_skip > 0))[0] for s in src_vals}
    liked_skip_by_src = {
        s: np.array([i for i in skip_by_src[s] if tr_art[i] in liked_artists], dtype=np.int64)
        for s in src_vals
    }

    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    n_protos = int(cfg.get("n_protos", 8))
    set_dora_train_mode(omar_model, False)
    ep0, c_buf, p_buf = _eval_and_refresh_prototypes(
        top_layers, cache, tr_items, tr_y, tr_src, val_items, val_y, bg_eval_sample,
        g2_mu_np, g2_sd_np, n_protos, device, amp,
    )
    print(f"[dora-remote] [{split_name}] epoch 00 (frozen) {json.dumps(ep0)}", flush=True)

    epochs = int(cfg.get("epochs", 7))
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.startswith("cuda") else 32.0
    batch_pairs = int(cfg.get("batch_pairs", 24))
    bg_batch = int(cfg.get("bg_batch", 12))
    steps_per_epoch = int(cfg.get("steps_per_epoch", 45))
    total_steps = epochs * steps_per_epoch
    lr = float(cfg.get("lr", 1.5e-4))
    wd = float(cfg.get("weight_decay", 0.01))
    lam_cos = float(cfg.get("lam_cos", 0.8))
    lam_rel = float(cfg.get("lam_rel", 1.5))
    supcon_w = float(cfg.get("supcon_weight", 0.25))
    patience = int(cfg.get("patience", 3))

    # ONLY DoRA parameters are optimized (zero throwaway head!)
    opt = torch.optim.AdamW(dora_parameters(omar_model), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps, pct_start=0.15, anneal_strategy="cos"
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.startswith("cuda") and amp == "fp16"))

    h_pre = cache["h_pre"]
    g2_pre = cache["g2_pre"]
    g2_frz = cache["g2_frz"]
    g2_len = cache["g2_len"]
    seq_len = cache["seq_len"]
    min_crop = max(128, int(seq_len * 0.65))

    best_score = -1e9
    best_epoch = 0
    best_dora_weights = None
    no_improve = 0
    history = [{"epoch": 0, **ep0}]

    for ep in range(1, epochs + 1):
        set_dora_train_mode(omar_model, True)
        ep_rank, ep_sc, ep_cos, ep_rel = 0.0, 0.0, 0.0, 0.0
        n_steps_done = 0

        for _ in range(steps_per_epoch):
            i_sel = pos_pos[rng.choice(len(pos_pos), size=batch_pairs, p=pos_p)]
            j_sel = np.empty(batch_pairs, dtype=np.int64)
            is_skip_pair = np.zeros(batch_pairs, dtype=bool)

            for idx_b, ia in enumerate(i_sel):
                s = int(tr_src[ia])
                r = rng.random()
                sk_liked = liked_skip_by_src[s]
                sk_any = skip_by_src[s]
                if r < 0.20 and len(sk_any) > 0:
                    if len(sk_liked) > 0 and rng.random() < 0.70:
                        j_sel[idx_b] = sk_liked[rng.integers(0, len(sk_liked))]
                    else:
                        j_sel[idx_b] = sk_any[rng.integers(0, len(sk_any))]
                    is_skip_pair[idx_b] = True
                elif r < 0.50 and len(pos_by_src[s]) >= 4:
                    pp = pos_by_src[s]
                    j_sel[idx_b] = pp[rng.integers(0, len(pp))]
                else:
                    pool_s = by_src[s]
                    j_sel[idx_b] = pool_s[rng.integers(0, len(pool_s))]

            hi = np.where(tr_y[i_sel] >= tr_y[j_sel], i_sel, j_sel)
            lo = np.where(tr_y[i_sel] >= tr_y[j_sel], j_sel, i_sel)
            diff = tr_y[hi] - tr_y[lo]
            cross_art = tr_art[hi] != tr_art[lo]
            genuine_skip = (tr_skip[lo] > 0) & is_skip_pair
            keep = (diff > 0.20) & (cross_art | genuine_skip)
            if keep.sum() < 6:
                continue
            hi, lo = hi[keep], lo[keep]
            pair_w = np.clip(tr_y[hi] - tr_y[lo], 0.2, 6.0)
            pair_w = pair_w / (pair_w.mean() + 1e-8)

            bg_it = bg_all[rng.integers(0, len(bg_all), size=bg_batch)]
            hi_c = tr_items[hi] * 3 + rng.integers(0, 3, size=len(hi))
            lo_c = tr_items[lo] * 3 + rng.integers(0, 3, size=len(lo))
            bg_c = bg_it * 3 + rng.integers(0, 3, size=len(bg_it))
            all_c = np.concatenate([hi_c, lo_c, bg_c])

            hb_np = np.array(h_pre[all_c])
            if rng.random() < 0.50 and seq_len > min_crop:
                crop_len = int(rng.integers(min_crop, seq_len + 1))
                crop_st = int(rng.integers(0, seq_len - crop_len + 1))
                hb_np = hb_np[:, crop_st:crop_st + crop_len, :]

            hb = torch.from_numpy(hb_np).to(device, non_blocking=True)
            pb = torch.from_numpy(g2_pre[all_c].astype(np.float32)).to(device, non_blocking=True)

            g2_dora = _forward_top_layers(top_layers, hb, pb, g2_len, device, amp, grad_ckpt=True)
            zd = F.normalize((g2_dora - g2_mu_t) / g2_sd_t, dim=-1)

            n_p = len(hi)
            z_hi, z_lo, z_bg = zd[:n_p], zd[n_p : 2 * n_p], zd[2 * n_p :]

            # 1. parameter-free graded prototype-cosine ranking directly on zd
            s_hi = _proto_score(z_hi, c_buf, p_buf, scale=8.0, tau=0.25)
            s_lo = _proto_score(z_lo, c_buf, p_buf, scale=8.0, tau=0.25)
            wt = torch.from_numpy(pair_w.astype(np.float32)).to(device)
            l_rank = (wt * F.softplus(-(s_hi - s_lo))).mean()

            # 2. parameter-free cross-artist multi-positive SupCon directly on zd
            l_sc = _cross_artist_supcon_loss(
                z_hi, z_lo, tr_art[hi], tr_art[lo], tr_src[hi], tr_src[lo], temp=0.15
            )

            # 3. light frozen-geometry preservation STRICTLY on unlabeled background items ONLY!
            frz_bg = torch.from_numpy(g2_frz[bg_c].astype(np.float32)).to(device, non_blocking=True)
            zf_bg = F.normalize((frz_bg - g2_mu_t) / g2_sd_t, dim=-1)
            l_cos = (1.0 - (z_bg * zf_bg).sum(dim=-1)).mean()
            l_rel = F.mse_loss(z_bg @ z_bg.T, zf_bg @ zf_bg.T)

            loss = l_rank + supcon_w * l_sc + lam_cos * l_cos + lam_rel * l_rel

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(dora_parameters(omar_model), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            ep_rank += float(l_rank.item())
            ep_sc += float(l_sc.item())
            ep_cos += float(l_cos.item())
            ep_rel += float(l_rel.item())
            n_steps_done += 1

        set_dora_train_mode(omar_model, False)
        val_m, c_buf, p_buf = _eval_and_refresh_prototypes(
            top_layers, cache, tr_items, tr_y, tr_src, val_items, val_y, bg_eval_sample,
            g2_mu_np, g2_sd_np, n_protos, device, amp,
        )
        rec = {
            "epoch": ep,
            "loss_rank": round(ep_rank / max(n_steps_done, 1), 4),
            "loss_supcon": round(ep_sc / max(n_steps_done, 1), 4),
            "loss_bg_cos": round(ep_cos / max(n_steps_done, 1), 5),
            "loss_bg_rel": round(ep_rel / max(n_steps_done, 1), 5),
            **val_m,
        }
        history.append(rec)
        print(f"[dora-remote] [{split_name}] epoch {ep:02d}/{epochs} {json.dumps(rec)}", flush=True)

        # healthy adaptation range: bg_frozen_cos >= 0.70 (prevents manifold collapse while allowing real movement)
        if val_m["bg_frozen_cos"] >= 0.70 and val_m["val_score"] > best_score + 1e-4:
            best_score = val_m["val_score"]
            best_epoch = ep
            best_dora_weights = copy.deepcopy(
                {n: (m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone(), m.magnitude.detach().cpu().clone())
                 for n, m in omar_model.named_modules() if hasattr(m, "lora_A")}
            )
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[dora-remote] [{split_name}] early stopping at epoch {ep} (best epoch {best_epoch})", flush=True)
                break

    if best_dora_weights is not None:
        with torch.no_grad():
            for n, m in omar_model.named_modules():
                if n in best_dora_weights:
                    a, b, mag = best_dora_weights[n]
                    m.lora_A.copy_(a.to(m.lora_A.device))
                    m.lora_B.copy_(b.to(m.lora_B.device))
                    m.magnitude.copy_(mag.to(m.magnitude.device))

    set_dora_train_mode(omar_model, False)
    adapter_path = out_dir / f"omar_dora_{split_name}.pt"
    meta = {
        "split": split_name,
        "best_epoch": best_epoch,
        "best_val_score": round(float(best_score), 5),
        "epoch0_frozen": ep0,
        "best_metrics": next((h for h in history if h["epoch"] == best_epoch), history[-1]),
        "train_seconds": round(time.time() - t0, 1),
        "n_dora_params": n_dora_params,
        "split_meta": split_data.get("meta", {}),
        "hparams": cfg,
    }
    save_dora_adapter(
        omar_model,
        adapter_path,
        config={"top_layers": cfg["top_layers"], "omar_model": cfg["omar_model"],
                "target_layers": list(range(start, depth))},
        meta=meta,
    )
    print(f"[dora-remote] [{split_name}] saved {adapter_path.name} ({adapter_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return {"adapter_path": str(adapter_path), "meta": meta, "history": history}


@torch.inference_mode()
def export_dora_embeddings(
    omar_model: nn.Module,
    cache: dict,
    manifest: dict[str, list[dict]],
    key_to_item: dict[str, int],
    split_name: str,
    meta: dict,
    out_dir: Path,
    device: str,
    amp: str,
) -> dict:
    """re-extract all items' multi-depth OMAR-RQ embeddings (G=3: frozen g0, frozen g1, adapted g2)."""
    t0 = time.time()
    set_dora_train_mode(omar_model, False)
    start = cache["start_layer"]
    top_layers = list(omar_model.net.layers[start:])
    all_idx = np.arange(len(key_to_item), dtype=np.int64)
    g2_all = extract_adapted_g2(top_layers, cache, all_idx, device, amp, batch_chunks=96)
    g0_all = cache["g0"].reshape(len(key_to_item), 3, -1)
    g1_all = cache["g1"].reshape(len(key_to_item), 3, -1)

    counts = {}
    for part in ("library", "candidates"):
        items = manifest.get(part, [])
        keys = [it["key"] for it in items]
        idx = np.array([key_to_item[k] for k in keys], dtype=np.int64)
        om = np.stack([
            g0_all[idx].astype(np.float16),
            g1_all[idx].astype(np.float16),
            g2_all[idx].astype(np.float16),
        ], axis=2)
        if len(keys) and not np.isfinite(om).all():
            raise RuntimeError(f"non-finite DoRA embeddings in {part}_{split_name}")
        p = out_dir / f"{part}_dora_{split_name}.npz"
        _save_npz_atomic(p, keys=np.array(keys), omar=om, meta=json.dumps({**meta, "part": part}))
        counts[part] = len(keys)
        print(f"[dora-remote] [{split_name}] wrote {p.name} shape={om.shape} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)
    return {"counts": counts, "extract_seconds": round(time.time() - t0, 1)}


@torch.inference_mode()
def verify_end_to_end(
    adapter_path: str,
    omar_id: str,
    groups: list[list[int]],
    chunks_root: str,
    sample_items: list[dict],
    npz_path: Path,
    device: str,
    amp: str,
) -> float:
    """verify loading the standalone adapter in OmarEncoder on raw audio matches cached extraction."""
    enc = OmarEncoder(omar_id, groups, device, amp=amp, dora_path=adapter_path)
    wav = np.concatenate([np.stack([load_chunk(os.path.join(chunks_root, c)) for c in it["chunks"]])
                          for it in sample_items], axis=0)
    out = enc(torch.from_numpy(wav)).view(len(sample_items), 3, len(groups), -1).cpu()
    with np.load(npz_path, allow_pickle=False) as d:
        k2i = {k: i for i, k in enumerate(d["keys"].tolist())}
        ref = torch.from_numpy(np.stack([d["omar"][k2i[it["key"]]] for it in sample_items]).astype(np.float32))
    cos = float(F.cosine_similarity(out.reshape(-1, out.shape[-1]), ref.reshape(-1, ref.shape[-1]), dim=-1).mean().item())
    del enc
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"[dora-remote] end-to-end smoke check ({Path(adapter_path).name}): cos={cos:.6f}", flush=True)
    return cos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--omar", default=OMAR_DEFAULT)
    ap.add_argument("--groups", default=json.dumps(GROUPS_DEFAULT))
    ap.add_argument("--top-layers", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lam-cos", type=float, default=0.8)
    ap.add_argument("--lam-rel", type=float, default=1.5)
    ap.add_argument("--supcon-weight", type=float, default=0.25)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--reuse-cache", help="optional existing h_pre.fp16 path to skip frozen prefix extraction")
    ap.add_argument("--frozen-groups-dir", help="optional directory containing g0.npy, g1.npy, g2_frz.npy")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = json.loads(a.groups)
    manifest = json.loads(Path(a.manifest).read_text())
    splits = json.loads(Path(a.splits).read_text())

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = _choose_train_amp(dev, a.amp)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    all_items = manifest.get("library", []) + manifest.get("candidates", [])
    key_to_item = {it["key"]: i for i, it in enumerate(all_items)}
    print(f"[dora-remote] device={dev} amp={amp} items={len(all_items)} splits={list(splits.keys())} "
          f"top_layers={a.top_layers} r={a.rank} alpha={a.alpha} lr={a.lr} lam_cos={a.lam_cos} lam_rel={a.lam_rel}",
          flush=True)

    from omar_rq import get_model
    t_load = time.time()
    omar = get_model(model_id=a.omar, device=dev).eval()
    print(f"[dora-remote] loaded {a.omar} in {time.time() - t_load:.1f}s (layers={len(omar.net.layers)})", flush=True)

    cache_file = a.reuse_cache or str(out_dir.parent / "h_pre.fp16")
    if a.reuse_cache and a.frozen_groups_dir and Path(a.reuse_cache).exists() and (Path(a.frozen_groups_dir) / "g2_frz.npy").exists():
        n_chunks = len(all_items) * 3
        fgd = Path(a.frozen_groups_dir)
        g0_arr = np.load(fgd / "g0.npy").astype(np.float16)
        g1_arr = np.load(fgd / "g1.npy").astype(np.float16)
        g2_frz_arr = np.load(fgd / "g2_frz.npy").astype(np.float16)
        emb_dim = int(g2_frz_arr.shape[-1])
        seq_len = int(Path(a.reuse_cache).stat().st_size // (n_chunks * emb_dim * 2))
        start = len(omar.net.layers) - a.top_layers
        g2_len = groups[2][1] - groups[2][0] + 1
        assert start == groups[2][0], f"reuse-cache requires start_layer={start} == g2_a={groups[2][0]}"
        ram_gb = _total_ram_gb()
        mm = _DiskChunkStore(a.reuse_cache, n_chunks, seq_len, emb_dim, drop_cache=(ram_gb < 28.0), readonly=True)
        g2_pre_arr = np.zeros((n_chunks, emb_dim), dtype=np.float16)
        h_chk = torch.from_numpy(np.array(mm[:12])).to(dev)
        pre_chk = torch.zeros((12, emb_dim), dtype=torch.float32, device=dev)
        with torch.inference_mode():
            rec = _forward_top_layers(list(omar.net.layers[start:]), h_chk, pre_chk, g2_len, dev, amp).cpu()
        ref = torch.from_numpy(g2_frz_arr[:12].astype(np.float32))
        smoke_cos = float(F.cosine_similarity(rec, ref, dim=-1).mean().item())
        print(f"[dora-remote] REUSED frozen cache ({n_chunks},{seq_len},{emb_dim}) | cache_cos={smoke_cos:.6f}", flush=True)
        if smoke_cos < 0.995:
            raise RuntimeError(f"reused cache mismatch: cos={smoke_cos:.6f}")
        cache = {
            "h_pre": mm, "g0": g0_arr, "g1": g1_arr, "g2_pre": g2_pre_arr, "g2_frz": g2_frz_arr,
            "seq_len": seq_len, "emb_dim": emb_dim, "start_layer": start, "g2_len": g2_len, "smoke_cos": smoke_cos,
        }
    else:
        cache = extract_frozen_cache(
            omar, all_items, a.chunks, groups, a.top_layers, cache_file, dev, amp, batch_items=24
        )

    start = cache["start_layer"]
    frozen_top_state = [
        {k: v.detach().cpu().clone() for k, v in omar.net.layers[l].state_dict().items()}
        for l in range(start, len(omar.net.layers))
    ]

    hparams = {
        "omar_model": a.omar,
        "top_layers": a.top_layers,
        "rank": a.rank,
        "alpha": a.alpha,
        "dropout": a.dropout,
        "epochs": a.epochs,
        "lr": a.lr,
        "lam_cos": a.lam_cos,
        "lam_rel": a.lam_rel,
        "supcon_weight": a.supcon_weight,
        "amp": amp,
    }

    summary = {"device": dev, "amp": amp, "items": len(all_items), "cache_smoke_cos": cache["smoke_cos"], "splits": {}}
    for split_name, split_data in splits.items():
        if any(hasattr(m, "lora_A") for m in omar.net.layers[start:].modules()):
            merge_dora(omar)
        tr_res = train_dora_split(
            omar, frozen_top_state, cache, key_to_item, split_name, split_data, hparams, out_dir, dev, amp
        )
        ex_res = export_dora_embeddings(
            omar, cache, manifest, key_to_item, split_name, tr_res["meta"], out_dir, dev, amp
        )
        merge_dora(omar)
        smoke_items = manifest.get("library", [])[:4]
        e2e_cos = verify_end_to_end(
            tr_res["adapter_path"], a.omar, groups, a.chunks, smoke_items,
            out_dir / f"library_dora_{split_name}.npz", dev, "fp16" if dev.startswith("cuda") else "fp32"
        )
        summary["splits"][split_name] = {**tr_res["meta"], **ex_res, "e2e_smoke_cos": round(e2e_cos, 6),
                                         "history": tr_res["history"]}

    (out_dir / "dora_summary.json").write_text(json.dumps(summary, indent=2))
    print("[dora-remote] ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
