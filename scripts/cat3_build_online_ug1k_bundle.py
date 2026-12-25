#!/usr/bin/env python3
"""cat3 local $0 CU: build fresh mmap-backed online_ug1k_bundle/ directory from the NEW v3_init.

Self-contained 128-user zero-leakage ug1k bundle for OnlineUG1kEvaluator (zero 35.88 GB RAM spike,
zero 1.28 TB zip rewrites):
  - aspects/arc_tokens/dynamics_16 extracted from NEW v3_init on all 17,303 ug1k tracks
  - window_feats.npy / window_aux.npy / window_mask.npy written incrementally via open_memmap
    in fp16/bool so joint-mode refresh_item_bank clears bank_stale cleanly (Killer #5) while
    keeping host RAM << 4 GB during both build and Colab eval
  - user history/pool/target arrays built from ug1k corpus c_splits (matches OnlineUG1kEvaluator)
  - manifest.json with v3_init_sha256 provenance + per-file SHA256 checksums + canonical bundle_sha256

Read-only on data/bench_underground_1k (corpus.sqlite opened ?mode=ro).
"""

from __future__ import annotations

import gc
import hashlib
import json
import mmap
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.format import open_memmap

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.audio_hstu.config import (  # noqa: E402
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_PAD,
    ENGAGEMENT_TIER_STICKY,
)
from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus  # noqa: E402
from eigenrhythm.bench.v2_suite import (  # noqa: E402
    _decode_chunk_to_stft,
    load_sqlite_catalog_keys_and_chunks,
)
from eigenrhythm.encoder_v3 import EncoderV3ChunkAggNet, EncoderV3Config  # noqa: E402

V3_INIT = _REPO_ROOT / "outputs/v3_731_v6e1_v3/v3_init_from_622b.pt"
OUT_BUNDLE = _REPO_ROOT / "outputs/v3_731_v6e1_v3/online_ug1k_bundle"
OUT_NPZ = OUT_BUNDLE  # backwards-compatible alias pointing to mmap directory bundle
UG1K_DIR = _REPO_ROOT / "data/bench_underground_1k"
BUNDLE_FORMAT_V1 = "online_ug1k_mmap_v1"
MAX_LEGACY_NPZ_BYTES = 2 * (1024 ** 3)  # refuse monolithic >2 GiB .npz zip blowup

N_USERS = 128
L_FAST = 256
L_SLOW = 256
SEED = 7
BATCH_TRACKS = 2   # minimal -- OOM at 16 and 4 under multi-cat memory pressure
NUM_WORKERS = 1    # minimal host-side decode buffering
CKPT_EVERY = 500   # flush memmaps + write tiny atomic extract_state.json every N tracks


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}")
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def compute_bundle_manifest_sha256(file_hashes: dict[str, str]) -> str:
    """Canonical SHA256 over sorted `filename:sha256` pairs for tamper-evident directory bundles."""
    h = hashlib.sha256()
    for fname in sorted(file_hashes):
        h.update(f"{fname}:{file_hashes[fname].strip().lower()}\n".encode("utf-8"))
    return h.hexdigest()


def _flush_and_drop_pages(mm: np.memmap | None) -> None:
    if mm is None:
        return
    mm.flush()
    raw_mm = getattr(mm, "_mmap", None)
    if raw_mm is not None and hasattr(mmap, "MADV_DONTNEED"):
        try:
            raw_mm.madvise(mmap.MADV_DONTNEED)
        except (AttributeError, OSError, ValueError):
            pass


def _write_array_npy_chunked(dst: Path, arr: np.ndarray, *, target_chunk_bytes: int = 32 * 1024 * 1024) -> None:
    """Write a numpy array (or memmap) to `dst` in bounded-RAM chunks without materializing full copies."""
    if isinstance(arr, np.memmap) and getattr(arr, "filename", None):
        if Path(arr.filename).resolve() == dst.resolve():
            _flush_and_drop_pages(arr)
            return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp_{dst.name}")
    mm = open_memmap(tmp, mode="w+", dtype=arr.dtype, shape=arr.shape)
    try:
        if arr.ndim == 0 or arr.size == 0:
            mm[...] = arr
        else:
            row_bytes = max(1, int(np.prod(arr.shape[1:])) * int(arr.dtype.itemsize))
            rows_per_chunk = max(1, int(target_chunk_bytes) // row_bytes)
            n_rows = int(arr.shape[0])
            for i0 in range(0, n_rows, rows_per_chunk):
                i1 = min(i0 + rows_per_chunk, n_rows)
                mm[i0:i1] = arr[i0:i1]
                _flush_and_drop_pages(mm)
        _flush_and_drop_pages(mm)
    finally:
        del mm
    os.replace(tmp, dst)


def extract_ug1k_aspects(
    encoder: EncoderV3ChunkAggNet,
    device: torch.device,
    bundle_dir: Path,
    *,
    v3_init_sha: str,
    save_windows: bool = True,
) -> dict[str, np.ndarray]:
    """Decode each ug1k track's 3 chunks ONCE and stream V3 outputs + windows directly into `.npy` memmaps.

    Resume-capable with ~200 B atomic `extract_state.json` (zero 35.88 GB RAM spike, zero 1.28 TB zip rewrites).
    Fail-closed on resume if state provenance sha256 != current v3_init_sha (prevents mixed versions).
    """
    bundle_dir = Path(bundle_dir)
    if bundle_dir.suffix == ".npz":
        bundle_dir = bundle_dir.with_suffix("")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    state_path = bundle_dir / "extract_state.json"

    db_p = UG1K_DIR / "corpus.sqlite"
    ch_dir = UG1K_DIR / "chunks"
    keys, cpaths = load_sqlite_catalog_keys_and_chunks(db_p, ch_dir, prefix="u", n_chunks=3)
    N = len(keys)
    S = len(cpaths[0])
    print(f"[bundle] N={N} tracks x {S} chunks, device={device}, save_windows={save_windows}, dir={bundle_dir}", flush=True)

    asp_path = bundle_dir / "aspects.npy"
    arc_path = bundle_dir / "arc_tokens.npy"
    dyn_path = bundle_dir / "dynamics_16.npy"
    wf_path = bundle_dir / "window_feats.npy"
    wa_path = bundle_dir / "window_aux.npy"
    wm_path = bundle_dir / "window_mask.npy"

    start_idx = 0
    window_feats: np.memmap | None = None
    window_aux: np.memmap | None = None
    window_mask: np.memmap | None = None

    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        ckpt_sha = str(st.get("v3_init_sha256", ""))
        if ckpt_sha.strip().lower() != v3_init_sha.strip().lower():
            raise ValueError(
                f"FAIL-CLOSED: partial extract_state v3_init_sha256={ckpt_sha[:12]!r} != current {v3_init_sha[:12]!r}; "
                "refusing to mix encoder versions on resume!"
            )
        if int(st.get("n_items", -1)) != N:
            raise ValueError(f"FAIL-CLOSED: partial extract_state n_items={st.get('n_items')} != {N}")
        start_idx = max(0, min(N, int(st.get("completed_tracks", 0))))
        aspects = open_memmap(asp_path, mode="r+")
        arc_tokens = open_memmap(arc_path, mode="r+")
        dynamics_16 = open_memmap(dyn_path, mode="r+")
        if save_windows:
            if not (wf_path.is_file() and wa_path.is_file() and wm_path.is_file()):
                raise ValueError("Partial extract_state missing window_feats/window_aux/window_mask .npy memmaps; restart fresh")
            window_feats = open_memmap(wf_path, mode="r+")
            window_aux = open_memmap(wa_path, mode="r+")
            window_mask = open_memmap(wm_path, mode="r+")
        print(f"[bundle] resuming mmap extraction: {start_idx}/{N} tracks done", flush=True)
    else:
        aspects = open_memmap(
            asp_path,
            mode="w+",
            dtype=np.float16,
            shape=(N, encoder.cfg.n_aspects, encoder.cfg.d_aspect),
        )
        arc_tokens = open_memmap(
            arc_path,
            mode="w+",
            dtype=np.float16,
            shape=(N, 4, encoder.cfg.d_aspect),
        )
        dynamics_16 = open_memmap(
            dyn_path,
            mode="w+",
            dtype=np.float16,
            shape=(N, encoder.cfg.dynamics_dim),
        )

    use_bf16 = device.type == "cuda"

    def _decode_track(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        fe_list, au_list = [], []
        for cp in paths:
            fe, au = _decode_chunk_to_stft(cp, short_pad_mode="tile", contiguous_energy_bands=False)
            fe_list.append(fe)
            au_list.append(au)
        return np.stack(fe_list, axis=0), np.stack(au_list, axis=0)

    def _flush_state(completed: int) -> None:
        _flush_and_drop_pages(aspects)
        _flush_and_drop_pages(arc_tokens)
        _flush_and_drop_pages(dynamics_16)
        _flush_and_drop_pages(window_feats)
        _flush_and_drop_pages(window_aux)
        _flush_and_drop_pages(window_mask)
        _write_json_atomic(
            state_path,
            {
                "v3_init_sha256": v3_init_sha,
                "n_items": N,
                "completed_tracks": int(completed),
                "save_windows": bool(save_windows),
            },
        )

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        for i0 in range(start_idx, N, BATCH_TRACKS):
            i1 = min(i0 + BATCH_TRACKS, N)
            B = i1 - i0
            res = list(pool.map(_decode_track, cpaths[i0:i1]))
            wf_np = np.stack([r[0] for r in res], axis=0)
            wa_np = np.stack([r[1] for r in res], axis=0)

            if save_windows:
                if window_feats is None:
                    window_feats = open_memmap(wf_path, mode="w+", dtype=np.float16, shape=(N, *wf_np.shape[1:]))
                    window_aux = open_memmap(wa_path, mode="w+", dtype=np.float16, shape=(N, *wa_np.shape[1:]))
                    window_mask = open_memmap(wm_path, mode="w+", dtype=np.bool_, shape=(N, S))
                wf_f16 = np.clip(wf_np, -65000.0, 65000.0).astype(np.float16)
                wa_f16 = np.clip(wa_np, -65000.0, 65000.0).astype(np.float16)
                assert np.isfinite(wf_f16).all() and np.isfinite(wa_f16).all()
                assert window_aux is not None and window_mask is not None
                window_feats[i0:i1] = wf_f16
                window_aux[i0:i1] = wa_f16
                window_mask[i0:i1] = True

            wf_t = torch.from_numpy(wf_np).to(device=device, dtype=torch.float32)
            wa_t = torch.from_numpy(wa_np).to(device=device, dtype=torch.float32)
            wm_t = torch.ones((B, S), device=device, dtype=torch.bool)

            B_, S_, C_, Tf_ = wf_t.shape
            flat_f = wf_t.reshape(B_ * S_, C_, Tf_)
            flat_a = wa_t.reshape(B_ * S_, *wa_t.shape[2:])
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if (use_bf16 and device.type == "cuda")
                else torch.amp.autocast("cpu", enabled=False)
            )
            with torch.no_grad(), amp_ctx:
                chunk_out = encoder.forward_chunk(flat_f, flat_a, include_cf=True, zero_taste_direct=False)
                chunk_aspects = chunk_out["chunk_aspects"].reshape(B_, S_, encoder.cfg.n_aspects, encoder.cfg.d_aspect)
                chunk_dyn = chunk_out["dynamics_16"].reshape(B_, S_, encoder.cfg.dynamics_dim)
                agg = encoder.agg_net(
                    chunk_aspects,
                    chunk_dyn,
                    wm_t,
                    rel_pos=None,
                    duration_sec=None,
                    zero_taste_direct=False,
                )
            asp = F.normalize(agg["aspects"].float(), dim=-1).cpu().numpy()
            arc = F.normalize(agg["arc_tokens"].float(), dim=-1).cpu().numpy()
            dyn = agg["dynamics_16"].float().cpu().numpy()
            assert np.isfinite(asp).all() and np.isfinite(arc).all() and np.isfinite(dyn).all()
            aspects[i0:i1] = asp.astype(np.float16)
            arc_tokens[i0:i1] = arc.astype(np.float16)
            dynamics_16[i0:i1] = dyn.astype(np.float16)

            if (i1 % CKPT_EVERY == 0) or (i1 == N):
                _flush_state(i1)

            if (i1 == N) or ((i0 // BATCH_TRACKS) % 200 == 0):
                dt_s = time.perf_counter() - t0
                done = i1 - start_idx
                rate = done / max(dt_s, 1e-6)
                print(f"  [bundle] {i1}/{N} ({100.0*i1/N:.1f}%) rate={rate:.1f} trk/s elapsed={dt_s:.1f}s", flush=True)

            del res, wf_np, wa_np, wf_t, wa_t, wm_t, flat_f, flat_a, chunk_out, chunk_aspects, chunk_dyn, agg, asp, arc, dyn
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    _flush_state(N)
    out: dict[str, np.ndarray] = {
        "aspects": aspects,
        "arc_tokens": arc_tokens,
        "dynamics_16": dynamics_16,
        "keys": np.asarray(keys),
    }
    if save_windows and window_feats is not None and window_aux is not None and window_mask is not None:
        out["window_feats"] = window_feats
        out["window_aux"] = window_aux
        out["window_mask"] = window_mask
    return out


def build_user_arrays(n_users: int = N_USERS, l_fast: int = L_FAST, l_slow: int = L_SLOW, seed: int = SEED) -> dict[str, np.ndarray]:
    """Build self-contained user arrays exactly as OnlineUG1kEvaluator does from ug1k corpus c_splits."""
    corpus = load_ug1k_corpus(UG1K_DIR, r6_seed=seed)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    all_splits = corpus["c_splits"]
    splits = all_splits[: max(2, min(int(n_users), len(all_splits)))]
    U = len(splits)

    h_idx = np.zeros((U, l_fast), dtype=np.int64)
    h_mask = np.zeros((U, l_fast), dtype=bool)
    h_tier = np.full((U, l_fast), ENGAGEMENT_TIER_PAD, dtype=np.int64)
    h_dt = np.zeros((U, l_fast), dtype=np.float32)
    h_sess = np.zeros((U, l_fast), dtype=np.int64)
    h_plays = np.zeros((U, l_fast), dtype=np.float32)
    h_comp = np.ones((U, l_fast), dtype=np.float32)
    s_idx = np.zeros((U, l_slow), dtype=np.int64)
    s_plays = np.zeros((U, l_slow), dtype=np.float32)
    s_sticky = np.zeros((U, l_slow), dtype=np.float32)
    s_mask = np.zeros((U, l_slow), dtype=bool)
    pools: list[np.ndarray] = []
    targets: list[set[int]] = []

    for u_i, sp in enumerate(splits):
        ev = sp.train_events
        if not ev:
            seen = np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))
            pools.append(np.where(~np.isin(arts, seen))[0])
            targets.append(set(int(x) for x in sp.test_tracks))
            continue
        cum_counts: dict[int, int] = {}
        ev_plays = np.empty(len(ev), dtype=np.float32)
        ev_dt = np.empty(len(ev), dtype=np.float32)
        ev_sess = np.empty(len(ev), dtype=np.int64)
        sess = 0
        prev_ts = int(ev[0][0])
        for j, (ts, tid) in enumerate(ev):
            t_int = int(tid)
            c = cum_counts.get(t_int, 0) + 1
            cum_counts[t_int] = c
            ev_plays[j] = float(c)
            dt = max(0, int(ts) - prev_ts) if j > 0 else 0
            if j > 0 and dt >= 1800:
                sess += 1
            prev_ts = int(ts)
            ev_dt[j] = float(dt)
            ev_sess[j] = sess
        start = max(0, len(ev) - l_fast)
        ev_f = ev[start:]
        pl_f = ev_plays[start:]
        dt_f = ev_dt[start:]
        sess_f = ev_sess[start:]
        for j, (_ts, tid) in enumerate(ev_f):
            h_idx[u_i, j] = int(tid)
            h_mask[u_i, j] = True
            h_dt[u_i, j] = dt_f[j]
            h_sess[u_i, j] = sess_f[j]
            h_plays[u_i, j] = pl_f[j]
            h_tier[u_i, j] = ENGAGEMENT_TIER_STICKY if pl_f[j] >= 3.0 else ENGAGEMENT_TIER_EXPLORATORY
        items_sorted = sorted(cum_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:l_slow]
        for j, (tid, cnt) in enumerate(items_sorted):
            s_idx[u_i, j] = int(tid)
            s_plays[u_i, j] = float(cnt)
            s_sticky[u_i, j] = 1.0 if cnt >= 3 else 0.0
            s_mask[u_i, j] = True
        seen = np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))
        pools.append(np.where(~np.isin(arts, seen))[0])
        targets.append(set(int(x) for x in sp.test_tracks))

    pool_ptr = np.zeros((U + 1,), dtype=np.int64)
    target_ptr = np.zeros((U + 1,), dtype=np.int64)
    for i in range(U):
        pool_ptr[i + 1] = pool_ptr[i] + len(pools[i])
        target_ptr[i + 1] = target_ptr[i] + len(targets[i])
    pool_idx = np.concatenate(pools).astype(np.int32) if pools else np.zeros((0,), dtype=np.int32)
    target_idx = np.concatenate([np.fromiter(t, dtype=np.int64) for t in targets]).astype(np.int32) if targets else np.zeros((0,), dtype=np.int32)

    return {
        "arts": arts.astype(np.int32),
        "h_idx": h_idx, "h_mask": h_mask, "h_tier": h_tier, "h_dt": h_dt,
        "h_sess": h_sess, "h_plays": h_plays, "h_comp": h_comp,
        "s_idx": s_idx, "s_plays": s_plays, "s_sticky": s_sticky, "s_mask": s_mask,
        "pool_ptr": pool_ptr, "pool_idx": pool_idx,
        "target_ptr": target_ptr, "target_idx": target_idx,
        "n_users_actual": np.asarray(U),
    }


def save_online_ug1k_bundle(
    out_path: Path,
    *,
    ext: dict[str, np.ndarray],
    udata: dict[str, np.ndarray],
    v3_init_sha: str,
    aspect_zca_enabled: bool = False,
    zca_mu: np.ndarray | None = None,
    zca_mat: np.ndarray | None = None,
    zca_transform_sha256: str | None = None,
) -> str:
    """Write self-contained online_ug1k bundle with window_feats/aux/mask (Killer #5 + B4 mmap).

    Primary format (directory path, suffix != '.npz'):
      Memory-mapped `.npy` directory (`online_ug1k_bundle/`) + atomic `manifest.json` storing
      per-file SHA256s and canonical `bundle_sha256` (zero 35.88 GB RAM spike, zero zip rewrites).
    Legacy tiny test fixture format (suffix == '.npz'):
      Allowed ONLY when uncompressed array payload <= 2 GiB (fail-closed against 35.88 GB zip OOM).
    """
    for req_w in ("window_feats", "window_aux", "window_mask"):
        if req_w not in ext:
            raise ValueError(
                f"FAIL-CLOSED (Killer #5): online_ug1k_bundle requires {req_w!r} so joint-mode "
                "OnlineUG1kEvaluator.refresh_item_bank clears bank_stale!"
            )

    out_path = Path(out_path)
    arrays_to_save: dict[str, np.ndarray] = {
        # V3 item bank
        "aspects": ext["aspects"],
        "arc_tokens": ext["arc_tokens"],
        "dynamics_16": ext["dynamics_16"],
        # Window arrays required for joint-mode live bank refresh (Killer #5)
        "window_feats": ext["window_feats"],
        "window_aux": ext["window_aux"],
        "window_mask": ext["window_mask"],
        # Self-contained user data
        "arts": udata["arts"],
        "h_idx": udata["h_idx"],
        "h_mask": udata["h_mask"],
        "h_tier": udata["h_tier"],
        "h_dt": udata["h_dt"],
        "h_sess": udata["h_sess"],
        "h_plays": udata["h_plays"],
        "h_comp": udata["h_comp"],
        "s_idx": udata["s_idx"],
        "s_plays": udata["s_plays"],
        "s_sticky": udata["s_sticky"],
        "s_mask": udata["s_mask"],
        "pool_ptr": udata["pool_ptr"],
        "pool_idx": udata["pool_idx"],
        "target_ptr": udata["target_ptr"],
        "target_idx": udata["target_idx"],
    }
    if zca_mu is not None and zca_mat is not None:
        arrays_to_save["zca_mu"] = np.asarray(zca_mu, dtype=np.float32)
        arrays_to_save["zca_mat"] = np.asarray(zca_mat, dtype=np.float32)

    if out_path.suffix == ".npz":
        total_bytes = sum(int(arr.nbytes) for arr in arrays_to_save.values())
        if total_bytes > MAX_LEGACY_NPZ_BYTES:
            raise ValueError(
                f"FAIL-CLOSED (B4): refusing to pack {total_bytes / (1024 ** 3):.2f} GiB into monolithic .npz "
                f"(exceeds {MAX_LEGACY_NPZ_BYTES / (1024 ** 3):.1f} GiB limit); pass a directory path "
                "(e.g. online_ug1k_bundle/) to write memory-mapped .npy files!"
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(f".tmp_{out_path.name}")
        arr_hashes: dict[str, str] = {}
        for k_arr, v_arr in arrays_to_save.items():
            h_arr = hashlib.sha256()
            h_arr.update(f"{tuple(v_arr.shape)}:{v_arr.dtype.str}:".encode("utf-8"))
            h_arr.update(np.ascontiguousarray(v_arr).tobytes())
            arr_hashes[k_arr] = h_arr.hexdigest()
        npz_payload: dict[str, Any] = dict(arrays_to_save)
        npz_payload["v3_init_sha256"] = np.asarray(v3_init_sha)
        npz_payload["aspect_zca_enabled"] = np.asarray(bool(aspect_zca_enabled), dtype=np.bool_)
        npz_payload["n_users"] = np.asarray(int(udata["n_users_actual"]))
        npz_payload["array_sha256_json"] = np.asarray(json.dumps(arr_hashes, sort_keys=True))
        if zca_transform_sha256 is not None:
            npz_payload["zca_transform_sha256"] = np.asarray(str(zca_transform_sha256))
        np.savez(tmp, **npz_payload)
        tmp.replace(out_path)
        return sha256_file(out_path)

    # Primary B4 format: memory-mapped .npy directory + atomic manifest.json with per-file SHA256s
    out_path.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}
    file_hashes: dict[str, str] = {}
    for k_arr, v_arr in arrays_to_save.items():
        fname = f"{k_arr}.npy"
        fpath = out_path / fname
        _write_array_npy_chunked(fpath, v_arr)
        f_sha = sha256_file(fpath)
        file_hashes[fname] = f_sha
        files_meta[fname] = {
            "sha256": f_sha,
            "bytes": int(fpath.stat().st_size),
            "shape": [int(d) for d in v_arr.shape],
            "dtype": str(v_arr.dtype),
        }

    bundle_sha = compute_bundle_manifest_sha256(file_hashes)
    manifest: dict[str, Any] = {
        "format": BUNDLE_FORMAT_V1,
        "v3_init_sha256": str(v3_init_sha).strip().lower(),
        "aspect_zca_enabled": bool(aspect_zca_enabled),
        "n_items": int(ext["aspects"].shape[0]),
        "n_users": int(udata["n_users_actual"]),
        "l_fast": int(udata["h_idx"].shape[1]),
        "l_slow": int(udata["s_idx"].shape[1]),
        "has_windows": True,
        "files": files_meta,
        "bundle_sha256": bundle_sha,
    }
    if zca_transform_sha256 is not None:
        manifest["zca_transform_sha256"] = str(zca_transform_sha256).strip().lower()
    _write_json_atomic(out_path / "manifest.json", manifest)
    return bundle_sha


def main() -> int:
    t0 = time.monotonic()
    v3_init_sha = sha256_file(V3_INIT)
    print(f"[bundle] v3_init={V3_INIT} sha256={v3_init_sha}", flush=True)

    payload = torch.load(V3_INIT, map_location="cpu", weights_only=False)
    enc_cfg = EncoderV3Config.from_dict(payload["encoder_cfg"])
    encoder = EncoderV3ChunkAggNet(enc_cfg).eval()
    encoder.load_state_dict(payload["encoder_state"], strict=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = encoder.to(dev).eval()
    print(f"[bundle] encoder loaded on {dev}", flush=True)

    ext = extract_ug1k_aspects(encoder, dev, OUT_BUNDLE, v3_init_sha=v3_init_sha, save_windows=True)
    N = int(ext["aspects"].shape[0])
    print(f"[bundle] extracted mmap aspects + windows for {N} tracks into {OUT_BUNDLE}", flush=True)

    udata = build_user_arrays()
    assert int(udata["arts"].shape[0]) == N, f"arts N={udata['arts'].shape[0]} != aspects N={N}"
    print(f"[bundle] user arrays: U={int(udata['n_users_actual'])}", flush=True)

    bundle_sha = save_online_ug1k_bundle(
        OUT_BUNDLE,
        ext=ext,
        udata=udata,
        v3_init_sha=v3_init_sha,
        aspect_zca_enabled=False,
    )
    (OUT_BUNDLE / "extract_state.json").unlink(missing_ok=True)

    summary = {
        "status": "completed",
        "format": BUNDLE_FORMAT_V1,
        "bundle_path": str(OUT_BUNDLE),
        "bundle_sha256": bundle_sha,
        "v3_init_sha256": v3_init_sha,
        "has_windows": True,
        "n_items": N,
        "n_users": int(udata["n_users_actual"]),
        "l_fast": L_FAST,
        "l_slow": L_SLOW,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    summary_path = OUT_BUNDLE.parent / "online_ug1k_bundle_summary.json"
    _write_json_atomic(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[bundle] PASS bundle_sha256={bundle_sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
