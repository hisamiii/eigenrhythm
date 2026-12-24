#!/usr/bin/env python3
"""cat3 local $0 CU: build fresh online_ug1k_bundle.npz from the NEW v3_init.

Self-contained 128-user zero-leakage ug1k bundle for OnlineUG1kEvaluator:
  - aspects/arc_tokens/dynamics_16 extracted from NEW v3_init on all 17,303 ug1k tracks
  - window_feats/window_aux/window_mask saved in fp16/bool so joint-mode refresh_item_bank
    clears bank_stale cleanly (Killer #5)
  - user history/pool/target arrays built from ug1k corpus c_splits (matches OnlineUG1kEvaluator)
  - v3_init_sha256 provenance metadata (verified on resume so partial ckpts never mix versions)

Read-only on data/bench_underground_1k (corpus.sqlite opened ?mode=ro).
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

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
OUT_NPZ = _REPO_ROOT / "outputs/v3_731_v6e1_v3/online_ug1k_bundle.npz"
UG1K_DIR = _REPO_ROOT / "data/bench_underground_1k"

N_USERS = 128
L_FAST = 256
L_SLOW = 256
SEED = 7
BATCH_TRACKS = 2   # minimal -- OOM at 16 and 4 under multi-cat memory pressure
NUM_WORKERS = 1    # minimal host-side decode buffering
CKPT_EVERY = 500   # save partial results every N tracks for resume support


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def extract_ug1k_aspects(
    encoder: EncoderV3ChunkAggNet,
    device: torch.device,
    ckpt_path: Path,
    *,
    v3_init_sha: str,
    save_windows: bool = True,
) -> dict[str, np.ndarray]:
    """Decode each ug1k track's 3 chunks ONCE and extract V3 song-level outputs + window arrays.

    Resume-capable: saves partial results to ckpt_path every CKPT_EVERY tracks.
    Fail-closed on resume if ckpt provenance sha256 != current v3_init_sha (prevents mixed versions).
    """
    db_p = UG1K_DIR / "corpus.sqlite"
    ch_dir = UG1K_DIR / "chunks"
    keys, cpaths = load_sqlite_catalog_keys_and_chunks(db_p, ch_dir, prefix="u", n_chunks=3)
    N = len(keys)
    S = len(cpaths[0])
    print(f"[bundle] N={N} tracks x {S} chunks, device={device}, save_windows={save_windows}", flush=True)

    start_idx = 0
    window_feats: np.ndarray | None = None
    window_aux: np.ndarray | None = None
    window_mask: np.ndarray | None = None

    if ckpt_path.exists():
        try:
            with np.load(ckpt_path, allow_pickle=False) as z:
                ckpt_sha = str(np.asarray(z["v3_init_sha256"]).item()) if "v3_init_sha256" in z.files else ""
                if ckpt_sha.strip().lower() != v3_init_sha.strip().lower():
                    raise ValueError(
                        f"FAIL-CLOSED: partial ckpt v3_init_sha256={ckpt_sha[:12]!r} != current {v3_init_sha[:12]!r}; "
                        "refusing to mix encoder versions on resume!"
                    )
                start_idx = int(z["completed_tracks"].item())
                aspects = np.asarray(z["aspects"])
                arc_tokens = np.asarray(z["arc_tokens"])
                dynamics_16 = np.asarray(z["dynamics_16"])
                if save_windows:
                    if "window_feats" in z.files and "window_aux" in z.files and "window_mask" in z.files:
                        window_feats = np.asarray(z["window_feats"])
                        window_aux = np.asarray(z["window_aux"])
                        window_mask = np.asarray(z["window_mask"], dtype=bool)
                    else:
                        raise ValueError("Partial ckpt missing window_feats/window_aux/window_mask; restart fresh")
            print(f"[bundle] resuming from ckpt: {start_idx}/{N} tracks done", flush=True)
        except ValueError:
            raise
        except Exception as e:
            print(f"[bundle] ckpt load failed ({e}), starting fresh", flush=True)
            start_idx = 0

    if start_idx == 0:
        aspects = np.empty((N, encoder.cfg.n_aspects, encoder.cfg.d_aspect), dtype=np.float16)
        arc_tokens = np.empty((N, 4, encoder.cfg.d_aspect), dtype=np.float16)
        dynamics_16 = np.empty((N, encoder.cfg.dynamics_dim), dtype=np.float16)

    use_bf16 = device.type == "cuda"

    def _decode_track(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        fe_list, au_list = [], []
        for cp in paths:
            fe, au = _decode_chunk_to_stft(cp, short_pad_mode="tile", contiguous_energy_bands=False)
            fe_list.append(fe)
            au_list.append(au)
        return np.stack(fe_list, axis=0), np.stack(au_list, axis=0)

    def _save_ckpt(completed: int) -> None:
        tmp = ckpt_path.with_name(f".tmp_{ckpt_path.name}")
        ckpt_arrays: dict[str, Any] = {
            "aspects": aspects,
            "arc_tokens": arc_tokens,
            "dynamics_16": dynamics_16,
            "completed_tracks": np.asarray(completed),
            "v3_init_sha256": np.asarray(v3_init_sha),
        }
        if save_windows and window_feats is not None and window_aux is not None and window_mask is not None:
            ckpt_arrays["window_feats"] = window_feats
            ckpt_arrays["window_aux"] = window_aux
            ckpt_arrays["window_mask"] = window_mask
        np.savez(tmp, **ckpt_arrays)
        tmp.replace(ckpt_path)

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
                    window_feats = np.zeros((N, *wf_np.shape[1:]), dtype=np.float16)
                    window_aux = np.zeros((N, *wa_np.shape[1:]), dtype=np.float16)
                    window_mask = np.zeros((N, S), dtype=bool)
                wf_f16 = np.clip(wf_np, -65000.0, 65000.0).astype(np.float16)
                wa_f16 = np.clip(wa_np, -65000.0, 65000.0).astype(np.float16)
                assert np.isfinite(wf_f16).all() and np.isfinite(wa_f16).all()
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
                _save_ckpt(i1)

            if (i1 == N) or ((i0 // BATCH_TRACKS) % 200 == 0):
                dt_s = time.perf_counter() - t0
                done = i1 - start_idx
                rate = done / max(dt_s, 1e-6)
                print(f"  [bundle] {i1}/{N} ({100.0*i1/N:.1f}%) rate={rate:.1f} trk/s elapsed={dt_s:.1f}s", flush=True)

            del res, wf_np, wa_np, wf_t, wa_t, wm_t, flat_f, flat_a, chunk_out, chunk_aspects, chunk_dyn, agg, asp, arc, dyn
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    _save_ckpt(N)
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
    out_npz: Path,
    *,
    ext: dict[str, np.ndarray],
    udata: dict[str, np.ndarray],
    v3_init_sha: str,
    aspect_zca_enabled: bool = False,
) -> str:
    """Write self-contained online_ug1k_bundle.npz including window_feats/aux/mask (Killer #5)."""
    for req_w in ("window_feats", "window_aux", "window_mask"):
        if req_w not in ext:
            raise ValueError(
                f"FAIL-CLOSED (Killer #5): online_ug1k_bundle requires {req_w!r} so joint-mode "
                "OnlineUG1kEvaluator.refresh_item_bank clears bank_stale!"
            )
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(f".tmp_{out_npz.name}")
    np.savez(
        tmp,
        # V3 item bank (from NEW v3_init)
        aspects=ext["aspects"],
        arc_tokens=ext["arc_tokens"],
        dynamics_16=ext["dynamics_16"],
        # Window arrays required for joint-mode live bank refresh (Killer #5)
        window_feats=ext["window_feats"],
        window_aux=ext["window_aux"],
        window_mask=ext["window_mask"],
        # Self-contained user data
        arts=udata["arts"],
        h_idx=udata["h_idx"], h_mask=udata["h_mask"], h_tier=udata["h_tier"],
        h_dt=udata["h_dt"], h_sess=udata["h_sess"], h_plays=udata["h_plays"], h_comp=udata["h_comp"],
        s_idx=udata["s_idx"], s_plays=udata["s_plays"], s_sticky=udata["s_sticky"], s_mask=udata["s_mask"],
        pool_ptr=udata["pool_ptr"], pool_idx=udata["pool_idx"],
        target_ptr=udata["target_ptr"], target_idx=udata["target_idx"],
        # Provenance (wave-7 p0-3: single key, must match --online-ug1k-expected-sha256)
        v3_init_sha256=np.asarray(v3_init_sha),
        aspect_zca_enabled=np.asarray(bool(aspect_zca_enabled), dtype=np.bool_),
        n_users=np.asarray(int(udata["n_users_actual"])),
    )
    tmp.replace(out_npz)
    return sha256_file(out_npz)


def main() -> int:
    t0 = time.monotonic()
    v3_init_sha = sha256_file(V3_INIT)
    print(f"[bundle] v3_init={V3_INIT} sha256={v3_init_sha}", flush=True)

    payload = torch.load(V3_INIT, map_location="cpu", weights_only=False)
    enc_cfg = EncoderV3Config(**payload["encoder_cfg"])
    encoder = EncoderV3ChunkAggNet(enc_cfg).eval()
    encoder.load_state_dict(payload["encoder_state"], strict=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = encoder.to(dev).eval()
    print(f"[bundle] encoder loaded on {dev}", flush=True)

    ckpt_path = OUT_NPZ.parent / "bundle_extract_ckpt.npz"
    ext = extract_ug1k_aspects(encoder, dev, ckpt_path, v3_init_sha=v3_init_sha, save_windows=True)
    N = int(ext["aspects"].shape[0])
    print(f"[bundle] extracted aspects + windows for {N} tracks", flush=True)
    ckpt_path.unlink(missing_ok=True)

    udata = build_user_arrays()
    assert int(udata["arts"].shape[0]) == N, f"arts N={udata['arts'].shape[0]} != aspects N={N}"
    print(f"[bundle] user arrays: U={int(udata['n_users_actual'])}", flush=True)

    bundle_sha = save_online_ug1k_bundle(
        OUT_NPZ,
        ext=ext,
        udata=udata,
        v3_init_sha=v3_init_sha,
        aspect_zca_enabled=False,
    )

    summary = {
        "status": "completed",
        "bundle_path": str(OUT_NPZ),
        "bundle_sha256": bundle_sha,
        "v3_init_sha256": v3_init_sha,
        "has_windows": True,
        "n_items": N,
        "n_users": int(udata["n_users_actual"]),
        "l_fast": L_FAST,
        "l_slow": L_SLOW,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    summary_path = OUT_NPZ.parent / "online_ug1k_bundle_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[bundle] PASS bundle_sha256={bundle_sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
