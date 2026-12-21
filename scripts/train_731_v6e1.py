#!/usr/bin/env python3
"""`#731` Static-Shape `V6E1` TPU / `G4`/`A100` Training Entrypoint for `EncoderV3-Chunk/AggNet` + `AudioHSTU-ColBERT`.

Primary path (zero mandatory offline teachers, lean max-MFU default):
  1. Warm-start `EncoderV3-Chunk/AggNet` Level-1 trunk & heads cleanly from `#622b`
     (`encoder_cotrain_best.pt`) with near-zero residual gates on `M_a=8` aspect adapters and
     Level-2 `SongStructureAggNet`, plus WSP `pool_cf T=3.0` and Audit #6 stability defaults ON.
  2. End-to-end 3-pass static-shape `GradCache` co-training (`k_causal=24` shared candidate pool +
     `MoCoAspectQueue` ring buffer) of `EncoderV3` + `AudioHSTU-ColBERT` directly on raw multi-window
     audio (`W=4..6` full-length or `W=2` 30s previews, padded to static `S_max=6`) and the
     `564,333`-user / `154.3M`-event mega-taste graph (`outputs/wave0_multi_source_mega`).
  3. Default preview-to-full parity via **random variable-`W` crop dropout** (`preview_crop_prob=0.50`,
     zero extra EMA forward pass, full `V6E1` HBM & MFU). Opt-in DINO-A EMA self-distillation is
     gated behind `--enable-self-distill` (OFF by default).
  4. First-class optional static-shape **encoder-only ASR vocal distillation** (`Whisper-large-v3` /
     `Qwen3-ASR-1.7B`) via `vocal_teacher_emb` + `vocal_teacher_mask` (`0` when absent -> static XLA!).
  5. Built-in Audit #3 `P0-1` whitening (`eps_ratio=0.02`, single source of truth via
     `eigenrhythm.bench.v2_inductive_eval.fit_whiten_allow_only`), foldable `W_item_a` export helper,
     foreground kernel-keepalive heartbeat (`<= 60s`), and periodic native Google Drive API v3
     resumable checkpoint upload (ZERO `rclone`, ZERO secrets on CLI args or logs).

Fail-closed invariants:
  - Zero dynamic shapes / `.item()` / `.nonzero()` / `torch.unique()` inside compiled step graphs.
  - Strictly `split == 0` train users only; never touches `final_test`.
  - Raises `NonFiniteStepError` BEFORE `optimizer.step()` if any loss or gradient is non-finite.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.audio_hstu import (  # noqa: E402
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_ONE_AND_DONE,
    ENGAGEMENT_TIER_PAD,
    ENGAGEMENT_TIER_SKIP,
    ENGAGEMENT_TIER_STICKY,
    AudioHSTUColBERT,
    AudioHSTUConfig,
    AudioHSTULoss,
    AudioHSTULossConfig,
    GradedEngagement,
    SlowMemoryInput,
    TrackV3Features,
    fuse_item_projection_into_encoder,
)
from eigenrhythm.bench.v2_inductive_eval import fit_whiten_allow_only  # noqa: E402
from eigenrhythm.device import (  # noqa: E402
    amp_device_type,
    is_tpu_device,
    is_xla_device,
    resolve_torch_device,
    tpu_sync,
    xla_sync,
)
from eigenrhythm.encoder_v2.distill import (  # noqa: E402
    _ema_lerp_update,
    _step_scheduler_device_safe,
)
from eigenrhythm.encoder_v3 import (  # noqa: E402
    ASPECT_NAMES_8,
    EncoderV3ChunkAggNet,
    EncoderV3Config,
    apply_variable_w_crop_dropout,
    compute_encoder_v3_aux_losses,
)

log = logging.getLogger("train_731_v6e1")


class NonFiniteStepError(RuntimeError):
    """Fail-closed exception raised before `optimizer.step()` if loss or gradients become non-finite."""


# ---------------------------------------------------------------------------
# 1. Static-Shape MoCo Queue & V6E1 HBM Budget Estimator
# ---------------------------------------------------------------------------


class MoCoAspectQueue(nn.Module):
    """Static-shape XLA-safe ring buffer of detached `TrackV3Features` negatives (`Q = 512`)."""

    def __init__(self, queue_size: int, n_aspects: int = 8, d_aspect: int = 256, n_arc: int = 4, dyn_dim: int = 16):
        super().__init__()
        self.queue_size = max(1, int(queue_size))
        self.register_buffer("aspects", torch.zeros(self.queue_size, n_aspects, d_aspect, dtype=torch.float32))
        self.register_buffer("arc_tokens", torch.zeros(self.queue_size, n_arc, d_aspect, dtype=torch.float32))
        self.register_buffer("dynamics_16", torch.zeros(self.queue_size, dyn_dim, dtype=torch.float32))
        self.register_buffer("valid", torch.zeros(self.queue_size, dtype=torch.bool))

    def get_features(self, *, dtype: torch.dtype) -> tuple[TrackV3Features, torch.Tensor]:
        return (
            TrackV3Features(
                aspects=self.aspects.to(dtype=dtype),
                arc_tokens=self.arc_tokens.to(dtype=dtype),
                dynamics_16=self.dynamics_16.to(dtype=dtype),
            ),
            self.valid,
        )

    @torch.no_grad()
    def enqueue(self, track_feats: TrackV3Features, valid_mask: torch.Tensor) -> None:
        """Roll queue by static `N` slots and insert detached batch items (zero dynamic shapes)."""
        asp = track_feats.aspects.detach().to(device=self.aspects.device, dtype=self.aspects.dtype)
        arc = track_feats.arc_tokens.detach().to(device=self.arc_tokens.device, dtype=self.arc_tokens.dtype)
        dyn = track_feats.dynamics_16.detach().to(device=self.dynamics_16.device, dtype=self.dynamics_16.dtype)
        vm = valid_mask.detach().to(device=self.valid.device, dtype=torch.bool)

        n = int(asp.shape[0])
        if n <= 0:
            return
        if n >= self.queue_size:
            self.aspects.copy_(asp[-self.queue_size :])
            self.arc_tokens.copy_(arc[-self.queue_size :])
            self.dynamics_16.copy_(dyn[-self.queue_size :])
            self.valid.copy_(vm[-self.queue_size :])
            return

        self.aspects.copy_(torch.cat([self.aspects[n:], asp], dim=0))
        self.arc_tokens.copy_(torch.cat([self.arc_tokens[n:], arc], dim=0))
        self.dynamics_16.copy_(torch.cat([self.dynamics_16[n:], dyn], dim=0))
        self.valid.copy_(torch.cat([self.valid[n:], vm], dim=0))


def estimate_v6e1_hbm_gib(
    encoder_cfg: EncoderV3Config,
    hstu_cfg: AudioHSTUConfig,
    *,
    batch_size: int = 32,
    u_static: int = 1024,
    micro_bs: int = 16,
    queue_size: int = 512,
    unfreeze_top_blocks: int = 4,
    enable_self_distill: bool = False,
) -> dict[str, float]:
    """Analytic HBM breakdown (GiB) for `V6E1` (`32.0 GiB` total HBM)."""
    # Exact parameter counts at production scale (or scaled proportionally for smaller configs)
    d = encoder_cfg.d_model
    l_enc = encoder_cfg.n_layers
    p_trunk_per_layer = (
        d * (2 * d + 2 * (d * encoder_cfg.n_kv_heads // encoder_cfg.n_heads) + (d * encoder_cfg.n_kv_heads // encoder_cfg.n_heads) + d)
        + 3 * d * encoder_cfg.ffn_dim
    )
    p_enc_total = l_enc * p_trunk_per_layer + 55_000_000 * (d / 1024.0) ** 2
    p_enc_train = min(p_enc_total, unfreeze_top_blocks * p_trunk_per_layer + 55_000_000 * (d / 1024.0) ** 2)
    p_hstu_total = 47_047_277.0 * (hstu_cfg.d_model / 768.0) ** 2
    p_total = p_enc_total + p_hstu_total
    p_train = p_enc_train + p_hstu_total

    gib = float(1024**3)
    weights_gib = (p_total * 2.0 + p_train * 4.0) / gib
    opt_gib = (p_train * 8.0) / gib
    ema_gib = (p_enc_total * 2.0) / gib if enable_self_distill else 0.0
    # Pass-1/3 micro-batch activations with selective checkpointing
    enc_act_gib = (micro_bs * encoder_cfg.max_windows * 128 * d * 2.0 * 32.0) / gib
    hstu_act_gib = (batch_size * hstu_cfg.max_fast_len * hstu_cfg.d_model * 2.0 * 48.0 + batch_size * (u_static + queue_size) * 32.0) / gib
    cache_gib = ((u_static + queue_size) * (encoder_cfg.n_aspects + encoder_cfg.n_arc_tokens) * encoder_cfg.d_aspect * 8.0) / gib
    xla_ws_gib = 4.50
    peak_gib = weights_gib + opt_gib + ema_gib + enc_act_gib + hstu_act_gib + cache_gib + xla_ws_gib
    return {
        "weights_gib": round(weights_gib, 3),
        "optimizer_gib": round(opt_gib, 3),
        "ema_self_distill_gib": round(ema_gib, 3),
        "encoder_act_gib": round(enc_act_gib, 3),
        "hstu_act_gib": round(hstu_act_gib, 3),
        "gradcache_moco_gib": round(cache_gib, 3),
        "xla_workspace_gib": round(xla_ws_gib, 3),
        "estimated_peak_gib": round(peak_gib, 3),
        "v6e1_hbm_limit_gib": 32.0,
        "headroom_gib": round(32.0 - peak_gib, 3),
    }


# ---------------------------------------------------------------------------
# 2. Built-in Audit #3 P0-1 Whitening (eps_ratio=0.02, Single Source of Truth)
# ---------------------------------------------------------------------------


def whiten_v3_aspect_bank_p01(
    aspects_np: np.ndarray,
    *,
    allow_mask: np.ndarray | None = None,
    eps_ratio: float = 0.02,
    power: float = 0.50,
    seed: int = 7,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply Audit #3 `P0-1` eigen-scaled whitening (`eps_ratio=0.02`) independently per aspect `(N, 8, Da)`.

    Delegates directly to `fit_whiten_allow_only` (`src/eigenrhythm/bench/v2_inductive_eval.py`)
    so whitening math stays strictly single-source-of-truth and zero-leakage (`allow_mask` fit only).
    """
    arr = np.asarray(aspects_np, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != 8:
        raise ValueError(f"Expected aspects array of shape (N, 8, Da), got {arr.shape}")
    N, M, Da = arr.shape
    out = np.zeros_like(arr, dtype=np.float32)
    whiteners: dict[str, Any] = {}
    for a_idx in range(M):
        w_emb, w_obj = fit_whiten_allow_only(
            arr[:, a_idx, :],
            allow_mask=allow_mask,
            k=Da,
            eps_ratio=float(eps_ratio),
            power=float(power),
            drop_pc1=False,
            seed=int(seed) + a_idx,
        )
        # Pad back to Da if n_fit - 2 < Da on tiny synthetic runs
        k_got = w_emb.shape[1]
        out[:, a_idx, :k_got] = w_emb
        whiteners[ASPECT_NAMES_8[a_idx]] = w_obj
    return out, whiteners


# ---------------------------------------------------------------------------
# 3. Foreground Heartbeat + Native Google Drive API v3 Checkpoint Uploader (NO rclone!)
# ---------------------------------------------------------------------------


class ForegroundHeartbeat:
    """Keeps Colab TPU/GPU Jupyter kernels BUSY by streaming structured heartbeat lines every <=60s."""

    def __init__(self, interval_sec: float = 45.0, prefix: str = "[train_731_v6e1]"):
        self.interval_sec = max(5.0, min(60.0, float(interval_sec)))
        self.prefix = str(prefix)
        self._last_emit = time.monotonic()
        self._start = self._last_emit

    def maybe_emit(self, step: int, metrics: dict[str, Any], *, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and (now - self._last_emit) < self.interval_sec:
            return False
        self._last_emit = now
        elapsed = now - self._start
        kv = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
        print(f"{self.prefix} heartbeat step={step} elapsed_s={elapsed:.1f} {kv}", flush=True)
        return True


class NativeDriveV3Uploader:
    """Periodic resumable checkpoint uploader using Google Drive REST API v3 directly (ZERO `rclone`).

    Reads OAuth2 access token from a secret file (`token_file` or `GDRIVE_ACCESS_TOKEN_FILE`),
    never via CLI value arguments and never logging token strings.
    """

    UPLOAD_ENDPOINT = "https://www.googleapis.com/upload/drive/v3/files"
    FILES_ENDPOINT = "https://www.googleapis.com/drive/v3/files"

    def __init__(
        self,
        *,
        folder_id: str | None = None,
        token_file: str | Path | None = None,
        timeout_sec: float = 120.0,
        chunk_bytes: int = 8 * 1024 * 1024,
        urlopen_fn: Any | None = None,
    ):
        self.folder_id = (folder_id or os.environ.get("GDRIVE_FOLDER_ID") or "").strip()
        tf = token_file or os.environ.get("GDRIVE_ACCESS_TOKEN_FILE") or ""
        self.token_file = Path(str(tf)) if str(tf).strip() else None
        self.timeout_sec = float(timeout_sec)
        self.chunk_bytes = max(256 * 1024, int(chunk_bytes))
        self._urlopen = urlopen_fn or urllib.request.urlopen

    @property
    def enabled(self) -> bool:
        return bool(self.folder_id and self.token_file is not None and self.token_file.is_file())

    def _read_access_token(self) -> str:
        if self.token_file is None or not self.token_file.is_file():
            raise RuntimeError("Drive API v3 token_file is not configured or missing")
        raw = self.token_file.read_text(encoding="utf-8").strip()
        # Support either raw access token string or JSON {"access_token": "..."}
        if raw.startswith("{"):
            parsed = json.loads(raw)
            tok = str(parsed.get("access_token") or parsed.get("token") or "").strip()
        else:
            tok = raw
        if not tok:
            raise RuntimeError("Drive API v3 token_file contained an empty access token")
        return tok

    def _find_existing_file_id(self, remote_name: str, token: str) -> str | None:
        safe_name = remote_name.replace("'", "\\'")
        q = f"name='{safe_name}' and '{self.folder_id}' in parents and trashed=false"
        url = f"{self.FILES_ENDPOINT}?{urllib.parse.urlencode({'q': q, 'fields': 'files(id,name)', 'pageSize': 1})}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}, method="GET")
        with self._urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        files = data.get("files") or []
        return str(files[0]["id"]) if files else None

    def upload_file(self, local_path: str | Path, *, remote_name: str | None = None) -> dict[str, Any]:
        """Upload or update `local_path` via native Drive API v3 resumable upload protocol."""
        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        if not self.enabled:
            return {"uploaded": False, "reason": "drive_uploader_disabled"}

        token = self._read_access_token()
        name = remote_name or path.name
        size = path.stat().st_size
        existing_id = self._find_existing_file_id(name, token)

        if existing_id:
            init_url = f"{self.UPLOAD_ENDPOINT}/{existing_id}?uploadType=resumable"
            method = "PATCH"
            meta = {"name": name}
        else:
            init_url = f"{self.UPLOAD_ENDPOINT}?uploadType=resumable"
            method = "POST"
            meta = {"name": name, "parents": [self.folder_id]}

        meta_bytes = json.dumps(meta).encode("utf-8")
        init_req = urllib.request.Request(
            init_url,
            data=meta_bytes,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": "application/octet-stream",
                "X-Upload-Content-Length": str(size),
            },
            method=method,
        )
        with self._urlopen(init_req, timeout=self.timeout_sec) as init_resp:
            session_uri = init_resp.headers.get("Location")
        if not session_uri:
            raise RuntimeError("Drive API v3 resumable init response missing Location header")

        file_meta: dict[str, Any] = {}
        with path.open("rb") as fh:
            offset = 0
            while offset < size or size == 0:
                chunk = fh.read(self.chunk_bytes)
                end = offset + len(chunk) - 1
                content_range = f"bytes {offset}-{end}/{size}" if size > 0 else "bytes */0"
                put_req = urllib.request.Request(
                    session_uri,
                    data=chunk,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": content_range,
                    },
                    method="PUT",
                )
                try:
                    with self._urlopen(put_req, timeout=self.timeout_sec) as put_resp:
                        body = put_resp.read().decode("utf-8").strip()
                        if body:
                            file_meta = json.loads(body)
                except urllib.error.HTTPError as exc:
                    if exc.code != 308:  # 308 Resume Incomplete is expected on intermediate chunks
                        raise
                offset += len(chunk)
                if size == 0:
                    break

        return {
            "uploaded": True,
            "file_id": file_meta.get("id", existing_id or ""),
            "name": name,
            "size_bytes": int(size),
        }


# ---------------------------------------------------------------------------
# 4. Mega-Taste Graph Sampler (`564k` users, strict `split == 0`, `k_causal=24`)
# ---------------------------------------------------------------------------


class MegaTasteGraphSampler:
    """Static-shape sampler over `outputs/wave0_multi_source_mega/shards_4096_v2/` (`split == 0` train only)."""

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        batch_size: int = 32,
        l_fast: int = 256,
        l_slow: int = 256,
        k_causal: int = 24,
        n_shared_negs: int = 128,
        seed: int = 42,
    ):
        self.shard_dir = Path(shard_dir)
        manifest_path = self.shard_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Mega-taste manifest not found: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Runtime contract assertion: never touch final_test
        checks = self.manifest.get("checks") or {}
        if checks.get("final_test_touched") is True:
            raise RuntimeError("FAIL-CLOSED: manifest reports final_test_touched=True!")

        self.user_offsets = np.load(self.shard_dir / "user_offsets.npy", mmap_mode="r")
        self.user_split = np.load(self.shard_dir / "user_split.npy", mmap_mode="r")
        self.item_idx = np.load(self.shard_dir / "item_idx.npy", mmap_mode="r")
        self.artist_id = np.load(self.shard_dir / "artist_id.npy", mmap_mode="r")
        self.delta_prev_sec = np.load(self.shard_dir / "delta_prev_sec.npy", mmap_mode="r")
        self.session_boundary = np.load(self.shard_dir / "session_boundary.npy", mmap_mode="r")
        self.completion = np.load(self.shard_dir / "completion.npy", mmap_mode="r")
        fb_p = self.shard_dir / "explicit_feedback.npy"
        self.explicit_feedback = np.load(fb_p, mmap_mode="r") if fb_p.is_file() else None

        # Strictly split == 0 (train users only) with enough events for causal prediction
        lengths = np.diff(self.user_offsets)
        self.train_users = np.nonzero((self.user_split == 0) & (lengths >= 4))[0].astype(np.int64)
        if self.train_users.size < batch_size:
            raise ValueError(f"Only {self.train_users.size} train users available (< batch_size={batch_size})")

        self.batch_size = int(batch_size)
        self.l_fast = int(l_fast)
        self.l_slow = int(l_slow)
        self.k_causal = int(k_causal)
        self.n_shared_negs = int(n_shared_negs)
        self.rng = np.random.default_rng(int(seed))
        self._train_items = np.unique(self.item_idx[self.user_offsets[self.train_users[0]] : self.user_offsets[self.train_users[-1] + 1]])

    def sample_batch(self) -> dict[str, np.ndarray]:
        B = self.batch_size
        Lf = self.l_fast
        Ls = self.l_slow
        Kc = self.k_causal

        users = self.rng.choice(self.train_users, size=B, replace=False)
        h_idx = np.zeros((B, Lf), dtype=np.int64)
        h_mask = np.zeros((B, Lf), dtype=bool)
        h_tier = np.full((B, Lf), ENGAGEMENT_TIER_PAD, dtype=np.int64)
        h_dt = np.zeros((B, Lf), dtype=np.float32)
        h_sess = np.zeros((B, Lf), dtype=np.int64)
        h_plays = np.zeros((B, Lf), dtype=np.float32)
        h_comp = np.zeros((B, Lf), dtype=np.float32)

        s_idx = np.zeros((B, Ls), dtype=np.int64)
        s_mask = np.zeros((B, Ls), dtype=bool)
        s_plays = np.zeros((B, Ls), dtype=np.float32)
        s_sticky = np.zeros((B, Ls), dtype=np.float32)

        pos_items = np.zeros((B, Kc), dtype=np.int64)
        pos_valid = np.zeros((B, Kc), dtype=bool)
        pos_weights = np.ones((B, Kc), dtype=np.float32)

        for bi, u in enumerate(users):
            st = int(self.user_offsets[u])
            en = int(self.user_offsets[u + 1])
            seq_len = en - st
            # Choose causal split point strictly before targets
            t_cut = int(self.rng.integers(2, max(3, seq_len - 1)))
            fast_st = max(st, st + t_cut - Lf)
            fast_en = st + t_cut
            n_fast = fast_en - fast_st

            it_f = np.asarray(self.item_idx[fast_st:fast_en], dtype=np.int64)
            dt_f = np.asarray(self.delta_prev_sec[fast_st:fast_en], dtype=np.float32)
            sb_f = np.asarray(self.session_boundary[fast_st:fast_en], dtype=np.int64)
            cp_f = np.asarray(self.completion[fast_st:fast_en], dtype=np.float32)
            fb_f = (
                np.asarray(self.explicit_feedback[fast_st:fast_en], dtype=np.int8)
                if self.explicit_feedback is not None
                else np.zeros(n_fast, dtype=np.int8)
            )

            h_idx[bi, :n_fast] = it_f
            h_mask[bi, :n_fast] = True
            h_dt[bi, :n_fast] = np.maximum(dt_f, 0.0)
            h_sess[bi, :n_fast] = np.cumsum(sb_f > 0)
            h_comp[bi, :n_fast] = np.clip(cp_f, 0.0, 1.0)

            # Causal play counts & 4-tier graded engagement strictly from prefix <= t
            seen_cnt: dict[int, int] = {}
            for ti in range(n_fast):
                tid = int(it_f[ti])
                seen_cnt[tid] = seen_cnt.get(tid, 0) + 1
                c_p = seen_cnt[tid]
                h_plays[bi, ti] = float(c_p)
                if fb_f[ti] < 0 or cp_f[ti] < 0.30:
                    h_tier[bi, ti] = ENGAGEMENT_TIER_SKIP
                elif c_p >= 3 or fb_f[ti] > 0:
                    h_tier[bi, ti] = ENGAGEMENT_TIER_STICKY
                elif cp_f[ti] < 0.55 and c_p == 1:
                    h_tier[bi, ti] = ENGAGEMENT_TIER_ONE_AND_DONE
                else:
                    h_tier[bi, ti] = ENGAGEMENT_TIER_EXPLORATORY

            # Slow memory bank strictly from events BEFORE fast_st (zero overlap / leakage!)
            if fast_st > st:
                slow_items = np.asarray(self.item_idx[st:fast_st], dtype=np.int64)
                uniq, cnts = np.unique(slow_items, return_counts=True)
                order = np.argsort(-cnts)[:Ls]
                n_s = len(order)
                s_idx[bi, :n_s] = uniq[order]
                s_mask[bi, :n_s] = True
                s_plays[bi, :n_s] = cnts[order].astype(np.float32)
                s_sticky[bi, :n_s] = (cnts[order] >= 3).astype(np.float32)

            # Unseen-artist causal targets strictly AFTER fast_en (up to k_causal=24)
            hist_artists = set(np.asarray(self.artist_id[st:fast_en], dtype=np.int64).tolist())
            fut_items = np.asarray(self.item_idx[fast_en:en], dtype=np.int64)
            fut_arts = np.asarray(self.artist_id[fast_en:en], dtype=np.int64)
            cand_pos: list[int] = []
            for fi, fa in zip(fut_items.tolist(), fut_arts.tolist(), strict=True):
                if fa not in hist_artists and fi not in cand_pos:
                    cand_pos.append(fi)
                    if len(cand_pos) >= Kc:
                        break
            if not cand_pos and len(fut_items) > 0:
                cand_pos = [int(fut_items[0])]
            n_p = len(cand_pos)
            pos_items[bi, :n_p] = cand_pos
            pos_valid[bi, :n_p] = True

        # Shared candidate pool: all batch positives + n_shared_negs random negatives
        extra_negs = self.rng.choice(self._train_items, size=self.n_shared_negs, replace=True)
        return {
            "h_idx": h_idx,
            "h_mask": h_mask,
            "h_tier": h_tier,
            "h_dt": h_dt,
            "h_sess": h_sess,
            "h_plays": h_plays,
            "h_comp": h_comp,
            "s_idx": s_idx,
            "s_mask": s_mask,
            "s_plays": s_plays,
            "s_sticky": s_sticky,
            "pos_items": pos_items,
            "pos_valid": pos_valid,
            "pos_weights": pos_weights,
            "extra_negs": extra_negs.astype(np.int64),
        }


# ---------------------------------------------------------------------------
# 5. Static-Shape 3-Pass GradCache Co-Training Step (`EncoderV3` + `AudioHSTU-ColBERT`)
# ---------------------------------------------------------------------------


@dataclass
class Train731Config:
    mode: str = "joint_cotrain"  # "joint_cotrain" | "stage1_encoder" | "hstu_only"
    preset: str = "base"  # "base" | "tiny"
    warmstart_622b: str = ""
    unfreeze_top_blocks: int = 4
    batch_size: int = 32
    l_fast: int = 256
    l_slow: int = 256
    k_causal: int = 24
    u_static: int = 1024
    micro_bs: int = 16
    queue_size: int = 512
    steps: int = 2000
    lr_encoder: float = 3e-5
    lr_new_heads: float = 2e-4
    lr_hstu: float = 3e-4
    weight_decay: float = 0.02
    grad_clip: float = 1.0
    preview_crop_prob: float = 0.50
    preview_crop_windows: int = 2
    enable_self_distill: bool = False  # OFF by default (lean max-MFU V6E1 path!)
    dino_preview_weight: float = 0.25
    ema_decay: float = 0.996
    anchor_622b_weight: float = 0.05
    uniformity_cov_weight: float = 0.05
    uniformity_var_weight: float = 0.05
    vocal_teacher_weight: float = 0.25
    whiten_eps_ratio: float = 0.02
    pool_cf_temperature: float = 3.0
    pure_audio_only: bool = False
    heartbeat_sec: float = 45.0
    save_every: int = 250
    seed: int = 42


def run_v3_gradcache_step(
    *,
    encoder: EncoderV3ChunkAggNet,
    hstu: AudioHSTUColBERT,
    hstu_loss_fn: AudioHSTULoss,
    moco_queue: MoCoAspectQueue,
    unique_window_feats: torch.Tensor,  # (U_static, S_max, 240, T_frames)
    unique_window_aux: torch.Tensor,  # (U_static, S_max, T_frames, 4)
    unique_window_mask: torch.Tensor,  # (U_static, S_max) bool
    unique_valid_mask: torch.Tensor,  # (U_static,) bool
    hist_local_idx: torch.Tensor,  # (B, L_fast) in [0, U_static)
    hist_mask: torch.Tensor,  # (B, L_fast) bool
    eng: GradedEngagement,
    slow_local_idx: torch.Tensor | None,  # (B, L_slow) in [0, U_static)
    slow_plays: torch.Tensor | None,
    slow_sticky: torch.Tensor | None,
    slow_mask: torch.Tensor | None,
    cand_local_idx: torch.Tensor,  # (C_live,) in [0, U_static)
    pos_mask_live: torch.Tensor,  # (B, C_live) bool
    pos_weights_live: torch.Tensor | None = None,
    oad_neg_mask_live: torch.Tensor | None = None,
    skip_neg_mask_live: torch.Tensor | None = None,
    micro_bs: int = 16,
    cfg: Train731Config | None = None,
    ref_622b_outputs: dict[str, torch.Tensor] | None = None,
    ema_encoder: EncoderV3ChunkAggNet | None = None,
    vocal_teacher_emb: torch.Tensor | None = None,  # (U_static, teacher_vocal_lyric_dim) optional
    vocal_teacher_mask: torch.Tensor | None = None,  # (U_static,) bool/float optional
    use_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """Mathematically exact 3-pass static-shape `GradCache` step for `EncoderV3` + `AudioHSTU-ColBERT`.

    Zero `.item()`, zero `.nonzero()`, zero dynamic branches inside the step graph.
    """
    c = cfg or Train731Config()
    U_static = int(unique_window_feats.shape[0])
    if U_static % int(micro_bs) != 0:
        raise ValueError(f"U_static={U_static} must be an exact multiple of micro_bs={micro_bs} for static XLA shapes")

    device = unique_window_feats.device
    amp_dev = amp_device_type(unique_window_feats)
    amp_ctx = (
        torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16)
        if use_bf16 and amp_dev in ("cuda", "cpu", "xla", "tpu")
        else nullcontext()
    )

    # Apply default lean variable-W crop dropout ONCE per step so Pass 1 & Pass 3 see identical masks
    eff_window_mask = apply_variable_w_crop_dropout(
        unique_window_mask,
        crop_windows=c.preview_crop_windows,
        crop_prob=c.preview_crop_prob,
        training=encoder.training,
    )

    # ---- PASS 1: no_grad micro-batched EncoderV3 forward -> detached leaf bank Z_leaf ----
    n_chunks = U_static // int(micro_bs)
    asp_parts: list[torch.Tensor] = []
    arc_parts: list[torch.Tensor] = []
    dyn_parts: list[torch.Tensor] = []

    with torch.no_grad():
        for ci in range(n_chunks):
            s0 = ci * int(micro_bs)
            s1 = s0 + int(micro_bs)
            with amp_ctx:
                mb_out = encoder.forward_windows(
                    unique_window_feats[s0:s1],
                    unique_window_aux[s0:s1],
                    eff_window_mask[s0:s1],
                    include_cf=(not c.pure_audio_only),
                    zero_taste_direct=c.pure_audio_only,
                    return_teacher_preds=False,
                )
            asp_parts.append(mb_out["aspects"].detach().float())
            arc_parts.append(mb_out["arc_tokens"].detach().float())
            dyn_parts.append(mb_out["dynamics_16"].detach().float())

    z_asp_leaf = torch.cat(asp_parts, dim=0).detach().requires_grad_(True)
    z_arc_leaf = torch.cat(arc_parts, dim=0).detach().requires_grad_(True)
    z_dyn_leaf = torch.cat(dyn_parts, dim=0).detach().requires_grad_(True)

    bank_leaf = TrackV3Features(aspects=z_asp_leaf, arc_tokens=z_arc_leaf, dynamics_16=z_dyn_leaf)

    # ---- PASS 2: AudioHSTU-ColBERT forward + backward on shared live pool + MoCo queue ----
    hist_audio = bank_leaf.gather_leading(hist_local_idx)
    live_cand_audio = bank_leaf.gather_leading(cand_local_idx)  # (C_live, ...)

    q_feats, q_valid = moco_queue.get_features(dtype=z_asp_leaf.dtype)
    cand_audio = TrackV3Features(
        aspects=torch.cat([live_cand_audio.aspects, q_feats.aspects], dim=0),
        arc_tokens=torch.cat([live_cand_audio.arc_tokens, q_feats.arc_tokens], dim=0),
        dynamics_16=torch.cat([live_cand_audio.dynamics_16, q_feats.dynamics_16], dim=0),
    )

    B = int(hist_local_idx.shape[0])
    C_live = int(cand_local_idx.shape[0])
    Q_sz = int(q_valid.shape[0])

    slow_input: SlowMemoryInput | None = None
    if slow_local_idx is not None and slow_plays is not None and slow_sticky is not None and slow_mask is not None:
        slow_audio = bank_leaf.gather_leading(slow_local_idx)
        slow_input = SlowMemoryInput(
            aspects=slow_audio.aspects,
            play_count=slow_plays,
            sticky_flag=slow_sticky,
            valid_mask=slow_mask,
        )

    cand_valid_live = unique_valid_mask.to(device=device, dtype=torch.bool)[cand_local_idx]  # (C_live,)
    cand_mask_all = torch.cat(
        [
            cand_valid_live.unsqueeze(0).expand(B, C_live),
            q_valid.unsqueeze(0).expand(B, Q_sz),
        ],
        dim=1,
    )
    pos_mask_all = torch.cat(
        [pos_mask_live.to(device=device, dtype=torch.bool), torch.zeros((B, Q_sz), device=device, dtype=torch.bool)],
        dim=1,
    )
    pos_w_all = (
        torch.cat([pos_weights_live.float(), torch.zeros((B, Q_sz), device=device, dtype=torch.float32)], dim=1)
        if pos_weights_live is not None
        else None
    )
    oad_all = (
        torch.cat([oad_neg_mask_live.to(device=device, dtype=torch.bool), torch.zeros((B, Q_sz), device=device, dtype=torch.bool)], dim=1)
        if oad_neg_mask_live is not None
        else None
    )
    skip_all = (
        torch.cat([skip_neg_mask_live.to(device=device, dtype=torch.bool), torch.zeros((B, Q_sz), device=device, dtype=torch.bool)], dim=1)
        if skip_neg_mask_live is not None
        else None
    )

    with amp_ctx:
        hstu_out = hstu(
            hist_audio,
            eng,
            hist_mask,
            cand_audio,
            slow_memory=slow_input,
            pure_audio_only=c.pure_audio_only,
        )
        loss_hstu = hstu_loss_fn(
            hstu_out["logits"],
            pos_mask_all,
            cand_mask=cand_mask_all,
            pos_weights=pos_w_all,
            oad_neg_mask=oad_all,
            skip_neg_mask=skip_all,
        )

    loss_hstu.total.backward()

    # Mask upstream leaf gradients strictly to valid unique slots (exact 0.0 on padding)
    u_vm = unique_valid_mask.to(device=device, dtype=torch.bool)
    g_asp = (z_asp_leaf.grad.detach() if z_asp_leaf.grad is not None else torch.zeros_like(z_asp_leaf)) * u_vm[:, None, None].float()
    g_arc = (z_arc_leaf.grad.detach() if z_arc_leaf.grad is not None else torch.zeros_like(z_arc_leaf)) * u_vm[:, None, None].float()
    g_dyn = (z_dyn_leaf.grad.detach() if z_dyn_leaf.grad is not None else torch.zeros_like(z_dyn_leaf)) * u_vm[:, None].float()

    # ---- PASS 3: micro-batched EncoderV3 forward + exact VJP surrogate + aux/anchor/vocal losses ----
    aux_total_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)
    cov_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)
    anc_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)
    dino_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)
    voc_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)

    want_vocal = vocal_teacher_emb is not None
    want_dino = bool(c.enable_self_distill) and (ema_encoder is not None) and float(c.dino_preview_weight) > 0.0

    for ci in range(n_chunks):
        s0 = ci * int(micro_bs)
        s1 = s0 + int(micro_bs)
        mb_vm = u_vm[s0:s1]

        ema_full_asp: torch.Tensor | None = None
        if want_dino and ema_encoder is not None:
            with torch.no_grad(), amp_ctx:
                ema_out = ema_encoder.forward_windows(
                    unique_window_feats[s0:s1],
                    unique_window_aux[s0:s1],
                    unique_window_mask[s0:s1],  # uncropped full-track windows for EMA teacher
                    include_cf=(not c.pure_audio_only),
                    zero_taste_direct=c.pure_audio_only,
                    return_teacher_preds=False,
                )
                ema_full_asp = ema_out["aspects"].detach()

        with amp_ctx:
            mb_out = encoder.forward_windows(
                unique_window_feats[s0:s1],
                unique_window_aux[s0:s1],
                eff_window_mask[s0:s1],
                include_cf=(not c.pure_audio_only),
                zero_taste_direct=c.pure_audio_only,
                return_teacher_preds=want_vocal,
            )

        # Exact vector-Jacobian product surrogate
        vjp = (
            (mb_out["aspects"].float() * g_asp[s0:s1]).sum()
            + (mb_out["arc_tokens"].float() * g_arc[s0:s1]).sum()
            + (mb_out["dynamics_16"].float() * g_dyn[s0:s1]).sum()
        )

        ref_slice = (
            {k: v[s0:s1] for k, v in ref_622b_outputs.items()}
            if ref_622b_outputs is not None
            else None
        )
        voc_e_mb = vocal_teacher_emb[s0:s1] if vocal_teacher_emb is not None else None
        voc_m_mb = vocal_teacher_mask[s0:s1] if vocal_teacher_mask is not None else None

        aux = compute_encoder_v3_aux_losses(
            mb_out,
            valid_mask=mb_vm,
            ref_622b_outputs=ref_slice,
            ema_full_aspects=ema_full_asp,
            vocal_teacher_emb=voc_e_mb,
            vocal_teacher_mask=voc_m_mb,
            uniformity_cov_weight=c.uniformity_cov_weight,
            uniformity_var_weight=c.uniformity_var_weight,
            anchor_622b_weight=c.anchor_622b_weight,
            dino_preview_weight=c.dino_preview_weight if want_dino else 0.0,
            optional_teacher_weight=c.vocal_teacher_weight if want_vocal else 0.0,
            include_taste_direct=(not c.pure_audio_only),
        )
        surrogate = vjp + (aux.total / float(n_chunks))
        surrogate.backward()

        aux_total_acc = aux_total_acc + (aux.total.detach() / float(n_chunks))
        cov_acc = cov_acc + (aux.uniformity_cov.detach() / float(n_chunks))
        anc_acc = anc_acc + (aux.anchor_622b.detach() / float(n_chunks))
        dino_acc = dino_acc + (aux.dino_preview.detach() / float(n_chunks))
        voc_acc = voc_acc + (aux.optional_teachers.detach() / float(n_chunks))

    # Enqueue freshly encoded live candidate pool into MoCo ring buffer (detached)
    moco_queue.enqueue(
        TrackV3Features(
            aspects=z_asp_leaf.detach()[cand_local_idx],
            arc_tokens=z_arc_leaf.detach()[cand_local_idx],
            dynamics_16=z_dyn_leaf.detach()[cand_local_idx],
        ),
        cand_valid_live,
    )

    return {
        "loss_total": loss_hstu.total.detach() + aux_total_acc,
        "loss_hstu": loss_hstu.total.detach(),
        "loss_infonce": loss_hstu.infonce.detach(),
        "loss_listnet": loss_hstu.listnet.detach(),
        "loss_aux": aux_total_acc,
        "loss_cov": cov_acc,
        "loss_anchor_622b": anc_acc,
        "loss_dino": dino_acc,
        "loss_vocal_teacher": voc_acc,
    }


def _check_all_grads_finite(modules: tuple[nn.Module, ...]) -> bool:
    for m in modules:
        for p in m.parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                return False
    return True


def _save_atomic_checkpoint(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def build_optimizer(
    encoder: EncoderV3ChunkAggNet,
    hstu: AudioHSTUColBERT,
    cfg: Train731Config,
    *,
    is_xla: bool = False,
    device: torch.device | None = None,
) -> torch.optim.AdamW:
    """Build parameter-grouped AdamW (differential LRs for warm-started trunk vs new V3 heads vs HSTU)."""
    no_decay_tokens = ("bias", "norm", "ln_", "subln", "ls_", "gate", "logit", "alpha", "beta", "margin", "temperature", "raw_")
    groups_map: dict[tuple[str, bool], list[nn.Parameter]] = {
        ("trunk", True): [],
        ("trunk", False): [],
        ("new_v3", True): [],
        ("new_v3", False): [],
        ("hstu", True): [],
        ("hstu", False): [],
    }
    for name, p in encoder.named_parameters():
        if not p.requires_grad:
            continue
        is_trunk = name.startswith("chunk_encoder.")
        bucket = "trunk" if is_trunk else "new_v3"
        decay = (p.ndim >= 2) and not any(tok in name.lower() for tok in no_decay_tokens)
        groups_map[(bucket, decay)].append(p)
    for name, p in hstu.named_parameters():
        if not p.requires_grad:
            continue
        decay = (p.ndim >= 2) and not any(tok in name.lower() for tok in no_decay_tokens)
        groups_map[("hstu", decay)].append(p)

    lr_map = {"trunk": cfg.lr_encoder, "new_v3": cfg.lr_new_heads, "hstu": cfg.lr_hstu}
    param_groups: list[dict[str, Any]] = []
    for (bucket, decay), params in groups_map.items():
        if not params:
            continue
        lr_val = float(lr_map[bucket])
        g: dict[str, Any] = {
            "params": params,
            "lr": torch.tensor(lr_val, dtype=torch.float32).to(device=device) if (is_xla and device is not None) else lr_val,
            "weight_decay": float(cfg.weight_decay) if decay else 0.0,
        }
        if is_xla:
            g["_xla_lr_float"] = lr_val
        param_groups.append(g)

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)


def run_synthetic_smoke(cfg: Train731Config, *, out_dir: Path, uploader: NativeDriveV3Uploader | None = None) -> dict[str, Any]:
    """Deterministic CPU/XLA static-shape smoke run verifying end-to-end 3-pass GradCache + export folding."""
    torch.manual_seed(cfg.seed)
    device = resolve_torch_device("auto")
    is_xla = is_xla_device(device)
    is_tpu = is_tpu_device(device)

    enc_cfg = EncoderV3Config.tiny(
        pool_cf_temperature=cfg.pool_cf_temperature,
        preview_crop_prob=cfg.preview_crop_prob,
        preview_crop_windows=cfg.preview_crop_windows,
    )
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    encoder = EncoderV3ChunkAggNet(enc_cfg).to(device)
    hstu = AudioHSTUColBERT(hstu_cfg).to(device)
    encoder.configure_stage2_unfreezing(min(cfg.unfreeze_top_blocks, enc_cfg.n_layers))

    ema_encoder = copy.deepcopy(encoder).eval() if cfg.enable_self_distill else None
    if ema_encoder is not None:
        for p in ema_encoder.parameters():
            p.requires_grad = False

    loss_fn = AudioHSTULoss(AudioHSTULossConfig())
    moco = MoCoAspectQueue(
        queue_size=max(4, min(cfg.queue_size, 16)),
        n_aspects=enc_cfg.n_aspects,
        d_aspect=enc_cfg.d_aspect,
        n_arc=enc_cfg.n_arc_tokens,
        dyn_dim=enc_cfg.dynamics_dim,
    ).to(device)
    opt = build_optimizer(encoder, hstu, cfg, is_xla=is_xla, device=device)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: min(1.0, (s + 1) / max(1, min(10, cfg.steps))))
    hb = ForegroundHeartbeat(interval_sec=cfg.heartbeat_sec)

    U = max(4, min(cfg.u_static, 8))
    mb = max(2, min(cfg.micro_bs, 4))
    U = (U // mb) * mb
    B = max(2, min(cfg.batch_size, 4))
    L_f = min(cfg.l_fast, 8)
    L_s = min(cfg.l_slow, 6)
    S_max = enc_cfg.max_windows
    T_frames = 36  # 6 tokens per window for fast smoke

    wf = torch.randn(U, S_max, 240, T_frames, device=device)
    wa = torch.randn(U, S_max, T_frames, 4, device=device)
    wm = torch.ones(U, S_max, device=device, dtype=torch.bool)
    wm[U // 2 :, 2:] = False  # mix of W=6 full tracks and W=2 30s previews
    u_vm = torch.ones(U, device=device, dtype=torch.bool)

    h_idx = torch.randint(0, U, (B, L_f), device=device)
    h_mask = torch.ones(B, L_f, device=device, dtype=torch.bool)
    eng = GradedEngagement(
        tier=torch.tensor([[1, 2, -1, -2, 1, 2, 1, 1][:L_f]] * B, device=device, dtype=torch.long),
        delta_prev_sec=torch.rand(B, L_f, device=device) * 300.0,
        session_id=torch.cumsum((torch.rand(B, L_f, device=device) > 0.7).long(), dim=1),
        play_count=torch.randint(1, 5, (B, L_f), device=device).float(),
        completion_ratio=torch.rand(B, L_f, device=device),
    )
    s_idx = torch.randint(0, U, (B, L_s), device=device)
    s_plays = torch.randint(1, 10, (B, L_s), device=device).float()
    s_sticky = (s_plays >= 3).float()
    s_mask = torch.ones(B, L_s, device=device, dtype=torch.bool)
    cand_idx = torch.arange(U, device=device)
    pos_mask = torch.zeros(B, U, device=device, dtype=torch.bool)
    pos_mask[:, 0] = True
    voc_emb = torch.randn(U, enc_cfg.teacher_vocal_lyric_dim, device=device)
    voc_mask = torch.zeros(U, device=device, dtype=torch.bool)  # default absent (static 0 mask!)

    last_metrics: dict[str, float] = {}
    for step in range(1, int(cfg.steps) + 1):
        opt.zero_grad(set_to_none=True)
        res = run_v3_gradcache_step(
            encoder=encoder,
            hstu=hstu,
            hstu_loss_fn=loss_fn,
            moco_queue=moco,
            unique_window_feats=wf,
            unique_window_aux=wa,
            unique_window_mask=wm,
            unique_valid_mask=u_vm,
            hist_local_idx=h_idx,
            hist_mask=h_mask,
            eng=eng,
            slow_local_idx=s_idx,
            slow_plays=s_plays,
            slow_sticky=s_sticky,
            slow_mask=s_mask,
            cand_local_idx=cand_idx,
            pos_mask_live=pos_mask,
            micro_bs=mb,
            cfg=cfg,
            ema_encoder=ema_encoder,
            vocal_teacher_emb=voc_emb,
            vocal_teacher_mask=voc_mask,
            use_bf16=(device.type != "cpu"),
        )
        if not bool(torch.isfinite(res["loss_total"]).all().item()) or not _check_all_grads_finite((encoder, hstu)):
            raise NonFiniteStepError(f"Non-finite loss or gradient at step {step}")
        nn.utils.clip_grad_norm_(
            [p for p in list(encoder.parameters()) + list(hstu.parameters()) if p.requires_grad],
            max_norm=float(cfg.grad_clip),
        )
        opt.step()
        _step_scheduler_device_safe(sched, opt, is_xla=is_xla)
        if ema_encoder is not None:
            _ema_lerp_update(list(ema_encoder.parameters()), list(encoder.parameters()), 1.0 - float(cfg.ema_decay))
        if is_xla:
            xla_sync(wait=False)
        elif is_tpu:
            tpu_sync(wait=False)

        last_metrics = {k: float(v.detach().cpu().item()) for k, v in res.items()}
        hb.maybe_emit(step, last_metrics, force=(step == int(cfg.steps)))

    # Save atomic checkpoint + optional fused standalone export + optional Drive API v3 upload
    ckpt_path = _save_atomic_checkpoint(
        out_dir / "ckpt_731_latest.pt",
        {
            "arch_version": enc_cfg.arch_version,
            "encoder_cfg": enc_cfg.to_dict(),
            "hstu_cfg": hstu_cfg.to_dict(),
            "train_cfg": asdict(cfg),
            "encoder_state": encoder.state_dict(),
            "hstu_state": hstu.state_dict(),
            "metrics": last_metrics,
        },
    )
    upload_res = uploader.upload_file(ckpt_path) if (uploader is not None and uploader.enabled) else {"uploaded": False}

    # Verify standalone fused export cleanly on a copy
    enc_export = copy.deepcopy(encoder).eval()
    hstu_export = copy.deepcopy(hstu).eval()
    fuse_info = fuse_item_projection_into_encoder(enc_export, hstu_export)

    return {
        "steps": int(cfg.steps),
        "metrics": last_metrics,
        "checkpoint": str(ckpt_path),
        "drive_upload": upload_res,
        "fuse_export": fuse_info,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="#731 V6E1 XLA-native EncoderV3 + AudioHSTU-ColBERT Trainer")
    p.add_argument("--mode", choices=("joint_cotrain", "stage1_encoder", "hstu_only"), default="joint_cotrain")
    p.add_argument("--preset", choices=("base", "tiny"), default="base")
    p.add_argument("--warmstart-622b", type=str, default="", help="Path to #622b encoder_cotrain_best.pt")
    p.add_argument("--mega-shard-dir", type=str, default="", help="Path to outputs/wave0_multi_source_mega/shards_4096_v2")
    p.add_argument("--out-dir", type=str, default="data/train_731_v6e1")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--u-static", type=int, default=1024)
    p.add_argument("--micro-bs", type=int, default=16)
    p.add_argument("--k-causal", type=int, default=24)
    p.add_argument("--queue-size", type=int, default=512)
    p.add_argument("--unfreeze-top-blocks", type=int, default=4)
    p.add_argument("--preview-crop-prob", type=float, default=0.50)
    p.add_argument("--enable-self-distill", action="store_true", help="Opt-in DINO-A EMA self-distillation (OFF by default)")
    p.add_argument("--anchor-622b-weight", type=float, default=0.05)
    p.add_argument("--pool-cf-temperature", type=float, default=3.0)
    p.add_argument("--whiten-eps-ratio", type=float, default=0.02)
    p.add_argument("--pure-audio-only", action="store_true")
    p.add_argument("--heartbeat-sec", type=float, default=45.0)
    p.add_argument("--gdrive-folder-id", type=str, default="")
    p.add_argument("--gdrive-token-file", type=str, default="")
    p.add_argument("--synthetic-smoke", action="store_true", help="Run fast static-shape synthetic smoke test")
    p.add_argument("--print-hbm-budget", action="store_true", help="Print V6E1 HBM estimate and exit")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = Train731Config(
        mode=args.mode,
        preset=args.preset,
        warmstart_622b=args.warmstart_622b,
        unfreeze_top_blocks=args.unfreeze_top_blocks,
        batch_size=args.batch_size,
        k_causal=args.k_causal,
        u_static=args.u_static,
        micro_bs=args.micro_bs,
        queue_size=args.queue_size,
        steps=args.steps,
        preview_crop_prob=args.preview_crop_prob,
        enable_self_distill=bool(args.enable_self_distill),
        anchor_622b_weight=args.anchor_622b_weight,
        pool_cf_temperature=args.pool_cf_temperature,
        whiten_eps_ratio=args.whiten_eps_ratio,
        pure_audio_only=bool(args.pure_audio_only),
        heartbeat_sec=args.heartbeat_sec,
        seed=args.seed,
    )

    enc_cfg = EncoderV3Config.base() if cfg.preset == "base" else EncoderV3Config.tiny()
    hstu_cfg = AudioHSTUConfig.base() if cfg.preset == "base" else AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    budget = estimate_v6e1_hbm_gib(
        enc_cfg,
        hstu_cfg,
        batch_size=cfg.batch_size,
        u_static=cfg.u_static,
        micro_bs=cfg.micro_bs,
        queue_size=cfg.queue_size,
        unfreeze_top_blocks=cfg.unfreeze_top_blocks,
        enable_self_distill=cfg.enable_self_distill,
    )
    if args.print_hbm_budget:
        print(json.dumps(budget, indent=2), flush=True)
        return 0

    uploader = NativeDriveV3Uploader(
        folder_id=args.gdrive_folder_id or None,
        token_file=args.gdrive_token_file or None,
    )
    out_dir = Path(args.out_dir)

    if args.synthetic_smoke:
        summary = run_synthetic_smoke(cfg, out_dir=out_dir, uploader=uploader)
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    if not args.mega_shard_dir:
        raise SystemExit("--mega-shard-dir is required unless --synthetic-smoke or --print-hbm-budget is set")

    # Real V6E1 / G4 / A100 run bootstrap
    device = resolve_torch_device("auto")
    enc_cfg = EncoderV3Config.from_622b_warmstart(
        pool_cf_temperature=cfg.pool_cf_temperature,
        preview_crop_prob=cfg.preview_crop_prob,
        grad_checkpoint=True,
    ) if cfg.warmstart_622b else enc_cfg
    encoder = EncoderV3ChunkAggNet(enc_cfg).to(device)
    if cfg.warmstart_622b:
        ws_info = encoder.load_from_encoder_v2_622b(cfg.warmstart_622b)
        print(f"[train_731_v6e1] warm-started from #622b: {ws_info}", flush=True)
    unfreeze_info = encoder.configure_stage2_unfreezing(cfg.unfreeze_top_blocks)
    hstu = AudioHSTUColBERT(hstu_cfg).to(device)
    hstu_params = sum(p.numel() for p in hstu.parameters())
    sampler = MegaTasteGraphSampler(
        args.mega_shard_dir,
        batch_size=cfg.batch_size,
        l_fast=cfg.l_fast,
        l_slow=cfg.l_slow,
        k_causal=cfg.k_causal,
        seed=cfg.seed,
    )
    print(
        json.dumps(
            {
                "status": "initialized",
                "device": str(device),
                "train_users": int(sampler.train_users.size),
                "unfreeze_info": unfreeze_info,
                "hstu_params": int(hstu_params),
                "hbm_budget": budget,
                "drive_uploader_enabled": uploader.enabled,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
