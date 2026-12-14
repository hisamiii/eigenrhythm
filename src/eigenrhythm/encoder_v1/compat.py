"""Drop-in Signed MaxSim & `eigenrhythm find` compatibility + Compact INT8 Track Store.

Bridges `EigenRhythmEncoderV1` compact 256-d 5-stream outputs directly into:
  1. `SignedMaxSimMember` (`eigenrhythm.model.signed_maxsim`) with zero model code changes.
  2. `find_tracks` (`eigenrhythm.find`) for `--drums-like`, `--melody-like`, `--vocals-like`,
     `--no-vocals`, and `--vibe` offline text-music retrieval.
  3. Compact per-vector symmetric INT8 disk storage (`~7.5 KiB/track` 5-stream tensor,
     `~8.38 KiB/track` complete track-compact index -> `~858 MB` for 100,000 tracks).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.model.signed_maxsim import SignedMaxSimMember


def quantize_int8_symmetric(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-vector symmetric INT8 quantization along the last axis.

    Returns:
        q: int8 array with same shape as `x`
        scale: float16 array with shape `x.shape[:-1]` (where `x_hat = q * scale[..., None]`)
    """
    xf = np.asarray(x, dtype=np.float32)
    max_abs = np.max(np.abs(xf), axis=-1)
    scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0 / 127.0).astype(np.float32)
    q = np.clip(np.rint(xf / scale[..., None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float16)


def dequantize_int8_symmetric(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Reconstruct float32 vectors from symmetric INT8 codes and fp16 per-vector scales."""
    return q.astype(np.float32) * scale.astype(np.float32)[..., None]


def quantize_prob_uint8(p: np.ndarray) -> np.ndarray:
    """Quantize `[0, 1]` activity gates into `uint8` (`0..255`)."""
    return np.clip(np.rint(np.asarray(p, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


def dequantize_prob_uint8(q: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) / 255.0


def compute_storage_footprint(
    n_tracks: int = 100_000,
    *,
    n_sections: int = 1,
    n_streams: int = 5,
    temporal_k: int = 6,
    compact_dim: int = 256,
    mulan_dim: int = 512,
    cf_dim: int = 256,
    dynamics_dim: int = 16,
    trajectory_dim: int = 6,
) -> dict[str, float | int]:
    """Exact disk-footprint math for compact INT8 `encoder_v1` storage.

    Note:
      - `n_sections=1, temporal_k=6` (`track_compact`, e.g., 2 temporal tokens per 15s section
        across 3 sections = 6 track tokens): 5 streams x 6 tokens x 256 int8 = 7,680 B (7.50 KiB).
      - `n_sections=3, temporal_k=6` (`section_full`, storing all 6 sub-tokens for all 3 chunks):
        3 x 5 x 6 x 256 int8 = 23,040 B (22.50 KiB).
    """
    streams_b = n_sections * n_streams * temporal_k * compact_dim * 1
    stream_scales_b = n_sections * n_streams * temporal_k * 2
    stem_active_b = n_sections * temporal_k * 4 * 1
    mulan_b = n_sections * (mulan_dim * 1 + 2)
    cf_b = cf_dim * 1 + 2
    dyn_traj_b = n_sections * (dynamics_dim + trajectory_dim) * 2
    total_b = streams_b + stream_scales_b + stem_active_b + mulan_b + cf_b + dyn_traj_b

    # Reference comparison: data/embeddings_v2/ fp16 (3 sections x (6 mix + 4 stems) x 3 groups x 1024 fp16 + mulan + dyn)
    v2_fp16_b = (
        3 * (6 + 4) * 3 * 1024 * 2
        + 3 * 512 * 2
        + 3 * 16 * 2
        + 3 * 4
    )  # 187,500 B/track

    return {
        "n_tracks": n_tracks,
        "n_sections": n_sections,
        "streams_bytes_per_track": streams_b,
        "streams_kib_per_track": round(streams_b / 1024.0, 2),
        "total_bytes_per_track": total_b,
        "total_kib_per_track": round(total_b / 1024.0, 2),
        "total_mb_for_n_tracks": round((total_b * n_tracks) / (1024.0 ** 2), 2),
        "total_gb_for_n_tracks": round((total_b * n_tracks) / (1024.0 ** 3), 3),
        "v2_fp16_bytes_per_track": v2_fp16_b,
        "v2_fp16_gb_for_n_tracks": round((v2_fp16_b * n_tracks) / (1024.0 ** 3), 3),
        "compression_ratio_vs_v2": round(v2_fp16_b / float(total_b), 2),
    }


def pool_sections_to_track_compact(
    stream_compact: np.ndarray,
    stem_active: np.ndarray,
    mulan_emb: np.ndarray,
    cf_emb: np.ndarray,
    dynamics_16: np.ndarray,
    trajectory: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pool 3-chunk outputs `(S=3, ...)` into `track_compact` (`S=1, K=6` = 2 tokens per chunk).

    Yields the exact `7.50 KiB` 5-stream INT8 tensor per track while preserving early/peak/late arc.
    """
    # stream_compact: (S=3, 5, K=6, 256) -> pair adjacent tokens within each section -> (3, 5, 2, 256) -> (1, 5, 6, 256)
    s, n_st, k, d = stream_compact.shape
    if s == 3 and k == 6:
        paired = stream_compact.reshape(3, n_st, 2, 3, d).mean(axis=3)  # (3, 5, 2, 256)
        st_out = paired.transpose(1, 0, 2, 3).reshape(1, n_st, 6, d)
        st_out = st_out / (np.linalg.norm(st_out, axis=-1, keepdims=True) + 1e-8)

        act_paired = stem_active.reshape(3, 2, 3, 4).mean(axis=2)  # (3, 2, 4)
        act_out = act_paired.reshape(1, 6, 4)
    else:
        st_out = stream_compact.mean(axis=0, keepdims=True)
        st_out = st_out / (np.linalg.norm(st_out, axis=-1, keepdims=True) + 1e-8)
        act_out = stem_active.mean(axis=0, keepdims=True)

    mu_out = mulan_emb.mean(axis=0, keepdims=True)
    mu_out = mu_out / (np.linalg.norm(mu_out, axis=-1, keepdims=True) + 1e-8)

    cf_out = cf_emb.mean(axis=0)
    cf_out = cf_out / (np.linalg.norm(cf_out) + 1e-8)

    dyn_out = dynamics_16.mean(axis=0, keepdims=True)
    traj_out = trajectory.mean(axis=0, keepdims=True)
    return {
        "stream_compact": st_out.astype(np.float32),
        "stem_active": act_out.astype(np.float32),
        "mulan_emb": mu_out.astype(np.float32),
        "cf_emb": cf_out.astype(np.float32),
        "dynamics_16": dyn_out.astype(np.float32),
        "trajectory": traj_out.astype(np.float32),
    }


def to_signed_maxsim_inputs(
    stream_compact: torch.Tensor,
    stem_active: torch.Tensor,
    mulan_emb: torch.Tensor,
    cf_emb: torch.Tensor,
    dynamics_16: torch.Tensor,
    *,
    active_threshold: float = 0.35,
) -> dict[str, torch.Tensor]:
    """Convert `EigenRhythmEncoderV1` outputs directly into `SignedMaxSimMember.forward(...)` kwargs.

    Supports both single-chunk `(B, 5, K, 256)` (auto-expanded to `S=1`) and multi-section
    `(B, S, 5, K, 256)` tensors.
    """
    if stream_compact.ndim == 4:
        # Single chunk -> add S=1 section dimension
        stream_compact = stream_compact.unsqueeze(1)   # (B, 1, 5, K, D)
        stem_active = stem_active.unsqueeze(1)         # (B, 1, K, 4)
        mulan_emb = mulan_emb.unsqueeze(1)             # (B, 1, 512)
        dynamics_16 = dynamics_16.unsqueeze(1)         # (B, 1, 16)
    if cf_emb.ndim == 3:
        cf_emb = torch.nn.functional.normalize(cf_emb.mean(dim=1), dim=-1)  # (B, 256)

    # Mix temporal tokens: (B, S, K, G=1, D)
    omar = stream_compact[:, :, 0, :, :].unsqueeze(3)

    # 4 stem tokens active-weighted across K -> (B, S, 4, G=1, D) (unit-norm active, exact 0 inactive)
    stems_k = stream_compact[:, :, 1:5, :, :]          # (B, S, 4, K, D)
    w = stem_active.transpose(-2, -1).unsqueeze(-1)    # (B, S, 4, K, 1)
    denom = w.sum(dim=3).clamp(min=1e-5)               # (B, S, 4, 1)
    stems_pooled = (stems_k * w).sum(dim=3) / denom    # (B, S, 4, D)
    stem_act_chunk = stem_active.mean(dim=2) >= active_threshold  # (B, S, 4) bool
    stems_pooled = torch.nn.functional.normalize(stems_pooled, dim=-1) * stem_act_chunk.unsqueeze(-1).float()
    omar_stems = stems_pooled.unsqueeze(3)             # (B, S, 4, G=1, D)
    # SERV-02 fix: preserve dynamics_16[..., 4:8] (stem_energy_ratio) intact; NEVER overwrite with stem_active prob!
    raw_dyn = dynamics_16.clone()

    return {
        "omar": omar,
        "mulan": mulan_emb,
        "omar_stems": omar_stems,
        "stem_active": stem_act_chunk,
        "dynamics": dynamics_16,
        "raw_dynamics": raw_dyn,
        "cf_emb": cf_emb,
    }


def make_signed_maxsim_for_encoder_v1(
    *,
    compact_dim: int = 256,
    mulan_dim: int = 512,
    cf_dim: int = 256,
    temporal_k: int = 6,
    n_sections: int = 3,
    n_artists: int = 1,
    prototypes: int = 14,
    n_neg_protos: int = 6,
    dim: int = 192,
    dropout: float = 0.35,
) -> SignedMaxSimMember:
    """Instantiate a `SignedMaxSimMember` configured natively for compact `encoder_v1` vectors."""
    return SignedMaxSimMember(
        omar_dim=compact_dim,
        n_groups=1,
        mulan_dim=mulan_dim,
        dim=dim,
        hidden=dim,
        prototypes=prototypes,
        n_artists=n_artists,
        dropout=dropout,
        use_mulan=True,
        n_sections=n_sections,
        temporal_k=temporal_k,
        use_stems=True,
        n_stems=4,
        dynamics_dim=16,
        use_veto=True,
        n_neg_protos=n_neg_protos,
        cf_dim=cf_dim,
        acarec_dim=0,
        use_ple_heads=True,
    )


@dataclass
class EncoderV1Store:
    """Compact INT8 embedding store that is 100% drop-in compatible with `EmbeddingStore` & `find_tracks`."""

    keys: list[str]
    stream_q: np.ndarray          # (N, S, 5, K, 256) int8
    stream_scale: np.ndarray      # (N, S, 5, K) fp16
    stem_active_q: np.ndarray     # (N, S, K, 4) uint8
    mulan_q: np.ndarray           # (N, S, 512) int8
    mulan_scale: np.ndarray       # (N, S) fp16
    cf_q: np.ndarray              # (N, 256) int8
    cf_scale: np.ndarray          # (N,) fp16
    dynamics: np.ndarray          # (N, S, 16) fp16
    trajectory: np.ndarray        # (N, S, 6) fp16
    clap2_q: np.ndarray | None = None      # (N, S, 512) int8 (v1.2 serving head, SERV-02)
    clap2_scale: np.ndarray | None = None  # (N, S) fp16
    active_threshold: float = 0.35
    meta: dict = field(default_factory=dict)
    index: dict[str, int] = field(default_factory=dict)
    v2_keys: list[str] = field(default_factory=list)
    v2_index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.v2_keys = list(self.keys)
        self.v2_index = dict(self.index)

    def __len__(self) -> int:
        return len(self.keys)

    def has(self, key: str) -> bool:
        return key in self.index

    @property
    def has_v2(self) -> bool:
        return len(self.keys) > 0

    def has_all_v2(self, keys: list[str]) -> bool:
        return all(k in self.v2_index for k in keys)

    def rows(self, keys: list[str]) -> np.ndarray:
        return np.array([self.index[k] for k in keys], dtype=np.int64)

    @property
    def mulan(self) -> np.ndarray:
        """Dequantized `(N, S, 512)` float32 MuQ-MuLan embeddings (used directly by `find_tracks`)."""
        return dequantize_int8_symmetric(self.mulan_q, self.mulan_scale)

    @property
    def cf_emb(self) -> np.ndarray:
        """Dequantized `(N, 256)` float32 global CF embeddings for fast coarse retrieval."""
        return dequantize_int8_symmetric(self.cf_q, self.cf_scale)

    @property
    def clap2_emb(self) -> np.ndarray | None:
        """Dequantized `(N, S, 512)` float32 whitened CLAP2-L embeddings (v1.2 serving head)."""
        if self.clap2_q is None or self.clap2_scale is None:
            return None
        return dequantize_int8_symmetric(self.clap2_q, self.clap2_scale)

    def get_v2_arrays(
        self,
        keys: list[str],
        fields: tuple[str, ...] | None = None,
    ) -> dict[str, np.ndarray]:
        """Return `EmbeddingStore.get_v2_arrays`-compatible dict for `find_tracks` & `SignedMaxSimMember`."""
        want = set(fields) if fields is not None else {"omar_temporal", "omar_stems", "stem_active", "dynamics"}
        idx = self.rows(keys)
        out: dict[str, np.ndarray] = {}

        streams = None
        act_prob = None
        if "omar_temporal" in want or "omar_stems" in want:
            streams = dequantize_int8_symmetric(self.stream_q[idx], self.stream_scale[idx])  # (B, S, 5, K, D)
        if "omar_stems" in want or "stem_active" in want or "dynamics" in want:
            act_prob = dequantize_prob_uint8(self.stem_active_q[idx])  # (B, S, K, 4)

        if "omar_temporal" in want and streams is not None:
            # (B, S, K, G=1, D)
            out["omar_temporal"] = streams[:, :, 0, :, :][:, :, :, None, :]
        if "omar_stems" in want and streams is not None and act_prob is not None:
            # Active-weighted mean over K -> (B, S, 4, G=1, D) (unit-norm active, exact 0 inactive)
            stems_k = streams[:, :, 1:5, :, :]  # (B, S, 4, K, D)
            w = act_prob.transpose(0, 1, 3, 2)[..., None]  # (B, S, 4, K, 1)
            denom = np.maximum(w.sum(axis=3), 1e-5)
            pooled = (stems_k * w).sum(axis=3) / denom
            act_mask = (act_prob.mean(axis=2) >= self.active_threshold)[..., None].astype(np.float32)
            pooled = (pooled / np.maximum(np.linalg.norm(pooled, axis=-1, keepdims=True), 1e-8)) * act_mask
            out["omar_stems"] = pooled[:, :, :, None, :]
        if "stem_active" in want and act_prob is not None:
            out["stem_active"] = act_prob.mean(axis=2) >= self.active_threshold  # (B, S, 4) bool
        if "dynamics" in want:
            # SERV-02 fix: preserve dynamics_16[..., 4:8] (`stem_energy_ratio`) intact for --no-vocals & SignedMaxSim!
            out["dynamics"] = self.dynamics[idx].astype(np.float32).copy()
        if "clap2_l" in want and self.clap2_q is not None and self.clap2_scale is not None:
            out["clap2_l"] = dequantize_int8_symmetric(self.clap2_q[idx], self.clap2_scale[idx])
        return out

    def get_signed_maxsim_batch(self, keys: list[str], device: str = "cpu") -> dict[str, torch.Tensor]:
        """Fetch a ready-to-score batch dict for `SignedMaxSimMember`."""
        idx = self.rows(keys)
        streams = torch.from_numpy(dequantize_int8_symmetric(self.stream_q[idx], self.stream_scale[idx])).to(device)
        act = torch.from_numpy(dequantize_prob_uint8(self.stem_active_q[idx])).to(device)
        mu = torch.from_numpy(dequantize_int8_symmetric(self.mulan_q[idx], self.mulan_scale[idx])).to(device)
        cf = torch.from_numpy(dequantize_int8_symmetric(self.cf_q[idx], self.cf_scale[idx])).to(device)
        dyn = torch.from_numpy(self.dynamics[idx].astype(np.float32)).to(device)
        return to_signed_maxsim_inputs(streams, act, mu, cf, dyn, active_threshold=self.active_threshold)

    @classmethod
    def from_float_arrays(
        cls,
        keys: list[str],
        stream_compact: np.ndarray,
        stem_active: np.ndarray,
        mulan_emb: np.ndarray,
        cf_emb: np.ndarray,
        dynamics_16: np.ndarray,
        trajectory: np.ndarray,
        *,
        clap2_emb: np.ndarray | None = None,
        active_threshold: float = 0.35,
        meta: dict | None = None,
    ) -> EncoderV1Store:
        """Quantize float32 `encoder_v1` outputs into a compact INT8 store."""
        if stream_compact.ndim == 4:
            stream_compact = stream_compact[:, None, ...]
            stem_active = stem_active[:, None, ...]
            mulan_emb = mulan_emb[:, None, ...]
            dynamics_16 = dynamics_16[:, None, ...]
            trajectory = trajectory[:, None, ...]
            if clap2_emb is not None and clap2_emb.ndim == 2:
                clap2_emb = clap2_emb[:, None, ...]
        if cf_emb.ndim == 3:
            cf_emb = cf_emb.mean(axis=1)
            cf_emb = cf_emb / (np.linalg.norm(cf_emb, axis=-1, keepdims=True) + 1e-8)

        sq, ss = quantize_int8_symmetric(stream_compact)
        aq = quantize_prob_uint8(stem_active)
        mq, ms = quantize_int8_symmetric(mulan_emb)
        cq, cs = quantize_int8_symmetric(cf_emb)
        c2q, c2s = quantize_int8_symmetric(clap2_emb) if clap2_emb is not None else (None, None)
        return cls(
            keys=list(keys),
            stream_q=sq,
            stream_scale=ss,
            stem_active_q=aq,
            mulan_q=mq,
            mulan_scale=ms,
            cf_q=cq,
            cf_scale=cs,
            dynamics=np.asarray(dynamics_16, dtype=np.float16),
            trajectory=np.asarray(trajectory, dtype=np.float16),
            clap2_q=c2q,
            clap2_scale=c2s,
            active_threshold=active_threshold,
            meta=dict(meta or {}),
        )

    def save(self, out_dir: str | Path) -> dict[str, int]:
        """Atomically save compact INT8 memmap `.npy` files to `out_dir`."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        arrays = {
            "stream_q": self.stream_q,
            "stream_scale": self.stream_scale,
            "stem_active_q": self.stem_active_q,
            "mulan_q": self.mulan_q,
            "mulan_scale": self.mulan_scale,
            "cf_q": self.cf_q,
            "cf_scale": self.cf_scale,
            "dynamics": self.dynamics,
            "trajectory": self.trajectory,
        }
        if self.clap2_q is not None and self.clap2_scale is not None:
            arrays["clap2_q"] = self.clap2_q
            arrays["clap2_scale"] = self.clap2_scale
        sizes: dict[str, int] = {}
        for name, arr in arrays.items():
            target = d / f"{name}.npy"
            tmp = d / f".tmp_{name}.npy"
            with open(tmp, "wb") as f:
                np.save(f, arr)
            os.replace(tmp, target)
            sizes[name] = target.stat().st_size
        (d / "keys.json").write_text(json.dumps(self.keys))
        meta_out = {
            **self.meta,
            "n_items": len(self.keys),
            "active_threshold": self.active_threshold,
            "n_sections": int(self.stream_q.shape[1]),
            "temporal_k": int(self.stream_q.shape[3]),
            "compact_dim": int(self.stream_q.shape[4]),
        }
        (d / "meta.json").write_text(json.dumps(meta_out, indent=2))
        return sizes

    @classmethod
    def load(cls, store_dir: str | Path, *, mmap: bool = True) -> EncoderV1Store:
        """Load compact INT8 `EncoderV1Store` from disk (zero-copy mmap by default)."""
        d = Path(store_dir)
        keys = json.loads((d / "keys.json").read_text())
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        mode = "r" if mmap else None
        return cls(
            keys=keys,
            stream_q=np.load(d / "stream_q.npy", mmap_mode=mode),
            stream_scale=np.load(d / "stream_scale.npy", mmap_mode=mode),
            stem_active_q=np.load(d / "stem_active_q.npy", mmap_mode=mode),
            mulan_q=np.load(d / "mulan_q.npy", mmap_mode=mode),
            mulan_scale=np.load(d / "mulan_scale.npy", mmap_mode=mode),
            cf_q=np.load(d / "cf_q.npy", mmap_mode=mode),
            cf_scale=np.load(d / "cf_scale.npy", mmap_mode=mode),
            dynamics=np.load(d / "dynamics.npy", mmap_mode=mode),
            trajectory=np.load(d / "trajectory.npy", mmap_mode=mode),
            clap2_q=np.load(d / "clap2_q.npy", mmap_mode=mode) if (d / "clap2_q.npy").exists() else None,
            clap2_scale=np.load(d / "clap2_scale.npy", mmap_mode=mode) if (d / "clap2_scale.npy").exists() else None,
            active_threshold=float(meta.get("active_threshold", 0.35)),
            meta=meta,
        )
