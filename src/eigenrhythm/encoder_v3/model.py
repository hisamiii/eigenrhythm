"""`#731` XLA-native `EncoderV3-Chunk/AggNet` architecture.

Combines:
  1. Level-1 Chunk Trunk: wraps `EncoderV2Base` (`MXUPatchAudioStem` + `PureRoPEDiffV2Block`)
     with Audit #6 stability ON by default (`QK-Norm`, `FP32 RoPE`, `LayerScale`, `DropPath`,
     bounded `DiffV2` lambda), WSP `pool_cf T=3.0` temperature tempering, and 1-to-1 warm-start
     loading from `#622b` (`encoder_cotrain_best.pt`).
  2. Multi-Layer Tap Routing + `M_a = 8` Disentangled `256-d` Aspect Adapters with `#622b` seed
     projections and near-zero residual gates so step-0 starts at `#622b` quality with live grads.
  3. Level-2 `SongStructureAggNet` (2-layer Pre-RMSNorm Transformer over static `S_max = 6`
     chronological `15s` windows) with relative song-position `t/dur`, log-duration embedding,
     section-asymmetry weighting, `K_s = 4` structural arc tokens, and static-shape XLA masking.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from eigenrhythm.encoder_v1.model import AttentiveStatsPool, RMSNorm, SwiGLUConformerFFN
from eigenrhythm.encoder_v2.model import EncoderV2Base
from eigenrhythm.encoder_v3.config import (
    ASPECT_NAMES_8,
    TASTE_DIRECT_ASPECT_INDEX,
    VOCAL_LYRIC_ASPECT_INDEX,
    EncoderV3Config,
)


MIX_DB_DYNAMICS_INDEX: int = 8  # Feature contract: dynamics[:, 8] == mix_db


def mask_mix_db_from_dynamics(dyn: torch.Tensor, *, mix_db_index: int = MIX_DB_DYNAMICS_INDEX) -> torch.Tensor:
    """Zero out `dynamics[..., 8]` (`mix_db`) before downstream aspect/AggNet/HSTU consumption (P0-8 loudness invariance)."""
    if dyn.shape[-1] <= int(mix_db_index):
        return dyn
    # er6_a045: use torch.where instead of multiplicative * 0.0 so NaN/Inf at mix_db_index cannot survive
    keep = torch.ones((dyn.shape[-1],), device=dyn.device, dtype=torch.bool)
    keep[int(mix_db_index)] = False
    view_shape = (1,) * (dyn.ndim - 1) + (dyn.shape[-1],)
    return torch.where(keep.view(view_shape), dyn, torch.zeros_like(dyn))


def compute_relative_window_positions(window_mask: torch.Tensor) -> torch.Tensor:
    """Compute relative positions `(cumsum(wm) - 0.5) / valid_cnt` strictly within valid windows (P0-2).

    Guarantees any contiguous `W=2` crop gets exact `[0.25, 0.75]` regardless of start offset,
    matching 30s eval (`[True, True, False, ...]`) with zero position shift.
    """
    wm = window_mask.to(dtype=torch.bool)
    valid_cnt = wm.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    rank_in_valid = torch.cumsum(wm.float(), dim=-1)
    rp = ((rank_in_valid - 0.5) / valid_cnt).clamp(0.0, 1.0)
    return torch.where(wm, rp, torch.zeros_like(rp))


# Staggered domain-prior initial tap logits over (early, mid, upper, top) layers (P0-4 anti-collapse)
_ASPECT_TAP_PRIORS_4: dict[str, tuple[float, float, float, float]] = {
    "v_timbre_inst": (1.2, 0.6, -0.4, -0.8),
    "v_rhythm_groove": (1.0, 0.8, -0.3, -0.7),
    "v_vocal_lyric": (0.2, 1.0, 0.6, -0.4),
    "v_harmony_melody": (0.4, 1.0, 0.5, -0.5),
    "v_production_era": (0.8, 0.4, 0.2, -0.4),
    "v_section_arc": (-0.4, 0.3, 1.0, 0.6),
    "v_semantic_mood": (-0.8, -0.2, 0.8, 1.2),
    "v_taste_direct": (-1.0, -0.4, 0.6, 1.4),
}


def _build_tap_init_logits(name: str, n_taps: int) -> torch.Tensor:
    prior = torch.tensor(_ASPECT_TAP_PRIORS_4.get(name, (0.0, 0.0, 0.0, 0.0)), dtype=torch.float32)
    if int(n_taps) == 4:
        return prior
    return torch.nn.functional.interpolate(
        prior.view(1, 1, 4), size=int(n_taps), mode="linear", align_corners=True
    ).view(int(n_taps))


def _safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """FP32-safe unit-sphere normalization that returns exact zero on near-zero vectors."""
    xf = x.float()
    norm = xf.norm(dim=dim, keepdim=True)
    out = torch.where(norm > eps, xf / norm.clamp_min(eps), torch.zeros_like(xf))
    return out.to(dtype=x.dtype)


class TemperedAttentiveStatsPool(nn.Module):
    """Temperature-calibrated wrapper around `AttentiveStatsPool` (`pool_cf T=3.0` from WSP #732).

    Preserves the exact `score.*` submodule state_dict keys of `AttentiveStatsPool` so `#622b`
    checkpoints load 1-to-1 with zero key remapping while preventing single-token pooling collapse.
    """

    def __init__(self, base_pool: AttentiveStatsPool, temperature: float = 3.0):
        super().__init__()
        if float(temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.score = base_pool.score
        self.temperature = float(temperature)

    def set_temperature(self, temperature: float) -> None:
        if float(temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # V12-01 / w2_audit_er_07: compute attention-weighted moments strictly in FP32 outside
        # fp16 autocast so |x| >= ~256 never overflows `diff * diff` to +inf.
        logits = self.score(x).float() / self.temperature
        dev_type = x.device.type
        amp_dev = "cuda" if dev_type == "cuda" else ("xla" if dev_type == "xla" else ("tpu" if dev_type == "tpu" else "cpu"))
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            xf = x.float()
            w = torch.softmax(logits, dim=1)  # (B, T, 1) fp32
            w_t = w.transpose(1, 2)  # (B, 1, T) fp32
            mean = torch.bmm(w_t, xf).squeeze(1)
            diff = xf - mean.unsqueeze(1)
            var = torch.bmm(w_t, diff * diff).squeeze(1)
            std = torch.sqrt(var.clamp_min(0.0) + 1e-6)
        return torch.cat([mean.to(dtype=x.dtype), std.to(dtype=x.dtype)], dim=-1)


class _SingleAspectTapAdapter(nn.Module):
    """Per-aspect multi-layer tap router + SwiGLU adapter + `#622b` step-0 seed residual."""

    def __init__(
        self,
        d_model: int,
        n_taps: int,
        seed_dim: int,
        d_aspect: int,
        ffn_dim: int,
        *,
        res_gate_init: float = 0.05,
        tap_init_logits: torch.Tensor | None = None,
        identity_seed: bool = False,
        use_seed_rmsnorm: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_taps = int(n_taps)
        self.seed_dim = int(seed_dim)
        self.d_aspect = int(d_aspect)
        self.identity_seed = bool(identity_seed)
        self.use_seed_rmsnorm = bool(use_seed_rmsnorm)

        # Learned softmax over tapped trunk layers (P0-4: staggered per-aspect priors!)
        init_tl = (
            tap_init_logits.detach().clone().to(dtype=torch.float32)
            if tap_init_logits is not None
            else torch.zeros(self.n_taps, dtype=torch.float32)
        )
        self.tap_logits = nn.Parameter(init_tl)
        self.tap_norm = RMSNorm(self.d_model)
        self.pool_scorer = nn.Linear(self.d_model, 1)

        # 2-layer SwiGLU aspect adapter over attentive mean + std pooled tap state
        self.in_norm = RMSNorm(2 * self.d_model)
        self.in_proj = nn.Linear(2 * self.d_model, ffn_dim, bias=False)
        self.ffn = SwiGLUConformerFFN(ffn_dim, ffn_dim, dropout=float(dropout))
        self.out_norm = RMSNorm(ffn_dim)
        self.out_proj = nn.Linear(ffn_dim, self.d_aspect, bias=False)

        if self.identity_seed and self.seed_dim >= self.d_aspect:
            self.seed_proj: nn.Module | None = None
        else:
            proj_lin = nn.Linear(self.seed_dim, self.d_aspect, bias=False)
            # P0-4: Orthogonal projection preserves #622b view geometry without shrinking seed norms
            nn.init.orthogonal_(proj_lin.weight)
            if self.use_seed_rmsnorm:
                self.seed_proj = nn.Sequential(
                    RMSNorm(self.seed_dim),
                    proj_lin,
                )
            else:
                self.seed_proj = proj_lin
                # Optional train-only centering mean (exact 0.0 at zero-data init; populated by SVD init)
                self.register_buffer("seed_mu", torch.zeros(self.seed_dim, dtype=torch.float32))
        # Learnable residual gate (P0-4: 0.05 init avoids bf16 1e-4 starvation!)
        self.res_gate = nn.Parameter(torch.full((self.d_aspect,), float(res_gate_init), dtype=torch.float32))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        if (self.seed_proj is not None) and (not self.use_seed_rmsnorm):
            mu_key = prefix + "seed_mu"
            if mu_key not in state_dict:
                state_dict[mu_key] = torch.zeros(
                    self.seed_dim, device=self.seed_mu.device, dtype=torch.float32
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @torch.no_grad()
    def set_seed_projection(self, weight: torch.Tensor, mu: torch.Tensor | None = None) -> None:
        """Install a deterministic / train-only SVD projection matrix `(d_aspect, seed_dim)` and optional mean `mu`."""
        if self.seed_proj is None:
            raise ValueError("Cannot set seed projection on an identity_seed adapter")
        w_f = weight.detach().to(dtype=torch.float32)
        if tuple(w_f.shape) != (self.d_aspect, self.seed_dim):
            raise ValueError(
                f"Expected seed projection weight shape {(self.d_aspect, self.seed_dim)}, got {tuple(w_f.shape)}"
            )
        if not bool(torch.isfinite(w_f).all().item()):
            raise ValueError("FAIL-CLOSED: seed projection weight contains non-finite values")
        lin = self.seed_proj[1] if isinstance(self.seed_proj, nn.Sequential) else self.seed_proj
        assert isinstance(lin, nn.Linear)
        lin.weight.copy_(w_f.to(device=lin.weight.device, dtype=lin.weight.dtype))
        if hasattr(self, "seed_mu"):
            if mu is not None:
                mu_f = mu.detach().to(dtype=torch.float32).reshape(-1)
                if tuple(mu_f.shape) != (self.seed_dim,):
                    raise ValueError(f"Expected seed_mu shape {(self.seed_dim,)}, got {tuple(mu_f.shape)}")
                if not bool(torch.isfinite(mu_f).all().item()):
                    raise ValueError("FAIL-CLOSED: seed_mu contains non-finite values")
                self.seed_mu.copy_(mu_f.to(device=self.seed_mu.device, dtype=self.seed_mu.dtype))
            else:
                self.seed_mu.zero_()

    def forward(self, tapped_layers: torch.Tensor, seed_vec: torch.Tensor) -> torch.Tensor:
        """Compute `(B, d_aspect)` unit-norm aspect vector from `(B, N_taps, T, D)` and `(B, seed_dim)`."""
        w_tap = torch.softmax(self.tap_logits.float(), dim=0).to(dtype=tapped_layers.dtype)  # (N_taps,)
        h = torch.einsum("n,bntd->btd", w_tap, tapped_layers)
        h = self.tap_norm(h)

        # Attentive mean + std pooling (fp32 softmax for bf16 stability)
        pw = torch.softmax(self.pool_scorer(h).float(), dim=1).to(dtype=h.dtype)  # (B, T, 1)
        mean = (h * pw).sum(dim=1)
        diff = h - mean.unsqueeze(1)
        diff_f = diff.float()  # er6_a044: upcast before squaring to prevent fp16 overflow
        var = ((diff_f * diff_f) * pw.float()).sum(dim=1)
        std = torch.sqrt(var.clamp_min(0.0) + 1e-6).to(dtype=h.dtype)
        pooled = torch.cat([mean, std], dim=-1)  # (B, 2*D)

        a_hid = self.in_proj(self.in_norm(pooled))
        a_hid = a_hid + self.ffn(a_hid)
        delta = self.out_proj(self.out_norm(a_hid))

        if self.seed_proj is None:
            seed = seed_vec[..., : self.d_aspect]
        elif self.use_seed_rmsnorm:
            seed = self.seed_proj(seed_vec)
        else:
            seed = self.seed_proj(seed_vec - self.seed_mu.to(dtype=seed_vec.dtype))

        gate = torch.tanh(self.res_gate.to(dtype=delta.dtype))
        return _safe_l2_normalize(
            _safe_l2_normalize(seed, dim=-1) + gate * _safe_l2_normalize(delta, dim=-1),
            dim=-1,
        )


def _fit_centered_svd_projection(
    x: np.ndarray,
    *,
    fit_mask: np.ndarray | None,
    pc_indices: np.ndarray,
    out_dim: int,
    whiten_eps: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit zero-leakage centered SVD projection `(W: (out_dim, D), mu: (D,))` strictly on `fit_mask`."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D head array, got shape {arr.shape}")
    if fit_mask is not None:
        fm = np.asarray(fit_mask, dtype=bool).reshape(-1)
        if fm.shape != (arr.shape[0],):
            raise ValueError(f"fit_mask shape {fm.shape} != ({arr.shape[0]},)")
        sub = arr[fm]
    else:
        sub = arr
    if sub.shape[0] < 2:
        raise ValueError(f"FAIL-CLOSED: need >= 2 fit rows for SVD seed init, got {sub.shape[0]}")
    if not bool(np.all(np.isfinite(sub))):
        raise ValueError("FAIL-CLOSED: SVD seed fit rows contain NaN/Inf")
    # Normalize chunk-level head vectors before covariance fit (matching forward_chunk outputs)
    sub_n = sub / np.maximum(np.linalg.norm(sub, axis=-1, keepdims=True), 1e-6)
    sub64 = sub_n.astype(np.float64, copy=False)
    mu = sub64.mean(axis=0)  # (D,)
    xc = sub64 - mu[None, :]
    cov = (xc.T @ xc) / float(max(1, xc.shape[0] - 1))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    d_in = int(sub64.shape[1])
    sel = np.asarray(pc_indices, dtype=np.int64)
    sel = sel[sel < d_in][: int(out_dim)]
    V = eigvecs[:, sel]  # (d_in, k_sel)
    if whiten_eps is not None:
        eps_f = float(whiten_eps)
        if not math.isfinite(eps_f) or eps_f <= 0.0:
            raise ValueError(f"whiten_eps must be finite and > 0, got {whiten_eps}")
        mean_eig = float(np.mean(eigvals))
        scale = 1.0 / np.sqrt(eigvals[sel] + max(eps_f * mean_eig, 1e-7))
        W_t = V * scale[None, :]
    else:
        W_t = V
    W = np.zeros((int(out_dim), d_in), dtype=np.float32)
    W[: W_t.shape[1], :] = W_t.T.astype(np.float32)
    return W, mu.astype(np.float32)


class AspectTapAdapterBank(nn.Module):
    """Multi-layer tap-routed `M_a = 8` disentangled `256-d` aspect adapter bank.

    Under default `aspect_seed_layout="unsquashed_v2"` (docs/V4_FRONTIER_RESEARCH.md Axis 3):
      - Eliminates the untrained `1472 -> 256` random squash on `[mulan, clap2_l]` and duplicated
        cone-collapsed `mert`/`stream_compact` slots.
      - Uses complementary zero-overlap orthogonal partitions of full `mulan (512 -> 2x256)` across
        `v_semantic_mood (6)` & `v_vocal_lyric (2)` and `clap2_l (960 -> 2x256)` across
        `v_timbre_inst (0)` & `v_production_era (4)`, paired with dedicated un-diluted slots for
        `clap2` (`v_rhythm_groove (1)`), `mert` (`v_harmony_melody (3)`), identity-seeded
        `acoustic_mrl` (`v_section_arc (5)`), and identity-seeded `cf_emb[:d_aspect]` (`v_taste_direct (7)`).
      - Supports optional train-only centered interleaved SVD initialization via
        `fit_seed_projections_svd(...)` (zero test leakage).
    """

    def __init__(self, cfg: EncoderV3Config, *, n_total_layers: int):
        super().__init__()
        self.cfg = cfg
        self.n_total_layers = int(n_total_layers)
        self.layout = str(cfg.aspect_seed_layout)
        self.tap_indices: tuple[int, ...] = tuple(
            max(0, min(self.n_total_layers - 1, int(idx))) for idx in cfg.tap_layers
        )
        n_taps = len(self.tap_indices)
        c = cfg

        if self.layout == "legacy_v1":
            seed_dims: dict[str, int] = {
                "v_timbre_inst": c.mert_dim + 2 * c.compact_dim,
                "v_rhythm_groove": 2 * c.compact_dim + c.dynamics_dim,
                "v_vocal_lyric": c.compact_dim + c.mulan_dim,
                "v_harmony_melody": c.mert_dim + c.compact_dim,
                "v_production_era": c.clap2_dim + c.compact_dim,
                "v_section_arc": c.acoustic_mrl_dim + c.compact_dim + c.trajectory_dim,
                "v_semantic_mood": c.mulan_dim + c.clap2_l_dim,
                "v_taste_direct": c.cf_dim,
            }
            use_rmsnorm = True
        else:
            seed_dims = {
                "v_timbre_inst": c.clap2_l_dim,
                "v_rhythm_groove": c.clap2_dim,
                "v_vocal_lyric": c.mulan_dim,
                "v_harmony_melody": c.mert_dim,
                "v_production_era": c.clap2_l_dim,
                "v_section_arc": c.acoustic_mrl_dim,
                "v_semantic_mood": c.mulan_dim,
                "v_taste_direct": c.cf_dim,
            }
            use_rmsnorm = False

        self.adapters = nn.ModuleDict({
            name: _SingleAspectTapAdapter(
                d_model=c.d_model,
                n_taps=n_taps,
                seed_dim=seed_dims[name],
                d_aspect=c.d_aspect,
                ffn_dim=c.aspect_ffn_dim,
                res_gate_init=c.aspect_res_gate_init,
                tap_init_logits=_build_tap_init_logits(name, n_taps),
                identity_seed=(name == "v_taste_direct"),
                use_seed_rmsnorm=use_rmsnorm,
                dropout=c.dropout,
            )
            for name in ASPECT_NAMES_8
        })

        if self.layout == "unsquashed_v2":
            self._init_complementary_orthogonal_seeds()

    @torch.no_grad()
    def _init_complementary_orthogonal_seeds(self) -> None:
        """Initialize paired `mulan` & `clap2_l` aspect slots with disjoint orthogonal rows + identity `ac_mrl`."""
        d_a = int(self.cfg.d_aspect)
        # Paired lossless orthogonal split of mulan (512 -> 256 + 256) across v_semantic_mood & v_vocal_lyric
        if int(self.cfg.mulan_dim) >= 2 * d_a:
            q_mu = torch.empty((2 * d_a, int(self.cfg.mulan_dim)), dtype=torch.float32)
            nn.init.orthogonal_(q_mu)
            self.adapters["v_semantic_mood"].set_seed_projection(q_mu[:d_a])
            self.adapters["v_vocal_lyric"].set_seed_projection(q_mu[d_a:])
        # Paired disjoint orthogonal split of clap2_l (960 -> 256 + 256) across v_timbre_inst & v_production_era
        if int(self.cfg.clap2_l_dim) >= 2 * d_a:
            q_c2l = torch.empty((2 * d_a, int(self.cfg.clap2_l_dim)), dtype=torch.float32)
            nn.init.orthogonal_(q_c2l)
            self.adapters["v_timbre_inst"].set_seed_projection(q_c2l[:d_a])
            self.adapters["v_production_era"].set_seed_projection(q_c2l[d_a:])
        # Exact identity seed for v_section_arc when acoustic_mrl_dim == d_aspect (256 -> 256, zero squash!)
        if int(self.cfg.acoustic_mrl_dim) == d_a:
            self.adapters["v_section_arc"].set_seed_projection(torch.eye(d_a, dtype=torch.float32))

    @torch.no_grad()
    def fit_seed_projections_svd(
        self,
        chunk_heads: Mapping[str, np.ndarray | torch.Tensor],
        *,
        fit_mask: np.ndarray | torch.Tensor | None = None,
        whiten_eps: float | None = None,
    ) -> dict[str, Any]:
        """Fit train-only centered interleaved SVD projections into `unsquashed_v2` `seed_proj` layers.

        Args:
          chunk_heads: mapping containing `#622b` chunk outputs (`mulan_emb`, `clap2_l_emb`,
            `clap2_emb`, `mert_emb`, `acoustic_mrl_emb`), each `(N, D)` or `(N, C, D)`.
          fit_mask: optional `(N,)` boolean mask restricting SVD fit strictly to train/allowed rows.
          whiten_eps: optional P0-1 eigen-scaling ratio (e.g. `0.005`) to bake directly into
            `seed_proj`; keep `None` (default) for pure orthonormal SVD when downstream P0-1 ZCA is used.
        """
        if self.layout != "unsquashed_v2":
            raise ValueError(
                f"fit_seed_projections_svd requires aspect_seed_layout='unsquashed_v2', got {self.layout!r}"
            )
        req_keys = ("mulan_emb", "clap2_l_emb", "clap2_emb", "mert_emb", "acoustic_mrl_emb")
        missing = [k for k in req_keys if k not in chunk_heads]
        if missing:
            raise KeyError(f"fit_seed_projections_svd missing required head keys: {missing}")

        fm_np: np.ndarray | None = None
        if fit_mask is not None:
            fm_np = (
                fit_mask.detach().cpu().numpy().astype(bool)
                if isinstance(fit_mask, torch.Tensor)
                else np.asarray(fit_mask, dtype=bool)
            )

        def _to_np(k: str) -> np.ndarray:
            v = chunk_heads[k]
            return v.detach().float().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float32)

        d_a = int(self.cfg.d_aspect)
        ev = np.arange(0, 2 * d_a, 2, dtype=np.int64)
        od = np.arange(1, 2 * d_a, 2, dtype=np.int64)
        top = np.arange(0, d_a, dtype=np.int64)

        mu_arr = _to_np("mulan_emb")
        c2l_arr = _to_np("clap2_l_emb")
        c2_arr = _to_np("clap2_emb")
        me_arr = _to_np("mert_emb")
        ac_arr = _to_np("acoustic_mrl_emb")

        # Balanced interleaved PCs give paired slots equal step-0 SNR while covering 100% of top 2*d_a PCs
        mu_a_idx = ev if mu_arr.shape[-1] >= 2 * d_a else top
        mu_b_idx = od if mu_arr.shape[-1] >= 2 * d_a else top
        c2l_a_idx = ev if c2l_arr.shape[-1] >= 2 * d_a else top
        c2l_b_idx = od if c2l_arr.shape[-1] >= 2 * d_a else top

        plan: list[tuple[str, np.ndarray, np.ndarray, float | None]] = [
            ("v_timbre_inst", c2l_arr, c2l_a_idx, whiten_eps),
            ("v_rhythm_groove", c2_arr, top, whiten_eps),
            ("v_vocal_lyric", mu_arr, mu_b_idx, whiten_eps),
            ("v_harmony_melody", me_arr, top, (max(float(whiten_eps), 0.01) if whiten_eps is not None else None)),
            ("v_production_era", c2l_arr, c2l_b_idx, whiten_eps),
            ("v_section_arc", ac_arr, top, (max(float(whiten_eps), 0.01) if whiten_eps is not None else None)),
            ("v_semantic_mood", mu_arr, mu_a_idx, whiten_eps),
        ]
        fitted: list[str] = []
        for aname, arr, pc_idx, w_eps in plan:
            W_np, mu_np = _fit_centered_svd_projection(
                arr, fit_mask=fm_np, pc_indices=pc_idx, out_dim=d_a, whiten_eps=w_eps
            )
            self.adapters[aname].set_seed_projection(torch.from_numpy(W_np), torch.from_numpy(mu_np))
            fitted.append(aname)
        n_fit = int(fm_np.sum()) if fm_np is not None else int(mu_arr.shape[0])
        return {
            "fitted_aspects": fitted,
            "n_fit": n_fit,
            "d_aspect": d_a,
            "whiten_eps": whiten_eps,
        }

    def forward(
        self,
        stacked_layers: torch.Tensor,
        chunk_out: dict[str, torch.Tensor],
        *,
        zero_taste_direct: bool = False,
    ) -> torch.Tensor:
        """Return `(B, 8, d_aspect)` unit-norm aspect bank (`v_taste_direct` zeroed when `zero_taste_direct=True`)."""
        # Static-shape layer gather along dim=1: (B, L_tot, T, D) -> (B, N_taps, T, D)
        tapped = torch.stack([stacked_layers[:, li] for li in self.tap_indices], dim=1)

        mulan = chunk_out["mulan_emb"]
        clap2 = chunk_out["clap2_emb"]
        mert = chunk_out["mert_emb"]
        clap2_l = chunk_out["clap2_l_emb"]
        ac_mrl = chunk_out["acoustic_mrl_emb"]
        cf_emb = chunk_out["cf_emb"]

        if self.layout == "legacy_v1":
            sc = chunk_out["stream_compact"]  # (B, 5, K, compact_dim)
            sa = chunk_out["stem_active"].clamp(0.0, 1.0)  # (B, K, 4)
            mix_mean = sc[:, 0].mean(dim=1)  # (B, C)
            # Gate stems [drums=1, bass=2, other=3, vocals=4] by stem_active
            gate = (0.25 + 0.75 * sa.transpose(1, 2)).unsqueeze(-1).to(dtype=sc.dtype)  # (B, 4, K, 1)
            stems = (sc[:, 1:] * gate).mean(dim=2)  # (B, 4, C)
            drums_m, bass_m, other_m, vocal_m = stems[:, 0], stems[:, 1], stems[:, 2], stems[:, 3]
            mix_std = torch.sqrt(sc[:, 0].float().var(dim=1, unbiased=False).clamp_min(0.0) + 1e-6).to(dtype=sc.dtype)

            dyn = mask_mix_db_from_dynamics(chunk_out["dynamics_16"])  # P0-8: zero dynamics[:, 8] (mix_db)
            traj = chunk_out["trajectory"]
            dyn_s = dyn * (1.0 / math.sqrt(512.0))
            traj_s = traj * (1.0 / math.sqrt(512.0))

            seeds: dict[str, torch.Tensor] = {
                "v_timbre_inst": torch.cat([mert, mix_mean, other_m], dim=-1),
                "v_rhythm_groove": torch.cat([drums_m, bass_m, dyn_s], dim=-1),
                "v_vocal_lyric": torch.cat([vocal_m, mulan], dim=-1),
                "v_harmony_melody": torch.cat([mert, other_m], dim=-1),
                "v_production_era": torch.cat([clap2, mix_mean], dim=-1),
                "v_section_arc": torch.cat([ac_mrl, mix_std, traj_s], dim=-1),
                "v_semantic_mood": torch.cat([mulan, clap2_l], dim=-1),
                "v_taste_direct": cf_emb,
            }
        else:
            seeds = {
                "v_timbre_inst": clap2_l,
                "v_rhythm_groove": clap2,
                "v_vocal_lyric": mulan,
                "v_harmony_melody": mert,
                "v_production_era": clap2_l,
                "v_section_arc": ac_mrl,
                "v_semantic_mood": mulan,
                "v_taste_direct": cf_emb,
            }

        outs: list[torch.Tensor] = []
        for idx, name in enumerate(ASPECT_NAMES_8):
            v = self.adapters[name](tapped, seeds[name])
            if zero_taste_direct and idx == TASTE_DIRECT_ASPECT_INDEX:
                v = torch.zeros_like(v)
            outs.append(v)
        return torch.stack(outs, dim=1)  # (B, 8, d_aspect)


class _MaskedAggTransformerBlock(nn.Module):
    """Static-shape Pre-RMSNorm Transformer block with QK-Norm, masked attention, and LayerScale."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        *,
        dropout: float = 0.0,
        layer_scale_init: float = 1e-4,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.ln_attn = RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(float(dropout))

        self.ln_ff = RMSNorm(self.d_model)
        self.ff = SwiGLUConformerFFN(self.d_model, ffn_dim, dropout=float(dropout))

        self.ls_attn = nn.Parameter(torch.full((self.d_model,), float(layer_scale_init)))
        self.ls_ff = nn.Parameter(torch.full((self.d_model,), float(layer_scale_init)))

    def forward(self, x: torch.Tensor, window_mask: torch.Tensor) -> torch.Tensor:
        """Self-attend over `(B, S, D)` with static boolean `window_mask: (B, S)` (zero NaN on padded rows)."""
        B, S, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        h = self.ln_attn(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.reshape(B, S, H, Dh)).transpose(1, 2)  # (B, H, S, Dh)
        k = self.k_norm(k.reshape(B, S, H, Dh)).transpose(1, 2)
        v = v.reshape(B, S, H, Dh).transpose(1, 2)

        # Static-shape attention mask: allow valid keys + self-diagonal on padded rows (zero NaN grads)
        eye = torch.eye(S, device=x.device, dtype=torch.bool).unsqueeze(0)  # (1, S, S)
        valid_k = window_mask.unsqueeze(1).expand(B, S, S)
        allow = valid_k | eye
        scores = torch.matmul(q.float() * self.scale, k.float().transpose(-2, -1))  # (B, H, S, S)
        scores = scores.masked_fill(~allow.unsqueeze(1), -1e4)
        attn = torch.softmax(scores, dim=-1).to(dtype=v.dtype)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        out = self.out_proj(out)

        x = x + (self.ls_attn.to(dtype=out.dtype) * out)
        f = self.ff(self.ln_ff(x))
        x = x + (self.ls_ff.to(dtype=f.dtype) * f)
        return x.masked_fill(~window_mask.unsqueeze(-1), 0.0)


class SongStructureAggNet(nn.Module):
    """Level-2 2-layer Transformer over static `S_max = 6` chronological `15s` windows.

    Features:
      - Relative song-position embedding `t_w / duration_s` + log-duration embedding `log1p(dur / 60s)`.
      - Section-asymmetry weighting (zero-init scorer => exact uniform mean over valid windows at step-0).
      - Near-zero `LayerScale` and `agg_gate` => step-0 song aspects match masked window mean of `#622b`.
      - `K_s = 4` learned structural arc cross-attention queries (`intro`, `body`, `peak`, `outro`).
      - 100% static-shape XLA masks; safe under all-False masks or `NaN` in padded window slots.
    """

    def __init__(self, cfg: EncoderV3Config):
        super().__init__()
        self.cfg = cfg
        self.n_aspects = int(cfg.n_aspects)
        self.d_aspect = int(cfg.d_aspect)
        self.d_agg = int(cfg.agg_d_model)
        self.n_arc_tokens = int(cfg.n_arc_tokens)
        self.n_heads = int(cfg.agg_n_heads)
        self.head_dim = self.d_agg // self.n_heads

        in_dim = self.n_aspects * self.d_aspect + int(cfg.dynamics_dim)
        self.in_norm = RMSNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, self.d_agg, bias=False)

        # Relative song-position (t/dur + sinusoidal harmonic basis) + log-duration embedding
        self.pos_mlp = nn.Sequential(
            nn.Linear(7, self.d_agg // 2),
            nn.SiLU(),
            nn.Linear(self.d_agg // 2, self.d_agg),
        )
        self.dur_mlp = nn.Sequential(
            nn.Linear(2, self.d_agg // 2),
            nn.SiLU(),
            nn.Linear(self.d_agg // 2, self.d_agg),
        )

        self.blocks = nn.ModuleList([
            _MaskedAggTransformerBlock(
                self.d_agg,
                self.n_heads,
                cfg.agg_ffn_dim,
                dropout=cfg.agg_dropout,
                layer_scale_init=cfg.agg_layer_scale_init,
            )
            for _ in range(int(cfg.agg_n_layers))
        ])
        self.out_norm = RMSNorm(self.d_agg)

        # Section-asymmetry weighting scorer (P0-4: small normal init so asym_scorer[1] gets live step-0 grad!)
        self.asym_scorer = nn.Sequential(
            RMSNorm(self.d_agg),
            nn.Linear(self.d_agg, self.d_agg // 4),
            nn.SiLU(),
            nn.Linear(self.d_agg // 4, 1),
        )
        nn.init.normal_(self.asym_scorer[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.asym_scorer[-1].bias)

        # Residual structural delta onto weighted chunk aspects
        self.aspect_delta_proj = nn.Linear(self.d_agg, self.n_aspects * self.d_aspect, bias=False)
        self.agg_gate = nn.Parameter(
            torch.full((self.n_aspects, 1), float(cfg.agg_res_gate_init), dtype=torch.float32)
        )
        # Final strictly linear zero-bias per-aspect projection (identity init; folds AudioHSTU W_item_a + P0-1 rotation)
        self.final_aspect_proj = nn.Parameter(
            torch.eye(self.d_aspect, dtype=torch.float32).unsqueeze(0).repeat(self.n_aspects, 1, 1)
        )
        # Optional frozen P0-1 affine ZCA whitening buffers (Phase-1 <-> Phase-2 exact space parity!)
        self.register_buffer("aspect_zca_mu", torch.zeros(self.n_aspects, self.d_aspect, dtype=torch.float32))
        self.register_buffer(
            "aspect_zca_mat",
            torch.eye(self.d_aspect, dtype=torch.float32).unsqueeze(0).repeat(self.n_aspects, 1, 1),
        )
        self.register_buffer("aspect_zca_enabled", torch.tensor(False, dtype=torch.bool))
        self._use_aspect_zca: bool = False

        # K_s = 4 structural arc cross-attention queries (intro, body, peak, outro)
        self.arc_queries = nn.Parameter(
            torch.randn(self.n_arc_tokens, self.d_agg) * (1.0 / math.sqrt(float(self.d_agg)))
        )
        self.arc_q_norm = RMSNorm(self.head_dim)
        self.arc_k_norm = RMSNorm(self.head_dim)
        self.arc_q_proj = nn.Linear(self.d_agg, self.d_agg, bias=False)
        self.arc_k_proj = nn.Linear(self.d_agg, self.d_agg, bias=False)
        self.arc_v_proj = nn.Linear(self.d_agg, self.d_agg, bias=False)
        self.arc_out_proj = nn.Linear(self.d_agg, self.d_aspect, bias=False)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Backward compatibility with pre-ZCA EncoderV3 checkpoints under strict=True
        for buf_name, default_val in (
            ("aspect_zca_mu", torch.zeros(self.n_aspects, self.d_aspect, dtype=torch.float32)),
            (
                "aspect_zca_mat",
                torch.eye(self.d_aspect, dtype=torch.float32).unsqueeze(0).repeat(self.n_aspects, 1, 1),
            ),
            ("aspect_zca_enabled", torch.tensor(False, dtype=torch.bool)),
        ):
            k = prefix + buf_name
            if k not in state_dict:
                state_dict[k] = default_val.to(device=self.aspect_zca_mu.device)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._use_aspect_zca = bool(self.aspect_zca_enabled.detach().cpu().item())

    @torch.no_grad()
    def set_aspect_zca(self, mu: torch.Tensor, mat: torch.Tensor, *, enabled: bool = True) -> None:
        """Install frozen per-aspect P0-1 ZCA whitening transform `(mu, W_zca)` into registered buffers."""
        mu_f = mu.detach().to(device=self.aspect_zca_mu.device, dtype=torch.float32)
        mat_f = mat.detach().to(device=self.aspect_zca_mat.device, dtype=torch.float32)
        if tuple(mu_f.shape) != (self.n_aspects, self.d_aspect):
            raise ValueError(f"aspect_zca_mu shape must be {(self.n_aspects, self.d_aspect)}, got {tuple(mu_f.shape)}")
        if tuple(mat_f.shape) != (self.n_aspects, self.d_aspect, self.d_aspect):
            raise ValueError(
                f"aspect_zca_mat shape must be {(self.n_aspects, self.d_aspect, self.d_aspect)}, got {tuple(mat_f.shape)}"
            )
        if not bool(torch.isfinite(mu_f).all().item()) or not bool(torch.isfinite(mat_f).all().item()):
            raise ValueError("aspect_zca_mu / aspect_zca_mat must be strictly finite")
        self.aspect_zca_mu.copy_(mu_f)
        self.aspect_zca_mat.copy_(mat_f)
        self.aspect_zca_enabled.fill_(bool(enabled))
        self._use_aspect_zca = bool(enabled)

    @torch.no_grad()
    def clear_aspect_zca(self) -> None:
        self.aspect_zca_mu.zero_()
        eye = torch.eye(self.d_aspect, device=self.aspect_zca_mat.device, dtype=torch.float32).unsqueeze(0)
        self.aspect_zca_mat.copy_(eye.expand(self.n_aspects, self.d_aspect, self.d_aspect))
        self.aspect_zca_enabled.fill_(False)
        self._use_aspect_zca = False

    def has_aspect_zca(self) -> bool:
        return bool(self._use_aspect_zca)

    def forward(
        self,
        chunk_aspects: torch.Tensor,
        chunk_dynamics: torch.Tensor,
        window_mask: torch.Tensor,
        *,
        rel_pos: torch.Tensor | None = None,
        duration_sec: torch.Tensor | None = None,
        zero_taste_direct: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Aggregate `(B, S, 8, d_aspect)` -> song-level `aspects`, `arc_tokens`, `window_weights`."""
        B, S, M, Da = chunk_aspects.shape
        device = chunk_aspects.device
        dtype = chunk_aspects.dtype
        wm = window_mask.to(device=device, dtype=torch.bool)  # (B, S)

        # Sanitize padded slots BEFORE any linear/norm so NaN in masked windows cannot corrupt grads
        ca = torch.where(wm[:, :, None, None], chunk_aspects, torch.zeros_like(chunk_aspects))
        cd = torch.where(wm[:, :, None], chunk_dynamics, torch.zeros_like(chunk_dynamics))
        cd = torch.nan_to_num(cd, nan=0.0, posinf=0.0, neginf=0.0)
        ca = torch.nan_to_num(ca, nan=0.0, posinf=0.0, neginf=0.0)
        # P0-8: mask dynamics[:, 8] (mix_db) before feeding AggNet so +6 dB gain gives exact cos=1.0000 invariance
        cd_nomix = mask_mix_db_from_dynamics(cd)

        valid_cnt_1d = wm.float().sum(dim=-1)  # (B,)
        if rel_pos is None:
            # P0-2: relative position strictly within valid windows => any W=2 crop gets exact [0.25, 0.75]!
            rp = compute_relative_window_positions(wm)
        else:
            rp = torch.where(wm, rel_pos.to(device=device, dtype=torch.float32), torch.zeros((B, S), device=device))
            rp = torch.nan_to_num(rp, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

        if duration_sec is None:
            dur = valid_cnt_1d.clamp_min(1.0) * 15.0  # (B,)
        else:
            dur = torch.nan_to_num(
                duration_sec.to(device=device, dtype=torch.float32), nan=30.0, posinf=600.0, neginf=15.0
            ).clamp(1.0, 3600.0)

        # Build window tokens (using mix_db-masked dynamics!)
        flat_in = torch.cat([ca.reshape(B, S, M * Da), cd_nomix * (1.0 / math.sqrt(512.0))], dim=-1)
        h = self.in_proj(self.in_norm(flat_in))

        # Relative song position features (7-d: rp, sin/cos 1pi, 2pi, 4pi)
        ang1 = rp * math.pi
        ang2 = rp * (2.0 * math.pi)
        ang4 = rp * (4.0 * math.pi)
        pos_feats = torch.stack(
            [rp, torch.sin(ang1), torch.cos(ang1), torch.sin(ang2), torch.cos(ang2), torch.sin(ang4), torch.cos(ang4)],
            dim=-1,
        ).to(dtype=dtype)
        dur_feats = torch.stack(
            [torch.log1p(dur / 60.0), (dur / 240.0).clamp(0.0, 2.0)],
            dim=-1,
        ).to(dtype=dtype)
        # P0-2: Zero out dur_mlp whenever valid window count <= preview_crop_windows (W<=2)
        # so AggNet cannot branch on clip length between 30s preview eval and W=2 crops!
        use_dur = (valid_cnt_1d > float(self.cfg.preview_crop_windows)).to(dtype=dtype)[:, None, None]
        h = h + self.pos_mlp(pos_feats) + use_dur * self.dur_mlp(dur_feats).unsqueeze(1)
        h = h.masked_fill(~wm.unsqueeze(-1), 0.0)

        for blk in self.blocks:
            h = blk(h, wm)
        h = self.out_norm(h).masked_fill(~wm.unsqueeze(-1), 0.0)

        # Section-asymmetry weights (uniform across valid windows at step-0; exact 0 on padded windows)
        has_any = wm.any(dim=-1)  # (B,)
        asym_logits = self.asym_scorer(h).squeeze(-1).float()  # (B, S)
        # Ensure at least slot 0 is unmasked inside softmax for all-False rows so softmax never produces NaN
        wm_safe = wm.clone()
        k0_guard = torch.zeros_like(wm_safe)
        k0_guard[:, 0] = ~has_any
        wm_safe = wm_safe | k0_guard
        asym_logits = asym_logits.masked_fill(~wm_safe, -1e4)
        w_raw = torch.softmax(asym_logits, dim=-1) * wm.float()
        w_norm = w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # (B, S)

        # Song-level aspects: unit-normalized weighted chunk aspects + bounded gated structural delta
        base_aspects = _safe_l2_normalize((ca.float() * w_norm[:, :, None, None]).sum(dim=1), dim=-1)  # (B, 8, Da)
        pooled_h = (h.float() * w_norm[:, :, None]).sum(dim=1).to(dtype=dtype)  # (B, d_agg)
        delta_aspects = _safe_l2_normalize(self.aspect_delta_proj(pooled_h).reshape(B, M, Da).float(), dim=-1)
        gate = torch.tanh(self.agg_gate.float()).unsqueeze(0)  # (1, 8, 1)
        raw_aspects = base_aspects + gate * delta_aspects
        proj_aspects = torch.einsum("aij,baj->bai", self.final_aspect_proj.float(), raw_aspects)
        song_aspects = _safe_l2_normalize(proj_aspects, dim=-1)
        if self._use_aspect_zca:
            xc = song_aspects - self.aspect_zca_mu.float().unsqueeze(0)
            xw = torch.einsum("bad,adk->bak", xc, self.aspect_zca_mat.float())
            song_aspects = _safe_l2_normalize(xw, dim=-1)
        song_aspects = song_aspects.to(dtype=dtype)
        song_aspects = torch.where(has_any[:, None, None], song_aspects, torch.zeros_like(song_aspects))
        pre_l2_norms = proj_aspects.norm(dim=-1)
        pre_l2_norms = torch.where(has_any[:, None], pre_l2_norms, torch.zeros_like(pre_l2_norms))
        if zero_taste_direct:
            mask_td = torch.ones((1, M, 1), device=device, dtype=dtype)
            mask_td[:, TASTE_DIRECT_ASPECT_INDEX, :] = 0.0
            song_aspects = song_aspects * mask_td

        # K_s = 4 learned structural arc tokens via multi-head cross-attention over h
        H, Dh = self.n_heads, self.head_dim
        Q = self.n_arc_tokens
        q = self.arc_q_proj(self.arc_queries.to(dtype=dtype)).reshape(1, Q, H, Dh).permute(0, 2, 1, 3)
        q = self.arc_q_norm(q).expand(B, H, Q, Dh)
        k = self.arc_k_norm(self.arc_k_proj(h).reshape(B, S, H, Dh).permute(0, 2, 1, 3))
        v = self.arc_v_proj(h).reshape(B, S, H, Dh).permute(0, 2, 1, 3)
        arc_scores = torch.matmul(q.float() * (1.0 / math.sqrt(float(Dh))), k.float().transpose(-2, -1))
        arc_scores = arc_scores.masked_fill(~wm_safe[:, None, None, :], -1e4)
        arc_w = torch.softmax(arc_scores, dim=-1).to(dtype=dtype)
        arc_ctx = torch.matmul(arc_w, v).transpose(1, 2).reshape(B, Q, self.d_agg)
        arc_tokens = _safe_l2_normalize(self.arc_out_proj(arc_ctx), dim=-1)
        arc_tokens = torch.where(has_any[:, None, None], arc_tokens, torch.zeros_like(arc_tokens))

        # Song-level dynamics (masked mean; preserves dynamics[:, 8] == mix_db for telemetry)
        song_dyn = (cd.float() * w_norm[:, :, None]).sum(dim=1).to(dtype=dtype)

        return {
            "aspects": song_aspects,
            "pre_l2_aspect_norms": pre_l2_norms,
            "arc_tokens": arc_tokens,
            "window_weights": w_norm.to(dtype=dtype),
            "dynamics_16": song_dyn,
            "rel_pos": rp.to(dtype=dtype),
            "agg_hidden": h,
        }


class EncoderV3ChunkAggNet(nn.Module):
    """Unified `EncoderV3-Chunk/AggNet` (`#731`) with `#622b` warm-start and static-shape XLA execution."""

    def __init__(self, cfg: EncoderV3Config | None = None):
        super().__init__()
        self.cfg = cfg or EncoderV3Config.base()
        c = self.cfg

        # Level-1 chunk encoder reusing EncoderV2Base (single source of truth; 1:1 #622b warm-start)
        v2_cfg = c.to_encoder_v2_config()
        self.chunk_encoder = EncoderV2Base(v2_cfg)

        # Apply WSP #732 pool_cf temperature calibration without altering state_dict key names
        if hasattr(self.chunk_encoder, "cf_branch") and hasattr(self.chunk_encoder.cf_branch, "pool_cf"):
            self.chunk_encoder.cf_branch.pool_cf = TemperedAttentiveStatsPool(
                self.chunk_encoder.cf_branch.pool_cf,
                temperature=c.pool_cf_temperature,
            )

        # Multi-layer tap-routed M_a = 8 aspect adapter bank
        self.aspect_bank = AspectTapAdapterBank(
            c,
            n_total_layers=self.chunk_encoder.cfg.total_backbone_layers,
        )

        # Level-2 SongStructureAggNet
        self.agg_net = SongStructureAggNet(c)

        # Optional static-masked offline teacher projection heads (training-only, unused when teacher_mask=0)
        self.teacher_vocal_lyric_proj = nn.Linear(c.d_aspect, c.teacher_vocal_lyric_dim, bias=False)
        self.teacher_mulan_proj = nn.Linear(c.d_aspect, c.teacher_mulan_dim, bias=False)
        self.teacher_stem_proj = nn.Linear(
            2 * c.d_aspect, c.teacher_n_stems * c.teacher_stem_dim, bias=False
        )
        self.teacher_acoustic_desc_proj = nn.Linear(
            2 * c.d_aspect, c.teacher_acoustic_desc_dim, bias=False
        )

    def set_pool_cf_temperature(self, temperature: float) -> None:
        pool = getattr(getattr(self.chunk_encoder, "cf_branch", None), "pool_cf", None)
        if isinstance(pool, TemperedAttentiveStatsPool):
            pool.set_temperature(float(temperature))
        self.cfg.pool_cf_temperature = float(temperature)

    def set_aspect_zca(self, mu: torch.Tensor, mat: torch.Tensor, *, enabled: bool = True) -> None:
        """Install frozen per-aspect P0-1 ZCA whitening transform into `self.agg_net`."""
        self.agg_net.set_aspect_zca(mu, mat, enabled=enabled)

    @torch.no_grad()
    def fit_aspect_seed_projections_svd(
        self,
        chunk_heads: Mapping[str, np.ndarray | torch.Tensor],
        *,
        fit_mask: np.ndarray | torch.Tensor | None = None,
        whiten_eps: float | None = None,
    ) -> dict[str, Any]:
        """Fit train-only centered interleaved SVD projections into `self.aspect_bank` (zero test leakage)."""
        return self.aspect_bank.fit_seed_projections_svd(
            chunk_heads,
            fit_mask=fit_mask,
            whiten_eps=whiten_eps,
        )

    def clear_aspect_zca(self) -> None:
        self.agg_net.clear_aspect_zca()

    def has_aspect_zca(self) -> bool:
        return self.agg_net.has_aspect_zca()

    def get_aspect_zca_state(self) -> dict[str, Any] | None:
        if not self.agg_net.has_aspect_zca():
            return None
        return {
            "mu": self.agg_net.aspect_zca_mu.detach().cpu().clone(),
            "mat": self.agg_net.aspect_zca_mat.detach().cpu().clone(),
            "enabled": True,
        }

    def configure_stage2_unfreezing(self, unfreeze_top_blocks: int = 4) -> dict[str, int]:
        """Freeze lower Level-1 trunk blocks while keeping top `N` blocks + heads + aspects + AggNet trainable."""
        n_layers = len(self.chunk_encoder.layers)
        n_unfreeze = max(0, min(n_layers, int(unfreeze_top_blocks)))
        cut = n_layers - n_unfreeze

        for p in self.chunk_encoder.parameters():
            p.requires_grad = True
        for p in self.chunk_encoder.stem.parameters():
            p.requires_grad = False
        for li in range(cut):
            for p in self.chunk_encoder.layers[li].parameters():
                p.requires_grad = False

        # Always keep aspect adapters, SongStructureAggNet, and optional teacher projs trainable
        for mod in (
            self.aspect_bank,
            self.agg_net,
            self.teacher_vocal_lyric_proj,
            self.teacher_mulan_proj,
            self.teacher_stem_proj,
            self.teacher_acoustic_desc_proj,
        ):
            for p in mod.parameters():
                p.requires_grad = True

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.parameters())
        return {
            "total_params": int(n_total),
            "trainable_params": int(n_train),
            "frozen_layers": int(cut),
            "unfrozen_layers": int(n_unfreeze),
        }

    def load_from_encoder_v2_622b(
        self,
        ckpt_or_state: str | dict[str, Any],
        *,
        prefer_ema: bool = True,
        strict_step0_parity: bool = False,
    ) -> dict[str, Any]:
        """Warm-start Level-1 chunk trunk & acoustic/CF heads cleanly from a `#622b` (`EncoderV2Base`) checkpoint.

        Sets trunk `LayerScale` (`ls_attn`, `ls_ff`) to `1.0` so `#622b` layers produce exact identity
        residual scales at step 0, and optionally sets `pool_cf` temperature to `1.0` + `aspect_res_gate=0`
        when `strict_step0_parity=True`.
        """
        if isinstance(ckpt_or_state, str):
            payload = torch.load(ckpt_or_state, map_location="cpu", weights_only=False)
        else:
            payload = ckpt_or_state

        source_key = "raw_state_dict"
        if isinstance(payload, dict):
            base_sd: dict[str, Any] = {}
            if isinstance(payload.get("model_state"), dict):
                base_sd.update(payload["model_state"])
                source_key = "model_state"
            elif isinstance(payload.get("state_dict"), dict):
                base_sd.update(payload["state_dict"])
                source_key = "state_dict"

            ema_obj = payload.get("ema_state") if prefer_ema else None
            if isinstance(ema_obj, dict):
                if isinstance(ema_obj.get("shadow"), dict):
                    # ModelEMA / CFOnlyModelEMA format: overlay shadow tensors onto full model_state
                    base_sd.update(ema_obj["shadow"])
                    source_key = "model_state+ema_state.shadow" if source_key != "raw_state_dict" else "ema_state.shadow"
                else:
                    base_sd.update(ema_obj)
                    source_key = "ema_state"
            raw_sd = base_sd if base_sd else payload
        else:
            raise TypeError(f"Unsupported checkpoint object type: {type(ckpt_or_state)!r}")

        # Strip optional `_orig_mod.` or `chunk_encoder.` prefix
        cleaned_sd: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if not isinstance(v, torch.Tensor):
                continue
            nk = k
            if nk.startswith("_orig_mod."):
                nk = nk[len("_orig_mod.") :]
            if nk.startswith("chunk_encoder."):
                nk = nk[len("chunk_encoder.") :]
            cleaned_sd[nk] = v

        target_sd = self.chunk_encoder.state_dict()
        loadable: dict[str, torch.Tensor] = {}
        shape_mismatches: list[str] = []
        unexpected: list[str] = []
        for k, v in cleaned_sd.items():
            if k not in target_sd:
                unexpected.append(k)
                continue
            if tuple(v.shape) != tuple(target_sd[k].shape):
                shape_mismatches.append(f"{k}: src={tuple(v.shape)} != dst={tuple(target_sd[k].shape)}")
                continue
            loadable[k] = v

        if shape_mismatches:
            raise ValueError(
                f"Warm-start shape mismatch loading #622b into EncoderV3: {shape_mismatches[:8]}"
            )
        if len(loadable) == 0:
            avail_keys = list(payload.keys())[:8] if isinstance(payload, dict) else [type(payload).__name__]
            raise RuntimeError(
                f"FAIL-CLOSED: loaded 0 tensors from #622b checkpoint into EncoderV3 "
                f"(source_key={source_key!r}, top_keys={avail_keys}, unexpected={len(unexpected)})"
            )

        res = self.chunk_encoder.load_state_dict(loadable, strict=False)

        # Ensure newly added Audit #6 LayerScale parameters start at exact 1.0 and ESC alpha_l at exact 0.0
        with torch.no_grad():
            for li, blk in enumerate(self.chunk_encoder.layers):
                if getattr(blk, "ls_attn", None) is not None and f"layers.{li}.ls_attn" not in loadable:
                    blk.ls_attn.fill_(1.0)
                if getattr(blk, "ls_ff", None) is not None and f"layers.{li}.ls_ff" not in loadable:
                    blk.ls_ff.fill_(1.0)
                if getattr(blk, "esc_alpha", None) is not None and f"layers.{li}.esc_alpha" not in loadable:
                    blk.esc_alpha.zero_()
            if strict_step0_parity:
                self.set_pool_cf_temperature(1.0)
                for ad in self.aspect_bank.adapters.values():
                    ad.res_gate.zero_()
                self.agg_net.agg_gate.zero_()
                self.agg_net.asym_scorer[-1].weight.zero_()
                self.agg_net.asym_scorer[-1].bias.zero_()
                for blk in self.agg_net.blocks:
                    blk.ls_attn.zero_()
                    blk.ls_ff.zero_()

        return {
            "source_key": source_key,
            "loaded_tensors": len(loadable),
            "missing_keys": list(res.missing_keys),
            "unexpected_keys": unexpected,
            "pool_cf_temperature": float(self.cfg.pool_cf_temperature),
        }

    def _finish_chunk_from_layers(
        self,
        layer_outs: list[torch.Tensor],
        aux_stats: torch.Tensor,
        *,
        include_cf: bool = True,
        zero_taste_direct: bool = False,
        active_pos_ids: torch.Tensor | None = None,
        orig_seq_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        out, stacked, last_hidden = self.chunk_encoder._finish_acoustic_trunk_from_layers(
            layer_outs,
            aux_stats,
            return_teacher=False,
            active_pos_ids=active_pos_ids,
            orig_seq_len=orig_seq_len,
        )
        if include_cf:
            stem_active_chunk = out["stem_active"].mean(dim=1)
            cf_emb, _ = self.chunk_encoder.cf_branch(
                stacked,
                last_hidden,
                stream_compact=out["stream_compact"],
                stem_active_chunk=stem_active_chunk,
                mulan_emb=out["mulan_emb"],
                clap2_emb=out["clap2_emb"],
                mert_emb=out["mert_emb"],
                stem_active=out["stem_active"],
                detach_trunk=False,
                return_svd=False,
            )
            out["cf_emb"] = cf_emb
        else:
            out["cf_emb"] = torch.zeros(
                (aux_stats.shape[0], self.cfg.cf_dim),
                device=aux_stats.device,
                dtype=out["mulan_emb"].dtype,
            )

        chunk_aspects = self.aspect_bank(
            stacked,
            out,
            zero_taste_direct=(bool(zero_taste_direct) or not bool(include_cf)),
        )
        out["chunk_aspects"] = chunk_aspects
        return out

    def forward_chunk_from_prefix(
        self,
        frozen_prefix_outs: torch.Tensor,
        aux_stats: torch.Tensor,
        *,
        start_idx: int,
        include_cf: bool = True,
        zero_taste_direct: bool = False,
        x_0_norm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Finish Level-1 chunk trunk + CF + AspectTapAdapterBank from precomputed `forward_frozen_prefix` states."""
        ce = self.chunk_encoder
        c = ce.cfg
        s_idx = int(start_idx)
        n_slices = int(frozen_prefix_outs.shape[1])
        expected_frozen = len(ce.early_layers) + s_idx
        if bool(c.use_esc):
            if x_0_norm is None:
                if n_slices != expected_frozen + 1:
                    raise ValueError(
                        f"FAIL-CLOSED: forward_chunk_from_prefix with use_esc=True requires x_0_norm "
                        f"(expected {expected_frozen + 1} packed slices, got {n_slices})"
                    )
                x_0_norm = frozen_prefix_outs[:, 0]
                prefix_layers = frozen_prefix_outs[:, 1:]
            else:
                if n_slices == expected_frozen + 1:
                    prefix_layers = frozen_prefix_outs[:, 1:]
                elif n_slices == expected_frozen:
                    prefix_layers = frozen_prefix_outs
                else:
                    raise ValueError(
                        f"frozen_prefix_outs has {n_slices} slices, expected {expected_frozen} "
                        f"(or {expected_frozen + 1} with packed x_0_norm)"
                    )
        else:
            if n_slices != expected_frozen:
                raise ValueError(
                    f"frozen_prefix_outs has {n_slices} layers, expected {expected_frozen}"
                )
            prefix_layers = frozen_prefix_outs

        n_frozen = int(prefix_layers.shape[1])
        T_seq = int(prefix_layers.shape[2])
        h = prefix_layers[:, -1]
        if T_seq <= ce.rope_cos.shape[2]:
            if (not c.rope_fp32) and h.dtype == torch.bfloat16 and not torch.onnx.is_in_onnx_export():
                cos, sin = ce.rope_cos_bf16, ce.rope_sin_bf16
            else:
                cos, sin = ce.rope_cos, ce.rope_sin
        else:
            from eigenrhythm.encoder_v1.model import _build_rope_cache

            cos, sin = _build_rope_cache(T_seq, c.d_model // c.n_heads)
            rope_dt = torch.float32 if c.rope_fp32 else h.dtype
            cos, sin = cos.to(h.device, rope_dt), sin.to(h.device, rope_dt)
        cos_upper = cos[:, :, :T_seq, :]
        sin_upper = sin[:, :, :T_seq, :]
        if (not c.rope_fp32) and cos_upper.dtype != h.dtype:
            cos_upper = cos_upper.to(dtype=h.dtype)
            sin_upper = sin_upper.to(dtype=h.dtype)

        layer_outs: list[torch.Tensor] = [prefix_layers[:, i] for i in range(n_frozen)]
        for li in range(s_idx, len(ce.layers)):
            blk = ce.layers[li]
            if (x_0_norm is not None) and bool(getattr(blk, "use_esc", False)):
                h = blk(h, cos_upper, sin_upper, pos_ids=None, x_0_norm=x_0_norm)
            else:
                h = blk(h, cos_upper, sin_upper, pos_ids=None)
            layer_outs.append(h)

        return self._finish_chunk_from_layers(
            layer_outs,
            aux_stats,
            include_cf=include_cf,
            zero_taste_direct=zero_taste_direct,
            active_pos_ids=None,
            orig_seq_len=T_seq,
        )

    def forward_chunk(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
        *,
        include_cf: bool = True,
        zero_taste_direct: bool = False,
        pos_ids: torch.Tensor | None = None,
        return_prefix_end: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Encode single 15s chunks `(B, 240, T_frames)` -> preserved `#622b` heads + `(B, 8, d_aspect)`."""
        if int(return_prefix_end) > 0 and pos_ids is None:
            cut = int(return_prefix_end)
            prefix = self.chunk_encoder.forward_frozen_prefix(feats, start_idx=cut)
            out = self.forward_chunk_from_prefix(
                prefix,
                aux_stats,
                start_idx=cut,
                include_cf=include_cf,
                zero_taste_direct=zero_taste_direct,
            )
            out["_frozen_prefix"] = prefix.detach()
            return out

        out, stacked, last_hidden = self.chunk_encoder._forward_acoustic_trunk(
            feats,
            aux_stats,
            return_teacher=False,
            pos_ids=pos_ids,
        )
        if include_cf:
            stem_active_chunk = out["stem_active"].mean(dim=1)
            cf_emb, _ = self.chunk_encoder.cf_branch(
                stacked,
                last_hidden,
                stream_compact=out["stream_compact"],
                stem_active_chunk=stem_active_chunk,
                mulan_emb=out["mulan_emb"],
                clap2_emb=out["clap2_emb"],
                mert_emb=out["mert_emb"],
                stem_active=out["stem_active"],
                detach_trunk=False,
                return_svd=False,
            )
            out["cf_emb"] = cf_emb
        else:
            out["cf_emb"] = torch.zeros(
                (feats.shape[0], self.cfg.cf_dim),
                device=feats.device,
                dtype=out["mulan_emb"].dtype,
            )

        chunk_aspects = self.aspect_bank(
            stacked,
            out,
            zero_taste_direct=(bool(zero_taste_direct) or not bool(include_cf)),
        )
        out["chunk_aspects"] = chunk_aspects
        return out

    def _aggregate_chunk_outputs(
        self,
        chunk_out: dict[str, torch.Tensor],
        wm_eff: torch.Tensor,
        *,
        B: int,
        S: int,
        rel_pos: torch.Tensor | None = None,
        duration_sec: torch.Tensor | None = None,
        include_cf: bool = True,
        zero_taste_direct: bool = False,
        return_teacher_preds: bool = False,
    ) -> dict[str, torch.Tensor]:
        chunk_aspects = chunk_out["chunk_aspects"].reshape(B, S, self.cfg.n_aspects, self.cfg.d_aspect)
        chunk_dyn = chunk_out["dynamics_16"].reshape(B, S, self.cfg.dynamics_dim)

        agg = self.agg_net(
            chunk_aspects,
            chunk_dyn,
            wm_eff,
            rel_pos=rel_pos,
            duration_sec=duration_sec,
            zero_taste_direct=(bool(zero_taste_direct) or not bool(include_cf)),
        )

        # Masked-mean preserved #622b song-level heads (for #622b anchor & backward-compatible eval)
        w = agg["window_weights"].float()  # (B, S)

        def _pool_vec(t: torch.Tensor, *, norm: bool = True) -> torch.Tensor:
            t_rs = t.reshape(B, S, *t.shape[1:])
            w_exp = w.view(B, S, *([1] * (t_rs.ndim - 2)))
            p = (t_rs.float() * w_exp).sum(dim=1)
            if norm:
                p = _safe_l2_normalize(p, dim=-1)
            return p.to(dtype=t.dtype)

        out: dict[str, torch.Tensor] = {
            "aspects": agg["aspects"],
            "pre_l2_aspect_norms": agg["pre_l2_aspect_norms"],
            "arc_tokens": agg["arc_tokens"],
            "dynamics_16": agg["dynamics_16"],
            "window_weights": agg["window_weights"],
            "rel_pos": agg["rel_pos"],
            "chunk_aspects": chunk_aspects,
            "mulan_emb": _pool_vec(chunk_out["mulan_emb"], norm=True),
            "clap2_emb": _pool_vec(chunk_out["clap2_emb"], norm=True),
            "mert_emb": _pool_vec(chunk_out["mert_emb"], norm=True),
            "clap2_l_emb": _pool_vec(chunk_out["clap2_l_emb"], norm=True),
            "cf_emb": _pool_vec(chunk_out["cf_emb"], norm=True),
            "acoustic_mrl_emb": _pool_vec(chunk_out["acoustic_mrl_emb"], norm=True),
            "stream_compact": _pool_vec(chunk_out["stream_compact"], norm=True),
            "stem_active": _pool_vec(chunk_out["stem_active"], norm=False),
            "trajectory": _pool_vec(chunk_out["trajectory"], norm=False),
        }

        if return_teacher_preds:
            asp = agg["aspects"]  # (B, 8, d_aspect)
            out["pred_vocal_lyric"] = _safe_l2_normalize(
                self.teacher_vocal_lyric_proj(asp[:, VOCAL_LYRIC_ASPECT_INDEX]), dim=-1
            )
            out["pred_mulan_teacher"] = _safe_l2_normalize(
                self.teacher_mulan_proj(asp[:, 6]), dim=-1
            )
            stem_in = torch.cat([asp[:, 1], asp[:, VOCAL_LYRIC_ASPECT_INDEX]], dim=-1)
            out["pred_roformer_stems"] = _safe_l2_normalize(
                self.teacher_stem_proj(stem_in).reshape(
                    B, self.cfg.teacher_n_stems, self.cfg.teacher_stem_dim
                ),
                dim=-1,
            )
            desc_in = torch.cat([asp[:, 3], asp[:, 4]], dim=-1)
            out["pred_acoustic_desc"] = self.teacher_acoustic_desc_proj(desc_in)

        return out

    def forward_windows_from_prefix(
        self,
        frozen_prefix_outs: torch.Tensor,
        window_aux_stats: torch.Tensor,
        window_mask: torch.Tensor,
        *,
        start_idx: int,
        rel_pos: torch.Tensor | None = None,
        duration_sec: torch.Tensor | None = None,
        include_cf: bool = True,
        zero_taste_direct: bool = False,
        return_teacher_preds: bool = False,
        packed_sel_idx: torch.Tensor | None = None,
        packed_sel_valid: torch.Tensor | None = None,
        packed_wm_eff: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Finish multi-window song forward from a precomputed frozen prefix (zero stem/lower-layer recompute)."""
        B, S = int(window_mask.shape[0]), int(window_mask.shape[1])
        device = frozen_prefix_outs.device
        wm = window_mask.to(device=device, dtype=torch.bool)
        wa_mask = wm.view(B, S, *([1] * (window_aux_stats.ndim - 2)))
        wa_clean = torch.where(wa_mask, window_aux_stats, torch.zeros_like(window_aux_stats))
        N_flat = B * S
        flat_aux = wa_clean.reshape(N_flat, *window_aux_stats.shape[2:])

        if packed_sel_idx is not None and packed_sel_valid is not None and packed_wm_eff is not None:
            W_cap = int(packed_sel_idx.shape[0])
            p_aux_mask = packed_sel_valid.view(W_cap, *([1] * (flat_aux.ndim - 1)))
            p_aux = torch.where(p_aux_mask, flat_aux[packed_sel_idx], flat_aux.new_zeros((W_cap, *flat_aux.shape[1:])))
            packed_out = self.forward_chunk_from_prefix(
                frozen_prefix_outs,
                p_aux,
                start_idx=start_idx,
                include_cf=include_cf,
                zero_taste_direct=zero_taste_direct,
            )

            def _scatter_flat(t_packed: torch.Tensor) -> torch.Tensor:
                m_p = packed_sel_valid.view(W_cap, *([1] * (t_packed.ndim - 1)))
                t_clean = torch.where(m_p, t_packed, torch.zeros_like(t_packed))
                out_flat = t_packed.new_zeros((N_flat, *t_packed.shape[1:]))
                return out_flat.index_add(0, packed_sel_idx, t_clean)

            chunk_out = {k: _scatter_flat(v) for k, v in packed_out.items()}
            wm_eff = packed_wm_eff
        else:
            chunk_out = self.forward_chunk_from_prefix(
                frozen_prefix_outs,
                flat_aux,
                start_idx=start_idx,
                include_cf=include_cf,
                zero_taste_direct=zero_taste_direct,
            )
            wm_eff = wm

        return self._aggregate_chunk_outputs(
            chunk_out,
            wm_eff,
            B=B,
            S=S,
            rel_pos=rel_pos,
            duration_sec=duration_sec,
            include_cf=include_cf,
            zero_taste_direct=zero_taste_direct,
            return_teacher_preds=return_teacher_preds,
        )

    def forward_windows(
        self,
        window_feats: torch.Tensor,
        window_aux_stats: torch.Tensor,
        window_mask: torch.Tensor,
        *,
        rel_pos: torch.Tensor | None = None,
        duration_sec: torch.Tensor | None = None,
        include_cf: bool = True,
        zero_taste_direct: bool = False,
        return_teacher_preds: bool = False,
        packed_window_cap: int | None = None,
        return_prefix_end: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Static-shape multi-window song forward `(B, S, 240, T_frames)` -> song-level `EncoderV3` outputs.

        When `packed_window_cap` (`W_total < B * S`) is set (P0-8), statically packs active valid
        windows via `torch.topk` into a fixed `(W_total, ...)` buffer (ZERO `.nonzero()`, 100% static
        XLA shapes!) before running the `235M` chunk trunk, and scatters back to `(B, S, ...)` via
        `index_add` so padded/cropped-out zero slots consume ZERO trunk FLOPs!
        """
        if window_feats.ndim != 4:
            raise ValueError(
                f"window_feats must have shape (B, S, 240, T_frames), got {tuple(window_feats.shape)}"
            )
        B, S, C, Tf = window_feats.shape
        device = window_feats.device
        wm = window_mask.to(device=device, dtype=torch.bool)
        if tuple(wm.shape) != (B, S):
            raise ValueError(f"window_mask shape {tuple(wm.shape)} != {(B, S)}")

        # Mask out padded window inputs BEFORE stem/trunk so NaNs in padded windows never taint grads
        wf_clean = torch.where(wm[:, :, None, None], window_feats, torch.zeros_like(window_feats))
        wa_mask = wm.view(B, S, *([1] * (window_aux_stats.ndim - 2)))
        wa_clean = torch.where(wa_mask, window_aux_stats, torch.zeros_like(window_aux_stats))

        N_flat = B * S
        flat_feats = wf_clean.reshape(N_flat, C, Tf)
        flat_aux = wa_clean.reshape(N_flat, *window_aux_stats.shape[2:])

        use_packed = (packed_window_cap is not None) and (0 < int(packed_window_cap) < N_flat)
        prefix_meta: dict[str, torch.Tensor] = {}
        if use_packed:
            W_cap = int(packed_window_cap)  # type: ignore[arg-type]
            if W_cap < B:
                raise ValueError(
                    f"packed_window_cap={W_cap} must be >= batch size B={B} so every valid track keeps >= 1 window"
                )
            flat_wm = wm.reshape(N_flat)
            pos_f = torch.arange(N_flat, device=device, dtype=torch.float32)
            # Round-robin per-track priority: every valid track's 1st valid window (rank 0) strictly
            # outranks ALL tracks' 2nd+ windows (rank >= 1), so whenever W_cap >= B zero valid tail
            # tracks are ever silently dropped to all-zero embeddings!
            win_rank_in_track = (wm.long().cumsum(dim=1) - 1).clamp_min(0).reshape(N_flat).float()
            tie_break = (pos_f / float(max(N_flat + 1, 1))) * 0.5
            valid_prio = 100.0 - win_rank_in_track - tie_break
            invalid_prio = -1.0 - tie_break
            priority = torch.where(flat_wm, valid_prio, invalid_prio)
            sel_idx = torch.topk(priority, k=W_cap, dim=0, largest=True, sorted=True).indices  # (W_cap,)
            sel_valid = flat_wm[sel_idx]  # (W_cap,) bool

            p_feats = torch.where(sel_valid[:, None, None], flat_feats[sel_idx], flat_feats.new_zeros((W_cap, C, Tf)))
            p_aux_mask = sel_valid.view(W_cap, *([1] * (flat_aux.ndim - 1)))
            p_aux = torch.where(p_aux_mask, flat_aux[sel_idx], flat_aux.new_zeros((W_cap, *flat_aux.shape[1:])))

            packed_out = self.forward_chunk(
                p_feats,
                p_aux,
                include_cf=include_cf,
                zero_taste_direct=zero_taste_direct,
                return_prefix_end=return_prefix_end,
            )
            prefix_t = packed_out.pop("_frozen_prefix", None)

            def _scatter_flat(t_packed: torch.Tensor) -> torch.Tensor:
                m_p = sel_valid.view(W_cap, *([1] * (t_packed.ndim - 1)))
                t_clean = torch.where(m_p, t_packed, torch.zeros_like(t_packed))
                out_flat = t_packed.new_zeros((N_flat, *t_packed.shape[1:]))
                return out_flat.index_add(0, sel_idx, t_clean)

            chunk_out = {k: _scatter_flat(v) for k, v in packed_out.items()}
            wm_eff_flat = torch.zeros((N_flat,), device=device, dtype=torch.bool)
            wm_eff_flat = wm_eff_flat.scatter(0, sel_idx, sel_valid)
            wm_eff = wm_eff_flat.reshape(B, S)
            if prefix_t is not None:
                prefix_meta = {
                    "_frozen_prefix": prefix_t,
                    "_packed_sel_idx": sel_idx,
                    "_packed_sel_valid": sel_valid,
                    "_packed_wm_eff": wm_eff,
                }
        else:
            chunk_out = self.forward_chunk(
                flat_feats,
                flat_aux,
                include_cf=include_cf,
                zero_taste_direct=zero_taste_direct,
                return_prefix_end=return_prefix_end,
            )
            prefix_t = chunk_out.pop("_frozen_prefix", None)
            wm_eff = wm
            if prefix_t is not None:
                prefix_meta = {"_frozen_prefix": prefix_t}

        out = self._aggregate_chunk_outputs(
            chunk_out,
            wm_eff,
            B=B,
            S=S,
            rel_pos=rel_pos,
            duration_sec=duration_sec,
            include_cf=include_cf,
            zero_taste_direct=zero_taste_direct,
            return_teacher_preds=return_teacher_preds,
        )
        if prefix_meta:
            out.update(prefix_meta)
        return out

    def forward(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
        window_mask: torch.Tensor | None = None,
        *,
        rel_pos: torch.Tensor | None = None,
        duration_sec: torch.Tensor | None = None,
        include_cf: bool = True,
        zero_taste_direct: bool = False,
        return_teacher_preds: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Unified forward accepting either 3D single chunks `(B, 240, T)` or 4D multi-windows `(B, S, 240, T)`."""
        if feats.ndim == 3:
            wm = torch.ones((feats.shape[0], 1), device=feats.device, dtype=torch.bool)
            return self.forward_windows(
                feats.unsqueeze(1),
                aux_stats.unsqueeze(1),
                wm,
                rel_pos=rel_pos,
                duration_sec=duration_sec,
                include_cf=include_cf,
                zero_taste_direct=zero_taste_direct,
                return_teacher_preds=return_teacher_preds,
            )
        if window_mask is None:
            window_mask = torch.ones((feats.shape[0], feats.shape[1]), device=feats.device, dtype=torch.bool)
        return self.forward_windows(
            feats,
            aux_stats,
            window_mask,
            rel_pos=rel_pos,
            duration_sec=duration_sec,
            include_cf=include_cf,
            zero_taste_direct=zero_taste_direct,
            return_teacher_preds=return_teacher_preds,
        )
