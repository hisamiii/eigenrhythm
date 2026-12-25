"""EigenRhythm V4 `DualRes32kStereoStem` (Exp 4c acoustic front-end upgrade).

Attacks three verified acoustic bottlenecks of the legacy `24 kHz` mono `n_fft=2048` front-end:
  1. `12.2 kHz` Nyquist brickwall -> upgraded to `32 kHz` (`16 kHz` Nyquist, matching `CLAP2-L`
     and capturing `12-16 kHz` cymbal/hi-hat/air detail without `16-20 kHz` MP3 codec cliff).
  2. `C1-C3` bass frequency smearing (`cos = 0.879` at `24k/2048`, `0.929` at `32k/2048`) vs
     drum transient smearing (`85-128 ms`) -> dual-resolution STFT (`n_fft=512` `16 ms` transient
     pass + `n_fft=4096` `7.81 Hz` harmonic/bass pass -> `C1-C3` adj-semitone `cos <= 0.75`).
  3. `P7-03` / `V12-02` mono-vs-stereo LayerNorm/RMSNorm distribution shift -> strict Mid/Side
     orthonormal decomposition `M = (L + R) / sqrt(2)`, `S = (L - R) / sqrt(2)` with **independent
     per-block LayerNorm**, **Mid-only loudness normalization**, **silence-gating**, **smooth mono
     zero-gating on all Side blocks**, and **decoupled Mid/Side patch projections** so mono inputs
     (`S = 0`) NEVER shift Mid branch activations (`max_abs_diff == 0.0 < 1e-6`).

All tensor operations are branchless static-shape for XLA/TPU compilation when given fixed `(B, 2, T)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.device import is_tpu_or_xla_device
from eigenrhythm.encoder_v1.frontend import (
    build_cqt_logfreq_filterbank,
    build_mel_filterbank,
    ensure_stereo,
)
from eigenrhythm.encoder_v1.model import RMSNorm
from eigenrhythm.v4.rms_norm import (
    DEFAULT_LIMITER_CEILING,
    DEFAULT_LIMITER_KNEE,
    DEFAULT_RMS_TARGET_DBFS,
    DEFAULT_SILENCE_RMS_FLOOR,
    dbfs_to_linear,
    soft_limit_tanh_torch,
)

DEFAULT_SAMPLE_RATE_32K: int = 32_000
DEFAULT_HOP_LENGTH_32K: int = 333  # ~96.1 Hz -> 15s (480,000 samples) -> 1,441 frames
DEFAULT_N_FFT_SHORT: int = 512     # 16.0 ms transient window at 32 kHz (df = 62.5 Hz)
DEFAULT_N_FFT_LONG: int = 4096     # 128.0 ms harmonic/bass window at 32 kHz (df = 7.8125 Hz)
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)

# 5 contiguous frequency bands covering 20 Hz .. 16 kHz (explicit 12-16 kHz air band)
ENERGY_BAND_DEFS_32K: tuple[tuple[float, float], ...] = (
    (20.0, 120.0),      # sub
    (120.0, 350.0),     # bass
    (350.0, 4000.0),    # mid / vocal body
    (4000.0, 12000.0),  # presence / highs
    (12000.0, 16000.0), # air / sizzle (lost in legacy 24 kHz!)
)

# 3 broad spatial bands for ILD and stereo decorrelation (1 - ICC_cos)
SPATIAL_BAND_DEFS_32K: tuple[tuple[float, float], ...] = (
    (20.0, 350.0),
    (350.0, 4000.0),
    (4000.0, 16000.0),
)


def compute_cqt_adjacent_semitone_cosines(
    sr: int = DEFAULT_SAMPLE_RATE_32K,
    n_fft: int = DEFAULT_N_FFT_LONG,
    *,
    n_bins: int = 84,
    bins_per_octave: int = 12,
    f_min: float = 32.70319566,
    max_pair_count: int = 24,
) -> dict[str, float]:
    """Compute exact adjacent-semitone cosine overlap statistics of the CQT filterbank.

    By default `max_pair_count=24` covers the `C1..C3` bass range (pairs `(C1, C#1)` .. `(B2, C3)`).
    """
    fb = build_cqt_logfreq_filterbank(
        int(sr), int(n_fft), n_bins=int(n_bins), bins_per_octave=int(bins_per_octave), f_min=float(f_min)
    ).double()
    norms = torch.linalg.norm(fb, dim=0, keepdim=True).clamp_min(1e-12)
    unit = fb / norms
    adj_cos = (unit[:, :-1] * unit[:, 1:]).sum(dim=0)  # (n_bins - 1,)
    bass_pairs = adj_cos[: int(max_pair_count)]
    return {
        "sr": float(sr),
        "n_fft": float(n_fft),
        "df_hz": float(sr) / float(n_fft),
        "window_ms": 1000.0 * float(n_fft) / float(sr),
        "c1_c3_mean_adj_cos": float(bass_pairs.mean().item()),
        "c1_c3_max_adj_cos": float(bass_pairs.max().item()),
        "all_mean_adj_cos": float(adj_cos.mean().item()),
        "n_pairs_gt_070": float((adj_cos > 0.70).sum().item()),
        "n_pairs_gt_085": float((adj_cos > 0.85).sum().item()),
    }


def _build_band_matrix(sr: int, n_fft: int, band_defs: tuple[tuple[float, float], ...]) -> torch.Tensor:
    """Build normalized `(n_fft // 2 + 1, len(band_defs))` contiguous frequency band averaging matrix."""
    n_bins = n_fft // 2 + 1
    nyq = sr / 2.0
    freqs = torch.linspace(0.0, nyq, n_bins, dtype=torch.float32)
    mat = torch.zeros((n_bins, len(band_defs)), dtype=torch.float32)
    for idx, (lo, hi) in enumerate(band_defs):
        if idx < len(band_defs) - 1:
            mask = (freqs >= float(lo)) & (freqs < float(hi))
        else:
            mask = (freqs >= float(lo)) & (freqs <= float(min(hi, nyq)))
        w = mask.float()
        mat[:, idx] = w / w.sum().clamp_min(1.0)
    return mat


@dataclass(frozen=True)
class DualResStemConfig:
    """Configuration for `DualRes32kStereoStem` (default MXU-128 aligned: `C_mid=224, C_side=96, C=320`)."""

    sample_rate: int = DEFAULT_SAMPLE_RATE_32K
    hop_length: int = DEFAULT_HOP_LENGTH_32K
    n_fft_short: int = DEFAULT_N_FFT_SHORT
    n_fft_long: int = DEFAULT_N_FFT_LONG

    # Mid branch blocks (224 channels -> 224 * 8 = 1792 = 14 * 128 MXU-128 exact)
    n_mels_mid_short: int = 64
    n_mels_mid_long: int = 64
    n_cqt_bins: int = 84
    n_mid_energy: int = 12

    # Side branch blocks (96 channels -> 96 * 8 = 768 = 6 * 128 MXU-128 exact)
    n_mels_side_short: int = 32
    n_mels_side_long: int = 48
    n_side_spatial: int = 16

    # Mid-only loudness normalization (`-16 dBFS` tanh-soft-limited)
    normalize_loudness: bool = True
    target_dbfs: float = DEFAULT_RMS_TARGET_DBFS
    limiter_knee: float = DEFAULT_LIMITER_KNEE
    limiter_ceiling: float = DEFAULT_LIMITER_CEILING
    silence_rms_floor: float = DEFAULT_SILENCE_RMS_FLOOR

    # Optional decoupled Mid/Side MXU-128 patch projection to transformer tokens
    d_model: int | None = 512
    temporal_stride: int = 6
    patch_frames: int = 8
    side_gate_knee: float = 0.01

    def __post_init__(self) -> None:
        if self.sample_rate <= 0 or self.hop_length <= 0:
            raise ValueError("sample_rate and hop_length must be > 0")
        if self.n_fft_short < self.hop_length or self.n_fft_long < self.n_fft_short:
            raise ValueError(
                f"Require hop_length ({self.hop_length}) <= n_fft_short ({self.n_fft_short}) <= n_fft_long ({self.n_fft_long})"
            )
        if self.n_mid_energy != 12:
            raise ValueError(f"n_mid_energy is fixed at 12, got {self.n_mid_energy}")
        if self.n_side_spatial != 16:
            raise ValueError(f"n_side_spatial is fixed at 16, got {self.n_side_spatial}")
        if self.patch_frames < self.temporal_stride or (self.patch_frames - self.temporal_stride) % 2 != 0:
            raise ValueError(
                f"patch_frames ({self.patch_frames}) must be >= temporal_stride ({self.temporal_stride}) with even context"
            )

    @property
    def mid_channels(self) -> int:
        return self.n_mels_mid_short + self.n_mels_mid_long + self.n_cqt_bins + self.n_mid_energy

    @property
    def side_channels(self) -> int:
        return self.n_mels_side_short + self.n_mels_side_long + self.n_side_spatial

    @property
    def total_channels(self) -> int:
        return self.mid_channels + self.side_channels


class DualRes32kStereoStem(nn.Module):
    """32 kHz stereo dual-resolution STFT (`n_fft=512` + `4096`) stem with `P7-03` independent per-block LN.

    Guarantees:
      1. Orthonormal Mid/Side transform: `M = (L + R) / sqrt(2)`, `S = (L - R) / sqrt(2)`.
      2. Exact mono-input invariance (`max_abs_diff < 1e-6`, typically `0.0` in fp32) on the entire
         Mid branch (`mid_short_mel`, `mid_long_mel`, `cqt_long`, `mid_energy`, `mid_feats`, and
         `mid_tokens`) when comparing stereo `(M, S)` vs mono `(M, 0)`.
      3. Zero NaN/Inf forward and backward on digital silence (`audio == 0`), exact mono (`L == R`),
         and high-crest-factor transients.
      4. Static-shape XLA/TPU compatibility (zero data-dependent Python branches or `.item()` syncs on XLA).
    """

    def __init__(
        self,
        config: DualResStemConfig | None = None,
        *,
        d_model: int | None = None,
        normalize_loudness: bool | None = None,
    ) -> None:
        super().__init__()
        cfg = config if config is not None else DualResStemConfig()
        if d_model is not None or normalize_loudness is not None:
            cfg = DualResStemConfig(
                sample_rate=cfg.sample_rate,
                hop_length=cfg.hop_length,
                n_fft_short=cfg.n_fft_short,
                n_fft_long=cfg.n_fft_long,
                n_mels_mid_short=cfg.n_mels_mid_short,
                n_mels_mid_long=cfg.n_mels_mid_long,
                n_cqt_bins=cfg.n_cqt_bins,
                n_mid_energy=cfg.n_mid_energy,
                n_mels_side_short=cfg.n_mels_side_short,
                n_mels_side_long=cfg.n_mels_side_long,
                n_side_spatial=cfg.n_side_spatial,
                normalize_loudness=cfg.normalize_loudness if normalize_loudness is None else bool(normalize_loudness),
                target_dbfs=cfg.target_dbfs,
                limiter_knee=cfg.limiter_knee,
                limiter_ceiling=cfg.limiter_ceiling,
                silence_rms_floor=cfg.silence_rms_floor,
                d_model=cfg.d_model if d_model is None else int(d_model),
                temporal_stride=cfg.temporal_stride,
                patch_frames=cfg.patch_frames,
                side_gate_knee=cfg.side_gate_knee,
            )
        self.config = cfg
        self.sample_rate = cfg.sample_rate
        self.hop_length = cfg.hop_length
        self.n_fft_short = cfg.n_fft_short
        self.n_fft_long = cfg.n_fft_long
        self.mid_channels = cfg.mid_channels
        self.side_channels = cfg.side_channels
        self.out_channels = cfg.total_channels
        self.target_rms = dbfs_to_linear(cfg.target_dbfs)

        # Windows
        self.register_buffer("window_short", torch.hann_window(cfg.n_fft_short), persistent=False)
        self.register_buffer("window_long", torch.hann_window(cfg.n_fft_long), persistent=False)

        # Short-STFT filterbanks (n_fft=512, 16 ms transient resolution, full 16 kHz Nyquist)
        mel_mid_short = build_mel_filterbank(cfg.sample_rate, cfg.n_fft_short, cfg.n_mels_mid_short, f_min=20.0)
        mel_side_short = build_mel_filterbank(cfg.sample_rate, cfg.n_fft_short, cfg.n_mels_side_short, f_min=40.0)
        self.register_buffer("mel_mid_short_fb", mel_mid_short, persistent=False)
        self.register_buffer("mel_side_short_fb", mel_side_short, persistent=False)

        # Long-STFT filterbanks (n_fft=4096, 7.81 Hz harmonic/bass resolution, fused Mid/Side GEMMs)
        mel_mid_long = build_mel_filterbank(cfg.sample_rate, cfg.n_fft_long, cfg.n_mels_mid_long, f_min=20.0)
        cqt_long = build_cqt_logfreq_filterbank(cfg.sample_rate, cfg.n_fft_long, cfg.n_cqt_bins)
        band_5_long = _build_band_matrix(cfg.sample_rate, cfg.n_fft_long, ENERGY_BAND_DEFS_32K)
        spatial_3_long = _build_band_matrix(cfg.sample_rate, cfg.n_fft_long, SPATIAL_BAND_DEFS_32K)
        # Fused Mid GEMM: mel_mid_long (64) + cqt_long (84) + band_5 (5) + spatial_3 (3) = 156
        mid_long_proj = torch.cat([mel_mid_long, cqt_long, band_5_long, spatial_3_long], dim=1)
        mel_side_long = build_mel_filterbank(cfg.sample_rate, cfg.n_fft_long, cfg.n_mels_side_long, f_min=40.0)
        # Fused Side GEMM: mel_side_long (48) + band_5 (5) + spatial_3 (3) = 56
        side_long_proj = torch.cat([mel_side_long, band_5_long, spatial_3_long], dim=1)

        self.register_buffer("mid_long_proj_fb", mid_long_proj, persistent=False)
        self.register_buffer("side_long_proj_fb", side_long_proj, persistent=False)
        self.register_buffer("spatial_3_long_fb", spatial_3_long, persistent=False)

        # Independent per-block LayerNorms (P7-03 fix: Side blocks can NEVER shift Mid blocks!)
        self.mid_short_ln = nn.LayerNorm(cfg.n_mels_mid_short, eps=1e-5)
        self.mid_long_ln = nn.LayerNorm(cfg.n_mels_mid_long, eps=1e-5)
        self.cqt_long_ln = nn.LayerNorm(cfg.n_cqt_bins, eps=1e-5)
        self.mid_energy_ln = nn.LayerNorm(cfg.n_mid_energy, eps=1e-5)

        self.side_short_ln = nn.LayerNorm(cfg.n_mels_side_short, eps=1e-5)
        self.side_long_ln = nn.LayerNorm(cfg.n_mels_side_long, eps=1e-5)
        self.side_spatial_ln = nn.LayerNorm(cfg.n_side_spatial, eps=1e-5)

        # Optional decoupled MXU-128 patch projection to `(B, T_out, d_model)`
        self.d_model = cfg.d_model
        if cfg.d_model is not None:
            mid_patch_dim = self.mid_channels * cfg.patch_frames
            side_patch_dim = self.side_channels * cfg.patch_frames
            self.mid_patch_norm = RMSNorm(mid_patch_dim)
            self.mid_patch_proj = nn.Linear(mid_patch_dim, cfg.d_model)
            # Side patch projection has bias=False + floored-RMS norm (V12-02) so S=0 -> exact 0.0 side_tokens!
            self.side_patch_rms_weight = nn.Parameter(torch.ones(side_patch_dim))
            self.side_patch_proj = nn.Linear(side_patch_dim, cfg.d_model, bias=False)
            self.out_norm = RMSNorm(cfg.d_model)
        else:
            self.mid_patch_norm = None
            self.mid_patch_proj = None
            self.side_patch_rms_weight = None
            self.side_patch_proj = None
            self.out_norm = None

    def _batched_ms_stft(
        self,
        mid: torch.Tensor,
        side: torch.Tensor,
        *,
        n_fft: int,
        window: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute center-aligned batched `[Mid, Side]` STFT complex `(B, Frames, F, 2)` and power `(B, Frames, F)`."""
        B = mid.shape[0]
        ms = torch.cat([mid, side], dim=0)  # (2*B, T)
        pad_total = n_fft - self.hop_length
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l
        ms_pad = F.pad(ms, (pad_l, pad_r), mode="constant", value=0.0)
        spec_c = torch.stft(
            ms_pad,
            n_fft=n_fft,
            hop_length=self.hop_length,
            win_length=n_fft,
            window=window,
            center=False,
            return_complex=True,
        )
        spec_ri = torch.view_as_real(spec_c).transpose(1, 2)  # (2*B, Frames, F, 2)
        pwr = spec_ri[..., 0].pow(2) + spec_ri[..., 1].pow(2)  # (2*B, Frames, F)
        return spec_ri[:B], spec_ri[B:], pwr[:B], pwr[B:]

    def _patchify_branch(self, x_btf: torch.Tensor) -> torch.Tensor:
        """Convert `(B, T, C)` -> overlapping `(B, T_out, patch_frames * C)` with static padding."""
        B, T, C = x_btf.shape
        stride = self.config.temporal_stride
        pf = self.config.patch_frames
        ctx = (pf - stride) // 2

        rem = T % stride
        if rem != 0:
            pad_n = stride - rem
            x_btf = torch.cat([x_btf, x_btf[:, -1:, :].expand(B, pad_n, C)], dim=1)
            T = T + pad_n
        T_out = T // stride

        if ctx == 0:
            return x_btf.reshape(B, T_out, stride * C)

        # Pad temporal edges with exact zeros so Side=0 stays 0.0 on boundaries too
        z = torch.zeros((B, ctx, C), device=x_btf.device, dtype=x_btf.dtype)
        xp = torch.cat([z, x_btf, z], dim=1)  # (B, T + 2*ctx, C)
        # Gather sliding patches via unfold (static-shape & ONNX/XLA friendly)
        patches = xp.unfold(dimension=1, size=pf, step=stride)  # (B, T_out, C, pf)
        return patches.permute(0, 1, 3, 2).reshape(B, T_out, pf * C)

    def extract_features(
        self,
        audio: torch.Tensor,
        *,
        check_finite: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Extract dual-resolution Mid/Side features with independent per-block LayerNorm.

        Args:
            audio: `(B, 2, T)` stereo or `(B, T)` / `(B, 1, T)` mono float audio at 32 kHz.
            check_finite: If True (automatically skipped on XLA/TPU), fail closed on NaN/Inf inputs.

        Returns:
            Dictionary with:
              - `features`: `(B, C_total, Frames)` full concatenated feature map (`[mid_feats, side_feats]`)
              - `mid_feats`: `(B, C_mid, Frames)` Mid-only features (100% invariant to `S`)
              - `side_feats`: `(B, C_side, Frames)` Side/spatial features (exact `0.0` when `S=0`)
              - `aux_stats`: `(B, Frames, 4)` `[raw_log_rms, crest_norm, flux_short, stereo_width]`
              - Per-block tensors: `mid_short_mel`, `mid_long_mel`, `cqt_long`, `mid_energy`,
                `side_short_mel`, `side_long_mel`, `side_spatial` (all `(B, Frames, C_block)`)
              - Raw spectral preservation diagnostics: `mid_band_energy_5`, `side_band_energy_5`
        """
        st = ensure_stereo(audio)  # (B, 2, T) float32
        if st.shape[-1] < self.hop_length:
            raise ValueError(
                f"FAIL-CLOSED: audio length T={st.shape[-1]} < hop_length={self.hop_length}"
            )

        run_finite_check = bool(check_finite) and not is_tpu_or_xla_device(st.device)
        if run_finite_check and not bool(torch.isfinite(st).all().item()):
            raise RuntimeError("FAIL-CLOSED: non-finite samples passed to DualRes32kStereoStem")

        raw_left = st[:, 0, :]
        raw_right = st[:, 1, :]
        # Exact orthonormal Mid/Side transform: M = (L + R) / sqrt(2), S = (L - R) / sqrt(2)
        raw_mid = (raw_left + raw_right) * _INV_SQRT2
        raw_side = (raw_left - raw_right) * _INV_SQRT2

        # Mid-only single-pass `-16 dBFS` RMS normalization + smooth tanh soft-limiting.
        # Gain depends strictly on `raw_mid` so adding/removing Side NEVER shifts Mid!
        if self.config.normalize_loudness:
            mid_mean_sq = raw_mid.pow(2).mean(dim=-1, keepdim=True)  # (B, 1)
            mid_rms = torch.sqrt(mid_mean_sq.clamp_min(1e-24))
            sf = self.config.silence_rms_floor
            is_active = mid_mean_sq >= (sf * sf)
            safe_rms = torch.where(is_active, mid_rms, torch.ones_like(mid_rms))
            norm_gain = torch.where(is_active, self.target_rms / safe_rms, torch.zeros_like(mid_rms))
            mid = soft_limit_tanh_torch(
                raw_mid * norm_gain,
                knee=self.config.limiter_knee,
                ceiling=self.config.limiter_ceiling,
            )
            side = soft_limit_tanh_torch(
                raw_side * norm_gain,
                knee=self.config.limiter_knee,
                ceiling=self.config.limiter_ceiling,
            )
        else:
            mid = raw_mid
            side = raw_side

        left = (mid + side) * _INV_SQRT2
        right = (mid - side) * _INV_SQRT2

        # Dual-resolution batched STFTs (exact center-aligned frame count for 512 and 4096)
        _m_s_ri, _s_s_ri, mid_short_pwr, side_short_pwr = self._batched_ms_stft(
            mid, side, n_fft=self.n_fft_short, window=self.window_short
        )
        mid_long_ri, side_long_ri, mid_long_pwr, side_long_pwr = self._batched_ms_stft(
            mid, side, n_fft=self.n_fft_long, window=self.window_long
        )
        n_frames = mid_long_pwr.shape[1]

        # ---- MID BRANCH (100% isolated from Side) ----
        mid_short_mel_raw = torch.log(torch.matmul(mid_short_pwr, self.mel_mid_short_fb) + 1e-6)
        mid_long_all = torch.matmul(mid_long_pwr, self.mid_long_proj_fb)
        i_ml = self.config.n_mels_mid_long
        i_cqt = i_ml + self.config.n_cqt_bins
        i_b5 = i_cqt + len(ENERGY_BAND_DEFS_32K)
        mid_long_mel_raw = torch.log(mid_long_all[:, :, :i_ml] + 1e-6)
        cqt_long_raw = torch.log(mid_long_all[:, :, i_ml:i_cqt] + 1e-6)
        mid_band_5 = mid_long_all[:, :, i_cqt:i_b5]    # (B, Frames, 5) covering 20Hz..16kHz
        mid_band3 = mid_long_all[:, :, i_b5:]          # (B, Frames, 3) for fused spatial cues

        eps = 1e-7
        hop = self.hop_length
        t_use = n_frames * hop
        mid_trim = mid[:, :t_use]
        raw_mid_trim = raw_mid[:, :t_use]

        mid_sq_avg = F.avg_pool1d(mid_trim.pow(2).unsqueeze(1), kernel_size=hop, stride=hop).squeeze(1)
        rms_short = torch.sqrt(mid_sq_avg + eps)
        peak_short = F.max_pool1d(mid_trim.abs().unsqueeze(1), kernel_size=hop, stride=hop).squeeze(1)
        rms_1d = rms_short.unsqueeze(1)
        rms_mid_scale = F.avg_pool1d(rms_1d, kernel_size=11, stride=1, padding=5).squeeze(1)
        rms_long_scale = F.avg_pool1d(rms_1d, kernel_size=49, stride=1, padding=24).squeeze(1)

        log_rms_short = torch.log(rms_short + 1e-5) / 10.0
        log_rms_mid = torch.log(rms_mid_scale + 1e-5) / 10.0
        log_rms_long = torch.log(rms_long_scale + 1e-5) / 10.0
        crest_db = 20.0 * torch.log10((peak_short + eps) / (rms_short + eps))
        crest_norm = torch.clamp(crest_db, 0.0, 36.0) / 36.0
        rms_jump = torch.clamp(log_rms_short - log_rms_long, -1.0, 1.0)
        mid_band_log = torch.log(mid_band_5 + 1e-6) / 10.0

        flux_short_body = F.relu(mid_short_mel_raw[:, 1:, :] - mid_short_mel_raw[:, :-1, :]).mean(dim=-1)
        flux_short = F.pad(flux_short_body, (1, 0), mode="constant", value=0.0)
        flux_long_body = F.relu(mid_long_mel_raw[:, 1:, :] - mid_long_mel_raw[:, :-1, :]).mean(dim=-1)
        flux_long = F.pad(flux_long_body, (1, 0), mode="constant", value=0.0)

        mid_energy_raw = torch.cat(
            [
                log_rms_short.unsqueeze(-1),  # 0
                log_rms_mid.unsqueeze(-1),    # 1
                log_rms_long.unsqueeze(-1),   # 2
                crest_norm.unsqueeze(-1),     # 3
                rms_jump.unsqueeze(-1),       # 4
                mid_band_log,                 # 5..9 (sub, bass, mid, high, air 12-16kHz)
                flux_short.unsqueeze(-1),     # 10 (16 ms transient flux)
                flux_long.unsqueeze(-1),      # 11
            ],
            dim=-1,
        )  # (B, Frames, 12)

        # Raw un-normalized frame RMS for true mix_db preservation + silence gate (Mid-only, detached)
        raw_sq_avg = F.avg_pool1d(raw_mid_trim.pow(2).unsqueeze(1), kernel_size=hop, stride=hop).squeeze(1)
        raw_rms_f = torch.sqrt(raw_sq_avg + eps)
        raw_log_rms = torch.log(raw_rms_f + 1e-5) / 10.0
        sil_floor = max(self.config.silence_rms_floor, 1e-6)
        sil_gate = (raw_sq_avg.detach() > (sil_floor * sil_floor)).to(dtype=mid_energy_raw.dtype).unsqueeze(-1)

        # Independent per-block LayerNorm on Mid blocks (P7-03: zero Side coupling!)
        mid_short_mel = self.mid_short_ln(mid_short_mel_raw) * sil_gate
        mid_long_mel = self.mid_long_ln(mid_long_mel_raw) * sil_gate
        cqt_long = self.cqt_long_ln(cqt_long_raw) * sil_gate
        mid_energy = self.mid_energy_ln(mid_energy_raw) * sil_gate

        # ---- SIDE & SPATIAL BRANCH (strictly gated to 0.0 when S == 0) ----
        side_short_mel_raw = torch.log(torch.matmul(side_short_pwr, self.mel_side_short_fb) + 1e-6)
        side_long_all = torch.matmul(side_long_pwr, self.side_long_proj_fb)
        i_sl = self.config.n_mels_side_long
        i_sb5 = i_sl + len(ENERGY_BAND_DEFS_32K)
        side_long_mel_raw = torch.log(side_long_all[:, :, :i_sl] + 1e-6)
        side_band_5 = side_long_all[:, :, i_sl:i_sb5]  # (B, Frames, 5)
        side_band3 = side_long_all[:, :, i_sb5:]       # (B, Frames, 3)

        mid_short_e = mid_short_pwr.mean(dim=-1)
        side_short_e = side_short_pwr.mean(dim=-1)
        sw_short = side_short_e / (mid_short_e + side_short_e + eps)

        mid_long_e = mid_long_pwr.mean(dim=-1)
        side_long_e = side_long_pwr.mean(dim=-1)
        sw_long = side_long_e / (mid_long_e + side_long_e + eps)

        l_rms = torch.sqrt(F.avg_pool1d(left[:, :t_use].pow(2).unsqueeze(1), kernel_size=hop, stride=hop).squeeze(1) + eps)
        r_rms = torch.sqrt(F.avg_pool1d(right[:, :t_use].pow(2).unsqueeze(1), kernel_size=hop, stride=hop).squeeze(1) + eps)
        lr_balance = (l_rms - r_rms) / (l_rms + r_rms + eps)

        side_flux_short = F.pad(
            F.relu(side_short_mel_raw[:, 1:, :] - side_short_mel_raw[:, :-1, :]).mean(dim=-1),
            (1, 0),
            mode="constant",
            value=0.0,
        )
        side_flux_long = F.pad(
            F.relu(side_long_mel_raw[:, 1:, :] - side_long_mel_raw[:, :-1, :]).mean(dim=-1),
            (1, 0),
            mode="constant",
            value=0.0,
        )
        band_side_share = side_band_5 / (mid_band_5 + side_band_5 + eps)  # (B, Frames, 5)

        # Derive exact L/R 3-band power & cross-spectrum algebraically from fused (M, S) band sums (0 extra FFTs!)
        re_ms = mid_long_ri[..., 0] * side_long_ri[..., 0] + mid_long_ri[..., 1] * side_long_ri[..., 1]
        re_ms_band3 = torch.matmul(re_ms, self.spatial_3_long_fb)
        l_band3 = (0.5 * (mid_band3 + side_band3 + 2.0 * re_ms_band3)).clamp_min(0.0)
        r_band3 = (0.5 * (mid_band3 + side_band3 - 2.0 * re_ms_band3)).clamp_min(0.0)
        re_lr_band3 = 0.5 * (mid_band3 - side_band3)
        ild_3 = torch.clamp(torch.log(l_band3 + 1e-6) - torch.log(r_band3 + 1e-6), -4.0, 4.0) / 4.0
        icc_cos_3 = torch.clamp(
            re_lr_band3 / torch.sqrt((l_band3 * r_band3).clamp_min(0.0) + 1e-12),
            -1.0,
            1.0,
        )
        decorr_3 = 0.5 * (1.0 - icc_cos_3)  # 0.0 on mono, >0 on stereo decorrelation

        side_spatial_raw = torch.cat(
            [
                sw_short.unsqueeze(-1),        # 0
                sw_long.unsqueeze(-1),         # 1
                lr_balance.unsqueeze(-1),      # 2
                side_flux_short.unsqueeze(-1), # 3
                side_flux_long.unsqueeze(-1),  # 4
                band_side_share,               # 5..9 (includes 12-16 kHz air side share!)
                ild_3,                         # 10..12
                decorr_3,                      # 13..15
            ],
            dim=-1,
        )  # (B, Frames, 16)

        # Smooth zero-gate when Side == 0 (exact 0.0 on mono L == R and on digital silence)
        sw_max = torch.maximum(sw_short, sw_long).unsqueeze(-1)
        side_gate = torch.clamp(sw_max / float(self.config.side_gate_knee), 0.0, 1.0) * sil_gate

        side_short_mel = self.side_short_ln(side_short_mel_raw) * side_gate
        side_long_mel = self.side_long_ln(side_long_mel_raw) * side_gate
        side_spatial = self.side_spatial_ln(side_spatial_raw) * side_gate

        mid_cat = torch.cat([mid_short_mel, mid_long_mel, cqt_long, mid_energy], dim=-1)    # (B, Frames, 224)
        side_cat = torch.cat([side_short_mel, side_long_mel, side_spatial], dim=-1)         # (B, Frames, 96)
        full_cat = torch.cat([mid_cat, side_cat], dim=-1)                                   # (B, Frames, 320)

        aux_stats = torch.stack([raw_log_rms, crest_norm, flux_short, sw_long], dim=-1)     # (B, Frames, 4)

        out = {
            "features": full_cat.transpose(1, 2).contiguous(),
            "mid_feats": mid_cat.transpose(1, 2).contiguous(),
            "side_feats": side_cat.transpose(1, 2).contiguous(),
            "aux_stats": aux_stats,
            "mid_short_mel": mid_short_mel,
            "mid_long_mel": mid_long_mel,
            "cqt_long": cqt_long,
            "mid_energy": mid_energy,
            "side_short_mel": side_short_mel,
            "side_long_mel": side_long_mel,
            "side_spatial": side_spatial,
            "mid_band_energy_5": mid_band_5,
            "side_band_energy_5": side_band_5,
            "mid_btf": mid_cat,
            "side_btf": side_cat,
        }
        if run_finite_check and not bool(torch.isfinite(out["features"]).all().item()):
            raise RuntimeError("FAIL-CLOSED: non-finite features produced by DualRes32kStereoStem")
        return out

    def forward(
        self,
        audio: torch.Tensor,
        *,
        check_finite: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run dual-res STFT feature extraction and optional decoupled Mid/Side token projection.

        Returns the `extract_features` dict augmented (when `d_model is not None`) with:
          - `mid_tokens`: `(B, T_out, d_model)` strictly Mid-only projected tokens (`P7-03` invariant)
          - `side_tokens`: `(B, T_out, d_model)` strictly Side-only tokens (exact `0.0` when `S == 0`)
          - `tokens`: `(B, T_out, d_model)` fused stem tokens `out_norm(silu(mid_tokens + side_tokens))`
        """
        out = self.extract_features(audio, check_finite=check_finite)
        if self.d_model is not None:
            assert self.mid_patch_norm is not None and self.mid_patch_proj is not None
            assert self.side_patch_rms_weight is not None and self.side_patch_proj is not None
            assert self.out_norm is not None

            mid_patches = self._patchify_branch(out["mid_btf"])
            side_patches = self._patchify_branch(out["side_btf"])

            mid_tokens = self.mid_patch_proj(self.mid_patch_norm(mid_patches))

            # Floored-RMS Side norm (V12-02): preserves side_gate attenuation and keeps S=0 -> exact 0.0!
            sp_f = side_patches.float()
            sp_rms = torch.sqrt(sp_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            sp_cal = ((sp_f / sp_rms.clamp_min(1.0)) * self.side_patch_rms_weight.float()).to(side_patches.dtype)
            side_tokens = self.side_patch_proj(sp_cal)

            tokens = self.out_norm(F.silu(mid_tokens + side_tokens))
            out["mid_tokens"] = mid_tokens
            out["side_tokens"] = side_tokens
            out["tokens"] = tokens
        return out
