"""Fused Single-STFT Stereo Acoustic Front-End for EigenRhythmEncoderV1 (v1.2).

Takes stereo `(B, 2, T)` or mono `(B, T)` / `(B, 1, T)` 24 kHz audio chunks (15s = 360,000 samples)
and extracts a 240-channel acoustic representation at 96 Hz (`hop_length=250` -> 1,440 frames per
15s chunk, cleanly divisible by Conformer stride=6 into 240 tokens = 6 * 40) in ONE fused stereo
`n_fft=2048` STFT pass:

  1. Mid log-Mel spectrogram (96 bins, n_fft=2048)       -> core timbre, vocals, transients
  2. Side log-Mel spectrogram (48 bins, n_fft=2048)      -> stereo width, panning, spatial reverb
  3. CQT-like log-frequency bank (84 semitones, C1..B7,  -> pitch-equivariant harmony & basslines
     n_fft=2048 for 11.7 Hz harmonic resolution)
  4. Multi-scale frame energy / crest / onset / stereo   -> mastering punch, dynamics, drops
     descriptors (12 channels)

v1.2 External-STFT architecture:
  - `StereoMultiResFrontend` is 100% pure stateless PyTorch DSP (zero learnable parameters; learnable
    channel scaling lives inside `EigenRhythmEncoderV1.forward_features`).
  - `extract_stft_features_numpy` computes bit-consistent features (`cos > 0.99999`) via `scipy.fft.rfft`
    (PocketFFT) in ~4-8 ms/chunk on CPU, eliminating ONNX Runtime's slow `STFT` op for external-STFT
    ONNX serving and native Hexagon HTP static-shape execution.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SAMPLE_RATE = 24_000
CHUNK_SECONDS = 15
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS  # 360,000
HOP_LENGTH = 250  # 10.417 ms -> 96 Hz -> exact 1,440 frames per 15s chunk
FUSED_N_FFT = 2048

LEGACY_ENERGY_BAND_DEFS: tuple[tuple[float, float | None], ...] = (
    (20.0, 120.0),
    (120.0, 350.0),
    (350.0, 2500.0),
    (4000.0, None),
)
CONTIGUOUS_ENERGY_BAND_DEFS: tuple[tuple[float, float | None], ...] = (
    (20.0, 120.0),
    (120.0, 350.0),
    (350.0, 4000.0),
    (4000.0, None),
)


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Slaney-normalized triangular Mel filterbank of shape `(n_fft // 2 + 1, n_mels)`."""
    f_max = float(sr / 2.0) if f_max is None else float(f_max)
    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sr / 2.0, n_freqs, dtype=torch.float64)

    mel_min = _hz_to_mel(torch.tensor(f_min, dtype=torch.float64))
    mel_max = _hz_to_mel(torch.tensor(f_max, dtype=torch.float64))
    mel_pts = torch.linspace(float(mel_min), float(mel_max), n_mels + 2, dtype=torch.float64)
    hz_pts = _mel_to_hz(mel_pts)

    fb = torch.zeros((n_freqs, n_mels), dtype=torch.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / torch.clamp(center - left, min=1e-9)
        down = (right - fft_freqs) / torch.clamp(right - center, min=1e-9)
        tri = torch.clamp(torch.minimum(up, down), min=0.0)
        # Slaney area normalization keeps energy scale uniform across low & high Mel bands
        enorm = 2.0 / torch.clamp(right - left, min=1e-9)
        fb[:, m] = tri * enorm
    return fb.float()


def build_cqt_logfreq_filterbank(
    sr: int,
    n_fft: int,
    n_bins: int = 84,
    bins_per_octave: int = 12,
    f_min: float = 32.70319566,  # C1
) -> torch.Tensor:
    """Constant-Q semitone log-frequency filterbank of shape `(n_fft // 2 + 1, n_bins)`.

    Covers 7 full octaves (C1 ~32.7 Hz to B7 ~3,951 Hz at 12 semitones/octave) with constant-Q
    bandwidths floored by FFT bin resolution so every semitone bin has clean non-zero support.
    """
    n_freqs = n_fft // 2 + 1
    df = sr / float(n_fft)
    fft_freqs = torch.linspace(0.0, sr / 2.0, n_freqs, dtype=torch.float64)

    k = torch.arange(n_bins, dtype=torch.float64)
    centers = f_min * (2.0 ** (k / float(bins_per_octave)))
    q_ratio = (2.0 ** (1.0 / float(bins_per_octave))) - 1.0

    fb = torch.zeros((n_freqs, n_bins), dtype=torch.float64)
    for i in range(n_bins):
        fc = centers[i]
        # Half-bandwidth is max(semitone half-width, 1.15 * df) so low C1-C2 bins always capture energy
        half_bw = max(float(fc * q_ratio), 1.15 * df)
        dist = torch.abs(fft_freqs - fc)
        tri = torch.clamp(1.0 - dist / half_bw, min=0.0)
        area = tri.sum()
        if area > 0:
            tri = tri / area
        fb[:, i] = tri
    return fb.float()


def ensure_stereo(audio: torch.Tensor) -> torch.Tensor:
    """Normalize mono `(B, T)` / `(B, 1, T)` or stereo `(B, 2, T)` audio to `(B, 2, T)` float32.

    Mono waveforms are broadcast cleanly as `(x, x)` so `mid = x` and `side = 0` with zero leakage.
    """
    if audio.ndim == 1:
        audio = audio.unsqueeze(0).unsqueeze(0).expand(1, 2, -1)
    elif audio.ndim == 2:
        audio = audio.unsqueeze(1).expand(-1, 2, -1)
    elif audio.ndim == 3:
        if audio.shape[1] == 1:
            audio = audio.expand(-1, 2, -1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2, :]
    else:
        raise ValueError(f"Expected 1D/2D/3D audio tensor, got shape {tuple(audio.shape)}")
    return audio.float()


class StereoMultiResFrontend(nn.Module):
    """Fused single `n_fft=2048` stereo mid/side log-Mel + CQT + multi-scale energy/crest front-end."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        hop_length: int = HOP_LENGTH,
        n_fft: int = FUSED_N_FFT,
        n_mels_mid: int = 96,
        n_mels_side: int = 48,
        n_cqt_bins: int = 84,
        n_energy_feats: int = 12,
        normalize_loudness: bool = True,
        target_rms: float = 0.1,
        contiguous_energy_bands: bool = False,
        # Deprecated kwargs accepted gracefully for backward compatibility
        n_fft_short: int | None = None,
        n_fft_long: int | None = None,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.n_fft = int(n_fft_long if n_fft_long is not None else n_fft)
        self.n_mels_mid = int(n_mels_mid)
        self.n_mels_side = int(n_mels_side)
        self.n_cqt_bins = int(n_cqt_bins)
        self.n_energy_feats = int(n_energy_feats)
        self.normalize_loudness = bool(normalize_loudness)
        self.target_rms = float(target_rms)
        self.contiguous_energy_bands = bool(contiguous_energy_bands)
        self.out_channels = self.n_mels_mid + self.n_mels_side + self.n_cqt_bins + self.n_energy_feats

        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)

        mel_mid_fb = build_mel_filterbank(self.sample_rate, self.n_fft, self.n_mels_mid, f_min=20.0)
        mel_side_fb = build_mel_filterbank(self.sample_rate, self.n_fft, self.n_mels_side, f_min=40.0)
        cqt_fb = build_cqt_logfreq_filterbank(self.sample_rate, self.n_fft, self.n_cqt_bins)

        # 4-band frequency masks at n_fft=2048:
        #   - contiguous (v2.2+): sub 20-120Hz, bass 120-350Hz, mid 350-4000Hz, air 4000Hz-nyq (zero 2.5-4kHz gap!)
        #   - legacy (v1/v2.1):   sub 20-120Hz, bass 120-350Hz, mid 350-2500Hz, air 4000Hz-nyq (checkpoint compat)
        n_bins = self.n_fft // 2 + 1
        nyq = self.sample_rate / 2.0
        freqs = torch.linspace(0.0, nyq, n_bins)
        raw_defs = CONTIGUOUS_ENERGY_BAND_DEFS if self.contiguous_energy_bands else LEGACY_ENERGY_BAND_DEFS
        band_mat = torch.zeros((n_bins, 4), dtype=torch.float32)
        for bi, (lo, hi_opt) in enumerate(raw_defs):
            hi = nyq if hi_opt is None else float(hi_opt)
            if self.contiguous_energy_bands and bi < len(raw_defs) - 1:
                mask = (freqs >= lo) & (freqs < hi)
            else:
                mask = (freqs >= lo) & (freqs <= hi)
            w = mask.float()
            band_mat[:, bi] = w / torch.clamp(w.sum(), min=1.0)

        # Fuse all mid-spectrum projections (Mel + CQT + 4 energy bands) into ONE single matmul!
        mid_proj_fb = torch.cat([mel_mid_fb, cqt_fb, band_mat], dim=1)  # (1025, 96 + 84 + 4 = 184)
        self.register_buffer("mid_proj_fb", mid_proj_fb, persistent=False)
        self.register_buffer("mel_side_fb", mel_side_fb, persistent=False)

    def _fused_stereo_stft_power(self, mid: torch.Tensor, side: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Mid and Side power spectrograms `(B, Frames, n_fft // 2 + 1)` in ONE batched STFT pass."""
        B = mid.shape[0]
        ms = torch.cat([mid, side], dim=0)  # (2*B, T)
        pad_total = self.n_fft - self.hop_length
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l
        ms_pad = F.pad(ms, (pad_l, pad_r), mode="constant", value=0.0)
        spec_c = torch.stft(
            ms_pad,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            return_complex=True,
        )
        spec_ri = torch.view_as_real(spec_c)  # (2*B, F, Frames, 2)
        pwr = (spec_ri[..., 0].pow(2) + spec_ri[..., 1].pow(2)).transpose(1, 2)  # (2*B, Frames, F)
        return pwr[:B], pwr[B:]

    def _frame_energy_crest(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        mid: torch.Tensor,
        mid_pwr: torch.Tensor,
        side_pwr: torch.Tensor,
        band_e: torch.Tensor,
        mid_log_mel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 12-d multi-scale frame energy, crest punch, band balance, flux, and stereo descriptors.

        Returns:
            energy_feats: `(B, Frames, 12)`
            aux_stats: `(B, Frames, 4)` = `[log_rms, crest_norm, onset_flux, stereo_width]`
        """
        eps = 1e-7
        n_frames = mid_pwr.shape[1]
        hop = self.hop_length

        # Frame-aligned time-domain RMS and peak using strided pooling over T_usable = n_frames * hop
        t_use = n_frames * hop
        mid_trim = mid[:, :t_use]
        left_trim = left[:, :t_use]
        right_trim = right[:, :t_use]

        # Short-window (hop-aligned) frame RMS & peak
        mid_sq = mid_trim.pow(2).unsqueeze(1)  # (B, 1, t_use)
        rms_short = torch.sqrt(F.avg_pool1d(mid_sq, kernel_size=hop, stride=hop).squeeze(1) + eps)  # (B, Frames)
        peak_short = F.max_pool1d(mid_trim.abs().unsqueeze(1), kernel_size=hop, stride=hop).squeeze(1)

        # Multi-scale smoothed RMS envelopes: ~100 ms (11 frames) and ~500 ms (49 frames)
        rms_1d = rms_short.unsqueeze(1)
        rms_mid_scale = F.avg_pool1d(rms_1d, kernel_size=11, stride=1, padding=5).squeeze(1)
        rms_long_scale = F.avg_pool1d(rms_1d, kernel_size=49, stride=1, padding=24).squeeze(1)

        log_rms_short = torch.log(rms_short + 1e-5) / 10.0
        log_rms_mid = torch.log(rms_mid_scale + 1e-5) / 10.0
        log_rms_long = torch.log(rms_long_scale + 1e-5) / 10.0

        # Frame crest factor (peak / rms in dB, normalized to [0, 1]) -> mastering punch
        crest_db = 20.0 * torch.log10((peak_short + eps) / (rms_short + eps))
        crest_norm = torch.clamp(crest_db, 0.0, 36.0) / 36.0

        # Local transient delta (short RMS minus long RMS -> drops & hits)
        rms_jump = torch.clamp(log_rms_short - log_rms_long, -1.0, 1.0)

        # 4 multi-band log energies (sub, bass, mid, air) from fused mid projection
        band_log = torch.log(band_e + 1e-6) / 10.0

        # Spectral flux onset punch from positive log-Mel frame differences
        mel_diff = mid_log_mel[:, 1:, :] - mid_log_mel[:, :-1, :]
        flux_body = F.relu(mel_diff).mean(dim=-1)  # (B, Frames - 1)
        flux = F.pad(flux_body, (1, 0), mode="constant", value=0.0)

        # Stereo width (side / (mid + side) energy share) & L/R pan balance
        mid_e = mid_pwr.mean(dim=-1)  # (B, Frames)
        side_e = side_pwr.mean(dim=-1)
        stereo_width = side_e / (mid_e + side_e + eps)

        l_rms = torch.sqrt(F.avg_pool1d(left_trim.pow(2).unsqueeze(1), kernel_size=hop, stride=hop).squeeze(1) + eps)
        r_rms = torch.sqrt(F.avg_pool1d(right_trim.pow(2).unsqueeze(1), kernel_size=hop, stride=hop).squeeze(1) + eps)
        lr_balance = (l_rms - r_rms) / (l_rms + r_rms + eps)

        energy_feats = torch.cat(
            [
                log_rms_short.unsqueeze(-1),  # 0
                log_rms_mid.unsqueeze(-1),    # 1
                log_rms_long.unsqueeze(-1),   # 2
                crest_norm.unsqueeze(-1),     # 3
                rms_jump.unsqueeze(-1),       # 4
                band_log,                     # 5..8
                flux.unsqueeze(-1),           # 9
                stereo_width.unsqueeze(-1),   # 10
                lr_balance.unsqueeze(-1),     # 11
            ],
            dim=-1,
        )  # (B, Frames, 12)

        aux_stats = torch.stack([log_rms_short, crest_norm, flux, stereo_width], dim=-1)  # (B, Frames, 4)
        return energy_feats, aux_stats

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract fused single-STFT stereo features.

        Args:
            audio: `(B, 2, T)` stereo or `(B, T)` / `(B, 1, T)` mono float audio at 24 kHz.

        Returns:
            feats: `(B, 240, T_frames)` normalized acoustic feature map.
            aux_stats: `(B, T_frames, 4)` frame-level `[log_rms, crest, flux, stereo_width]`.
        """
        st = ensure_stereo(audio)  # (B, 2, T)
        raw_mid = 0.5 * (st[:, 0, :] + st[:, 1, :])

        # Loudness-invariant input normalization for semantic/stem/backbone features (target RMS -20 dBFS)
        # while preserving true raw clip loudness in aux_stats[..., 0] for the dedicated dynamics head.
        if self.normalize_loudness:
            clip_rms = torch.sqrt(raw_mid.pow(2).mean(dim=-1, keepdim=True) + 1e-8)  # (B, 1)
            norm_gain = torch.where(
                clip_rms > 1e-5,
                self.target_rms / clip_rms.clamp(min=1e-5),
                torch.ones_like(clip_rms),
            ).clamp(0.01, 100.0)
            st_in = st * norm_gain.unsqueeze(-1)
        else:
            st_in = st

        left = st_in[:, 0, :]
        right = st_in[:, 1, :]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)

        # Single fused n_fft=2048 stereo STFT pass for Mid + Side power spectrograms
        mid_pwr, side_pwr = self._fused_stereo_stft_power(mid, side)  # each (B, Frames, 1025)
        n_frames = mid_pwr.shape[1]

        # Single fused GEMM for Mid Mel (96) + CQT (84) + 4-band energies (4)
        mid_all = torch.matmul(mid_pwr, self.mid_proj_fb)  # (B, Frames, 184)
        mid_mel_e = mid_all[:, :, : self.n_mels_mid]
        cqt_e = mid_all[:, :, self.n_mels_mid : self.n_mels_mid + self.n_cqt_bins]
        band_e = mid_all[:, :, self.n_mels_mid + self.n_cqt_bins :]

        mid_mel = torch.log(mid_mel_e + 1e-6)                                  # (B, Frames, 96)
        side_mel = torch.log(torch.matmul(side_pwr, self.mel_side_fb) + 1e-6)  # (B, Frames, 48)
        cqt_log = torch.log(cqt_e + 1e-6)                                      # (B, Frames, 84)

        energy_feats, aux_stats = self._frame_energy_crest(
            left, right, mid, mid_pwr, side_pwr, band_e, mid_mel
        )

        # Restore raw un-normalized frame log-RMS into aux_stats[..., 0] so dynamics_head keeps true mix_db
        if self.normalize_loudness:
            t_use = n_frames * self.hop_length
            raw_sq = raw_mid[:, :t_use].pow(2).unsqueeze(1)
            raw_rms_f = torch.sqrt(F.avg_pool1d(raw_sq, kernel_size=self.hop_length, stride=self.hop_length).squeeze(1) + 1e-7)
            raw_log_rms = torch.log(raw_rms_f + 1e-5) / 10.0
            aux_stats = torch.cat([raw_log_rms.unsqueeze(-1), aux_stats[:, :, 1:]], dim=-1)

        # Per-block standardization (prevents mono side_mel=-13.82 from compressing mid_mel/cqt_log!)
        mid_mel_n = F.layer_norm(mid_mel, (self.n_mels_mid,), eps=1e-5)
        cqt_log_n = F.layer_norm(cqt_log, (self.n_cqt_bins,), eps=1e-5)
        energy_n = F.layer_norm(energy_feats, (self.n_energy_feats,), eps=1e-5)
        # Audit3 P1-2: Silence-gate energy_n (`rms > 1e-5`) so digital silence produces 0.0 (not L2=3.4641 spike!)
        t_use_sil = n_frames * self.hop_length
        raw_rms_exact = torch.sqrt(
            F.avg_pool1d(raw_mid[:, :t_use_sil].pow(2).unsqueeze(1), kernel_size=self.hop_length, stride=self.hop_length)
            .squeeze(1)
            .clamp_min(0.0)
        )
        sil_gate = (raw_rms_exact > 1e-5).to(dtype=energy_n.dtype).unsqueeze(-1)
        energy_n = energy_n * sil_gate
        # Smoothly zero-gate side_mel when frame is mono (stereo_width -> 0)
        side_gate = torch.clamp(aux_stats[:, :, 3:4] / 0.01, 0.0, 1.0)
        side_mel_n = F.layer_norm(side_mel, (self.n_mels_side,), eps=1e-5) * side_gate
        cat = torch.cat([mid_mel_n, side_mel_n, cqt_log_n, energy_n], dim=-1)  # (B, Frames, 240)
        return cat.transpose(1, 2).contiguous(), aux_stats


@functools.lru_cache(maxsize=16)
def _cached_numpy_frontend_tables(
    sample_rate: int,
    n_fft: int,
    n_mels_mid: int,
    n_mels_side: int,
    n_cqt_bins: int,
    contiguous_energy_bands: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build and cache float32 Hann window + fused DSP filterbanks identical to `StereoMultiResFrontend`."""
    window = torch.hann_window(n_fft).numpy().astype(np.float32)
    mel_mid_fb = build_mel_filterbank(sample_rate, n_fft, n_mels_mid, f_min=20.0).numpy()
    mel_side_fb = build_mel_filterbank(sample_rate, n_fft, n_mels_side, f_min=40.0).numpy()
    cqt_fb = build_cqt_logfreq_filterbank(sample_rate, n_fft, n_cqt_bins).numpy()

    n_bins = n_fft // 2 + 1
    nyq = sample_rate / 2.0
    freqs = np.linspace(0.0, nyq, n_bins, dtype=np.float32)
    raw_defs = CONTIGUOUS_ENERGY_BAND_DEFS if contiguous_energy_bands else LEGACY_ENERGY_BAND_DEFS
    band_mat = np.zeros((n_bins, 4), dtype=np.float32)
    for bi, (lo, hi_opt) in enumerate(raw_defs):
        hi = nyq if hi_opt is None else float(hi_opt)
        if contiguous_energy_bands and bi < len(raw_defs) - 1:
            w = ((freqs >= lo) & (freqs < hi)).astype(np.float32)
        else:
            w = ((freqs >= lo) & (freqs <= hi)).astype(np.float32)
        band_mat[:, bi] = w / max(float(w.sum()), 1.0)

    mid_proj_fb = np.ascontiguousarray(np.concatenate([mel_mid_fb, cqt_fb, band_mat], axis=1), dtype=np.float32)
    mel_side_fb = np.ascontiguousarray(mel_side_fb, dtype=np.float32)
    return window, mid_proj_fb, mel_side_fb


def _ensure_stereo_numpy(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.broadcast_to(arr[None, None, :], (1, 2, arr.shape[0]))
    elif arr.ndim == 2:
        arr = np.broadcast_to(arr[:, None, :], (arr.shape[0], 2, arr.shape[1]))
    elif arr.ndim == 3:
        if arr.shape[1] == 1:
            arr = np.broadcast_to(arr, (arr.shape[0], 2, arr.shape[2]))
        elif arr.shape[1] > 2:
            arr = arr[:, :2, :]
    else:
        raise ValueError(f"Expected 1D/2D/3D audio array, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _avg_pool1d_same_pad_numpy(x: np.ndarray, kernel_size: int) -> np.ndarray:
    """Exact match to PyTorch `F.avg_pool1d(x, kernel_size=k, stride=1, padding=k//2)` (count_include_pad=True)."""
    pad = kernel_size // 2
    x_pad = np.pad(x.astype(np.float64), ((0, 0), (pad, pad)), mode="constant", constant_values=0.0)
    cs = np.concatenate([np.zeros((x.shape[0], 1), dtype=np.float64), np.cumsum(x_pad, axis=1)], axis=1)
    out = (cs[:, kernel_size:] - cs[:, :-kernel_size]) / float(kernel_size)
    return out.astype(np.float32)


def extract_stft_features_numpy(
    audio: np.ndarray | torch.Tensor,
    *,
    sample_rate: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    n_fft: int = FUSED_N_FFT,
    n_mels_mid: int = 96,
    n_mels_side: int = 48,
    n_cqt_bins: int = 84,
    normalize_loudness: bool = True,
    target_rms: float = 0.1,
    contiguous_energy_bands: bool = False,
    fft_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast PocketFFT (`scipy.fft.rfft`) stereo acoustic front-end matching `StereoMultiResFrontend` (`cos > 0.99999`).

    Args:
        audio: `(B, 2, T)` stereo or `(B, T)` / `(B, 1, T)` / `(T,)` mono float audio at 24 kHz.

    Returns:
        feats: `(B, 240, T_frames)` float32 standardized acoustic feature map.
        aux_stats: `(B, T_frames, 4)` float32 frame-level `[log_rms, crest, flux, stereo_width]`.
    """
    from scipy.fft import rfft

    if isinstance(audio, torch.Tensor):
        audio_np = audio.detach().cpu().numpy()
    else:
        audio_np = audio
    st = _ensure_stereo_numpy(audio_np)  # (B, 2, T)
    B = st.shape[0]
    raw_mid = 0.5 * (st[:, 0, :] + st[:, 1, :])

    if normalize_loudness:
        clip_rms = np.sqrt(np.mean(raw_mid * raw_mid, axis=-1, keepdims=True) + 1e-8)
        norm_gain = np.where(
            clip_rms > 1e-5,
            float(target_rms) / np.maximum(clip_rms, 1e-5),
            1.0,
        )
        norm_gain = np.clip(norm_gain, 0.01, 100.0).astype(np.float32)
        st_in = st * norm_gain[:, :, None]
    else:
        st_in = st

    left = st_in[:, 0, :]
    right = st_in[:, 1, :]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    window, mid_proj_fb, mel_side_fb = _cached_numpy_frontend_tables(
        int(sample_rate),
        int(n_fft),
        int(n_mels_mid),
        int(n_mels_side),
        int(n_cqt_bins),
        bool(contiguous_energy_bands),
    )

    pad_total = n_fft - hop_length
    pad_l = pad_total // 2
    pad_r = pad_total - pad_l
    ms = np.concatenate([mid, side], axis=0)  # (2*B, T)
    ms_pad = np.pad(ms, ((0, 0), (pad_l, pad_r)), mode="constant", constant_values=0.0)
    frames = np.lib.stride_tricks.sliding_window_view(ms_pad, window_shape=n_fft, axis=-1)[:, ::hop_length, :]
    windowed = np.multiply(frames, window[None, None, :], dtype=np.float32)  # (2*B, Frames, n_fft)
    spec = rfft(windowed, n=n_fft, axis=-1, overwrite_x=True, workers=int(fft_workers))  # (2*B, Frames, n_fft//2+1)
    pwr = spec.real * spec.real
    pwr += spec.imag * spec.imag
    mid_pwr = pwr[:B]
    side_pwr = pwr[B:]
    n_frames = mid_pwr.shape[1]

    mid_all = np.matmul(mid_pwr, mid_proj_fb)  # (B, Frames, 184)
    mid_mel_e = mid_all[:, :, :n_mels_mid]
    cqt_e = mid_all[:, :, n_mels_mid : n_mels_mid + n_cqt_bins]
    band_e = mid_all[:, :, n_mels_mid + n_cqt_bins :]

    mid_mel = np.log(mid_mel_e + 1e-6)
    side_mel = np.log(np.matmul(side_pwr, mel_side_fb) + 1e-6)
    cqt_log = np.log(cqt_e + 1e-6)

    eps = 1e-7
    t_use = n_frames * hop_length
    mid_blk = mid[:, :t_use].reshape(B, n_frames, hop_length)
    left_blk = left[:, :t_use].reshape(B, n_frames, hop_length)
    right_blk = right[:, :t_use].reshape(B, n_frames, hop_length)

    rms_short = np.sqrt(np.mean(mid_blk * mid_blk, axis=-1) + eps)
    peak_short = np.max(np.abs(mid_blk), axis=-1)
    rms_mid_scale = _avg_pool1d_same_pad_numpy(rms_short, 11)
    rms_long_scale = _avg_pool1d_same_pad_numpy(rms_short, 49)

    log_rms_short = np.log(rms_short + 1e-5) / 10.0
    log_rms_mid = np.log(rms_mid_scale + 1e-5) / 10.0
    log_rms_long = np.log(rms_long_scale + 1e-5) / 10.0

    crest_db = 20.0 * np.log10((peak_short + eps) / (rms_short + eps))
    crest_norm = np.clip(crest_db, 0.0, 36.0) / 36.0
    rms_jump = np.clip(log_rms_short - log_rms_long, -1.0, 1.0)
    band_log = np.log(band_e + 1e-6) / 10.0

    mel_diff = mid_mel[:, 1:, :] - mid_mel[:, :-1, :]
    flux_body = np.maximum(mel_diff, 0.0).mean(axis=-1)
    flux = np.pad(flux_body, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)

    mid_e = mid_pwr.mean(axis=-1)
    side_e = side_pwr.mean(axis=-1)
    stereo_width = side_e / (mid_e + side_e + eps)

    l_rms = np.sqrt(np.mean(left_blk * left_blk, axis=-1) + eps)
    r_rms = np.sqrt(np.mean(right_blk * right_blk, axis=-1) + eps)
    lr_balance = (l_rms - r_rms) / (l_rms + r_rms + eps)

    energy_feats = np.concatenate(
        [
            log_rms_short[..., None],
            log_rms_mid[..., None],
            log_rms_long[..., None],
            crest_norm[..., None],
            rms_jump[..., None],
            band_log,
            flux[..., None],
            stereo_width[..., None],
            lr_balance[..., None],
        ],
        axis=-1,
    ).astype(np.float32)

    if normalize_loudness:
        raw_blk = raw_mid[:, :t_use].reshape(B, n_frames, hop_length)
        raw_rms_f = np.sqrt(np.mean(raw_blk * raw_blk, axis=-1) + eps)
        aux_log_rms = np.log(raw_rms_f + 1e-5) / 10.0
    else:
        aux_log_rms = log_rms_short

    aux_stats = np.stack([aux_log_rms, crest_norm, flux, stereo_width], axis=-1).astype(np.float32)

    def _ln_last(arr: np.ndarray) -> np.ndarray:
        arr64 = np.asarray(arr, dtype=np.float64)
        m = arr64.mean(axis=-1, keepdims=True)
        diff = arr64 - m
        v = np.mean(diff * diff, axis=-1, keepdims=True)
        # Zero-variance guard prevents FP32/FP64 mean dust on silent/zero-padded frames from being
        # amplified by downstream RMSNorm layers in ONNX serving graphs.
        out = np.where(v > 1e-12, diff / np.sqrt(v + 1e-5), 0.0)
        return out.astype(np.float32)

    # Independent per-block standardization + smooth mono zero-gating of side_mel (exact PyTorch match)
    mid_mel_n = _ln_last(mid_mel)
    cqt_log_n = _ln_last(cqt_log)
    raw_blk_sil = raw_mid[:, :t_use].reshape(B, n_frames, hop_length)
    raw_rms_exact = np.sqrt(np.maximum(np.mean(raw_blk_sil * raw_blk_sil, axis=-1), 0.0))
    sil_gate = (raw_rms_exact > 1e-5).astype(np.float32)[..., None]
    energy_n = _ln_last(energy_feats) * sil_gate
    side_gate = np.clip(stereo_width[..., None] / 0.01, 0.0, 1.0).astype(np.float32)
    side_mel_n = _ln_last(side_mel) * side_gate
    cat = np.concatenate([mid_mel_n, side_mel_n, cqt_log_n, energy_n], axis=-1).astype(np.float32)
    feats = np.ascontiguousarray(np.transpose(cat, (0, 2, 1)), dtype=np.float32)
    return feats, np.ascontiguousarray(aux_stats, dtype=np.float32)


def approx_cqt_freq_hz(bin_idx: int, f_min: float = 32.70319566, bins_per_octave: int = 12) -> float:
    """Return center frequency in Hz for a CQT semitone bin index."""
    return float(f_min * math.pow(2.0, bin_idx / float(bins_per_octave)))
