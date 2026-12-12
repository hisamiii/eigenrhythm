"""Rich Stereo + Multi-Resolution Acoustic Front-End for EigenRhythmEncoderV1.

Takes stereo `(B, 2, T)` or mono `(B, T)` / `(B, 1, T)` 24 kHz audio chunks (15s = 360,000 samples)
and extracts a 240-channel multi-resolution acoustic representation at 96 Hz (`hop_length=250` ->
1,440 frames per 15s chunk, cleanly divisible by Conformer stride=6 into 240 tokens = 6 * 40):

  1. Mid log-Mel spectrogram (96 bins, n_fft=1024)       -> core timbre, vocals, transients
  2. Side log-Mel spectrogram (48 bins, n_fft=1024)      -> stereo width, panning, spatial reverb
  3. CQT-like log-frequency bank (84 semitones, C1..B7,  -> pitch-equivariant harmony & basslines
     n_fft=2048 for 11.7 Hz harmonic resolution)
  4. Multi-scale frame energy / crest / onset / stereo   -> mastering punch, dynamics, drops
     descriptors (12 channels)

100% pure PyTorch (zero torchaudio / librosa / scipy runtime dependencies), zero complex ops after
`view_as_real(stft)`, and cleanly exportable to ONNX opset 18 (FP32 / FP16 / dynamic INT8).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

SAMPLE_RATE = 24_000
CHUNK_SECONDS = 15
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS  # 360,000
HOP_LENGTH = 250  # 10.417 ms -> 96 Hz -> exact 1,440 frames per 15s chunk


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
    """Stereo mid/side log-Mel + CQT log-frequency + multi-scale energy/crest acoustic front-end."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        hop_length: int = HOP_LENGTH,
        n_fft_short: int = 1024,
        n_fft_long: int = 2048,
        n_mels_mid: int = 96,
        n_mels_side: int = 48,
        n_cqt_bins: int = 84,
        n_energy_feats: int = 12,
        normalize_loudness: bool = True,
        target_rms: float = 0.1,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.n_fft_short = int(n_fft_short)
        self.n_fft_long = int(n_fft_long)
        self.n_mels_mid = int(n_mels_mid)
        self.n_mels_side = int(n_mels_side)
        self.n_cqt_bins = int(n_cqt_bins)
        self.n_energy_feats = int(n_energy_feats)
        self.normalize_loudness = bool(normalize_loudness)
        self.target_rms = float(target_rms)
        self.out_channels = self.n_mels_mid + self.n_mels_side + self.n_cqt_bins + self.n_energy_feats

        self.register_buffer("win_short", torch.hann_window(self.n_fft_short), persistent=False)
        self.register_buffer("win_long", torch.hann_window(self.n_fft_long), persistent=False)

        self.register_buffer(
            "mel_mid_fb",
            build_mel_filterbank(self.sample_rate, self.n_fft_short, self.n_mels_mid, f_min=20.0),
            persistent=False,
        )
        self.register_buffer(
            "mel_side_fb",
            build_mel_filterbank(self.sample_rate, self.n_fft_short, self.n_mels_side, f_min=40.0),
            persistent=False,
        )
        self.register_buffer(
            "cqt_fb",
            build_cqt_logfreq_filterbank(self.sample_rate, self.n_fft_long, self.n_cqt_bins),
            persistent=False,
        )

        # Precompute 4-band frequency masks for short FFT (sub <120Hz, bass 120-350Hz, mid 350-2.5k, air >4k)
        n_short_bins = self.n_fft_short // 2 + 1
        freqs = torch.linspace(0.0, self.sample_rate / 2.0, n_short_bins)
        band_defs = [(20.0, 120.0), (120.0, 350.0), (350.0, 2500.0), (4000.0, self.sample_rate / 2.0)]
        band_mat = torch.zeros((n_short_bins, 4), dtype=torch.float32)
        for bi, (lo, hi) in enumerate(band_defs):
            mask = (freqs >= lo) & (freqs <= hi)
            w = mask.float()
            band_mat[:, bi] = w / torch.clamp(w.sum(), min=1.0)
        self.register_buffer("band_mat", band_mat, persistent=False)

        # Normalize raw front-end channels with learnable affine scale/shift (LayerNorm over C)
        self.feat_norm = nn.LayerNorm(self.out_channels)

    def _stft_power(self, x: torch.Tensor, n_fft: int, window: torch.Tensor) -> torch.Tensor:
        """Compute STFT power spectrogram `(B, T_frames, n_fft // 2 + 1)` with exact `T // hop` frames."""
        # Pad symmetrically so center=False produces exact frame count = T // hop_length
        pad_total = n_fft - self.hop_length
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l
        x_pad = F.pad(x, (pad_l, pad_r), mode="constant", value=0.0)
        spec_c = torch.stft(
            x_pad,
            n_fft=n_fft,
            hop_length=self.hop_length,
            win_length=n_fft,
            window=window,
            center=False,
            return_complex=True,
        )
        spec_ri = torch.view_as_real(spec_c)  # (B, F, Frames, 2)
        pwr = spec_ri[..., 0].pow(2) + spec_ri[..., 1].pow(2)  # (B, F, Frames)
        return pwr.transpose(1, 2)  # (B, Frames, F)

    def _frame_energy_crest(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        mid: torch.Tensor,
        side: torch.Tensor,
        mid_pwr: torch.Tensor,
        side_pwr: torch.Tensor,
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

        # 4 multi-band log energies (sub, bass, mid, air)
        band_e = torch.matmul(mid_pwr, self.band_mat)  # (B, Frames, 4)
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
        """Extract multi-resolution stereo features.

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

        # Short-window STFT for crisp transients & stereo Mid/Side Mel
        mid_pwr = self._stft_power(mid, self.n_fft_short, self.win_short)    # (B, Frames, 513)
        side_pwr = self._stft_power(side, self.n_fft_short, self.win_short)  # (B, Frames, 513)

        # Long-window STFT for harmonic CQT log-frequency resolution
        mid_pwr_long = self._stft_power(mid, self.n_fft_long, self.win_long)  # (B, Frames, 1025)

        # Align exact frame count if input T was not an exact multiple of hop_length
        n_frames = min(mid_pwr.shape[1], mid_pwr_long.shape[1])
        mid_pwr = mid_pwr[:, :n_frames, :]
        side_pwr = side_pwr[:, :n_frames, :]
        mid_pwr_long = mid_pwr_long[:, :n_frames, :]

        # Log-compressed filterbanks (log1p-style floor keeps silence smooth & finite)
        mid_mel = torch.log(torch.matmul(mid_pwr, self.mel_mid_fb) + 1e-6)      # (B, Frames, 96)
        side_mel = torch.log(torch.matmul(side_pwr, self.mel_side_fb) + 1e-6)   # (B, Frames, 48)
        cqt_log = torch.log(torch.matmul(mid_pwr_long, self.cqt_fb) + 1e-6)     # (B, Frames, 84)

        energy_feats, aux_stats = self._frame_energy_crest(
            left, right, mid, side, mid_pwr, side_pwr, mid_mel
        )

        # Restore raw un-normalized frame log-RMS into aux_stats[..., 0] so dynamics_head keeps true mix_db
        if self.normalize_loudness:
            t_use = n_frames * self.hop_length
            raw_sq = raw_mid[:, :t_use].pow(2).unsqueeze(1)
            raw_rms_f = torch.sqrt(F.avg_pool1d(raw_sq, kernel_size=self.hop_length, stride=self.hop_length).squeeze(1) + 1e-7)
            raw_log_rms = torch.log(raw_rms_f + 1e-5) / 10.0
            aux_stats = torch.cat([raw_log_rms.unsqueeze(-1), aux_stats[:, :, 1:]], dim=-1)

        # Concatenate all 240 acoustic channels and normalize per frame
        cat = torch.cat([mid_mel, side_mel, cqt_log, energy_feats], dim=-1)  # (B, Frames, 240)
        cat = self.feat_norm(cat)
        return cat.transpose(1, 2).contiguous(), aux_stats


def approx_cqt_freq_hz(bin_idx: int, f_min: float = 32.70319566, bins_per_octave: int = 12) -> float:
    """Return center frequency in Hz for a CQT semitone bin index."""
    return float(f_min * math.pow(2.0, bin_idx / float(bins_per_octave)))
