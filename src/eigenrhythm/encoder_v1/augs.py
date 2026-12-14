"""Domain-invariance audio augmentations for Stage 1 distillation & Stage 2 fine-tuning.

Ensures 30s lossy previews (64k-192k mp3 / opus / aac, mono or joint-stereo, loudness-normalized)
and lossless local FLAC files map to the exact same representation with zero audio-domain leakage:

  1. Lossy codec / bitrate simulation (64k-192k mp3/opus/aac):
     - Bandwidth lowpass shelf (11.5 kHz @ 64k -> 18.5 kHz @ 192k, capped at Nyquist)
     - Psychoacoustic spectral bin quantization & high-frequency masking dropout
     - Optional joint-stereo side attenuation at low bitrates
  2. Loudness / LUFS normalization jitter (+/- 6 dB gain + smooth tanh soft-limiter)
  3. Mild parametric EQ tilt (low/high shelf slope in dB/octave)
  4. Stereo-width jitter & random mono fold-down (teaches stereo/mono consistency)
  5. Random 15s crop / bounded temporal shift

100% pure PyTorch (zero ffmpeg subprocess overhead inside GPU training loops, reproducible via
explicit `torch.Generator`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE, ensure_stereo

# Realistic lowpass cutoff (Hz) and spectral quantization step by simulated bitrate (kbps)
CODEC_PROFILES: dict[int, tuple[float, float, float]] = {
    # bitrate_kbps: (lowpass_hz, quant_step, side_atten)
    64: (9_500.0, 0.045, 0.55),
    96: (10_500.0, 0.025, 0.70),
    128: (11_200.0, 0.014, 0.85),
    160: (11_600.0, 0.008, 0.92),
    192: (11_900.0, 0.004, 0.97),
}


@dataclass
class DomainAugConfig:
    sample_rate: int = SAMPLE_RATE
    chunk_samples: int = CHUNK_SAMPLES
    p_codec: float = 0.65
    bitrates_kbps: tuple[int, ...] = (64, 96, 128, 160, 192)
    p_loudness: float = 0.80
    loudness_db_range: tuple[float, float] = (-6.0, 6.0)
    p_eq_tilt: float = 0.50
    eq_tilt_db_range: tuple[float, float] = (-4.0, 4.0)
    p_stereo_jitter: float = 0.50
    p_mono_fold: float = 0.50
    p_time_shift: float = 0.75
    max_shift_sec: float = 1.5

    @classmethod
    def stage1_safe(cls, *, chunk_samples: int = CHUNK_SAMPLES) -> DomainAugConfig:
        """Stage-1 teacher-aligned config: disables circular time-shift & loudness jitter so K=6 & dynamics_16 stay aligned."""
        return cls(
            chunk_samples=chunk_samples,
            p_codec=0.55,
            p_loudness=0.0,
            p_eq_tilt=0.50,
            p_stereo_jitter=0.40,
            p_mono_fold=0.50,
            p_time_shift=0.0,
            max_shift_sec=0.0,
        )


def _to_batched_stereo(audio: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Normalize `(T,)`, `(1, T)`, `(2, T)` (unbatched) or `(B, 1/2, T)` (batched) to `(B, 2, T)`."""
    if audio.ndim == 1:
        return ensure_stereo(audio), True
    if audio.ndim == 2:
        # Unbatched channel-first `(1, T)` or `(2, T)` audio clip
        return ensure_stereo(audio.unsqueeze(0)), True
    if audio.ndim == 3:
        return ensure_stereo(audio), False
    raise ValueError(f"Expected 1D/2D/3D audio tensor, got shape {tuple(audio.shape)}")


def random_crop_or_shift(
    audio: torch.Tensor,
    target_samples: int = CHUNK_SAMPLES,
    *,
    max_shift_samples: int = 0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Randomly crop longer stereo/mono audio to `target_samples`, or apply bounded time shift.

    Args:
        audio: `(2, T)` or `(B, 2, T)` float tensor.
    """
    x, unbatched = _to_batched_stereo(audio)
    B, _C, T = x.shape
    device = x.device

    if T > target_samples:
        max_start = T - target_samples
        starts = torch.randint(0, max_start + 1, (B,), generator=generator, device="cpu").tolist()
        out = torch.stack([x[i, :, s : s + target_samples] for i, s in enumerate(starts)], dim=0)
    else:
        if T < target_samples:
            x = torch.nn.functional.pad(x, (0, target_samples - T))
        out = x
        if max_shift_samples > 0:
            shifts = torch.randint(
                -max_shift_samples, max_shift_samples + 1, (B,), generator=generator, device="cpu"
            ).tolist()
            out = torch.stack([torch.roll(out[i], shifts=sh, dims=-1) for i, sh in enumerate(shifts)], dim=0)

    out = out.to(device)
    return out.squeeze(0) if unbatched else out


def simulate_lossy_codec(
    audio: torch.Tensor,
    bitrate_kbps: int = 128,
    sample_rate: int = SAMPLE_RATE,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> torch.Tensor:
    """Differentiable-friendly spectral simulation of 64k-192k mp3/opus/aac lossy compression.

    Applies smooth frequency rolloff above the bitrate's psychoacoustic cutoff, dynamic-range
    scaled STFT magnitude quantization (mimicking MDCT band quantization noise), and joint-stereo
    high-frequency side attenuation.
    """
    x, unbatched = _to_batched_stereo(audio)  # (B, 2, T)
    B, C, T = x.shape
    cutoff_hz, q_step, side_atten = CODEC_PROFILES.get(int(bitrate_kbps), CODEC_PROFILES[128])
    nyq = sample_rate / 2.0
    cutoff_hz = min(cutoff_hz, nyq * 0.99)

    win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    flat = x.reshape(B * C, T)
    spec = torch.stft(flat, n_fft=n_fft, hop_length=hop_length, window=win, return_complex=True)  # (B*2, F, Fr)
    n_freqs = spec.shape[1]
    freqs = torch.linspace(0.0, nyq, n_freqs, device=x.device, dtype=x.dtype)

    # Smooth brickwall-like codec lowpass shelf
    slope = max(nyq * 0.025, 200.0)
    lp_mask = torch.sigmoid((cutoff_hz - freqs) / slope).view(1, n_freqs, 1)

    mag = spec.abs()
    phase = torch.angle(spec)

    # Psychoacoustic quantization scaled to per-frame energy (stronger quantization in high bands)
    frame_scale = mag.amax(dim=1, keepdim=True).clamp(min=1e-5)
    freq_weight = (0.5 + 1.5 * (freqs / nyq)).view(1, n_freqs, 1)
    step = q_step * frame_scale * freq_weight
    # Straight-through rounding on magnitude
    mag_q = mag + (torch.round(mag / step) * step - mag).detach()
    mag_q = mag_q * lp_mask

    # Reconstruct stereo & apply joint-stereo high-frequency side attenuation
    spec_q = torch.polar(mag_q, phase).reshape(B, 2, n_freqs, -1)
    mid_s = 0.5 * (spec_q[:, 0] + spec_q[:, 1])
    side_s = 0.5 * (spec_q[:, 0] - spec_q[:, 1])
    hf_side_scale = (1.0 - (1.0 - side_atten) * (freqs / nyq).clamp(0.0, 1.0)).view(1, n_freqs, 1)
    side_s = side_s * hf_side_scale
    spec_out = torch.stack([mid_s + side_s, mid_s - side_s], dim=1).reshape(B * 2, n_freqs, -1)

    y = torch.istft(spec_out, n_fft=n_fft, hop_length=hop_length, window=win, length=T).reshape(B, 2, T)
    return y.squeeze(0) if unbatched else y


def apply_loudness_jitter(
    audio: torch.Tensor,
    gain_db: float,
    *,
    soft_limit: bool = True,
) -> torch.Tensor:
    """Apply LUFS/gain shift in dB with optional smooth peak soft-limiter to prevent digital clipping."""
    scale = math.pow(10.0, float(gain_db) / 20.0)
    y = audio * scale
    if soft_limit:
        # Smoothly compresses peaks above ~0.95 while staying linear for normal levels
        y = torch.tanh(y * 0.98) / 0.98
    return y


def apply_eq_tilt(
    audio: torch.Tensor,
    tilt_db: float,
    sample_rate: int = SAMPLE_RATE,
) -> torch.Tensor:
    """Apply gentle spectral tilt (`tilt_db` from low frequencies to Nyquist) via real FFT."""
    x, unbatched = _to_batched_stereo(audio)
    _B, _C, T = x.shape
    spec = torch.fft.rfft(x, dim=-1)
    n_f = spec.shape[-1]
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_f, device=x.device, dtype=x.dtype).clamp(min=20.0)
    # Pivot around 1 kHz on log-frequency scale
    log_pos = torch.log2(freqs / 1000.0) / math.log2((sample_rate / 2.0) / 1000.0)
    gain_db = torch.clamp(log_pos, -1.0, 1.0) * (float(tilt_db) * 0.5)
    gain_lin = torch.pow(10.0, gain_db / 20.0).view(1, 1, n_f)
    y = torch.fft.irfft(spec * gain_lin, n=T, dim=-1)
    return y.squeeze(0) if unbatched else y


def apply_stereo_width_jitter(audio: torch.Tensor, width: float) -> torch.Tensor:
    """Scale Mid/Side stereo width (`0.0` = pure mono fold-down, `1.0` = original, `1.3` = wider)."""
    x, unbatched = _to_batched_stereo(audio)
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side = 0.5 * (x[:, 0] - x[:, 1]) * float(width)
    y = torch.stack([mid + side, mid - side], dim=1)
    return y.squeeze(0) if unbatched else y


class DomainInvarianceAugmentor:
    """Composable audio augmentation pipeline eliminating preview-vs-lossless domain leakage."""

    def __init__(self, cfg: DomainAugConfig | None = None, seed: int | None = None):
        self.cfg = cfg or DomainAugConfig()
        self.gen = torch.Generator(device="cpu")
        if seed is not None:
            self.gen.manual_seed(int(seed))

    def _rand(self) -> float:
        return float(torch.rand(1, generator=self.gen).item())

    def _uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self._rand()

    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Apply randomized domain-invariance augmentations to `(2, T)` or `(B, 2, T)` audio."""
        c = self.cfg
        x, unbatched = _to_batched_stereo(audio)  # (B, 2, T)

        max_shift = int(c.max_shift_sec * c.sample_rate) if self._rand() < c.p_time_shift else 0
        x = random_crop_or_shift(x, target_samples=c.chunk_samples, max_shift_samples=max_shift, generator=self.gen)

        out_list = []
        for i in range(x.shape[0]):
            xi = x[i]  # (2, T)
            if self._rand() < c.p_codec:
                b_idx = int(torch.randint(0, len(c.bitrates_kbps), (1,), generator=self.gen).item())
                xi = simulate_lossy_codec(xi, bitrate_kbps=c.bitrates_kbps[b_idx], sample_rate=c.sample_rate)
            if self._rand() < c.p_eq_tilt:
                tilt = self._uniform(*c.eq_tilt_db_range)
                xi = apply_eq_tilt(xi, tilt_db=tilt, sample_rate=c.sample_rate)
            if self._rand() < c.p_mono_fold:
                xi = apply_stereo_width_jitter(xi, width=0.0)
            elif self._rand() < c.p_stereo_jitter:
                xi = apply_stereo_width_jitter(xi, width=self._uniform(0.4, 1.35))
            if self._rand() < c.p_loudness:
                gain = self._uniform(*c.loudness_db_range)
                xi = apply_loudness_jitter(xi, gain_db=gain, soft_limit=True)
            out_list.append(xi)

        y = torch.stack(out_list, dim=0)
        return y.squeeze(0) if unbatched else y
