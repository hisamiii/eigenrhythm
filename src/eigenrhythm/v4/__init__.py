"""EigenRhythm V4 acoustic front-end upgrades (Exp 4c).

Exports:
  - `DualRes32kStereoStem`: 32 kHz stereo dual-resolution (`n_fft=512` + `4096`) Mid/Side STFT stem
    with independent per-block LayerNorm (`P7-03` mono/stereo invariance) and XLA static-shape safety.
  - `rms_normalize_tanh` / `rms_normalize_tanh_torch`: single-pass `-16 dBFS` RMS normalization
    with C1-smooth tanh soft-limiting and silence (`rms < 1e-8`) NaN safety.
"""

from eigenrhythm.v4.dual_res_stem import (
    DEFAULT_HOP_LENGTH_32K,
    DEFAULT_N_FFT_LONG,
    DEFAULT_N_FFT_SHORT,
    DEFAULT_SAMPLE_RATE_32K,
    DualRes32kStereoStem,
    DualResStemConfig,
    compute_cqt_adjacent_semitone_cosines,
)
from eigenrhythm.v4.rms_norm import (
    DEFAULT_LIMITER_CEILING,
    DEFAULT_LIMITER_KNEE,
    DEFAULT_RMS_TARGET_DBFS,
    DEFAULT_SILENCE_RMS_FLOOR,
    dbfs_to_linear,
    linear_to_dbfs,
    rms_normalize_tanh,
    rms_normalize_tanh_torch,
)

__all__ = [
    "DEFAULT_HOP_LENGTH_32K",
    "DEFAULT_LIMITER_CEILING",
    "DEFAULT_LIMITER_KNEE",
    "DEFAULT_N_FFT_LONG",
    "DEFAULT_N_FFT_SHORT",
    "DEFAULT_RMS_TARGET_DBFS",
    "DEFAULT_SAMPLE_RATE_32K",
    "DEFAULT_SILENCE_RMS_FLOOR",
    "DualRes32kStereoStem",
    "DualResStemConfig",
    "compute_cqt_adjacent_semitone_cosines",
    "dbfs_to_linear",
    "linear_to_dbfs",
    "rms_normalize_tanh",
    "rms_normalize_tanh_torch",
]
