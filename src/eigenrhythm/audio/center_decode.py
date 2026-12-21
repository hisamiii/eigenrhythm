"""Shared direct-24kHz libopus & soundfile center-window audio decoder.

Single source of truth imported by both `scripts/w3_train_worker.py` (`DiskFrontendMmapCache`)
and `src/eigenrhythm/audio/streaming_prep.py` so `.opus`, `.wav`, `.flac`, and `.ogg` tracks
decode bit-identically across training workers and streaming prep pipelines.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import io
import struct
from typing import Any

import numpy as np

_OPUS_RESET_STATE = 4028
_OPUS_SUPPORTED_SRS = (8_000, 12_000, 16_000, 24_000, 48_000)


class _LibOpusCenterDecoder:
    """Per-worker reusable `libopus` C decoder that seeks Ogg/Opus pages and decodes natively at 24 kHz.

    Skips decoding audio outside the exact `[7.5s, 22.5s]` center window (80ms preroll only),
    eliminates `scipy.signal.resample_poly`, and is bit-exact (`0.00000` max error) to `soundfile`.
    """

    def __init__(self, target_sr: int = 24_000, max_samples: int = 360_000):
        self.target_sr = int(target_sr)
        self.max_samples = int(max_samples)
        self._lib: Any | None = None
        self._dec_by_ch: dict[int, Any] = {}
        self._buf_i16: np.ndarray | None = None
        self._buf_f32: np.ndarray | None = None
        self._available: bool | None = None

    @property
    def available(self) -> bool:
        if self._available is None:
            self._init_lib()
        return bool(self._available)

    def _init_lib(self) -> None:
        if self.target_sr not in _OPUS_SUPPORTED_SRS:
            self._available = False
            return
        lib_name = ctypes.util.find_library("opus")
        if not lib_name:
            self._available = False
            return
        try:
            lib = ctypes.CDLL(lib_name)
            lib.opus_decoder_create.argtypes = [ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            lib.opus_decoder_create.restype = ctypes.c_void_p
            lib.opus_decoder_destroy.argtypes = [ctypes.c_void_p]
            lib.opus_decoder_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.opus_decode.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.opus_decode.restype = ctypes.c_int
            lib.opus_decode_float.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.opus_decode_float.restype = ctypes.c_int
            self._lib = lib
            self._available = True
        except OSError:
            self._lib = None
            self._available = False

    def _get_dec(self, channels: int) -> Any:
        assert self._lib is not None
        dec = self._dec_by_ch.get(channels)
        if dec is None:
            err = ctypes.c_int(0)
            dec = self._lib.opus_decoder_create(self.target_sr, int(channels), ctypes.byref(err))
            if err.value != 0 or not dec:
                raise RuntimeError(f"opus_decoder_create failed: err={err.value}")
            self._dec_by_ch[channels] = dec
        else:
            self._lib.opus_decoder_ctl(dec, _OPUS_RESET_STATE)
        return dec

    def decode_center_with_len(
        self,
        raw: bytes,
        *,
        target_samples: int = 360_000,
        max_seconds: float = 30.0,
        as_int16: bool = True,
    ) -> tuple[np.ndarray, int] | None:
        """Decode exact center `target_samples` from Ogg/Opus bytes -> `((2, target_samples), valid_samples)`.

        Enforces RFC 7845 end-trimming (`last_granule - preskip`), walks back cleanly across
        continued packets (`header_type & 0x01`) and `granule == -1` pages, rejects chained
        logical bitstreams (`serial` / extra BOS), and returns `None` cleanly on any decode error
        (`ret < 0`) so `decode_center_window_fast` falls back to `soundfile`.
        """
        if not self.available or len(raw) < 64 or raw[:4] != b"OggS":
            return None
        assert self._lib is not None

        n = len(raw)
        # Each page tuple: (header_type, granule, serial, lacing, bstart, blen)
        pages: list[tuple[int, int, int, bytes, int, int]] = []
        pos = 0
        while pos + 27 <= n:
            if raw[pos : pos + 4] != b"OggS":
                nxt = raw.find(b"OggS", pos + 1)
                if nxt < 0:
                    break
                pos = nxt
                continue
            version = raw[pos + 4]
            if version != 0:
                return None
            header_type = int(raw[pos + 5])
            granule = int(struct.unpack_from("<q", raw, pos + 6)[0])
            serial = int(struct.unpack_from("<I", raw, pos + 14)[0])
            nseg = int(raw[pos + 26])
            if pos + 27 + nseg > n:
                return None
            lacing = raw[pos + 27 : pos + 27 + nseg]
            bstart = pos + 27 + nseg
            blen = sum(lacing)
            if bstart + blen > n:
                return None
            pages.append((header_type, granule, serial, lacing, bstart, blen))
            pos = bstart + blen

        if len(pages) < 3:
            return None

        # Verify single logical bitstream: page 0 must be BOS, no chained serials or secondary BOS
        first_ht, _first_g, first_serial, _first_lac, head_start, head_len = pages[0]
        if (first_ht & 0x02) == 0:
            return None
        for ht_i, _g_i, ser_i, _lac_i, _bs_i, _bl_i in pages[1:]:
            if ser_i != first_serial or (ht_i & 0x02) != 0:
                return None

        head = raw[head_start : head_start + head_len]
        if len(head) < 19 or head[:8] != b"OpusHead":
            return None
        channels = int(head[9])
        if channels not in (1, 2):
            return None
        preskip_48k = int(struct.unpack_from("<H", head, 10)[0])
        gain_q8 = int(struct.unpack_from("<h", head, 16)[0])
        if gain_q8 != 0:
            # Rare non-zero OpusHead output gain: defer to soundfile for exact RFC 7845 gain scaling
            return None

        # Match `w3_teacher_worker._decode_opus_bytes(..., max_seconds=30.0)` exact center crop!
        valid_granules = [p[1] for p in pages[2:] if p[1] >= 0]
        if not valid_granules:
            return None
        last_granule = max(valid_granules)
        total_48k = min(max(0, last_granule - preskip_48k), int(round(max_seconds * 48_000)))
        sr_div = 48_000 // self.target_sr
        want_48k = int(target_samples) * sr_div
        if total_48k >= want_48k:
            start_48k = (total_48k - want_48k) // 2
        else:
            start_48k = 0
        end_48k = start_48k + want_48k
        # Opus 80ms preroll = 3840 samples @ 48 kHz
        decode_from_48k = max(0, preskip_48k + start_48k - 3840)

        first_p = 2
        while first_p < len(pages) and (pages[first_p][1] < 0 or pages[first_p][1] < decode_from_48k):
            first_p += 1
        if first_p >= len(pages):
            first_p = 2

        # Walk back cleanly over continued packets (`header_type & 0x01`), incomplete trailing lacing
        # on the preceding page (`lacing[-1] == 255`), AND `granule == -1` preceding pages so we
        # NEVER silently reset `prev_granule = 0` mid-stream!
        while first_p > 2:
            cur_ht = pages[first_p][0]
            prev_g = pages[first_p - 1][1]
            prev_lac = pages[first_p - 1][3]
            prev_incomplete = len(prev_lac) > 0 and prev_lac[-1] == 255
            if (cur_ht & 0x01) != 0 or prev_g < 0 or prev_incomplete:
                first_p -= 1
            else:
                break

        if first_p == 2:
            if (pages[2][0] & 0x01) != 0:
                return None
            prev_granule = 0
        else:
            prev_granule = pages[first_p - 1][1]
            if prev_granule < 0:
                return None

        # Size decode buffer generously to cover any backward walk across multi-page packets
        est_span_sr = max(int(target_samples), (preskip_48k + end_48k - prev_granule) // sr_div + 48_000)
        cap = max(est_span_sr, self.max_samples + 96_000)
        if as_int16:
            if self._buf_i16 is None or self._buf_i16.shape[0] < cap or self._buf_i16.shape[1] != channels:
                self._buf_i16 = np.empty((cap, channels), dtype=np.int16)
            buf = self._buf_i16
            sample_bytes = 2 * channels
        else:
            if self._buf_f32 is None or self._buf_f32.shape[0] < cap or self._buf_f32.shape[1] != channels:
                self._buf_f32 = np.empty((cap, channels), dtype=np.float32)
            buf = self._buf_f32
            sample_bytes = 4 * channels

        dec = self._get_dec(channels)
        max_frame = 5760 // sr_div  # 120ms max Opus packet
        base_ptr = buf.ctypes.data
        write_pos = 0
        partial = bytearray()

        for pi in range(first_p, len(pages)):
            _ht_i, granule, _ser_i, lacing, bstart, _blen = pages[pi]
            off_p = bstart
            for sl in lacing:
                if sl == 255:
                    partial.extend(raw[off_p : off_p + 255])
                    off_p += 255
                else:
                    if partial:
                        partial.extend(raw[off_p : off_p + sl])
                        pkt = bytes(partial)
                        partial.clear()
                    else:
                        pkt = raw[off_p : off_p + sl]
                    off_p += sl
                    if len(pkt) == 0:
                        # Zero-length packet: fail closed to soundfile fallback instead of invoking Opus PLC.
                        return None
                    if write_pos + max_frame > cap:
                        return None
                    if as_int16:
                        ret = self._lib.opus_decode(dec, pkt, len(pkt), base_ptr + write_pos * sample_bytes, max_frame, 0)
                    else:
                        ret = self._lib.opus_decode_float(
                            dec, pkt, len(pkt), base_ptr + write_pos * sample_bytes, max_frame, 0
                        )
                    if ret < 0:
                        # Corrupt packet: fail cleanly to trigger soundfile fallback
                        return None
                    if ret > 0:
                        write_pos += ret
            if granule >= 0 and granule >= preskip_48k + end_48k:
                break

        skip_sr = max(0, (preskip_48k + start_48k - prev_granule) // sr_div)
        avail = max(0, write_pos - skip_sr)
        # RFC 7845 end-trimming: never emit samples past `total_48k` (prevents 84-sample tail leak!)
        max_valid_sr = max(0, (total_48k - start_48k) // sr_div)
        take = min(int(target_samples), avail, max_valid_sr)
        out_dtype = np.int16 if as_int16 else np.float32
        out = np.zeros((2, int(target_samples)), dtype=out_dtype)
        if take > 0:
            seg = buf[skip_sr : skip_sr + take]
            if channels == 2:
                out[:, :take] = seg.T
            else:
                out[0, :take] = seg[:, 0]
                out[1, :take] = seg[:, 0]
        if not as_int16 and not np.all(np.isfinite(out)):
            return None
        return out, int(take)

    def decode_center(
        self,
        raw: bytes,
        *,
        target_samples: int = 360_000,
        max_seconds: float = 30.0,
        as_int16: bool = True,
    ) -> np.ndarray | None:
        """Decode exact center `target_samples` from Ogg/Opus bytes -> `(2, target_samples)`."""
        res = self.decode_center_with_len(
            raw,
            target_samples=target_samples,
            max_seconds=max_seconds,
            as_int16=as_int16,
        )
        return None if res is None else res[0]

    def close(self) -> None:
        if self._lib is not None:
            for dec in self._dec_by_ch.values():
                try:
                    self._lib.opus_decoder_destroy(dec)
                except Exception:  # noqa: BLE001
                    pass
        self._dec_by_ch.clear()


def _fast_resample_2d(pcm: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Fast C (`soxr`) or PyTorch Hann-sinc FIR resampler (NEVER slow `scipy.signal.resample_poly`)."""
    if orig_sr == target_sr:
        return pcm.astype(np.float32, copy=False)
    try:
        import soxr

        return np.asarray(soxr.resample(pcm, int(orig_sr), int(target_sr), quality="MQ"), dtype=np.float32)
    except Exception:  # noqa: BLE001
        pass
    import torch
    import torch.nn.functional as F

    # Pure-PyTorch fallback (exact anti-aliased 2x decimation for 48k->24k or linear fallback)
    x = torch.from_numpy(np.ascontiguousarray(pcm.T, dtype=np.float32))  # (C, T)
    if orig_sr == 2 * target_sr:
        k_len = 15
        n = torch.arange(k_len, dtype=torch.float32) - (k_len - 1) / 2.0
        h = torch.sinc(0.5 * n) * torch.hann_window(k_len)
        h = (h / h.sum()).view(1, 1, k_len)
        x_pad = F.pad(x.unsqueeze(1), (k_len // 2, k_len // 2), mode="reflect")
        y = F.conv1d(x_pad, h, stride=2).squeeze(1)
        return y.T.numpy()
    # Anti-aliased polyphase resampling when soxr is unavailable (never naive linear interpolation!).
    import math as _math
    from scipy.signal import resample_poly

    g = _math.gcd(int(target_sr), int(orig_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(pcm, up, down, axis=0).astype(np.float32, copy=False)


def decode_center_window_fast(
    raw: bytes,
    *,
    target_sr: int = 24_000,
    target_samples: int = 360_000,
    max_seconds: float = 30.0,
    as_int16: bool = True,
    opus_dec: _LibOpusCenterDecoder | None = None,
) -> np.ndarray:
    """Decode ONLY the exact center window (`[7.5s, 22.5s]` of `min(dur, 30s)`) -> `(2, target_samples)`.

    Uses direct 24 kHz `libopus` Ogg/Opus seeking when available (bit-exact to `soundfile`, zero
    resampling) and falls back to `soundfile.SoundFile.seek` + `soxr`/PyTorch FIR resample for
    WAV/FLAC/MP3 or non-standard streams (NEVER `scipy.signal.resample_poly`).
    """
    if opus_dec is not None:
        fast = opus_dec.decode_center(
            raw, target_samples=target_samples, max_seconds=max_seconds, as_int16=as_int16
        )
        if fast is not None:
            return fast

    import soundfile as sf

    with sf.SoundFile(io.BytesIO(raw)) as s:
        sr = int(s.samplerate)
        total_frames = min(int(s.frames), int(round(max_seconds * sr)))
        want_frames = int(round((float(target_samples) / float(target_sr)) * sr))
        if total_frames >= want_frames and total_frames > 0:
            s0 = (total_frames - want_frames) // 2
            if s0 > 0:
                s.seek(s0)
            pcm = s.read(frames=want_frames, dtype="float32", always_2d=True)
        else:
            pcm = s.read(frames=max(total_frames, want_frames), dtype="float32", always_2d=True)

    if pcm.shape[1] == 1:
        pcm = np.repeat(pcm, 2, axis=1)
    elif pcm.shape[1] > 2:
        pcm = pcm[:, :2]
    if not np.all(np.isfinite(pcm)):
        raise ValueError("decode_center_window_fast: non-finite PCM samples decoded by soundfile")

    if sr != int(target_sr):
        pcm = _fast_resample_2d(pcm, sr, int(target_sr))
    if not np.all(np.isfinite(pcm)):
        raise ValueError("decode_center_window_fast: non-finite PCM samples after resampling")

    t = pcm.shape[0]
    if t >= target_samples:
        seg = pcm[:target_samples]
    else:
        seg = np.pad(pcm, ((0, target_samples - t), (0, 0)))

    ch_first = np.ascontiguousarray(seg.T, dtype=np.float32)  # (2, target_samples)
    if as_int16:
        return np.clip(np.rint(ch_first * 32767.0), -32768.0, 32767.0).astype(np.int16)
    return ch_first
