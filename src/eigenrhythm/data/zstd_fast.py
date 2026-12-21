"""Fast in-process zstd decompression via libzstd.so.1 (zero fork+exec overhead)."""

from __future__ import annotations

import ctypes
import ctypes.util
import subprocess

_ZSTD_CONTENTSIZE_UNKNOWN = (1 << 64) - 1
_ZSTD_CONTENTSIZE_ERROR = (1 << 64) - 2


class _ZstdInBuffer(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


class _ZstdOutBuffer(ctypes.Structure):
    _fields_ = [
        ("dst", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


def _load_libzstd() -> ctypes.CDLL | None:
    lib_name = ctypes.util.find_library("zstd")
    if not lib_name:
        return None
    try:
        lib = ctypes.CDLL(lib_name)
        lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
        lib.ZSTD_decompress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.ZSTD_decompress.restype = ctypes.c_size_t
        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint
        lib.ZSTD_createDStream.argtypes = []
        lib.ZSTD_createDStream.restype = ctypes.c_void_p
        lib.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeDStream.restype = ctypes.c_size_t
        lib.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
        lib.ZSTD_initDStream.restype = ctypes.c_size_t
        lib.ZSTD_decompressStream.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ZstdOutBuffer),
            ctypes.POINTER(_ZstdInBuffer),
        ]
        lib.ZSTD_decompressStream.restype = ctypes.c_size_t
        return lib
    except Exception:
        return None


_LIBZSTD = _load_libzstd()


def decompress_zstd(raw: bytes, *, max_output_bytes: int = 128 * 1024 * 1024) -> bytes:
    """Decompress a zstd frame in-process using libzstd.so.1, with CLI fallback."""
    if not raw:
        return b""
    lib = _LIBZSTD
    if lib is not None:
        src_len = len(raw)
        csize = int(lib.ZSTD_getFrameContentSize(raw, src_len))
        if csize not in (_ZSTD_CONTENTSIZE_UNKNOWN, _ZSTD_CONTENTSIZE_ERROR) and 0 <= csize <= max_output_bytes:
            if csize == 0:
                return b""
            dst = ctypes.create_string_buffer(csize)
            res = int(lib.ZSTD_decompress(dst, csize, raw, src_len))
            if not lib.ZSTD_isError(res):
                return dst.raw[:res]

        # Streaming fallback for frames without known content size
        dstream = lib.ZSTD_createDStream()
        if dstream:
            try:
                lib.ZSTD_initDStream(dstream)
                in_buf = _ZstdInBuffer(ctypes.cast(ctypes.c_char_p(raw), ctypes.c_void_p), src_len, 0)
                chunk_size = 262144
                out_arr = ctypes.create_string_buffer(chunk_size)
                parts: list[bytes] = []
                total = 0
                while in_buf.pos < in_buf.size:
                    out_buf = _ZstdOutBuffer(ctypes.addressof(out_arr), chunk_size, 0)
                    ret = int(lib.ZSTD_decompressStream(dstream, ctypes.byref(out_buf), ctypes.byref(in_buf)))
                    if lib.ZSTD_isError(ret):
                        break
                    if out_buf.pos > 0:
                        total += out_buf.pos
                        if total > max_output_bytes:
                            raise ValueError(f"zstd output exceeded max_output_bytes={max_output_bytes}")
                        parts.append(out_arr.raw[: out_buf.pos])
                    if ret == 0 and in_buf.pos >= in_buf.size:
                        return b"".join(parts)
                if parts:
                    return b"".join(parts)
            finally:
                lib.ZSTD_freeDStream(dstream)

    # Fallback to zstd CLI
    dec = subprocess.run(
        ["zstd", "-dc"],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return dec.stdout if dec.returncode == 0 else b""
