#!/usr/bin/env python3
"""Colab High-RAM CPU streaming harvester for #731 Full-Length (2-5m) Audio.

Designed for `datamaxx-cpu-1` or `datamaxx-cpu-2` (0.26 CU/hr, 10 Gbps NIC) inside a
continuous foreground `colab exec -s <name> --timeout 0` loop (prints <=60s heartbeat).

Key guarantees:
  - Native Python Google Drive API v3 ONLY (resumable upload + MD5/size verification).
  - Full-length audio ONLY (`min_duration_s >= 45.0`, NEVER crops to 30s!).
  - Streams `fma_full.zip` via HTTP byte-range ZIP64 central directory (0 raw 879 GB staging).
  - Streams `mtg-jamendo` `raw_30s/audio/raw_30s_audio-{XX}.tar` via HTTP streaming tarfile.
  - Packs bounded `~5-10 GB` `.tar` shards with `manifest.json` + MD5 sidecar `.tar.json`.
  - Deletes local `.tar` shard IMMEDIATELY after Drive API v3 MD5+size verification.
  - Strict disk ceiling guard (`--min-free-disk-gib`) and `--shard-index / --num-shards`.
  - Idempotent resume from Drive folder `.tar.json` sidecars + local `resume_state.json`.
"""

from __future__ import annotations

import argparse
import bz2
import concurrent.futures
import hashlib
import io
import json
import lzma
import os
import resource
import shutil
import struct
import subprocess
import tarfile
import tempfile
import threading
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import requests

DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
DEFAULT_DRIVE_FOLDER_PATH = "seimei-staging/eigenrhythm/raw_audio_731"
DEFAULT_UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB (multiple of 256 KiB)
DEFAULT_MIN_DURATION_S = 45.0
DEFAULT_MAX_DURATION_S = 900.0
DEFAULT_TARGET_SHARD_GB = 6.0
DEFAULT_MIN_FREE_DISK_GIB = 25.0
DEFAULT_HEARTBEAT_SEC = 60.0

JAMENDO_AUDIO_LOW_BASE = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low"
JAMENDO_AUDIO_HIGH_BASE = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio"

ALLOWED_CC_LICENSE_TOKENS: tuple[str, ...] = (
    "creativecommons.org/publicdomain",
    "creativecommons.org/licenses/by/",
    "creativecommons.org/licenses/by-sa/",
    "creativecommons.org/licenses/by-nc/",
    "creativecommons.org/licenses/by-nc-sa/",
    "creativecommons.org/licenses/by-nd/",
    "creativecommons.org/licenses/by-nc-nd/",
)

FORBIDDEN_FFMPEG_TRUNCATION_FLAGS: frozenset[str] = frozenset(
    {"-t", "-to", "-ss", "-frames", "-frames:a", "-aframes"}
)


def md5_and_sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> tuple[str, str, int]:
    """Compute (md5_hex, sha256_hex, n_bytes) in bounded RAM."""
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            md5.update(buf)
            sha.update(buf)
            total += len(buf)
    return md5.hexdigest(), sha.hexdigest(), total


def free_disk_gib(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024.0**3)


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def check_disk_guard(path: Path, min_free_gib: float) -> tuple[bool, float]:
    """Return (ok, free_gib). False means disk headroom dropped below safety floor."""
    free = free_disk_gib(path)
    return free >= min_free_gib, free


_ENCODER_CACHE: dict[tuple[str, str], bool] = {}


def ffmpeg_has_encoder(encoder_name: str, *, ffmpeg_bin: str = "ffmpeg") -> bool:
    """Return True if the given encoder name is compiled into ffmpeg (cached)."""
    key = (ffmpeg_bin, encoder_name)
    if key in _ENCODER_CACHE:
        return _ENCODER_CACHE[key]
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        ok = False
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1] == encoder_name:
                    ok = True
                    break
        _ENCODER_CACHE[key] = ok
        return ok
    except Exception:
        return False


def build_ffmpeg_cmd(
    in_path: Path,
    out_path: Path,
    *,
    samplerate: int = 24000,
    channels: int = 2,
    opus_bitrate: str = "64k",
    opus_complexity: int = 10,
    codec: str = "libopus",
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build full-length transcode command (STRICTLY ZERO duration-cropping flags)."""
    if codec == "libopus":
        enc_args = [
            "-c:a",
            "libopus",
            "-b:a",
            str(opus_bitrate),
            "-vbr",
            "on",
            "-compression_level",
            str(int(opus_complexity)),
            "-application",
            "audio",
        ]
    elif codec == "flac":
        enc_args = ["-c:a", "flac", "-compression_level", "5"]
    elif codec == "opus":
        enc_args = ["-c:a", "opus", "-strict", "-2", "-b:a", str(opus_bitrate)]
    else:
        raise ValueError(f"unsupported codec: {codec}")
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(in_path),
        "-vn",
        "-ar",
        str(int(samplerate)),
        "-ac",
        str(int(channels)),
        *enc_args,
        str(out_path),
    ]
    for tok in cmd:
        if tok in FORBIDDEN_FFMPEG_TRUNCATION_FLAGS:
            raise ValueError(f"forbidden truncation flag in ffmpeg cmd: {tok}")
    if any("atrim" in str(tok).lower() for tok in cmd):
        raise ValueError("forbidden atrim filter in ffmpeg cmd")
    return cmd


def _transcode_via_soundfile_opus(
    in_path: Path,
    out_path: Path,
    *,
    samplerate: int = 48000,
    channels: int = 2,
    compression_level: float = 0.85,
) -> tuple[bool, str]:
    """Fallback 48kHz stereo OGG/OPUS encode via libsndfile when ffmpeg lacks libopus (Opus RFC 6716 is 48kHz native)."""
    import numpy as np
    import soundfile as sf

    tmp_wav = out_path.with_suffix(".tmp.wav")
    try:
        dec_cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(in_path),
            "-vn",
            "-ar",
            str(int(samplerate)),
            "-ac",
            str(int(channels)),
            "-f",
            "wav",
            "-c:a",
            "pcm_f32le",
            str(tmp_wav),
        ]
        for tok in dec_cmd:
            if tok in FORBIDDEN_FFMPEG_TRUNCATION_FLAGS:
                raise ValueError(f"forbidden truncation flag in ffmpeg cmd: {tok}")
        res = subprocess.run(dec_cmd, capture_output=True, text=True, check=False, timeout=180)
        if res.returncode != 0 or not tmp_wav.is_file():
            return False, res.stderr.strip()[:200]
        data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        if not np.all(np.isfinite(data)):
            return False, "non-finite samples after decode"
        sf.write(
            str(out_path),
            data,
            int(sr),
            format="OGG",
            subtype="OPUS",
            compression_level=float(compression_level),
        )
        return True, ""
    except Exception as exc:
        return False, str(exc)[:200]
    finally:
        tmp_wav.unlink(missing_ok=True)


def probe_audio_duration(path: Path, *, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    """Probe exact duration/codec/samplerate/channels via ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,duration:format=duration",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({res.returncode}): {res.stderr.strip()[:200]}")
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    st = streams[0] if streams else {}
    fmt = data.get("format") or {}
    dur_raw = st.get("duration") or fmt.get("duration")
    dur = float(dur_raw) if dur_raw not in (None, "N/A", "") else 0.0
    sr = int(st["sample_rate"]) if st.get("sample_rate") else 0
    ch = int(st["channels"]) if st.get("channels") else 0
    codec = str(st.get("codec_name") or "")
    return {"duration_s": dur, "samplerate": sr, "channels": ch, "codec": codec}


def verify_and_transcode_audio(
    in_path: Path,
    out_dir: Path,
    stem: str,
    *,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
    preserve_codec: bool = False,
    samplerate: int = 48000,
    channels: int = 2,
    opus_bitrate: str = "64k",
    opus_complexity: int = 10,
    truncation_tol_s: float = 2.0,
) -> tuple[Path | None, dict[str, Any], str]:
    """Verify full-length duration and optionally transcode to 48kHz stereo OGG/OPUS (Opus RFC 6716 native rate).

    Downstream 24kHz consumers resample at decode time; requesting a non-48kHz Opus rate fails closed
    instead of silently auto-resampling to 48kHz.
    Returns (output_path_or_none, audio_meta, status) where status in
    {'ok', 'skip_short', 'skip_long', 'err_probe', 'err_transcode', 'err_truncated', 'err_samplerate'}.
    """
    if (not preserve_codec) and int(samplerate) != 48000:
        raise ValueError(
            f"Opus (RFC 6716) only supports 48000 Hz output, got samplerate={samplerate}. "
            "Use samplerate=48000 and resample to 24000 Hz at decode time."
        )
    try:
        in_meta = probe_audio_duration(in_path)
    except Exception as exc:
        return None, {"error": str(exc)[:200]}, "err_probe"

    in_dur = float(in_meta["duration_s"])
    if in_dur < min_duration_s:
        return None, {"duration_s": round(in_dur, 3), "min_duration_s": min_duration_s}, "skip_short"
    if in_dur > max_duration_s:
        return None, {"duration_s": round(in_dur, 3), "max_duration_s": max_duration_s}, "skip_long"

    out_dir.mkdir(parents=True, exist_ok=True)
    if preserve_codec:
        ext = in_path.suffix.lower() or ".bin"
        out_path = out_dir / f"{stem}{ext}"
        shutil.copy2(in_path, out_path)
        out_meta = in_meta
    else:
        out_path = out_dir / f"{stem}.opus"
        if ffmpeg_has_encoder("libopus"):
            cmd = build_ffmpeg_cmd(
                in_path,
                out_path,
                samplerate=samplerate,
                channels=channels,
                opus_bitrate=opus_bitrate,
                opus_complexity=opus_complexity,
                codec="libopus",
            )
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
            ok_enc = res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0
            err_enc = res.stderr.strip()[:200]
        else:
            ok_enc, err_enc = _transcode_via_soundfile_opus(
                in_path,
                out_path,
                samplerate=samplerate,
                channels=channels,
            )
            ok_enc = ok_enc and out_path.is_file() and out_path.stat().st_size > 0
        if not ok_enc:
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            return None, {"error": err_enc}, "err_transcode"
        try:
            out_meta = probe_audio_duration(out_path)
        except Exception as exc:
            out_path.unlink(missing_ok=True)
            return None, {"error": str(exc)[:200]}, "err_probe"

    out_dur = float(out_meta["duration_s"])
    if out_dur < min_duration_s or (in_dur - out_dur) > truncation_tol_s:
        out_path.unlink(missing_ok=True)
        return (
            None,
            {"in_duration_s": round(in_dur, 3), "out_duration_s": round(out_dur, 3)},
            "err_truncated",
        )

    md5_hex, sha_hex, n_bytes = md5_and_sha256_file(out_path)
    meta = {
        "duration_s": round(out_dur, 3),
        "in_duration_s": round(in_dur, 3),
        "samplerate": int(out_meta["samplerate"]),
        "channels": int(out_meta["channels"]),
        "codec": str(out_meta["codec"]),
        "bytes": int(n_bytes),
        "md5": md5_hex,
        "sha256": sha_hex,
        "arcname": out_path.name,
        "cropped_to_30s": False,
    }
    return out_path, meta, "ok"


def _load_drive_access_token(
    *,
    token_file: Path | None = None,
    sa_file: Path | None = None,
) -> tuple[str, Callable[[], str]]:
    """Load OAuth2/service-account Drive API v3 credentials strictly from a local file path."""
    scopes = ["https://www.googleapis.com/auth/drive"]
    if sa_file is not None:
        from google.auth.transport.requests import Request
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_file(str(sa_file), scopes=scopes)
        creds.refresh(Request())

        def _refresh() -> str:
            if not creds.valid or creds.expired:
                creds.refresh(Request())
            return str(creds.token)

        return str(creds.token), _refresh

    if token_file is not None:
        raw = token_file.read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials

            info = json.loads(raw)
            if "access_token" in info and "refresh_token" not in info and "client_id" not in info:
                tok = str(info["access_token"]).strip()
                return tok, (lambda: tok)
            eff_scopes = info.get("scopes") or scopes
            creds = Credentials.from_authorized_user_info(info, scopes=eff_scopes)
            if not creds.valid:
                creds.refresh(Request())

            def _refresh_u() -> str:
                if not creds.valid or creds.expired:
                    creds.refresh(Request())
                return str(creds.token)

            return str(creds.token), _refresh_u
        return raw, (lambda: raw)

    raise ValueError("Provide --drive-token-file or --drive-sa-file for Google Drive API v3.")


class DriveV3Client:
    """Pure Python Google Drive API v3 client with resumable upload + MD5 verification."""

    def __init__(
        self,
        token_provider: Callable[[], str],
        *,
        session: requests.Session | None = None,
        chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
        max_retries: int = 5,
    ) -> None:
        if chunk_bytes <= 0 or chunk_bytes % (256 * 1024) != 0:
            raise ValueError("chunk_bytes must be a positive multiple of 256 KiB")
        self._token_provider = token_provider
        self._sess = session or requests.Session()
        self.chunk_bytes = chunk_bytes
        self.max_retries = max_retries

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self._token_provider()}"}
        if extra:
            h.update(extra)
        return h

    def _request_with_retry(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        # w2_audit_er_16 F1: pop caller headers ONCE outside retry loop so retries preserve X-Upload-* headers
        extra_headers = kwargs.pop("headers", None)
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                hdrs = self._headers(extra_headers)
                resp = self._sess.request(method, url, headers=hdrs, timeout=180, **kwargs)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(2.0**attempt, 30.0))
                    continue
                return resp
            except Exception as exc:
                last_exc = exc
                time.sleep(min(2.0**attempt, 30.0))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Drive API {method} {url} failed after {self.max_retries} retries")

    def ensure_folder_path(self, folder_path: str) -> str:
        """Resolve or create nested Drive folder path, returning leaf folder ID."""
        parent_id = "root"
        parts = [p.strip() for p in folder_path.strip("/").split("/") if p.strip()]
        for part in parts:
            escaped = part.replace("'", "\\'")
            q = (
                f"name='{escaped}' and '{parent_id}' in parents "
                "and mimeType='application/vnd.google-apps.folder' and trashed=false"
            )
            resp = self._request_with_retry(
                "GET",
                f"{DRIVE_API_BASE}/files",
                params={"q": q, "fields": "files(id,name)", "pageSize": 10},
            )
            resp.raise_for_status()
            files = resp.json().get("files") or []
            if files:
                parent_id = str(files[0]["id"])
                continue
            create_resp = self._request_with_retry(
                "POST",
                f"{DRIVE_API_BASE}/files",
                params={"fields": "id,name"},
                json={
                    "name": part,
                    "mimeType": "application/vnd.google-apps.folder",
                    "parents": [parent_id],
                },
            )
            create_resp.raise_for_status()
            parent_id = str(create_resp.json()["id"])
        return parent_id

    def list_files(self, folder_id: str, *, suffix: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": f"'{folder_id}' in parents and trashed=false",
                "fields": "nextPageToken,files(id,name,size,md5Checksum)",
                "pageSize": 1000,
            }
            if page_token:
                params["pageToken"] = page_token
            resp = self._request_with_retry("GET", f"{DRIVE_API_BASE}/files", params=params)
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("files") or []:
                if suffix is None or str(item.get("name", "")).endswith(suffix):
                    out.append(item)
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return out

    def download_bytes(self, file_id: str) -> bytes:
        resp = self._request_with_retry(
            "GET",
            f"{DRIVE_API_BASE}/files/{file_id}",
            params={"alt": "media"},
        )
        resp.raise_for_status()
        return resp.content

    def upload_file_verified(
        self,
        local_path: Path,
        folder_id: str,
        *,
        remote_name: str | None = None,
        mime_type: str = "application/x-tar",
    ) -> dict[str, Any]:
        """Resumable upload to Drive API v3 and fail-closed MD5 + size verification."""
        if not local_path.is_file():
            raise FileNotFoundError(f"cannot upload missing shard: {local_path}")
        local_md5, local_sha256, local_size = md5_and_sha256_file(local_path)
        name = remote_name or local_path.name

        # 1. Initiate resumable session
        init_resp = self._request_with_retry(
            "POST",
            f"{DRIVE_UPLOAD_BASE}/files",
            params={"uploadType": "resumable", "fields": "id,name,size,md5Checksum"},
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(local_size),
            },
            json={"name": name, "parents": [folder_id]},
        )
        init_resp.raise_for_status()
        upload_url = init_resp.headers.get("Location")
        if not upload_url:
            raise RuntimeError("Drive API v3 did not return resumable upload Location header")

        # 2. Stream chunks
        uploaded = 0
        final_meta: dict[str, Any] | None = None
        with local_path.open("rb") as f:
            while uploaded < local_size or local_size == 0:
                chunk = f.read(self.chunk_bytes)
                chunk_len = len(chunk)
                if local_size == 0:
                    crange = "bytes */0"
                else:
                    end_b = uploaded + chunk_len - 1
                    crange = f"bytes {uploaded}-{end_b}/{local_size}"
                put_resp = None
                for attempt in range(self.max_retries):
                    try:
                        put_resp = self._sess.put(
                            upload_url,
                            headers={
                                "Content-Type": mime_type,
                                "Content-Length": str(chunk_len),
                                "Content-Range": crange,
                            },
                            data=chunk,
                            timeout=300,
                        )
                        if put_resp.status_code in (200, 201, 308):
                            break
                        if put_resp.status_code in (429, 500, 502, 503, 504):
                            time.sleep(min(2.0**attempt, 30.0))
                            continue
                        put_resp.raise_for_status()
                    except Exception:
                        if attempt + 1 >= self.max_retries:
                            raise
                        time.sleep(min(2.0**attempt, 30.0))
                assert put_resp is not None
                if put_resp.status_code in (200, 201):
                    final_meta = put_resp.json()
                    break
                if put_resp.status_code == 308:
                    uploaded += chunk_len
                    continue
                put_resp.raise_for_status()

        if final_meta is None:
            raise RuntimeError(f"Drive resumable upload did not complete for {name}")

        # 3. Verify remote MD5 & size strictly
        remote_md5 = str(final_meta.get("md5Checksum") or "").lower()
        remote_size = int(final_meta.get("size") or -1)
        if remote_size != local_size:
            raise RuntimeError(
                f"FAIL-CLOSED DRIVE SIZE MISMATCH for {name}: local={local_size} remote={remote_size}"
            )
        if not remote_md5 or remote_md5 != local_md5:
            raise RuntimeError(
                f"FAIL-CLOSED DRIVE MD5 MISMATCH for {name}: local={local_md5} remote={remote_md5}"
            )
        return {
            "id": str(final_meta["id"]),
            "name": name,
            "size": local_size,
            "md5": local_md5,
            "sha256": local_sha256,
            "verified": True,
        }


class HttpRangeRemoteZip:
    """Lightweight ZIP/ZIP64 reader using HTTP Range requests (zero full-zip disk staging)."""

    def __init__(self, url: str, *, session: requests.Session | None = None) -> None:
        self.url = url
        self._base_sess = session
        self._local = threading.local()
        sess = self._get_session()
        h = sess.head(url, allow_redirects=True, timeout=30)
        h.raise_for_status()
        accept = str(h.headers.get("Accept-Ranges", "")).lower()
        if "bytes" not in accept:
            raise RuntimeError(f"Server does not advertise Accept-Ranges: bytes for {url}")
        self.size = int(h.headers["Content-Length"])
        self._index: dict[str, tuple[int, int, int, int]] = {}  # name -> (method, comp_size, uncomp_size, lfh_off)
        self._parse_central_directory()

    def _get_session(self) -> requests.Session:
        if self._base_sess is not None:
            return self._base_sess
        s = getattr(self._local, "sess", None)
        if s is None:
            s = requests.Session()
            self._local.sess = s
        return s

    def _get_range(self, start: int, end: int) -> bytes:
        sess = self._get_session()
        for attempt in range(5):
            try:
                resp = sess.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=120,
                )
                if resp.status_code in (200, 206):
                    return resp.content
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(2.0**attempt, 16.0))
                    continue
                resp.raise_for_status()
            except Exception:
                if attempt + 1 >= 5:
                    raise
                time.sleep(min(2.0**attempt, 16.0))
        raise RuntimeError(f"Range fetch failed after retries: {start}-{end}")

    def _parse_central_directory(self) -> None:
        tail_len = min(self.size, 65536 + 1024)
        tail = self._get_range(self.size - tail_len, self.size - 1)
        eocd_pos = tail.rfind(b"PK\x05\x06")
        if eocd_pos < 0:
            raise RuntimeError("ZIP EOCD signature not found")
        _sig, _disk, _cd_disk, _n_disk, _n_tot, cd_size, cd_off, _cmt = struct.unpack_from(
            "<4sHHHHIIH", tail, eocd_pos
        )
        if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
            loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
            if loc_pos < 0:
                raise RuntimeError("ZIP64 EOCD locator not found")
            _lsig, _ldisk, z64_off, _ltot = struct.unpack_from("<4sIQI", tail, loc_pos)
            z64 = self._get_range(z64_off, z64_off + 55)
            _zsig, _zsz, _vm, _vn, _d1, _d2, _nd, _nt, cd_size, cd_off = struct.unpack_from(
                "<4sQHHIIQQQQ", z64, 0
            )

        cd_data = self._get_range(cd_off, cd_off + cd_size - 1)
        pos = 0
        end = len(cd_data)
        while pos + 46 <= end:
            if cd_data[pos : pos + 4] != b"PK\x01\x02":
                break
            (
                _sig,
                _vm,
                _vn,
                _flag,
                method,
                _mt,
                _md,
                _crc,
                comp_sz,
                uncomp_sz,
                fn_len,
                ex_len,
                cm_len,
                _ds,
                _ia,
                _ea,
                lfh_off,
            ) = struct.unpack_from("<4sHHHHHHIIIHHHHHII", cd_data, pos)
            name = cd_data[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
            extra = cd_data[pos + 46 + fn_len : pos + 46 + fn_len + ex_len]
            if comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF or lfh_off == 0xFFFFFFFF:
                ep = 0
                while ep + 4 <= len(extra):
                    hid, hsz = struct.unpack_from("<HH", extra, ep)
                    eb = extra[ep + 4 : ep + 4 + hsz]
                    ep += 4 + hsz
                    if hid == 0x0001:
                        off = 0
                        if uncomp_sz == 0xFFFFFFFF and off + 8 <= len(eb):
                            uncomp_sz = struct.unpack_from("<Q", eb, off)[0]
                            off += 8
                        if comp_sz == 0xFFFFFFFF and off + 8 <= len(eb):
                            comp_sz = struct.unpack_from("<Q", eb, off)[0]
                            off += 8
                        if lfh_off == 0xFFFFFFFF and off + 8 <= len(eb):
                            lfh_off = struct.unpack_from("<Q", eb, off)[0]
                        break
            self._index[name] = (method, comp_sz, uncomp_sz, lfh_off)
            pos += 46 + fn_len + ex_len + cm_len

    def has_member(self, name: str) -> bool:
        return name in self._index

    def read_member(self, name: str) -> bytes:
        method, comp_sz, _uncomp_sz, lfh_off = self._index[name]
        lfh = self._get_range(lfh_off, lfh_off + 29)
        if lfh[:4] != b"PK\x03\x04":
            raise RuntimeError(f"bad local file header for {name}")
        fn_len, ex_len = struct.unpack_from("<HH", lfh, 26)
        data_start = lfh_off + 30 + fn_len + ex_len
        raw = self._get_range(data_start, data_start + comp_sz - 1) if comp_sz > 0 else b""
        if method == 0:
            return raw
        if method == 8:
            return zlib.decompress(raw, -zlib.MAX_WBITS)
        if method == 12:
            return bz2.decompress(raw)
        if method == 14:
            return lzma.decompress(raw)
        raise ValueError(f"unsupported ZIP compression method {method} for {name}")


@dataclass
class HarvesterStats:
    tracks_ok: int = 0
    tracks_skip_short: int = 0
    tracks_skip_long: int = 0
    tracks_skip_resume: int = 0
    tracks_err: int = 0
    shards_uploaded: int = 0
    bytes_packed: int = 0
    bytes_uploaded: int = 0
    started_at: float = field(default_factory=time.monotonic)


class DailyUploadCapReached(RuntimeError):
    """Raised cleanly when uploaded bytes reach --max-upload-gb safety ceiling."""


class ShardPacker:
    """Packs full-length audio files into bounded `.tar` shards with MD5-verified Drive upload.

    Deletes each local `.tar` immediately after Drive API v3 verifies MD5 + size.
    """

    def __init__(
        self,
        work_dir: Path,
        drive_client: Any,
        drive_folder_id: str,
        *,
        shard_index: int = 0,
        target_shard_bytes: int = int(DEFAULT_TARGET_SHARD_GB * (1024**3)),
        min_free_disk_gib: float = DEFAULT_MIN_FREE_DISK_GIB,
        max_upload_bytes: int = 0,
        resume_state_path: Path | None = None,
        stats: HarvesterStats | None = None,
    ) -> None:
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.drive = drive_client
        self.folder_id = drive_folder_id
        self.shard_index = int(shard_index)
        self.target_shard_bytes = int(target_shard_bytes)
        self.min_free_disk_gib = float(min_free_disk_gib)
        self.max_upload_bytes = int(max_upload_bytes)
        self.resume_state_path = resume_state_path or (work_dir / f"resume_state_{shard_index:04d}.json")
        self.stats = stats or HarvesterStats()

        self.completed_ids: set[str] = set()
        self.uploaded_shards: list[dict[str, Any]] = []
        self.part_idx: int = 0

        self._cur_tar_path: Path | None = None
        self._cur_tar: tarfile.TarFile | None = None
        self._cur_entries: list[dict[str, Any]] = []
        self._cur_bytes: int = 0
        self._cur_duration_s: float = 0.0
        self._lock = threading.Lock()
        self._seen_in_cur_shard: set[str] = set()

        self._load_local_resume()

    def _load_local_resume(self) -> None:
        if self.resume_state_path.is_file():
            doc = json.loads(self.resume_state_path.read_text(encoding="utf-8"))
            self.completed_ids.update(str(x) for x in doc.get("completed_candidate_ids", []))
            self.uploaded_shards = list(doc.get("uploaded_shards", []))
            self.part_idx = int(doc.get("next_part_idx", len(self.uploaded_shards)))

    def sync_resume_from_drive(self) -> int:
        """Merge completed candidate IDs from remote Drive `.tar.json` sidecars."""
        added = 0
        sidecars = self.drive.list_files(self.folder_id, suffix=".tar.json")
        remote_tars = self.drive.list_files(self.folder_id, suffix=".tar")
        remote_tar_names = {str(t.get("name", "")) for t in remote_tars}
        prefix = f"harvest_731_shard_{self.shard_index:04d}_"
        max_part = self.part_idx - 1
        for sc in sidecars:
            name = str(sc.get("name", ""))
            # er6_a028 + er6_a030: fail-closed pairing check; only trust a sidecar for THIS
            # shard when its matching .tar is verifiably present on Drive
            if not name.startswith(prefix) or not name.endswith(".tar.json"):
                continue
            tar_name = name[: -len(".json")]
            if tar_name not in remote_tar_names:
                continue
            raw = self.drive.download_bytes(str(sc["id"]))
            doc = json.loads(raw.decode("utf-8"))
            for cid in doc.get("completed_candidate_ids", []):
                s = str(cid)
                if s not in self.completed_ids:
                    self.completed_ids.add(s)
                    added += 1
            part_str = name[len(prefix) : -len(".tar.json")]
            if part_str.isdigit():
                max_part = max(max_part, int(part_str))
        # w2_audit_er_16 F3: also scan existing .tar files so part_idx never collides with an orphaned .tar
        for tf_item in remote_tars:
            tname = str(tf_item.get("name", ""))
            if tname.startswith(prefix) and tname.endswith(".tar"):
                part_str = tname[len(prefix) : -len(".tar")]
                if part_str.isdigit():
                    max_part = max(max_part, int(part_str))
        if max_part + 1 > self.part_idx:
            self.part_idx = max_part + 1
        self._save_local_resume()
        return added

    def _save_local_resume(self) -> None:
        tmp = self.resume_state_path.with_suffix(".tmp")
        doc = {
            "shard_index": self.shard_index,
            "next_part_idx": self.part_idx,
            "n_completed": len(self.completed_ids),
            "completed_candidate_ids": sorted(self.completed_ids),
            "uploaded_shards": self.uploaded_shards,
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        os.replace(tmp, self.resume_state_path)

    def _open_new_shard(self) -> None:
        ok, free_g = check_disk_guard(self.work_dir, self.min_free_disk_gib)
        if not ok:
            raise RuntimeError(
                f"FAIL-CLOSED DISK GUARD: free={free_g:.2f} GiB < min_free_disk_gib={self.min_free_disk_gib:.2f}"
            )
        shard_name = f"harvest_731_shard_{self.shard_index:04d}_{self.part_idx:04d}.tar"
        self._cur_tar_path = self.work_dir / shard_name
        self._cur_tar = tarfile.open(self._cur_tar_path, mode="w")
        self._cur_entries = []
        self._cur_bytes = 0
        self._cur_duration_s = 0.0

    def add_track(self, audio_path: Path, candidate: Mapping[str, Any], audio_meta: Mapping[str, Any]) -> bool:
        """Thread-safe add of one verified full-length track; auto-flushes on target size."""
        cid = str(candidate["candidate_id"])
        with self._lock:
            if cid in self.completed_ids or cid in self._seen_in_cur_shard:
                self.stats.tracks_skip_resume += 1
                return False
            if self._cur_tar is None:
                self._open_new_shard()
            assert self._cur_tar is not None

            arcname = str(audio_meta["arcname"])
            self._cur_tar.add(audio_path, arcname=arcname)
            entry = {
                "candidate_id": cid,
                "source_tier": candidate.get("source_tier", ""),
                "source": candidate.get("source", ""),
                "catalog_track_id": candidate.get("catalog_track_id", ""),
                "recording_mbid": candidate.get("recording_mbid", ""),
                "artist_mbid": candidate.get("artist_mbid", ""),
                "artist": candidate.get("artist", ""),
                "title": candidate.get("title", ""),
                "is_upgrade_from_30s": bool(candidate.get("is_upgrade_from_30s", False)),
                "non_ascii": bool(candidate.get("non_ascii", False)),
                "organic": bool(candidate.get("organic", False)),
                "mega_track_users": int(candidate.get("mega_track_users", 0)),
                "mega_track_plays": int(candidate.get("mega_track_plays", 0)),
                **dict(audio_meta),
            }
            self._cur_entries.append(entry)
            self._seen_in_cur_shard.add(cid)
            sz = int(audio_meta["bytes"])
            self._cur_bytes += sz
            self._cur_duration_s += float(audio_meta["duration_s"])
            self.stats.tracks_ok += 1
            self.stats.bytes_packed += sz

            ok, _free_g = check_disk_guard(self.work_dir, self.min_free_disk_gib)
            if self._cur_bytes >= self.target_shard_bytes or not ok:
                self._flush_shard_locked()
            if self.max_upload_bytes > 0 and self.stats.bytes_uploaded >= self.max_upload_bytes:
                raise DailyUploadCapReached(
                    f"reached max_upload_bytes={self.max_upload_bytes} (uploaded={self.stats.bytes_uploaded})"
                )
            return True

    def flush_shard(self) -> dict[str, Any] | None:
        with self._lock:
            return self._flush_shard_locked()

    def _flush_shard_locked(self) -> dict[str, Any] | None:
        """Finalize tar with `manifest.json`, MD5-verify Drive upload, upload sidecar, delete local tar."""
        if self._cur_tar is None or self._cur_tar_path is None:
            return None
        if not self._cur_entries:
            self._cur_tar.close()
            self._cur_tar_path.unlink(missing_ok=True)
            self._cur_tar = None
            self._cur_tar_path = None
            return None

        tar_path = self._cur_tar_path
        entries = list(self._cur_entries)
        manifest_obj = {
            "schema_version": "harvest_731_shard_v1",
            "shard_name": tar_path.name,
            "shard_index": self.shard_index,
            "part_idx": self.part_idx,
            "n_tracks": len(entries),
            "total_duration_s": round(self._cur_duration_s, 3),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tracks": entries,
        }
        manifest_bytes = json.dumps(manifest_obj, ensure_ascii=False, indent=2).encode("utf-8")
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        info.mtime = int(time.time())
        self._cur_tar.addfile(info, io.BytesIO(manifest_bytes))
        self._cur_tar.close()
        self._cur_tar = None
        self._cur_tar_path = None
        cur_duration_s = float(self._cur_duration_s)
        # er6_a028 + er6_a029 + er6_a030:
        # 1) Upload .tar FIRST, then .tar.json commit sidecar (`tar_first`) so an upload failure
        #    NEVER leaves an orphaned sidecar that would permanently skip un-uploaded tracks.
        # 2) Clear buffer, advance part_idx, and persist resume ONLY AFTER verified uploads succeed
        #    (while keeping failed local tar/sidecar artifacts cleaned up on error so retry is safe).
        local_md5, local_sha256, local_size = md5_and_sha256_file(tar_path)
        completed_in_shard = [str(e["candidate_id"]) for e in entries]
        sidecar_path = tar_path.with_suffix(".tar.json")
        sidecar_obj = {
            "shard_name": tar_path.name,
            "tar_md5": local_md5,
            "tar_sha256": local_sha256,
            "tar_bytes": local_size,
            "n_tracks": len(entries),
            "total_duration_s": round(cur_duration_s, 3),
            "completed_candidate_ids": completed_in_shard,
            "upload_order": "tar_first",
            "uploaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        sidecar_path.write_text(json.dumps(sidecar_obj, indent=2), encoding="utf-8")

        try:
            tar_up = self.drive.upload_file_verified(
                tar_path,
                self.folder_id,
                remote_name=tar_path.name,
                mime_type="application/x-tar",
            )
            sc_up = self.drive.upload_file_verified(
                sidecar_path,
                self.folder_id,
                remote_name=sidecar_path.name,
                mime_type="application/json",
            )
        except Exception:
            # Roll back tracks_ok and clear stale in-memory entries without advancing part_idx
            self._cur_entries = []
            self._cur_bytes = 0
            self._cur_duration_s = 0.0
            self._seen_in_cur_shard.clear()
            self.stats.tracks_ok = max(0, int(self.stats.tracks_ok) - len(entries))
            self.stats.tracks_err += len(entries)
            raise

        self._cur_entries = []
        self._cur_bytes = 0
        self._cur_duration_s = 0.0
        self._seen_in_cur_shard.clear()
        self.part_idx += 1

        sidecar_obj["sidecar_drive_id"] = sc_up["id"]
        sidecar_obj["tar_drive_id"] = tar_up["id"]

        # Delete local shard & sidecar IMMEDIATELY after verified upload
        tar_path.unlink(missing_ok=True)
        sidecar_path.unlink(missing_ok=True)

        self.completed_ids.update(completed_in_shard)
        self.uploaded_shards.append(sidecar_obj)
        self.stats.shards_uploaded += 1
        self.stats.bytes_uploaded += int(tar_up["size"])
        self._save_local_resume()
        return sidecar_obj


def load_manifest_zst(manifest_path: Path) -> list[dict[str, Any]]:
    """Load `.jsonl.zst` or `.jsonl` manifest cleanly using `zstd` CLI (zero extra deps)."""
    if manifest_path.suffix == ".zst":
        zstd_bin = shutil.which("zstd")
        if not zstd_bin:
            raise RuntimeError("zstd binary required to read .jsonl.zst manifest")
        proc = subprocess.Popen(
            [zstd_bin, "-dc", str(manifest_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        rows: list[dict[str, Any]] = []
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line.decode("utf-8")))
        rc = proc.wait()
        if rc != 0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"zstd -dc failed ({rc}): {err}")
        return rows
    with manifest_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def partition_candidates(
    candidates: Iterable[dict[str, Any]],
    *,
    shard_index: int,
    num_shards: int,
) -> list[dict[str, Any]]:
    """Deterministic shard partitioning keeping same Jamendo tar shards together for 1-pass streaming."""
    if num_shards <= 1:
        return list(candidates)
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index={shard_index} out of range [0, {num_shards})")
    out: list[dict[str, Any]] = []
    for c in candidates:
        if c.get("source") == "mtg_jamendo_full" and c.get("jamendo_shard"):
            bucket = int(str(c["jamendo_shard"])) % num_shards
        else:
            h = hashlib.blake2b(str(c["candidate_id"]).encode("utf-8"), digest_size=4).digest()
            bucket = int.from_bytes(h, "big") % num_shards
        if bucket == shard_index:
            out.append(c)
    return out


def _start_heartbeat_thread(
    stats: HarvesterStats,
    work_dir: Path,
    stop_event: threading.Event,
    interval_s: float = DEFAULT_HEARTBEAT_SEC,
) -> threading.Thread:
    def _loop() -> None:
        while not stop_event.wait(interval_s):
            elapsed = time.monotonic() - stats.started_at
            print(
                f"[hb] elapsed={elapsed:.0f}s tracks_ok={stats.tracks_ok:,} "
                f"skip_short={stats.tracks_skip_short:,} skip_resume={stats.tracks_skip_resume:,} "
                f"err={stats.tracks_err:,} shards={stats.shards_uploaded} "
                f"packed_gb={stats.bytes_packed / (1024**3):.2f} "
                f"up_gb={stats.bytes_uploaded / (1024**3):.2f} "
                f"free_gib={free_disk_gib(work_dir):.1f} rss_gib={rss_gib():.2f}",
                flush=True,
            )

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


def _process_fma_candidates(
    fma_rows: list[dict[str, Any]],
    packer: ShardPacker,
    tmp_dir: Path,
    args: argparse.Namespace,
    stats: HarvesterStats,
    *,
    cap_event: threading.Event | None = None,
) -> None:
    if not fma_rows:
        return
    url = str(fma_rows[0]["download_url"])
    workers = max(1, int(getattr(args, "download_workers", 1)))
    print(
        f"[fma_full] opening HTTP Range ZIP64 index for {url} ({len(fma_rows):,} targets, workers={workers})...",
        flush=True,
    )
    rzip = HttpRangeRemoteZip(url)
    enc_dir = tmp_dir / "enc"
    raw_dir = tmp_dir / "raw"
    enc_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cap_ev = cap_event or threading.Event()
    stat_lock = threading.Lock()
    inflight_sem = threading.Semaphore(max(workers * 3, 24))

    def _one_fma(c: dict[str, Any]) -> None:
        raw_p = raw_dir / f"fma_{int(c['fma_track_id']):06d}.mp3"
        try:
            if cap_ev.is_set():
                return
            cid = str(c["candidate_id"])
            if cid in packer.completed_ids:
                with stat_lock:
                    stats.tracks_skip_resume += 1
                return
            member = str(c["archive_member"])
            if not rzip.has_member(member):
                with stat_lock:
                    stats.tracks_err += 1
                return
            raw_p.write_bytes(rzip.read_member(member))
            out_p, ameta, status = verify_and_transcode_audio(
                raw_p,
                enc_dir,
                f"fma_full_{int(c['fma_track_id']):06d}",
                min_duration_s=args.min_dur_s,
                max_duration_s=args.max_dur_s,
                preserve_codec=args.preserve_codec,
                opus_bitrate=args.opus_bitrate,
                opus_complexity=getattr(args, "opus_complexity", 5),
            )
            if status == "ok" and out_p is not None:
                try:
                    packer.add_track(out_p, c, ameta)
                except DailyUploadCapReached:
                    cap_ev.set()
                    raise
                finally:
                    out_p.unlink(missing_ok=True)
            elif status == "skip_short":
                with stat_lock:
                    stats.tracks_skip_short += 1
            elif status == "skip_long":
                with stat_lock:
                    stats.tracks_skip_long += 1
            else:
                with stat_lock:
                    stats.tracks_err += 1
        except DailyUploadCapReached:
            cap_ev.set()
            raise
        except Exception as exc:
            with stat_lock:
                stats.tracks_err += 1
            print(f"[fma_full] err {c.get('candidate_id')}: {exc}", flush=True)
        finally:
            raw_p.unlink(missing_ok=True)
            inflight_sem.release()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs: list[concurrent.futures.Future[None]] = []
        for c in fma_rows:
            if cap_ev.is_set():
                break
            inflight_sem.acquire()
            futs.append(ex.submit(_one_fma, c))
        for f in futs:
            f.result()
    if cap_ev.is_set():
        raise DailyUploadCapReached("daily upload cap reached during fma_full")


def _process_jamendo_candidates(
    jam_rows: list[dict[str, Any]],
    packer: ShardPacker,
    tmp_dir: Path,
    args: argparse.Namespace,
    stats: HarvesterStats,
    *,
    cap_event: threading.Event | None = None,
) -> None:
    if not jam_rows:
        return
    by_shard: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for c in jam_rows:
        cid = str(c["candidate_id"])
        if cid in packer.completed_ids:
            stats.tracks_skip_resume += 1
            continue
        sh = str(c.get("jamendo_shard") or "00").zfill(2)
        member = str(c["archive_member"]).lstrip("./")
        by_shard[sh][member] = c

    base_url = JAMENDO_AUDIO_LOW_BASE if args.jamendo_quality == "low" else JAMENDO_AUDIO_HIGH_BASE
    enc_dir = tmp_dir / "enc"
    raw_dir = tmp_dir / "raw"
    enc_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dl_workers = max(1, int(getattr(args, "jamendo_workers", 4)))
    tc_workers = max(1, int(getattr(args, "transcode_workers", 4)))
    cap_ev = cap_event or threading.Event()
    stat_lock = threading.Lock()
    inflight_sem = threading.Semaphore(max(tc_workers * 4, 32))

    def _transcode_one(raw_p: Path, stem: str, c: dict[str, Any], sh: str) -> None:
        try:
            if cap_ev.is_set():
                return
            out_p, ameta, status = verify_and_transcode_audio(
                raw_p,
                enc_dir,
                stem,
                min_duration_s=args.min_dur_s,
                max_duration_s=args.max_dur_s,
                preserve_codec=args.preserve_codec,
                opus_bitrate=args.opus_bitrate,
                opus_complexity=getattr(args, "opus_complexity", 5),
            )
            if status == "ok" and out_p is not None:
                try:
                    packer.add_track(out_p, c, ameta)
                except DailyUploadCapReached:
                    cap_ev.set()
                    raise
                finally:
                    out_p.unlink(missing_ok=True)
            elif status == "skip_short":
                with stat_lock:
                    stats.tracks_skip_short += 1
            elif status == "skip_long":
                with stat_lock:
                    stats.tracks_skip_long += 1
            else:
                with stat_lock:
                    stats.tracks_err += 1
        except DailyUploadCapReached:
            cap_ev.set()
            raise
        except Exception as exc:
            with stat_lock:
                stats.tracks_err += 1
            print(f"[jamendo:{sh}] err {c.get('candidate_id')}: {exc}", flush=True)
        finally:
            raw_p.unlink(missing_ok=True)
            inflight_sem.release()

    def _stream_shard(sh: str, targets: dict[str, dict[str, Any]], tc_ex: concurrent.futures.ThreadPoolExecutor) -> None:
        if cap_ev.is_set():
            return
        tar_name = (
            f"raw_30s_audio-low-{sh}.tar"
            if args.jamendo_quality == "low"
            else f"raw_30s_audio-{sh}.tar"
        )
        tar_url = f"{base_url}/{tar_name}"
        submitted_cids: set[str] = set()
        for attempt in range(5):
            if cap_ev.is_set():
                return
            print(
                f"[jamendo:{sh}] streaming {tar_url} ({len(targets):,} targets, attempt {attempt + 1}/5)...",
                flush=True,
            )
            futs: list[concurrent.futures.Future[None]] = []
            try:
                with requests.get(tar_url, stream=True, timeout=60) as resp:
                    if resp.status_code in (429, 500, 502, 503, 504):
                        wait_s = min(5.0 * (2.0**attempt), 60.0)
                        print(f"[jamendo:{sh}] HTTP {resp.status_code}, backing off {wait_s:.0f}s", flush=True)
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    resp.raw.decode_content = True
                    with tarfile.open(fileobj=resp.raw, mode="r|") as tf:
                        for member in tf:
                            if cap_ev.is_set():
                                break
                            if not member.isfile():
                                continue
                            rel = member.name.lstrip("./")
                            c = targets.get(rel)
                            if c is None:
                                parts = rel.split("/")
                                if len(parts) >= 2:
                                    c = targets.get(f"{parts[-2]}/{parts[-1]}")
                            if c is None:
                                continue
                            cid = str(c["candidate_id"])
                            if cid in packer.completed_ids or cid in submitted_cids:
                                continue
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            stem = f"jam_full_{sh}_{Path(rel).stem}"
                            raw_p = raw_dir / f"{stem}.mp3"
                            data = fobj.read()
                            inflight_sem.acquire()
                            raw_p.write_bytes(data)
                            submitted_cids.add(cid)
                            futs.append(tc_ex.submit(_transcode_one, raw_p, stem, c, sh))
                for f in futs:
                    f.result()
                print(f"[jamendo:{sh}] DONE submitted={len(submitted_cids):,}/{len(targets):,}", flush=True)
                return
            except DailyUploadCapReached:
                for f in futs:
                    f.cancel()
                raise
            except Exception as exc:
                for f in futs:
                    try:
                        f.result()
                    except Exception:
                        pass
                wait_s = min(5.0 * (2.0**attempt), 60.0)
                print(f"[jamendo:{sh}] stream err (attempt {attempt + 1}/5): {exc}; backoff {wait_s:.0f}s", flush=True)
                time.sleep(wait_s)
        print(f"[jamendo:{sh}] GAVE_UP submitted={len(submitted_cids):,}/{len(targets):,}", flush=True)

    print(
        f"[jamendo] starting {len(by_shard)} shards (dl_workers={dl_workers}, tc_workers={tc_workers})",
        flush=True,
    )
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=tc_workers) as tc_ex,
        concurrent.futures.ThreadPoolExecutor(max_workers=dl_workers) as dl_ex,
    ):
        dl_futs = [dl_ex.submit(_stream_shard, sh, by_shard[sh], tc_ex) for sh in sorted(by_shard.keys())]
        for f in dl_futs:
            f.result()
    if cap_ev.is_set():
        raise DailyUploadCapReached("daily upload cap reached during mtg_jamendo_full")


def _search_archive_org_cc(artist: str, *, max_items: int = 2) -> list[dict[str, Any]]:
    """Query Archive.org strictly for CC0/CC-BY full-length audio items matching artist."""
    if not artist.strip():
        return []
    q = f'creator:("{artist}") AND mediatype:audio AND licenseurl:(*creativecommons.org*)'
    resp = requests.get(
        "https://archive.org/advancedsearch.php",
        params={
            "q": q,
            "fl[]": ["identifier", "title", "licenseurl"],
            "rows": max_items,
            "output": "json",
        },
        timeout=20,
    )
    if resp.status_code != 200:
        return []
    docs = (resp.json().get("response") or {}).get("docs") or []
    out: list[dict[str, Any]] = []
    for d in docs:
        lic = str(d.get("licenseurl") or "").lower()
        if any(tok in lic for tok in ALLOWED_CC_LICENSE_TOKENS):
            out.append(d)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="#731 Colab CPU streaming full-length audio harvester.")
    p.add_argument("--manifest", type=Path, required=True, help="Path to harvest_731_manifest.jsonl.zst")
    p.add_argument("--work-dir", type=Path, default=Path("/content/harvest_731_tmp"))
    p.add_argument("--drive-folder", type=str, default=DEFAULT_DRIVE_FOLDER_PATH)
    p.add_argument("--drive-token-file", type=Path, default=None, help="OAuth2 token JSON/text file path.")
    p.add_argument("--drive-sa-file", type=Path, default=None, help="Service account JSON file path.")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument(
        "--exclude-catalog-idx-file",
        type=Path,
        default=None,
        help="Newline-separated catalog_idx values to exclude (sealed val/final_test target tracks; er6_a025).",
    )
    p.add_argument("--sources", type=str, default="fma_full,mtg_jamendo_full", help="Comma-separated source filter.")
    p.add_argument("--jamendo-quality", choices=("high", "low"), default="high")
    p.add_argument("--min-dur-s", type=float, default=DEFAULT_MIN_DURATION_S)
    p.add_argument("--max-dur-s", type=float, default=DEFAULT_MAX_DURATION_S)
    p.add_argument("--target-shard-gb", type=float, default=DEFAULT_TARGET_SHARD_GB)
    p.add_argument("--min-free-disk-gib", type=float, default=DEFAULT_MIN_FREE_DISK_GIB)
    p.add_argument("--preserve-codec", action="store_true", help="Store verified original audio bytes without Opus transcode.")
    p.add_argument("--opus-bitrate", type=str, default="64k")
    p.add_argument("--opus-complexity", type=int, default=5, help="libopus -compression_level (0=fastest, 10=default).")
    p.add_argument("--download-workers", type=int, default=12, help="Parallel HTTP download workers (FMA Range).")
    p.add_argument("--jamendo-workers", type=int, default=4, help="Parallel Jamendo tar streams (Freesound limits concurrency).")
    p.add_argument("--transcode-workers", type=int, default=8, help="Parallel ffmpeg transcode workers.")
    p.add_argument("--max-upload-gb", type=float, default=0.0, help="0 = unlimited; stop cleanly after uploading >= N GiB.")
    p.add_argument("--max-tracks", type=int, default=0, help="0 = unlimited; >0 for smoke runs.")
    p.add_argument("--heartbeat-sec", type=float, default=DEFAULT_HEARTBEAT_SEC)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.min_dur_s < DEFAULT_MIN_DURATION_S:
        raise ValueError(f"FAIL-CLOSED: --min-dur-s must be >= {DEFAULT_MIN_DURATION_S} (never harvest 30s clips)")

    rows = load_manifest_zst(args.manifest)
    allowed_sources = {s.strip() for s in args.sources.split(",") if s.strip()}
    rows = [r for r in rows if r.get("source") in allowed_sources and r.get("record_type") == "track"]
    if args.exclude_catalog_idx_file is not None:
        excluded = {int(x) for x in args.exclude_catalog_idx_file.read_text(encoding="utf-8").split()}
        rows = [r for r in rows if int(r.get("catalog_idx", -1)) not in excluded]
    rows = partition_candidates(rows, shard_index=args.shard_index, num_shards=args.num_shards)
    if args.max_tracks > 0:
        rows = rows[: args.max_tracks]

    print(
        f"[731-colab] loaded {len(rows):,} tracks for shard {args.shard_index}/{args.num_shards} "
        f"(sources={sorted(allowed_sources)}, min_dur={args.min_dur_s}s, target_shard={args.target_shard_gb} GB)",
        flush=True,
    )

    _, token_provider = _load_drive_access_token(
        token_file=args.drive_token_file,
        sa_file=args.drive_sa_file,
    )
    drive = DriveV3Client(token_provider)
    folder_id = drive.ensure_folder_path(args.drive_folder)
    stats = HarvesterStats()
    packer = ShardPacker(
        work_dir=args.work_dir,
        drive_client=drive,
        drive_folder_id=folder_id,
        shard_index=args.shard_index,
        target_shard_bytes=int(args.target_shard_gb * (1024**3)),
        min_free_disk_gib=args.min_free_disk_gib,
        max_upload_bytes=int(args.max_upload_gb * (1024**3)) if args.max_upload_gb > 0 else 0,
        stats=stats,
    )
    synced = packer.sync_resume_from_drive()
    print(f"[731-colab] resumed {len(packer.completed_ids):,} completed IDs (+{synced:,} from Drive sidecars)", flush=True)

    stop_ev = threading.Event()
    hb = _start_heartbeat_thread(stats, args.work_dir, stop_ev, interval_s=args.heartbeat_sec)
    cap_reached = False
    try:
        with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp_s:
            tmp_dir = Path(tmp_s)
            jam_rows = [r for r in rows if r.get("source") == "mtg_jamendo_full"]
            fma_rows = [r for r in rows if r.get("source") == "fma_full"]
            if fma_rows:
                _process_fma_candidates(fma_rows, packer, tmp_dir, args, stats)
            if jam_rows:
                _process_jamendo_candidates(jam_rows, packer, tmp_dir, args, stats)
        packer.flush_shard()
    except DailyUploadCapReached as exc:
        cap_reached = True
        print(f"[731-colab] DAILY CAP REACHED: {exc}", flush=True)
    finally:
        stop_ev.set()
        hb.join(timeout=2.0)

    status = "PAUSED_CAP" if cap_reached else "DONE"
    print(
        f"[731-colab] {status}: tracks_ok={stats.tracks_ok:,} skip_short={stats.tracks_skip_short:,} "
        f"skip_resume={stats.tracks_skip_resume:,} err={stats.tracks_err:,} "
        f"shards_uploaded={stats.shards_uploaded} up_gb={stats.bytes_uploaded / (1024**3):.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
