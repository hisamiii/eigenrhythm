#!/usr/bin/env python3
"""Colab streaming harvester for Wave-0 taste-anchored Deezer + iTunes 30s previews (#731).

Resolves uncovered `wave0` artists/tracks (from `build_wave0_preview_targets.py`) against the
Deezer + iTunes public APIs **in real time** (preview URLs expire quickly, so resolution and
download happen back-to-back in the same run), downloads the native 30s preview bytes
(`--preserve-codec`: zero re-encode, raw MP3/M4A kept as served), packs bounded `~4 GiB` `.tar`
shards in `/dev/shm` (~8,000 previews/shard at ~470 KB/deezer preview), and uploads via the
native Google Drive API v3 (64 MiB resumable chunks, 3 concurrent uploaders, tar-first +
`.tar.json` commit sidecar, MD5+size verified, local shard deleted immediately after verify).

Key guarantees:
  - Native Python Drive API v3 ONLY (never `rclone` inside Colab).
  - Zero-leakage fail-closed: unified `ZeroLeakageBlocklist` (sealed final_test, sealed MPD
    PIDs/slices, bench_p6/ug1k, library, wave3/wave4) re-checked per resolved track, plus
    covered-set exclusion (141,782 catalog + 148,675 phase-1 harvest) so only uncovered
    tracks are harvested.
  - Decoupled 3-stage concurrent pipeline: a Deezer resolver pool (N workers behind a
    global token bucket ~8 req/s, clean backoff on 429 / Deezer quota error code 4) AND a
    parallel iTunes resolver pool (M workers behind their own global token bucket) both
    resolve every artist/track task (producer feeds both queues; dedup is atomic in
    accept_candidate). The iTunes pool is first-class, not a fallback — the previous run
    proved the Deezer CDN imposes a sticky per-IP penalty above ~20 req/s while iTunes
    API+CDN stayed clean. Deezer CDN downloads are strictly capped below the per-IP
    tripwire from t=0 via the global AIMD pacer (hard ceiling --pacer-max-rate, default
    10 req/s, never ramping into the sticky penalty zone); iTunes CDN downloads bypass
    the Deezer pacer entirely (different host). A CDN downloader pool (K keep-alive
    workers) pulls from a bounded resolved-URL queue (preview URLs expire in ~15-30 min)
    into the ShardPacker + 3-worker Drive uploader.
  - Heartbeat print <= every 60s
    (Colab kernel-keepalive contract: run in foreground `colab exec -s <name> --timeout 0`).
  - Full resume: local `resume_state_<shard>.json` + Drive sidecar sync (fail-closed pairing:
    a sidecar is only trusted when its `.tar` is verifiably present).
  - `--max-upload-gb` 24h safety ceiling (default 100 GB) and disk guard.
  - `--resolve-only` dry-run mode: resolution + match statistics without any download/upload
    (used for live yield/ETA probing).

Read-only wrt all input data; never opens sealed `final_test` contents.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Container, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist  # noqa: E402
from eigenrhythm.taste_xfmr.data_packer import normalize_artist, normalize_title  # noqa: E402

import build_wave0_preview_targets as T  # noqa: E402  (shared coverage/blocklist/norm helpers)

DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
DEFAULT_DRIVE_FOLDER_PATH = "seimei-staging/eigenrhythm/wave0_previews"
DEFAULT_UPLOAD_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB (multiple of 256 KiB)
DEFAULT_TARGET_SHARD_GB = 4.0
DEFAULT_MIN_FREE_DISK_GIB = 20.0
DEFAULT_MAX_UPLOAD_GB_24H = 100.0
DEFAULT_HEARTBEAT_SEC = 60.0

DEEZER_API_BASE = "https://api.deezer.com"
ITUNES_API_BASE = "https://itunes.apple.com"
USER_AGENT = "eigenrhythm-wave0-preview-harvester/0.1"

# 30s preview acceptance window (Deezer ~29.99s MP3, iTunes ~30.02s M4A)
PREVIEW_MIN_DURATION_S = 20.0
PREVIEW_MAX_DURATION_S = 40.0

SCHEMA_VERSION = "wave0_preview_shard_v1"
SHARD_PREFIX = "wave0_preview_shard"


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def md5_and_sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> tuple[str, str, int]:
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            md5.update(b)
            sha.update(b)
            size += len(b)
    return md5.hexdigest(), sha.hexdigest(), size


def md5_and_sha256_bytes(data: bytes) -> tuple[str, str]:
    return hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest()


def free_disk_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024**3)


def check_disk_guard(path: Path, min_free_gib: float) -> tuple[bool, float]:
    free = free_disk_gib(path)
    return free >= min_free_gib, free


def probe_audio_duration(path: Path, *, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    """ffprobe duration/codec of a local audio file (read-only)."""
    try:
        out = subprocess.run(
            [
                ffprobe_bin, "-v", "error", "-show_entries",
                "format=duration,format_name:stream=codec_name,sample_rate,channels",
                "-of", "json", str(path),
            ],
            capture_output=True,
            timeout=60,
        )
        if out.returncode != 0:
            return {"ok": False, "error": out.stderr.decode()[:200]}
        doc = json.loads(out.stdout.decode() or "{}")
        fmt = doc.get("format") or {}
        streams = doc.get("streams") or []
        st = streams[0] if streams else {}
        return {
            "ok": True,
            "duration_s": float(fmt.get("duration") or 0.0),
            "format_name": str(fmt.get("format_name") or ""),
            "codec": str(st.get("codec_name") or ""),
            "samplerate": int(st.get("sample_rate") or 0),
            "channels": int(st.get("channels") or 0),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)[:200]}


# ---------------------------------------------------------------------------
# In-process container header probe (mp3 frame header / m4a atoms)
#
# Replaces the per-track ffprobe subprocess (measured 115 ms cpu per track and
# a gil-holding fork spawn that collapsed the concurrent pack stage from
# ~1200 to ~40 tracks/s). Header parsing costs ~50 us per track. ffprobe is
# kept as an opt-in flag (--verify-with-ffprobe) and as the automatic fallback
# whenever a file's header is ambiguous or unrecognized.
# ---------------------------------------------------------------------------

_MP3_BITRATES_KBPS: dict[tuple[int, int], list[int]] = {
    (1, 3): [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0],
    (2, 3): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0],
    (25, 3): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0],
}
_MP3_SAMPLERATES_HZ: dict[int, list[int]] = {
    1: [44100, 48000, 32000, 0],
    2: [22050, 24000, 16000, 0],
    25: [11025, 12000, 8000, 0],
}
_MP3_SAMPLES_PER_FRAME: dict[tuple[int, int], int] = {(1, 3): 1152, (2, 3): 576, (25, 3): 576}
_MP3_SIDE_INFO_BYTES: dict[tuple[int, int], int] = {(1, 2): 32, (1, 1): 17, (2, 2): 17, (2, 1): 9, (25, 2): 17, (25, 1): 9}


def _parse_mp3_header(path: Path, size: int) -> dict[str, Any]:
    """Parse an mp3 frame header (after any id3v2 tag); xing/info frame gives exact duration."""
    with open(path, "rb") as f:
        head = f.read(10)
        offset = 0
        if head[:3] == b"ID3" and len(head) >= 10:
            b6 = head[6:10]
            tag_size = (b6[0] << 21) | (b6[1] << 14) | (b6[2] << 7) | b6[3]
            offset = 10 + tag_size
            f.seek(offset)
            head = f.read(4)
        else:
            head = head[:4]
        if len(head) < 4 or head[0] != 0xFF or (head[1] & 0xE0) != 0xE0:
            return {"ok": False, "error": "no_mp3_frame_sync"}
        version = {0: 25, 2: 2, 3: 1}.get((head[1] >> 3) & 0x03)
        layer = {1: 3, 2: 2, 3: 1}.get((head[1] >> 1) & 0x03)
        if version is None or layer != 3:
            return {"ok": False, "error": "unsupported_mp3_version_or_layer"}
        br_idx = (head[2] >> 4) & 0x0F
        sr_idx = (head[2] >> 2) & 0x03
        bitrate_kbps = _MP3_BITRATES_KBPS[(version, layer)][br_idx] if br_idx < 15 else 0
        samplerate = _MP3_SAMPLERATES_HZ[version][sr_idx] if sr_idx < 3 else 0
        if not bitrate_kbps or not samplerate:
            return {"ok": False, "error": "free_format_or_bad_bitrate"}
        channel_mode = (head[3] >> 6) & 0x03
        channels = 1 if channel_mode == 3 else 2
        # xing/info header (vbr frame count) for exact duration; else cbr byte estimate
        side_info = _MP3_SIDE_INFO_BYTES[(version, channels)]
        f.seek(offset + 4 + side_info)
        xing = f.read(16)
        duration_s: float | None = None
        if len(xing) >= 8 and xing[:4] in (b"Xing", b"Info"):
            flags = int.from_bytes(xing[4:8], "big")
            pos = 8
            frames = None
            if flags & 0x1 and len(xing) >= pos + 4:
                frames = int.from_bytes(xing[pos:pos + 4], "big")
            if frames:
                duration_s = frames * _MP3_SAMPLES_PER_FRAME[(version, layer)] / samplerate
        if duration_s is None:
            duration_s = (size - offset) * 8 / (bitrate_kbps * 1000)
        return {
            "ok": True,
            "duration_s": duration_s,
            "codec": "mp3",
            "samplerate": samplerate,
            "channels": channels,
            "bitrate": bitrate_kbps * 1000,
        }


_MP4_CONTAINER_ATOMS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf", b"udta"}


def _walk_mp4_atoms(data: bytes, start: int, end: int, path: tuple[bytes, ...] = ()):
    """Yield (atom_type, content_start, atom_end, path) for top-level and container atoms."""
    pos = start
    while pos + 8 <= end:
        size = int.from_bytes(data[pos:pos + 4], "big")
        typ = data[pos + 4:pos + 8]
        header = 8
        if size == 1:
            if pos + 16 > end:
                break
            size = int.from_bytes(data[pos + 8:pos + 16], "big")
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            break
        yield typ, pos + header, pos + size, path
        if typ in _MP4_CONTAINER_ATOMS:
            yield from _walk_mp4_atoms(data, pos + header, pos + size, path + (typ,))
        pos += size


def _parse_m4a_header(path: Path, size: int) -> dict[str, Any]:
    """Parse ftyp + moov/mvhd (duration) + stsd/mp4a (codec, channels, samplerate)."""
    data = path.read_bytes()
    brand = None
    duration_s: float | None = None
    timescale = 0
    codec = ""
    channels = 0
    samplerate = 0
    for typ, cstart, cend, atom_path in _walk_mp4_atoms(data, 0, len(data)):
        if typ == b"ftyp" and cstart + 4 <= cend:
            brand = data[cstart:cstart + 4]
        elif typ == b"mvhd" and b"moov" in atom_path:
            version = data[cstart]
            if version == 1 and cstart + 32 <= cend:
                timescale = int.from_bytes(data[cstart + 20:cstart + 24], "big")
                duration_units = int.from_bytes(data[cstart + 24:cstart + 32], "big")
            elif cstart + 20 <= cend:
                timescale = int.from_bytes(data[cstart + 12:cstart + 16], "big")
                duration_units = int.from_bytes(data[cstart + 16:cstart + 20], "big")
            else:
                continue
            if timescale:
                duration_s = duration_units / timescale
        elif typ == b"stsd" and cend >= cstart + 16:
            entry_type = data[cstart + 12:cstart + 16]
            # audio sample entry content starts at cstart+16; channelcount at +16,
            # samplerate (16.16 fixed point) at +24 within that content
            if entry_type == b"mp4a" and cstart + 44 <= cend:
                codec = "aac"
                channels = int.from_bytes(data[cstart + 32:cstart + 34], "big")
                sr_fixed = int.from_bytes(data[cstart + 40:cstart + 44], "big")
                samplerate = sr_fixed >> 16
            elif entry_type:
                codec = entry_type.decode("latin-1")
    if brand is None or duration_s is None:
        return {"ok": False, "error": "no_ftyp_or_mvhd"}
    return {
        "ok": True,
        "duration_s": duration_s,
        "codec": codec or "aac",
        "samplerate": samplerate,
        "channels": channels,
        "brand": brand.decode("latin-1"),
    }


def probe_audio_header(path: Path) -> dict[str, Any]:
    """In-process header probe; returns ok=False when the container is unrecognized."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(12)
        if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
            return _parse_mp3_header(path, size)
        if len(head) >= 8 and head[4:8] == b"ftyp":
            return _parse_m4a_header(path, size)
        return {"ok": False, "error": "unrecognized_container"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)[:200]}


def probe_audio_auto(path: Path, *, force_ffprobe: bool = False) -> dict[str, Any]:
    """Header probe first; automatic ffprobe fallback on ambiguous/unrecognized headers."""
    if force_ffprobe:
        result = probe_audio_duration(path)
        result["verify_method"] = "ffprobe"
        return result
    result = probe_audio_header(path)
    if result.get("ok"):
        result["verify_method"] = "header"
        return result
    result = probe_audio_duration(path)
    result["verify_method"] = "ffprobe_fallback"
    return result


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Drive API v3 (native python, resumable 64 MiB chunks, MD5+size verified)
# ---------------------------------------------------------------------------


def _load_drive_access_token(
    *,
    token_file: Path | None = None,
    sa_file: Path | None = None,
) -> tuple[str, Callable[[], str]]:
    """Load OAuth2/service-account Drive credentials strictly from a local file path."""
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
        session: Any = None,
        chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
        max_retries: int = 5,
    ) -> None:
        if chunk_bytes <= 0 or chunk_bytes % (256 * 1024) != 0:
            raise ValueError("chunk_bytes must be a positive multiple of 256 KiB")
        import requests

        self._token_provider = token_provider
        self._sess = session or requests.Session()
        self.chunk_bytes = chunk_bytes
        self.max_retries = max_retries

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self._token_provider()}"}
        if extra:
            h.update(extra)
        return h

    def _request_with_retry(self, method: str, url: str, **kwargs: Any) -> Any:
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
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(min(2.0**attempt, 30.0))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Drive API {method} {url} failed after {self.max_retries} retries")

    def ensure_folder_path(self, folder_path: str) -> str:
        parent_id = "root"
        parts = [p.strip() for p in folder_path.strip("/").split("/") if p.strip()]
        for part in parts:
            escaped = part.replace("'", "\\'")
            q = (
                f"name='{escaped}' and '{parent_id}' in parents "
                "and mimeType='application/vnd.google-apps.folder' and trashed=false"
            )
            resp = self._request_with_retry(
                "GET", f"{DRIVE_API_BASE}/files",
                params={"q": q, "fields": "files(id,name)", "pageSize": 10},
            )
            resp.raise_for_status()
            files = resp.json().get("files") or []
            if files:
                parent_id = str(files[0]["id"])
                continue
            create_resp = self._request_with_retry(
                "POST", f"{DRIVE_API_BASE}/files",
                params={"fields": "id,name"},
                json={"name": part, "mimeType": "application/vnd.google-apps.folder", "parents": [parent_id]},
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
        resp = self._request_with_retry("GET", f"{DRIVE_API_BASE}/files/{file_id}", params={"alt": "media"})
        resp.raise_for_status()
        return resp.content

    def download_to_file(
        self,
        file_id: str,
        dest: Path,
        *,
        expected_size: int | None = None,
        expected_md5: str | None = None,
        chunk_bytes: int = 16 * 1024 * 1024,
        max_retries: int | None = None,
    ) -> dict[str, Any]:
        """#1020 section 4.3: stream a Drive API v3 file to disk in bounded chunks.

        Unlike `download_bytes` this never buffers the whole file in RAM. Downloads into
        `<dest>.part` with HTTP Range resume across retries, verifies size + MD5 fail-closed,
        then atomically renames to `dest`. A corrupt partial is deleted so it can never poison
        a later resume.
        """
        retries = int(max_retries if max_retries is not None else self.max_retries)
        meta_resp = self._request_with_retry(
            "GET", f"{DRIVE_API_BASE}/files/{file_id}",
            params={"fields": "id,name,size,md5Checksum"},
        )
        meta_resp.raise_for_status()
        meta = meta_resp.json()
        size = int(expected_size if expected_size is not None else (meta.get("size") or -1))
        md5_expected = str(expected_md5 or meta.get("md5Checksum") or "").lower()
        if size < 0:
            raise RuntimeError(f"FAIL-CLOSED: Drive file {file_id} reports unknown size")
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.parent / (dest.name + ".part")

        for attempt in range(retries):
            offset = part.stat().st_size if part.is_file() else 0
            if offset >= size:
                break
            extra = {"Range": f"bytes={offset}-"} if offset > 0 else None
            try:
                with self._sess.get(
                    f"{DRIVE_API_BASE}/files/{file_id}",
                    params={"alt": "media"},
                    headers=self._headers(extra),
                    stream=True,
                    timeout=180,
                ) as resp:
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(min(2.0**attempt, 30.0))
                        continue
                    if resp.status_code not in (200, 206):
                        resp.raise_for_status()
                    if offset > 0 and resp.status_code == 200:
                        # server ignored the Range header: restart from scratch, never append
                        offset = 0
                    mode = "ab" if offset > 0 else "wb"
                    with part.open(mode) as f:
                        for chunk in resp.iter_content(chunk_size=chunk_bytes):
                            if chunk:
                                f.write(chunk)
                if part.stat().st_size >= size:
                    break
            except Exception as exc:  # noqa: BLE001
                resp_obj = getattr(exc, "response", None)
                code = getattr(resp_obj, "status_code", 0) if resp_obj is not None else 0
                if 400 <= int(code) < 500 and int(code) != 429:
                    raise  # non-retryable client error: fail closed immediately
                if attempt + 1 >= retries:
                    raise
                time.sleep(min(2.0**attempt, 30.0))

        if not part.is_file() or part.stat().st_size != size:
            got = part.stat().st_size if part.is_file() else -1
            raise RuntimeError(f"FAIL-CLOSED DRIVE DOWNLOAD SIZE MISMATCH for {file_id}: expected={size} got={got}")
        local_md5, local_sha256, local_size = md5_and_sha256_file(part)
        if local_size != size:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"FAIL-CLOSED DRIVE DOWNLOAD SIZE MISMATCH for {file_id}: expected={size} got={local_size}")
        if md5_expected and local_md5 != md5_expected:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                f"FAIL-CLOSED DRIVE DOWNLOAD MD5 MISMATCH for {file_id}: expected={md5_expected} got={local_md5}"
            )
        part.replace(dest)
        return {
            "id": str(meta.get("id") or file_id),
            "name": str(meta.get("name") or dest.name),
            "size": local_size,
            "md5": local_md5,
            "sha256": local_sha256,
            "verified": True,
            "path": str(dest),
        }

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

        init_resp = self._request_with_retry(
            "POST", f"{DRIVE_UPLOAD_BASE}/files",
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

        uploaded = 0
        final_meta: dict[str, Any] | None = None
        with local_path.open("rb") as f:
            while uploaded < local_size or local_size == 0:
                chunk = f.read(self.chunk_bytes)
                chunk_len = len(chunk)
                if local_size == 0:
                    crange = "bytes */0"
                else:
                    crange = f"bytes {uploaded}-{uploaded + chunk_len - 1}/{local_size}"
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
                    except Exception:  # noqa: BLE001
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

        remote_md5 = str(final_meta.get("md5Checksum") or "").lower()
        remote_size = int(final_meta.get("size") or -1)
        if remote_size != local_size:
            raise RuntimeError(f"FAIL-CLOSED DRIVE SIZE MISMATCH for {name}: local={local_size} remote={remote_size}")
        if not remote_md5 or remote_md5 != local_md5:
            raise RuntimeError(f"FAIL-CLOSED DRIVE MD5 MISMATCH for {name}: local={local_md5} remote={remote_md5}")
        return {
            "id": str(final_meta["id"]), "name": name, "size": local_size,
            "md5": local_md5, "sha256": local_sha256, "verified": True,
        }


# ---------------------------------------------------------------------------
# Keep-alive session API client + global token bucket (concurrent pipeline)
# ---------------------------------------------------------------------------


class ApiError(RuntimeError):
    """Raised when an API call fails after all retries (429/5xx/quota/network)."""


class _Retryable(RuntimeError):
    """Internal: retryable API failure (429/5xx/quota) -- backoff and retry."""


class SharedCounters:
    """Thread-safe API request counters shared across worker-thread clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.n_requests = 0
        self.n_429 = 0
        self.n_quota = 0

    def bump(self, name: str, k: int = 1) -> None:
        with self._lock:
            setattr(self, name, getattr(self, name) + k)

    def snapshot(self) -> tuple[int, int, int]:
        with self._lock:
            return self.n_requests, self.n_429, self.n_quota


class TokenBucket:
    """Thread-safe global token bucket (rate limiting across worker threads)."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        if rate_per_s <= 0 or capacity <= 0:
            raise ValueError("rate_per_s and capacity must be positive")
        self.rate = float(rate_per_s)
        self.capacity = float(capacity)
        self._tokens = float(capacity)
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, *, timeout_s: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return True
                wait = (1.0 - self._tokens) / self.rate
            if time.monotonic() + wait > deadline:
                return False
            time.sleep(min(wait, 0.05))


class SessionJsonClient:
    """Keep-alive requests.Session JSON GET client with pacing and clean backoff.

    Retries with exponential backoff on HTTP 429/5xx, transport errors, and Deezer
    quota errors (JSON ``{"error": {"code": 4}}``), counting them in the shared
    counters; raises ApiError after ``max_retries`` are exhausted. Drop-in
    replacement for the old urllib client: resolvers only call ``get_json(url)``.
    """

    def __init__(
        self,
        *,
        token_bucket: TokenBucket | None = None,
        min_interval_s: float = 0.0,
        max_retries: int = 5,
        timeout_s: float = 30.0,
        quota_codes: tuple[int, ...] = (4,),
        counters: SharedCounters | None = None,
        session: Any = None,
        pacer: Any = None,
        stop_event: threading.Event | None = None,
        on_429: Callable[[], None] | None = None,
    ) -> None:
        import requests

        self._sess = session or requests.Session()
        if session is None:
            adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=0)
            self._sess.mount("https://", adapter)
            self._sess.mount("http://", adapter)
        self._bucket = token_bucket
        self._min_interval = float(min_interval_s)
        self._max_retries = int(max_retries)
        self._timeout = float(timeout_s)
        self._quota_codes = tuple(int(c) for c in quota_codes)
        self.counters = counters or SharedCounters()
        self._pacer = pacer
        self._stop_event = stop_event or threading.Event()
        self._on_429 = on_429
        self._pace_lock = threading.Lock()
        self._last_request_at = 0.0

    @property
    def n_requests(self) -> int:
        return self.counters.n_requests

    @property
    def n_429(self) -> int:
        return self.counters.n_429

    @property
    def n_quota(self) -> int:
        return self.counters.n_quota

    def _acquire(self) -> None:
        if self._pacer is not None:
            if not self._pacer.acquire(self._stop_event):
                raise ApiError("aimd pacer acquire interrupted")
        elif self._bucket is not None and not self._bucket.acquire():
            raise ApiError("token bucket acquire timed out")
        if self._min_interval > 0:
            with self._pace_lock:
                wait = self._min_interval - (time.monotonic() - self._last_request_at)
                if wait > 0:
                    time.sleep(wait)
                self._last_request_at = time.monotonic()

    @staticmethod
    def _err_code(doc: Any) -> int:
        err = doc.get("error") if isinstance(doc, dict) else None
        if not isinstance(err, dict):
            return -1
        try:
            return int(err.get("code"))
        except (TypeError, ValueError):
            return -1

    def get_json(self, url: str) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            self._acquire()
            try:
                resp = self._sess.get(url, headers={"User-Agent": USER_AGENT}, timeout=self._timeout)
                self.counters.bump("n_requests")
                if resp.status_code == 429:
                    self.counters.bump("n_429")
                    if self._on_429 is not None:
                        self._on_429()
                    raise _Retryable(f"HTTP 429 {url}")
                if resp.status_code in (500, 502, 503, 504):
                    raise _Retryable(f"HTTP {resp.status_code} {url}")
                doc: Any = None
                try:
                    doc = resp.json()
                except ValueError:
                    doc = None
                code = self._err_code(doc)
                if code in self._quota_codes:
                    self.counters.bump("n_quota")
                    raise _Retryable(f"quota error code {code} {url}")
                if resp.status_code >= 400:
                    raise ApiError(f"HTTP {resp.status_code} {url}")
                return doc
            except _Retryable as exc:
                last_exc = exc
                time.sleep(min(5.0 * (2.0**attempt), 60.0))
            except ApiError:
                raise
            except Exception as exc:  # noqa: BLE001  (transport/network errors)
                last_exc = exc
                time.sleep(min(2.0**attempt, 30.0))
        raise ApiError(f"GET {url} failed after {self._max_retries} retries: {last_exc}")


# ---------------------------------------------------------------------------
# Deezer + iTunes resolvers (artist-first batch resolution)
# ---------------------------------------------------------------------------


def deezer_search_artist_id(client: SessionJsonClient, artist_name: str) -> int | None:
    q = urllib.parse.quote(artist_name)
    doc = client.get_json(f"{DEEZER_API_BASE}/search/artist?q={q}&limit=1")
    data = doc.get("data") or []
    if not data:
        return None
    try:
        return int(data[0]["id"])
    except (KeyError, TypeError, ValueError):
        return None


def deezer_artist_tracks(client: SessionJsonClient, artist_id: int, *, max_albums: int = 10) -> list[dict[str, Any]]:
    """Artist-first batch: /artist/{id}/top?limit=100 + albums -> /album/{id}/tracks."""
    tracks: list[dict[str, Any]] = []
    try:
        top = client.get_json(f"{DEEZER_API_BASE}/artist/{artist_id}/top?limit=100")
        tracks.extend(top.get("data") or [])
    except Exception:  # noqa: BLE001
        pass
    try:
        albums = client.get_json(f"{DEEZER_API_BASE}/artist/{artist_id}/albums?limit=25")
        for al in (albums.get("data") or [])[:max_albums]:
            try:
                at = client.get_json(f"{DEEZER_API_BASE}/album/{al['id']}/tracks?limit=50")
                for t in at.get("data") or []:
                    t.setdefault("artist", {}).setdefault("name", al.get("artist", {}).get("name", ""))
                    tracks.append(t)
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass
    return tracks


def deezer_search_tracks(client: SessionJsonClient, query: str, *, limit: int = 25) -> list[dict[str, Any]]:
    q = urllib.parse.quote(query)
    doc = client.get_json(f"{DEEZER_API_BASE}/search/track?q={q}&limit={limit}")
    return list(doc.get("data") or [])


def itunes_search_artist_songs(client: SessionJsonClient, artist_name: str, *, limit: int = 200, country: str = "US") -> list[dict[str, Any]]:
    """One call yields up to `limit` song results with previewUrl for an artist term."""
    term = urllib.parse.quote(artist_name)
    doc = client.get_json(
        f"{ITUNES_API_BASE}/search?term={term}&entity=song&attribute=artistTerm&limit={limit}&country={country}"
    )
    return list(doc.get("results") or [])


def itunes_search_track(client: SessionJsonClient, artist: str, title: str, *, limit: int = 25, country: str = "US") -> list[dict[str, Any]]:
    term = urllib.parse.quote(f"{artist} {title}")
    doc = client.get_json(
        f"{ITUNES_API_BASE}/search?term={term}&entity=song&limit={limit}&country={country}"
    )
    return list(doc.get("results") or [])


def dz_track_to_candidate(t: Mapping[str, Any], *, fallback_artist: str = "") -> dict[str, Any] | None:
    """Convert a Deezer track object to a preview candidate (None when no preview URL)."""
    preview = str(t.get("preview") or "")
    if not preview:
        return None
    artist = str((t.get("artist") or {}).get("name") or fallback_artist or "")
    title = str(t.get("title") or "")
    if not artist or not title:
        return None
    return {
        "source": "deezer_preview",
        "deezer_track_id": str(t.get("id") or ""),
        "deezer_artist_id": str((t.get("artist") or {}).get("id") or ""),
        "artist": artist,
        "title": title,
        "preview_url": preview,
        "duration_s": float(t.get("duration") or 0.0),
    }


def it_track_to_candidate(r: Mapping[str, Any]) -> dict[str, Any] | None:
    """Convert an iTunes search result to a preview candidate (None when no previewUrl)."""
    preview = str(r.get("previewUrl") or "")
    if not preview:
        return None
    artist = str(r.get("artistName") or "")
    title = str(r.get("trackName") or "")
    if not artist or not title:
        return None
    return {
        "source": "itunes_preview",
        "itunes_track_id": str(r.get("trackId") or ""),
        "itunes_artist_id": str(r.get("artistId") or ""),
        "artist": artist,
        "title": title,
        "preview_url": preview,
        "duration_s": float(r.get("trackTimeMillis") or 0.0) / 1000.0,
    }


def preview_arcname(cand: Mapping[str, Any]) -> str:
    """Deterministic shard arcname preserving the served codec container."""
    url = str(cand.get("preview_url") or "")
    if cand.get("source") == "deezer_preview":
        ext = ".mp3"
        tid = str(cand.get("deezer_track_id") or "")
        return f"dz_{tid}{ext}"
    if cand.get("source") == "bandcamp_preview":
        tid = str(cand.get("bandcamp_track_id") or "")
        return f"bc_{tid}.mp3"
    ext = ".m4a"
    if ".mp3" in url.lower():
        ext = ".mp3"
    tid = str(cand.get("itunes_track_id") or "")
    return f"it_{tid}{ext}"


# ---------------------------------------------------------------------------
# Bandcamp fallback tail (optional, conservative, never bypasses challenges)
# ---------------------------------------------------------------------------

BANDCAMP_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
BANDCAMP_CHALLENGE_MARKERS = (
    "captcha",
    "cf-challenge",
    "cf-chl",
    "ray id",
    "checking your browser",
    "attention required",
    "verify you are human",
)


def bandcamp_slugify(name: str) -> str:
    """Deterministic bandcamp subdomain slug guess from an artist name.

    Truncated to 63 chars (DNS label limit) so long transliterated names cannot
    crash URL construction.
    """
    import re as _re

    return _re.sub(r"[^a-z0-9]+", "", name.lower())[:63]


def bandcamp_challenge_detected(status: int, raw: bytes) -> bool:
    """True when the response is a CAPTCHA/Cloudflare-style challenge or a hard gate.

    Policy: detect and abort cleanly, NEVER attempt to bypass.
    """
    if status in (403, 429, 503):
        return True
    low = raw[:4000].decode("utf-8", errors="ignore").lower()
    return any(m in low for m in BANDCAMP_CHALLENGE_MARKERS)


class BandcampClient:
    """Single-threaded polite bandcamp page client with 429/403 backoff and challenge abort."""

    def __init__(self, *, min_interval_s: float = 1.5, max_retries: int = 2, timeout_s: float = 25.0) -> None:
        self.min_interval_s = float(min_interval_s)
        self.max_retries = int(max_retries)
        self.timeout_s = float(timeout_s)
        self._last = 0.0
        self.n_requests = 0
        self.n_429 = 0
        self.n_403 = 0
        self.n_challenges = 0

    def get(self, url: str) -> tuple[int, bytes, bool]:
        """GET a page; returns (status, body, challenge_detected). Backs off on 429/403."""
        import urllib.error as _ue

        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        status = 0
        raw = b""
        for attempt in range(self.max_retries + 1):
            self.n_requests += 1
            req = urllib.request.Request(url, headers={"User-Agent": BANDCAMP_UA})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    status, raw = r.status, r.read()
            except _ue.HTTPError as exc:
                status, raw = exc.code, exc.read()
            except Exception:  # noqa: BLE001
                status, raw = 0, b""
            if status == 429:
                self.n_429 += 1
                time.sleep(20.0 * (attempt + 1))
                continue
            if status == 403:
                self.n_403 += 1
                if bandcamp_challenge_detected(status, raw):
                    self.n_challenges += 1
                    return status, raw, True
                time.sleep(10.0 * (attempt + 1))
                continue
            challenged = bandcamp_challenge_detected(status, raw)
            if challenged:
                self.n_challenges += 1
            return status, raw, challenged
        return status, raw, True


def bandcamp_artist_streams(
    bc: BandcampClient,
    artist_name: str,
    *,
    max_albums: int = 4,
    max_tracks: int = 40,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Resolve one artist's bandcamp public pages to mp3-128 stream candidates.

    Flow: subdomain slug guess -> /music page -> album/track links -> album pages ->
    data-tralbum JSON -> trackinfo[].file["mp3-128"]. Falls back to the bandcamp search
    page when the slug guess 404s. Aborts the artist cleanly on any challenge.
    """
    import html as _html
    import json as _json
    import re as _re

    stats = {"page_miss": 0, "challenge": 0, "albums": 0, "streams": 0}
    slug = bandcamp_slugify(artist_name)
    if not slug:
        stats["page_miss"] = 1
        return [], stats
    base = f"https://{slug}.bandcamp.com"
    status, raw, challenged = bc.get(f"{base}/music")
    if challenged:
        stats["challenge"] = 1
        return [], stats
    if status != 200:
        stats["page_miss"] = 1
        q = urllib.parse.quote(artist_name)
        status2, raw2, ch2 = bc.get(f"https://bandcamp.com/search?q={q}&item_type=b")
        if ch2:
            stats["challenge"] = 1
            return [], stats
        m = _re.search(rb"https?://([a-z0-9-]+)\.bandcamp\.com", raw2) if status2 == 200 else None
        if not m:
            return [], stats
        base = f"https://{m.group(1).decode()}.bandcamp.com"
        status, raw, challenged = bc.get(f"{base}/music")
        if challenged:
            stats["challenge"] = 1
            return [], stats
        if status != 200:
            return [], stats
    text = raw.decode("utf-8", errors="ignore")
    album_paths = sorted(set(_re.findall(r'href="(/(?:album|track)/[a-z0-9-]+)"', text)))[:max_albums]
    streams: list[dict[str, Any]] = []
    for ap in album_paths:
        if len(streams) >= max_tracks:
            break
        status, raw, challenged = bc.get(base + ap)
        if challenged:
            stats["challenge"] = 1
            break
        if status != 200:
            continue
        stats["albums"] += 1
        m = _re.search(r'data-tralbum="([^"]+)"', raw.decode("utf-8", errors="ignore"))
        if not m:
            continue
        try:
            doc = _json.loads(_html.unescape(m.group(1)))
        except Exception:  # noqa: BLE001
            continue
        current = doc.get("current") or {}
        artist_raw = str(current.get("artist") or doc.get("artist") or artist_name)
        album_title = str(current.get("title") or "")
        for t in doc.get("trackinfo") or []:
            if len(streams) >= max_tracks:
                break
            file = t.get("file") or {}
            url = file.get("mp3-128")
            title = str(t.get("title") or "")
            if not url or not title:
                continue
            streams.append(
                {
                    "source": "bandcamp_preview",
                    "bandcamp_track_id": str(t.get("track_id") or t.get("id") or ""),
                    "artist": artist_raw or artist_name,
                    "title": title,
                    "album": album_title,
                    "preview_url": str(url),
                    "duration_s": float(t.get("duration") or 0.0),
                    "item_url": base + ap,
                }
            )
    stats["streams"] = len(streams)
    return streams, stats


def partition_targets(rows: list[dict[str, Any]], *, shard_index: int, num_shards: int) -> list[dict[str, Any]]:
    """Deterministic blake2b partition of target rows across harvester shards.

    Keys on `norm_artist` (present on both artist_target and track rows) so an
    artist's artist row and all of its track rows always land in the SAME
    partition: each shard owns whole artists and its pass-1 artist searches can
    accept every matched target track. Falls back to `target_key` for rows
    without `norm_artist`.
    """
    if num_shards <= 1:
        return list(rows)
    out = []
    for r in rows:
        key = str(r.get("norm_artist") or r.get("target_key") or "")
        h = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
        if int.from_bytes(h, "big") % num_shards == shard_index:
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Match / filter logic (zero-leakage fail-closed + covered-set exclusion)
# ---------------------------------------------------------------------------


def candidate_norm_key(cand: Mapping[str, Any]) -> str:
    na = normalize_artist(str(cand.get("artist") or ""))
    nt = normalize_title(str(cand.get("title") or ""))
    if not na or not nt:
        return ""
    return T.norm_key(na, nt)


def filter_candidate(
    cand: Mapping[str, Any],
    *,
    covered_keys: set[str],
    blocklist: ZeroLeakageBlocklist,
    accept_keys: Container[str] | None = None,
    accept_artists: set[str] | None = None,
    seen_keys: set[str] | None = None,
) -> tuple[bool, str]:
    """Fail-closed accept/reject for one resolved preview candidate.

    Rejects when: no preview url, empty normalized identity, already covered (catalog or
    phase-1 harvest), blocked by the zero-leakage gate, not requested by any target, or
    already seen this run. Returns (True, norm_key) on accept.
    """
    if not str(cand.get("preview_url") or ""):
        return False, "no_preview_url"
    key = candidate_norm_key(cand)
    if not key:
        return False, "empty_norm_identity"
    if key in covered_keys:
        return False, "already_covered"
    if seen_keys is not None and key in seen_keys:
        return False, "duplicate"
    na = key.split("||", 1)[0]
    if accept_keys is not None and key not in accept_keys:
        if accept_artists is None or na not in accept_artists:
            return False, "not_a_target"
    elif accept_keys is None and accept_artists is not None and na not in accept_artists:
        return False, "not_a_target"
    rec = {
        "record_type": "track",
        "artist": str(cand.get("artist") or ""),
        "title": str(cand.get("title") or ""),
        "norm_artist": na,
        "norm_title": key.split("||", 1)[1],
        "deezer_track_id": str(cand.get("deezer_track_id") or ""),
        "deezer_artist_id": str(cand.get("deezer_artist_id") or ""),
        "itunes_track_id": str(cand.get("itunes_track_id") or ""),
        "itunes_artist_id": str(cand.get("itunes_artist_id") or ""),
        "catalog_track_id": str(cand.get("catalog_track_id") or ""),
        "candidate_id": str(cand.get("candidate_id") or ""),
        "recording_mbid": str(cand.get("recording_mbid") or ""),
        "artist_mbid": str(cand.get("artist_mbid") or ""),
        "item_url": str(cand.get("item_url") or ""),
    }
    blocked, reason = T.is_candidate_blocked(rec, blocklist)
    if blocked:
        return False, f"blocked:{reason}"
    return True, key


# ---------------------------------------------------------------------------
# Shard packer (4 GiB tars in /dev/shm, 3 async Drive uploaders, full resume)
# ---------------------------------------------------------------------------


@dataclass
class HarvesterStats:
    tracks_ok: int = 0
    tracks_skip_covered: int = 0
    tracks_skip_blocked: int = 0
    tracks_skip_not_target: int = 0
    tracks_skip_duplicate: int = 0
    tracks_skip_bad_duration: int = 0
    tracks_skip_resume: int = 0
    tracks_skip_deezer_disabled: int = 0
    tracks_err: int = 0
    resolved_candidates: int = 0
    shards_uploaded: int = 0
    bytes_packed: int = 0
    bytes_uploaded: int = 0
    bandcamp_artists_tried: int = 0
    bandcamp_artists_hit: int = 0
    bandcamp_streams: int = 0
    bandcamp_challenges: int = 0
    tracks_ok_deezer: int = 0
    tracks_ok_itunes: int = 0
    tracks_ok_bandcamp: int = 0
    deezer_errors: int = 0
    itunes_misses: int = 0
    itunes_miss_dropped: int = 0
    dl_files: int = 0
    dl_bytes: int = 0
    dl_seconds: float = 0.0
    dl_retries: int = 0
    dl_deferred: int = 0
    probe_ffprobe_fallbacks: int = 0
    started_at: float = field(default_factory=time.monotonic)


class DailyUploadCapReached(RuntimeError):
    """Raised cleanly when uploaded bytes reach the --max-upload-gb safety ceiling."""


class PreviewShardPacker:
    """Packs raw 30s preview files into bounded `.tar` shards with MD5-verified Drive upload.

    Deletes each local `.tar` immediately after Drive API v3 verifies MD5 + size.
    """

    def __init__(
        self,
        work_dir: Path,
        drive_client: Any,
        drive_folder_id: str,
        *,
        shard_index: int = 0,
        resume_from_shards: tuple[int, ...] = (),
        target_shard_bytes: int = int(DEFAULT_TARGET_SHARD_GB * (1024**3)),
        min_free_disk_gib: float = DEFAULT_MIN_FREE_DISK_GIB,
        max_upload_bytes: int = 0,
        resume_state_path: Path | None = None,
        stats: HarvesterStats | None = None,
        upload_workers: int = 3,
    ) -> None:
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.drive = drive_client
        self.folder_id = drive_folder_id
        self.shard_index = int(shard_index)
        self.resume_from_shards = tuple(int(s) for s in resume_from_shards if int(s) != int(shard_index))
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
        self._lock = threading.Lock()
        self._seen_in_cur_shard: set[str] = set()
        self._uploading_ids: set[str] = set()
        self._upload_sem = threading.Semaphore(max(1, upload_workers))
        self._upload_executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, upload_workers))
        self._upload_futures: list[concurrent.futures.Future[dict[str, Any]]] = []
        self._upload_error: BaseException | None = None
        self._cap_reached = False

        self._load_local_resume()

    def _load_local_resume(self) -> None:
        if self.resume_state_path.is_file():
            doc = json.loads(self.resume_state_path.read_text(encoding="utf-8"))
            self.completed_ids.update(str(x) for x in doc.get("completed_candidate_ids", []))
            self.uploaded_shards = list(doc.get("uploaded_shards", []))
            self.part_idx = int(doc.get("next_part_idx", len(self.uploaded_shards)))

    def sync_resume_from_drive(self) -> int:
        """Merge completed candidate IDs from remote Drive `.tar.json` sidecars (fail-closed pairing).

        Sidecars of this shard index additionally advance `part_idx`; sidecars of
        `--resume-from-shards` indices only seed `completed_ids` (their part_idx belongs
        to those shards and must never move this shard's filename counter).
        """
        added = 0
        sidecars = self.drive.list_files(self.folder_id, suffix=".tar.json")
        remote_tars = self.drive.list_files(self.folder_id, suffix=".tar")
        remote_tar_by_name = {str(t.get("name", "")): t for t in remote_tars if t.get("name")}
        prefix = f"{SHARD_PREFIX}_{self.shard_index:04d}_"
        seed_prefixes = tuple(f"{SHARD_PREFIX}_{si:04d}_" for si in self.resume_from_shards)
        max_part = self.part_idx - 1
        for sc in sidecars:
            name = str(sc.get("name", ""))
            if not name.endswith(".tar.json"):
                continue
            is_own = name.startswith(prefix)
            if not is_own and not any(name.startswith(p) for p in seed_prefixes):
                continue
            tar_name = name[: -len(".json")]
            tar_meta = remote_tar_by_name.get(tar_name)
            if tar_meta is None:
                continue
            raw = self.drive.download_bytes(str(sc["id"]))
            doc = json.loads(raw.decode("utf-8"))
            # Fail-closed integrity check when sidecar declares tar size/md5/sha256
            if "tar_bytes" in doc and tar_meta.get("size") is not None:
                if int(doc["tar_bytes"]) != int(tar_meta["size"]):
                    print(
                        f"[resume] SKIP mismatched tar_bytes for {tar_name}: "
                        f"sidecar={doc['tar_bytes']} remote={tar_meta['size']}",
                        flush=True,
                    )
                    continue
            if "tar_md5" in doc and tar_meta.get("md5Checksum"):
                if str(doc["tar_md5"]).lower() != str(tar_meta["md5Checksum"]).lower():
                    print(
                        f"[resume] SKIP mismatched tar_md5 for {tar_name}: "
                        f"sidecar={doc['tar_md5']} remote={tar_meta['md5Checksum']}",
                        flush=True,
                    )
                    continue
            if "tar_sha256" in doc:
                sha_s = str(doc["tar_sha256"]).lower()
                remote_sha = str(tar_meta.get("sha256") or tar_meta.get("sha256Checksum") or "").lower()
                if len(sha_s) != 64 or not all(ch in "0123456789abcdef" for ch in sha_s):
                    print(f"[resume] SKIP invalid tar_sha256 in sidecar {name}", flush=True)
                    continue
                if remote_sha and sha_s != remote_sha:
                    print(
                        f"[resume] SKIP mismatched tar_sha256 for {tar_name}: "
                        f"sidecar={sha_s} remote={remote_sha}",
                        flush=True,
                    )
                    continue
            for cid in doc.get("completed_candidate_ids", []):
                s = str(cid)
                if s not in self.completed_ids:
                    self.completed_ids.add(s)
                    added += 1
            # Advance part_idx ONLY from verified own-shard (tar, sidecar) pairs (never orphan tars)
            if is_own:
                part_str = name[len(prefix): -len(".tar.json")]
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
            "updated_utc": utc_now(),
        }
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        os.replace(tmp, self.resume_state_path)

    def _open_new_shard(self) -> None:
        ok, free_g = check_disk_guard(self.work_dir, self.min_free_disk_gib)
        if not ok:
            raise RuntimeError(f"FAIL-CLOSED DISK GUARD: free={free_g:.2f} GiB < min={self.min_free_disk_gib:.2f}")
        shard_name = f"{SHARD_PREFIX}_{self.shard_index:04d}_{self.part_idx:04d}.tar"
        self._cur_tar_path = self.work_dir / shard_name
        self._cur_tar = tarfile.open(self._cur_tar_path, mode="w")
        self._cur_entries = []
        self._cur_bytes = 0

    def _check_upload_state_locked(self) -> None:
        if self._upload_error is not None:
            raise RuntimeError(f"async Drive shard upload failed: {self._upload_error}") from self._upload_error
        if self._cap_reached or (self.max_upload_bytes > 0 and self.stats.bytes_uploaded >= self.max_upload_bytes):
            self._cap_reached = True
            raise DailyUploadCapReached(f"reached max_upload_bytes={self.max_upload_bytes}")

    def _upload_shard_worker(self, tar_path: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
        # tar FIRST, then .tar.json commit sidecar, so a failure never leaves an orphaned
        # sidecar that would permanently skip un-uploaded tracks. Resume persists only after
        # verified uploads succeed.
        completed_in_shard = [str(e["candidate_id"]) for e in entries]
        sidecar_path = tar_path.with_suffix(".tar.json")
        try:
            local_md5, local_sha256, local_size = md5_and_sha256_file(tar_path)
            sidecar_obj = {
                "shard_name": tar_path.name,
                "tar_md5": local_md5,
                "tar_sha256": local_sha256,
                "tar_bytes": local_size,
                "n_tracks": len(entries),
                "completed_candidate_ids": completed_in_shard,
                "upload_order": "tar_first",
                "uploaded_utc": utc_now(),
            }
            sidecar_path.write_text(json.dumps(sidecar_obj, indent=2), encoding="utf-8")
            tar_up = self.drive.upload_file_verified(tar_path, self.folder_id, remote_name=tar_path.name, mime_type="application/x-tar")
            sc_up = self.drive.upload_file_verified(sidecar_path, self.folder_id, remote_name=sidecar_path.name, mime_type="application/json")
            sidecar_obj["sidecar_drive_id"] = sc_up["id"]
            sidecar_obj["tar_drive_id"] = tar_up["id"]
            tar_path.unlink(missing_ok=True)
            sidecar_path.unlink(missing_ok=True)
            with self._lock:
                self.completed_ids.update(completed_in_shard)
                self._uploading_ids.difference_update(completed_in_shard)
                self.uploaded_shards.append(sidecar_obj)
                self.stats.shards_uploaded += 1
                self.stats.bytes_uploaded += int(tar_up["size"])
                if self.max_upload_bytes > 0 and self.stats.bytes_uploaded >= self.max_upload_bytes:
                    self._cap_reached = True
                self._save_local_resume()
            print(f"[upload] VERIFIED {tar_path.name} ({tar_up['size'] / (1024**3):.2f} GiB, {len(entries):,} tracks)", flush=True)
            return sidecar_obj
        except BaseException as exc:  # noqa: BLE001
            with self._lock:
                self._uploading_ids.difference_update(completed_in_shard)
                self.stats.tracks_err += len(entries)
                if self._upload_error is None:
                    self._upload_error = exc
            raise
        finally:
            self._upload_sem.release()

    def _submit_async_upload(self, tar_path: Path, entries: list[dict[str, Any]]) -> None:
        self._upload_sem.acquire()
        with self._lock:
            if self._upload_error is not None:
                self._upload_sem.release()
                raise RuntimeError(f"async Drive shard upload failed: {self._upload_error}") from self._upload_error
        fut = self._upload_executor.submit(self._upload_shard_worker, tar_path, entries)
        with self._lock:
            self._upload_futures.append(fut)

    def _finalize_cur_shard_locked(self) -> tuple[Path, list[dict[str, Any]]] | None:
        if self._cur_tar is None or self._cur_tar_path is None:
            return None
        if not self._cur_entries:
            self._cur_tar.close()
            self._cur_tar_path.unlink(missing_ok=True)
            self._cur_tar = None
            self._cur_tar_path = None
            self._seen_in_cur_shard.clear()
            return None
        tar_path = self._cur_tar_path
        entries = list(self._cur_entries)
        manifest_obj = {
            "schema_version": SCHEMA_VERSION,
            "shard_name": tar_path.name,
            "shard_index": self.shard_index,
            "part_idx": self.part_idx,
            "n_tracks": len(entries),
            "built_utc": utc_now(),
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
        self._uploading_ids.update(self._seen_in_cur_shard)
        self._seen_in_cur_shard.clear()
        self.part_idx += 1
        self._cur_entries = []
        self._cur_bytes = 0
        return tar_path, entries

    def is_completed(self, cid: str) -> bool:
        """Thread-safe membership check for the early resume-skip in accept_candidate."""
        with self._lock:
            return cid in self.completed_ids or cid in self._seen_in_cur_shard or cid in self._uploading_ids

    def add_track(self, audio_path: Path, candidate: Mapping[str, Any], audio_meta: Mapping[str, Any]) -> bool:
        """Thread-safe add of one verified preview; async-flushes on target shard size."""
        cid = str(candidate["candidate_id"])
        pending: tuple[Path, list[dict[str, Any]]] | None = None
        with self._lock:
            self._check_upload_state_locked()
            if cid in self.completed_ids or cid in self._seen_in_cur_shard or cid in self._uploading_ids:
                self.stats.tracks_skip_resume += 1
                return False
            if self._cur_tar is None:
                self._open_new_shard()
            assert self._cur_tar is not None
            arcname = str(audio_meta["arcname"])
            self._cur_tar.add(audio_path, arcname=arcname)
            entry = {
                "candidate_id": cid,
                "source": candidate.get("source", ""),
                "norm_artist": candidate.get("norm_artist", ""),
                "norm_title": candidate.get("norm_title", ""),
                "artist": candidate.get("artist", ""),
                "title": candidate.get("title", ""),
                "deezer_track_id": candidate.get("deezer_track_id", ""),
                "itunes_track_id": candidate.get("itunes_track_id", ""),
                "bandcamp_track_id": candidate.get("bandcamp_track_id", ""),
                "album": candidate.get("album", ""),
                "item_url": candidate.get("item_url", ""),
                "recording_mbid": candidate.get("recording_mbid", ""),
                "artist_mbid": candidate.get("artist_mbid", ""),
                "preview_url": candidate.get("preview_url", ""),
                "target_freqs": candidate.get("target_freqs", {}),
                **dict(audio_meta),
            }
            self._cur_entries.append(entry)
            self._seen_in_cur_shard.add(cid)
            sz = int(audio_meta["bytes"])
            self._cur_bytes += sz
            self.stats.tracks_ok += 1
            self.stats.bytes_packed += sz
            ok, _free_g = check_disk_guard(self.work_dir, self.min_free_disk_gib)
            if self._cur_bytes >= self.target_shard_bytes or not ok:
                pending = self._finalize_cur_shard_locked()
        if pending is not None:
            self._submit_async_upload(*pending)
        return True

    def flush_shard(self, *, wait: bool = True) -> dict[str, Any] | None:
        with self._lock:
            pending = self._finalize_cur_shard_locked()
        if pending is not None:
            self._submit_async_upload(*pending)
        if wait:
            return self.wait_for_uploads()
        return None

    def wait_for_uploads(self) -> dict[str, Any] | None:
        last: dict[str, Any] | None = None
        with self._lock:
            futs = list(self._upload_futures)
            self._upload_futures.clear()
        for f in futs:
            last = f.result()
        return last

    def close(self) -> None:
        try:
            self.wait_for_uploads()
        finally:
            self._upload_executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Decoupled 3-stage concurrent pipeline
#   stage 1a: deezer resolver pool (N workers behind a global token bucket,
#             ~8 req/s, clean backoff on 429 / deezer quota error code 4)
#   stage 1b: itunes resolver pool (M workers behind their own global token
#             bucket; first-class parallel resolution, NOT a fallback — every
#             task is fed to both pools by the producer)
#   stage 2: cdn downloader pool (K keep-alive workers) fed by a bounded
#            queue (preview urls expire in ~15-30 min, so the queue stays
#            small) -> ShardPacker -> 3-worker drive v3 uploader
#            deezer cdn (dzcdn.net) downloads go through the global AIMD pacer
#            (hard-capped at --pacer-max-rate, default 10 req/s, below the
#            sticky per-ip tripwire); itunes cdn downloads bypass the pacer
# ---------------------------------------------------------------------------


def _deezer_artist_candidates(client: SessionJsonClient, name: str, hint: str, max_albums: int) -> list[dict[str, Any]]:
    """Deezer-only artist-first resolution (search/hint -> top -> albums -> tracks)."""
    cands: list[dict[str, Any]] = []
    dz_id: int | None = None
    if hint:
        try:
            dz_id = int(hint)
        except ValueError:
            dz_id = None
    if dz_id is None:
        try:
            dz_id = deezer_search_artist_id(client, name)
        except ApiError:
            dz_id = None
    if dz_id is not None:
        try:
            for t in deezer_artist_tracks(client, dz_id, max_albums=max_albums):
                c = dz_track_to_candidate(t, fallback_artist=name)
                if c is not None:
                    cands.append(c)
        except ApiError:
            pass
    return cands


def _itunes_artist_candidates(client: SessionJsonClient, name: str, limit: int, country: str) -> list[dict[str, Any]]:
    try:
        rows = itunes_search_artist_songs(client, name, limit=limit, country=country)
    except ApiError:
        return []
    out: list[dict[str, Any]] = []
    for r in rows:
        c = it_track_to_candidate(r)
        if c is not None:
            out.append(c)
    return out


def _deezer_track_candidates(client: SessionJsonClient, artist: str, title: str) -> list[dict[str, Any]]:
    try:
        rows = deezer_search_tracks(client, f"{artist} {title}", limit=10)
    except ApiError:
        return []
    out: list[dict[str, Any]] = []
    for t in rows:
        c = dz_track_to_candidate(t, fallback_artist=artist)
        if c is not None:
            out.append(c)
    return out


def _itunes_track_candidates(client: SessionJsonClient, artist: str, title: str, country: str) -> list[dict[str, Any]]:
    try:
        rows = itunes_search_track(client, artist, title, limit=10, country=country)
    except ApiError:
        return []
    out: list[dict[str, Any]] = []
    for r in rows:
        c = it_track_to_candidate(r)
        if c is not None:
            out.append(c)
    return out


def _new_http_session() -> Any:
    """Per-worker keep-alive session for CDN preview downloads."""
    import requests

    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=0)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _session_download_to_file(sess: Any, url: str, dest: Path, *, timeout_s: float = 60.0, max_bytes: int = 0) -> tuple[int, float]:
    """Keep-alive streamed download to `dest`; returns (bytes, seconds).

    `max_bytes > 0` requests a bounded prefix via HTTP Range (bandcamp full-track
    streams); the saved file is truncated to at most `max_bytes`.
    """
    t0 = time.perf_counter()
    headers = {"User-Agent": USER_AGENT}
    if max_bytes > 0:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    n = 0
    with sess.get(url, headers=headers, timeout=timeout_s, stream=True) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                if max_bytes > 0 and n + len(chunk) > max_bytes:
                    chunk = chunk[: max_bytes - n]
                f.write(chunk)
                n += len(chunk)
                if max_bytes > 0 and n >= max_bytes:
                    break
    return n, time.perf_counter() - t0


def _is_retryable_dl_exc(exc: Exception) -> bool:
    """True for transient cdn failures worth retrying (http 429/5xx, resets, timeouts)."""
    import requests

    exc_mod = requests.exceptions
    if isinstance(exc, exc_mod.HTTPError):
        resp = getattr(exc, "response", None)
        status = int(getattr(resp, "status_code", 0) or 0)
        return status == 429 or status >= 500
    return isinstance(
        exc,
        (exc_mod.ConnectionError, exc_mod.Timeout, exc_mod.ChunkedEncodingError),
    )


def _is_http_status(exc: Exception, status: int) -> bool:
    """True when `exc` is a requests HTTPError carrying exactly `status`."""
    import requests

    if not isinstance(exc, requests.exceptions.HTTPError):
        return False
    resp = getattr(exc, "response", None)
    return int(getattr(resp, "status_code", 0) or 0) == status


class TaskTracker:
    """Counts in-flight work items; wait_zero returns when drained or stopped."""

    def __init__(self) -> None:
        self._n = 0
        self._cv = threading.Condition()

    def add(self) -> None:
        with self._cv:
            self._n += 1

    def done(self) -> None:
        with self._cv:
            self._n -= 1
            self._cv.notify_all()

    @property
    def pending(self) -> int:
        with self._cv:
            return self._n

    def wait_zero(self, stop: threading.Event, poll_s: float = 0.5) -> None:
        with self._cv:
            while self._n > 0 and not stop.is_set():
                self._cv.wait(poll_s)


class AIMDPacer:
    """Global AIMD token-bucket pacer for one rate-limited cdn host (per-ip bucket).

    All download workers share one instance: an http 429 triggers a global
    cooldown pause plus multiplicative decrease of the token rate, and clean
    windows ramp the rate back up additively. This replaces per-worker immediate
    429 retries, which caused a retry storm against the per-ip cdn bucket.
    """

    def __init__(self, *, start_rate: float, max_rate: float, min_rate: float, burst: float,
                 cooldown_s: float, clean_window_s: float, additive_step: float) -> None:
        self._lock = threading.Lock()
        self._rate = min(max(start_rate, min_rate), max_rate)
        self._max_rate = max_rate
        self._min_rate = min_rate
        self._burst = max(1.0, burst)
        self._tokens = self._burst
        self._updated = time.monotonic()
        self._base_cooldown_s = cooldown_s
        self._cooldown_s = cooldown_s
        self._cooldown_until = 0.0
        self._clean_window_s = clean_window_s
        self._additive_step = additive_step
        self._last_429 = 0.0
        self._last_ramp = time.monotonic()
        self.n_429 = 0

    def _refill_locked(self, now: float) -> None:
        dt = now - self._updated
        if dt > 0:
            self._tokens = min(self._burst, self._tokens + dt * self._rate)
            self._updated = now

    def acquire(self, stop: threading.Event) -> bool:
        """Take one token, waiting through cooldowns; returns False when stopping."""
        while not stop.is_set():
            with self._lock:
                now = time.monotonic()
                if now >= self._cooldown_until:
                    self._refill_locked(now)
                    if (now - self._last_429 >= self._clean_window_s
                            and now - self._last_ramp >= self._clean_window_s):
                        self._rate = min(self._max_rate, self._rate + self._additive_step)
                        self._last_ramp = now
                    if self._tokens >= 1.0:
                        self._tokens -= 1.0
                        return True
                    wait = (1.0 - self._tokens) / max(self._rate, 1e-6)
                else:
                    wait = self._cooldown_until - now
            time.sleep(min(max(wait, 0.01), 0.25))
        return False

    def on_429(self) -> None:
        """Multiplicative decrease + global cooldown (escalating on repeat hits)."""
        with self._lock:
            now = time.monotonic()
            self.n_429 += 1
            self._rate = max(self._min_rate, self._rate * 0.5)
            if now - self._last_429 < self._clean_window_s:
                self._cooldown_s = min(self._base_cooldown_s * 8.0, self._cooldown_s * 1.5)
            else:
                self._cooldown_s = self._base_cooldown_s
            self._last_429 = now
            self._cooldown_until = now + self._cooldown_s
            self._tokens = 0.0
            self._updated = now

    def snapshot(self) -> tuple[float, float, int]:
        """(current rate req/s, remaining cooldown s, cumulative 429 events)."""
        with self._lock:
            cd = max(0.0, self._cooldown_until - time.monotonic())
            return self._rate, cd, self.n_429


class PipelineContext:
    """Shared mutable state for the concurrent harvest pipeline."""

    def __init__(
        self,
        *,
        args: argparse.Namespace,
        artist_rows: list[dict[str, Any]],
        track_rows: list[dict[str, Any]],
        covered_keys: set[str],
        blocklist: ZeroLeakageBlocklist,
        target_track_keys: set[str],
        target_artist_keys: set[str],
        artist_track_keys: dict[str, set[str]],
        packer: PreviewShardPacker | None,
        stats: HarvesterStats,
        work_dir: Path,
        resolve_only: bool,
    ) -> None:
        self.args = args
        self.artist_rows = artist_rows
        self.track_rows = track_rows
        self.covered_keys = covered_keys
        self.blocklist = blocklist
        self.target_track_keys = target_track_keys
        self.target_artist_keys = target_artist_keys
        self.artist_track_keys = artist_track_keys
        self.packer = packer
        self.stats = stats
        self.resolve_only = resolve_only
        self.stop = threading.Event()
        self.producers_done = threading.Event()
        self.cap_hit = False
        self.seen_keys: set[str] = set()
        self.accepted_artists: set[str] = set()
        self.seen_lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.task_q: queue.Queue = queue.Queue(maxsize=args.task_queue_max)
        self.it_task_q: queue.Queue = queue.Queue(maxsize=args.task_queue_max)
        self.dl_q: queue.Queue = queue.Queue(maxsize=args.download_queue_max)
        self.task_tracker = TaskTracker()
        self.it_task_tracker = TaskTracker()
        self.dl_tracker = TaskTracker()
        self.tmp_dir = work_dir / "dl_tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.deezer_bucket = TokenBucket(args.deezer_req_per_s, args.deezer_bucket_capacity)
        self.itunes_bucket = TokenBucket(args.itunes_req_per_s, args.itunes_bucket_capacity)
        self.itunes_pacer: AIMDPacer | None = None
        if getattr(args, "itunes_aimd", False):
            # global aimd pacer for the itunes search api: the ceiling stays at the
            # configured --itunes-req-per-s, a 429 halves the rate + cools down globally,
            # and clean windows ramp back up additively (never above the ceiling).
            self.itunes_pacer = AIMDPacer(
                start_rate=args.itunes_req_per_s,
                max_rate=args.itunes_req_per_s,
                min_rate=args.itunes_pacer_min_rate,
                burst=args.itunes_bucket_capacity,
                cooldown_s=args.itunes_pacer_cooldown_s,
                clean_window_s=args.itunes_pacer_clean_window_s,
                additive_step=args.itunes_pacer_additive_step,
            )
        self.dz_counters = SharedCounters()
        self.it_counters = SharedCounters()
        # 429 deferral + global cdn pacer (see AIMDPacer): deferred candidates wait
        # out the per-ip penalty instead of being hammered by immediate retries.
        self.defer_q: queue.Queue = queue.Queue(maxsize=args.defer_queue_max)
        self.defer_tracker = TaskTracker()
        self.defer_counts: dict[str, int] = {}
        self.defer_lock = threading.Lock()
        self.pacer = AIMDPacer(
            start_rate=args.pacer_start_rate,
            max_rate=args.pacer_max_rate,
            min_rate=args.pacer_min_rate,
            burst=args.pacer_burst,
            cooldown_s=args.pacer_cooldown_s,
            clean_window_s=args.pacer_clean_window_s,
            additive_step=args.pacer_additive_step,
        )
        # injectable seams for tests (no network / no ffprobe in unit tests)
        self.download_fn: Callable = _session_download_to_file
        self.probe_fn: Callable = lambda p: probe_audio_auto(p, force_ffprobe=args.verify_with_ffprobe)


def _offer(ctx: PipelineContext, q: queue.Queue, tracker: TaskTracker, item: Any) -> bool:
    """Bounded put that aborts cleanly on stop; keeps the tracker balanced."""
    tracker.add()
    enqueued = False
    try:
        while not ctx.stop.is_set():
            try:
                q.put(item, timeout=0.5)
                enqueued = True
                break
            except queue.Full:
                continue
    finally:
        if not enqueued:
            tracker.done()
    return enqueued


def _defer_candidate(ctx: PipelineContext, cand: dict[str, Any]) -> bool:
    """Re-queue a 429'd candidate for a later attempt; False when the defer budget is spent."""
    cid = str(cand.get("candidate_id") or "")
    with ctx.defer_lock:
        n = ctx.defer_counts.get(cid, 0) + 1
        ctx.defer_counts[cid] = n
        if n > max(1, ctx.args.dl_max_defers):
            return False
    ctx.defer_tracker.add()
    try:
        ctx.defer_q.put_nowait((time.monotonic() + ctx.args.dl_defer_delay_s, cand))
        return True
    except queue.Full:
        ctx.defer_tracker.done()
        return False


def defer_requeue_worker(ctx: PipelineContext) -> None:
    """Re-offer 429-deferred candidates once their cooldown delay has elapsed."""
    while not ctx.stop.is_set():
        try:
            ready_at, cand = ctx.defer_q.get(timeout=0.5)
        except queue.Empty:
            if ctx.producers_done.is_set():
                return
            continue
        try:
            while not ctx.stop.is_set():
                delay = ready_at - time.monotonic()
                if delay <= 0:
                    break
                time.sleep(min(delay, 0.5))
            if not ctx.stop.is_set():
                _offer(ctx, ctx.dl_q, ctx.dl_tracker, cand)
        finally:
            ctx.defer_tracker.done()
            ctx.defer_q.task_done()


def _wait_drained(ctx: PipelineContext) -> None:
    """Block until every stage tracker is zero (deferred 429 re-queues included)."""
    while not ctx.stop.is_set():
        if (ctx.task_tracker.pending == 0 and ctx.it_task_tracker.pending == 0
                and ctx.dl_tracker.pending == 0 and ctx.defer_tracker.pending == 0):
            return
        time.sleep(0.5)


class _AnyOf:
    """Non-materializing membership view over several sets (avoids copying a
    680k-element target set per candidate: measured 39.7 ms per materialized
    union vs 0.2 us per membership lookup)."""

    __slots__ = ("sets",)

    def __init__(self, *sets: Container[str]) -> None:
        self.sets = sets

    def __contains__(self, item: str) -> bool:
        return any(item in s for s in self.sets)


def accept_candidate(ctx: PipelineContext, cand: dict[str, Any], *, want_key: str | None = None) -> bool:
    """Filter (zero-leakage fail-closed + covered + target), dedup atomically, enqueue.

    Returns True when the candidate was accepted (enqueued for download, or
    counted in resolve-only mode). Thread-safe: called from all resolver workers.
    """
    stats = ctx.stats
    with ctx.stats_lock:
        stats.resolved_candidates += 1
    key0 = candidate_norm_key(cand)
    na0 = key0.split("||", 1)[0] if key0 else ""
    if want_key is not None:
        accept_keys: Container[str] | None = {want_key}
        accept_artists: Container[str] | None = None
    else:
        per_artist = ctx.artist_track_keys.get(na0)
        if per_artist:
            accept_keys = _AnyOf(per_artist, ctx.target_track_keys)
            accept_artists = None
        else:
            accept_keys = ctx.target_track_keys
            accept_artists = ctx.target_artist_keys
    ok, reason = filter_candidate(
        cand,
        covered_keys=ctx.covered_keys,
        blocklist=ctx.blocklist,
        accept_keys=accept_keys,
        accept_artists=accept_artists,
        seen_keys=None,
    )
    if not ok:
        with ctx.stats_lock:
            if reason == "already_covered":
                stats.tracks_skip_covered += 1
            elif reason.startswith("blocked:"):
                stats.tracks_skip_blocked += 1
            elif reason == "not_a_target":
                stats.tracks_skip_not_target += 1
        return False
    key = reason
    if ctx.args.disable_deezer and "dzcdn.net" in str(cand.get("preview_url") or ""):
        # pure-itunes mode: never touch the deezer cdn, even if a candidate slips
        # through; dropped before seen_keys so a later itunes twin is not deduped out.
        with ctx.stats_lock:
            stats.tracks_skip_deezer_disabled += 1
        return False
    with ctx.seen_lock:
        if key in ctx.seen_keys:
            with ctx.stats_lock:
                stats.tracks_skip_duplicate += 1
            return False
        ctx.seen_keys.add(key)
        ctx.accepted_artists.add(key.split("||", 1)[0])
    na, nt = key.split("||", 1)
    cand = dict(cand)
    cand["norm_artist"] = na
    cand["norm_title"] = nt
    src_id = cand.get("deezer_track_id") or cand.get("itunes_track_id") or cand.get("bandcamp_track_id") or key
    cand["candidate_id"] = f"{cand['source']}:{src_id}"
    if ctx.packer is not None and ctx.packer.is_completed(cand["candidate_id"]):
        # early resume-skip: never re-download already-uploaded tracks (the pack-time
        # check remains as the fail-closed safety net under the packer lock).
        with ctx.stats_lock:
            stats.tracks_skip_resume += 1
        return False
    if ctx.resolve_only:
        with ctx.stats_lock:
            stats.tracks_ok += 1
            if ctx.args.max_tracks and stats.tracks_ok >= ctx.args.max_tracks:
                ctx.stop.set()
        return True
    offered = _offer(ctx, ctx.dl_q, ctx.dl_tracker, cand)
    if not offered:
        with ctx.seen_lock:
            ctx.seen_keys.discard(key)
    return offered


def deezer_resolver_worker(ctx: PipelineContext, wid: int) -> None:
    """Stage 1a: resolve artist/track tasks against Deezer behind the global bucket."""
    args = ctx.args
    client = SessionJsonClient(token_bucket=ctx.deezer_bucket, counters=ctx.dz_counters)
    while not ctx.stop.is_set():
        try:
            task = ctx.task_q.get(timeout=0.5)
        except queue.Empty:
            if ctx.producers_done.is_set():
                return
            continue
        try:
            kind, row, want_key = task
            if kind == "artist":
                name = str(row.get("artist") or row.get("norm_artist") or "")
                if not name:
                    continue
                cands = _deezer_artist_candidates(
                    client, name, str(row.get("deezer_artist_id") or ""), args.max_albums_per_artist
                )
            else:
                artist = str(row.get("artist") or row.get("norm_artist") or "")
                title = str(row.get("title") or row.get("norm_title") or "")
                if not artist or not title:
                    continue
                cands = _deezer_track_candidates(client, artist, title)
            for c in cands:
                if ctx.stop.is_set():
                    break
                accept_candidate(ctx, c, want_key=want_key)
        except ApiError:
            with ctx.stats_lock:
                ctx.stats.deezer_errors += 1
        except Exception as exc:  # noqa: BLE001
            with ctx.stats_lock:
                ctx.stats.deezer_errors += 1
            print(f"[dz-worker {wid}] error: {exc}"[:200], flush=True)
        finally:
            ctx.task_q.task_done()
            ctx.task_tracker.done()


def itunes_resolver_worker(ctx: PipelineContext, wid: int) -> None:
    """Stage 1b: parallel iTunes resolver pool (first-class, not just fallback).

    Pulls from the dedicated it_task_q (producer feeds every task to both the
    deezer and itunes queues). Shares a global iTunes API token bucket so the
    pool never exceeds the per-ip api rate. iTunes CDN downloads bypass the
    Deezer AIMD pacer (different host, clean in previous run).
    """
    args = ctx.args
    if ctx.itunes_pacer is not None:
        client = SessionJsonClient(
            counters=ctx.it_counters,
            pacer=ctx.itunes_pacer,
            stop_event=ctx.stop,
            on_429=ctx.itunes_pacer.on_429,
        )
    else:
        client = SessionJsonClient(token_bucket=ctx.itunes_bucket, counters=ctx.it_counters)
    while not ctx.stop.is_set():
        try:
            task = ctx.it_task_q.get(timeout=0.5)
        except queue.Empty:
            if ctx.producers_done.is_set():
                return
            continue
        try:
            kind, row, want_key = task
            if kind == "artist":
                name = str(row.get("artist") or row.get("norm_artist") or "")
                cands = _itunes_artist_candidates(client, name, args.itunes_limit, args.itunes_country) if name else []
            else:
                artist = str(row.get("artist") or row.get("norm_artist") or "")
                title = str(row.get("title") or row.get("norm_title") or "")
                cands = _itunes_track_candidates(client, artist, title, args.itunes_country) if artist and title else []
            for c in cands:
                if ctx.stop.is_set():
                    break
                accept_candidate(ctx, c, want_key=want_key)
        except ApiError:
            with ctx.stats_lock:
                ctx.stats.deezer_errors += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[it-worker {wid}] error: {exc}"[:200], flush=True)
        finally:
            ctx.it_task_q.task_done()
            ctx.it_task_tracker.done()


def download_worker(ctx: PipelineContext, wid: int) -> None:
    """Stage 3: download accepted previews (keep-alive), verify, pack into shards."""
    args = ctx.args
    stats = ctx.stats
    assert ctx.packer is not None
    sess = _new_http_session()
    while not ctx.stop.is_set():
        try:
            cand = ctx.dl_q.get(timeout=0.5)
        except queue.Empty:
            if ctx.producers_done.is_set():
                return
            continue
        dest: Path | None = None
        try:
            arc = preview_arcname(cand)
            dest = ctx.tmp_dir / f"w{wid}_{arc}"
            is_bc = cand.get("source") == "bandcamp_preview"
            nbytes, dt = 0, 0.0
            url = str(cand["preview_url"])
            paced = (not is_bc) and ("dzcdn.net" in url)
            deferred = False
            for attempt in range(max(1, args.dl_max_attempts)):
                if paced and not ctx.pacer.acquire(ctx.stop):
                    deferred = True  # run is stopping
                    break
                try:
                    nbytes, dt = ctx.download_fn(
                        sess,
                        url,
                        dest,
                        timeout_s=60.0,
                        max_bytes=args.bandcamp_max_bytes if is_bc else 0,
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    if paced and _is_http_status(exc, 429):
                        # global aimd response + defer instead of immediate retry:
                        # hammering the penalized per-ip bucket caused a retry storm.
                        ctx.pacer.on_429()
                        if _defer_candidate(ctx, cand):
                            with ctx.stats_lock:
                                stats.dl_deferred += 1
                            deferred = True
                            break
                        raise
                    if (
                        attempt + 1 >= max(1, args.dl_max_attempts)
                        or ctx.stop.is_set()
                        or not _is_retryable_dl_exc(exc)
                    ):
                        raise
                    with ctx.stats_lock:
                        stats.dl_retries += 1
                    time.sleep(args.dl_backoff_base_s * (2**attempt) + random.uniform(0.0, 1.0))
            if deferred:
                if dest is not None:
                    dest.unlink(missing_ok=True)
                continue
            with ctx.stats_lock:
                stats.dl_files += 1
                stats.dl_bytes += nbytes
                stats.dl_seconds += dt
            probe = ctx.probe_fn(dest)
            if probe.get("verify_method") == "ffprobe_fallback":
                with ctx.stats_lock:
                    stats.probe_ffprobe_fallbacks += 1
            dur = float(probe.get("duration_s") or 0.0)
            if is_bc:
                # bandcamp streams are full tracks served as mp3-128; we keep a bounded
                # prefix. ffprobe reports the FULL duration from the xing header even on
                # truncated files, so derive the prefix duration from bytes instead.
                duration_ok = bool(probe.get("ok")) and nbytes >= 10_000 and (probe.get("codec") or "mp3") == "mp3"
                dur = round(nbytes * 8 / 128_000, 1)
            else:
                duration_ok = bool(probe.get("ok")) and (PREVIEW_MIN_DURATION_S <= dur <= PREVIEW_MAX_DURATION_S)
            if not duration_ok:
                with ctx.seen_lock:
                    dk = candidate_norm_key(cand)
                    if dk:
                        ctx.seen_keys.discard(dk)
                with ctx.stats_lock:
                    stats.tracks_skip_bad_duration += 1
                dest.unlink(missing_ok=True)
                continue
            md5h, sha, _fsize = md5_and_sha256_file(dest)
            audio_meta = {
                "arcname": arc,
                "bytes": nbytes,
                "md5": md5h,
                "sha256": sha,
                "duration_s": round(dur, 3),
                "codec": probe.get("codec") or "",
                "samplerate": probe.get("samplerate") or 0,
                "channels": probe.get("channels") or 0,
                "preserve_codec": True,
            }
            if is_bc:
                audio_meta["full_track_duration_s"] = round(float(cand.get("duration_s") or 0.0), 3)
                audio_meta["prefix_bytes_capped"] = bool(args.bandcamp_max_bytes > 0)
            if ctx.stop.is_set():
                dest.unlink(missing_ok=True)
                continue
            packed = ctx.packer.add_track(dest, cand, audio_meta)
            dest.unlink(missing_ok=True)
            if packed:
                with ctx.stats_lock:
                    src = cand.get("source", "")
                    if src == "deezer_preview":
                        stats.tracks_ok_deezer += 1
                    elif src == "itunes_preview":
                        stats.tracks_ok_itunes += 1
                    elif src == "bandcamp_preview":
                        stats.tracks_ok_bandcamp += 1
                    if args.max_tracks and stats.tracks_ok >= args.max_tracks:
                        ctx.stop.set()
        except DailyUploadCapReached:
            ctx.cap_hit = True
            ctx.stop.set()
            if dest is not None:
                dest.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001
            if ctx.stop.is_set():
                if dest is not None:
                    dest.unlink(missing_ok=True)
                continue
            # Release seen_keys on failed download so a twin source (e.g. iTunes vs Deezer) can recover it
            with ctx.seen_lock:
                dk = candidate_norm_key(cand)
                if dk:
                    ctx.seen_keys.discard(dk)
            with ctx.stats_lock:
                stats.tracks_err += 1
            print(f"[dl] error {cand.get('candidate_id')}: {exc}"[:200], flush=True)
            if dest is not None:
                dest.unlink(missing_ok=True)
        finally:
            ctx.dl_q.task_done()
            ctx.dl_tracker.done()


def _run_bandcamp_tail(ctx: PipelineContext) -> None:
    """Optional pass 3: bandcamp public-page fallback for deezer+itunes-missed artists."""
    args = ctx.args
    stats = ctx.stats
    bc = BandcampClient(min_interval_s=args.bandcamp_interval_s)
    consecutive_challenges = 0
    with ctx.seen_lock:
        accepted = set(ctx.accepted_artists)
    tail_artists = [r for r in ctx.artist_rows if str(r.get("norm_artist") or "") not in accepted]
    print(f"[bandcamp] tail enabled: {len(tail_artists):,} artists missed by deezer+itunes passes", flush=True)
    for k, arow in enumerate(tail_artists):
        if ctx.stop.is_set():
            break
        if consecutive_challenges >= args.bandcamp_max_consecutive_challenges:
            print("[bandcamp] consecutive challenge limit reached; disabling tail cleanly (no bypass attempted)", flush=True)
            break
        name = str(arow.get("artist") or arow.get("norm_artist") or "")
        if not name:
            continue
        with ctx.stats_lock:
            stats.bandcamp_artists_tried += 1
        streams, bst = bandcamp_artist_streams(
            bc, name,
            max_albums=args.bandcamp_max_albums,
            max_tracks=args.bandcamp_max_tracks_per_artist,
        )
        if bst.get("challenge"):
            consecutive_challenges += 1
            with ctx.stats_lock:
                stats.bandcamp_challenges += 1
        else:
            consecutive_challenges = 0
        if streams:
            with ctx.stats_lock:
                stats.bandcamp_artists_hit += 1
                stats.bandcamp_streams += len(streams)
        for c in streams:
            if ctx.stop.is_set():
                break
            accept_candidate(ctx, c)
        if (k + 1) % 10 == 0:
            print(f"[bandcamp] {k + 1:,}/{len(tail_artists):,} tried, hit={stats.bandcamp_artists_hit:,}, "
                  f"streams={stats.bandcamp_streams:,}, challenges={stats.bandcamp_challenges}", flush=True)
    print(f"[bandcamp] tail done: tried={stats.bandcamp_artists_tried:,} hit={stats.bandcamp_artists_hit:,} "
          f"streams={stats.bandcamp_streams:,} 429={bc.n_429} 403={bc.n_403} challenges={bc.n_challenges}", flush=True)


def producer(ctx: PipelineContext) -> None:
    """Dispatch passes 1-3 into the pipeline and wait for each stage to drain.

    Every task is offered to BOTH the deezer task queue and the itunes task
    queue so both sources resolve every artist/track in parallel (dedup happens
    atomically in accept_candidate via seen_keys).
    """
    args = ctx.args
    # pass 1: artist-first batch resolution via the deezer + itunes pools
    for arow in ctx.artist_rows:
        if ctx.stop.is_set():
            return
        task = ("artist", arow, None)
        if not args.disable_deezer and not _offer(ctx, ctx.task_q, ctx.task_tracker, task):
            return
        if not _offer(ctx, ctx.it_task_q, ctx.it_task_tracker, task):
            return
    _wait_drained(ctx)
    if ctx.stop.is_set():
        return
    # pass 2: per-track fallback for track targets not covered by pass 1
    with ctx.seen_lock:
        seen_snapshot = set(ctx.seen_keys)
    for trow in ctx.track_rows:
        if ctx.stop.is_set():
            return
        key = str(trow.get("target_key") or "")
        if not key or key in seen_snapshot:
            continue
        task = ("track", trow, key)
        if not args.disable_deezer and not _offer(ctx, ctx.task_q, ctx.task_tracker, task):
            return
        if not _offer(ctx, ctx.it_task_q, ctx.it_task_tracker, task):
            return
    _wait_drained(ctx)
    if ctx.stop.is_set():
        return
    # pass 3 (optional): bandcamp fallback tail for deezer+itunes-missed artists
    if args.enable_bandcamp_tail:
        _run_bandcamp_tail(ctx)
        _wait_drained(ctx)
    ctx.producers_done.set()


def run_pipeline(ctx: PipelineContext) -> None:
    """Start producer + worker threads; block until the pipeline drains or stops."""
    threads: list[threading.Thread] = [threading.Thread(target=producer, args=(ctx,), daemon=True, name="producer")]
    if not ctx.args.disable_deezer:
        for w in range(max(1, ctx.args.deezer_workers)):
            threads.append(threading.Thread(target=deezer_resolver_worker, args=(ctx, w), daemon=True, name=f"dz{w}"))
    for w in range(max(1, ctx.args.itunes_workers)):
        threads.append(threading.Thread(target=itunes_resolver_worker, args=(ctx, w), daemon=True, name=f"it{w}"))
    if not ctx.resolve_only:
        for w in range(max(1, ctx.args.download_workers)):
            threads.append(threading.Thread(target=download_worker, args=(ctx, w), daemon=True, name=f"dl{w}"))
        threads.append(threading.Thread(target=defer_requeue_worker, args=(ctx,), daemon=True, name="defer_requeue"))
    for th in threads:
        th.start()
    try:
        threads[0].join()
    finally:
        ctx.stop.set()
        ctx.producers_done.set()
        for th in threads[1:]:
            th.join(timeout=120.0)


# ---------------------------------------------------------------------------
# CLI + main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--targets", type=Path, required=True, help="target .jsonl.zst from build_wave0_preview_targets.py")
    p.add_argument("--data-dir", type=Path, default=Path("/home/q/Development/Projects/music-discovery/data"))
    p.add_argument("--outputs-dir", type=Path, default=Path("/home/q/Development/Projects/music-discovery/outputs"))
    p.add_argument("--work-dir", type=Path, default=None, help="default: /dev/shm/wave0_preview_tmp when writable")
    p.add_argument("--drive-folder", type=str, default=DEFAULT_DRIVE_FOLDER_PATH)
    p.add_argument("--drive-token-file", type=Path, default=None)
    p.add_argument("--drive-sa-file", type=Path, default=None)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--partition-index", type=int, default=None,
                   help="target partition index (default: --shard-index); decouples artist partitioning from the drive shard filename prefix")
    p.add_argument("--num-partitions", type=int, default=None,
                   help="number of target partitions (default: --num-shards)")
    p.add_argument("--resume-from-shards", type=str, default="",
                   help="comma-separated shard indices whose drive sidecars also seed completed ids (e.g. '0' inherits shard_0000_* progress without advancing this shard's part_idx)")
    p.add_argument("--target-shard-gb", type=float, default=DEFAULT_TARGET_SHARD_GB)
    p.add_argument("--min-free-disk-gib", type=float, default=DEFAULT_MIN_FREE_DISK_GIB)
    p.add_argument("--max-upload-gb", type=float, default=DEFAULT_MAX_UPLOAD_GB_24H, help="24h safety ceiling; 0 = unlimited")
    p.add_argument("--max-tracks", type=int, default=0, help="0 = unlimited")
    p.add_argument("--max-artists", type=int, default=0, help="0 = unlimited artist targets")
    p.add_argument("--deezer-workers", type=int, default=20, help="concurrent deezer resolver pool workers")
    p.add_argument("--deezer-req-per-s", type=float, default=8.0, help="global deezer api token bucket rate (deezer limit 50 req/5s)")
    p.add_argument("--deezer-bucket-capacity", type=float, default=16.0, help="token bucket burst capacity")
    p.add_argument("--disable-deezer", action="store_true",
                   help="pure itunes mode: no deezer api resolvers and no deezer cdn traffic at all")
    p.add_argument("--itunes-workers", type=int, default=8, help="concurrent itunes resolver pool workers (parallel to deezer)")
    p.add_argument("--itunes-req-per-s", type=float, default=2.0, help="global itunes api token bucket rate (req/s) shared across itunes workers")
    p.add_argument("--itunes-bucket-capacity", type=float, default=8.0, help="itunes api token bucket burst capacity")
    p.add_argument("--itunes-aimd", action="store_true",
                   help="pace the itunes search api with a global aimd pacer (multiplicative decrease + cooldown on 429, additive ramp on clean windows) instead of the fixed token bucket; ceiling stays --itunes-req-per-s")
    p.add_argument("--itunes-pacer-min-rate", type=float, default=0.2, help="itunes aimd pacer floor (req/s)")
    p.add_argument("--itunes-pacer-cooldown-s", type=float, default=20.0, help="itunes aimd base cooldown on a 429 (escalates x1.5 on repeat hits, cap 8x)")
    p.add_argument("--itunes-pacer-clean-window-s", type=float, default=30.0, help="clean seconds without a 429 before the itunes pacer ramps back up")
    p.add_argument("--itunes-pacer-additive-step", type=float, default=0.1, help="itunes aimd additive ramp step (req/s) per clean window")
    p.add_argument("--download-workers", type=int, default=20, help="concurrent cdn preview downloader workers")
    p.add_argument("--dl-max-attempts", type=int, default=2, help="max immediate attempts per preview for non-429 transient errors (resets/5xx); 429s are deferred instead")
    p.add_argument("--dl-backoff-base-s", type=float, default=2.0, help="base seconds for non-429 transient retry backoff (doubled per attempt, plus jitter)")
    p.add_argument("--dl-max-defers", type=int, default=3, help="max times a 429'd candidate is deferred+re-queued before counting as an error")
    p.add_argument("--dl-defer-delay-s", type=float, default=120.0, help="seconds a 429-deferred candidate waits before re-offer")
    p.add_argument("--defer-queue-max", type=int, default=20000, help="bounded queue of 429-deferred candidates")
    p.add_argument("--pacer-start-rate", type=float, default=5.0, help="global aimd pacer start rate (req/s) for the deezer cdn (must stay <= tripwire)")
    p.add_argument("--pacer-max-rate", type=float, default=10.0, help="global aimd pacer HARD CEILING (req/s) for the deezer cdn — never ramp into the sticky per-ip penalty zone (>~20 req/s)")
    p.add_argument("--pacer-min-rate", type=float, default=1.0, help="global aimd pacer min rate (req/s) after multiplicative decrease")
    p.add_argument("--pacer-burst", type=float, default=8.0, help="global aimd pacer token bucket burst capacity")
    p.add_argument("--pacer-cooldown-s", type=float, default=10.0, help="base global cooldown pause on a cdn 429 (escalates x1.5 on repeat hits, cap 8x)")
    p.add_argument("--pacer-clean-window-s", type=float, default=15.0, help="clean seconds without 429 before the pacer ramps up additively")
    p.add_argument("--pacer-additive-step", type=float, default=1.0, help="additive rate increase (req/s) per clean window")
    p.add_argument("--download-queue-max", type=int, default=500, help="bounded resolved-url queue (preview urls expire in ~15-30m)")
    p.add_argument("--task-queue-max", type=int, default=256, help="bounded artist/track task queue (per source)")
    p.add_argument("--max-albums-per-artist", type=int, default=10)
    p.add_argument("--itunes-limit", type=int, default=200)
    p.add_argument("--itunes-country", type=str, default="US")
    p.add_argument("--heartbeat-sec", type=float, default=DEFAULT_HEARTBEAT_SEC)
    p.add_argument("--resolve-only", action="store_true", help="dry run: resolve + match stats only, no download/upload")
    p.add_argument("--verify-with-ffprobe", action="store_true",
                   help="force the ffprobe subprocess for every track instead of in-process header parsing "
                        "(header parsing falls back to ffprobe automatically on ambiguous headers)")
    p.add_argument("--upload-workers", type=int, default=3)
    p.add_argument("--enable-bandcamp-tail", action="store_true",
                   help="fallback tail: resolve deezer+itunes-missed artists via bandcamp public pages")
    p.add_argument("--bandcamp-interval-s", type=float, default=1.5, help="min seconds between bandcamp page requests")
    p.add_argument("--bandcamp-max-albums", type=int, default=4)
    p.add_argument("--bandcamp-max-tracks-per-artist", type=int, default=40)
    p.add_argument("--bandcamp-max-bytes", type=int, default=600_000,
                   help="bounded prefix bytes per bandcamp full-track stream (~37s at 128kbps)")
    p.add_argument("--bandcamp-max-consecutive-challenges", type=int, default=3,
                   help="disable the bandcamp tail cleanly after this many consecutive CAPTCHA/Cloudflare challenges")
    return p.parse_args(argv)


def _default_work_dir(*, min_free_gib: float = DEFAULT_MIN_FREE_DISK_GIB) -> Path:
    """Pick the first writable workdir that actually has enough free capacity (not just 2-byte writable)."""
    required_gib = float(min_free_gib) + 1.0
    for cand in (Path("/dev/shm/wave0_preview_tmp"), Path("/content/wave0_preview_tmp")):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            ok, _free_g = check_disk_guard(cand, required_gib)
            if not ok:
                continue
            probe = cand / ".write_probe"
            probe.write_bytes(b"ok")
            probe.unlink()
            return cand
        except OSError:
            continue
    return Path.cwd() / "wave0_preview_tmp"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    work_dir = args.work_dir or _default_work_dir()
    work_dir.mkdir(parents=True, exist_ok=True)

    # ---- load targets ----
    rows = list(T.iter_zstd_jsonl(args.targets))
    part_index = args.shard_index if args.partition_index is None else args.partition_index
    num_parts = args.num_shards if args.num_partitions is None else args.num_partitions
    if num_parts > 1 and not 0 <= part_index < num_parts:
        raise SystemExit(f"FAIL-CLOSED: partition index {part_index} out of range for {num_parts} partitions")
    rows = partition_targets(rows, shard_index=part_index, num_shards=num_parts)
    artist_rows = [r for r in rows if r.get("record_type") == "artist_target"]
    track_rows = [r for r in rows if r.get("record_type") == "track"]
    if args.max_artists:
        artist_rows = artist_rows[: args.max_artists]
    print(f"[harvest] targets: {len(artist_rows):,} artist + {len(track_rows):,} track rows "
          f"(drive shard {args.shard_index}, partition {part_index}/{num_parts})", flush=True)

    # ---- fail-closed zero-leakage blocklist + covered sets (read-only) ----
    print("[harvest] loading catalog + phase-1 coverage and blocklist (fail-closed)...", flush=True)
    data_dir = args.data_dir
    outputs_dir = args.outputs_dir
    catalog = T.load_catalog_coverage(data_dir, data_dir / "wave4_v231_polish_embeddings")
    phase1 = T.load_phase1_coverage(outputs_dir)
    covered_keys = set(catalog["covered_keys"]) | set(phase1["covered_keys"])
    blocklist = T.load_blocklist(data_dir, outputs_dir / "lb_user_scale", catalog["artist_ids"])
    print(f"[harvest] covered_keys={len(covered_keys):,} blocklist art_norm={len(blocklist.blocked_art_norm):,}", flush=True)

    target_track_keys = {str(r["target_key"]) for r in track_rows}
    target_artist_keys = {str(r["norm_artist"]) for r in artist_rows}
    # artist -> requested track keys index (for per-artist track matching)
    artist_track_keys: dict[str, set[str]] = {}
    for r in track_rows:
        artist_track_keys.setdefault(str(r["norm_artist"]), set()).add(str(r["target_key"]))

    stats = HarvesterStats()
    packer: PreviewShardPacker | None = None
    if not args.resolve_only:
        token, provider = _load_drive_access_token(token_file=args.drive_token_file, sa_file=args.drive_sa_file)
        drive = DriveV3Client(provider, chunk_bytes=DEFAULT_UPLOAD_CHUNK_BYTES)
        folder_id = drive.ensure_folder_path(args.drive_folder)
        resume_from = tuple(int(x) for x in args.resume_from_shards.split(",") if x.strip()) if args.resume_from_shards.strip() else ()
        packer = PreviewShardPacker(
            work_dir,
            drive,
            folder_id,
            shard_index=args.shard_index,
            resume_from_shards=resume_from,
            target_shard_bytes=int(args.target_shard_gb * (1024**3)),
            min_free_disk_gib=args.min_free_disk_gib,
            max_upload_bytes=int(args.max_upload_gb * (1024**3)) if args.max_upload_gb > 0 else 0,
            stats=stats,
            upload_workers=args.upload_workers,
        )
        added = packer.sync_resume_from_drive()
        print(f"[harvest] resume sync: {added:,} completed ids merged from Drive sidecars", flush=True)

    ctx = PipelineContext(
        args=args,
        artist_rows=artist_rows,
        track_rows=track_rows,
        covered_keys=covered_keys,
        blocklist=blocklist,
        target_track_keys=target_track_keys,
        target_artist_keys=target_artist_keys,
        artist_track_keys=artist_track_keys,
        packer=packer,
        stats=stats,
        work_dir=work_dir,
        resolve_only=args.resolve_only,
    )
    print(
        f"[harvest] pipeline: deezer_workers={args.deezer_workers} deezer_req_per_s={args.deezer_req_per_s} "
        f"itunes_workers={args.itunes_workers} itunes_req_per_s={args.itunes_req_per_s} "
        f"download_workers={args.download_workers} dl_queue_max={args.download_queue_max} dl_attempts={args.dl_max_attempts} "
        f"pacer_start={args.pacer_start_rate}/s pacer_max={args.pacer_max_rate}/s (HARD CEILING) defer_delay={args.dl_defer_delay_s}s "
        f"resolve_only={args.resolve_only} disable_deezer={args.disable_deezer} itunes_aimd={args.itunes_aimd}",
        flush=True,
    )

    def _heartbeat() -> None:
        while not ctx.stop.wait(args.heartbeat_sec):
            el = time.perf_counter() - t0
            rate = stats.tracks_ok / el if el > 0 else 0.0
            dzr, dz4, dzq = ctx.dz_counters.snapshot()
            itr, it4, _itq = ctx.it_counters.snapshot()
            prate, pcd, p429 = ctx.pacer.snapshot()
            itp = ""
            if ctx.itunes_pacer is not None:
                ipr, icd, _i429 = ctx.itunes_pacer.snapshot()
                itp = f" it_pacer={ipr:.2f}/s it_cd={icd:.0f}s"
            print(
                f"[heartbeat] {el:.0f}s ok={stats.tracks_ok:,} (dz={stats.tracks_ok_deezer:,} it={stats.tracks_ok_itunes:,} bc={stats.tracks_ok_bandcamp:,}) "
                f"resolved={stats.resolved_candidates:,} dl={stats.dl_files:,} retries={stats.dl_retries:,} defer={stats.dl_deferred:,}/{ctx.defer_q.qsize()} "
                f"skip_covered={stats.tracks_skip_covered:,} skip_blocked={stats.tracks_skip_blocked:,} "
                f"skip_dup={stats.tracks_skip_duplicate:,} skip_baddir={stats.tracks_skip_bad_duration:,} "
                f"ffprobe_fb={stats.probe_ffprobe_fallbacks:,} "
                f"err={stats.tracks_err:,} q_task={ctx.task_q.qsize()} q_it={ctx.it_task_q.qsize()} q_dl={ctx.dl_q.qsize()} "
                f"up={stats.bytes_uploaded / (1024**3):.2f} GiB shards={stats.shards_uploaded} rate={rate:.2f} tracks/s "
                f"pacer={prate:.1f}/s cd={pcd:.0f}s p429={p429} "
                f"dz_req={dzr} (429={dz4} quota={dzq}) it_req={itr} (429={it4}){itp}",
                flush=True,
            )

    hb = threading.Thread(target=_heartbeat, daemon=True, name="heartbeat")
    hb.start()

    try:
        run_pipeline(ctx)
    finally:
        if packer is not None:
            try:
                packer.flush_shard(wait=True)
            finally:
                packer.close()

    if ctx.cap_hit:
        print("[harvest] upload cap reached, stopping cleanly", flush=True)

    el = time.perf_counter() - t0
    dzr, dz4, dzq = ctx.dz_counters.snapshot()
    itr, it4, _itq = ctx.it_counters.snapshot()
    summary = {
        "schema_version": SCHEMA_VERSION,
        "mode": "resolve_only" if args.resolve_only else "harvest",
        "wall_s": round(el, 1),
        "artist_targets": len(artist_rows),
        "track_targets": len(track_rows),
        "resolved_candidates": stats.resolved_candidates,
        "tracks_ok": stats.tracks_ok,
        "tracks_ok_deezer": stats.tracks_ok_deezer,
        "tracks_ok_itunes": stats.tracks_ok_itunes,
        "tracks_ok_bandcamp": stats.tracks_ok_bandcamp,
        "skip_covered": stats.tracks_skip_covered,
        "skip_blocked": stats.tracks_skip_blocked,
        "skip_not_target": stats.tracks_skip_not_target,
        "skip_duplicate": stats.tracks_skip_duplicate,
        "skip_bad_duration": stats.tracks_skip_bad_duration,
        "skip_resume": stats.tracks_skip_resume,
        "skip_deezer_disabled": stats.tracks_skip_deezer_disabled,
        "errors": stats.tracks_err,
        "deezer_errors": stats.deezer_errors,
        "itunes_misses": stats.itunes_misses,
        "itunes_miss_dropped": stats.itunes_miss_dropped,
        "shards_uploaded": stats.shards_uploaded,
        "bytes_packed": stats.bytes_packed,
        "bytes_uploaded": stats.bytes_uploaded,
        "downloaded_files": stats.dl_files,
        "download_retries": stats.dl_retries,
        "download_deferred": stats.dl_deferred,
        "pacer_429_events": ctx.pacer.snapshot()[2],
        "pacer_final_rate": round(ctx.pacer.snapshot()[0], 2),
        "download_mb": round(stats.dl_bytes / 1e6, 2),
        "download_seconds": round(stats.dl_seconds, 2),
        "download_mbps": round(stats.dl_bytes / 1e6 / stats.dl_seconds, 2) if stats.dl_seconds > 0 else 0.0,
        "avg_kb_per_track": round(stats.dl_bytes / 1024 / stats.dl_files, 1) if stats.dl_files else 0.0,
        "tracks_per_sec": round(stats.tracks_ok / el, 3) if el > 0 else 0.0,
        "deezer_requests": dzr,
        "deezer_429": dz4,
        "deezer_quota_errors": dzq,
        "itunes_requests": itr,
        "itunes_429": it4,
        "itunes_pacer_429_events": ctx.itunes_pacer.snapshot()[2] if ctx.itunes_pacer is not None else 0,
        "deezer_disabled": bool(args.disable_deezer),
        "cap_hit": bool(ctx.cap_hit),
        "pipeline": {
            "deezer_workers": args.deezer_workers,
            "deezer_req_per_s": args.deezer_req_per_s,
            "itunes_workers": args.itunes_workers,
            "itunes_req_per_s": args.itunes_req_per_s,
            "download_workers": args.download_workers,
            "download_queue_max": args.download_queue_max,
            "pacer_max_rate": args.pacer_max_rate,
        },
        "bandcamp_enabled": bool(args.enable_bandcamp_tail),
        "bandcamp_artists_tried": stats.bandcamp_artists_tried,
        "bandcamp_artists_hit": stats.bandcamp_artists_hit,
        "bandcamp_streams": stats.bandcamp_streams,
        "bandcamp_challenges": stats.bandcamp_challenges,
        "probe_ffprobe_fallbacks": stats.probe_ffprobe_fallbacks,
        "verify_with_ffprobe": bool(args.verify_with_ffprobe),
        "finished_utc": utc_now(),
    }
    print("[summary] " + json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
