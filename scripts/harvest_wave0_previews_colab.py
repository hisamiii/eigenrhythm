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
  - Artist-first batch resolution: 1 Deezer artist search + `/artist/{id}/top?limit=100` +
    `/artist/{id}/albums` -> `/album/{id}/tracks`, plus 1 iTunes `entity=song&limit=200`
    artist-term call, yield 50-300 preview URLs per artist instead of 1-track-per-request.
  - Polite rate limiting with 429 backoff on both APIs; heartbeat print <= every 60s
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
from typing import Any, Callable, Mapping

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
# Polite public-API client (Deezer + iTunes) with 429 backoff
# ---------------------------------------------------------------------------


class PoliteApiClient:
    """Minimal JSON GET client with per-host min-interval pacing and 429 backoff."""

    def __init__(self, *, min_interval_s: float, max_retries: int = 4, timeout_s: float = 30.0) -> None:
        self.min_interval_s = float(min_interval_s)
        self.max_retries = int(max_retries)
        self.timeout_s = float(timeout_s)
        self._last_request_at = 0.0
        self._lock = threading.Lock()
        self.n_requests = 0
        self.n_429 = 0

    def _pace(self) -> None:
        with self._lock:
            wait = self.min_interval_s - (time.monotonic() - self._last_request_at)
            if wait > 0:
                time.sleep(wait)
            self._last_request_at = time.monotonic()

    def get_json(self, url: str) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            self._pace()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    self.n_requests += 1
                    return json.loads(r.read().decode("utf-8", errors="ignore"))
            except urllib.error.HTTPError as exc:
                self.n_requests += 1
                if exc.code == 429:
                    self.n_429 += 1
                    retry_after = float(exc.headers.get("Retry-After") or 0) if exc.headers else 0.0
                    time.sleep(max(retry_after, min(2.0**attempt, 30.0)))
                    last_exc = exc
                    continue
                if exc.code in (500, 502, 503, 504):
                    time.sleep(min(2.0**attempt, 30.0))
                    last_exc = exc
                    continue
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(min(2.0**attempt, 30.0))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"GET {url} failed after {self.max_retries} retries")

    def get_bytes(self, url: str) -> bytes:
        self._pace()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            self.n_requests += 1
            return r.read()


# ---------------------------------------------------------------------------
# Deezer + iTunes resolvers (artist-first batch resolution)
# ---------------------------------------------------------------------------


def deezer_search_artist_id(client: PoliteApiClient, artist_name: str) -> int | None:
    q = urllib.parse.quote(artist_name)
    doc = client.get_json(f"{DEEZER_API_BASE}/search/artist?q={q}&limit=1")
    data = doc.get("data") or []
    if not data:
        return None
    try:
        return int(data[0]["id"])
    except (KeyError, TypeError, ValueError):
        return None


def deezer_artist_tracks(client: PoliteApiClient, artist_id: int, *, max_albums: int = 10) -> list[dict[str, Any]]:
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


def deezer_search_tracks(client: PoliteApiClient, query: str, *, limit: int = 25) -> list[dict[str, Any]]:
    q = urllib.parse.quote(query)
    doc = client.get_json(f"{DEEZER_API_BASE}/search/track?q={q}&limit={limit}")
    return list(doc.get("data") or [])


def itunes_search_artist_songs(client: PoliteApiClient, artist_name: str, *, limit: int = 200, country: str = "US") -> list[dict[str, Any]]:
    """One call yields up to `limit` song results with previewUrl for an artist term."""
    term = urllib.parse.quote(artist_name)
    doc = client.get_json(
        f"{ITUNES_API_BASE}/search?term={term}&entity=song&attribute=artistTerm&limit={limit}&country={country}"
    )
    return list(doc.get("results") or [])


def itunes_search_track(client: PoliteApiClient, artist: str, title: str, *, limit: int = 25, country: str = "US") -> list[dict[str, Any]]:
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
    """Deterministic blake2b partition of target rows across harvester shards."""
    if num_shards <= 1:
        return list(rows)
    out = []
    for r in rows:
        key = str(r.get("target_key") or r.get("norm_artist") or "")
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
    accept_keys: set[str] | None = None,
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
    tracks_err: int = 0
    resolved_candidates: int = 0
    shards_uploaded: int = 0
    bytes_packed: int = 0
    bytes_uploaded: int = 0
    bandcamp_artists_tried: int = 0
    bandcamp_artists_hit: int = 0
    bandcamp_streams: int = 0
    bandcamp_challenges: int = 0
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
        """Merge completed candidate IDs from remote Drive `.tar.json` sidecars (fail-closed pairing)."""
        added = 0
        sidecars = self.drive.list_files(self.folder_id, suffix=".tar.json")
        remote_tars = self.drive.list_files(self.folder_id, suffix=".tar")
        remote_tar_names = {str(t.get("name", "")) for t in remote_tars}
        prefix = f"{SHARD_PREFIX}_{self.shard_index:04d}_"
        max_part = self.part_idx - 1
        for sc in sidecars:
            name = str(sc.get("name", ""))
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
            part_str = name[len(prefix): -len(".tar.json")]
            if part_str.isdigit():
                max_part = max(max_part, int(part_str))
        for tf_item in remote_tars:
            tname = str(tf_item.get("name", ""))
            if tname.startswith(prefix) and tname.endswith(".tar"):
                part_str = tname[len(prefix): -len(".tar")]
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
# Resolution + download pipeline
# ---------------------------------------------------------------------------


def resolve_artist_batch(
    artist_name: str,
    *,
    deezer: PoliteApiClient,
    itunes: PoliteApiClient,
    deezer_artist_id_hint: str = "",
    max_albums: int = 10,
    itunes_limit: int = 200,
    itunes_country: str = "US",
) -> list[dict[str, Any]]:
    """Artist-first batch resolution across Deezer + iTunes; returns raw candidates."""
    cands: list[dict[str, Any]] = []
    dz_id: int | None = None
    if deezer_artist_id_hint:
        try:
            dz_id = int(deezer_artist_id_hint)
        except ValueError:
            dz_id = None
    if dz_id is None:
        try:
            dz_id = deezer_search_artist_id(deezer, artist_name)
        except Exception:  # noqa: BLE001
            dz_id = None
    if dz_id is not None:
        try:
            for t in deezer_artist_tracks(deezer, dz_id, max_albums=max_albums):
                c = dz_track_to_candidate(t, fallback_artist=artist_name)
                if c is not None:
                    cands.append(c)
        except Exception:  # noqa: BLE001
            pass
    try:
        for r in itunes_search_artist_songs(itunes, artist_name, limit=itunes_limit, country=itunes_country):
            c = it_track_to_candidate(r)
            if c is not None:
                cands.append(c)
    except Exception:  # noqa: BLE001
        pass
    return cands


def resolve_track_pair(
    artist: str,
    title: str,
    *,
    deezer: PoliteApiClient,
    itunes: PoliteApiClient,
    itunes_country: str = "US",
) -> list[dict[str, Any]]:
    """Per-track fallback resolution (slower path) via Deezer + iTunes track search."""
    cands: list[dict[str, Any]] = []
    try:
        for t in deezer_search_tracks(deezer, f"{artist} {title}", limit=10):
            c = dz_track_to_candidate(t, fallback_artist=artist)
            if c is not None:
                cands.append(c)
    except Exception:  # noqa: BLE001
        pass
    try:
        for r in itunes_search_track(itunes, artist, title, limit=10, country=itunes_country):
            c = it_track_to_candidate(r)
            if c is not None:
                cands.append(c)
    except Exception:  # noqa: BLE001
        pass
    return cands


def download_preview_to_file(url: str, dest: Path, *, timeout_s: float = 60.0, max_bytes: int = 0) -> tuple[int, float]:
    """Download a preview URL immediately (URLs expire fast); returns (bytes, seconds).

    `max_bytes > 0` requests a bounded prefix via HTTP Range (used for bandcamp
    full-track streams, where only the first ~30-40s are wanted).
    """
    t0 = time.perf_counter()
    headers = {"User-Agent": USER_AGENT}
    if max_bytes > 0:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        data = r.read()
    dt = time.perf_counter() - t0
    if max_bytes > 0:
        data = data[:max_bytes]
    dest.write_bytes(data)
    return len(data), dt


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
    p.add_argument("--target-shard-gb", type=float, default=DEFAULT_TARGET_SHARD_GB)
    p.add_argument("--min-free-disk-gib", type=float, default=DEFAULT_MIN_FREE_DISK_GIB)
    p.add_argument("--max-upload-gb", type=float, default=DEFAULT_MAX_UPLOAD_GB_24H, help="24h safety ceiling; 0 = unlimited")
    p.add_argument("--max-tracks", type=int, default=0, help="0 = unlimited")
    p.add_argument("--max-artists", type=int, default=0, help="0 = unlimited artist targets")
    p.add_argument("--deezer-interval-s", type=float, default=0.15, help="min seconds between Deezer API calls (50 req/5s limit)")
    p.add_argument("--itunes-interval-s", type=float, default=3.1, help="min seconds between iTunes API calls (~20 req/min limit)")
    p.add_argument("--max-albums-per-artist", type=int, default=10)
    p.add_argument("--itunes-limit", type=int, default=200)
    p.add_argument("--itunes-country", type=str, default="US")
    p.add_argument("--heartbeat-sec", type=float, default=DEFAULT_HEARTBEAT_SEC)
    p.add_argument("--resolve-only", action="store_true", help="dry run: resolve + match stats only, no download/upload")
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


def _default_work_dir() -> Path:
    for cand in (Path("/dev/shm/wave0_preview_tmp"), Path("/content/wave0_preview_tmp")):
        try:
            cand.mkdir(parents=True, exist_ok=True)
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
    rows = partition_targets(rows, shard_index=args.shard_index, num_shards=args.num_shards)
    artist_rows = [r for r in rows if r.get("record_type") == "artist_target"]
    track_rows = [r for r in rows if r.get("record_type") == "track"]
    if args.max_artists:
        artist_rows = artist_rows[: args.max_artists]
    print(f"[harvest] targets: {len(artist_rows):,} artist + {len(track_rows):,} track rows (shard {args.shard_index}/{args.num_shards})", flush=True)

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
    deezer = PoliteApiClient(min_interval_s=args.deezer_interval_s)
    itunes = PoliteApiClient(min_interval_s=args.itunes_interval_s)

    packer: PreviewShardPacker | None = None
    drive = None
    if not args.resolve_only:
        token, provider = _load_drive_access_token(token_file=args.drive_token_file, sa_file=args.drive_sa_file)
        drive = DriveV3Client(provider, chunk_bytes=DEFAULT_UPLOAD_CHUNK_BYTES)
        folder_id = drive.ensure_folder_path(args.drive_folder)
        packer = PreviewShardPacker(
            work_dir,
            drive,
            folder_id,
            shard_index=args.shard_index,
            target_shard_bytes=int(args.target_shard_gb * (1024**3)),
            min_free_disk_gib=args.min_free_disk_gib,
            max_upload_bytes=int(args.max_upload_gb * (1024**3)) if args.max_upload_gb > 0 else 0,
            stats=stats,
            upload_workers=args.upload_workers,
        )
        added = packer.sync_resume_from_drive()
        print(f"[harvest] resume sync: {added:,} completed ids merged from Drive sidecars", flush=True)

    stop = threading.Event()

    def _heartbeat() -> None:
        while not stop.wait(args.heartbeat_sec):
            el = time.perf_counter() - t0
            rate = stats.tracks_ok / el if el > 0 else 0.0
            print(
                f"[heartbeat] {el:.0f}s ok={stats.tracks_ok:,} resolved={stats.resolved_candidates:,} "
                f"skip_covered={stats.tracks_skip_covered:,} skip_blocked={stats.tracks_skip_blocked:,} "
                f"err={stats.tracks_err:,} up={stats.bytes_uploaded / (1024**3):.2f} GiB "
                f"shards={stats.shards_uploaded} rate={rate:.2f} tracks/s "
                f"dz_req={deezer.n_requests} (429={deezer.n_429}) it_req={itunes.n_requests} (429={itunes.n_429})",
                flush=True,
            )

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()

    seen_keys: set[str] = set()
    accepted_artists: set[str] = set()
    n_downloaded = 0
    dl_bytes = 0
    dl_seconds = 0.0
    tmp_dir = work_dir / "dl_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _handle_candidate(cand: dict[str, Any], *, want_key: str | None = None) -> bool:
        """Filter, download immediately, verify, pack. Returns True when packed (or counted in resolve-only)."""
        nonlocal n_downloaded, dl_bytes, dl_seconds
        stats.resolved_candidates += 1
        key0 = candidate_norm_key(cand)
        na0 = key0.split("||", 1)[0] if key0 else ""
        if want_key is not None:
            accept_keys: set[str] | None = {want_key}
            accept_artists: set[str] | None = None
        else:
            per_artist = artist_track_keys.get(na0)
            if per_artist:
                # artist has explicit track targets: accept exactly those keys (plus global track targets)
                accept_keys = set(per_artist) | target_track_keys
                accept_artists = None
            else:
                accept_keys = target_track_keys
                accept_artists = target_artist_keys
        ok, reason = filter_candidate(
            cand,
            covered_keys=covered_keys,
            blocklist=blocklist,
            accept_keys=accept_keys,
            accept_artists=accept_artists,
            seen_keys=seen_keys,
        )
        if not ok:
            if reason == "already_covered":
                stats.tracks_skip_covered += 1
            elif reason.startswith("blocked:"):
                stats.tracks_skip_blocked += 1
            elif reason == "not_a_target":
                stats.tracks_skip_not_target += 1
            elif reason == "duplicate":
                stats.tracks_skip_duplicate += 1
            return False
        key = reason
        seen_keys.add(key)
        accepted_artists.add(key.split("||", 1)[0])
        na, nt = key.split("||", 1)
        cand = dict(cand)
        cand["norm_artist"] = na
        cand["norm_title"] = nt
        src_id = cand.get("deezer_track_id") or cand.get("itunes_track_id") or cand.get("bandcamp_track_id") or key
        cand["candidate_id"] = f"{cand['source']}:{src_id}"
        if args.resolve_only:
            stats.tracks_ok += 1
            return True
        # download immediately (preview URLs expire quickly)
        arc = preview_arcname(cand)
        dest = tmp_dir / arc
        is_bc = cand.get("source") == "bandcamp_preview"
        try:
            nbytes, dt = download_preview_to_file(
                str(cand["preview_url"]), dest,
                max_bytes=args.bandcamp_max_bytes if is_bc else 0,
            )
        except Exception as exc:  # noqa: BLE001
            stats.tracks_err += 1
            print(f"[dl] error {arc}: {exc}"[:200], flush=True)
            return False
        n_downloaded += 1
        dl_bytes += nbytes
        dl_seconds += dt
        probe = probe_audio_duration(dest)
        dur = float(probe.get("duration_s") or 0.0)
        if is_bc:
            # bandcamp streams are full tracks served as mp3-128; we keep a bounded
            # prefix. ffprobe reports the FULL duration from the xing header even on
            # truncated files, so derive the prefix duration from bytes instead and
            # only require a decodable mp3 stream.
            duration_ok = bool(probe.get("ok")) and nbytes >= 10_000 and (probe.get("codec") or "mp3") == "mp3"
            dur = round(nbytes * 8 / 128_000, 1)  # nominal 128 kbps prefix duration
        else:
            duration_ok = bool(probe.get("ok")) and (PREVIEW_MIN_DURATION_S <= dur <= PREVIEW_MAX_DURATION_S)
        if not duration_ok:
            stats.tracks_skip_bad_duration += 1
            dest.unlink(missing_ok=True)
            return False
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
        assert packer is not None
        packed = packer.add_track(dest, cand, audio_meta)
        dest.unlink(missing_ok=True)
        if packed and args.max_tracks and stats.tracks_ok >= args.max_tracks:
            stop.set()
        return packed

    try:
        # ---- pass 1: artist-first batch resolution ----
        for i, arow in enumerate(artist_rows):
            if stop.is_set():
                break
            name = str(arow.get("artist") or arow.get("norm_artist") or "")
            if not name:
                continue
            cands = resolve_artist_batch(
                name,
                deezer=deezer,
                itunes=itunes,
                deezer_artist_id_hint=str(arow.get("deezer_artist_id") or ""),
                max_albums=args.max_albums_per_artist,
                itunes_limit=args.itunes_limit,
                itunes_country=args.itunes_country,
            )
            for c in cands:
                if stop.is_set():
                    break
                _handle_candidate(c)
            if (i + 1) % 25 == 0:
                el = time.perf_counter() - t0
                print(f"[artist] {i + 1:,}/{len(artist_rows):,} artists resolved, ok={stats.tracks_ok:,}, {el:.0f}s", flush=True)

        # ---- pass 2: per-track fallback for track targets not covered by artist passes ----
        for j, trow in enumerate(track_rows):
            if stop.is_set():
                break
            key = str(trow.get("target_key") or "")
            if key in seen_keys:
                continue
            artist = str(trow.get("artist") or trow.get("norm_artist") or "")
            title = str(trow.get("title") or trow.get("norm_title") or "")
            if not artist or not title:
                continue
            cands = resolve_track_pair(artist, title, deezer=deezer, itunes=itunes, itunes_country=args.itunes_country)
            for c in cands:
                if stop.is_set():
                    break
                _handle_candidate(c, want_key=key)
            if (j + 1) % 250 == 0:
                print(f"[track] {j + 1:,}/{len(track_rows):,} track targets resolved, ok={stats.tracks_ok:,}", flush=True)

        # ---- pass 3 (optional): bandcamp fallback tail for deezer+itunes-missed artists ----
        if args.enable_bandcamp_tail and not stop.is_set():
            bc = BandcampClient(min_interval_s=args.bandcamp_interval_s)
            consecutive_challenges = 0
            tail_artists = [r for r in artist_rows if str(r.get("norm_artist") or "") not in accepted_artists]
            print(f"[bandcamp] tail enabled: {len(tail_artists):,} artists missed by deezer+itunes passes", flush=True)
            for k, arow in enumerate(tail_artists):
                if stop.is_set():
                    break
                if consecutive_challenges >= args.bandcamp_max_consecutive_challenges:
                    print("[bandcamp] consecutive challenge limit reached; disabling tail cleanly (no bypass attempted)", flush=True)
                    break
                name = str(arow.get("artist") or arow.get("norm_artist") or "")
                if not name:
                    continue
                stats.bandcamp_artists_tried += 1
                streams, bst = bandcamp_artist_streams(
                    bc, name,
                    max_albums=args.bandcamp_max_albums,
                    max_tracks=args.bandcamp_max_tracks_per_artist,
                )
                if bst.get("challenge"):
                    consecutive_challenges += 1
                    stats.bandcamp_challenges += 1
                else:
                    consecutive_challenges = 0
                if streams:
                    stats.bandcamp_artists_hit += 1
                    stats.bandcamp_streams += len(streams)
                for c in streams:
                    if stop.is_set():
                        break
                    _handle_candidate(c)
                if (k + 1) % 10 == 0:
                    print(f"[bandcamp] {k + 1:,}/{len(tail_artists):,} tried, hit={stats.bandcamp_artists_hit:,}, "
                          f"streams={stats.bandcamp_streams:,}, challenges={stats.bandcamp_challenges}", flush=True)
            print(f"[bandcamp] tail done: tried={stats.bandcamp_artists_tried:,} hit={stats.bandcamp_artists_hit:,} "
                  f"streams={stats.bandcamp_streams:,} 429={bc.n_429} 403={bc.n_403} challenges={bc.n_challenges}", flush=True)
    except DailyUploadCapReached as exc:
        print(f"[harvest] upload cap reached, stopping cleanly: {exc}", flush=True)
    finally:
        stop.set()
        if packer is not None:
            try:
                packer.flush_shard(wait=True)
            finally:
                packer.close()

    el = time.perf_counter() - t0
    summary = {
        "schema_version": SCHEMA_VERSION,
        "mode": "resolve_only" if args.resolve_only else "harvest",
        "wall_s": round(el, 1),
        "artist_targets": len(artist_rows),
        "track_targets": len(track_rows),
        "resolved_candidates": stats.resolved_candidates,
        "tracks_ok": stats.tracks_ok,
        "skip_covered": stats.tracks_skip_covered,
        "skip_blocked": stats.tracks_skip_blocked,
        "skip_not_target": stats.tracks_skip_not_target,
        "skip_duplicate": stats.tracks_skip_duplicate,
        "skip_bad_duration": stats.tracks_skip_bad_duration,
        "skip_resume": stats.tracks_skip_resume,
        "errors": stats.tracks_err,
        "shards_uploaded": stats.shards_uploaded,
        "bytes_packed": stats.bytes_packed,
        "bytes_uploaded": stats.bytes_uploaded,
        "downloaded_files": n_downloaded,
        "download_mb": round(dl_bytes / 1e6, 2),
        "download_seconds": round(dl_seconds, 2),
        "download_mbps": round(dl_bytes / 1e6 / dl_seconds, 2) if dl_seconds > 0 else 0.0,
        "avg_kb_per_track": round(dl_bytes / 1024 / n_downloaded, 1) if n_downloaded else 0.0,
        "tracks_per_sec": round(stats.tracks_ok / el, 3) if el > 0 else 0.0,
        "deezer_requests": deezer.n_requests,
        "deezer_429": deezer.n_429,
        "itunes_requests": itunes.n_requests,
        "itunes_429": itunes.n_429,
        "bandcamp_enabled": bool(args.enable_bandcamp_tail),
        "bandcamp_artists_tried": stats.bandcamp_artists_tried,
        "bandcamp_artists_hit": stats.bandcamp_artists_hit,
        "bandcamp_streams": stats.bandcamp_streams,
        "bandcamp_challenges": stats.bandcamp_challenges,
        "finished_utc": utc_now(),
    }
    print("[summary] " + json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
