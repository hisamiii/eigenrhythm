"""minimal client for a local slskd daemon's REST API (https://github.com/slskd/slskd, /api/v0).

config-driven: `slskd.url` and `slskd.api_key_file` (a file holding an API key that slskd was
configured with). this module never reads slskd's own config or any soulseek credentials.

flow for a promoted recommendation: search -> wait for responses -> pick the best lossless file
(free upload slot, speed, queue) -> enqueue the download -> once complete, run audio.quality on it
before it is moved out of staging."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import PurePath

import httpx

from eigenrhythm.config import Config
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)

LOSSLESS_EXT = {"flac", "wav", "aiff", "ape", "wv", "alac"}


@dataclass
class Candidate:
    username: str
    filename: str
    size: int
    extension: str
    bitrate: int | None
    sample_rate: int | None
    bit_depth: int | None
    length: int | None
    free_slot: bool
    speed: int
    queue: int

    @property
    def lossless(self) -> bool:
        return self.extension.lower().lstrip(".") in LOSSLESS_EXT


class SlskdClient:
    def __init__(self, url: str, api_key: str | None = None, transport: httpx.BaseTransport | None = None,
                 timeout: float = 30.0):
        headers = {"X-API-Key": api_key} if api_key else {}
        self.http = httpx.Client(base_url=url.rstrip("/") + "/api/v0", headers=headers, timeout=timeout,
                                 transport=transport)

    @classmethod
    def from_config(cls, cfg: Config, transport: httpx.BaseTransport | None = None) -> "SlskdClient":
        return cls(cfg.get("slskd.url", "http://localhost:5030"), cfg.read_secret("slskd.api_key_file"),
                   transport=transport)

    def _ok(self, r: httpx.Response) -> httpx.Response:
        if r.status_code == 401:
            raise PermissionError("slskd rejected the request: set slskd.api_key_file")
        r.raise_for_status()
        return r

    def application(self) -> dict:
        return self._ok(self.http.get("/application")).json()

    def available(self) -> bool:
        try:
            self.application()
            return True
        except (httpx.HTTPError, PermissionError):
            return False

    def start_search(self, text: str, timeout_ms: int = 15000) -> str:
        sid = str(uuid.uuid4())
        self._ok(self.http.post("/searches", json={"id": sid, "searchText": text, "searchTimeout": timeout_ms,
                                                   "filterResponses": True, "minimumResponseFileCount": 1}))
        return sid

    def search_state(self, sid: str) -> dict:
        return self._ok(self.http.get(f"/searches/{sid}")).json()

    def responses(self, sid: str) -> list[dict]:
        return self._ok(self.http.get(f"/searches/{sid}/responses")).json()

    def delete_search(self, sid: str) -> None:
        self.http.delete(f"/searches/{sid}")

    def search(self, text: str, wait_s: float = 20.0, poll_s: float = 1.0) -> list[Candidate]:
        sid = self.start_search(text, int(wait_s * 1000))
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait_s + 5:
            st = self.search_state(sid)
            if st.get("isComplete") or st.get("state", "").startswith("Completed"):
                break
            time.sleep(poll_s)
        out = parse_responses(self.responses(sid))
        self.delete_search(sid)
        return out

    def enqueue(self, c: Candidate) -> None:
        self._ok(self.http.post(f"/transfers/downloads/{c.username}", json=[{"filename": c.filename, "size": c.size}]))

    def downloads(self) -> list[dict]:
        return self._ok(self.http.get("/transfers/downloads")).json()

    def browse_user(self, username: str) -> dict:
        """fetch a peer's shared directory listing from slskd."""
        return self._ok(self.http.get(f"/users/{username}/browse")).json()


def parse_responses(responses: list[dict]) -> list[Candidate]:
    out = []
    for r in responses:
        for f in r.get("files", []):
            ext = f.get("extension") or PurePath(f["filename"].replace("\\", "/")).suffix.lstrip(".")
            out.append(Candidate(r.get("username", ""), f["filename"], int(f.get("size", 0)), ext.lower(),
                                 f.get("bitRate"), f.get("sampleRate"), f.get("bitDepth"), f.get("length"),
                                 bool(r.get("hasFreeUploadSlot")), int(r.get("uploadSpeed", 0)),
                                 int(r.get("queueLength", 0))))
    return out


def rank_candidates(cands: list[Candidate], artist: str, title: str) -> list[Candidate]:
    """relevance first, then lossless, free slot, short queue, speed."""
    from rapidfuzz import fuzz

    want_a = norm_artist(artist)
    want_t = norm_title(title)
    want = f"{want_a} {want_t}".strip() or f"{artist} {title}".casefold()

    def key(c: Candidate):
        p = PurePath(c.filename.replace("\\", "/"))
        stem = p.stem
        ctx = f"{p.parent.name} {stem}"
        t_rel = fuzz.token_set_ratio(want_t, norm_title(stem)) if want_t else fuzz.token_set_ratio(want, stem.casefold())
        a_rel = fuzz.token_set_ratio(want_a, norm_artist(ctx)) if want_a else 100.0
        rel = 0.5 * t_rel + 0.5 * a_rel
        good_match = (t_rel >= 70 and a_rel >= 65) if (want_a and want_t) else (rel >= 70)
        return (good_match, c.lossless, round(rel, 1), c.free_slot, -c.queue, c.speed, c.size)

    return sorted(cands, key=key, reverse=True)
