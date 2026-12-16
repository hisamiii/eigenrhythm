"""Multi-source pluggable audio resolver cascade.

Resolves tracks from an ordered list of sources (`harvest.audio_resolvers`, default:
`["deezer", "itunes", "ytdlp", "slskd"]`):
- `deezer`: public 30s preview API (fast, no auth)
- `itunes`: Apple iTunes Search 30s preview fallback
- `ytdlp`: Bandcamp, SoundCloud, YouTube Music / YouTube search or direct URL via `yt-dlp`.
  Extracts full 3 structural 15s chunks (`early`, `peak`, `late`) directly into `data/chunks/`
  and discards the temporary full audio file so disk usage stays tiny.
- `slskd`: optional Soulseek audition resolver. Pulls into temp staging, slices 3x15s structural
  chunks, optionally scores + FFT-checks the file, keeps lossless winners in `staging_dir` and
  deletes misses / fake transcodes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rapidfuzz import fuzz

from eigenrhythm.audio.chunks import pack_item
from eigenrhythm.config import Config
from eigenrhythm.harvest.previews import Http, _deezer_track, _itunes_track
from eigenrhythm.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)

DEFAULT_RESOLVERS = ["deezer", "itunes", "ytdlp", "slskd"]


@dataclass
class ResolvedAudio:
    source: str
    source_id: str
    artist: str
    title: str
    album: str | None = None
    duration: float | None = None
    link: str | None = None
    preview_url: str | None = None
    preview_path: str | None = None
    chunks: list[dict] | None = None
    staged_path: str | None = None
    rank: int = 0

    def to_candidate_dict(self, bucket: str, query: str) -> dict:
        return {
            "source": self.source,
            "source_id": self.source_id,
            "bucket": bucket,
            "query": query,
            "artist": self.artist,
            "title": self.title,
            "album": self.album,
            "duration": self.duration,
            "link": self.link,
            "preview_url": self.preview_url,
            "preview_path": self.preview_path,
            "chunks": self.chunks,
            "rank": self.rank,
        }


def configured_resolvers(cfg: Config) -> list[str]:
    raw = cfg.get("harvest.audio_resolvers")
    if not raw:
        return list(DEFAULT_RESOLVERS)
    return [str(r).strip().lower() for r in raw if str(r).strip()]


_UNWANTED_VARIANT_RE = re.compile(
    r"\b(?:karaoke|instrumental|backing\s+track|tribute|in\s+the\s+style\s+of|made\s+famous\s+by|"
    r"8[\s-]?bit|ringtone|lullaby|music\s+box|cover\s+version|piano\s+cover|guitar\s+cover|"
    r"vocals?\s+only|acapella|a\s+cappella|sped\s+up|slowed(?:\s+and\s+reverb)?|nightcore)\b",
    re.IGNORECASE,
)


def _is_unwanted_variant(want_artist: str, want_title: str, cand_artist: str, cand_title: str) -> bool:
    """Reject karaoke/instrumental/tribute/cover/sped-up variants unless explicitly requested."""
    want_blob = f"{want_artist or ''} {want_title or ''}"
    cand_blob = f"{cand_artist or ''} {cand_title or ''}"
    cand_hits = {m.group(0).lower() for m in _UNWANTED_VARIANT_RE.finditer(cand_blob)}
    if not cand_hits:
        return False
    want_hits = {m.group(0).lower() for m in _UNWANTED_VARIANT_RE.finditer(want_blob)}
    return bool(cand_hits - want_hits)


def resolve_deezer(artist: str, title: str, http: Http, cfg: Config) -> ResolvedAudio | None:
    base = cfg.get("harvest.deezer_base", "https://api.deezer.com")
    na, nt = norm_artist(artist), norm_title(title)
    if not na or not nt:
        return None
    res = http.json(f"{base}/search/track", q=f'artist:"{artist}" track:"{title}"', limit=5).get("data", [])
    if not res:
        res = http.json(f"{base}/search/track", q=f"{artist} {title}", limit=5).get("data", [])
    for t in res:
        t_art = (t.get("artist") or {}).get("name", "")
        t_tit = t.get("title", "")
        ca, ct = norm_artist(t_art), norm_title(t_tit)
        if not ca or not ct:
            continue
        if _is_unwanted_variant(artist, title, t_art, t_tit):
            continue
        if fuzz.ratio(ca, na) >= 80 and fuzz.ratio(ct, nt) >= 78:
            c = _deezer_track(t, "resolved", f"{artist} - {title}")
            if c:
                return ResolvedAudio(
                    source="deezer", source_id=c["source_id"], artist=c["artist"], title=c["title"],
                    album=c["album"], duration=c["duration"], link=c["link"],
                    preview_url=c["preview_url"], rank=c["rank"],
                )
    return None


def resolve_itunes(artist: str, title: str, http: Http, cfg: Config) -> ResolvedAudio | None:
    base = cfg.get("harvest.itunes_base", "https://itunes.apple.com")
    na, nt = norm_artist(artist), norm_title(title)
    if not na or not nt:
        return None
    res = http.json(f"{base}/search", term=f"{artist} {title}", entity="song", limit=8)
    for t in res.get("results", []):
        t_art = t.get("artistName") or ""
        t_tit = t.get("trackName") or ""
        ca, ct = norm_artist(t_art), norm_title(t_tit)
        if not ca or not ct:
            continue
        if _is_unwanted_variant(artist, title, t_art, t_tit):
            continue
        if fuzz.ratio(ca, na) >= 80 and fuzz.ratio(ct, nt) >= 78:
            c = _itunes_track(t, "resolved", f"{artist} - {title}")
            if c:
                return ResolvedAudio(
                    source="itunes", source_id=c["source_id"], artist=c["artist"], title=c["title"],
                    album=c["album"], duration=c["duration"], link=c["link"],
                    preview_url=c["preview_url"], rank=0,
                )
    return None


def _ytdlp_bin(cfg: Config) -> str | None:
    configured = cfg.get("harvest.ytdlp_bin", "yt-dlp")
    return shutil.which(configured)


def _ytdlp_queries(artist: str, title: str, url: str | None = None) -> list[str]:
    if url:
        return [url]
    q = f"{artist} {title}".strip()
    return [f"ytsearch1:{q} audio", f"scsearch1:{q}"]


def _ytdlp_metadata_matches(artist: str, title: str, info: dict) -> bool:
    """Verify yt-dlp search result actually matches requested artist + title (fail-closed on empty/karaoke/wrong artist)."""
    if not info:
        return False
    nt = norm_title(title)
    na = norm_artist(artist)
    if not nt:
        return False
    raw_title = " ".join(str(info.get(k) or "") for k in ("title", "track") if info.get(k))
    raw_artist = " ".join(str(info.get(k) or "") for k in ("artist", "uploader", "channel", "creator") if info.get(k))
    if _is_unwanted_variant(artist, title, raw_artist, raw_title):
        return False
    parts = [
        str(info.get("title") or ""),
        str(info.get("track") or ""),
        str(info.get("artist") or ""),
        str(info.get("uploader") or ""),
        str(info.get("channel") or ""),
        str(info.get("creator") or ""),
    ]
    blob = norm_title(" ".join(p for p in parts if p))
    if not blob:
        return False
    t_sim = max(
        fuzz.partial_ratio(nt, blob),
        fuzz.token_set_ratio(nt, blob),
    )
    if t_sim < 72:
        return False
    if na:
        a_blob = norm_artist(" ".join(p for p in parts if p))
        if not a_blob:
            return False
        if len(na) >= 3:
            a_partial = fuzz.partial_ratio(na, a_blob)
            a_tset = fuzz.token_set_ratio(na, a_blob)
            if a_partial < 72 and a_tset < 82:
                return False
        else:
            tokens = set(a_blob.split())
            if na not in tokens and fuzz.ratio(na, a_blob) < 80:
                return False
    return True


def resolve_ytdlp(
    artist: str,
    title: str,
    cfg: Config,
    out_prefix: str | Path,
    url: str | None = None,
    timeout_s: int = 90,
    runner=subprocess.run,
    min_duration: int = 20,
    max_duration: int = 900,
    verify_match: bool = True,
) -> ResolvedAudio | None:
    """Resolve full audio via `yt-dlp` (Bandcamp / SoundCloud / YouTube / YouTube Music).

    Downloads into a temporary directory, extracts 3 structural 15s opus chunks (`early`, `peak`, `late`)
    directly to `out_prefix_{0,1,2}.opus`, and immediately discards the full temp file.
    """
    ytdlp = _ytdlp_bin(cfg)
    if not ytdlp:
        log.debug("yt-dlp binary not found on PATH; skipping ytdlp resolver")
        return None

    sr = int(cfg.get("audio.sample_rate", 24000))
    chunk_s = float(cfg.get("audio.chunk_seconds", 15))
    bitrate = str(cfg.get("audio.opus_bitrate", "32k"))
    nice = int(cfg.get("audio.nice", 10))
    out_prefix_p = Path(out_prefix)
    out_prefix_p.parent.mkdir(parents=True, exist_ok=True)

    for target in _ytdlp_queries(artist, title, url=url):
        with tempfile.TemporaryDirectory(prefix="eigenrhythm_ytdlp_") as tmpdir:
            tpl = str(Path(tmpdir) / "audio.%(ext)s")
            cmd = [
                ytdlp,
                "--no-playlist",
                "--no-warnings",
                "--quiet",
                "--print-json",
                "-f", "bestaudio/best",
                "--match-filter", f"duration >= {int(min_duration)} & duration <= {int(max_duration)}",
                "-o", tpl,
                target,
            ]
            try:
                proc = runner(cmd, capture_output=True, text=True, timeout=timeout_s)
            except (subprocess.TimeoutExpired, OSError) as e:
                log.warning("yt-dlp error for %s: %s", target, e)
                continue
            if proc.returncode != 0:
                log.debug("yt-dlp failed (%d) for %s: %s", proc.returncode, target, (proc.stderr or "").strip()[:200])
                continue

            info: dict = {}
            for line in reversed((proc.stdout or "").splitlines()):
                line = line.strip()
                if line.startswith("{"):
                    try:
                        info = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        pass

            if verify_match and url is None and not _ytdlp_metadata_matches(artist, title, info):
                log.debug("yt-dlp mismatch rejected for %s - %s (got %r)", artist, title, info.get("title"))
                continue

            files = [p for p in Path(tmpdir).iterdir() if p.is_file() and p.stat().st_size > 1024]
            if not files:
                continue
            audio_file = max(files, key=lambda p: p.stat().st_size)

            try:
                chunks = pack_item(
                    str(audio_file),
                    str(out_prefix_p),
                    sr=sr,
                    chunk_s=chunk_s,
                    bitrate=bitrate,
                    nice=nice,
                    preview=False,
                )
            except Exception as e:  # noqa: BLE001
                log.warning("yt-dlp chunking failed for %s - %s: %s", artist, title, e)
                continue

            extractor = (info.get("extractor_key") or info.get("extractor") or "ytdlp").lower()
            vid = str(info.get("id") or hashlib.sha1(f"{artist}:{title}:{target}".encode()).hexdigest()[:12])
            webpage = info.get("webpage_url") or url or target
            dur = info.get("duration")
            # point preview_path at the peak structural chunk so the API can stream it without keeping the full file
            peak_path = chunks[1]["path"] if len(chunks) > 1 else chunks[0]["path"]
            return ResolvedAudio(
                source=f"ytdlp:{extractor}",
                source_id=f"{extractor}:{vid}",
                artist=artist or info.get("artist") or info.get("uploader") or "Unknown",
                title=title or info.get("track") or info.get("title") or "Unknown",
                album=info.get("album"),
                duration=float(dur) if dur else None,
                link=webpage,
                preview_url=None,
                preview_path=peak_path,
                chunks=chunks,
            )
    return None


def resolve_slskd_audition(
    artist: str,
    title: str,
    cfg: Config,
    out_prefix: str | Path,
    client=None,
    download_dir: str | Path | None = None,
    score_fn: Callable[[list[dict]], float] | None = None,
    keep_threshold: float = 0.0,
    wait_s: float = 15.0,
    poll_s: float = 1.0,
    max_download_wait_s: float = 60.0,
) -> ResolvedAudio | None:
    """Audition a track via local `slskd`: download into temp staging -> slice 3x15s structural chunks
    -> optional taste score + FFT spectral quality check -> keep lossless winners, delete misses/transcodes."""
    from eigenrhythm.audio.quality import check_file
    from eigenrhythm.harvest.slskd_client import SlskdClient, rank_candidates

    slskd = client or SlskdClient.from_config(cfg)
    if not slskd.available():
        return None

    cands = rank_candidates(slskd.search(f"{artist} {title}", wait_s=wait_s, poll_s=poll_s), artist, title)
    if not cands:
        return None

    dl_root = Path(download_dir) if download_dir else (cfg.path("paths.staging_dir") / "audition_tmp")
    dl_root.mkdir(parents=True, exist_ok=True)
    sr = int(cfg.get("audio.sample_rate", 24000))
    chunk_s = float(cfg.get("audio.chunk_seconds", 15))
    bitrate = str(cfg.get("audio.opus_bitrate", "32k"))
    nice = int(cfg.get("audio.nice", 10))
    out_prefix_p = Path(out_prefix)
    out_prefix_p.parent.mkdir(parents=True, exist_ok=True)

    for cand in cands[:4]:
        slskd.enqueue(cand)
        local_file = _wait_for_slskd_file(slskd, cand, dl_root, timeout_s=max_download_wait_s, poll_s=poll_s)
        if local_file is None or not local_file.exists():
            continue

        # check spectral quality if lossless
        qrep = check_file(local_file, cfg)
        if qrep.lossless_container and qrep.verdict == "likely_transcode":
            log.info("slskd audition rejected fake transcode %s (cutoff=%s Hz)", local_file.name, qrep.cutoff_hz)
            local_file.unlink(missing_ok=True)
            continue

        try:
            chunks = pack_item(
                str(local_file),
                str(out_prefix_p),
                sr=sr,
                chunk_s=chunk_s,
                bitrate=bitrate,
                nice=nice,
                preview=False,
            )
        except Exception as e:  # noqa: BLE001
            log.warning("slskd audition chunking failed for %s: %s", local_file, e)
            local_file.unlink(missing_ok=True)
            continue

        staged_path: str | None = None
        keep = True
        if score_fn is not None:
            sc = float(score_fn(chunks))
            keep = sc >= keep_threshold
        if keep and qrep.verdict in ("ok", "lossy"):
            staging = cfg.path("paths.staging_dir")
            staging.mkdir(parents=True, exist_ok=True)
            dest = staging / local_file.name
            if local_file.resolve() != dest.resolve():
                shutil.move(str(local_file), str(dest))
            staged_path = str(dest)
        else:
            local_file.unlink(missing_ok=True)

        sid = hashlib.sha1(f"{cand.username}:{cand.filename}".encode()).hexdigest()[:16]
        peak_path = chunks[1]["path"] if len(chunks) > 1 else chunks[0]["path"]
        return ResolvedAudio(
            source="slskd",
            source_id=sid,
            artist=artist,
            title=title,
            duration=float(cand.length) if cand.length else None,
            link=None,
            preview_url=None,
            preview_path=staged_path or peak_path,
            chunks=chunks,
            staged_path=staged_path,
        )
    return None


def _wait_for_slskd_file(slskd, cand, dl_root: Path, timeout_s: float = 60.0, poll_s: float = 1.0) -> Path | None:
    """Poll slskd downloads until `cand.filename` finishes and locate it under `dl_root`."""
    basename = Path(cand.filename.replace("\\", "/")).name
    cand_parts = [p for p in cand.filename.replace("\\", "/").split("/") if p]
    parent_want = cand_parts[-2].casefold() if len(cand_parts) >= 2 else ""
    size_want = int(getattr(cand, "size", 0) or 0)

    def _pick_matching_hit(hits: list[Path], *, require_size: bool = False) -> Path | None:
        if not hits:
            return None
        scored: list[tuple[int, int, int, Path]] = []
        for h in hits:
            try:
                st = h.stat()
            except OSError:
                continue
            if require_size and st.st_size < max(1024, int(size_want * 0.9)):
                continue
            parent_match = 1 if (parent_want and h.parent.name.casefold() == parent_want) else 0
            if size_want > 0:
                size_diff = abs(st.st_size - size_want)
                size_ok = 1 if size_diff <= max(4096, int(size_want * 0.05)) else 0
            else:
                size_diff = 0
                size_ok = 1
            scored.append((parent_match, size_ok, -size_diff, h))
        if not scored:
            return None
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        best_pm, best_sok, _, best_h = scored[0]
        if len(scored) > 1 and best_pm == 0 and best_sok == 0:
            return None
        return best_h

    t0 = time.monotonic()
    while time.monotonic() - t0 <= timeout_s:
        dls = slskd.downloads()
        for user_entry in dls:
            if user_entry.get("username") != cand.username:
                continue
            for directory in user_entry.get("directories", []):
                for f in directory.get("files", []):
                    if f.get("filename") != cand.filename:
                        continue
                    state = str(f.get("state", ""))
                    if "Completed" in state and "Succeeded" in state:
                        if f.get("localPath") and Path(f["localPath"]).exists():
                            return Path(f["localPath"])
                        hit = _pick_matching_hit(list(dl_root.rglob(basename)), require_size=False)
                        if hit is not None:
                            return hit
                    elif any(bad in state for bad in ("Errored", "Rejected", "Cancelled", "TimedOut")):
                        return None
        # also check direct file presence (useful when slskd writes directly into dl_root)
        hit = _pick_matching_hit(list(dl_root.rglob(basename)), require_size=True)
        if hit is not None:
            return hit
        if poll_s > 0:
            time.sleep(poll_s)
        else:
            break
    return None


def resolve_track(
    artist: str,
    title: str,
    cfg: Config,
    resolvers: list[str] | None = None,
    http: Http | None = None,
    out_prefix: str | Path | None = None,
    url: str | None = None,
    slskd_client=None,
    download_dir: str | Path | None = None,
    score_fn: Callable[[list[dict]], float] | None = None,
) -> ResolvedAudio | None:
    """Walk the configured `audio_resolvers` cascade and return the first resolved audio."""
    order = [r.lower() for r in resolvers] if resolvers is not None else configured_resolvers(cfg)
    client_http = http or Http(cfg.get("harvest.user_agent", "eigenrhythm/0.4 (+https://github.com/)"))
    chunks_dir = cfg.path("paths.chunks_dir")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    slug = hashlib.sha1(f"{artist}:{title}".encode()).hexdigest()[:12]
    prefix = Path(out_prefix) if out_prefix else (chunks_dir / f"res_{slug}")

    for name in order:
        if name == "deezer":
            hit = resolve_deezer(artist, title, client_http, cfg)
            if hit:
                return hit
        elif name == "itunes":
            hit = resolve_itunes(artist, title, client_http, cfg)
            if hit:
                return hit
        elif name == "ytdlp":
            hit = resolve_ytdlp(artist, title, cfg, out_prefix=prefix, url=url)
            if hit:
                return hit
        elif name == "slskd":
            hit = resolve_slskd_audition(
                artist, title, cfg, out_prefix=prefix, client=slskd_client,
                download_dir=download_dir, score_fn=score_fn,
            )
            if hit:
                return hit
        else:
            log.warning("unknown audio resolver %r; ignoring", name)
    return None


def upgrade_candidates_full_audio(
    cfg: Config,
    *,
    candidate_ids: list[int] | None = None,
    limit: int | None = None,
    workers: int = 8,
    min_duration: int = 45,
    max_duration: int = 720,
    timeout_s: int = 55,
    buckets: tuple[str, ...] = ("deep_cut", "outside"),
    include_already_preview: bool = True,
) -> dict:
    """Resolve real full-track 3x15s structural chunks (`early`, `peak`, `late`) via `yt-dlp` for
    unheard candidates, immediately discarding temporary full downloads so disk stays clean.

    Prioritizes:
      1) candidates with NO audio yet (e.g. underground MusicBrainz tracks absent from Deezer/iTunes)
      2) existing scored 30s-only candidates (highest score first)
      3) remaining 30s-only candidates (diverse round-robin by artist)
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from eigenrhythm.db import connect

    if not _ytdlp_bin(cfg):
        return {"ok": 0, "failed": 0, "skipped": 0, "error": "yt-dlp not found"}

    chunks_dir = cfg.path("paths.chunks_dir")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    con = connect(cfg.path("paths.db"))

    if candidate_ids is not None:
        ph = ",".join("?" for _ in candidate_ids)
        rows = con.execute(
            f"SELECT c.id, c.artist, c.title, c.preview_path, c.audio_kind, c.link, c.bucket, "
            f"COALESCE(s.mean, -99.0) AS score "
            f"FROM candidates c LEFT JOIN scores s ON s.item_type='candidate' AND s.item_id=c.id "
            f"WHERE c.id IN ({ph}) AND COALESCE(c.audio_kind, '') != 'full_3x15s'",
            candidate_ids,
        ).fetchall()
    else:
        bph = ",".join("?" for _ in buckets)
        cond = "" if include_already_preview else "AND (c.preview_path IS NULL OR c.preview_path = '')"
        rows = con.execute(
            f"SELECT c.id, c.artist, c.title, c.preview_path, c.audio_kind, c.link, c.bucket, "
            f"COALESCE(s.mean, -99.0) AS score, "
            f"(SELECT COUNT(*) FROM chunks ch WHERE ch.item_type='candidate' AND ch.item_id=c.id) AS n_chunks "
            f"FROM candidates c LEFT JOIN scores s ON s.item_type='candidate' AND s.item_id=c.id "
            f"WHERE c.bucket IN ({bph}) AND COALESCE(c.audio_kind, '') != 'full_3x15s' {cond} "
            f"ORDER BY (CASE WHEN c.preview_path IS NULL OR c.preview_path = '' THEN 0 "
            f"               WHEN s.mean IS NOT NULL THEN 1 ELSE 2 END) ASC, "
            f"score DESC, c.id ASC",
            buckets,
        ).fetchall()

    tasks = [dict(r) for r in rows if r["artist"] and r["title"]]
    if limit is not None:
        tasks = tasks[:limit]

    ok = fail = 0
    upgraded_ids: list[int] = []
    t0 = time.time()

    def _work(row: dict):
        cid = int(row["id"])
        prefix = chunks_dir / f"c{cid:06d}"
        res = resolve_ytdlp(
            row["artist"],
            row["title"],
            cfg,
            out_prefix=prefix,
            url=None,
            timeout_s=timeout_s,
            min_duration=min_duration,
            max_duration=max_duration,
            verify_match=True,
        )
        return cid, row, res

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_work, r) for r in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            try:
                cid, row, res = fut.result()
            except Exception as e:  # noqa: BLE001
                fail += 1
                log.debug("full-audio worker exception: %s", e)
                continue
            if res is None or not res.chunks or len(res.chunks) != 3:
                fail += 1
            else:
                for ch in res.chunks:
                    con.execute(
                        "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?)",
                        ("candidate", cid, ch["k"], ch["start"], ch["kind"], ch["path"], ch["energy"]),
                    )
                new_prev = row["preview_path"] or res.preview_path
                new_link = row["link"] or res.link
                con.execute(
                    "UPDATE candidates SET audio_kind='full_3x15s', duration=COALESCE(?, duration), "
                    "preview_path=COALESCE(preview_path, ?), link=COALESCE(link, ?) WHERE id=?",
                    (res.duration, new_prev, new_link, cid),
                )
                ok += 1
                upgraded_ids.append(cid)
            if idx % 25 == 0 or idx == len(tasks):
                con.commit()
                rate = idx / max(time.time() - t0, 1e-6)
                log.info(
                    "full-audio resolve %d/%d (ok=%d fail=%d, %.1f/min)",
                    idx, len(tasks), ok, fail, rate * 60.0,
                )

    con.commit()
    con.close()
    return {
        "attempted": len(tasks),
        "ok": ok,
        "failed": fail,
        "upgraded_ids": upgraded_ids,
        "seconds": round(time.time() - t0, 1),
    }
