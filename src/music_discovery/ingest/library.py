"""local library scanner: mutagen tags + stream info + content hash for every audio file under music_dir.

the index is purely descriptive. being on disk says nothing about taste ("downloaded != liked");
preference comes only from listening behaviour (see ingest/matching.py)."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mutagen

from music_discovery.config import Config
from music_discovery.db import connect, set_meta
from music_discovery.textnorm import norm_artist, norm_title

log = logging.getLogger(__name__)


def content_hash(path: Path, bufsize: int = 1 << 20) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def _first(tags, *keys):
    if tags is None:
        return None
    for k in keys:
        try:
            v = tags.get(k)
        except Exception:  # noqa: BLE001 - some tag containers raise on odd keys
            v = None
        if v:
            if isinstance(v, list):
                v = v[0]
            v = str(v).strip()
            if v:
                return v
    return None


def _int_prefix(v: str | None) -> int | None:
    if not v:
        return None
    head = v.split("/")[0].strip()
    return int(head) if head.isdigit() else None


def read_tags(path: Path) -> dict:
    out: dict = {"codec": path.suffix.lower().lstrip(".")}
    try:
        mf = mutagen.File(path, easy=True)
    except Exception as e:  # noqa: BLE001
        log.warning("mutagen failed on %s: %s", path, e)
        mf = None
    if mf is not None:
        info = mf.info
        out["duration"] = float(getattr(info, "length", 0) or 0) or None
        out["bitrate"] = int(getattr(info, "bitrate", 0) or 0) or None
        out["sample_rate"] = int(getattr(info, "sample_rate", 0) or 0) or None
        out["channels"] = int(getattr(info, "channels", 0) or 0) or None
        out["bits_per_sample"] = int(getattr(info, "bits_per_sample", 0) or 0) or None
        tags = mf.tags
        out["artist"] = _first(tags, "artist", "albumartist")
        out["album_artist"] = _first(tags, "albumartist", "album artist", "artist")
        out["album"] = _first(tags, "album")
        out["title"] = _first(tags, "title")
        out["track_no"] = _int_prefix(_first(tags, "tracknumber"))
        out["disc_no"] = _int_prefix(_first(tags, "discnumber"))
    if not out.get("title"):
        out["title"] = path.stem
    if not out.get("album"):
        out["album"] = path.parent.name
    # opus/ogg report no bitrate via mutagen: estimate from size/duration
    if not out.get("bitrate") and out.get("duration"):
        out["bitrate"] = int(path.stat().st_size * 8 / out["duration"])
    return out


def iter_audio_files(music_dir: Path, extensions: set[str], exclude_dirs: list[str]) -> list[Path]:
    excluded = {(music_dir / d).resolve() for d in exclude_dirs}
    files: list[Path] = []
    for root, dirs, names in os.walk(music_dir):
        rp = Path(root).resolve()
        if any(rp == e or e in rp.parents for e in excluded):
            dirs[:] = []
            continue
        dirs.sort()
        for n in sorted(names):
            if Path(n).suffix.lower() in extensions and not n.startswith("."):
                files.append(Path(root) / n)
    return files


def scan_library(cfg: Config, rehash: bool = False) -> dict:
    music_dir = cfg.path("paths.music_dir")
    exts = {e.lower() for e in cfg.get("library.extensions", [])}
    files = iter_audio_files(music_dir, exts, cfg.get("library.exclude_dirs", []))
    con = connect(cfg.path("paths.db"))
    known = {r["path"]: (r["mtime"], r["size"], r["content_hash"]) for r in con.execute(
        "SELECT path, mtime, size, content_hash FROM tracks")}
    now = time.time()

    def work(p: Path):
        st = p.stat()
        prev = known.get(str(p))
        unchanged = prev and prev[0] == st.st_mtime and prev[1] == st.st_size and prev[2]
        if unchanged and not rehash:
            return None
        meta = read_tags(p)
        meta["content_hash"] = content_hash(p)
        meta.update(path=str(p), rel_path=str(p.relative_to(music_dir)), folder=str(p.parent.relative_to(music_dir)),
                    size=st.st_size, mtime=st.st_mtime)
        return meta

    with ThreadPoolExecutor(max_workers=int(cfg.get("library.hash_workers", 8))) as ex:
        results = list(ex.map(work, files))
    cols = ["path", "rel_path", "folder", "artist", "album_artist", "album", "title", "track_no", "disc_no",
            "duration", "codec", "bitrate", "sample_rate", "channels", "bits_per_sample", "size", "mtime",
            "content_hash", "norm_artist", "norm_title", "norm_album", "scanned_at"]
    n_new = 0
    for m in results:
        if m is None:
            continue
        n_new += 1
        m["norm_artist"] = norm_artist(m.get("artist") or m.get("album_artist"))
        m["norm_title"] = norm_title(m.get("title"))
        m["norm_album"] = norm_title(m.get("album"))
        m["scanned_at"] = now
        vals = [m.get(c) for c in cols]
        con.execute(
            f"INSERT INTO tracks ({','.join(cols)}) VALUES ({','.join('?' * len(cols))}) "
            f"ON CONFLICT(path) DO UPDATE SET {','.join(f'{c}=excluded.{c}' for c in cols[1:])}",
            vals,
        )
    present = {str(p) for p in files}
    gone = [p for p in known if p not in present]
    for p in gone:
        tid = con.execute("SELECT id FROM tracks WHERE path=?", (p,)).fetchone()[0]
        for t in ("play_matches", "track_stats"):
            con.execute(f"DELETE FROM {t} WHERE track_id=?", (tid,))
        con.execute("DELETE FROM session_pairs WHERE a=? OR b=?", (tid, tid))
        con.execute("DELETE FROM tracks WHERE id=?", (tid,))
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
    set_meta(con, "library_scanned_at", str(now))
    stats = {"files": len(files), "updated": n_new, "removed": len(gone), "total": total}
    con.close()
    return stats
