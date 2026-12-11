"""Live `slskd` auto-fetch + FFT spectral transcode verification + staging (`eigenrhythm fetch`).

Workflow:
1. Select top un-downloaded picks (promoted queue first, then highest-scored candidates).
2. Query `slskd` prioritizing lossless FLAC / high-bitrate Opus peers.
3. Wait for download, then run `audio.quality.check_file` (FFT spectral shelf check).
4. Automatically reject fake transcoded FLACs (`verdict == "likely_transcode"`), delete the fake
   file, and retry the next peer.
5. Move verified files into `staging_dir` as `c<id><ext>` and update `staging/manifest.json`.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

from eigenrhythm.audio.quality import check_file
from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.harvest.previews import HeardIndex
from eigenrhythm.harvest.resolvers import _wait_for_slskd_file
from eigenrhythm.harvest.slskd_client import Candidate, SlskdClient, rank_candidates
from eigenrhythm.model.recommend import rank_bucket

log = logging.getLogger(__name__)


def rank_fetch_candidates(cands: list[Candidate], artist: str, title: str) -> list[Candidate]:
    """Prioritize lossless FLAC first, then high-bitrate Opus (>=128k), then other formats, by relevance & speed."""
    from pathlib import PurePath
    from rapidfuzz import fuzz

    want = f"{artist} {title}".casefold()

    def tier(c: Candidate) -> int:
        if c.lossless:
            return 3
        if c.extension == "opus" and (c.bitrate or 160) >= 128:
            return 2
        if c.extension in ("mp3", "m4a", "aac") and (c.bitrate or 0) >= 256:
            return 1
        return 0

    def key(c: Candidate):
        name = PurePath(c.filename.replace("\\", "/")).stem.casefold()
        rel = fuzz.token_set_ratio(want, name)
        return (tier(c), rel >= 70, c.free_slot, -c.queue, c.speed, c.size)

    return sorted(cands, key=key, reverse=True)


def _select_targets(cfg: Config, limit: int, bucket: str | None) -> list[dict]:
    staging = cfg.path("paths.staging_dir")
    con = connect(cfg.path("paths.db"))
    targets: list[dict] = []
    seen: set[int] = set()

    # 1. promoted queue items first
    qdir = staging / "queue"
    if qdir.exists():
        for qp in sorted(qdir.glob("c*.json")):
            cid = int(qp.stem[1:])
            if list(staging.glob(f"c{cid}.*")):
                continue
            r = con.execute("SELECT id, artist, title, album, bucket FROM candidates WHERE id=?", (cid,)).fetchone()
            if r:
                targets.append(dict(r))
                seen.add(cid)
            if len(targets) >= limit:
                con.close()
                return targets

    # 2. top un-downloaded scored candidates
    heard = HeardIndex(con)
    buckets = [bucket] if bucket else ["deep_cut", "outside"]
    for bkt in buckets:
        for r in rank_bucket(con, bkt, limit * 2, explore=False, heard=heard):
            cid = int(r["id"])
            if cid in seen or list(staging.glob(f"c{cid}.*")):
                continue
            targets.append(r)
            seen.add(cid)
            if len(targets) >= limit:
                break
        if len(targets) >= limit:
            break
    con.close()
    return targets


def fetch_picks(
    cfg: Config,
    *,
    limit: int = 10,
    bucket: str | None = None,
    max_retries: int = 3,
    client: SlskdClient | None = None,
    download_dir: str | Path | None = None,
    wait_s: float = 15.0,
    poll_s: float = 1.0,
    max_download_wait_s: float = 90.0,
    quality_checker=check_file,
) -> dict:
    """Download top un-downloaded picks via `slskd`, FFT-verify each file, reject fake transcodes, and stage winners."""
    slskd = client or SlskdClient.from_config(cfg)
    if not slskd.available():
        return {"ok": False, "error": "slskd unavailable", "fetched": [], "rejected": [], "failed": []}

    staging = cfg.path("paths.staging_dir")
    staging.mkdir(parents=True, exist_ok=True)
    dl_root = Path(download_dir) if download_dir else (staging / "downloads")
    dl_root.mkdir(parents=True, exist_ok=True)

    targets = _select_targets(cfg, limit=limit, bucket=bucket)
    fetched: list[dict] = []
    rejected: list[dict] = []
    failed: list[dict] = []

    for tgt in targets:
        cid = int(tgt["id"])
        artist = tgt.get("artist") or ""
        title = tgt.get("title") or ""
        cands = rank_fetch_candidates(slskd.search(f"{artist} {title}", wait_s=wait_s, poll_s=poll_s), artist, title)
        if not cands:
            failed.append({"id": f"c{cid}", "artist": artist, "title": title, "reason": "no_peers"})
            continue

        staged_ok = False
        attempts = 0
        for cand in cands:
            if attempts >= max_retries:
                break
            attempts += 1
            slskd.enqueue(cand)
            local_file = _wait_for_slskd_file(slskd, cand, dl_root, timeout_s=max_download_wait_s, poll_s=poll_s)
            if local_file is None or not local_file.exists():
                continue

            qrep = quality_checker(local_file, cfg)
            if qrep.lossless_container and qrep.verdict == "likely_transcode":
                log.warning("rejected fake transcode for c%d from %s: %s (cutoff=%s Hz)",
                            cid, cand.username, local_file.name, qrep.cutoff_hz)
                rejected.append({
                    "id": f"c{cid}",
                    "peer": cand.username,
                    "filename": local_file.name,
                    "cutoff_hz": qrep.cutoff_hz,
                    "likely_source": qrep.likely_source,
                })
                local_file.unlink(missing_ok=True)
                continue

            dest = staging / f"c{cid}{local_file.suffix.lower()}"
            shutil.move(str(local_file), str(dest))
            qf = staging / "queue" / f"c{cid}.json"
            if qf.exists():
                qf.unlink()
            fetched.append({
                "id": f"c{cid}",
                "artist": artist,
                "title": title,
                "peer": cand.username,
                "path": str(dest),
                "verdict": qrep.verdict,
                "cutoff_hz": qrep.cutoff_hz,
            })
            staged_ok = True
            break

        if not staged_ok:
            failed.append({"id": f"c{cid}", "artist": artist, "title": title, "reason": "all_peers_rejected_or_failed"})

    # update staging manifest
    manifest_path = staging / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"items": []}
    by_id = {it["id"]: it for it in existing.get("items", [])}
    for it in fetched:
        by_id[it["id"]] = it
    manifest_path.write_text(json.dumps({
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "items": list(by_id.values()),
    }, indent=2, ensure_ascii=False))

    return {
        "ok": True,
        "targets": len(targets),
        "fetched": fetched,
        "rejected": rejected,
        "failed": failed,
        "manifest": str(manifest_path),
    }
