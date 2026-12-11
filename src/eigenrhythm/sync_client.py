"""Zero-Syncthing HTTP pull-sync client for Poweramp / Android / local folders (`eigenrhythm sync-client`).

Pulls `/api/sync/manifest` over plain HTTP/HTTPS (with optional bearer token), downloads any missing
lossless picks from `/api/sync/files/{id}`, writes a local `.m3u8` playlist, and automatically prunes
old tracks no longer in the manifest.
"""

from __future__ import annotations

import logging
from pathlib import Path

import httpx

log = logging.getLogger(__name__)


def sync_picks(
    server_url: str,
    dest_dir: str | Path,
    *,
    feeds: str = "daily,deep-cuts,outside-scene",
    token: str | None = None,
    prune: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    dest = Path(dest_dir).expanduser()
    tracks_dir = dest / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    base = server_url.rstrip("/")

    with httpx.Client(timeout=60, headers=headers, follow_redirects=True, transport=transport) as client:
        r = client.get(f"{base}/api/sync/manifest", params={"feeds": feeds})
        r.raise_for_status()
        manifest = r.json()
        items = manifest.get("items", [])

        downloaded = 0
        kept = 0
        wanted_files: set[str] = set()
        m3u_lines = ["#EXTM3U", f"#PLAYLIST:eigenrhythm ({manifest.get('day', '')})"]

        for it in items:
            fid = it["id"]
            raw_name = it.get("filename") or f"{fid}.opus"
            safe_name = f"{fid}_{Path(raw_name).name}".replace("/", "_")
            wanted_files.add(safe_name)
            target = tracks_dir / safe_name
            if not target.exists() or (it.get("size") and target.stat().st_size == 0):
                url = it.get("url") or f"{base}/api/sync/files/{fid}"
                resp = client.get(url)
                if resp.status_code == 200 and resp.content:
                    target.write_bytes(resp.content)
                    downloaded += 1
                else:
                    log.warning("failed to fetch %s (%d)", fid, resp.status_code)
                    continue
            else:
                kept += 1
            dur = int(it.get("duration") or -1)
            m3u_lines.append(f"#EXTINF:{dur},{it.get('artist', '')} - {it.get('title', '')}")
            m3u_lines.append(f"tracks/{safe_name}")

    pruned = 0
    if prune:
        for existing in tracks_dir.iterdir():
            if existing.is_file() and existing.name not in wanted_files:
                existing.unlink()
                pruned += 1

    playlist_path = dest / "eigenrhythm_picks.m3u8"
    playlist_path.write_text("\n".join(m3u_lines) + "\n", encoding="utf-8")
    return {
        "dest": str(dest),
        "playlist": str(playlist_path),
        "total_items": len(items),
        "downloaded": downloaded,
        "kept": kept,
        "pruned": pruned,
    }
