#!/usr/bin/env bash
# Zero-Syncthing HTTP pull-sync for Poweramp / Android (Termux) or any Linux/macOS folder.
# Usage:
#   ./scripts/sync_picks.sh <server_url> <dest_dir> [token_file] [feeds]
# Example:
#   ./scripts/sync_picks.sh https://music.example.com ~/storage/music/Eigenrhythm ~/.config/eigenrhythm/token

set -euo pipefail

SERVER_URL="${1:?usage: sync_picks.sh <server_url> <dest_dir> [token_file] [feeds]}"
DEST_DIR="${2:?usage: sync_picks.sh <server_url> <dest_dir> [token_file] [feeds]}"
TOKEN_FILE="${3:-}"
FEEDS="${4:-daily,deep-cuts,outside-scene}"

SERVER_URL="${SERVER_URL%/}"
TRACKS_DIR="${DEST_DIR}/tracks"
mkdir -p "${TRACKS_DIR}"

AUTH_ARGS=()
if [[ -n "${TOKEN_FILE}" && -f "${TOKEN_FILE}" ]]; then
  TOKEN="$(tr -d '\r\n' < "${TOKEN_FILE}")"
  AUTH_ARGS=(-H "Authorization: Bearer ${TOKEN}")
fi

MANIFEST="$(curl -fsSL "${AUTH_ARGS[@]}" "${SERVER_URL}/api/sync/manifest?feeds=${FEEDS}")"

python3 - "${MANIFEST}" "${SERVER_URL}" "${DEST_DIR}" "${TOKEN_FILE}" <<'PY'
import json, pathlib, sys, urllib.request

manifest = json.loads(sys.argv[1])
server_url = sys.argv[2].rstrip("/")
dest = pathlib.Path(sys.argv[3])
token_file = sys.argv[4]
tracks_dir = dest / "tracks"
tracks_dir.mkdir(parents=True, exist_ok=True)

headers = {}
if token_file and pathlib.Path(token_file).is_file():
    tok = pathlib.Path(token_file).read_text().strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

wanted = set()
m3u = ["#EXTM3U", f"#PLAYLIST:eigenrhythm ({manifest.get('day', '')})"]
downloaded = kept = 0

for it in manifest.get("items", []):
    fid = it["id"]
    fname = f"{fid}_{pathlib.Path(it.get('filename') or fid + '.opus').name}".replace("/", "_")
    wanted.add(fname)
    target = tracks_dir / fname
    if not target.exists() or target.stat().st_size == 0:
        url = it.get("url") or f"{server_url}/api/sync/files/{fid}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            target.write_bytes(r.read())
        downloaded += 1
    else:
        kept += 1
    m3u.append(f"#EXTINF:{int(it.get('duration') or -1)},{it.get('artist', '')} - {it.get('title', '')}")
    m3u.append(f"tracks/{fname}")

pruned = 0
for p in tracks_dir.iterdir():
    if p.is_file() and p.name not in wanted:
        p.unlink()
        pruned += 1

(dest / "eigenrhythm_picks.m3u8").write_text("\n".join(m3u) + "\n", encoding="utf-8")
print(json.dumps({"downloaded": downloaded, "kept": kept, "pruned": pruned, "total": len(wanted)}))
PY
