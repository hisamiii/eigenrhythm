"""OpenSubsonic-compatible read-only + scrobble endpoints (`/rest/*`).

Lets Feishin, Symfonium, Supersonic, Finamp, Strawberry, and any Subsonic/OpenSubsonic client
browse feeds as playlists, stream audio, search, and report plays/completions straight back
into eigenrhythm's implicit feedback bandit.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import random
from pathlib import Path
from xml.etree import ElementTree as ET

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from eigenrhythm.model import bandit

SUBSONIC_API_VERSION = "1.16.1"
SUBSONIC_SERVER_TYPE = "eigenrhythm"
SUBSONIC_SERVER_VERSION = "0.4.0"
SUBSONIC_NS = "http://subsonic.org/restapi"


def _verify_subsonic_auth(request: Request, token: str | None) -> bool:
    if not token:
        return True
    q = request.query_params
    h = request.headers.get("authorization", "")
    if h == f"Bearer {token}" or q.get("token") == token:
        return True
    p = q.get("p")
    if p:
        if p.startswith("enc:"):
            try:
                p = bytes.fromhex(p[4:]).decode("utf-8")
            except ValueError:
                return False
        if p == token:
            return True
    t, s = q.get("t"), q.get("s")
    if t and s:
        expected = hashlib.md5(f"{token}{s}".encode("utf-8")).hexdigest()
        if t.lower() == expected.lower():
            return True
    return False


def _dict_to_xml(tag: str, val) -> ET.Element:
    el = ET.Element(tag)
    if isinstance(val, dict):
        for k, v in val.items():
            if v is None:
                continue
            if isinstance(v, (str, int, float, bool)):
                el.set(k, str(v).lower() if isinstance(v, bool) else str(v))
            elif isinstance(v, list):
                for item in v:
                    el.append(_dict_to_xml(k, item))
            elif isinstance(v, dict):
                el.append(_dict_to_xml(k, v))
    return el


def _subsonic_response(request: Request, payload: dict | None = None, ok: bool = True,
                       err_code: int = 0, err_msg: str = "") -> Response:
    fmt = (request.query_params.get("f") or "xml").lower()
    body = {
        "status": "ok" if ok else "failed",
        "version": SUBSONIC_API_VERSION,
        "type": SUBSONIC_SERVER_TYPE,
        "serverVersion": SUBSONIC_SERVER_VERSION,
        "openSubsonic": True,
    }
    if not ok:
        body["error"] = {"code": err_code, "message": err_msg}
    elif payload:
        body.update(payload)

    if fmt == "json":
        return JSONResponse({"subsonic-response": body})
    if fmt == "jsonp":
        cb = request.query_params.get("callback", "callback")
        import json
        import re

        # Audit #6 P0-11: prevent reflected XSS via unvalidated JSONP callback interpolation
        if not re.fullmatch(r"[A-Za-z_$][0-9A-Za-z_$.]{0,63}", cb):
            return JSONResponse(
                {"subsonic-response": {"status": "failed", "error": {"code": 10, "message": "Invalid JSONP callback"}}},
                status_code=400,
                headers={"X-Content-Type-Options": "nosniff"},
            )
        return Response(
            f"{cb}({json.dumps({'subsonic-response': body})});",
            media_type="application/javascript",
            headers={"X-Content-Type-Options": "nosniff"},
        )

    root = _dict_to_xml("subsonic-response", body)
    root.set("xmlns", SUBSONIC_NS)
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return Response(xml_bytes, media_type="application/xml")


def _song_entry(it: dict) -> dict:
    fname = it.get("filename") or f"{it['id']}.mp3"
    ext = Path(fname).suffix.lstrip(".").lower() or "mp3"
    return {
        "id": it["id"],
        "isDir": False,
        "title": it.get("title") or "Unknown",
        "album": it.get("album") or "",
        "artist": it.get("artist") or "Unknown",
        "duration": int(it.get("duration") or 30),
        "size": int(it.get("size") or 0),
        "suffix": ext,
        "contentType": _mime_for(ext),
        "type": "music",
    }


def _mime_for(ext: str) -> str:
    return {
        "flac": "audio/flac",
        "opus": "audio/ogg",
        "ogg": "audio/ogg",
        "mp3": "audio/mpeg",
        "m4a": "audio/mp4",
        "wav": "audio/wav",
    }.get(ext.lower(), "application/octet-stream")


def build_opensubsonic_router(eng, cfg, token: str | None, feeds: dict[str, str], parse_fid, resolve_file_path) -> APIRouter:
    router = APIRouter(prefix="/rest")

    def _auth_or_err(request: Request) -> Response | None:
        if not _verify_subsonic_auth(request, token):
            return _subsonic_response(request, ok=False, err_code=40, err_msg="Wrong username or password")
        return None

    def _ping(request: Request):
        if err := _auth_or_err(request):
            return err
        return _subsonic_response(request)

    def _get_playlists(request: Request):
        if err := _auth_or_err(request):
            return err
        now_iso = dt.datetime.now().isoformat(timespec="seconds") + "Z"
        pls = []
        for name, title in feeds.items():
            items = eng.crate(name)
            pls.append({
                "id": name,
                "name": title,
                "songCount": len(items),
                "duration": sum(int(it.get("duration") or 30) for it in items),
                "public": True,
                "owner": "eigenrhythm",
                "created": now_iso,
                "changed": now_iso,
            })
        return _subsonic_response(request, {"playlists": {"playlist": pls}})

    def _get_playlist(request: Request, id: str):
        if err := _auth_or_err(request):
            return err
        if id not in feeds and id != "outside-jcore":
            return _subsonic_response(request, ok=False, err_code=70, err_msg=f"Playlist {id!r} not found")
        items = eng.crate(id)
        now_iso = dt.datetime.now().isoformat(timespec="seconds") + "Z"
        return _subsonic_response(request, {
            "playlist": {
                "id": id,
                "name": feeds.get(id, id),
                "songCount": len(items),
                "duration": sum(int(it.get("duration") or 30) for it in items),
                "public": True,
                "owner": "eigenrhythm",
                "created": now_iso,
                "changed": now_iso,
                "entry": [_song_entry(it) for it in items],
            }
        })

    def _stream(request: Request, id: str):
        if err := _auth_or_err(request):
            return err
        try:
            path = resolve_file_path(id)
        except HTTPException:
            return _subsonic_response(request, ok=False, err_code=70, err_msg=f"Song {id!r} not found")
        ext = Path(path).suffix.lstrip(".")
        return FileResponse(path, filename=Path(path).name, media_type=_mime_for(ext))

    def _scrobble(request: Request, id: str, submission: bool = True):
        if err := _auth_or_err(request):
            return err
        try:
            t, i = parse_fid(id)
        except HTTPException:
            return _subsonic_response(request, ok=False, err_code=70, err_msg=f"Bad id {id!r}")
        # SERV-05: submission=false is a "Now Playing" start-of-playback ping at t=0s;
        # never award positive reward before playback actually completes!
        if not submission:
            return _subsonic_response(request)
        con = eng.con()
        try:
            bandit.record_feedback(con, t, i, "completed", None, "opensubsonic")
        finally:
            con.close()
        return _subsonic_response(request)

    def _get_random_songs(request: Request, size: int = 10):
        if err := _auth_or_err(request):
            return err
        size = max(1, min(100, int(size)))
        items = eng.crate("daily", n=size)
        if len(items) < size:
            extra = eng.crate("rediscover", n=size)
            seen = {it["id"] for it in items}
            items += [it for it in extra if it["id"] not in seen]
        random.shuffle(items)
        return _subsonic_response(request, {"randomSongs": {"song": [_song_entry(it) for it in items[:size]]}})

    def _search3(request: Request, query: str = "", songCount: int = 20):
        if err := _auth_or_err(request):
            return err
        q = (query or "").strip().strip('"')
        con = eng.con()
        try:
            if not q:
                items = eng.crate("daily", n=songCount)
            else:
                like = f"%{q}%"
                t_rows = con.execute(
                    "SELECT id FROM tracks WHERE artist LIKE ? OR title LIKE ? OR album LIKE ? LIMIT ?",
                    (like, like, like, songCount),
                ).fetchall()
                c_rows = con.execute(
                    "SELECT id FROM candidates WHERE bucket != 'history' AND (artist LIKE ? OR title LIKE ? OR album LIKE ?) LIMIT ?",
                    (like, like, like, songCount),
                ).fetchall()
                keys = [("track", r["id"]) for r in t_rows] + [("candidate", r["id"]) for r in c_rows]
                items = eng.items(keys[:songCount], con)
        finally:
            con.close()
        return _subsonic_response(request, {"searchResult3": {"song": [_song_entry(it) for it in items]}})

    # register both `/rest/<name>` and `/rest/<name>.view` (Subsonic standard)
    for suffix in ("", ".view"):
        router.add_api_route(f"/ping{suffix}", _ping, methods=["GET", "POST"])
        router.add_api_route(f"/getPlaylists{suffix}", _get_playlists, methods=["GET", "POST"])
        router.add_api_route(f"/getPlaylist{suffix}", _get_playlist, methods=["GET", "POST"])
        router.add_api_route(f"/stream{suffix}", _stream, methods=["GET"])
        router.add_api_route(f"/scrobble{suffix}", _scrobble, methods=["GET", "POST"])
        router.add_api_route(f"/getRandomSongs{suffix}", _get_random_songs, methods=["GET", "POST"])
        router.add_api_route(f"/search3{suffix}", _search3, methods=["GET", "POST"])

    return router
