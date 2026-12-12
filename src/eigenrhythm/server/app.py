"""standalone crate api (fastapi). serves crates, vibe search, sonic radio, a pull-sync manifest for
poweramp (or any http-capable player) and a feedback endpoint that drives the bandit.

run: `mdisc serve` (uvicorn; https when server.tls_cert / server.tls_key are set).
auth: if server.token_file is set, every request needs `Authorization: Bearer <token>` or `?token=`
(the query form is what m3u8 urls carry so a phone player can stream them)."""

from __future__ import annotations

import datetime as dt
import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Callable

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from eigenrhythm.config import Config, load_config
from eigenrhythm.db import connect
from eigenrhythm.model import bandit
from eigenrhythm.model.recommend import SECTIONS, rank_bucket

log = logging.getLogger(__name__)

FEEDS = {"daily": "Daily Picks", "deep-cuts": "Deep Cuts", "outside-scene": "Outside Scene",
         "rediscover": "Rediscover (your own unplayed / forgotten tracks)"}
CRATES = FEEDS


class Feedback(BaseModel):
    id: str               # "t123" (local track) or "c45" (candidate preview)
    action: str           # played | completed | skipped | star | like | skip | dislike | promote | delete | love | meh | hate
    value: float | None = None
    crate: str | None = None
    listened_seconds: float | None = None
    duration_seconds: float | None = None


class ListenEvent(BaseModel):
    id: str               # "t123" (local track) or "c45" (candidate preview)
    event: str = "played"  # played | completed | skipped
    listened_seconds: float | None = None
    duration_seconds: float | None = None
    crate: str | None = None


def parse_fid(fid: str) -> tuple[str, int]:
    if len(fid) > 1 and fid[0] in "tc" and fid[1:].isdigit():
        return ("track" if fid[0] == "t" else "candidate"), int(fid[1:])
    raise HTTPException(400, f"bad id {fid!r}; expected t<id> or c<id>")


def fid_of(item_type: str, item_id: int) -> str:
    return ("t" if item_type == "track" else "c") + str(item_id)


class Engine:
    def __init__(self, cfg: Config, text_encoder: Callable[[list[str]], np.ndarray] | None = None):
        self.cfg = cfg
        self.db_path = cfg.path("paths.db")
        self._lock = threading.Lock()
        self._store = None
        self._sonic = None
        self._mulan = None
        self._text_encoder = text_encoder

    def con(self) -> sqlite3.Connection:
        return connect(self.db_path)

    # ---------------------------------------------------------------- lazy embedding state
    @property
    def store(self):
        with self._lock:
            if self._store is None:
                from eigenrhythm.model.data import load_store
                self._store = load_store(self.cfg.path("paths.embeddings_dir"))
            return self._store

    def sonic(self) -> np.ndarray:
        if self._sonic is None:
            from eigenrhythm.model.eval import frozen_vectors
            self._sonic = frozen_vectors(self.store, self.store.keys) if len(self.store) else np.zeros((0, 1))
        return self._sonic

    def mulan_matrix(self) -> np.ndarray:
        if self._mulan is None:
            m = self.store.mulan.astype(np.float32).mean(1)
            self._mulan = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)
        return self._mulan

    def embed_text(self, q: str) -> np.ndarray:
        if self._text_encoder is None:
            try:
                from eigenrhythm.audio.encoders import MulanEncoder
                from eigenrhythm.device import resolve_device
                enc = MulanEncoder(self.cfg.get("encoders.mulan_model"), resolve_device(self.cfg.get("model.device", "auto")))
                self._text_encoder = lambda texts: enc.text(texts).cpu().numpy()
            except Exception as e:  # noqa: BLE001 - encoders extra not installed: use the cached text bank
                log.warning("MuLan text tower unavailable (%s); falling back to the cached text bank", e)
                self._text_encoder = self._bank_encoder()
        v = np.asarray(self._text_encoder([q]), dtype=np.float32)[0]
        return v / (np.linalg.norm(v) + 1e-8)

    def _bank_encoder(self):
        from rapidfuzz import fuzz
        p = self.cfg.path("paths.embeddings_dir") / "texts.npz"
        d = np.load(p)
        texts, emb = d["texts"].tolist(), d["emb"].astype(np.float32)

        def enc(qs):
            out = []
            for q in qs:
                sims = np.array([fuzz.token_set_ratio(q.lower(), t.lower()) for t in texts], dtype=np.float32)
                w = np.exp((sims - sims.max()) / 10)
                out.append((w[:, None] * emb).sum(0))
            return np.stack(out)
        return enc

    # ---------------------------------------------------------------- item rendering
    def items(self, keys: list[tuple[str, int]], con) -> list[dict]:
        out = []
        for t, i in keys:
            if t == "track":
                r = con.execute("SELECT t.id, t.artist, t.title, t.album, t.duration, t.path, t.size, t.content_hash, "
                                "s.mean, s.std, s.best_section FROM tracks t LEFT JOIN scores s ON "
                                "s.item_type='track' AND s.item_id=t.id WHERE t.id=?", (i,)).fetchone()
                if r:
                    out.append({"id": fid_of(t, i), "type": "track", "artist": r["artist"], "title": r["title"],
                                "album": r["album"], "duration": r["duration"], "size": r["size"],
                                "hash": r["content_hash"], "filename": Path(r["path"]).name,
                                "score": r["mean"], "uncertainty": r["std"],
                                "best_section": SECTIONS[r["best_section"]] if r["best_section"] is not None else None})
            else:
                r = con.execute("SELECT c.id, c.artist, c.title, c.album, c.duration, c.link, c.preview_path, c.bucket, "
                                "s.mean, s.std, s.best_section FROM candidates c LEFT JOIN scores s ON "
                                "s.item_type='candidate' AND s.item_id=c.id WHERE c.id=?", (i,)).fetchone()
                if r:
                    p = Path(r["preview_path"]) if r["preview_path"] else None
                    out.append({"id": fid_of(t, i), "type": "preview", "bucket": r["bucket"], "artist": r["artist"],
                                "title": r["title"], "album": r["album"], "duration": 30, "link": r["link"],
                                "size": p.stat().st_size if p and p.exists() else None,
                                "filename": f"{r['artist']} - {r['title']}{p.suffix if p else ''}".replace("/", "_"),
                                "score": r["mean"], "uncertainty": r["std"],
                                "best_section": SECTIONS[r["best_section"]] if r["best_section"] is not None else None})
        return out

    # ---------------------------------------------------------------- feeds (and legacy crates)
    def crate(self, name: str, n: int | None = None, day: str | None = None, session: bool = False) -> list[dict]:
        from eigenrhythm.harvest.previews import HeardIndex
        n = n or int(self.cfg.get("server.feed_size", self.cfg.get("server.crate_size", 30)))
        day = day or dt.date.today().isoformat()
        seed = int(day.replace("-", ""))  # a feed is stable for the whole day
        con = self.con()
        try:
            heard = HeardIndex(con)
            sess_bonus = None
            if session:
                from eigenrhythm.model.session import live_session_bonus
                cand_keys = [k for k in self.store.keys if k.startswith("candidate:")]
                sess_bonus, _ = live_session_bonus(self.cfg, self.store, cand_keys)
            if name == "deep-cuts":
                rows = rank_bucket(con, "deep_cut", n, seed=seed, heard=heard, session_bonus=sess_bonus)
                keys = [("candidate", r["id"]) for r in rows]
            elif name in ("outside-jcore", "outside-scene"):
                rows = rank_bucket(con, "outside", n, seed=seed, heard=heard, session_bonus=sess_bonus)
                keys = [("candidate", r["id"]) for r in rows]
            elif name == "rediscover":
                keys = self._rediscover(con, n, seed)
            elif name == "daily":
                d = rank_bucket(con, "deep_cut", max(1, int(n * 0.4)), seed=seed, heard=heard, session_bonus=sess_bonus)
                o = rank_bucket(con, "outside", max(1, int(n * 0.3)), seed=seed + 1, heard=heard, session_bonus=sess_bonus)
                r = self._rediscover(con, n - len(d) - len(o), seed + 2)
                keys = _interleave([("candidate", x["id"]) for x in d], [("candidate", x["id"]) for x in o], r)
            else:
                raise HTTPException(404, f"unknown feed {name!r}; one of {sorted(FEEDS)}")
            return self.items(keys, con)
        finally:
            con.close()

    feed = crate

    def _rediscover(self, con, n: int, seed: int) -> list[tuple[str, int]]:
        cutoff = dt.datetime.now().timestamp() - 30 * 86400
        rows = con.execute(
            "SELECT s.item_id, s.mean, s.std, COALESCE(b.alpha,0) a, COALESCE(b.beta,0) b FROM scores s "
            "LEFT JOIN track_stats ts ON ts.track_id=s.item_id LEFT JOIN bandit_arms b ON "
            "b.item_type='track' AND b.item_id=s.item_id WHERE s.item_type='track' AND "
            "(ts.last_play IS NULL OR ts.last_play < ?) AND COALESCE(b.status,'new') != 'deleted'", (cutoff,)).fetchall()
        if not rows or n <= 0:
            return []
        th = bandit.thompson([r["mean"] for r in rows], [r["std"] for r in rows], [r["a"] for r in rows],
                             [r["b"] for r in rows], np.random.default_rng(seed))
        return [("track", rows[j]["item_id"]) for j in np.argsort(-th)[:n]]

    # ---------------------------------------------------------------- search
    def nearest(self, query_vec: np.ndarray, matrix: np.ndarray, n: int, exclude: set[int] = frozenset(),
                taste_weight: float = 0.0) -> list[tuple[str, int, float]]:
        sims = matrix @ query_vec
        if taste_weight:
            sims = sims + taste_weight * self._taste_vector()
        out = []
        for j in np.argsort(-sims):
            if j in exclude:
                continue
            k = self.store.keys[j]
            t, i = k.split(":")
            out.append((t, int(i), float(sims[j])))
            if len(out) >= n:
                break
        return out

    def _taste_vector(self) -> np.ndarray:
        con = self.con()
        sc = {f"{r[0]}:{r[1]}": r[2] for r in con.execute("SELECT item_type, item_id, mean FROM scores")}
        con.close()
        v = np.array([sc.get(k, 0.0) for k in self.store.keys], dtype=np.float32)
        return v / (np.abs(v).max() + 1e-6)

    def history_exclusions(self) -> set[int]:
        """never surface 'history' previews (already heard) in discovery results."""
        con = self.con()
        hist = {f"candidate:{r[0]}" for r in con.execute("SELECT id FROM candidates WHERE bucket='history'")}
        con.close()
        return {j for j, k in enumerate(self.store.keys) if k in hist}


def _interleave(*lists):
    out = []
    its = [iter(x) for x in lists]
    while its:
        nxt = []
        for it in its:
            try:
                out.append(next(it))
                nxt.append(it)
            except StopIteration:
                pass
        its = nxt
    return out


def create_app(cfg: Config | None = None, engine: Engine | None = None) -> FastAPI:
    cfg = cfg or load_config()
    eng = engine or Engine(cfg)
    token = cfg.read_secret("server.token_file")
    app = FastAPI(title="eigenrhythm", version="0.4.0")
    app.state.engine = eng

    def auth(request: Request):
        if not token:
            return
        h = request.headers.get("authorization", "")
        if h == f"Bearer {token}" or request.query_params.get("token") == token:
            return
        raise HTTPException(401, "missing or bad token")

    def base_url(request: Request) -> str:
        return str(request.base_url).rstrip("/")

    def tok_q() -> str:
        return f"?token={token}" if token else ""

    def resolve_file_path(fid: str) -> str:
        t, i = parse_fid(fid)
        con = eng.con()
        if t == "track":
            r = con.execute("SELECT path FROM tracks WHERE id=?", (i,)).fetchone()
            path = r["path"] if r else None
        else:
            staged = list(cfg.path("paths.staging_dir").glob(f"c{i}.*"))
            r = con.execute("SELECT preview_path FROM candidates WHERE id=?", (i,)).fetchone()
            path = str(staged[0]) if staged else (r["preview_path"] if r else None)
        con.close()
        if not path or not Path(path).exists():
            raise HTTPException(404, f"no file for {fid}")
        return path

    @app.get("/api/health")
    def health():
        con = eng.con()
        n = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("tracks", "candidates", "scores")}
        con.close()
        return {"ok": True, "service": "eigenrhythm", **n}

    @app.get("/api/feed", dependencies=[Depends(auth)])
    @app.get("/api/crates", dependencies=[Depends(auth)])
    def feeds_list():
        return [{"name": k, "title": v} for k, v in FEEDS.items()]

    @app.get("/api/feed/{name}.m3u8", dependencies=[Depends(auth)], response_class=PlainTextResponse)
    @app.get("/api/crates/{name}.m3u8", dependencies=[Depends(auth)], response_class=PlainTextResponse)
    def feed_m3u(name: str, request: Request, n: int | None = None, day: str | None = None):
        items = eng.feed(name, n, day)
        lines = ["#EXTM3U", f"#PLAYLIST:{FEEDS.get(name, name)}"]
        for it in items:
            lines.append(f"#EXTINF:{int(it.get('duration') or -1)},{it['artist']} - {it['title']}")
            lines.append(f"{base_url(request)}/api/sync/files/{it['id']}{tok_q()}")
        return PlainTextResponse("\n".join(lines) + "\n", media_type="audio/x-mpegurl")

    @app.get("/api/feed/{name}", dependencies=[Depends(auth)])
    @app.get("/api/crates/{name}", dependencies=[Depends(auth)])
    def feed_get(name: str, n: int | None = None, day: str | None = None, session: bool = False):
        items = eng.feed(name, n, day, session=session)
        con = eng.con()
        bandit.mark_shown(con, [parse_fid(it["id"]) for it in items])
        con.close()
        return {"name": name, "title": FEEDS.get(name, name), "items": items}

    @app.get("/api/find", dependencies=[Depends(auth)])
    def find_endpoint(
        artist: str | None = None,
        genre: str | None = None,
        label: str | None = None,
        vibe: str | None = None,
        drums_like: str | None = None,
        melody_like: str | None = None,
        vocals_like: str | None = None,
        no_vocals: bool = False,
        limit: int = 20,
        include_heard: bool = False,
    ):
        from eigenrhythm.find import find_tracks
        need_store = bool(vibe or genre or drums_like or melody_like or vocals_like or no_vocals)
        return find_tracks(
            cfg,
            artist=artist,
            genre=genre,
            label=label,
            vibe=vibe,
            drums_like=drums_like,
            melody_like=melody_like,
            vocals_like=vocals_like,
            no_vocals=no_vocals,
            limit=limit,
            include_heard=include_heard,
            store=eng.store if need_store else None,
            text_encoder=(lambda texts: np.stack([eng.embed_text(t) for t in texts])) if (vibe or genre) else None,
        )

    @app.get("/api/search/vibe", dependencies=[Depends(auth)])
    def vibe(q: str = Query(..., min_length=2), n: int = 20, include_library: bool = True):
        if not len(eng.store):
            raise HTTPException(503, "no embeddings yet")
        v = eng.embed_text(q)
        excl = eng.history_exclusions()
        if not include_library:
            excl |= {j for j, k in enumerate(eng.store.keys) if k.startswith("track:")}
        hits = eng.nearest(v, eng.mulan_matrix(), n, excl)
        con = eng.con()
        items = eng.items([(t, i) for t, i, _ in hits], con)
        con.close()
        for it, (_, _, s) in zip(items, hits):
            it["similarity"] = round(s, 4)
        return {"query": q, "items": items}

    @app.get("/api/radio/{fid}", dependencies=[Depends(auth)])
    def radio(fid: str, n: int = 25, taste: float = 0.15):
        t, i = parse_fid(fid)
        key = f"{t}:{i}"
        if not eng.store.has(key):
            raise HTTPException(404, f"{fid} has no embedding")
        j = eng.store.index[key]
        hits = eng.nearest(eng.sonic()[j], eng.sonic(), n, eng.history_exclusions() | {j}, taste_weight=taste)
        con = eng.con()
        items = eng.items([(a, b) for a, b, _ in hits], con)
        seed = eng.items([(t, i)], con)
        con.close()
        return {"seed": seed[0] if seed else {"id": fid}, "items": items}

    @app.get("/api/sync/manifest", dependencies=[Depends(auth)])
    def manifest(request: Request, feeds: str | None = None, crates: str | None = None, day: str | None = None):
        feed_list = feeds or crates or "daily,deep-cuts,outside-scene"
        names = [c.strip() for c in feed_list.split(",") if c.strip()]
        out, seen = [], set()
        for name in names:
            for it in eng.feed(name, None, day):
                if it["id"] in seen:
                    continue
                seen.add(it["id"])
                it["feed"] = name
                it["crate"] = name
                it["url"] = f"{base_url(request)}/api/sync/files/{it['id']}{tok_q()}"
                out.append(it)
        return {"generated": dt.datetime.now().isoformat(timespec="seconds"), "day": day or dt.date.today().isoformat(),
                "playlists": {c: f"{base_url(request)}/api/feed/{c}.m3u8{tok_q()}" for c in names},
                "items": out}

    @app.get("/api/sync/files/{fid}", dependencies=[Depends(auth)])
    @app.get("/api/files/{fid}", dependencies=[Depends(auth)])
    def files(fid: str):
        path = resolve_file_path(fid)
        return FileResponse(path, filename=Path(path).name)

    @app.post("/api/feedback", dependencies=[Depends(auth)])
    def feedback(fb: Feedback):
        t, i = parse_fid(fb.id)
        con = eng.con()
        try:
            res = bandit.record_feedback(con, t, i, fb.action, fb.value, fb.crate,
                                         listened_seconds=fb.listened_seconds,
                                         duration_seconds=fb.duration_seconds)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        finally:
            con.close()
        staging = cfg.path("paths.staging_dir")
        if fb.action == "promote" and t == "candidate":
            q = staging / "queue"
            q.mkdir(parents=True, exist_ok=True)
            con = eng.con()
            r = con.execute("SELECT artist, title, album, link FROM candidates WHERE id=?", (i,)).fetchone()
            con.close()
            (q / f"c{i}.json").write_text(json.dumps({"id": fb.id, **dict(r)}, ensure_ascii=False))
            res["staged"] = "queued for acquisition"
        elif fb.action == "delete":
            removed = [p.name for p in staging.glob(f"c{i}.*")] if t == "candidate" else []
            for p in staging.glob(f"c{i}.*") if t == "candidate" else []:
                p.unlink()
            qf = staging / "queue" / f"c{i}.json"
            if qf.exists():
                qf.unlink()
                removed.append(qf.name)
            res["removed"] = removed
        return res

    @app.post("/api/events", dependencies=[Depends(auth)])
    def listen_event(ev: ListenEvent):
        """implicit player event endpoint (completions / partial plays / early skips)."""
        t, i = parse_fid(ev.id)
        con = eng.con()
        try:
            return bandit.record_feedback(con, t, i, ev.event, None, ev.crate,
                                          listened_seconds=ev.listened_seconds,
                                          duration_seconds=ev.duration_seconds)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        finally:
            con.close()

    @app.get("/api/staging", dependencies=[Depends(auth)])
    def staging_list():
        q = cfg.path("paths.staging_dir") / "queue"
        queued = [json.loads(p.read_text()) for p in sorted(q.glob("*.json"))] if q.exists() else []
        con = eng.con()
        promoted = [dict(r) for r in con.execute("SELECT item_type, item_id, alpha, beta FROM bandit_arms "
                                                 "WHERE status='promoted'")]
        con.close()
        return {"queued": queued, "promoted": promoted}

    from eigenrhythm.server.opensubsonic import build_opensubsonic_router
    app.include_router(build_opensubsonic_router(eng, cfg, token, FEEDS, parse_fid, resolve_file_path))

    return app


def serve(cfg: Config) -> None:
    import uvicorn
    kw = {}
    if cfg.get("server.tls_cert") and cfg.get("server.tls_key"):
        kw = {"ssl_certfile": str(cfg.path("server.tls_cert")), "ssl_keyfile": str(cfg.path("server.tls_key"))}
    uvicorn.run(create_app(cfg), host=cfg.get("server.host", "127.0.0.1"), port=int(cfg.get("server.port", 8765)), **kw)
