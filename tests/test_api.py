import numpy as np
from fastapi.testclient import TestClient

from eigenrhythm.server.app import Engine, create_app


def make_client(world):
    cfg = world["cfg"]
    rng = np.random.default_rng(3)
    eng = Engine(cfg, text_encoder=lambda texts: rng.standard_normal((len(texts), 16)).astype(np.float32))
    return TestClient(create_app(cfg, eng))


def test_health_and_crate_list(world):
    c = make_client(world)
    r = c.get("/api/health")
    assert r.status_code == 200 and r.json()["tracks"] == 12 and r.json()["scores"] > 0
    names = {x["name"] for x in c.get("/api/feed").json()}
    assert {"daily", "deep-cuts", "outside-scene", "rediscover"} <= names
    # legacy alias /api/crates still works
    assert {x["name"] for x in c.get("/api/crates").json()} == names


def test_crates(world):
    c = make_client(world)
    for name, bucket in (("deep-cuts", "deep_cut"), ("outside-jcore", "outside")):
        items = c.get(f"/api/crates/{name}").json()["items"]
        assert 0 < len(items) <= 6
        assert all(it["type"] == "preview" and it["bucket"] == bucket for it in items)
    daily = c.get("/api/crates/daily").json()["items"]
    assert {it["type"] for it in daily} == {"preview", "track"}
    # the same day gives the same crate (stable for sync)
    assert [i["id"] for i in c.get("/api/crates/daily?day=2026-01-01").json()["items"]] == \
           [i["id"] for i in c.get("/api/crates/daily?day=2026-01-01").json()["items"]]
    assert c.get("/api/crates/nope").status_code == 404


def test_m3u8_manifest_and_files(world):
    c = make_client(world)
    r = c.get("/api/feed/deep-cuts.m3u8")
    assert r.status_code == 200 and r.text.startswith("#EXTM3U")
    urls = [l for l in r.text.splitlines() if l.startswith("http")]
    assert urls and all("/api/sync/files/c" in u for u in urls)
    m = c.get("/api/sync/manifest").json()
    assert m["items"] and set(m["playlists"]) == {"daily", "deep-cuts", "outside-scene"}
    fid = m["items"][0]["id"]
    f = c.get(f"/api/sync/files/{fid}")
    assert f.status_code == 200 and len(f.content) > 1000
    # legacy /api/files alias still works
    assert c.get(f"/api/files/{fid}").status_code == 200
    assert c.get("/api/files/t1").status_code == 200
    assert c.get("/api/files/x1").status_code == 400
    assert c.get("/api/files/t9999").status_code == 404


def test_vibe_and_radio(world):
    c = make_client(world)
    r = c.get("/api/search/vibe", params={"q": "fast euphoric hardcore", "n": 5})
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 5 and all("similarity" in it for it in items)
    assert all(it.get("bucket") != "history" for it in items)
    r = c.get("/api/radio/t1", params={"n": 5})
    assert r.status_code == 200 and len(r.json()["items"]) == 5
    assert all(it["id"] != "t1" for it in r.json()["items"])


def test_feedback_bandit_and_staging(world):
    c = make_client(world)
    r = c.post("/api/feedback", json={"id": "c2", "action": "star"})
    assert r.status_code == 200 and r.json()["alpha"] == 1.0
    r = c.post("/api/feedback", json={"id": "c2", "action": "skip"})
    assert r.json()["beta"] == 0.5
    r = c.post("/api/feedback", json={"id": "c4", "action": "promote"})
    assert r.json()["status"] == "promoted" and "staged" in r.json()
    q = c.get("/api/staging").json()
    assert any(x["id"] == "c4" for x in q["queued"])
    r = c.post("/api/feedback", json={"id": "c4", "action": "delete"})
    assert r.json()["status"] == "deleted" and "c4.json" in r.json()["removed"]
    # deleted items never come back in crates
    ids = [i["id"] for i in c.get("/api/crates/deep-cuts?n=50").json()["items"]]
    assert "c4" not in ids
    assert c.post("/api/feedback", json={"id": "c1", "action": "bogus"}).status_code == 400


def test_token_auth(world, tmp_path):
    from eigenrhythm.config import config_from_dict
    raw = dict(world["cfg"].raw)
    tok = tmp_path / "token"
    tok.write_text("s3cret\n")
    raw["server"] = {**raw.get("server", {}), "token_file": str(tok)}
    cfg = config_from_dict(raw, world["root"])
    c = TestClient(create_app(cfg, Engine(cfg, text_encoder=lambda t: np.ones((len(t), 16), np.float32))))
    assert c.get("/api/crates").status_code == 401
    assert c.get("/api/crates", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    m3u = c.get("/api/crates/deep-cuts.m3u8?token=s3cret").text
    assert "token=s3cret" in m3u
