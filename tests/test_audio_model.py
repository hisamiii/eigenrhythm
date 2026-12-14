import httpx
import numpy as np
import soundfile as sf
import torch

from eigenrhythm.audio.chunks import choose_sections, pack_item
from eigenrhythm.audio.quality import check_file
from eigenrhythm.harvest.slskd_client import SlskdClient, rank_candidates
from eigenrhythm.model import bandit
from eigenrhythm.model.perceiver import TasteEnsemble, TasteMember, grad_reverse, n_params


def test_choose_sections_finds_the_loud_part():
    sr = 8000
    y = 0.01 * np.random.default_rng(0).standard_normal(sr * 200).astype(np.float32)
    y[sr * 100: sr * 120] *= 50  # the "drop"
    secs = choose_sections(y, sr, 15)
    kinds = [s[1] for s in secs]
    assert kinds == ["early", "peak", "late"]
    peak = secs[1][0]
    assert 90 <= peak <= 110


def test_pack_item_writes_opus(tmp_path):
    sr = 24000
    p = tmp_path / "x.wav"
    sf.write(p, (0.1 * np.sin(np.arange(sr * 60) / 10)).astype(np.float32), sr)
    out = pack_item(str(p), str(tmp_path / "t000001"), sr, 15, "32k", 0)
    assert len(out) == 3
    for o in out:
        y, r = sf.read(o["path"])
        assert r == 24000 and abs(len(y) - 15 * r) < r * 0.1


def _noise_flac(path, sr=44100, cutoff=None):
    rng = np.random.default_rng(1)
    y = rng.standard_normal(sr * 40).astype(np.float32) * 0.1
    if cutoff:
        Y = np.fft.rfft(y)
        f = np.fft.rfftfreq(len(y), 1 / sr)
        Y[f > cutoff] *= 1e-6  # brick-wall low-pass like an mp3 encoder
        y = np.fft.irfft(Y, len(y)).astype(np.float32)
    sf.write(path, y, sr, format="FLAC")


def test_quality_flags_fake_flac(tmp_path):
    good, fake = tmp_path / "good.flac", tmp_path / "fake.flac"
    _noise_flac(good)
    _noise_flac(fake, cutoff=16000)
    g, f = check_file(good), check_file(fake)
    assert g.verdict == "ok" and g.cutoff_hz > 20000
    assert f.verdict == "likely_transcode" and 15000 < f.cutoff_hz < 17000
    assert "128" in (f.likely_source or "")


def test_slskd_client_flow():
    calls = []

    def handler(req: httpx.Request):
        calls.append((req.method, req.url.path))
        assert req.headers.get("x-api-key") == "k"
        if req.method == "POST" and req.url.path == "/api/v0/searches":
            return httpx.Response(200, json={"id": "s"})
        if req.url.path.endswith("/responses"):
            return httpx.Response(200, json=[
                {"username": "a", "hasFreeUploadSlot": True, "uploadSpeed": 100, "queueLength": 0,
                 "files": [{"filename": "music\\USAO - Boss Rush.mp3", "size": 5, "bitRate": 320}]},
                {"username": "b", "hasFreeUploadSlot": True, "uploadSpeed": 50, "queueLength": 1,
                 "files": [{"filename": "music\\USAO - Boss Rush.flac", "size": 30}]}])
        if req.method == "GET" and req.url.path.startswith("/api/v0/searches/"):
            return httpx.Response(200, json={"isComplete": True})
        if req.method == "DELETE":
            return httpx.Response(204)
        if req.url.path.startswith("/api/v0/transfers/downloads/"):
            return httpx.Response(201)
        return httpx.Response(404)

    c = SlskdClient("http://slskd.local", "k", transport=httpx.MockTransport(handler))
    res = c.search("USAO Boss Rush", wait_s=0.1, poll_s=0)
    best = rank_candidates(res, "USAO", "Boss Rush")[0]
    assert best.username == "b" and best.lossless
    c.enqueue(best)
    assert ("POST", "/api/v0/transfers/downloads/b") in calls


def test_perceiver_shapes_and_grl():
    m = TasteMember(omar_dim=64, mulan_dim=16, dim=32, prototypes=5, n_artists=7)
    om, mu = torch.randn(4, 3, 3, 64), torch.randn(4, 3, 16)
    out = m(om, mu, grl_lambda=1.0)
    assert out["score"].shape == (4,) and out["section_att"].shape == (4, 3) and out["artist_logits"].shape == (4, 7)
    assert torch.allclose(out["section_att"].sum(-1), torch.ones(4), atol=1e-4)
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, -0.5 * torch.ones(3))
    full = TasteEnsemble(5)  # production sizes: 5 x ~0.7M
    assert 2_000_000 <= n_params(full) <= 4_500_000


def test_bandit_posterior():
    mu, sd = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    pm, ps = bandit.posterior(mu, sd, np.array([2.0, 0.0]), np.array([0.0, 1.0]))
    # Normal-Normal conjugate update (SERV-03): bounded in [-1, +1] around prior mu=0
    assert np.isclose(pm[0], 0.5) and np.isclose(pm[1], -1.0 / 3.0) and ps[0] < 1.0
    pm_huge, _ = bandit.posterior(np.array([0.0]), np.array([1.0]), np.array([100.0]), np.array([0.0]))
    assert pm_huge[0] < 1.0  # never drifts unboundedly on repeated plays
    th = bandit.thompson(np.array([5.0, -5.0]), np.array([0.1, 0.1]), np.zeros(2), np.zeros(2),
                         np.random.default_rng(0))
    assert th[0] > th[1]


def test_production_training_learns_planted_signal(world):
    """the conftest world plants a taste direction in played items; scores must rank them on top."""
    import sqlite3
    con = sqlite3.connect(world["cfg"].path("paths.db"))
    sc = dict(((f"{t}:{i}"), m) for t, i, m in con.execute("SELECT item_type, item_id, mean FROM scores"))
    planted = ["candidate:3", "candidate:11"]
    others = [k for k in sc if k.startswith("candidate:") and k not in planted and int(k.split(":")[1]) <= 16]
    assert np.mean([sc[k] for k in planted]) > np.mean([sc[k] for k in others])
    assert world["meta"]["n_played"] >= 4
