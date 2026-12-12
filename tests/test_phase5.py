"""Phase 5 frontier architecture unit & integration tests:
- ListenBrainz Labs CF client & graph harvester (mocked)
- Free 16-dim dynamics + silent-stem `stem_active` masking
- Universal Global CF-to-Audio+Stem Taste Projector + strict leak-free `exclude_artists` isolation
- Factorized 4-stem + K=6 temporal-arc Perceiver MIL + Soft-Chamfer + Asymmetric Dealbreaker/Veto head
- Lorentz hyperboloid geometry & hierarchical taste-cone scorer
- Continuous-token HSTU Causal Session Transformer (strict causality + chronological next-session eval)
- Zero-shot stem arithmetic (`find --drums-like --melody-like --vocals-like --no-vocals`)
- Colab v2 named-session & GPU-allowlist safety (NEVER T4, NEVER `--all`, NEVER foreign `[?]`)
"""

from __future__ import annotations

import json
import time
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import torch

from eigenrhythm.audio.colab_v2 import run_colab_v2_extract
from eigenrhythm.audio.encoders_v2 import DYNAMICS_DIM, compute_chunk_dynamics
from eigenrhythm.config import config_from_dict
from eigenrhythm.db import connect
from eigenrhythm.find import find_tracks
from eigenrhythm.harvest.listenbrainz_cf import ListenBrainzCFClient, harvest_listenbrainz_cf
from eigenrhythm.model.data import EmbeddingStore, build_universe, load_store, make_labels
from eigenrhythm.model.perceiver import TasteMember, n_params
from eigenrhythm.model.session import (
    CTX_DIM,
    CausalSessionTransformer,
    build_chronological_sequences,
    eval_next_session,
    load_session_encoder,
    save_session_encoder,
    train_session_encoder,
)
from eigenrhythm.model.signed_maxsim import SignedMaxSimMember
from eigenrhythm.model.taste_projector import (
    build_acarec_artist_embeddings,
    build_cf_pairs,
    load_projector,
    project_store,
    save_projector,
    train_taste_projector,
)
from eigenrhythm.model.train import (
    VARIANTS,
    Feats,
    load_ensemble,
    save_ensemble,
    train_ensemble,
)


def _attach_synthetic_v2(store: EmbeddingStore, seed: int = 11, temporal_k: int = 6) -> EmbeddingStore:
    rng = np.random.default_rng(seed)
    n, s, g, c = store.omar.shape
    store.v2_keys = list(store.keys)
    store.v2_index = {k: i for i, k in enumerate(store.v2_keys)}
    base = store.omar.astype(np.float32)
    store.omar_temporal = (
        base[:, :, None, :, :] + 0.12 * rng.standard_normal((n, s, temporal_k, g, c)).astype(np.float32)
    ).astype(np.float16)
    stems = rng.standard_normal((n, s, 4, g, c)).astype(np.float32) * 0.5
    act = np.ones((n, s, 4), dtype=bool)
    # Half of items are instrumentals (vocals stem inactive)
    act[::2, :, 3] = False
    stems[~act] = 0.0
    dyn = rng.uniform(0.05, 0.9, size=(n, s, DYNAMICS_DIM)).astype(np.float16)
    dyn[::2, :, 7] = 0.01  # low vocal_presence_ratio on instrumentals
    dyn[1::2, :, 7] = 0.35
    store.omar_stems = stems.astype(np.float16)
    store.stem_active = act
    store.dynamics = dyn
    return store


# ---------------------------------------------------------------- 1. ListenBrainz CF harvester


def test_listenbrainz_cf_harvester_mocked(tmp_path):
    cfg = config_from_dict({"paths": {"db": str(tmp_path / "lib.db")}}, tmp_path)
    con = connect(cfg.path("paths.db"))
    a_mbid = "11111111-1111-1111-1111-111111111111"
    r_mbid = "22222222-2222-2222-2222-222222222222"
    con.execute(
        "INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
        "VALUES (1, '/m/1.flac', '1.flac', 'f', 'Seed Artist', 'Seed Song', 'seed artist', 'seed song')"
    )
    con.execute(
        "INSERT INTO quodlibet_tracks (track_id, play_count, mb_artist_id, mb_track_id) VALUES (1, 10, ?, ?)",
        (a_mbid, r_mbid),
    )
    con.commit()
    con.close()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/similar-artists/json"):
            return httpx.Response(200, json=[{
                "reference_mbid": a_mbid,
                "artist_mbid": "33333333-3333-3333-3333-333333333333",
                "name": "Peer Underground",
                "score": 850,
            }])
        if req.url.path.endswith("/similar-recordings/json"):
            return httpx.Response(200, json=[
                {
                    "reference_mbid": r_mbid,
                    "recording_mbid": "44444444-4444-4444-4444-444444444444",
                    "recording_name": "Deep Track",
                    "artist_credit_name": "Peer Underground",
                    "release_name": "Circle EP",
                    "score": 42,
                },
                {
                    # Already heard track: must NOT enter candidates!
                    "reference_mbid": r_mbid,
                    "recording_mbid": "55555555-5555-5555-5555-555555555555",
                    "recording_name": "Seed Song",
                    "artist_credit_name": "Seed Artist",
                    "release_name": "Seed EP",
                    "score": 99,
                },
            ])
        return httpx.Response(404)

    client = ListenBrainzCFClient(min_interval=0.0, transport=httpx.MockTransport(handler))
    res = harvest_listenbrainz_cf(cfg, client=client, add_candidates=True, max_new_candidates=10)
    assert res["artist_edges_added"] == 1
    assert res["recording_edges_added"] == 2
    assert res["new_candidates_added"] == 1

    con = connect(cfg.path("paths.db"))
    cands = [dict(r) for r in con.execute("SELECT artist, title, source FROM candidates")]
    edges = con.execute("SELECT COUNT(*) FROM graph_edges WHERE source LIKE 'lb_cf%'").fetchone()[0]
    con.close()
    assert len(cands) == 1 and cands[0]["artist"] == "Peer Underground" and cands[0]["source"] == "listenbrainz_cf"
    assert edges >= 2


# ---------------------------------------------------------------- 2. Dynamics + silent stem masking


def test_chunk_dynamics_and_silent_stem_masking():
    sr = 24000
    t = torch.linspace(0, 2.0, sr * 2)
    drums = 0.25 * torch.sin(2 * np.pi * 80.0 * t)
    bass = 0.20 * torch.sin(2 * np.pi * 120.0 * t)
    other = 0.22 * torch.sin(2 * np.pi * 660.0 * t)
    vocals_active = 0.18 * torch.sin(2 * np.pi * 440.0 * t)
    vocals_silent = torch.zeros_like(t)

    stems = torch.stack([
        torch.stack([drums, bass, other, vocals_active]),   # vocal track
        torch.stack([drums, bass, other, vocals_silent]),   # instrumental track
    ])  # (2, 4, T)
    mix = stems.sum(dim=1)

    dyn, act = compute_chunk_dynamics(mix, stems, sr=sr)
    assert dyn.shape == (2, DYNAMICS_DIM)
    assert torch.isfinite(dyn).all()
    assert act.shape == (2, 4) and act.dtype == torch.bool
    # Vocal track has active vocals; instrumental track masks vocals out!
    assert bool(act[0, 3].item()) is True
    assert bool(act[1, 3].item()) is False
    # vocal_presence_ratio (index 7) strictly higher on vocal track
    assert float(dyn[0, 7].item()) > float(dyn[1, 7].item()) + 0.05


# ---------------------------------------------------------------- 3. Leak-free Global CF Taste Projector


def test_global_cf_taste_projector_strict_artist_isolation(world, tmp_path):
    cfg = world["cfg"]
    store = _attach_synthetic_v2(load_store(cfg.path("paths.embeddings_dir")))

    # Seed catalog graph edges connecting pairs of artists present in world (incl. held-out "artist 0")
    con = connect(cfg.path("paths.db"))
    world_arts = ["artist 0", "artist 1", "cand artist 0", "cand artist 1", "cand artist 2", "cand artist 3", "cand artist 4"]
    rows = [(a, "label", f"circle {i % 2}", 1.0, "mb-label") for i, a in enumerate(world_arts)]
    rows += [(a, "neighbor", world_arts[(i + 1) % len(world_arts)], 1.0, "lb_cf") for i, a in enumerate(world_arts)]
    con.executemany("INSERT OR REPLACE INTO graph_edges VALUES (?,?,?,?,?)", rows)
    con.commit()
    con.close()

    held = {"artist 0"}
    ds = build_cf_pairs(cfg.path("paths.db"), store, exclude_artists=held)
    assert len(ds.pairs) > 0
    # ZERO held-out artists may appear anywhere in training keys or pairs!
    assert not (set(ds.artist_of) & held)
    for a, b in ds.pairs:
        assert ds.artist_of[a] != ds.artist_of[b]
        assert ds.artist_of[a] not in held and ds.artist_of[b] not in held

    proj, info = train_taste_projector(
        cfg.path("paths.db"), store, exclude_artists=held, proj_dim=32, epochs=2, batch_size=8, use_stems=True, min_pairs=4
    )
    assert proj is not None and info["n_pairs"] > 0

    # Held-out artist tracks project purely from audio+stems with unit-norm finite embeddings!
    all_vecs = project_store(proj, store, store.keys)
    assert all_vecs.shape == (len(store), 32)
    assert np.isfinite(all_vecs).all()
    assert np.allclose(np.linalg.norm(all_vecs, axis=1), 1.0, atol=1e-4)

    # Save / load roundtrip
    p = tmp_path / "proj.pt"
    save_projector(proj, p, info)
    proj2, meta2 = load_projector(p)
    assert meta2["n_pairs"] == info["n_pairs"]
    all_vecs2 = project_store(proj2, store, store.keys)
    assert np.allclose(all_vecs, all_vecs2, atol=1e-5)

    # ACARec artist-catalog pooling: strictly zero & mask=False for held-out artist 0!
    cf_map = {k: all_vecs[i] for i, k in enumerate(store.keys)}
    ac_arr, ac_msk = build_acarec_artist_embeddings(cfg.path("paths.db"), store.keys, cf_map, exclude_artists=held)
    assert ac_arr.shape == (len(store), 32)
    # track:1 belongs to Artist 0 (held out) -> MUST be strictly masked out (zero vector, mask=False)
    t1_i = store.index["track:1"]
    assert not bool(ac_msk[t1_i]) and float(np.abs(ac_arr[t1_i]).sum()) == 0.0
    # Warm artists with sibling tracks/neighbors MUST get non-zero ACARec embeddings
    assert bool(ac_msk.any())


# ---------------------------------------------------------------- 4. 4-stem + temporal Perceiver & Signed MaxSim + Veto


def test_stem_temporal_perceiver_and_signed_maxsim_energy_gate_and_roundtrip(world, tmp_path):
    torch.manual_seed(0)
    m_perc = TasteMember(
        omar_dim=16, n_groups=3, mulan_dim=8, dim=32, hidden=48, prototypes=4, n_artists=2,
        dropout=0.0, temporal_k=6, use_stems=True, use_veto=True, use_chamfer=True, cf_dim=16,
        acarec_dim=16, use_ple_heads=True,
    ).eval()
    m_max = SignedMaxSimMember(
        omar_dim=16, n_groups=3, mulan_dim=8, dim=32, prototypes=6, n_artists=2,
        dropout=0.0, temporal_k=6, use_stems=True, use_veto=True, cf_dim=16,
        acarec_dim=16, use_ple_heads=True,
    ).eval()
    assert n_params(m_max) < n_params(m_perc)

    om = torch.randn(2, 3, 6, 3, 16)
    mu = torch.randn(2, 3, 8)
    st = torch.randn(2, 3, 4, 3, 16)
    act = torch.ones(2, 3, 4, dtype=torch.bool)
    act[:, :, 3] = False  # vocals inactive (instrumental)
    dyn = torch.full((2, 3, 16), 0.25)
    dyn[:, :, 7] = 0.0    # vocal_presence_ratio = 0
    cf = torch.randn(2, 16)
    ac = torch.randn(2, 16)
    acm = torch.tensor([True, False])

    # Mutating an INACTIVE vocal stem must NOT change outputs or trigger veto in EITHER model!
    st_mut = st.clone()
    st_mut[:, :, 3] = torch.randn_like(st_mut[:, :, 3]) * 50.0
    for model in (m_perc, m_max):
        with torch.no_grad():
            o1 = model(om, mu, omar_stems=st, stem_active=act, dynamics=dyn, cf_emb=cf, artist_cf_emb=ac, artist_cf_mask=acm)
            o2 = model(om, mu, omar_stems=st_mut, stem_active=act, dynamics=dyn, cf_emb=cf, artist_cf_emb=ac, artist_cf_mask=acm)
        assert torch.allclose(o1["score"], o2["score"], atol=1e-5)
        assert torch.allclose(o1["max_veto"], o2["max_veto"], atol=1e-5)
        assert o1["section_att"].shape == (2, 3)
        assert "h_surv" in o1 and "h_sticky" in o1 and "h_appeal" in o1

    # Full ensemble train + save/load roundtrip for BOTH p5-pu-ple (Tier S1+2) and p5-stem-temporal (Signed MaxSim)
    cfg = world["cfg"]
    store = _attach_synthetic_v2(load_store(cfg.path("paths.embeddings_dir")))
    uni = build_universe(cfg, store)
    lab = make_labels(cfg, uni, int(time.time()) + 1)

    for vname, use_v2 in (("p5-pu-ple", False), ("p5-stem-temporal", True)):
        feats = Feats(store, lab.train_keys, use_temporal=use_v2, use_stems=use_v2)
        ens = train_ensemble(cfg, feats, lab, VARIANTS[vname], n=2, epochs=2)
        p = tmp_path / f"{vname}.pt"
        save_ensemble(ens, p, {"v": vname})
        ens2, _ = load_ensemble(p)
        out1 = ens.predict(feats.omar, feats.mulan, omar_stems=feats.omar_stems,
                           stem_active=feats.stem_active, dynamics=feats.dynamics)
        out2 = ens2.predict(feats.omar, feats.mulan, omar_stems=feats.omar_stems,
                            stem_active=feats.stem_active, dynamics=feats.dynamics)
        assert torch.allclose(out1["members"], out2["members"], atol=1e-4)
        assert torch.allclose(out1["h_sticky"], out2["h_sticky"], atol=1e-4)


# ---------------------------------------------------------------- 5. HSTU Causal Session Transformer (cross-artist + exp_centroid)


def test_causal_session_transformer_causality_and_eval(world, tmp_path):
    torch.manual_seed(5)
    m = CausalSessionTransformer(item_dim=16, d_model=32, n_layers=2, n_heads=4, max_len=8, dropout=0.0).eval()
    seq = torch.randn(2, 8, 16)
    ctx = torch.randn(2, 8, CTX_DIM)
    msk = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    ts = torch.arange(8, dtype=torch.float32).unsqueeze(0).repeat(2, 1) * 180.0

    # Strict causality / pad invariance: perturbing padded future positions must NOT change output!
    seq_p = seq.clone()
    seq_p[0, 4:] = 999.0
    seq_p[1, 6:] = -999.0
    with torch.no_grad():
        q1, c1 = m(seq, ctx, msk, ts)
        q2, c2 = m(seq_p, ctx, msk, ts)
    assert torch.allclose(q1, q2, atol=1e-5)
    assert torch.allclose(c1, c2, atol=1e-5)
    assert torch.allclose(q1.norm(dim=-1), torch.ones(2), atol=1e-4)

    # End-to-end chronological split + train + eval_next_session + save/load
    cfg = world["cfg"]
    store = load_store(cfg.path("paths.embeddings_dir"))
    uni = build_universe(cfg, store)
    k2i = {k: i for i, k in enumerate(uni.keys)}
    all_ts = sorted(t for t, k in uni.all_plays if k in k2i)
    cutoff = all_ts[int(len(all_ts) * 0.7)]
    tr_s, te_s = build_chronological_sequences(uni, k2i, cutoff=cutoff, max_len=8, min_history=1)
    assert len(tr_s) > 0 and len(te_s) > 0
    assert all(s.target_ts < cutoff for s in tr_s)
    assert all(s.target_ts >= cutoff for s in te_s)

    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((len(uni.keys), 16)).astype(np.float32)
    static = rng.standard_normal(len(uni.keys)).astype(np.float32)
    sess_m, info = train_session_encoder(vecs, tr_s, d_model=32, n_layers=1, n_heads=4, max_len=8, epochs=2, batch_size=16)
    assert sess_m is not None
    ev = eval_next_session(sess_m, vecs, static, te_s, artist_of_idx=list(uni.artist),
                           cross_artist_only=False, in_session_only=False, exclude_self_repeat=False, k=5)
    assert ev["n_eval"] > 0 and "blended" in ev and "exp_centroid" in ev and "exp_blended" in ev

    sp = tmp_path / "sess.pt"
    save_session_encoder(sess_m, sp, info)
    sess_m2, _ = load_session_encoder(sp)
    with torch.no_grad():
        qa, _ = sess_m(seq, ctx, msk, ts)
        qb, _ = sess_m2(seq, ctx, msk, ts)
    assert torch.allclose(qa, qb, atol=1e-5)


# ---------------------------------------------------------------- 7. Zero-shot stem arithmetic


def test_find_zero_shot_stem_arithmetic_and_no_vocals(world):
    cfg = world["cfg"]
    store = _attach_synthetic_v2(load_store(cfg.path("paths.embeddings_dir")))

    # Craft candidate:2 to have identical drums stem to track:1 (Artist 0 - Track 0) and no vocals
    t1_row = store.v2_index["track:1"]
    c2_row = store.v2_index["candidate:2"]
    store.omar_stems[c2_row, :, 0] = store.omar_stems[t1_row, :, 0]
    store.stem_active[c2_row, :, 0] = True
    store.stem_active[c2_row, :, 3] = False
    store.dynamics[c2_row, :, 7] = 0.01

    res = find_tracks(cfg, drums_like="Artist 0 - Track 0", no_vocals=True, limit=5, store=store)
    assert res["filters"]["no_vocals"] is True
    assert "drums" in res["filters"]["stem_refs_resolved"]
    assert len(res["items"]) > 0
    assert res["items"][0]["id"] == "c2"
    assert res["items"][0]["stem_similarity"] > 0.99


# ---------------------------------------------------------------- 8. Colab v2 safety


def test_colab_v2_rejects_t4_and_never_calls_stop_all(world):
    cfg = world["cfg"]
    with pytest.raises(ValueError):
        run_colab_v2_extract(cfg, session="--all")
    with pytest.raises(ValueError):
        run_colab_v2_extract(cfg, session="eigenrhythm-p5", gpus=("T4",))

    calls: list[tuple[str, ...]] = []

    def fake_colab(_cfg, *args, **_kw):
        calls.append(args)
        if args[0] == "new":
            raise RuntimeError("503 no capacity")
        if args[0] == "sessions":
            return "[?] gpu-a100-friend (A100)\n"
        if args[0] == "usage":
            return "balance: 2400.00\nActive assignments: 1\n"
        return "stopped eigenrhythm-p5\n"

    with patch("eigenrhythm.audio.colab_v2._colab", side_effect=fake_colab), \
         patch("eigenrhythm.audio.colab_bulk._colab", side_effect=fake_colab), \
         patch("eigenrhythm.audio.colab_v2.build_manifest", return_value={"library": [{"key": "track:1", "chunks": ["a.opus", "b.opus", "c.opus"]}], "candidates": []}), \
         patch("eigenrhythm.audio.colab_v2.pack_shards", return_value=[]):
        with pytest.raises(RuntimeError, match="no accelerator available"):
            run_colab_v2_extract(cfg, session="eigenrhythm-p5", gpus=("A100", "H100", "G4"), alloc_rounds=1)

    assert ("stop", "-s", "eigenrhythm-p5") in calls
    for c in calls:
        assert "--all" not in c
        assert "T4" not in c
        assert "gpu-a100-friend" not in c
