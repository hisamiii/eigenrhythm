"""Phase 3 tests: DoRA math/merge/save-load, 30s-preview domain-gap augmentation,
uncertainty/familiarity-gated residual anchor, generic-tag spam filtering, and zero-leakage DoRA splits."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from music_discovery.audio.colab_dora import build_dora_splits, run_colab_dora
from music_discovery.config import config_from_dict
from music_discovery.db import connect
from music_discovery.harvest.graph import extract_niche_tags, is_generic_tag, is_generic_tag_seed
from music_discovery.model.data import EmbeddingStore, build_universe, load_store, make_labels
from music_discovery.model.dora import (
    DoRALinear,
    dora_modules,
    dora_parameters,
    inject_dora,
    load_dora_adapter,
    merge_dora,
    save_dora_adapter,
    set_dora_enabled,
)
from music_discovery.model.perceiver import TasteEnsemble
from music_discovery.model.recommend import rank_bucket
from music_discovery.model.train import (
    VARIANTS,
    Feats,
    apply_preview_domain_aug,
    load_ensemble,
    save_ensemble,
    train_ensemble,
)


class _ToyConformerBlock(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.attention = nn.Module()
        self.attention.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attention.proj = nn.Linear(d, d)
        self.ff1 = nn.Module()
        self.ff1.module = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Identity(), nn.Linear(2 * d, d))
        self.bn = nn.BatchNorm1d(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.attention.qkv(x)
        h = self.attention.proj(qkv[..., : x.shape[-1]])
        h = h + self.ff1.module(h)
        return self.bn(h.transpose(1, 2)).transpose(1, 2)


class _ToyOmar(nn.Module):
    def __init__(self, depth: int = 4, d: int = 16):
        super().__init__()
        self.net = nn.Module()
        self.net.layers = nn.ModuleList([_ToyConformerBlock(d) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.net.layers:
            x = layer(x)
        return x


# ---------------------------------------------------------------- 1. DoRA math / merge / save-load


def test_dora_linear_exact_formula_step0_identity_and_merge():
    torch.manual_seed(0)
    base = nn.Linear(12, 8, bias=True)
    x = torch.randn(4, 12)
    y_base = base(x).detach()

    dora = DoRALinear(base, rank=4, alpha=8.0, dropout=0.1)
    dora.eval()
    # step-0 identity: B=0 and m=||W_0||_row -> exact match to frozen base
    assert torch.allclose(dora(x), y_base, atol=1e-6)
    assert not dora.base.weight.requires_grad
    assert not dora.base.bias.requires_grad
    assert dora.lora_A.requires_grad and dora.lora_B.requires_grad and dora.magnitude.requires_grad

    # non-zero update: verify exact DoRA formula W' = m * (W_0 + (alpha/r) * B @ A) / ||...||_row
    with torch.no_grad():
        dora.lora_B.normal_(0.0, 0.2)
        dora.magnitude.mul_(1.15)
    v = dora.base.weight + (8.0 / 4.0) * (dora.lora_B @ dora.lora_A)
    expected_w = dora.magnitude.unsqueeze(1) * (v / v.norm(p=2, dim=1, keepdim=True))
    assert torch.allclose(dora.merged_weight(), expected_w, atol=1e-6)

    # forward in eval mode matches merged linear identically
    y_dora = dora(x)
    merged = dora.to_merged_linear()
    assert torch.allclose(y_dora, merged(x), atol=1e-5)

    # gradient flows ONLY to DoRA params (A, B, m), never to frozen base weight/bias
    dora.train()
    loss = dora(x).pow(2).mean()
    loss.backward()
    assert dora.base.weight.grad is None and dora.base.bias.grad is None
    assert dora.lora_A.grad is not None and dora.lora_B.grad is not None and dora.magnitude.grad is not None


def test_dora_inject_save_load_merge_roundtrip(tmp_path):
    torch.manual_seed(1)
    m1 = _ToyOmar(depth=4, d=16).eval()
    base_state = {k: v.clone() for k, v in m1.state_dict().items()}
    x = torch.randn(3, 10, 16)
    y_frozen = m1(x).detach()

    adapted = inject_dora(m1, top_layers=2, rank=4, alpha=8.0, dropout=0.1)
    # only layers 2 and 3 (4 linears each = 8 modules) should be adapted
    assert len(adapted) == 8
    assert all(n.startswith(("net.layers.2.", "net.layers.3.")) for n in adapted)
    assert len(dora_parameters(m1)) == 8 * 3

    # perturb adapter weights so adapted output genuinely differs from frozen output
    with torch.no_grad():
        for mod in dora_modules(m1).values():
            mod.lora_B.normal_(0.0, 0.15)
            mod.magnitude.mul_(1.05)

    m1.eval()
    y_adapted = m1(x).detach()
    assert not torch.allclose(y_adapted, y_frozen, atol=1e-3)

    # toggling enabled=False restores exact frozen output
    set_dora_enabled(m1, False)
    assert torch.allclose(m1(x), y_frozen, atol=1e-5)
    set_dora_enabled(m1, True)

    # save compact standalone adapter & load onto a fresh identical base model
    ad_path = tmp_path / "omar_dora.pt"
    save_dora_adapter(m1, ad_path, config={"top_layers": 2}, meta={"split": "test"})
    assert ad_path.exists() and ad_path.stat().st_size > 0

    m2 = _ToyOmar(depth=4, d=16).eval()
    m2.load_state_dict(base_state)
    info = load_dora_adapter(m2, ad_path, merge=False)
    assert info["n_modules"] == 8 and not info["merged"]
    assert torch.allclose(m2(x), y_adapted, atol=1e-5)

    # merge=True produces plain nn.Linear layers with identical output and zero DoRA wrappers left
    m3 = _ToyOmar(depth=4, d=16).eval()
    m3.load_state_dict(base_state)
    info3 = load_dora_adapter(m3, ad_path, merge=True)
    assert info3["merged"] and len(dora_modules(m3)) == 0
    assert torch.allclose(m3(x), y_adapted, atol=1e-5)

    # merge_dora on m1 also eliminates wrappers identically
    assert merge_dora(m1) == 8
    assert len(dora_modules(m1)) == 0
    assert torch.allclose(m1(x), y_adapted, atol=1e-5)


# ---------------------------------------------------------------- 2. 30s-preview domain-gap augmentation


def test_preview_domain_aug_collapses_sections_with_jitter():
    g = torch.Generator().manual_seed(42)
    o = torch.randn(32, 3, 3, 16, generator=g)
    m = torch.randn(32, 3, 8, generator=g)

    # prob=0 -> untouched
    o0, m0 = apply_preview_domain_aug(o, m, prob=0.0, jitter_std=0.08, generator=g)
    assert torch.equal(o0, o) and torch.equal(m0, m)

    # prob=1, jitter=0 -> all 3 sections strictly identical
    o1, m1 = apply_preview_domain_aug(o, m, prob=1.0, jitter_std=0.0, generator=g)
    assert torch.equal(o1[:, 0], o1[:, 1]) and torch.equal(o1[:, 0], o1[:, 2])
    assert torch.equal(m1[:, 0], m1[:, 1]) and torch.equal(m1[:, 0], m1[:, 2])

    # prob=1, jitter=0.05 -> sections very similar (cos > 0.95) yet distinct (like real 30s previews)
    oj, mj = apply_preview_domain_aug(o, m, prob=1.0, jitter_std=0.05, generator=g)
    assert not torch.equal(oj[:, 0], oj[:, 1])
    cos_01 = torch.nn.functional.cosine_similarity(oj[:, 0].reshape(32, -1), oj[:, 1].reshape(32, -1), dim=-1).mean()
    assert cos_01.item() > 0.95


# ---------------------------------------------------------------- 3. Gated residual anchor


def test_gated_residual_anchor_shifts_weight_by_familiarity_and_uncertainty(world, tmp_path):
    cfg = world["cfg"]
    store = load_store(cfg.path("paths.embeddings_dir"))
    uni = build_universe(cfg, store)
    lab = make_labels(cfg, uni, int(time.time()) + 1)
    feats = Feats(store, lab.train_keys)

    ens = train_ensemble(cfg, feats, lab, VARIANTS["p3"], n=3, epochs=2)
    assert ens.use_anchor.item() == 1.0 and ens.gate_mode.item() == 1.0

    # save/load roundtrip must preserve gated predictions identically
    p = tmp_path / "p3_ens.pt"
    save_ensemble(ens, p, {"v": "p3"})
    ens2, meta = load_ensemble(p)
    assert meta["v"] == "p3" and ens2.gate_mode.item() == 1.0
    out1 = ens.predict(feats.omar, feats.mulan)
    out2 = ens2.predict(feats.omar, feats.mulan)
    assert torch.allclose(out1["members"], out2["members"], atol=1e-5)
    assert torch.allclose(out1["gate"], out2["gate"], atol=1e-5)

    # verify gate stays bounded within [gate_min, gate_max] and responds to OOD inputs
    g = out1["gate"]
    assert float(g.min().item()) >= float(ens.gate_min.item()) - 1e-5
    assert float(g.max().item()) <= float(ens.gate_max.item()) + 1e-5

    # synthetic familiar vs far-OOD input check on TasteEnsemble.predict
    torch.manual_seed(0)
    od, md = feats.omar.shape[3], feats.mulan.shape[2]
    # construct an item aligned with prototype 0 vs inverted (unfamiliar)
    proto0 = ens.anc_protos[0]
    om_p = proto0[:od].view(1, 1, 1, od).repeat(1, 3, 3, 1) * ens.anc_om_sd.unsqueeze(2) + ens.anc_om_mu.unsqueeze(2)
    mu_p = proto0[od:].view(1, 1, md).repeat(1, 3, 1)
    om_ood = (-proto0[:od]).view(1, 1, 1, od).repeat(1, 3, 3, 1) * ens.anc_om_sd.unsqueeze(2) + ens.anc_om_mu.unsqueeze(2)
    mu_ood = (-proto0[od:]).view(1, 1, md).repeat(1, 3, 1)
    g_fam = ens.predict(om_p, mu_p)["gate"].item()
    g_ood = ens.predict(om_ood, mu_ood)["gate"].item()
    assert g_fam > g_ood


# ---------------------------------------------------------------- 4. Generic-tag spam cleanup


def test_generic_tag_filtering_and_outside_bucket_cleanup(tmp_path):
    for bad in ("electronic", "dubstep", "electro", "dance", "pop", "rock", "house",
                "techno", "trance", "metal", "hip hop", "indie", "anime", "alternative rock", "2020s"):
        assert is_generic_tag(bad), f"expected {bad!r} to be rejected as generic"
        assert is_generic_tag_seed(f"tag:{bad}")
        assert is_generic_tag_seed(f"mb-tag:{bad}")

    for good in ("melodic frenchcore", "uk hardcore", "j-core", "acid-break", "speed garage", "neurofunk"):
        assert not is_generic_tag(good), f"expected niche tag {good!r} to be kept"
        assert not is_generic_tag_seed(f"tag:{good}")
    assert not is_generic_tag_seed("hop2:SomeUndergroundArtist")

    cfg = config_from_dict({"paths": {"db": str(tmp_path / "lib.db")}}, tmp_path)
    con = connect(cfg.path("paths.db"))
    con.execute("INSERT INTO tracks (id, path, rel_path, folder, artist, title, norm_artist, norm_title) "
                "VALUES (1, '/m/1.flac', '1.flac', 'f', 'A', 'T', 'a', 't')")
    con.execute("INSERT INTO track_stats (track_id, play_count) VALUES (1, 12)")
    con.execute("INSERT INTO quodlibet_tracks (track_id, play_count, skip_count, genre) "
                "VALUES (1, 5, 0, 'electronic;dubstep;electro;melodic frenchcore;uk hardcore')")
    con.execute("INSERT INTO candidates (id, source, source_id, bucket, query, artist, title, norm_artist, norm_title, link) VALUES "
                "(1, 'deezer', 'dz1', 'outside', 'tag:dubstep', 'MainstreamFiller', 'Drop', 'mainstreamfiller', 'drop', 'https://x/1'),"
                "(2, 'deezer', 'dz2', 'outside', 'tag:electro', 'GenericElectro', 'Beat', 'genericelectro', 'beat', 'https://x/2'),"
                "(3, 'deezer', 'dz3', 'outside', 'hop2:UndergroundPeer', 'NicheArtist', 'Deep Cut', 'nicheartist', 'deep cut', 'https://x/3'),"
                "(4, 'deezer', 'dz4', 'outside', 'tag:melodic frenchcore', 'NicheArtist2', 'Euphoric', 'nicheartist2', 'euphoric', 'https://x/4')")
    con.execute("INSERT INTO scores VALUES "
                "('candidate', 1, 3.0, 0.1, 1, 'v1'),"
                "('candidate', 2, 2.8, 0.1, 1, 'v1'),"
                "('candidate', 3, 1.5, 0.1, 1, 'v1'),"
                "('candidate', 4, 1.4, 0.1, 1, 'v1')")
    con.commit()

    tags = extract_niche_tags(con, mb=None, artist_mbids=[], limit=10)
    assert "dubstep" not in tags and "electro" not in tags and "electronic" not in tags
    assert "melodic frenchcore" in tags and "uk hardcore" in tags

    picks = rank_bucket(con, "outside", 10, explore=False)
    artists = [p["artist"] for p in picks]
    assert "MainstreamFiller" not in artists and "GenericElectro" not in artists
    assert artists == ["NicheArtist", "NicheArtist2"]
    con.close()


# ---------------------------------------------------------------- 5. DoRA zero-leakage & colab safety


def test_dora_splits_zero_leakage_and_named_session_safety(world):
    cfg = world["cfg"]
    store = load_store(cfg.path("paths.embeddings_dir"))
    manifest = {
        "library": [{"key": k, "chunks": ["a.opus", "b.opus", "c.opus"]} for k in store.keys if k.startswith("track:")],
        "candidates": [{"key": k, "chunks": ["a.opus", "b.opus", "c.opus"]} for k in store.keys if k.startswith("candidate:")],
    }
    splits = build_dora_splits(cfg, store, manifest, modes=("chrono", "artist", "prod"))
    assert "chrono" in splits and "artist" in splits and "prod" in splits
    from music_discovery.model.eval import _hash_holdout
    uni = build_universe(cfg, store)
    local_arts = sorted({a for a, s in zip(uni.artist, uni.source) if s == 0})
    held = {a for a in local_arts if _hash_holdout(a)}
    # ZERO held-out unseen artists may appear in `artist` split labels or val_artists
    assert not (set(splits["artist"]["artist"]) & held)
    assert not (set(splits["artist"]["val_artists"]) & held)
    assert splits["artist"]["meta"]["n_held_artists_excluded"] == len(held)
    assert splits["chrono"]["meta"]["n_held_artists_excluded"] == 0

    # verify run_colab_dora rejects invalid session names and never calls --all on allocation failure
    with pytest.raises(ValueError):
        run_colab_dora(cfg, session="--all")

    calls: list[tuple[str, ...]] = []

    def fake_colab(_cfg, *args, **_kw):
        calls.append(args)
        if args[0] == "new":
            raise RuntimeError("503 unavailable")
        if args[0] == "sessions":
            return "[?] gpu-l4-s-friend (L4)\n"
        if args[0] == "usage":
            return "balance: 2400.00\nActive assignments: 1\n"
        return "stopped mdisc-dora\n"

    with patch("music_discovery.audio.colab_dora._colab", side_effect=fake_colab), \
         patch("music_discovery.audio.colab_bulk._colab", side_effect=fake_colab), \
         patch("music_discovery.audio.colab_dora.pack_shards", return_value=[]):
        with pytest.raises(RuntimeError, match="no accelerator available"):
            run_colab_dora(cfg, session="mdisc-dora", gpu="L4", modes=("eval",))

    assert ("stop", "-s", "mdisc-dora") in calls
    for c in calls:
        assert "--all" not in c
        assert "gpu-l4-s-friend" not in c
