"""CPU unit & adversarial tests for Wave-0 implicit engagement signals and TasteXfmr M_a=6 / M_pos=24."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from eigenrhythm.taste_xfmr.data_packer import ZeroLeakageBlocklist
from eigenrhythm.taste_xfmr.model import (
    ASPECT_NAMES_6,
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_V1_SHARDS = Path("/home/q/Development/Projects/music-discovery/outputs/step1_causal22k/shards_4096")


def _load_script_module(rel_path: str, mod_name: str) -> ModuleType:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_audio(
    lead: tuple[int, ...],
    *,
    temporal_k: int = 6,
    compact_dim: int = 256,
    global_acoustic_dim: int = 0,
    acoustic_mrl_dim: int = 0,
    clap2_l_dim: int = 0,
    cf_dim: int = 0,
    seed: int = 0,
) -> TrackAudioFeatures:
    g = torch.Generator().manual_seed(seed)
    return TrackAudioFeatures(
        stream_compact=torch.randn(*lead, 5, temporal_k, compact_dim, generator=g),
        trajectory=torch.rand(*lead, temporal_k, generator=g),
        dynamics_16=torch.randn(*lead, 16, generator=g),
        stem_active=torch.rand(*lead, temporal_k, 4, generator=g),
        global_acoustic=(
            torch.randn(*lead, global_acoustic_dim, generator=g) if global_acoustic_dim > 0 else None
        ),
        acoustic_mrl_emb=(
            torch.randn(*lead, acoustic_mrl_dim, generator=g) if acoustic_mrl_dim > 0 else None
        ),
        clap2_l_emb=(
            torch.randn(*lead, clap2_l_dim, generator=g) if clap2_l_dim > 0 else None
        ),
        cf_emb=torch.randn(*lead, cf_dim, generator=g) if cf_dim > 0 else None,
    )


def _make_eng(
    B: int,
    T: int,
    *,
    completion: torch.Tensor | None = None,
    is_skip_proxy: torch.Tensor | None = None,
    rel_age_days: torch.Tensor | None = None,
    prev_is_skip_proxy: torch.Tensor | None = None,
    seed: int = 1,
) -> ImplicitEngagement:
    g = torch.Generator().manual_seed(seed)
    comp = completion if completion is not None else torch.full((B, T), 0.7598, dtype=torch.float32)
    return ImplicitEngagement(
        completion_ratio=comp,
        play_count=torch.randint(1, 5, (B, T), generator=g).float(),
        recency_sec=torch.rand(B, T, generator=g) * 86400.0 * 30.0,
        delta_prev_sec=torch.rand(B, T, generator=g) * 3600.0,
        session_boundary=(torch.rand(B, T, generator=g) > 0.7).float(),
        rel_age_days=rel_age_days,
        prev_is_skip_proxy=prev_is_skip_proxy,
        is_skip_proxy=is_skip_proxy,
    )


# ---------------------------------------------------------------------------
# 1. shards_4096_v2 strict causality, skip proxy, and split-isolation tests
# ---------------------------------------------------------------------------


def test_v2_signals_strict_causality_adversarial_mutation() -> None:
    mod = _load_script_module("scripts/build_shards_4096_v2.py", "build_shards_4096_v2")
    rng = np.random.default_rng(42)
    L = 120
    item_idx = rng.integers(0, 15, size=L, dtype=np.int32)
    artist_id = item_idx % 5
    dts = rng.choice([20, 40, 180, 240, 2500, 86400 * 10], size=L)
    dts[0] = 0
    ts = (1_700_000_000 + np.cumsum(dts)).astype(np.int64)
    comp_v1 = np.full(L, 0.7598, dtype=np.float16)

    ref = mod.compute_user_signals_v2(
        item_idx, artist_id, ts, completion_v1=comp_v1, is_train=True
    )

    for cut in (0, 1, 15, 60, L - 2):
        it_m = item_idx.copy()
        ar_m = artist_id.copy()
        ts_m = ts.copy()
        c1_m = comp_v1.copy()
        # Adversarially inject future repeats, rapid skips, huge time jumps, and fake v1 skips
        it_m[cut + 1 :] = item_idx[0]
        ar_m[cut + 1 :] = artist_id[0]
        ts_m[cut + 1 :] = ts[cut] + np.arange(1, L - cut, dtype=np.int64) * 12
        c1_m[cut + 1 :] = 0.01

        mut = mod.compute_user_signals_v2(
            it_m, ar_m, ts_m, completion_v1=c1_m, is_train=True
        )
        for key in mod.CAUSAL_HISTORY_KEYS:
            np.testing.assert_array_equal(
                ref[key][: cut + 1],
                mut[key][: cut + 1],
                err_msg=f"Future mutation leaked into causal feature {key} at cut={cut}",
            )
        # Also verify build_causal_history_completion masks last history index T-1 (= cut)
        ref_hc = mod.build_causal_history_completion(
            ref["completion_v2"][: cut + 1], ref["causal_completion_v2"][: cut + 1]
        )
        mut_hc = mod.build_causal_history_completion(
            mut["completion_v2"][: cut + 1], mut["causal_completion_v2"][: cut + 1]
        )
        np.testing.assert_array_equal(ref_hc, mut_hc)


def test_v2_signals_skip_proxy_duration_guard_and_val_isolation() -> None:
    mod = _load_script_module("scripts/build_shards_4096_v2.py", "build_shards_4096_v2")
    # Events: 0->1 (dt=25s, skip on long track, NOT skip on 40s track),
    #         1->2 (dt=200s, normal),
    #         2->3 (dt=30s, skip),
    #         3->4 (dt=100d, new session)
    items = np.array([0, 1, 0, 2, 0] + [3] * 60, dtype=np.int32)
    arts = items.copy()
    ts = np.zeros(len(items), dtype=np.int64)
    ts[0] = 1_700_000_000
    ts[1] = ts[0] + 25
    ts[2] = ts[1] + 200
    ts[3] = ts[2] + 30
    ts[4] = ts[3] + int(100 * 86400)
    for i in range(5, len(items)):
        ts[i] = ts[i - 1] + 200

    # Without duration guard: both 25s and 30s rapid advances fire
    sig_nodur = mod.compute_user_signals_v2(items, arts, ts, is_train=True)
    assert int(sig_nodur["is_skip_proxy"][0]) == 1
    assert int(sig_nodur["is_skip_proxy"][1]) == 0
    assert int(sig_nodur["is_skip_proxy"][2]) == 1
    assert int(sig_nodur["prev_is_skip_proxy"][1]) == 1
    assert int(sig_nodur["prev_is_skip_proxy"][3]) == 1
    assert float(sig_nodur["completion_v2"][0]) < 0.151
    assert int(sig_nodur["engagement_tier"][0]) == -2
    # P1-7 rollback semantics: events 0 (dt=25s) and 2 (dt=30s) are rapid skips, so their
    # play/session increments are rolled back causally before subsequent occurrences of item 0.
    assert int(sig_nodur["plays_so_far_track"][0]) == 1
    assert int(sig_nodur["plays_so_far_track"][2]) == 1
    assert int(sig_nodur["plays_so_far_track"][4]) == 1
    assert int(sig_nodur["sessions_so_far_track"][4]) == 1
    assert float(sig_nodur["causal_completion_v2"][0]) == pytest.approx(0.55, abs=1e-3)
    assert float(sig_nodur["causal_completion_v2"][2]) == pytest.approx(0.55, abs=1e-3)
    assert float(sig_nodur["causal_completion_v2"][4]) == pytest.approx(0.55, abs=1e-3)
    # Non-skipped repeat mutant: when dt>=skip_max_sec (200s), repeats still increment 1 -> 2 -> 3
    ts_nonskip = ts.copy()
    ts_nonskip[1:] = ts_nonskip[1:] + 200
    ts_nonskip[2:] = ts_nonskip[2:] + 200
    ts_nonskip[3:] = ts_nonskip[3:] + 200
    ts_nonskip[4:] = ts_nonskip[4:] + 200
    sig_nonskip = mod.compute_user_signals_v2(items, arts, ts_nonskip, is_train=True)
    assert int(sig_nonskip["is_skip_proxy"][0]) == 0
    assert int(sig_nonskip["is_skip_proxy"][2]) == 0
    assert int(sig_nonskip["plays_so_far_track"][0]) == 1
    assert int(sig_nonskip["plays_so_far_track"][2]) == 2
    assert int(sig_nonskip["plays_so_far_track"][4]) == 3
    assert int(sig_nonskip["sessions_so_far_track"][4]) == 2
    assert float(sig_nonskip["causal_completion_v2"][2]) == pytest.approx(0.80, abs=1e-3)
    assert float(sig_nonskip["causal_completion_v2"][4]) == pytest.approx(1.00, abs=1e-3)
    # Item 1 played once >90d before end with >=50 subsequent events => one_and_done_90d=1 on train
    assert int(sig_nodur["is_one_and_done_90d_target"][1]) == 1
    # Val split strictly zeros retrospective one_and_done_90d target
    sig_val = mod.compute_user_signals_v2(items, arts, ts, is_train=False)
    assert int(sig_val["is_one_and_done_90d_target"].sum()) == 0

    # With duration guard: set dt=40s for event 0->1 with dur=70s -> 40 >= 0.5*70 (suppressed -> counts as valid play!),
    # while event 2->3 remains dt=30s < 0.5*240 (skip -> rolled back before event 4!).
    ts2 = ts.copy()
    ts2[1:] = ts2[1:] + 15  # event 0->1 now 40s
    durs = np.array([70.0, 200.0, 240.0, 200.0], dtype=np.float32)
    sig_dur = mod.compute_user_signals_v2(items, arts, ts2, is_train=True, track_durations=durs)
    assert int(sig_dur["is_skip_proxy"][0]) == 0  # 40s >= 0.5 * 70s
    assert int(sig_dur["is_skip_proxy"][2]) == 1  # 30s < 0.5 * 240s
    assert int(sig_dur["plays_so_far_track"][0]) == 1
    assert int(sig_dur["plays_so_far_track"][2]) == 2  # event 0 was NOT a skip so it stayed committed!
    assert int(sig_dur["plays_so_far_track"][4]) == 2  # event 2 WAS a skip so it rolled back!


def test_build_shards_v2_fail_closed_guards(tmp_path: Path) -> None:
    mod = _load_script_module("scripts/build_shards_4096_v2.py", "build_shards_4096_v2")
    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    L = 10
    ts = (1_700_000_000 + np.cumsum([0, 20, 200, 30, 3000, 200, 200, 200, 200, 200])).astype(np.int64)
    np.save(v1_dir / "item_idx.npy", np.array([0, 1, 0, 2, 0, 3, 4, 5, 6, 7], dtype=np.int32))
    np.save(v1_dir / "artist_id.npy", np.array([0, 1, 0, 2, 0, 3, 4, 5, 6, 7], dtype=np.int32))
    np.save(v1_dir / "timestamp.npy", ts)
    np.save(v1_dir / "delta_prev_sec.npy", np.diff(ts, prepend=ts[0]).astype(np.float32))
    np.save(v1_dir / "session_boundary.npy", np.zeros(L, dtype=np.uint8))
    np.save(v1_dir / "completion.npy", np.full(L, 0.7598, dtype=np.float16))
    np.save(v1_dir / "user_ptr.npy", np.array([0, L], dtype=np.int64))
    np.save(v1_dir / "user_hash.npy", np.zeros((1, 12), dtype=np.uint8))

    # Reject unexpected split==2 (e.g. final_test)
    np.save(v1_dir / "user_split.npy", np.array([2], dtype=np.uint8))
    with pytest.raises(ValueError, match="user_split"):
        mod.build_shards_4096_v2(v1_dir, tmp_path / "v2_bad", progress_every=0)

    # Refuse writing into v1_dir
    np.save(v1_dir / "user_split.npy", np.array([0], dtype=np.uint8))
    with pytest.raises(ValueError, match="immutable"):
        mod.build_shards_4096_v2(v1_dir, v1_dir, progress_every=0)

    # Valid build succeeds with symlinked v1 files and clean manifest
    out_dir = tmp_path / "v2_ok"
    m = mod.build_shards_4096_v2(v1_dir, out_dir, progress_every=0)
    assert m["checks"]["causality_spot_check_passed"] is True
    assert m["checks"]["final_test_touched"] is False
    assert m["checks"]["v1_dir_mutated"] is False
    assert (out_dir / "item_idx.npy").is_symlink()
    assert (out_dir / "completion_v2.npy").is_file()
    assert (out_dir / "is_skip_proxy.npy").is_file()
    assert m["stats_by_split"]["train_split0"]["n_skip_proxy"] == 2


@pytest.mark.skipif(not MAIN_V1_SHARDS.is_dir(), reason="real shards_4096 not present on disk")
def test_v2_signals_readonly_real_data_smoke() -> None:
    mod = _load_script_module("scripts/build_shards_4096_v2.py", "build_shards_4096_v2")
    ptr = np.load(MAIN_V1_SHARDS / "user_ptr.npy", mmap_mode="r")
    sp = np.load(MAIN_V1_SHARDS / "user_split.npy", mmap_mode="r")
    it = np.load(MAIN_V1_SHARDS / "item_idx.npy", mmap_mode="r")
    ar = np.load(MAIN_V1_SHARDS / "artist_id.npy", mmap_mode="r")
    ts = np.load(MAIN_V1_SHARDS / "timestamp.npy", mmap_mode="r")
    dt = np.load(MAIN_V1_SHARDS / "delta_prev_sec.npy", mmap_mode="r")
    c1 = np.load(MAIN_V1_SHARDS / "completion.npy", mmap_mode="r")

    train_u = np.flatnonzero(sp == 0)[:200]
    n_same = 0
    n_skip_same = 0
    n_comp_lt = 0
    for u in train_u:
        s, e = int(ptr[u]), int(ptr[u + 1])
        sig = mod.compute_user_signals_v2(
            np.asarray(it[s:e]),
            np.asarray(ar[s:e]),
            np.asarray(ts[s:e]),
            delta_prev_sec=np.asarray(dt[s:e]),
            completion_v1=np.asarray(c1[s:e]),
            is_train=True,
        )
        same = sig["same_session_30m"].astype(bool)
        if e - s >= 2:
            n_same += int(same.sum())
            n_skip_same += int((sig["is_skip_proxy"][:-1].astype(bool) & same[1:]).sum())
        n_comp_lt += int((sig["completion_v2"] < 0.30).sum())
    assert n_comp_lt > 0
    rate = n_skip_same / max(n_same, 1)
    assert 0.005 < rate < 0.15, f"Unexpected real within-session skip rate: {rate:.4f}"


# ---------------------------------------------------------------------------
# 2. SkipVetoHead activation & gradient tests (v1 dead vs v2 live)
# ---------------------------------------------------------------------------


def test_skip_veto_head_dead_on_v1_constant_and_live_on_v2_signals() -> None:
    torch.manual_seed(7)
    cfg = TasteXfmrConfig.tiny()
    model = UserTasteTransformer(cfg)
    B, T, C = 2, 10, 6
    hist_audio = _make_audio((B, T), seed=10)
    cand_audio = _make_audio((C,), seed=11)
    hist_mask = torch.ones((B, T), dtype=torch.bool)

    # Case A: v1 constant 0.7598 => SkipVetoHead completely dead (zero penalty, zero grad)
    eng_v1 = _make_eng(B, T, completion=torch.full((B, T), 0.7598))
    out_v1 = model(hist_audio, eng_v1, hist_mask, cand_audio=cand_audio)
    assert not bool(out_v1["has_skips"].any())
    assert torch.all(out_v1["veto_penalty"] == 0.0)
    model.zero_grad()
    out_v1["logits"].sum().backward()
    assert model.skip_veto_head.neg_prototypes.grad is None or float(
        model.skip_veto_head.neg_prototypes.grad.abs().sum()
    ) == 0.0

    # Case B: v2 completion_v2 (rapid-advance skips in [0.0, 0.15]) => SkipVetoHead active with live grad
    comp_v2 = torch.full((B, T), 0.55)
    comp_v2[0, 2] = 0.05
    comp_v2[1, 5] = 0.12
    eng_v2 = _make_eng(B, T, completion=comp_v2)
    out_v2 = model(hist_audio, eng_v2, hist_mask, cand_audio=cand_audio)
    assert bool(out_v2["has_skips"].all())
    assert torch.all(out_v2["veto_penalty"] <= 0.0)
    assert torch.all(out_v2["veto_penalty"] >= -cfg.max_veto_penalty)
    assert bool((out_v2["veto_penalty"] < 0.0).any())
    model.zero_grad()
    out_v2["logits"].sum().backward()
    for name in ("neg_prototypes", "neg_proj", "raw_beta", "margin"):
        obj = getattr(model.skip_veto_head, name)
        params = [obj] if isinstance(obj, torch.nn.Parameter) else list(obj.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        assert sum(float(p.grad.abs().sum()) for p in params) > 0.0, f"Dead grad on skip_veto_head.{name}"

    # Case C: explicit is_skip_proxy override fires SkipVetoHead even when completion_ratio is 0.7598
    skip_ov = torch.zeros((B, T), dtype=torch.float32)
    skip_ov[0, 3] = 1.0
    eng_ov = _make_eng(B, T, completion=torch.full((B, T), 0.7598), is_skip_proxy=skip_ov)
    out_ov = model(hist_audio, eng_ov, hist_mask, cand_audio=cand_audio)
    assert bool(out_ov["has_skips"][0].item()) is True
    assert bool(out_ov["has_skips"][1].item()) is False
    assert bool((out_ov["veto_penalty"][0] < 0.0).any())
    assert torch.all(out_ov["veto_penalty"][1] == 0.0)

    # Case D: NaN / Inf in completion_ratio & is_skip_proxy fail safely (finite, no crash)
    bad_comp = torch.tensor([[float("nan"), float("inf"), float("-inf")] + [0.75] * (T - 3)] * B)
    bad_ov = torch.tensor([[float("nan"), 1.0, float("inf")] + [0.0] * (T - 3)] * B)
    eng_bad = _make_eng(B, T, completion=bad_comp, is_skip_proxy=bad_ov)
    out_bad = model(hist_audio, eng_bad, hist_mask, cand_audio=cand_audio)
    assert torch.isfinite(out_bad["logits"]).all()
    assert torch.isfinite(out_bad["veto_penalty"]).all()


# ---------------------------------------------------------------------------
# 3. Un-bottlenecked TasteXfmr (M_a=6, M_pos=24) & backward compatibility
# ---------------------------------------------------------------------------


def test_default_tastexfmr_backward_compatibility_and_strict_reload() -> None:
    cfg = TasteXfmrConfig.base()
    assert cfg.n_aspects == 0
    assert cfg.clap2_l_dim == 0
    assert cfg.n_pos_prototypes == 0
    assert cfg.effective_n_pos_queries == cfg.n_pos_queries == 8
    assert cfg.use_v2_session_recency_emb is False

    m1 = UserTasteTransformer(TasteXfmrConfig.tiny())
    assert m1.aspect_head is None
    assert m1.audio_tokenizer.aspect_projs is None
    assert m1.engagement_tokenizer.v2_sess_rec_mlp is None
    sd = m1.state_dict()
    assert not any("aspect" in k or "v2_sess_rec" in k for k in sd)

    m2 = UserTasteTransformer(TasteXfmrConfig.tiny())
    m2.load_state_dict(sd, strict=True)

    # Invalid aspect count fails closed
    with pytest.raises(ValueError, match="n_aspects"):
        TasteXfmrConfig.tiny(n_aspects=4)


def test_wave0_aspect6_m_pos24_forward_backward_cf_mask_and_causality() -> None:
    torch.manual_seed(123)
    cfg = TasteXfmrConfig.wave0_aspect6(
        "tiny",
        global_acoustic_dim=48,
        acoustic_mrl_dim=16,
        clap2_l_dim=32,
        cf_dim=16,
        d_aspect=32,
        n_pos_prototypes=24,
        compact_dim=16,
        cf_dropout_prob=0.5,
    )
    assert cfg.n_aspects == 6
    assert len(ASPECT_NAMES_6) == 6
    assert cfg.effective_n_pos_queries == 24
    assert cfg.use_max_prototype_routing is True
    assert cfg.use_v2_session_recency_emb is True

    model = UserTasteTransformer(cfg)
    model.assert_no_item_id_tables()

    B, T, C = 4, 8, 10
    hist_audio = _make_audio(
        (B, T), compact_dim=16, global_acoustic_dim=48, acoustic_mrl_dim=16, clap2_l_dim=32, cf_dim=16, seed=20
    )
    cand_audio = _make_audio(
        (C,), compact_dim=16, global_acoustic_dim=48, acoustic_mrl_dim=16, clap2_l_dim=32, cf_dim=16, seed=21
    )
    comp = torch.full((B, T), 0.55)
    comp[:, 1] = 0.08
    rel_age = torch.arange(T, dtype=torch.float32).unsqueeze(0).expand(B, T) * 10.0
    prev_skip = torch.zeros((B, T), dtype=torch.float32)
    prev_skip[:, 2] = 1.0
    eng = _make_eng(B, T, completion=comp, rel_age_days=rel_age, prev_is_skip_proxy=prev_skip)
    hist_mask = torch.ones((B, T), dtype=torch.bool)

    # Train forward with shared 1D candidates + per-user CF dropout
    model.train()
    out = model(hist_audio, eng, hist_mask, cand_audio=cand_audio)
    assert out["logits"].shape == (B, C)
    assert out["aspect_pos_scores"].shape == (B, C)
    assert out["per_aspect_scores"].shape == (B, C, 6)
    assert out["user_aspect_queries"].shape == (B, 24, 6, 32)
    assert out["user_aspect_gates"].shape == (B, 6)
    assert torch.allclose(out["user_aspect_gates"].sum(dim=-1), torch.ones(B), atol=1e-5)
    assert torch.isfinite(out["logits"]).all()

    # Backward: verify all new Wave-0 modules receive finite non-zero gradients
    model.zero_grad()
    loss = out["logits"].pow(2).mean()
    loss.backward()
    assert model.aspect_head is not None
    assert model.audio_tokenizer.aspect_projs is not None
    assert model.engagement_tokenizer.v2_sess_rec_mlp is not None
    for idx in range(5):  # 5 always-active audio aspects; cf may be dropped stochastically
        p = model.audio_tokenizer.aspect_projs[idx][1].weight
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().sum()) > 0.0, f"Dead grad on aspect_projs[{idx}]"
    for name in ("aspect_query_proj", "aspect_gate_head", "aspect_blend_logit"):
        obj = getattr(model.aspect_head, name)
        params = [obj] if isinstance(obj, torch.nn.Parameter) else list(obj.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        assert sum(float(p.grad.abs().sum()) for p in params) > 0.0
    v2_g = sum(float(p.grad.abs().sum()) for p in model.engagement_tokenizer.v2_sess_rec_mlp.parameters() if p.grad is not None)
    assert v2_g > 0.0
    assert model.skip_veto_head.neg_prototypes.grad is not None
    assert float(model.skip_veto_head.neg_prototypes.grad.abs().sum()) > 0.0

    # Eval 0%-CF pure-audio mode: cf aspect gate masked to ~0 and mutating cf_emb has 0 diff
    model.eval()
    h_nocf = hist_audio.with_cf_zeroed()
    c_nocf = cand_audio.with_cf_zeroed()
    out_nocf = model(h_nocf, eng, hist_mask, cand_audio=c_nocf)
    assert torch.all(out_nocf["user_aspect_gates"][:, 5] < 1e-6)
    assert torch.allclose(out_nocf["user_aspect_gates"][:, :5].sum(dim=-1), torch.ones(B), atol=1e-5)

    # Strict causality: mutating suffix > prefix_len-1 yields exact 0.0 diff
    cut = 4
    h_mut = TrackAudioFeatures(
        stream_compact=hist_audio.stream_compact.clone(),
        trajectory=hist_audio.trajectory.clone(),
        dynamics_16=hist_audio.dynamics_16.clone(),
        stem_active=hist_audio.stem_active.clone(),
        global_acoustic=hist_audio.global_acoustic.clone() if hist_audio.global_acoustic is not None else None,
        acoustic_mrl_emb=hist_audio.acoustic_mrl_emb.clone() if hist_audio.acoustic_mrl_emb is not None else None,
        clap2_l_emb=hist_audio.clap2_l_emb.clone() if hist_audio.clap2_l_emb is not None else None,
        cf_emb=hist_audio.cf_emb.clone() if hist_audio.cf_emb is not None else None,
    )
    h_mut.stream_compact[:, cut:] = 9.0
    if h_mut.clap2_l_emb is not None:
        h_mut.clap2_l_emb[:, cut:] = -7.0
    eng_mut = _make_eng(
        B,
        T,
        completion=comp.clone(),
        rel_age_days=rel_age.clone(),
        prev_is_skip_proxy=prev_skip.clone(),
    )
    eng_mut.rel_age_days[:, cut:] = 9999.0  # type: ignore[index]
    eng_mut.prev_is_skip_proxy[:, cut:] = 1.0  # type: ignore[index]
    s_ref = model.encode_user_state(hist_audio, eng, hist_mask, prefix_len=cut)
    s_mut = model.encode_user_state(h_mut, eng_mut, hist_mask, prefix_len=cut)
    for k in ("user_aspect_queries", "user_aspect_gates", "user_pos_queries", "user_neg_queries"):
        assert torch.equal(s_ref[k], s_mut[k]), f"Causality broken on {k}"


# ---------------------------------------------------------------------------
# 4. Wave-0 corpus manifest audit & ZeroLeakageBlocklist helper
# ---------------------------------------------------------------------------


def test_audit_wave0_corpora_blocklist_enforcement() -> None:
    mod = _load_script_module("scripts/audit_wave0_corpora.py", "audit_wave0_corpora")
    names = {s.name for s in mod.WAVE0_CORPUS_SPECS}
    assert names == {"mlhd_plus", "lb_feedback_playlists", "mtg_jamendo", "fma_full"}

    bl = ZeroLeakageBlocklist()
    bl.add_blocked_user(username="eval_user_secret")
    bl.add_blocked_track(artist="Test Eval Artist", title="Secret Song", rec_mbid="abc-123", track_id="fma:99999")

    assert mod.check_record_against_blocklist("mlhd_plus", {"username": "eval_user_secret"}, bl)[0]
    assert mod.check_record_against_blocklist("lb_feedback_playlists", {"rec_mbid": "ABC-123"}, bl)[0]
    assert mod.check_record_against_blocklist("mtg_jamendo", {"artist": "test eval artist", "title": "other"}, bl)[0]
    assert mod.check_record_against_blocklist("fma_full", {"track_id": "fma:99999"}, bl)[0]
    assert not mod.check_record_against_blocklist(
        "fma_full", {"track_id": "fma:123", "artist": "Completely Unrelated", "title": "Safe Song"}, bl
    )[0]


# ---------------------------------------------------------------------------
# 5. Gate P0.1 & P0.2 adversarial regression tests
# ---------------------------------------------------------------------------


def test_p01_zeroed_cf_emb_gate_grad_and_cold_candidate_renorm() -> None:
    torch.manual_seed(314)
    cfg = TasteXfmrConfig.wave0_aspect6(
        "tiny",
        global_acoustic_dim=48,
        acoustic_mrl_dim=16,
        clap2_l_dim=32,
        cf_dim=16,
        d_aspect=32,
        n_pos_prototypes=24,
        compact_dim=16,
        cf_dropout_prob=0.0,
    )
    model = UserTasteTransformer(cfg)
    model.eval()
    B, T, C = 3, 6, 5
    hist_none = _make_audio(
        (B, T), compact_dim=16, global_acoustic_dim=48, acoustic_mrl_dim=16, clap2_l_dim=32, cf_dim=0, seed=40
    )
    hist_zero = TrackAudioFeatures(
        stream_compact=hist_none.stream_compact.clone(),
        trajectory=hist_none.trajectory.clone(),
        dynamics_16=hist_none.dynamics_16.clone(),
        stem_active=hist_none.stem_active.clone(),
        global_acoustic=hist_none.global_acoustic.clone() if hist_none.global_acoustic is not None else None,
        acoustic_mrl_emb=hist_none.acoustic_mrl_emb.clone() if hist_none.acoustic_mrl_emb is not None else None,
        clap2_l_emb=hist_none.clap2_l_emb.clone() if hist_none.clap2_l_emb is not None else None,
        cf_emb=torch.zeros((B, T, 16), dtype=torch.float32),
    )
    cand_none = _make_audio(
        (C,), compact_dim=16, global_acoustic_dim=48, acoustic_mrl_dim=16, clap2_l_dim=32, cf_dim=0, seed=41
    )
    cand_zero = TrackAudioFeatures(
        stream_compact=cand_none.stream_compact.clone(),
        trajectory=cand_none.trajectory.clone(),
        dynamics_16=cand_none.dynamics_16.clone(),
        stem_active=cand_none.stem_active.clone(),
        global_acoustic=cand_none.global_acoustic.clone() if cand_none.global_acoustic is not None else None,
        acoustic_mrl_emb=cand_none.acoustic_mrl_emb.clone() if cand_none.acoustic_mrl_emb is not None else None,
        clap2_l_emb=cand_none.clap2_l_emb.clone() if cand_none.clap2_l_emb is not None else None,
        cf_emb=torch.zeros((C, 16), dtype=torch.float32),
    )
    eng = _make_eng(B, T, seed=42)
    mask = torch.ones((B, T), dtype=torch.bool)

    # All-zero cf_emb must match cf_emb=None with 0.0 diff, 0.0 cf_gate, and 0.0 row-5 grad
    model.train()
    out_none = model(hist_none, eng, mask, cand_audio=cand_none)
    out_zero = model(hist_zero, eng, mask, cand_audio=cand_zero)
    assert torch.allclose(out_none["logits"], out_zero["logits"], atol=1e-6)
    assert torch.allclose(out_none["user_aspect_gates"], out_zero["user_aspect_gates"], atol=1e-6)
    assert torch.all(out_zero["user_aspect_gates"][:, 5] == 0.0)
    assert torch.allclose(out_zero["user_aspect_gates"][:, :5].sum(dim=-1), torch.ones(B), atol=1e-5)

    model.zero_grad()
    out_zero["logits"].sum().backward()
    assert model.aspect_head is not None
    gate_lin = model.aspect_head.aspect_gate_head[1]
    assert isinstance(gate_lin, torch.nn.Linear)
    assert gate_lin.weight.grad is not None and torch.all(gate_lin.weight.grad[5] == 0.0)
    assert gate_lin.bias.grad is not None and float(gate_lin.bias.grad[5].item()) == 0.0

    # Mixed batch: user 0 has real cf_emb, user 1 has all-zero cf_emb, user 2 has cf_emb only on masked pad
    model.eval()
    mixed_cf = torch.randn((B, T, 16), generator=torch.Generator().manual_seed(43))
    mixed_cf[1] = 0.0
    mixed_cf[2, :3] = 0.0
    mixed_mask = torch.ones((B, T), dtype=torch.bool)
    mixed_mask[2, 3:] = False  # user 2's non-zero cf_emb sits strictly in padded slots
    hist_mix = TrackAudioFeatures(
        stream_compact=hist_none.stream_compact.clone(),
        trajectory=hist_none.trajectory.clone(),
        dynamics_16=hist_none.dynamics_16.clone(),
        stem_active=hist_none.stem_active.clone(),
        global_acoustic=hist_none.global_acoustic.clone() if hist_none.global_acoustic is not None else None,
        acoustic_mrl_emb=hist_none.acoustic_mrl_emb.clone() if hist_none.acoustic_mrl_emb is not None else None,
        clap2_l_emb=hist_none.clap2_l_emb.clone() if hist_none.clap2_l_emb is not None else None,
        cf_emb=mixed_cf,
    )
    st_mix = model.encode_user_state(hist_mix, eng, mixed_mask)
    assert float(st_mix["user_aspect_gates"][0, 5].item()) > 0.01
    assert float(st_mix["user_aspect_gates"][1, 5].item()) == 0.0
    assert float(st_mix["user_aspect_gates"][2, 5].item()) == 0.0

    # Warm history + cold-start candidate re-normalizes active audio gates to sum to 1.0
    cand_sec_cold, cand_asp_cold = model.encode_candidates(cand_zero, return_aspects=True)
    assert torch.all(cand_asp_cold[:, :, 5, :] == 0.0)
    asp_scores, per_asp = model.aspect_head.score_aspects(
        st_mix["user_aspect_queries"][0:1],
        st_mix["user_aspect_proto_weights"][0:1],
        st_mix["user_aspect_gates"][0:1],
        cand_asp_cold,
    )
    g_warm = st_mix["user_aspect_gates"][0]
    assert float(g_warm[5].item()) > 0.01
    g_renorm = g_warm[:5] / g_warm[:5].sum()
    scale = model.aspect_head.log_logit_scale.exp().clamp(1.0, 50.0)
    expected = (per_asp[0, :, :5] * g_renorm.unsqueeze(0)).sum(dim=-1) * scale
    assert torch.allclose(asp_scores[0], expected, atol=1e-5)

    # All-zero degenerate candidate produces exact 0.0 finite score (no NaN / div-by-zero)
    zero_asp = torch.zeros_like(cand_asp_cold[:2])
    zero_scores, _ = model.aspect_head.score_aspects(
        st_mix["user_aspect_queries"][0:1],
        st_mix["user_aspect_proto_weights"][0:1],
        st_mix["user_aspect_gates"][0:1],
        zero_asp,
    )
    assert torch.isfinite(zero_scores).all() and torch.all(zero_scores == 0.0)
    _ = cand_sec_cold


def test_p02_target_timestamp_lookahead_and_right_padded_completion() -> None:
    # A. build_causal_history_completion right-padded batched masking & fail-closed guard
    mod = _load_script_module("scripts/build_shards_4096_v2.py", "build_shards_4096_v2")
    comp_v2 = np.array([
        [0.10, 0.55, 0.08, 0.12, 0.00, 0.00],  # valid len 4 -> index 3 must be masked
        [0.55, 0.06, 0.80, 0.55, 0.09, 0.11],  # valid len 6 -> index 5 must be masked
        [0.05, 0.05, 0.05, 0.05, 0.05, 0.05],  # all-False row -> safe no-op
    ], dtype=np.float32)
    causal_c = np.full_like(comp_v2, 0.55)
    vm = np.array([
        [True, True, True, True, False, False],
        [True, True, True, True, True, True],
        [False, False, False, False, False, False],
    ], dtype=bool)
    with pytest.raises(ValueError, match="valid_mask"):
        mod.build_causal_history_completion(comp_v2, causal_c)
    masked = mod.build_causal_history_completion(comp_v2, causal_c, valid_mask=vm)
    assert float(masked[0, 2]) == pytest.approx(0.08)  # interior skip preserved
    assert float(masked[0, 3]) == pytest.approx(0.55)  # right-padded last valid masked!
    assert float(masked[1, 4]) == pytest.approx(0.09)  # interior skip preserved
    assert float(masked[1, 5]) == pytest.approx(0.55)  # last valid masked!
    np.testing.assert_array_equal(masked[2], comp_v2[2])  # all-False row untouched

    # B. Perturbing is_skip_proxy[:, last_valid] gives exact 0.0 diff in encode_user_state,
    #    encode_history_causal, and direct SkipVetoHead.encode_skip_prototypes.
    torch.manual_seed(271)
    cfg = TasteXfmrConfig.tiny()
    model = UserTasteTransformer(cfg)
    model.eval()
    B, T, C = 2, 8, 5
    hist_audio = _make_audio((B, T), seed=50)
    cand_audio = _make_audio((C,), seed=51)
    hist_mask = torch.tensor([
        [True, True, True, True, False, False, False, False],  # last_valid = 3
        [True, True, True, True, True, True, True, False],     # last_valid = 6
    ], dtype=torch.bool)
    skip_base = torch.zeros((B, T), dtype=torch.float32)
    skip_mut = skip_base.clone()
    skip_mut[0, 3] = 1.0  # last valid position of row 0
    skip_mut[1, 6] = 1.0  # last valid position of row 1
    skip_mut[0, 7] = 1.0  # padded slot

    eng_base = _make_eng(B, T, completion=torch.full((B, T), 0.7598), is_skip_proxy=skip_base)
    eng_mut = _make_eng(B, T, completion=torch.full((B, T), 0.7598), is_skip_proxy=skip_mut)

    h_base = model.encode_history_causal(hist_audio, eng_base, hist_mask)
    h_mut = model.encode_history_causal(hist_audio, eng_mut, hist_mask)
    for k in ("hist_ctx", "z_step", "mu_sess_final", "island_prototypes"):
        assert torch.equal(h_base[k], h_mut[k]), f"is_skip_proxy leaked into encode_history_causal[{k}]"

    s_base = model.encode_user_state(hist_audio, eng_base, hist_mask)
    s_mut = model.encode_user_state(hist_audio, eng_mut, hist_mask)
    assert not bool(s_mut["has_skips"].any())
    for k in ("hist_ctx", "user_pos_queries", "user_neg_queries", "user_neg_weights", "has_skips"):
        assert torch.equal(s_base[k], s_mut[k]), f"last_valid is_skip_proxy leaked into encode_user_state[{k}]"

    # Direct SkipVetoHead call with unmasked override still blocks last_valid
    nq0, nw0, hs0 = model.skip_veto_head.encode_skip_prototypes(
        h_base["hist_ctx"], h_base["hist_sec_hidden"], eng_base.completion_ratio, hist_mask, skip_mask_override=skip_base
    )
    nq1, nw1, hs1 = model.skip_veto_head.encode_skip_prototypes(
        h_base["hist_ctx"], h_base["hist_sec_hidden"], eng_mut.completion_ratio, hist_mask, skip_mask_override=skip_mut
    )
    assert torch.equal(hs0, hs1) and not bool(hs1.any())
    assert torch.equal(nq0, nq1) and torch.equal(nw0, nw1)

    # C. Earlier valid skip (< L_b - 1) still fires SkipVetoHead and yields finite non-zero grads
    model.train()
    skip_early = torch.zeros((B, T), dtype=torch.float32)
    skip_early[0, 1] = 1.0  # < 3
    skip_early[1, 4] = 1.0  # < 6
    eng_early = _make_eng(B, T, completion=torch.full((B, T), 0.7598), is_skip_proxy=skip_early)
    out_early = model(hist_audio, eng_early, hist_mask, cand_audio=cand_audio)
    assert bool(out_early["has_skips"].all())
    assert bool((out_early["veto_penalty"] < 0.0).any())
    model.zero_grad()
    out_early["logits"].sum().backward()
    assert model.skip_veto_head.neg_prototypes.grad is not None
    assert float(model.skip_veto_head.neg_prototypes.grad.abs().sum()) > 0.0
