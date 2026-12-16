"""Comprehensive CPU unit tests for all 13 Wave-4 teacher-prep & audit fixes (`7828c264`)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Teacher Loudness Normalization (MuQ-MuLan -16 dBFS & MERT-v2-30s -18 dBFS)
# ---------------------------------------------------------------------------


def test_finding1_teacher_loudness_normalization_flag_and_dynamics_contract(monkeypatch) -> None:
    """Wave-4 default normalizes MERT/MuLan inputs while keeping `dynamics[:, 8] == mix_db` RAW."""
    import scripts.w3_teacher_worker as wtw

    recorded: dict[str, list[torch.Tensor]] = {"mert": [], "mulan": []}

    class _FakeMertOut:
        def __init__(self, n: int):
            self.hidden_states = [torch.randn(n, 12, 16) for _ in range(25)]

    class _FakeMert:
        def __call__(self, input_values: torch.Tensor, output_hidden_states: bool = True):
            recorded["mert"].append(input_values.detach().cpu().clone())
            return _FakeMertOut(int(input_values.shape[0]))

    class _FakeMulanModule:
        def get_audio_latents(self, x: torch.Tensor) -> torch.Tensor:
            recorded["mulan"].append(x.detach().cpu().clone())
            return torch.randn(int(x.shape[0]), 512)

    class _FakeMulan:
        mulan_module = _FakeMulanModule()

    class _FakeClapBlock:
        def __init__(self):
            self._hooks: list[Any] = []

        def register_forward_hook(self, fn):
            self._hooks.append(fn)

            class _H:
                def remove(_self):
                    if fn in self._hooks:
                        self._hooks.remove(fn)

            return _H()

        def emit(self, x: torch.Tensor):
            for fn in list(self._hooks):
                fn(self, (x,), x)

    class _FakeClap:
        def __init__(self, blocks: list[_FakeClapBlock]):
            self._blocks = blocks

        def encode_audio(self, clap_batch: dict[str, torch.Tensor], normalize: bool = True):
            n = int(next(iter(clap_batch.values())).shape[0])
            # 1 register token + 8*12 = 96 patches
            toks = torch.randn(n, 97, 16)
            for blk in self._blocks:
                blk.emit(toks)
            return torch.randn(n, 16)

    def _fake_apply_model(_demucs, st44_t, **_kwargs):
        # Return (N, 4, 2, T) stereo stems proportional to input
        return torch.stack([st44_t * 0.4, st44_t * 0.3, st44_t * 0.2, st44_t * 0.3], dim=1)

    fake_demucs_mod = types.ModuleType("demucs")
    fake_demucs_apply = types.ModuleType("demucs.apply")
    fake_demucs_apply.apply_model = _fake_apply_model
    monkeypatch.setitem(sys.modules, "demucs", fake_demucs_mod)
    monkeypatch.setitem(sys.modules, "demucs.apply", fake_demucs_apply)

    def _fake_omar_extract(omar_model, mono24_raw, stems_24, stem_active_chunk, **kwargs):
        n = int(mono24_raw.shape[0])
        return (
            np.ones((n, 6, 16), dtype=np.float32),
            np.ones((n, 3, 16), dtype=np.float32),
            np.ones((n, 4, 16), dtype=np.float32),
        )

    monkeypatch.setattr(wtw, "extract_omar_mix_and_stems", _fake_omar_extract)

    # Synthesize 2 clips with vastly different raw loudness: -6 dBFS (loud) vs -30 dBFS (quiet)
    sr = 24_000
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    base_wave = np.sin(2.0 * np.pi * 220.0 * t) + 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    base_wave = base_wave / float(np.sqrt(np.mean(base_wave**2)))
    loud_pcm = np.stack([base_wave, base_wave], axis=1) * (10.0 ** (-6.0 / 20.0))
    quiet_pcm = np.stack([base_wave, base_wave], axis=1) * (10.0 ** (-30.0 / 20.0))

    def _make_ext(norm_flag: bool) -> wtw.Wave3TeacherExtractor:
        ext = wtw.Wave3TeacherExtractor(
            device="cpu",
            clip_seconds=2.0,
            demucs_fast_batched=False,
            normalize_teacher_loudness=norm_flag,
        )
        blocks = [_FakeClapBlock() for _ in range(12)]
        ext._ensure_models = lambda: None  # type: ignore[method-assign]
        ext._mert = _FakeMert()
        ext._mulan = _FakeMulan()
        ext._clap_blocks = blocks
        ext._clap = _FakeClap(blocks)
        ext._clap_preproc = lambda inp: {"audio": torch.zeros(1, 8)}
        ext._clap_prefix_tokens = 1
        ext._clap_n_freq_patches = 8
        ext._demucs = object()
        ext._omar = object()
        return ext

    # Wave 4 default: normalize_teacher_loudness=True
    ext_norm = _make_ext(True)
    assert ext_norm.normalize_teacher_loudness is True
    out_norm = ext_norm.extract_batch([loud_pcm.astype(np.float32), quiet_pcm.astype(np.float32)])
    mert_in = recorded["mert"][-1]
    mulan_in = recorded["mulan"][-1]
    mert_db = 20.0 * np.log10(np.sqrt(np.mean(mert_in.numpy() ** 2, axis=-1)) + 1e-12)
    mulan_db = 20.0 * np.log10(np.sqrt(np.mean(mulan_in.numpy() ** 2, axis=-1)) + 1e-12)
    assert np.allclose(mert_db, -18.0, atol=0.3), f"Expected MERT ~-18 dBFS, got {mert_db}"
    assert np.allclose(mulan_db, -16.0, atol=0.3), f"Expected MuLan ~-16 dBFS, got {mulan_db}"
    assert float(mert_in.abs().max()) < 1.0
    assert float(mulan_in.abs().max()) < 1.0
    # Feature contract: dynamics[:, 8] == mix_db MUST stay RAW (-6/60=-0.10 vs -30/60=-0.50)!
    assert abs(float(out_norm["dynamics"][0, 8]) - (-6.0 / 60.0)) < 0.03
    assert abs(float(out_norm["dynamics"][1, 8]) - (-30.0 / 60.0)) < 0.03

    # Legacy path: normalize_teacher_loudness=False preserves raw inputs
    ext_raw = _make_ext(False)
    _ = ext_raw.extract_batch([loud_pcm.astype(np.float32), quiet_pcm.astype(np.float32)])
    mert_raw_db = 20.0 * np.log10(np.sqrt(np.mean(recorded["mert"][-1].numpy() ** 2, axis=-1)) + 1e-12)
    assert abs(float(mert_raw_db[0] - mert_raw_db[1]) - 24.0) < 0.5

    # CLI flag wiring
    ns_def = wtw.parse_args([])
    ns_leg = wtw.parse_args(["--no-normalize-teacher-loudness"])
    assert ns_def.no_normalize_teacher_loudness is False
    assert ns_leg.no_normalize_teacher_loudness is True


# ---------------------------------------------------------------------------
# 2 & 3 & 9. Kana Dakuten, Bare-`with`, Artist Leakage, 3-char Collapse, CJK, iTunes ID
# ---------------------------------------------------------------------------


def test_finding3_and_9_kana_dakuten_unified_and_bare_with_text01() -> None:
    """Japanese kana dakuten/handakuten are never stripped; bare `with` in titles is never extracted."""
    from eigenrhythm.textnorm import (
        _strip_diacritics,
        extract_all_artist_tokens,
        norm_artist,
        norm_title,
    )
    from scripts.prepare_wave3_vocal_boost import norm_artist_nfkd, strip_diacritics_nfkd
    from scripts.w3_teacher_worker import normalize_text_nfkd

    # Exact audit probe cases: voiced kana preserved identically across all 3 codepaths
    cases = [
        ("変態紳士クラブ", "変態紳士クラブ"),
        ("スピッツ", "スピッツ"),
        ("ブレッド&バター", "ブレッド バター"),
        ("ワンダーガールズ", "ワンダーガールズ"),
        ("ﾌﾞﾚｯﾄﾞ", "ブレッド"),
        ("フ\u3099", "ブ"),
    ]
    for raw, expected in cases:
        assert norm_artist(raw) == expected
        assert norm_artist_nfkd(raw) == expected
        assert normalize_text_nfkd(raw) == expected
    assert _strip_diacritics("Beyoncé") == "Beyonce"
    assert strip_diacritics_nfkd("変態紳士クラブ") == "変態紳士クラブ"

    # TEXT-01: bare `with` must NOT extract fake artist tokens
    for bare_title in ("Dance With Me", "With You Friends", "Running With The Devil"):
        toks = extract_all_artist_tokens("Safe Artist", bare_title)
        assert toks == {"safe artist"}, f"Bare `with` leaked tokens on {bare_title!r}: {toks}"
        assert norm_title(bare_title).startswith(("dance with", "with you", "running with"))

    # Parenthetical `(with ...)` / `[with ...]` and `feat.` / remixers ARE extracted
    assert "beck" in extract_all_artist_tokens("Lead", "Track (with Beck)")
    assert "john mayer" in extract_all_artist_tokens("Lead", "Track [with John Mayer]")
    assert "kristin hersh" in extract_all_artist_tokens("Lead", "Track ft Kristin Hersh")
    assert "t pazolite" in extract_all_artist_tokens("Lead", "Track (t+pazolite Remix)")


def test_finding2_and_9_eval_artist_leakage_collabs_feat_remixer_3char_cjk_itunes(tmp_path: Path) -> None:
    """All 3 leakage layers block collabs, feat., remixers, 3-char exact tokens, bidirectional CJK, and iTunes IDs."""
    from scripts.prepare_wave3_pack import is_audio_blocked, load_blocklist_sets as load_pack_bl
    from scripts.prepare_wave3_vocal_boost import BlocklistIndex, collapse_artist_key
    from scripts.w3_teacher_worker import (
        _row_blocklist_reason,
        collapse_artist_text,
        load_blocklist_sets as load_worker_bl,
    )

    # 3-char exact collapse allowed (`i am`==`iam`, `t n t`==`tnt`, `c o g`==`cog`), <3-char still guarded
    assert collapse_artist_key("I Am") == collapse_artist_key("IAM") == "iam"
    assert collapse_artist_text("t n t") == collapse_artist_text("tnt") == "tnt"
    assert collapse_artist_text("c o g") == collapse_artist_text("cog") == "cog"
    assert collapse_artist_key("Jo") == ""
    assert collapse_artist_text("dj") == ""

    bl_doc = {
        "p6_corpus_usernames": [],
        "p6_eval_1k_orig_ids": [],
        "ug1k_eval_1k_usernames": [],
        "lb_blocked_usernames": [],
        "audio_blocked_artists": [
            "Beck",
            "t+pazolite",
            "Mary Halvorson",
            "Alec K. Redfearn",
            "I Am",
            "T N T",
            "OFFICIAL HIGE DANDISM",
            "スピッツ",
        ],
        "blocked_artists": [
            "beck",
            "t pazolite",
            "mary halvorson",
            "alec k redfearn",
            "i am",
            "t n t",
            "official hige dandism",
            "スピッツ",
        ],
        "blocked_artists_collapsed": ["iam", "tnt"],
        "audio_blocked_artist_titles": [],
        "blocked_artist_titles": [],
        "p6_held_r6_artists": [],
        "p6_held_r6_artist_titles": [],
        "ug1k_catalog_artists": [],
        "blocked_itunes_artist_ids": [987654321],
        "blocked_deezer_artist_ids": [1234567],
    }
    bl_path = tmp_path / "bl.json"
    bl_path.write_text(json.dumps(bl_doc), encoding="utf-8")

    pack_bl = load_pack_bl(bl_path)
    vb_bl = BlocklistIndex(bl_doc)
    w_bl = load_worker_bl([bl_path])

    must_block = [
        ("Some Indie Band", "Golden Hour feat. Beck"),
        ("Some Indie Band", "Night Song (t+pazolite Remix)"),
        ("Mary Halvorson and Weasel Walter", "Duet"),
        ("Alec K. Redfearn & the Eyesores", "Eye"),
        ("IAM", "Marseille"),
        ("TNT", "Explosive"),
        ("Official髭男dism", "Pretender"),
        ("supittsu", "Robinson"),
    ]
    for a_raw, t_raw in must_block:
        assert is_audio_blocked(
            a_raw,
            t_raw,
            pack_bl["audio_blocked_artists"],
            pack_bl["audio_blocked_artist_titles"],
            blocked_artists_collapsed=pack_bl["audio_blocked_artists_collapsed"],
        ), f"prepare_wave3_pack missed leak: {a_raw!r} / {t_raw!r}"
        assert vb_bl.is_blocked(a_raw, t_raw)[0], f"vocal_boost BlocklistIndex missed leak: {a_raw!r} / {t_raw!r}"
        row = {"artist_raw": a_raw, "title_raw": t_raw, "norm_artist": a_raw.lower(), "norm_title": t_raw.lower()}
        assert _row_blocklist_reason(row, w_bl) is not None, f"w3_teacher_worker missed leak: {a_raw!r} / {t_raw!r}"

    # No false-positive substring flood from 3-char tokens (`iam` must NOT block `williams` or `miami`)
    for safe_a in ("Williams", "Miami Horror", "Liam Gallagher", "Constantines"):
        assert not is_audio_blocked(
            safe_a,
            "Dance With Me",
            pack_bl["audio_blocked_artists"],
            pack_bl["audio_blocked_artist_titles"],
            blocked_artists_collapsed=pack_bl["audio_blocked_artists_collapsed"],
        )
        assert not vb_bl.is_blocked(safe_a, "Dance With Me")[0]
        assert _row_blocklist_reason({"artist_raw": safe_a, "title_raw": "Dance With Me"}, w_bl) is None

    # iTunes artist ID blocking via explicit field AND via `artist_id: itunes_artist:<id>` fallback
    assert vb_bl.is_blocked("Totally Clean Name", "Clean Song", itunes_artist_id=987654321) == (
        True,
        "blocked_itunes_artist_id",
    )
    assert _row_blocklist_reason(
        {"artist_raw": "Clean", "title_raw": "Song", "itunes_artist_id": 987654321}, w_bl
    ) == "blocked_itunes_artist_id:987654321"
    assert _row_blocklist_reason(
        {"artist_raw": "Clean", "title_raw": "Song", "artist_id": "itunes_artist:987654321"}, w_bl
    ) == "blocked_itunes_artist_id:987654321"


# ---------------------------------------------------------------------------
# 4. Shift-Invariant Fingerprint & Centered/Multi-Window Full-Track Seek
# ---------------------------------------------------------------------------


def test_finding4_shift_and_trim_invariant_fingerprint_mutant() -> None:
    """Shift-tolerant fingerprint achieves >=90% recall under >=50ms shift & 0.5s trim while separating unrelated tracks."""
    from scripts.clean_wave3_data import compute_compact_fingerprint

    sr = 24_000
    t = np.arange(sr * 30, dtype=np.float32) / float(sr)
    tracks: list[np.ndarray] = []
    for i in range(25):
        rng = np.random.default_rng(500 + i)
        bpm = rng.uniform(80.0, 160.0)
        f0 = rng.uniform(95.0, 260.0)
        sig = np.zeros_like(t)
        n_sec = int(rng.integers(5, 9))
        sec_len = len(t) // n_sec
        for s in range(n_sec):
            a, b = s * sec_len, min(len(t), (s + 1) * sec_len)
            ts = t[a:b]
            f_ch = f0 * float(rng.choice([1.0, 1.125, 1.25, 1.333, 1.5, 1.667, 1.875]))
            env = 0.5 + 0.5 * np.sin(2.0 * np.pi * (bpm / 60.0) * ts + rng.uniform(0, 6.28))
            seg = sum(
                (float(rng.uniform(0.12, 0.45)) / h) * np.sin(2.0 * np.pi * f_ch * h * ts)
                for h in range(1, int(rng.integers(4, 7)))
            )
            sig[a:b] = seg * env + 0.03 * rng.standard_normal(len(ts)).astype(np.float32)
        tracks.append(sig.astype(np.float32))

    def _ham(a: str, b: str) -> int:
        return (int(a, 16) ^ int(b, 16)).bit_count()

    fps = [compute_compact_fingerprint(x, sr) for x in tracks]
    for label, fn in (
        ("shift_50ms", lambda x: np.concatenate([np.zeros(int(0.05 * sr), np.float32), x[:-int(0.05 * sr)]])),
        ("shift_100ms", lambda x: np.concatenate([np.zeros(int(0.10 * sr), np.float32), x[:-int(0.10 * sr)]])),
        ("trim_tail_0.5s", lambda x: x[:-int(0.5 * sr)]),
        ("trim_head_0.5s", lambda x: x[int(0.5 * sr):]),
    ):
        dists = [_ham(fps[i], compute_compact_fingerprint(fn(tracks[i]), sr)) for i in range(len(tracks))]
        recall = sum(d <= 4 for d in dists) / len(dists)
        assert recall >= 0.90, f"{label} recall@<=4 dropped to {recall:.2%} (dists={dists})"

    unrel = [_ham(fps[i], fps[j]) for i in range(len(fps)) for j in range(i + 1, len(fps))]
    assert float(np.mean(unrel)) > 20.0
    assert sum(d <= 4 for d in unrel) == 0


def test_finding4_centered_and_multi_window_seek_for_full_tracks(tmp_path: Path) -> None:
    """Full-length tracks (>45s, e.g. Bandcamp) seek to interior center/multi-windows instead of [0, 30s] intro."""
    from scripts.clean_wave3_data import AudioHygieneConfig, compute_clip_seek_offsets
    from scripts.prepare_wave3_vocal_boost import transcode_and_dsp_check_opus

    # Short previews stay at 0.0
    assert compute_clip_seek_offsets(30.0) == [0.0]
    assert compute_clip_seek_offsets(45.0) == [0.0]
    # 180s Bandcamp track centers at (180 - 30) / 2 = 75.0s
    assert compute_clip_seek_offsets(180.0, clip_duration_s=30.0, mode="center") == [75.0]
    # Multi-window returns 3 interior windows avoiding 10% intro/outro
    offs = compute_clip_seek_offsets(240.0, clip_duration_s=30.0, mode="multi", n_windows=3)
    assert len(offs) == 3 and offs[0] >= 24.0 and offs[-1] <= 186.0 and offs[0] < offs[1] < offs[2]

    # Live ffmpeg test on a 60s WAV whose [0..15s] intro is dead silence and [15..45s] center is clean music:
    # centered seek (offset=15.0s) passes DSP cleanly whereas intro-only [0..30s] would see 50% silence!
    sr = 24_000
    n_tot = sr * 60
    t = np.arange(n_tot, dtype=np.float32) / float(sr)
    pcm = np.zeros((n_tot, 2), dtype=np.float32)
    env = 0.25 + 0.12 * np.sin(2.0 * np.pi * 0.5 * t[sr * 15 : sr * 45])
    sig = env * (
        0.5 * np.sin(2.0 * np.pi * 220.0 * t[sr * 15 : sr * 45])
        + 0.3 * np.sin(2.0 * np.pi * 330.0 * t[sr * 15 : sr * 45])
    )
    pcm[sr * 15 : sr * 45, 0] = sig
    pcm[sr * 15 : sr * 45, 1] = sig * 0.9
    src_wav = tmp_path / "bandcamp_60s.wav"
    dst_opus = tmp_path / "bandcamp_60s.opus"
    sf.write(str(src_wav), pcm, sr, subtype="FLOAT")

    res = transcode_and_dsp_check_opus(
        (str(src_wav), str(dst_opus), {"stem": "bc_1"}, AudioHygieneConfig().__dict__)
    )
    assert res["ok"] is True, f"Centered seek failed: {res}"
    assert res["record"]["seek_offset_s"] == 15.0


# ---------------------------------------------------------------------------
# 5. Per-Slot Teacher Whitening + `TeacherZCAWhitener(mode="pc1")` Stride Fix
# ---------------------------------------------------------------------------


def test_finding5_pc1_stride_aliasing_fixed_and_per_slot_whitening_compat(tmp_path: Path) -> None:
    """`mode='pc1'` no longer stride-aliases odd slots, and `per_slot=True` whitens slots independently."""
    from eigenrhythm.encoder_v2.distill import TeacherZCAWhitener
    from scripts.w3_teacher_worker import TeacherWhitener

    # 1. Exact audit mutant: (8192, 4, 16) where odd slots (bass/vocals) carry strong PC1 along dim 0
    rng = np.random.default_rng(7)
    N, S, D = 8192, 4, 16
    x_mut = rng.normal(0.0, 0.1, size=(N, S, D)).astype(np.float32)
    x_mut[:, :, 2] += 1.0  # ensure norm > 1e-6
    x_mut[:, 1, 0] = rng.normal(0.0, 12.0, size=N).astype(np.float32)
    x_mut[:, 3, 0] = rng.normal(0.0, 12.0, size=N).astype(np.float32)
    w_pc1 = TeacherZCAWhitener(mode="pc1", remove_loudness_pc=False, drop_pc1=True, max_fit_samples=32_768)
    w_pc1.fit_key("omar_stems", x_mut)
    assert abs(float(w_pc1.stats["omar_stems"]["pc1"][0])) > 0.99, (
        f"mode='pc1' stride-aliased odd slots! got pc1[:4]={w_pc1.stats['omar_stems']['pc1'][:4]}"
    )

    # 2. Per-slot ZCA + TeacherWhitener remove heterogeneous slot means (which shared-slot leaves anisotropic)
    x_het = rng.normal(0.0, 0.2, size=(512, 3, 16)).astype(np.float32)
    x_het[:, 0, 0] += 3.0
    x_het[:, 1, 1] += 3.0
    x_het[:, 2, 2] += 3.0

    w_shared = TeacherZCAWhitener(mode="zca", remove_loudness_pc=False, per_slot=False)
    w_shared.fit_key("mert_groups", x_het)
    w_slot = TeacherZCAWhitener(mode="zca", remove_loudness_pc=False, per_slot=True)
    w_slot.fit_key("mert_groups", x_het)
    assert w_slot.stats["mert_groups"]["mean"].shape == (3, 16)
    assert w_slot.stats["mert_groups"]["zca_mat"].shape == (3, 16, 16)

    y_shared = w_shared.transform_key("mert_groups", x_het)
    y_slot = w_slot.transform_key("mert_groups", x_het)
    y_slot_t = w_slot.transform_tensor("mert_groups", torch.from_numpy(x_het)).numpy()
    assert np.allclose(y_slot, y_slot_t, atol=1e-5)

    # Per-slot mean cosine within each slot drops near 0 (vs high residual anisotropy in shared-slot!)
    slot_aniso_shared = max(float(np.linalg.norm(y_shared[:, g].mean(axis=0))) for g in range(3))
    slot_aniso_perslot = max(float(np.linalg.norm(y_slot[:, g].mean(axis=0))) for g in range(3))
    assert slot_aniso_perslot < 0.08 and slot_aniso_perslot < 0.25 * slot_aniso_shared

    # Save/load round-trip for per_slot=True AND legacy v2.1/v2.2 file without __meta_per_slot
    p_slot = w_slot.save(tmp_path / "w_slot.npz")
    w_slot_rt = TeacherZCAWhitener.load(p_slot)
    assert w_slot_rt.per_slot is True
    assert np.allclose(w_slot_rt.transform_key("mert_groups", x_het), y_slot, atol=1e-6)

    # TeacherWhitener per_slot=True save/load + legacy compat
    tw = TeacherWhitener(drop_pc1=True, per_slot=True)
    tw.fit_key("omar_mix_g", x_het)
    assert tw.stats["omar_mix_g"]["mean"].shape == (3, 16)
    p_tw = tw.save(tmp_path / "tw_slot.npz")
    tw_rt = TeacherWhitener.load(p_tw)
    assert tw_rt.per_slot is True
    assert np.allclose(tw_rt.transform_key("omar_mix_g", x_het), tw.transform_key("omar_mix_g", x_het), atol=1e-6)


# ---------------------------------------------------------------------------
# 6. CLAP2-L `reg_tokens=1` Strip & 2D `(freq x time)` Patch Pooling
# ---------------------------------------------------------------------------


def test_finding6_clap2_register_token_strip_and_2d_freq_pooling() -> None:
    """Register token outliers are stripped before EP/ALF softmax and 2D patches pool frequency before time."""
    from scripts.w3_teacher_worker import (
        _detect_clap_prefix_and_grid,
        _prepare_clap_tokens_for_ep_alf,
        apply_ep_alf_frozen_torch,
    )

    class _MockClapAudio:
        audio_cfg = {
            "model_type": "naflexvit",
            "mel_bins": 128,
            "patch_freq": 16,
            "patch_time": 16,
            "naflexvit_cfg": {"embed_dim": 1024, "depth": 12, "reg_tokens": 1},
        }

    class _MockClapModel:
        audio = _MockClapAudio()

    n_pref, n_freq = _detect_clap_prefix_and_grid(_MockClapModel())
    assert n_pref == 1
    assert n_freq == 8

    # Construct 4 layers of (N=2, 1 + 8*12=97, D=32); inject massive 100x outlier in register token 0
    gen = torch.Generator().manual_seed(11)
    patches = [torch.randn(2, 96, 32, generator=gen) for _ in range(4)]
    reg_small = [torch.randn(2, 1, 32, generator=gen) * 0.1 for _ in range(4)]
    reg_huge = [torch.ones(2, 1, 32) * 100.0 for _ in range(4)]

    s_small = [torch.cat([r, p], dim=1) for r, p in zip(reg_small, patches)]
    s_huge = [torch.cat([r, p], dim=1) for r, p in zip(reg_huge, patches)]

    prep_small = _prepare_clap_tokens_for_ep_alf(s_small, n_prefix_tokens=n_pref, n_freq_patches=n_freq)
    prep_huge = _prepare_clap_tokens_for_ep_alf(s_huge, n_prefix_tokens=n_pref, n_freq_patches=n_freq)
    assert prep_small[0].shape == (2, 12, 32)
    out_small = apply_ep_alf_frozen_torch(prep_small, n_segments=6)
    out_huge = apply_ep_alf_frozen_torch(prep_huge, n_segments=6)
    assert float((out_small - out_huge).abs().max().item()) == 0.0

    # Also verify NaFlexViT patch_coords + patch_valid path
    coords = torch.zeros(2, 96, 2, dtype=torch.long)
    for f in range(8):
        for t_i in range(12):
            idx = f * 12 + t_i
            coords[:, idx, 0] = f
            coords[:, idx, 1] = t_i
    valid = torch.ones(2, 96, dtype=torch.bool)
    prep_coord = _prepare_clap_tokens_for_ep_alf(
        s_huge, n_prefix_tokens=1, patch_coords=coords, patch_valid=valid
    )
    assert prep_coord[0].shape == (2, 12, 32)
    assert torch.allclose(prep_coord[0], prep_huge[0], atol=1e-5)


# ---------------------------------------------------------------------------
# 7. `evaluate_ug1k_padding_fidelity` Group Projs + Unit-Norm OMAR + v2.2 ZCA
# ---------------------------------------------------------------------------


def test_finding7_evaluate_ug1k_padding_fidelity_v22_zca_and_group_projs(tmp_path: Path, monkeypatch) -> None:
    """`evaluate_ug1k_padding_fidelity` includes `group_projs`, unit-norms raw OMAR, and applies `v2.2` ZCA."""
    from eigenrhythm.bench import v2_suite
    from eigenrhythm.bench.v2_inductive_eval import evaluate_ug1k_padding_fidelity
    from eigenrhythm.encoder_v1.model import TeacherDistillProjector
    from eigenrhythm.encoder_v2.distill import TeacherZCAWhitener

    rng = np.random.default_rng(123)
    N, C, G, D_om, D_mu, D_c = 40, 3, 3, 16, 16, 16

    # Generate student compact embeddings and derive raw un-normalized OMAR (norm ~15.77)
    # with distinct per-group rotations so `group_projs` is strictly necessary to achieve cos ~ 1.0!
    s_mx = rng.normal(0.0, 1.0, size=(N, C, D_c)).astype(np.float32)
    s_mx_mean = s_mx.mean(axis=1)
    s_mx_mean /= np.linalg.norm(s_mx_mean, axis=-1, keepdims=True)
    rot_g = [np.linalg.qr(rng.normal(0.0, 1.0, size=(D_c, D_om)))[0].astype(np.float32) for _ in range(G)]
    om_base_g = np.stack([s_mx_mean @ R for R in rot_g], axis=1)  # (N, G, D_om)
    # Add anisotropic offset & chunk copies, then scale to raw norm ~15.77 (matching real ug1k/embeddings_v2/omar.npy!)
    om_base_g = om_base_g + np.array([1.2, -0.9, 0.7] + [0.0] * (D_om - 3), dtype=np.float32)
    t_omar_unit = np.repeat(om_base_g[:, None, :, :], C, axis=1)
    t_omar_unit /= np.linalg.norm(t_omar_unit, axis=-1, keepdims=True)
    t_omar_raw = t_omar_unit * 15.77

    t_mulan_raw = rng.normal(0.0, 1.0, size=(N, C, D_mu)).astype(np.float32)
    t_mulan_raw += np.array([1.5, 1.0] + [0.0] * (D_mu - 2), dtype=np.float32)
    t_mulan_raw /= np.linalg.norm(t_mulan_raw, axis=-1, keepdims=True)

    t_dyn = rng.normal(-12.0, 3.0, size=(N, C, 8)).astype(np.float32)

    # Fit v2.2 ZCA whitener on unit-norm OMAR and MuLan
    w = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True, drop_pc1=False, zca_eps_ratio=0.05)
    om_unit_avg = t_omar_unit.mean(axis=1)
    om_unit_avg /= np.linalg.norm(om_unit_avg, axis=-1, keepdims=True)
    mu_avg = t_mulan_raw.mean(axis=1)
    mu_avg /= np.linalg.norm(mu_avg, axis=-1, keepdims=True)
    loud = t_dyn[:, :, 0].mean(axis=1)
    w.fit_key("omar_mix_g", om_unit_avg, loudness=loud)
    w.fit_key("mulan", mu_avg, loudness=loud)

    t_om_w = w.transform_key("omar_mix_g", om_unit_avg, normalize=True)  # (N, G, D_om)
    t_mu_w = w.transform_key("mulan", mu_avg, normalize=True)  # (N, D_mu)

    # Build a TeacherDistillProjector whose `stream_projs[0] + group_projs` recovers `t_om_w`!
    proj = TeacherDistillProjector(compact_dim=D_c, n_streams=5, n_groups=G, teacher_dim=D_om).eval()

    # Zero `stream_projs[0]` and put the full per-group whitened map into `group_projs[g]`:
    # if `evaluate_ug1k_padding_fidelity` omitted `group_projs`, cosine would be 0.0!
    with torch.no_grad():
        xb = torch.from_numpy(s_mx_mean)
        proj.stream_projs[0][1].weight.zero_()
        proj.stream_projs[0][1].bias.zero_()
        for g in range(G):
            hg = proj.group_projs[g][0](xb).numpy().astype(np.float64)
            # Include bias via augmented column to fit exact affine map onto whitened targets
            hg_aug = np.concatenate([hg, np.ones((N, 1), dtype=np.float64)], axis=1)
            sol = np.linalg.lstsq(hg_aug, t_om_w[:, g].astype(np.float64), rcond=None)[0].astype(np.float32)
            proj.group_projs[g][1].weight.copy_(torch.from_numpy(sol[:-1].T))
            proj.group_projs[g][1].bias.copy_(torch.from_numpy(sol[-1]))

    # Save ug1k fixtures + student emb_npz + fake checkpoint + whitener
    data_root = tmp_path / "data"
    ug_v2 = data_root / "bench_underground_1k" / "embeddings_v2"
    ug_v2.mkdir(parents=True)
    np.save(ug_v2 / "mulan.npy", t_mulan_raw)
    np.save(ug_v2 / "omar.npy", t_omar_raw)
    np.save(ug_v2 / "dynamics.npy", t_dyn)

    s_dyn = np.zeros((N, C, 16), dtype=np.float32)
    s_dyn[:, :, 8] = t_dyn[:, :, 0]
    emb_npz = tmp_path / "student_ug1k.npz"
    np.savez(
        emb_npz,
        mulan_emb=np.repeat(t_mu_w[:, None, :], C, axis=1),
        clap2_emb=rng.normal(0.0, 1.0, size=(N, C, 16)).astype(np.float32),
        stream_mix=s_mx,
        stem_active=np.full((N, C, 4), 0.7, dtype=np.float32),
        dynamics=s_dyn,
    )

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    ckpt_p = ckpt_dir / "stage1.pt"
    ckpt_p.write_bytes(b"mock")
    w.save(ckpt_dir / "stage1_teacher_whitener.npz")

    class _FakeModel:
        teacher_proj = proj

    monkeypatch.setattr(v2_suite, "load_encoder_checkpoint", lambda *a, **k: (_FakeModel(), {}))

    rep = evaluate_ug1k_padding_fidelity(data_root, emb_npz, stage1_ckpt=ckpt_p, device="cpu")
    assert rep["mulan_fidelity"]["whitener_applied"] is True
    assert rep["mulan_fidelity"]["mean_cosine"] > 0.999
    assert rep["mulan_fidelity"]["r_at_1_17k"] == 1.0
    # Verify OMAR teacher_proj cosine reflects group_projs + unit-norm + ZCA alignment accurately
    om_cos = rep["omar_stream_mix"]["teacher_proj_whitened_cos"]
    assert om_cos is not None and om_cos > 0.95, f"Expected aligned OMAR teacher_proj cos > 0.95, got {om_cos}"


# ---------------------------------------------------------------------------
# 8 & 13. Center-15s DSP, Skip GPU on dsp_ok=False, base_ok before MAD, Opus MDCT, Flatness
# ---------------------------------------------------------------------------


def test_finding8_and_13_dsp_center_crop_skip_gpu_mad_mask_mdct_and_flatness(tmp_path: Path) -> None:
    """Verify all DSP hygiene fixes: center-15s check, GPU skip, pre-MAD base_ok mask, MDCT overshoot, flatness."""
    from scripts.clean_wave3_data import analyze_pcm_dsp
    from scripts.w3_teacher_worker import (
        ExtractionConfig,
        _decode_chunk_rows_streaming,
        compute_teacher_quality_masks,
        run_teacher_extraction,
    )

    sr = 24_000
    # 1. Center-15s silent inside a 30s track MUST fail DSP!
    t30 = np.arange(sr * 30, dtype=np.float32) / float(sr)
    music30 = 0.25 * np.sin(2.0 * np.pi * 220.0 * t30)
    pcm_silent_mid = np.stack([music30, music30], axis=1).astype(np.float32)
    pcm_silent_mid[int(sr * 7.5) : int(sr * 22.5), :] = 1e-6

    rows = [{"stem": "mid_silent", "track_id": "t:1", "hf_shard_path": "s.tar", "arcname": "mid_silent.opus"}]
    _, dsp_ok, _ = _decode_chunk_rows_streaming(
        rows,
        hf_repo="dummy",
        tar_dir=tmp_path,
        tar_last_shard_idx={},
        cur_shard_idx=0,
        evict_downloaded_tars=False,
        clip_seconds=15.0,
        audio_resolver=lambda _r: (pcm_silent_mid, sr),
    )
    assert bool(dsp_ok[0]) is False, "Silent center-15s crop was missed by DSP!"

    # 2. Post-Opus MDCT overshoot (~1.02 oscillating peaks) must NOT false-positive clip when post_opus=True,
    #    while true flat-top >=5ms rail clipping MUST still fail!
    t18 = np.arange(sr * 18, dtype=np.float32) / float(sr)
    loud_osc = (0.72 * np.sin(2.0 * np.pi * 180.0 * t18) + 0.31 * np.sin(2.0 * np.pi * 540.0 * t18)).astype(np.float32)
    # Create ~8% samples in [1.00, 1.03] oscillating smoothly (simulating Opus MDCT overshoot on loud commercial master)
    loud_osc = loud_osc * (1.03 / float(np.max(np.abs(loud_osc))))
    pcm_mdct = np.stack([loud_osc, loud_osc * 0.98], axis=1)
    assert "severe_clipping" not in analyze_pcm_dsp(pcm_mdct, sr, post_opus=True)["reasons"]

    pcm_flat = pcm_mdct.copy()
    pcm_flat[1000 : 1000 + int(sr * 0.008), 0] = 1.0  # 8ms true flat-top rail
    assert "severe_clipping" in analyze_pcm_dsp(pcm_flat, sr, post_opus=True)["reasons"]

    # 3. `white_noise_flatness` with sr-scaled n_fft catches static across 16 kHz, 24 kHz, 48 kHz
    for sr_t in (16_000, 24_000, 48_000):
        wn = (0.15 * np.random.default_rng(sr_t).standard_normal((sr_t * 16, 2))).astype(np.float32)
        assert "white_noise_static" in analyze_pcm_dsp(wn, sr_t)["reasons"]

    # 4. `base_ok` masked BEFORE `_embedding_validity_mask` MAD so dsp_ok=False rows cannot corrupt MAD
    rng = np.random.default_rng(99)
    n_good, n_bad = 24, 16
    good_vecs = rng.normal(0.0, 1.0, size=(n_good, 32)).astype(np.float32)
    good_vecs /= np.linalg.norm(good_vecs, axis=-1, keepdims=True)
    # Bad rows all collapsed onto an identical hub direction
    hub_dir = np.ones((1, 32), dtype=np.float32)
    hub_dir /= np.linalg.norm(hub_dir)
    bad_vecs = np.repeat(hub_dir, n_bad, axis=0)
    all_vecs = np.concatenate([good_vecs, bad_vecs], axis=0)
    dsp_flags = np.array([True] * n_good + [False] * n_bad, dtype=bool)
    masks = compute_teacher_quality_masks({"mulan": all_vecs}, dsp_ok=dsp_flags)
    assert bool(masks["hubness_outlier_mulan"][n_good:].any()) is False
    assert bool(masks["valid_mulan"][:n_good].all()) is True

    # 5. `run_teacher_extraction` skips `ext.extract_batch` on `dsp_ok=False` tracks
    pack_man = tmp_path / "pack.jsonl"
    vb_man = tmp_path / "vb.jsonl"
    mask_json = tmp_path / "mask.json"
    bl_json = tmp_path / "bl.json"
    pack_man.write_text(
        "\n".join(
            [
                json.dumps({"track_id": "fma:1", "stem": "good_1", "shard": "s0.tar", "arcname": "good_1.opus", "norm_artist": "a1", "norm_title": "t1"}),
                json.dumps({"track_id": "fma:2", "stem": "bad_2", "shard": "s0.tar", "arcname": "bad_2.opus", "norm_artist": "a2", "norm_title": "t2"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    vb_man.write_text("", encoding="utf-8")
    mask_json.write_text(json.dumps({"keep_stems": ["good_1", "bad_2"]}), encoding="utf-8")
    bl_json.write_text(json.dumps({"blocked_artists": []}), encoding="utf-8")

    clean_15s = np.stack([music30[: sr * 15], music30[: sr * 15] * 0.9], axis=1).astype(np.float32)
    silent_15s = np.full((sr * 15, 2), 1e-6, dtype=np.float32)
    extracted_counts: list[int] = []

    class _SpyExtractor:
        batch_size = 8

        def extract_batch(self, pcms: list[np.ndarray]) -> dict[str, np.ndarray]:
            n = len(pcms)
            extracted_counts.append(n)
            return {
                "mulan": np.ones((n, 512), dtype=np.float32),
                "clap2_mid": np.ones((n, 1024), dtype=np.float32),
                "mert_ep_alf": np.ones((n, 1024), dtype=np.float32),
                "mert_groups": np.ones((n, 3, 1024), dtype=np.float32),
                "omar_mix_k": np.ones((n, 6, 1024), dtype=np.float32),
                "omar_mix_g": np.ones((n, 3, 1024), dtype=np.float32),
                "omar_stems": np.ones((n, 4, 1024), dtype=np.float32),
                "dynamics": np.ones((n, 16), dtype=np.float32),
                "stem_active": np.ones((n, 6, 4), dtype=np.float32),
            }

    cfg = ExtractionConfig(
        wave3_pack_manifest=str(pack_man),
        audio_clean_mask_json=str(mask_json),
        vocal_boost_manifest=str(vb_man),
        blocklist_paths=(str(bl_json),),
        work_dir=str(tmp_path / "work"),
        shard_size=10,
        clip_seconds=15.0,
        device="cpu",
        auto_download_metadata=False,
        upload_to_hf=False,
    )
    run_teacher_extraction(
        cfg,
        extractor=_SpyExtractor(),
        audio_resolver=lambda r: (clean_15s if r["stem"] == "good_1" else silent_15s, sr),
    )
    # GPU extractor was called on ONLY the 1 valid track (not the failed track!)
    assert extracted_counts == [1]
    with np.load(tmp_path / "work" / "shards" / "teacher_shard_0000.npz", allow_pickle=False) as z:
        stems_order = list(z["stems"])
        i_good = stems_order.index("good_1")
        i_bad = stems_order.index("bad_2")
        assert bool(z["valid_dsp"][i_good]) is True
        assert bool(z["valid_dsp"][i_bad]) is False
        assert float(np.abs(z["mulan"][i_bad]).max()) == 0.0
        assert float(np.abs(z["mulan"][i_good]).max()) > 0.5


# ---------------------------------------------------------------------------
# 9. Anti-Aliased Resampling (GTSinger 48->24 kHz) & iTunes norm_album NFKD
# ---------------------------------------------------------------------------


def test_finding10_and_13_antialiased_resampling_and_itunes_norm_album_nfkd() -> None:
    """Polyphase 48->24 kHz resampling suppresses 18 kHz aliasing by >50 dB (unlike linear np.interp)."""
    from scripts.prepare_wave3_vocal_boost import _resample_pcm_antialiased, norm_title_nfkd

    sr_in, sr_out = 48_000, 24_000
    t = np.arange(sr_in * 2, dtype=np.float32) / float(sr_in)
    # 18 kHz sibilance tone (above 24 kHz Nyquist = 12 kHz -> aliases to 6 kHz without anti-aliasing)
    tone_18k = np.sin(2.0 * np.pi * 18_000.0 * t).astype(np.float32)[:, None]

    # Compare linear np.interp vs anti-aliased resample_poly
    y_poly = _resample_pcm_antialiased(tone_18k, sr_in, sr_out)[:, 0]
    rms_poly_db = 20.0 * np.log10(float(np.sqrt(np.mean(y_poly[2000:-2000] ** 2))) + 1e-12)
    assert rms_poly_db < -50.0, f"Expected >50 dB alias suppression, got {rms_poly_db:.1f} dB"

    # iTunes norm_album NFKD check
    assert norm_title_nfkd("Bagarre Générale") == "bagarre generale"
    assert norm_title_nfkd("Le Monopole du Cœur") == "le monopole du coeur"


# ---------------------------------------------------------------------------
# 10. Jamendo Empty-Album Dedup, `stem_active_k` Clean Gate, `dynamics[:, 12:16]` Aug Starvation
# ---------------------------------------------------------------------------


def test_finding11_jamendo_empty_album_dedup(tmp_path: Path) -> None:
    """Jamendo 30s duplicates with empty `norm_album` are deduplicated while FMA empty-album tracks stay kept."""
    from scripts.clean_wave3_data import AudioHygieneConfig, build_audio_clean_mask

    manifest = tmp_path / "man.jsonl"
    rows = [
        {"track_id": "jamendo:101", "stem": "jam_101", "source": "mtg_jamendo_raw30s", "norm_artist": "jam band", "norm_title": "midnight groove", "norm_album": "", "duration_s": 30.0, "opus_bytes": 200000},
        {"track_id": "jamendo:102", "stem": "jam_102", "source": "mtg_jamendo_raw30s", "norm_artist": "jam band", "norm_title": "midnight groove", "norm_album": "", "duration_s": 30.0, "opus_bytes": 199000},
        {"track_id": "fma:000001", "stem": "fma_000001", "source": "fma_large", "norm_artist": "fma band", "norm_title": "midnight groove", "norm_album": "", "duration_s": 30.0, "opus_bytes": 200000},
        {"track_id": "fma:000002", "stem": "fma_000002", "source": "fma_large", "norm_artist": "fma band", "norm_title": "midnight groove", "norm_album": "", "duration_s": 30.0, "opus_bytes": 199000},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    res = build_audio_clean_mask(manifest, tmp_path / "mask.json", cfg=AudioHygieneConfig())
    assert "jam_101" in res["keep_stems"]
    assert "jam_102" in res["drop_reasons_by_stem"]
    assert "near_duplicate_meta_duration" in res["drop_reasons_by_stem"]["jam_102"]
    assert "fma_000001" in res["keep_stems"] and "fma_000002" in res["keep_stems"]


def test_finding12_stem_active_k_clean_gate_and_dynamics_spectral_batch_fraction() -> None:
    """Inactive segments gate strictly to 0.0 in `stem_active_k`, and `dynamics[:, 12:16]` gets 15-25% batch frac."""
    from eigenrhythm.encoder_v2.distill import Stage1LoudnessEQAugConfig, Stage1LoudnessEQAugment
    from scripts.w3_teacher_worker import extract_dynamics_and_gates

    sr = 24_000
    n_tot = sr * 6  # 6 segments of 1s each
    t = np.arange(n_tot, dtype=np.float32) / float(sr)
    mix = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    stems = np.zeros((1, 4, n_tot), dtype=np.float32)
    # Stem 3 (vocals): active in segments 0..2 (strong), sub-threshold in segments 3..5 (rel ~ 0.04 < 0.055)
    stems[0, 3, : sr * 3] = 0.15 * np.sin(2.0 * np.pi * 440.0 * t[: sr * 3])
    stems[0, 3, sr * 3 :] = 0.008 * np.sin(2.0 * np.pi * 440.0 * t[sr * 3 :])  # fails both st_rms_k>=0.012 & rel>=0.055
    stems[0, 0, :] = mix * 0.8

    _dyn, sa_chunk, sa_k = extract_dynamics_and_gates(mix[None, :], stems, temporal_k=6)
    assert bool(sa_chunk[0, 3]) is True
    assert float(sa_k[0, :3, 3].min()) >= 0.5
    # Inactive segments MUST be strictly 0.0 (not 0.11..0.50!)
    assert float(sa_k[0, 3:, 3].max()) == 0.0

    # `dynamics[:, 12:16]` supervision batch fraction under default `Stage1LoudnessEQAugConfig`
    B = 2048
    feats = torch.zeros(B, 240, 8)
    aux = torch.zeros(B, 8, 4)
    aug = Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig()).train()
    _, _, tgts, _ = aug(
        feats,
        aux,
        {"valid_dynamics": torch.ones(B, dtype=torch.bool)},
        generator=torch.Generator().manual_seed(42),
    )
    assert tgts is not None
    frac_spec = float((tgts["valid_dynamics"] & tgts["valid_dynamics_spectral"]).float().mean().item())
    assert 0.15 <= frac_spec <= 0.25, f"Expected dynamics[12:16] batch fraction in [0.15, 0.25], got {frac_spec:.4f}"


# ---------------------------------------------------------------------------
# 11. Wave-4 Audit b610af09 Fixes in `scripts/prepare_wave3_pack.py` (#1, #2, #3, #12)
# ---------------------------------------------------------------------------


def _make_mini_corpus_sqlite(
    db_path: Path,
    *,
    tracks: list[dict],
    users: list[str],
    listens: list[tuple[str, int, int]] | None = None,
) -> None:
    import sqlite3

    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            "CREATE TABLE catalog_tracks ("
            "track_id INTEGER PRIMARY KEY, artist TEXT, title TEXT, "
            "norm_artist TEXT, norm_title TEXT, recording_mbid TEXT, artist_mbid TEXT, "
            "deezer_track_id TEXT, chunk_status TEXT)"
        )
        for tr in tracks:
            con.execute(
                "INSERT INTO catalog_tracks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    tr["track_id"],
                    tr["artist"],
                    tr["title"],
                    tr["norm_artist"],
                    tr["norm_title"],
                    tr.get("recording_mbid", ""),
                    tr.get("artist_mbid", ""),
                    tr.get("deezer_track_id", ""),
                    tr.get("chunk_status", "ok"),
                ),
            )
        con.execute("CREATE TABLE users (user_name TEXT PRIMARY KEY)")
        for u in users:
            con.execute("INSERT INTO users VALUES (?)", (u,))
        con.execute("CREATE TABLE user_listens (user_name TEXT, ts INTEGER, track_id INTEGER)")
        for un, tid, cnt in (listens or []):
            for k in range(cnt):
                con.execute("INSERT INTO user_listens VALUES (?, ?, ?)", (un, 1700000000 + k, tid))
        con.commit()
    finally:
        con.close()


def test_b610_finding1_cross_benchmark_eval_user_stripping_and_verify(tmp_path: Path) -> None:
    """Behavioral + username cross-benchmark stripping & real `verify_wave3_zero_leakage` assertions."""
    from scripts import prepare_wave3_pack as pw3

    data_dir = tmp_path / "data"
    p6_dir = data_dir / "bench_p6"
    ug_dir = data_dir / "bench_underground_1k"
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 6 shared tracks between p6 and ug1k (via recording_mbid & norm artist/title)
    shared_tracks = [
        {
            "track_id": 100 + i,
            "artist": f"Shared Artist {i}",
            "title": f"Shared Song {i}",
            "norm_artist": f"shared artist {i}",
            "norm_title": f"shared song {i}",
            "recording_mbid": f"rec-mbid-{i}",
            "artist_mbid": f"art-mbid-{i}",
        }
        for i in range(6)
    ]
    _make_mini_corpus_sqlite(
        p6_dir / "corpus.sqlite",
        tracks=shared_tracks,
        users=["p6_corp_u0"],
        listens=[("p6_corp_u0", 100, 5), ("p6_corp_u0", 101, 4), ("p6_corp_u0", 102, 7)],
    )
    (p6_dir / "embeddings_v2").mkdir(parents=True, exist_ok=True)
    (p6_dir / "embeddings_v2" / "keys.json").write_text(
        json.dumps([f"track:{tr['track_id']}" for tr in shared_tracks]), encoding="utf-8"
    )

    # ug1k eval user `ug_leak_user` listens to tracks 0..3 with distinct playcounts (6, 9, 4, 11)
    _make_mini_corpus_sqlite(
        ug_dir / "corpus.sqlite",
        tracks=shared_tracks,
        users=["ug_leak_user", "ug_other_user"],
        listens=[
            ("ug_leak_user", 100, 6),
            ("ug_leak_user", 101, 9),
            ("ug_leak_user", 102, 4),
            ("ug_leak_user", 103, 11),
            ("ug_other_user", 104, 2),
        ],
    )
    (ug_dir / "embeddings_v2").mkdir(parents=True, exist_ok=True)
    (ug_dir / "embeddings_v2" / "keys.json").write_text(
        json.dumps([f"track:{tr['track_id']}" for tr in shared_tracks]), encoding="utf-8"
    )

    # external_lb_100k.npz: user 0 is p6 eval user (plays tracks 2,3,4,5 with counts 8,5,3,12),
    # user 1 is clean, user 2 is anonymized `ug_leak_user`!
    t_ptr_100 = np.array([0, 4, 7, 11], dtype=np.int64)
    t_idx_100 = np.array([2, 3, 4, 5, 0, 1, 5, 0, 1, 2, 3], dtype=np.int32)
    t_cnt_100 = np.array([8, 5, 3, 12, 1, 1, 2, 6, 9, 4, 11], dtype=np.int32)
    arts = np.arange(6, dtype=np.int32)
    np.savez_compressed(
        p6_dir / "external_lb_100k.npz",
        t_ptr=t_ptr_100,
        t_idx=t_idx_100,
        t_cnt=t_cnt_100,
        a_ptr=t_ptr_100,
        a_idx=t_idx_100,
        a_cnt=t_cnt_100,
        track_artist_id=arts,
        meta_json=np.frombuffer(json.dumps({"excluded_corpus_users": 1}).encode("utf-8"), dtype=np.uint8),
    )

    bl = {
        "schema_version": "wave3_blocklist_v2",
        "counts": {},
        "checksums_sha256": {},
        "p6_corpus_usernames": ["p6_corp_u0"],
        "p6_eval_1k_orig_ids": [0],
        "ug1k_eval_1k_usernames": ["ug_leak_user", "ug_other_user"],
        "lb_blocked_usernames": ["p6_corp_u0", "ug_leak_user", "ug_other_user"],
        "p6_held_r6_artists": ["held artist"],
        "p6_held_r6_artist_titles": [],
        "ug1k_catalog_artists": ["mary halvorson"],
        "ug1k_catalog_artist_titles": [],
        "library_db_artists": ["personal fav artist"],
        "audio_blocked_artists": ["held artist", "mary halvorson", "personal fav artist"],
        "audio_blocked_artist_titles": [],
        "audio_blocked_art_mbids": ["blocked-art-mbid-1"],
        "audio_blocked_rec_mbids": [],
    }
    bl_path = out_dir / "wave3_blocklist.json"
    bl_path.write_text(json.dumps(bl), encoding="utf-8")

    # 1) Write a leaky p6 matrix containing anonymized ug1k eval user (row 1, orig_id=2) -> verifier MUST fail!
    p6_cat = pw3._load_catalog_index(p6_dir)
    ug_t_profs, shared_p6_t, _, _ = pw3._load_ug1k_eval_profiles_in_p6_space(ug_dir, p6_cat)
    leaky_ptr = np.array([0, 3, 7], dtype=np.int64)
    leaky_idx = np.array([0, 1, 5, 0, 1, 2, 3], dtype=np.int32)
    leaky_cnt = np.array([1, 1, 2, 6, 9, 4, 11], dtype=np.int32)
    np.savez_compressed(
        out_dir / "external_lb_wave3_p6.npz",
        t_ptr=leaky_ptr,
        t_idx=leaky_idx,
        t_cnt=leaky_cnt,
        t_source_id=np.zeros(2, dtype=np.int8),
        a_ptr=leaky_ptr,
        a_idx=leaky_idx,
        a_cnt=leaky_cnt,
        a_source_id=np.zeros(2, dtype=np.int8),
        track_artist_id=arts,
        train_orig_ids=np.array([1, 2], dtype=np.int64),
        eval_orig_ids=np.array([0], dtype=np.int64),
        meta_json=np.frombuffer(
            json.dumps({"zero_overlap_verified": True, "overlap_with_bench_users": 0}).encode("utf-8"),
            dtype=np.uint8,
        ),
    )
    with pytest.raises(AssertionError, match="LEAKAGE: .* ug1k eval users"):
        pw3.verify_wave3_zero_leakage(out_dir, bl_path, data_dir=data_dir)

    # Strip matched behavioral row and re-verify -> MUST pass with 0 hits
    hits, stats = pw3._find_behavioral_eval_matches_in_csr(
        leaky_ptr, leaky_idx, leaky_cnt, ug_t_profs, shared_p6_t
    )
    assert hits == {1} and stats["matched_by_behavior"] == 1
    c_ptr, c_idx, c_cnt, c_src = pw3._filter_csr_rows(
        leaky_ptr, leaky_idx, leaky_cnt, np.zeros(2, dtype=np.int8), hits
    )
    np.savez_compressed(
        out_dir / "external_lb_wave3_p6.npz",
        t_ptr=c_ptr,
        t_idx=c_idx,
        t_cnt=c_cnt,
        t_source_id=c_src,
        a_ptr=c_ptr,
        a_idx=c_idx,
        a_cnt=c_cnt,
        a_source_id=c_src,
        track_artist_id=arts,
        train_orig_ids=np.array([1], dtype=np.int64),
        eval_orig_ids=np.array([0], dtype=np.int64),
        meta_json=np.frombuffer(
            json.dumps({"zero_overlap_verified": True, "overlap_with_bench_users": 0}).encode("utf-8"),
            dtype=np.uint8,
        ),
    )

    # 2) Reverse check: ug1k matrix containing anonymized p6 eval user (orig_id=0) -> MUST fail, then pass after strip!
    ug_cat = pw3._load_catalog_index(ug_dir)
    p6_t_profs, shared_ug_t, _, _ = pw3._load_p6_eval_profiles_in_ug1k_space(p6_dir, {0}, ug_cat)
    ug_leaky_ptr = np.array([0, 4, 7], dtype=np.int64)
    ug_leaky_idx = np.array([2, 3, 4, 5, 0, 1, 5], dtype=np.int32)
    ug_leaky_cnt = np.array([8, 5, 3, 12, 2, 2, 1], dtype=np.int32)
    np.savez_compressed(
        out_dir / "external_lb_wave3_ug1k.npz",
        t_ptr=ug_leaky_ptr,
        t_idx=ug_leaky_idx,
        t_cnt=ug_leaky_cnt,
        t_source_id=np.zeros(2, dtype=np.int8),
        a_ptr=ug_leaky_ptr,
        a_idx=ug_leaky_idx,
        a_cnt=ug_leaky_cnt,
        a_source_id=np.zeros(2, dtype=np.int8),
        track_artist_id=arts,
        meta_json=np.frombuffer(
            json.dumps(
                {
                    "zero_overlap_verified": True,
                    "overlap_with_bench_users": 0,
                    "excluded_ug1k_eval_1k_users": 2,
                }
            ).encode("utf-8"),
            dtype=np.uint8,
        ),
    )
    with pytest.raises(AssertionError, match="LEAKAGE: .* p6 eval users"):
        pw3.verify_wave3_zero_leakage(out_dir, bl_path, data_dir=data_dir)

    ug_hits, _ = pw3._find_behavioral_eval_matches_in_csr(
        ug_leaky_ptr, ug_leaky_idx, ug_leaky_cnt, p6_t_profs, shared_ug_t
    )
    assert ug_hits == {0}
    uc_ptr, uc_idx, uc_cnt, uc_src = pw3._filter_csr_rows(
        ug_leaky_ptr, ug_leaky_idx, ug_leaky_cnt, np.zeros(2, dtype=np.int8), ug_hits
    )
    np.savez_compressed(
        out_dir / "external_lb_wave3_ug1k.npz",
        t_ptr=uc_ptr,
        t_idx=uc_idx,
        t_cnt=uc_cnt,
        t_source_id=uc_src,
        a_ptr=uc_ptr,
        a_idx=uc_idx,
        a_cnt=uc_cnt,
        a_source_id=uc_src,
        track_artist_id=arts,
        meta_json=np.frombuffer(
            json.dumps(
                {
                    "zero_overlap_verified": True,
                    "overlap_with_bench_users": 0,
                    "excluded_ug1k_eval_1k_users": 2,
                }
            ).encode("utf-8"),
            dtype=np.uint8,
        ),
    )
    rep = pw3.verify_wave3_zero_leakage(out_dir, bl_path, data_dir=data_dir)
    assert rep["ok"] is True
    assert rep["checks"]["taste_p6"]["cross_benchmark_ug1k_behavioral_hits"] == 0
    assert rep["checks"]["taste_ug1k"]["cross_benchmark_p6_behavioral_hits"] == 0

    # 3) Audio manifest collab token leak (`mary halvorson and weasel walter`) + library.db artist leak MUST fail!
    man_p = out_dir / "wave3_audio_manifest.jsonl"
    man_p.write_text(
        json.dumps(
            {
                "track_id": "fma:999",
                "norm_artist": "mary halvorson and weasel walter",
                "artist_raw": "Mary Halvorson and Weasel Walter",
                "norm_title": "improv one",
                "title_raw": "Improv One",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="LEAKAGE"):
        pw3.verify_wave3_zero_leakage(out_dir, bl_path, data_dir=data_dir)

    man_p.write_text(
        json.dumps(
            {
                "track_id": "fma:1000",
                "norm_artist": "guest feat personal fav artist",
                "artist_raw": "Guest feat. Personal Fav Artist",
                "norm_title": "clean song",
                "title_raw": "Clean Song",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="LEAKAGE"):
        pw3.verify_wave3_zero_leakage(out_dir, bl_path, data_dir=data_dir)


def test_b610_finding2_extract_clean_p6_artist_csr_mega_user_and_live_probe(tmp_path: Path) -> None:
    """In-bracket symmetric-Jaccard matching beats mega-user supersets AND succeeds live on `external_lb_100k.npz`."""
    from eigenrhythm.bench.bench_1k_p6 import sample_stratified_1k_users
    from eigenrhythm.bench.fast_eval import load_fast_pack
    from eigenrhythm.model.phase8_wave2 import resolve_data_dir
    from scripts import prepare_wave3_pack as pw3

    # 1) Synthetic adversarial test: MBID-variant eval user (9/10 artists in-bracket) + earlier mega-user (10/10, 60 arts)
    N_art = 80
    arts = np.arange(N_art, dtype=np.int32)
    t_rows = []
    a_rows = []
    # Build 40 monotonic users; user 15 is eval with MBID-variant missing 1 artist; user 5 is a mega-user!
    for u in range(40):
        base = (u * 2) % 60
        if u == 5:
            # Mega-user covering artists 0..69 (superset of user 15!)
            t_ix = np.array([base, base + 1], dtype=np.int32)
            t_ct = np.array([1, 1], dtype=np.int32)
            a_ix = np.arange(70, dtype=np.int32)
            a_ct = np.full(70, 50, dtype=np.int32)
        elif u == 15:
            # Eval user with 10 track artists, where artist 39 has an MBID-variant string in a_ptr (only 9/10 present)
            t_ix = np.arange(30, 40, dtype=np.int32)
            t_ct = np.array([2, 3, 4, 2, 5, 3, 2, 4, 6, 3], dtype=np.int32)
            a_ix = np.array([30, 31, 32, 33, 34, 35, 36, 37, 38, 75], dtype=np.int32)
            a_ct = np.array([2, 3, 4, 2, 5, 3, 2, 4, 6, 3], dtype=np.int32)
        else:
            t_ix = np.array([base, base + 1, base + 2], dtype=np.int32)
            t_ct = np.array([2, 3, 4], dtype=np.int32)
            a_ix = np.array([base, base + 1, base + 2, 70 + (u % 9)], dtype=np.int32)
            a_ct = np.array([2, 3, 4, 1], dtype=np.int32)
        t_rows.append((t_ix, t_ct))
        a_rows.append((a_ix, a_ct))

    t_ptr, t_idx, t_cnt, _ = pw3._csr_from_rows(t_rows, source_id=0)
    a_ptr, a_idx, a_cnt, _ = pw3._csr_from_rows(a_rows, source_id=0)
    syn_npz = tmp_path / "syn_ext_100k.npz"
    np.savez_compressed(
        syn_npz,
        t_ptr=t_ptr,
        t_idx=t_idx,
        t_cnt=t_cnt,
        a_ptr=a_ptr,
        a_idx=a_idx,
        a_cnt=a_cnt,
        track_artist_id=arts,
        meta_json=np.frombuffer(b"{}", dtype=np.uint8),
    )
    new_a_ptr, _, _, stats = pw3._extract_clean_p6_artist_csr_from_external_lb(
        syn_npz, np.array([10, 15, 25], dtype=np.int64), expected_track_artist_id=arts
    )
    assert stats["dropped_eval_a_rows"] >= 3
    assert 15 in stats["dropped_eval_a_row_ids"]
    assert 5 not in stats["dropped_eval_a_row_ids"]  # mega-user MUST NOT hijack user 15!
    assert len(new_a_ptr) - 1 == 40 - stats["dropped_eval_a_rows"]

    # 2) Real read-only probe on `data/bench_p6/external_lb_100k.npz` (zero assertion crashes!)
    data_dir = resolve_data_dir(None)
    p6_dir = data_dir / "bench_p6"
    ext_100k = p6_dir / "external_lb_100k.npz"
    if ext_100k.exists() and (p6_dir / "fast_pack_p6f.npz").exists():
        pack = load_fast_pack(p6_dir / "fast_pack_p6f.npz")
        can_arts = pw3._canonicalize_p6_track_artist_ids(p6_dir, pack.track_artist_id)
        held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
        _, ev_can, _ = sample_stratified_1k_users(
            ext_100k, held_r6, seed=2026, track_artist_id_override=can_arts
        )
        _, ev_raw, _ = sample_stratified_1k_users(ext_100k, held_r6, seed=2026)

        for label, ev_ids in (("canonical", ev_can), ("raw", ev_raw)):
            out_a_ptr, out_a_idx, out_a_cnt, st = pw3._extract_clean_p6_artist_csr_from_external_lb(
                ext_100k, ev_ids, expected_track_artist_id=np.asarray(pack.track_artist_id, dtype=np.int32)
            )
            assert st["eval_users_requested"] == 1000, label
            assert st["dropped_eval_a_rows"] >= 1000, label
            assert st["kept_a_users"] == st["total_a_users"] - st["dropped_eval_a_rows"], label
            assert len(out_a_ptr) - 1 == st["kept_a_users"]
            assert len(out_a_idx) == len(out_a_cnt) == st["kept_a_interactions"]


def test_b610_finding3_canonical_artist_id_override_parity(tmp_path: Path) -> None:
    """`build_wave3_blocklist` uses `canonicalize_entity_artist_ids` matching `bench_1k_p6.py` + loads `library.db`."""
    from eigenrhythm.bench.bench_1k_p6 import load_catalog_meta_and_genres, sample_stratified_1k_users
    from eigenrhythm.bench.fast_eval import canonicalize_entity_artist_ids, load_fast_pack
    from eigenrhythm.model.phase8_wave2 import resolve_data_dir
    from scripts import prepare_wave3_pack as pw3

    data_dir = resolve_data_dir(None)
    p6_dir = data_dir / "bench_p6"
    ug_dir = data_dir / "bench_underground_1k"
    if not ((p6_dir / "external_lb_100k.npz").exists() and (ug_dir / "corpus.sqlite").exists()):
        pytest.skip("local read-only benchmark corpora unavailable")

    pack = load_fast_pack(p6_dir / "fast_pack_p6f.npz")
    cat_meta, _, _ = load_catalog_meta_and_genres(p6_dir)
    expected_arts = canonicalize_entity_artist_ids(
        np.asarray(pack.track_artist_id, dtype=np.int64),
        artist_mbids=[m.get("artist_mbid") for m in cat_meta],
        deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
    )
    got_arts = pw3._canonicalize_p6_track_artist_ids(p6_dir, pack.track_artist_id)
    assert np.array_equal(got_arts, expected_arts)

    _, expected_eval_ids, _ = sample_stratified_1k_users(
        p6_dir / "external_lb_100k.npz",
        np.asarray(pack.held_r6_indices, dtype=np.int64),
        seed=2026,
        track_artist_id_override=expected_arts,
    )
    out_bl = tmp_path / "wave3_blocklist.json"
    payload = pw3.build_wave3_blocklist(data_dir, out_bl)
    assert payload["p6_eval_1k_orig_ids"] == sorted(int(x) for x in expected_eval_ids.tolist())
    if (data_dir / "library.db").exists():
        assert payload["library_db_included"] is True
        assert payload["counts"]["library_db_artists"] > 500
        assert set(payload["library_db_artists"]).issubset(set(payload["audio_blocked_artists"]))


def test_b610_finding12_cross_source_lastfm_dedup_library_blocklist_and_catalog_renorm(tmp_path: Path) -> None:
    """Cross-source Last.fm dedup (username + MinHash/Jaccard), `library.db` RO loader, and catalog re-norm."""
    import sqlite3
    from scripts import prepare_wave3_pack as pw3

    # 1) Cross-source Last.fm user deduplication across MLHD+ > LFM-1b > LastFM-360k
    # User A (20 artists 0..19) appears in MLHD+ and re-appears in LFM-1b with 17/20 overlap (J=17/22=0.77)
    # User B appears in MLHD+ as username "alice" and in LastFM-360k as "ALICE" (only 4 artists, caught by username!)
    # User C is genuinely distinct across all sources (artists 100..119)
    mlhd_a = pw3._csr_from_rows(
        [
            (np.arange(0, 20, dtype=np.int32), np.ones(20, dtype=np.int32)),
            (np.arange(50, 54, dtype=np.int32), np.ones(4, dtype=np.int32)),
        ],
        source_id=2,
    )
    lfm1b_a = pw3._csr_from_rows(
        [
            # Duplicate of MLHD+ row 0: artists 0..16 + 20,21 (inter=17, union=22, J=0.773 >= 0.65)
            (np.array(list(range(0, 17)) + [20, 21], dtype=np.int32), np.ones(19, dtype=np.int32)),
            # Unique LFM-1b user: artists 100..119
            (np.arange(100, 120, dtype=np.int32), np.ones(20, dtype=np.int32)),
        ],
        source_id=4,
    )
    lfm360_a = pw3._csr_from_rows(
        [
            # Username duplicate of MLHD+ row 1 ("ALICE")
            (np.arange(50, 54, dtype=np.int32), np.ones(4, dtype=np.int32)),
            # Profile duplicate of LFM-1b unique user (artists 100..117 -> inter=18, union=20, J=0.90)
            (np.arange(100, 118, dtype=np.int32), np.ones(18, dtype=np.int32)),
            # Truly unique LastFM-360k user (artists 200..219)
            (np.arange(200, 220, dtype=np.int32), np.ones(20, dtype=np.int32)),
        ],
        source_id=3,
    )

    deduped, dstats = pw3._dedup_cross_source_lastfm_users(
        [
            ("mlhd_plus_complete", mlhd_a, ["u_mlhd_0", "alice"]),
            ("lfm_1b_zenodo", lfm1b_a, None),
            ("lastfm_360k_zenodo", lfm360_a, ["ALICE", "", "u_360_unique"]),
        ],
        min_artists=10,
        min_jaccard=0.65,
    )
    assert len(deduped["mlhd_plus_complete"][0]) - 1 == 2  # highest priority kept intact
    assert len(deduped["lfm_1b_zenodo"][0]) - 1 == 1       # dup of MLHD+ dropped; unique kept
    assert len(deduped["lastfm_360k_zenodo"][0]) - 1 == 1  # username dup + LFM-1b dup dropped; unique kept
    assert dstats["dropped_by_username"] == 1
    assert dstats["dropped_by_profile_jaccard"] == 2

    # 2) `_load_library_db_blocklist` strictly read-only on synthetic library.db
    lib_db = tmp_path / "library.db"
    con = sqlite3.connect(lib_db)
    try:
        con.execute("CREATE TABLE tracks (artist TEXT, album_artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT)")
        con.execute("INSERT INTO tracks VALUES ('ガレージ Band', 'Album Art', 'stale', 'Dance With Me', 'dance')")
        con.execute("CREATE TABLE candidates (artist TEXT, norm_artist TEXT, title TEXT, norm_title TEXT)")
        con.execute("INSERT INTO candidates VALUES ('Cand Artist', 'cand artist', 'Cand Song', 'cand song')")
        con.execute("CREATE TABLE quodlibet_tracks (mb_artist_id TEXT, mb_track_id TEXT)")
        con.execute("INSERT INTO quodlibet_tracks VALUES ('AMB-123', 'RMB-456')")
        con.commit()
    finally:
        con.close()
    la, lat, lamb, lrmb = pw3._load_library_db_blocklist(lib_db)
    assert "ガレージ band" in la  # dakuten preserved from raw, NOT stale DB norm!
    assert "album art" in la
    assert "cand artist" in la
    assert "ガレージ band|||dance with me" in lat  # bare `with` preserved!
    assert "amb-123" in lamb and "rmb-456" in lrmb

    # 3) `_load_catalog_index` re-normalizes stale DB norm_artist / norm_title using current `textnorm`
    bench_dir = tmp_path / "mini_bench"
    tracks = [
        {
            "track_id": 1,
            "artist": "スピッツ",
            "title": "Dance With Me",
            "norm_artist": "スヒッツ",   # stale dakuten-stripped DB norm!
            "norm_title": "dance",       # stale bare-with-stripped DB norm!
            "recording_mbid": "rmb-1",
            "artist_mbid": "amb-1",
        },
        {
            "track_id": 2,
            "artist": "Clean Act",
            "title": "Normal Song",
            "norm_artist": "clean act",
            "norm_title": "normal song",
            "recording_mbid": "rmb-2",
            "artist_mbid": "amb-2",
        },
    ]
    _make_mini_corpus_sqlite(bench_dir / "corpus.sqlite", tracks=tracks, users=["u1"])
    (bench_dir / "embeddings_v2").mkdir(parents=True, exist_ok=True)
    (bench_dir / "embeddings_v2" / "keys.json").write_text(
        json.dumps(["track:1", "track:2"]), encoding="utf-8"
    )
    cat = pw3._load_catalog_index(bench_dir)
    assert cat["n_renormalized_artists"] == 1
    assert cat["n_renormalized_titles"] == 1
    # Lookup succeeds with CURRENT `textnorm` strings (preserving dakuten & bare `with`)!
    assert "スピッツ" in cat["art_to_id"]
    assert ("スピッツ", "dance with me") in cat["at_to_idx"]
    assert cat["at_to_idx"][("スピッツ", "dance with me")] == 0
    # Artist integer ID ordering still aligns with `sorted({db_norm_artist})` for `external_lb_*.npz` compatibility!
    assert cat["A"] == 2
    assert cat["art_to_id"]["スピッツ"] == int(cat["track_artist_id"][0])
