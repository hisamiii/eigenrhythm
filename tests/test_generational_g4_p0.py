"""#1020/#1026 generational G4 P0 verification suite (CPU-only, deterministic, adversarial).

Covers:
  (a) un-straitjacketed transformer residual moves rankings (spearman < 0.90 vs muted mutant,
      while the old 0.30/0.10 cap reproduces the #1026 0.9936 residual-deleted straitjacket)
  (b) l_slow=4096 chunked in-context ridge exact parity vs naive ridge (< 1e-5)
  (c) matched-protocol 6th-view fusion (CSLS + artist_coherence beta=0.35 inside unified_v3)
  (d) streaming tar -> extract -> delete resume + G1 Jamendo exclusion + catalog-indexed assembler
  (e) shuffled-positives null control (auc ~ 0.50) + val_ndcg@20 + locked-profile exception
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eigenrhythm.audio_hstu import (  # noqa: E402
    AudioHSTUColBERT,
    AudioHSTUConfig,
    GradedEngagement,
    SlowMemoryInput,
    TrackV3Features,
    shuffled_positives_null_control,
)
from eigenrhythm.model.unified_v3 import combine_track_and_artist_coherence  # noqa: E402


def _load_module(name: str, rel_path: str):
    """Import a scripts/ module by path (registers in sys.modules for dataclass resolution)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_batch(B: int, Lf: int, Ls: int, Da: int, C: int = 20, seed: int = 0):
    g = torch.Generator().manual_seed(seed)

    def feats(lead: tuple[int, ...]) -> TrackV3Features:
        asp = torch.randn(*lead, 8, Da, generator=g)
        asp = asp / asp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        arc = torch.randn(*lead, 4, Da, generator=g)
        arc = arc / arc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dyn = torch.randn(*lead, 16, generator=g)
        dyn[..., 8] = -12.0
        return TrackV3Features(aspects=asp, arc_tokens=arc, dynamics_16=dyn)

    hist = feats((B, Lf))
    cand = feats((C,))
    tiers = torch.randint(-2, 3, (B, Lf), generator=g)
    eng = GradedEngagement(
        tier=tiers,
        delta_prev_sec=torch.rand(B, Lf, generator=g) * 600 + 10,
        session_id=torch.zeros(B, Lf, dtype=torch.long),
        play_count=torch.randint(1, 6, (B, Lf), generator=g).float(),
        completion_ratio=torch.rand(B, Lf, generator=g),
        is_skip_proxy=torch.zeros(B, Lf),
    )
    hm = torch.ones(B, Lf, dtype=torch.bool)
    sasp = torch.randn(B, Ls, 8, Da, generator=g)
    sasp = sasp / sasp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    smask = torch.ones(B, Ls, dtype=torch.bool)
    smask[:, int(Ls * 0.9):] = False
    slow = SlowMemoryInput(
        aspects=sasp,
        play_count=torch.randint(1, 6, (B, Ls), generator=g).float(),
        sticky_flag=(torch.rand(B, Ls, generator=g) > 0.5).float(),
        valid_mask=smask,
        recency=torch.rand(B, Ls, generator=g),
    )
    return hist, eng, hm, cand, slow


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.flatten().double().numpy()
    bf = b.flatten().double().numpy()
    ra = np.argsort(np.argsort(af))
    rb = np.argsort(np.argsort(bf))
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------------------
# (a) adversarial mutant: un-straitjacketed transformer residual moves rankings
# ---------------------------------------------------------------------------


def test_a_unstraightjacketed_residual_moves_rankings() -> None:
    # New P0-1 defaults must be live in the config preset.
    cfg_default = AudioHSTUConfig.tiny()
    assert cfg_default.history_anchor_res_gate_max == 1.0
    assert cfg_default.history_anchor_res_gate_init == 0.5
    assert cfg_default.aspect_gate_floor == 0.0

    Da, Lf, Ls = 32, 32, 128
    new_vs_muted: list[float] = []
    old_vs_muted: list[float] = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        m_new = AudioHSTUColBERT(
            AudioHSTUConfig.tiny(
                d_aspect=Da, history_anchor_res_gate_init=0.5, history_anchor_res_gate_max=1.0,
                max_slow_len=max(Ls, 128),
            )
        ).eval()
        torch.manual_seed(seed)
        m_muted = AudioHSTUColBERT(
            AudioHSTUConfig.tiny(
                d_aspect=Da, history_anchor_res_gate_init=0.0, history_anchor_res_gate_max=1.0,
                max_slow_len=max(Ls, 128),
            )
        ).eval()
        torch.manual_seed(seed)
        m_old = AudioHSTUColBERT(
            AudioHSTUConfig.tiny(
                d_aspect=Da, history_anchor_res_gate_init=0.10, history_anchor_res_gate_max=0.30,
                max_slow_len=max(Ls, 128),
            )
        ).eval()
        torch.manual_seed(seed)
        m_muted_old = AudioHSTUColBERT(
            AudioHSTUConfig.tiny(
                d_aspect=Da, history_anchor_res_gate_init=0.0, history_anchor_res_gate_max=0.30,
                max_slow_len=max(Ls, 128),
            )
        ).eval()
        hist, eng, hm, cand, slow = _make_batch(2, Lf, Ls, Da, seed=1)
        with torch.no_grad():
            o_new = m_new(hist, eng, hm, cand, slow_memory=slow)["logits"]
            o_muted = m_muted(hist, eng, hm, cand, slow_memory=slow)["logits"]
            o_old = m_old(hist, eng, hm, cand, slow_memory=slow)["logits"]
            o_muted_old = m_muted_old(hist, eng, hm, cand, slow_memory=slow)["logits"]
        assert bool(torch.isfinite(o_new).all())
        new_vs_muted.append(_spearman(o_new, o_muted))
        old_vs_muted.append(_spearman(o_old, o_muted_old))

    # P0-1: with the gate open (init 0.5, max 1.0) the HSTU contextual residual MOVES rankings.
    assert max(new_vs_muted) < 0.90, f"residual still muted: spearman={new_vs_muted}"
    # Adversarial control: the OLD cap (0.30/0.10) reproduces the #1026 residual-deleted
    # straitjacket (spearman ~ 0.9936), proving the mutant is sensitive to the gate, not noise.
    assert min(old_vs_muted) > 0.98, f"old cap no longer reproduces straitjacket: {old_vs_muted}"


# ---------------------------------------------------------------------------
# (b) l_slow=4096 chunked ridge exact parity vs naive ridge
# ---------------------------------------------------------------------------


def test_b_chunked_ridge_l_slow_4096_parity() -> None:
    assert AudioHSTUConfig.tiny().in_context_ridge_chunk_l == 512
    with pytest.raises(ValueError):
        AudioHSTUConfig.tiny(in_context_ridge_chunk_l=-1)

    Da = 32

    def run(chunk_l: int, Ls: int, seed: int = 0) -> dict[str, torch.Tensor]:
        torch.manual_seed(seed)
        cfg = AudioHSTUConfig.tiny(d_aspect=Da, in_context_ridge_chunk_l=chunk_l, max_slow_len=max(Ls, 128))
        model = AudioHSTUColBERT(cfg).eval()
        hist, eng, hm, cand, slow = _make_batch(2, 32, Ls, Da, seed=1)
        with torch.no_grad():
            out = model(hist, eng, hm, cand, slow_memory=slow)
        return {k: v.detach().clone() for k, v in out.items() if torch.is_tensor(v)}

    def maxdiff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
        keys = [k for k in ("logits", "q_pos", "g_u") if k in a and k in b]
        return max(float((a[k].float() - b[k].float()).abs().max()) for k in keys)

    naive4096 = run(0, 4096)
    chunk4096 = run(512, 4096)
    assert maxdiff(chunk4096, naive4096) < 1e-5, "chunked ridge @ l_slow=4096 diverges from naive"
    assert _spearman(chunk4096["logits"], naive4096["logits"]) > 0.9999

    naive64 = run(0, 64)
    chunk64 = run(16, 64)
    assert maxdiff(chunk64, naive64) < 1e-5, "chunked ridge @ l_slow=64 diverges from naive"

    # non-vacuity: disabling the in-context ridge must materially change the output, proving the
    # parity checks above exercise the real ridge branch (not a shared trivial code path).
    def run_noridge(Ls: int, seed: int = 0) -> dict[str, torch.Tensor]:
        torch.manual_seed(seed)
        cfg = AudioHSTUConfig.tiny(
            d_aspect=Da, in_context_ridge_chunk_l=0, max_slow_len=max(Ls, 128),
            in_context_ridge_enabled=False,
        )
        model = AudioHSTUColBERT(cfg).eval()
        hist, eng, hm, cand, slow = _make_batch(2, 32, Ls, Da, seed=1)
        with torch.no_grad():
            out = model(hist, eng, hm, cand, slow_memory=slow)
        return {k: v.detach().clone() for k, v in out.items() if torch.is_tensor(v)}

    assert maxdiff(run_noridge(4096), naive4096) > 1e-2, "ridge branch not exercised (vacuous parity)"


# ---------------------------------------------------------------------------
# (c) matched-protocol 6th-view fusion
# ---------------------------------------------------------------------------


def test_c_matched_protocol_sixth_view_fusion() -> None:
    ev = _load_module("eval_731_v3_hstu_p0c", "scripts/eval_731_v3_hstu.py")
    rng = np.random.default_rng(7)
    U, N = 8, 64
    arts = np.arange(N, dtype=np.int64) // 2  # 32 artists, 2 tracks each
    scores = rng.standard_normal((U, N)).astype(np.float32)
    user_seen = [np.arange(u * 3, u * 3 + 4, dtype=np.int64) % N for u in range(U)]

    # LOO artist centroid: for 2-track artists s_ar[u, i] == scores[u, other track of same artist]
    s_ar = ev.loo_artist_centroid_scores(scores, arts)
    assert s_ar.shape == (U, N)
    assert np.allclose(s_ar[:, 0], scores[:, 1], atol=1e-6)
    assert np.allclose(s_ar[:, 1], scores[:, 0], atol=1e-6)

    # zscore excl seen: unseen entries are ~standardized per user
    z = ev.zscore_excl_seen_rows(scores, user_seen)
    for u in range(U):
        seen = set(user_seen[u].tolist())
        unseen = [i for i in range(N) if i not in seen]
        assert abs(float(z[u, unseen].mean())) < 1e-5
        assert abs(float(z[u, unseen].std()) - 1.0) < 1e-4

    # matched protocol: finite, and artist coherence actually changes the ranking vs track-only
    m = ev.matched_protocol_hstu_scores(scores, user_seen, arts, beta=0.35, tau=2.0)
    assert m.shape == (U, N) and bool(np.isfinite(m).all())
    s_tr_only = ev.zscore_excl_seen_rows(scores, user_seen)
    assert not np.allclose(m, s_tr_only, atol=1e-4)

    # 6th-view fusion with w_hstu=0 must reduce EXACTLY to the 5-view artist-coherence combine
    s_tr_5v = rng.standard_normal((U, N)).astype(np.float32)
    s_ar_5v = rng.standard_normal((U, N)).astype(np.float32)
    fused0 = ev.fuse_hstu_sixth_view(s_tr_5v, s_ar_5v, scores, user_seen, arts, w_hstu=0.0, w_sum_5v=5.0)
    expect0 = combine_track_and_artist_coherence(s_tr_5v, s_ar_5v, arts, beta=0.35, tau=2.0, variance_preserve=True)
    assert np.allclose(fused0, expect0, atol=1e-5)

    # with w_hstu>0 the HSTU view enters the fused track score with weight wh/(w5+wh)
    fused = ev.fuse_hstu_sixth_view(s_tr_5v, s_ar_5v, scores, user_seen, arts, w_hstu=1.0, w_sum_5v=5.0)
    assert fused.shape == (U, N) and bool(np.isfinite(fused).all())
    z_h = ev.zscore_excl_seen_rows(scores, user_seen)
    s_tr_expect = (s_tr_5v * 5.0 + 1.0 * z_h) / 6.0
    z_h_ar = ev.zscore_excl_seen_rows(ev.loo_artist_centroid_scores(scores, arts), user_seen)
    s_ar_expect = (s_ar_5v * 5.0 + 1.0 * z_h_ar) / 6.0
    fused_expect = combine_track_and_artist_coherence(
        s_tr_expect, s_ar_expect, arts, beta=0.35, tau=2.0, variance_preserve=True
    )
    assert np.allclose(fused, fused_expect, atol=1e-5)
    with pytest.raises(ValueError):
        ev.fuse_hstu_sixth_view(s_tr_5v, s_ar_5v, scores, user_seen, arts, w_hstu=0.0, w_sum_5v=0.0)


# ---------------------------------------------------------------------------
# (d) streaming tar -> extract -> delete resume + G1 exclusion + catalog assembler
# ---------------------------------------------------------------------------


class _FakeDriveClient:
    """In-memory Drive API v3 double: list_files / download_to_file / upload_file_verified."""

    def __init__(self, files: list[dict]) -> None:
        self._files = {f["name"]: f for f in files}
        self.downloads: list[str] = []
        self.uploads: list[dict] = []

    def list_files(self, folder_id: str, *, suffix: str | None = None) -> list[dict]:
        return [f for f in self._files.values() if suffix is None or f["name"].endswith(suffix)]

    def download_to_file(self, file_id: str, dest: Path, **kwargs) -> dict:
        meta = next(f for f in self._files.values() if f["id"] == file_id)
        payload = ("tar-bytes:" + meta["name"]).encode()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        self.downloads.append(meta["name"])
        return {"id": file_id, "name": meta["name"], "size": len(payload), "md5": "x", "sha256": "y",
                "verified": True, "path": str(dest)}

    def upload_file_verified(self, local_path: Path, folder_id: str, *, remote_name=None, mime_type=None) -> dict:
        self.uploads.append({"path": str(local_path), "remote_name": remote_name})
        return {"id": f"up{len(self.uploads)}", "verified": True}



def _write_lake_manifest(path: Path, tracks: list[dict], zoov) -> Path:
    report = {} if zoov is None else {"zero_overlap_verified": zoov}
    path.write_text(json.dumps({"report": report, "tracks": tracks}), encoding="utf-8")
    return path



def _g1_tracks() -> list[dict]:
    return [
        {"stem": "t0", "tar_path": "tar_a.tar", "archive_member": "t0.flac", "source_prefix": "freepd:"},
        {"stem": "t1", "tar_path": "tar_a.tar", "archive_member": "t1.flac", "source_prefix": "jamendo_full:x"},
        {"stem": "t2", "tar_path": "tar_b.tar", "archive_member": "t2.flac", "source_prefix": "freepd:"},
        {"stem": "t3", "tar_path": "tar_b.tar", "archive_member": "t3.flac", "source_prefix": "freepd:"},
        {"stem": "t4", "tar_path": "tar_c.tar", "archive_member": "t4.flac", "source_prefix": "jamendo_full:y"},
        {"stem": "t5", "tar_path": "tar_c.tar", "archive_member": "t5.flac", "source_prefix": "freepd:"},
    ]



def test_d1_streaming_loop_extract_delete_resume_and_g1(tmp_path: Path) -> None:
    glue = _load_module("g4_streaming_glue_p0", "scripts/g4_streaming_glue.py")

    # G1 filter unit behavior: unverified jamendo dropped, audited jamendo kept
    kept, dropped = glue.apply_g1_exclusion(_g1_tracks(), audited_stems={"t4"})
    assert [t["stem"] for t in kept] == ["t0", "t2", "t3", "t4", "t5"]
    assert [t["stem"] for t in dropped] == ["t1"]

    manifest = _write_lake_manifest(tmp_path / "lake.json", _g1_tracks(), zoov=True)
    files = [
        {"id": f"id_{n}", "name": n, "size": 100, "md5Checksum": "m"}
        for n in ("tar_a.tar", "tar_b.tar", "tar_c.tar")
    ]
    client = _FakeDriveClient(files)
    work_dir = tmp_path / "work"
    store_dir = tmp_path / "store"
    glue_state = tmp_path / "glue_state.json"
    seen_slices: list[tuple[int, int, bool]] = []

    def aspect_runner(slice_manifest: Path, slot_offset: int, total_slots: int) -> dict:
        doc = json.loads(Path(slice_manifest).read_text(encoding="utf-8"))
        local_tar = Path(doc["tracks"][0]["tar_path"])
        assert local_tar.is_file(), "tar must exist during extraction"
        seen_slices.append((slot_offset, len(doc["tracks"]), local_tar.is_file()))
        (store_dir / f"asp_slice_{slot_offset}.json").write_text("{}", encoding="utf-8")
        return {"status": "ok"}

    def aut_runner(slice_manifest: Path, slot_offset: int, total_slots: int) -> dict:
        return {"status": "ok"}

    summary = glue.run_streaming_shard_loop(
        client=client,
        tar_folder_id="folders/tars",
        out_folder_id="folders/out",
        work_dir=work_dir,
        store_dir=store_dir,
        lake_manifest_path=manifest,
        glue_state_path=glue_state,
        aspect_runner=aspect_runner,
        aut_runner=aut_runner,
        audited_stems={"t4"},
        backup_every=2,
    )
    # G1 dropped t1 -> 5 kept tracks over 3 tars with contiguous global slot ranges
    assert summary["status"] == "completed"
    assert summary["g1_dropped_tracks"] == 1
    assert summary["g1_kept_tracks"] == 5
    assert summary["total_slots"] == 5
    assert summary["tars_done"] == 3
    assert [s[0] for s in seen_slices] == [0, 1, 3], f"slot offsets not contiguous: {seen_slices}"
    assert [s[1] for s in seen_slices] == [1, 2, 2]
    # tar deleted immediately after extraction
    assert list((work_dir / "tars").glob("*.tar")) == []
    assert summary["all_uploads_verified"] is True
    assert len(client.uploads) > 0

    # resume: second run skips all completed tars, downloads nothing
    client.downloads.clear()
    seen_slices.clear()
    summary2 = glue.run_streaming_shard_loop(
        client=client,
        tar_folder_id="folders/tars",
        out_folder_id="folders/out",
        work_dir=work_dir,
        store_dir=store_dir,
        lake_manifest_path=manifest,
        glue_state_path=glue_state,
        aspect_runner=aspect_runner,
        aut_runner=aut_runner,
        audited_stems={"t4"},
        backup_every=2,
    )
    assert summary2["tars_done"] == 0
    assert summary2["tars_skipped_resume"] == 3
    assert client.downloads == []
    assert seen_slices == []

    # G1 fail-closed: missing zero_overlap_verified key rejects under require; explicit False always
    missing = _write_lake_manifest(tmp_path / "lake_missing.json", _g1_tracks(), zoov=None)
    with pytest.raises(RuntimeError):
        glue.load_and_filter_lake_manifest(missing, require_zero_overlap_verified=True)
    false_m = _write_lake_manifest(tmp_path / "lake_false.json", _g1_tracks(), zoov=False)
    with pytest.raises(RuntimeError):
        glue.load_and_filter_lake_manifest(false_m, require_zero_overlap_verified=False)



def test_d2_extractor_resume_state_helpers(tmp_path: Path) -> None:
    ex = _load_module("extract_731_v3_stores_v6e1_p0", "scripts/extract_731_v3_stores_v6e1.py")

    state_p = tmp_path / "resume.npz"
    seen = np.zeros((8,), dtype=bool)
    seen[2] = True
    seen[5] = True
    ex.save_resume_state(state_p, seen, n_slots=8, slot_offset=0)
    loaded = ex.load_resume_seen_slots(state_p, 8)
    assert loaded is not None and loaded.tolist() == seen.tolist()
    assert ex.load_resume_seen_slots(tmp_path / "nope.npz", 8) is None
    with pytest.raises(RuntimeError):
        ex.load_resume_seen_slots(state_p, 4)  # geometry mismatch fails closed

    # append-mode memmaps preserve previously written rows; fresh mode zeroes
    asp_dir = tmp_path / "v3_aspects"
    asp_dir.mkdir()
    a1, r1, d1 = ex.open_aspect_store_memmaps(asp_dir, n_rows=4, n_aspects=8, d_aspect=4, n_arc=4, dynamics_dim=16, append=False)
    a1[1] = 3.5
    a1.flush()
    del a1, r1, d1
    a2, r2, d2 = ex.open_aspect_store_memmaps(asp_dir, n_rows=4, n_aspects=8, d_aspect=4, n_arc=4, dynamics_dim=16, append=True)
    assert float(a2[1, 0, 0]) == 3.5
    assert float(a2[0, 0, 0]) == 0.0
    a3, _, _ = ex.open_aspect_store_memmaps(asp_dir, n_rows=4, n_aspects=8, d_aspect=4, n_arc=4, dynamics_dim=16, append=False)
    assert float(a3[1, 0, 0]) == 0.0



def test_d3_aut_teacher_append_resume(tmp_path: Path) -> None:
    aut = _load_module("extract_aut_vocal_teachers_p0", "scripts/extract_aut_vocal_teachers.py")

    def vad_fn(wav: np.ndarray) -> float:
        return 1.0  # gate fully open

    def encoder_fn(wavs: list[np.ndarray]) -> np.ndarray:
        out = np.stack([np.full((8,), float(i + 1), dtype=np.float32) for i in range(len(wavs))])
        return out

    encoder_fn.inferred_output_dim = 8  # type: ignore[attr-defined]
    state_p = tmp_path / "aut_resume.npz"
    out_dir = tmp_path / "aut"
    wav = np.zeros((240,), dtype=np.float32)

    s1 = aut.extract_aut_vocal_teachers(
        [(0, wav), (1, wav)], n_items=4, out_dir=out_dir, vad_fn=vad_fn, encoder_fn=encoder_fn,
        teacher_dim=8, batch_size=2, resume_state_path=state_p,
    )
    assert s1["n_extracted"] == 2 and s1["append_mode"] is False
    s2 = aut.extract_aut_vocal_teachers(
        [(2, wav), (3, wav)], n_items=4, out_dir=out_dir, vad_fn=vad_fn, encoder_fn=encoder_fn,
        teacher_dim=8, batch_size=2, resume_state_path=state_p,
    )
    assert s2["n_extracted"] == 2 and s2["append_mode"] is True
    emb = np.load(out_dir / "vocal_teacher_emb.npy")
    msk = np.load(out_dir / "vocal_teacher_mask.npy")
    assert msk.all() and bool(np.isfinite(emb).all())
    assert float(np.abs(emb[0]).sum()) > 0 and float(np.abs(emb[3]).sum()) > 0

    # idempotent resume: re-running slice 1 skips already-extracted ids
    s3 = aut.extract_aut_vocal_teachers(
        [(0, wav), (1, wav)], n_items=4, out_dir=out_dir, vad_fn=vad_fn, encoder_fn=encoder_fn,
        teacher_dim=8, batch_size=2, resume_state_path=state_p,
    )
    assert s3["n_resumed_skip"] == 2 and s3["n_extracted"] == 0

    # geometry mismatch fails closed
    with pytest.raises(RuntimeError):
        aut.extract_aut_vocal_teachers(
            [(0, wav)], n_items=5, out_dir=out_dir, vad_fn=vad_fn, encoder_fn=encoder_fn,
            teacher_dim=8, batch_size=2, resume_state_path=state_p,
        )

    # fail-closed zoov on the manifest loader
    m_missing = tmp_path / "m1.json"
    m_missing.write_text(json.dumps({"report": {}, "tracks": [{"stem": "a", "tar_path": "x.tar"}]}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        aut.load_lake_manifest_for_aut(m_missing, require_zero_overlap_verified=True)
    m_ok = tmp_path / "m2.json"
    m_ok.write_text(
        json.dumps({"report": {"zero_overlap_verified": True}, "tracks": [{"stem": "a", "tar_path": "x.tar"}]}),
        encoding="utf-8",
    )
    tracks, stems = aut.load_lake_manifest_for_aut(m_ok, require_zero_overlap_verified=True)
    assert stems == ["a"]



def test_d4_catalog_indexed_store_assembler(tmp_path: Path) -> None:
    glue = _load_module("g4_streaming_glue_p0d4", "scripts/g4_streaming_glue.py")
    out_root = tmp_path / "store"
    asp_dir = out_root / "v3_aspects"
    win_dir = out_root / "v3_windows"
    asp_dir.mkdir(parents=True)
    win_dir.mkdir(parents=True)

    n_slots = 4
    asp = np.arange(n_slots * 8 * 2, dtype=np.float16).reshape(n_slots, 8, 2)
    arc = (np.arange(n_slots * 4 * 2, dtype=np.float16) + 100).reshape(n_slots, 4, 2)
    dyn = (np.arange(n_slots * 16, dtype=np.float16) + 200).reshape(n_slots, 16)
    np.save(asp_dir / "aspects.npy", asp)
    np.save(asp_dir / "arc_tokens.npy", arc)
    np.save(asp_dir / "dynamics_16.npy", dyn)
    (asp_dir / "store_meta.json").write_text(
        json.dumps({"schema_version": "eigenrhythm_v3_aspect_store_v1", "v3_init_sha256": "deadbeef", "n_slots": n_slots}),
        encoding="utf-8",
    )
    item_to_slot = np.array([2, 0, -1, 3], dtype=np.int32)  # catalog row -> global slot (-1 unmapped)
    np.save(win_dir / "item_to_slot.npy", item_to_slot)
    cat_man = tmp_path / "catalog.json"
    cat_man.write_text(json.dumps({"track_ids": ["a", "b", "c", "d"]}), encoding="utf-8")

    res = glue.assemble_catalog_indexed_store(out_root, cat_man, block_rows=2)
    assert res["index_mode"] == "legacy_catalog_mega"
    assert res["v3_init_sha256"] == "deadbeef"
    assert res["n_catalog_mapped"] == 3

    cat_asp = np.load(asp_dir / "catalog" / "aspects.npy")
    assert np.array_equal(cat_asp[0], asp[2])
    assert np.array_equal(cat_asp[1], asp[0])
    assert np.array_equal(cat_asp[2], np.zeros_like(asp[0]))  # unmapped row stays zero
    assert np.array_equal(cat_asp[3], asp[3])
    cat_arc = np.load(asp_dir / "catalog" / "arc_tokens.npy")
    assert np.array_equal(cat_arc[0], arc[2])
    cat_dyn = np.load(asp_dir / "catalog" / "dynamics_16.npy")
    assert np.array_equal(cat_dyn[3], dyn[3])

    meta = json.loads((asp_dir / "store_meta.json").read_text(encoding="utf-8"))
    assert meta["index_mode"] == "legacy_catalog_mega"
    assert meta["catalog_indexed"] is True
    assert meta["v3_init_sha256"] == "deadbeef"

    # fail-closed: missing item_to_slot / missing sha
    with pytest.raises(RuntimeError):
        glue.assemble_catalog_indexed_store(tmp_path / "empty_store", cat_man)


# ---------------------------------------------------------------------------
# (e) shuffled-positives null control + val_ndcg@20 + locked-profile exception
# ---------------------------------------------------------------------------


def test_e1_shuffled_positives_null_control_batch() -> None:
    g = torch.Generator().manual_seed(0)
    pos_mask = torch.zeros(4, 10, dtype=torch.bool)
    pos_mask[0, :2] = True
    pos_mask[1, 3] = True
    pos_mask[2, 5:8] = True
    pos_mask[3, 9] = True
    pos_w = torch.rand(4, 10, generator=g)
    null_mask, null_w = shuffled_positives_null_control(pos_mask, pos_w, seed=123)
    assert null_mask.shape == pos_mask.shape
    assert int(null_mask.sum()) == int(pos_mask.sum())  # positives preserved, only permuted
    assert null_w is not None and null_w.shape == pos_w.shape
    # deterministic under the same seed
    null_mask2, _ = shuffled_positives_null_control(pos_mask, pos_w, seed=123)
    assert torch.equal(null_mask, null_mask2)
    # with distinct per-row positive sets the shuffle actually moves positives
    assert not torch.equal(null_mask, pos_mask)



def test_e2_shuffled_positives_null_metrics_auc_near_chance() -> None:
    t731 = _load_module("train_731_v6e1_p0e", "scripts/train_731_v6e1.py")
    rng = np.random.default_rng(11)
    U, N = 32, 200
    arts = np.arange(N, dtype=np.int64)  # unique artist per track: no artist capping
    scores = rng.standard_normal((U, N)).astype(np.float32)
    pools = [np.arange(N, dtype=np.int64) for _ in range(U)]
    # real targets = each user's true top-5 by score (a perfect ranker)
    targets = [set(np.argsort(-scores[u])[:5].tolist()) for u in range(U)]

    null = t731.shuffled_positives_null_metrics(scores, pools, targets, arts=arts, seed=1233, top_k=20)
    assert 0.35 < null["null_roc_auc"] < 0.65, f"null auc not near chance: {null}"
    # chance-level ndcg@20 for 5 random positives in a 200-item pool is ~0.06 (5/200 in top-20);
    # the control must sit at that chance level, far below the real-target ndcg computed below.
    assert null["null_ndcg@20"] < 0.10, f"null ndcg above chance level: {null}"

    # contrast: the SAME ranking code path on real targets must be near-perfect
    from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
    from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, fast_roc_auc

    real_ndcg, real_auc = [], []
    for u in range(U):
        top = fast_rank_subset_artist_capped(scores[u], pools[u], arts, top_k=20, max_per_artist=None)
        real_ndcg.append(float(extended_rank_metrics(top, targets[u])["ndcg@20"]))
        pos_m = np.isin(pools[u], np.fromiter(targets[u], dtype=np.int64, count=5))
        real_auc.append(float(fast_roc_auc(scores[u][pools[u]], pos_m)))
    assert float(np.mean(real_auc)) > 0.95
    assert float(np.mean(real_ndcg)) > 0.90
    assert float(np.mean(real_ndcg)) > 5.0 * null["null_ndcg@20"]

    # val_ndcg@20 helper: perfect ranking -> 1.0, reversed -> ~0
    logits = scores[0][None, :]
    pos_mask = np.zeros((1, N), dtype=bool)
    pos_mask[0, np.argsort(-scores[0])[:5]] = True
    assert t731._ndcg_at_k_from_logits(logits, pos_mask, None, k=20) > 0.99
    assert t731._ndcg_at_k_from_logits(-logits, pos_mask, None, k=20) < 0.05



def test_e3_locked_profile_pop_prior_exception_and_cli_defaults() -> None:
    t731 = _load_module("train_731_v6e1_p0e3", "scripts/train_731_v6e1.py")
    kw = dict(
        mode="stage1_encoder", corrected_logq=True, pop_prior_alpha=0.50, save_every=100,
        top4_aspect_prior_logit=1.0, batch_hubness_alpha=0.1, online_ug1k_min_ndcg=0.05,
        halt_on_collapse=True,
    )
    t731.validate_v6e1_locked_profile(t731.Train731Config(**kw))

    kw0 = dict(kw)
    kw0["pop_prior_alpha"] = 0.0
    with pytest.raises(ValueError):
        t731.validate_v6e1_locked_profile(t731.Train731Config(**kw0))  # silent zero forbidden
    t731.validate_v6e1_locked_profile(t731.Train731Config(**kw0), allow_pop_prior_zero=True)  # recorded exception
    kw3 = dict(kw)
    kw3["pop_prior_alpha"] = 0.3
    with pytest.raises(ValueError):
        t731.validate_v6e1_locked_profile(t731.Train731Config(**kw3), allow_pop_prior_zero=True)
    kws = dict(kw)
    kws["save_every"] = 0
    with pytest.raises(ValueError):
        t731.validate_v6e1_locked_profile(t731.Train731Config(**kws))

    # CLI defaults: #1026 P0 aux weights zeroed, aspect_gate_floor 0.0, new knobs exposed
    args = t731.parse_args([])
    assert float(args.proto_balance_weight) == 0.0
    assert float(args.xuser_unif_weight) == 0.0
    assert float(args.q_vicreg_weight) == 0.0
    assert float(args.gate_entropy_weight) == 0.0
    assert float(args.aspect_gate_floor) == 0.0
    assert args.allow_pop_prior_zero is False
    assert args.history_anchor_res_gate_max is None
    assert args.history_anchor_res_gate_init is None
    assert args.in_context_ridge_chunk_l is None
    args2 = t731.parse_args([
        "--l-slow", "4096", "--pop-prior-alpha", "0.0", "--allow-pop-prior-zero",
        "--history-anchor-res-gate-max", "1.0", "--history-anchor-res-gate-init", "0.5",
        "--in-context-ridge-chunk-l", "512", "--dropout", "0.1", "--weight-decay", "0.01",
        "--lr-hstu", "5e-5",
    ])
    assert int(args2.l_slow) == 4096
    assert float(args2.pop_prior_alpha) == 0.0 and args2.allow_pop_prior_zero is True
    assert float(args2.history_anchor_res_gate_max) == 1.0
    assert float(args2.history_anchor_res_gate_init) == 0.5
    assert int(args2.in_context_ridge_chunk_l) == 512
    assert float(args2.dropout) == 0.1
    assert float(args2.weight_decay) == 0.01
    assert float(args2.lr_hstu) == 5e-5
