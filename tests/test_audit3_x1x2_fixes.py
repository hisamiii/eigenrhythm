"""End-to-end & adversarial mutant tests for Audit-3 P0 blockers (P0-X1 and P0-X2).

Covers:
  - P0-X1: Unified window-store schema (`memmap_fp16`, `on_the_fly`, `sharded_u8`) between
    `extract_731_v3_stores_v6e1.py` and `train_731_v6e1.py` (`RawAudioWindowStore` +
    `open_raw_audio_window_store`), O(1) indexed tar seek/read with cached handles (0 sequential
    `tarfile.open` scans), `content_hash`, and full `vocal_teacher_{emb,mask,weight}.npy` contract
    (continuous `p_vocal` + NaN sanitization + absent->`None`).
  - P0-X2: Stage-2 700k full-lake sampling (`AudioCatalogSampler(..., use_slot_ids=True)` +
    `fetch_windows(..., by_slot=True)`) covers 100% of lake tracks (4/4 on a 2-catalog + 2-lake-only
    lake), while Stage-3 (`joint_cotrain`, `by_slot=False`) accurately maps catalog IDs `[0, 1]`
    through non-identity `item_to_slot.npy`.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tarfile
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_700k_lake_manifest as lake  # noqa: E402
import extract_731_v3_stores_v6e1 as ex731  # noqa: E402
import train_731_v6e1 as t731  # noqa: E402
from eigenrhythm.audio_hstu import (  # noqa: E402
    AudioHSTUColBERT,
    AudioHSTUConfig,
    AudioHSTULoss,
    AudioHSTULossConfig,
)
from eigenrhythm.encoder_v3 import EncoderV3ChunkAggNet, EncoderV3Config  # noqa: E402
from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist  # noqa: E402


def _make_tone_wav_bytes(freq_hz: float, *, amp: float = 0.25, dur_s: float = 1.5, sr: int = 24000) -> bytes:
    t = np.arange(int(round(dur_s * sr)), dtype=np.float32) / float(sr)
    left = amp * np.sin(2.0 * np.pi * freq_hz * t)
    right = amp * np.cos(2.0 * np.pi * (freq_hz * 1.03) * t)
    stereo = np.stack([left, right], axis=1).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _build_4track_lake_and_catalog(tmp_path: Path) -> dict[str, Any]:
    """Create 2 local tars with 4 clean lake tracks (2 catalog + 2 lake-only) + 1 blocked track."""
    tar_root = tmp_path / "lake_tars"
    specs = [
        # (prefix, tar_name, stem, artist, title, freq_hz)
        ("wave0_previews", "shard_0.tar", "lake_only_a", "Lake Artist A", "Song A", 220.0),
        ("wave0_previews", "shard_0.tar", "cat_track_1", "Cat Artist 1", "Song C1", 440.0),
        ("raw_audio_731", "shard_1.tar", "lake_only_b", "Lake Artist B", "Song B", 660.0),
        ("raw_audio_731", "shard_1.tar", "cat_track_0", "Cat Artist 0", "Song C0", 880.0),
        ("raw_audio_731", "shard_1.tar", "blocked_leak", "Sealed Test Band", "Leak Song", 990.0),
    ]
    by_tar: dict[tuple[str, str], list[tuple[str, str, str, float]]] = {}
    for prefix, tname, stem, artist, title, freq in specs:
        by_tar.setdefault((prefix, tname), []).append((stem, artist, title, freq))

    tar_paths: list[tuple[str, Path]] = []
    for (prefix, tname), items in by_tar.items():
        tdir = tar_root / prefix
        tdir.mkdir(parents=True, exist_ok=True)
        tp = tdir / tname
        sidecar_tracks = []
        with tarfile.open(tp, "w") as tf:
            for stem, artist, title, freq in items:
                raw = _make_tone_wav_bytes(freq)
                ti = tarfile.TarInfo(f"{stem}.wav")
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
                sidecar_tracks.append(
                    {"arcname": f"{stem}.wav", "artist": artist, "title": title, "duration_s": 1.5}
                )
        Path(f"{tp}.json").write_text(
            json.dumps({"tar_bytes": tp.stat().st_size, "tracks": sidecar_tracks}),
            encoding="utf-8",
        )
        tar_paths.append((prefix, tp))

    # Build lake manifest via build_700k_lake_manifest with zero-leakage blocklist
    scanned: list[dict[str, Any]] = []
    for prefix, tp in tar_paths:
        rows = lake.scan_local_tar_members(tp, source_prefix=prefix)
        rel = str(tp.relative_to(tar_root))
        for r in rows:
            r["tar_path"] = rel
        scanned.extend(rows)

    bl = ZeroLeakageBlocklist()
    bl.add_blocked_track_meta({"artist": "Sealed Test Band", "title": "Leak Song"})
    kept, rep = lake.join_lake_entries(scanned, blocklist=bl, fail_on_empty=True)
    assert rep["zero_overlap_verified"] is True
    assert len(kept) == 4
    assert "blocked_leak" not in {r["stem"] for r in kept}

    lake_man = tmp_path / "lake_manifest.json"
    lake_man.write_text(json.dumps({"report": rep, "tracks": kept}, indent=2), encoding="utf-8")

    # Non-identity catalog ordering: catalog ID 0 -> cat_track_0, catalog ID 1 -> cat_track_1
    cat_man = tmp_path / "catalog_manifest.json"
    cat_man.write_text(json.dumps({"track_ids": ["cat_track_0", "cat_track_1"]}), encoding="utf-8")

    stem_to_slot = {r["stem"]: idx for idx, r in enumerate(kept)}
    return {
        "tar_root": tar_root,
        "tar_paths": [tp for _, tp in tar_paths],
        "lake_man": lake_man,
        "cat_man": cat_man,
        "stem_to_slot": stem_to_slot,
        "cat0_slot": stem_to_slot["cat_track_0"],
        "cat1_slot": stem_to_slot["cat_track_1"],
    }


def _make_verified_mega_shard(out_dir: Path, *, n_users: int = 12, n_items: int = 2, seq_len: int = 16) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    total = n_users * seq_len
    user_ptr = np.arange(0, total + 1, seq_len, dtype=np.int64)
    # Put one catalog item in the first half (history) and the other in the second half (unseen future positive)
    item_idx = np.zeros(total, dtype=np.int32)
    half = seq_len // 2
    for u in range(n_users):
        s0 = u * seq_len
        hist_item = u % n_items
        fut_item = (u + 1) % n_items
        item_idx[s0 : s0 + half] = hist_item
        item_idx[s0 + half : s0 + seq_len] = fut_item
    artist_id = item_idx.copy()
    splits = np.zeros(n_users, dtype=np.int8)
    splits[-2:] = 1
    delta = rng.integers(30, 600, size=total).astype(np.float32)
    sb = np.zeros(total, dtype=np.int8)
    sb[user_ptr[:-1]] = 1
    comp = rng.uniform(0.7, 1.0, size=total).astype(np.float32)
    tier = np.full(total, 3, dtype=np.int8)

    np.save(out_dir / "user_ptr.npy", user_ptr)
    np.save(out_dir / "user_split.npy", splits)
    np.save(out_dir / "item_idx.npy", item_idx)
    np.save(out_dir / "artist_id.npy", artist_id)
    np.save(out_dir / "delta_prev_sec.npy", delta)
    np.save(out_dir / "session_boundary.npy", sb)
    np.save(out_dir / "completion.npy", comp)
    np.save(out_dir / "tier.npy", tier)
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "repack_version": 2,
                "checks": {"final_test_touched": False},
                "zero_overlap_verified": True,
                "causal_signals_verified": True,
                "min_seq_len_verified": seq_len,
                "n_users": n_users,
                "n_events": total,
                "n_items": n_items,
            }
        ),
        encoding="utf-8",
    )
    return out_dir


# ---------------------------------------------------------------------------
# End-to-End Cross-Worktree Tests: build_700k_lake -> extract_731 -> train_731
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage_mode", ["on_the_fly", "sharded_u8", "memmap_fp16"])
def test_x1x2_end_to_end_lake_extract_store_vocal_and_train_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    storage_mode: str,
) -> None:
    fx = _build_4track_lake_and_catalog(tmp_path)
    out_dir = tmp_path / f"extract_{storage_mode}"

    rc = ex731.main(
        [
            "--lake-manifest",
            str(fx["lake_man"]),
            "--catalog-manifest",
            str(fx["cat_man"]),
            "--local-tar-root",
            str(fx["tar_root"]),
            "--tar-source",
            "local",
            "--window-storage-mode",
            storage_mode,
            "--shard-tracks",
            "2",
            "--max-windows",
            "2",
            "--preset",
            "tiny",
            "--batch-size",
            "2",
            "--decode-workers",
            "2",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    win_dir = out_dir / "v3_windows"
    meta = json.loads((win_dir / "window_store_meta.json").read_text(encoding="utf-8"))
    assert meta["storage_mode"] == storage_mode
    assert meta["window_storage_mode"] == storage_mode
    assert meta["n_slots"] == 4
    assert meta["max_windows"] == 2
    assert isinstance(meta["content_hash"], str) and len(meta["content_hash"]) == 64

    if storage_mode == "on_the_fly":
        idx_doc = json.loads((win_dir / "window_index.json").read_text(encoding="utf-8"))
        assert len(idx_doc["entries"]) == 4
        for ent in idx_doc["entries"]:
            assert int(ent["member_offset"]) >= 0
            assert int(ent["member_size"]) > 0
        offs = np.load(win_dir / "member_offsets.npy")
        szs = np.load(win_dir / "member_sizes.npy")
        assert offs.shape == (4,) and (offs >= 0).all()
        assert szs.shape == (4,) and (szs > 0).all()

        # Prove O(1) indexed tar seek/read: forbid tarfile.open completely during reader fetch!
        def _forbid_tar_open(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("FORBIDDEN: O(N) sequential tarfile.open called during OnTheFlyTarWindowStore fetch!")

        monkeypatch.setattr(tarfile, "open", _forbid_tar_open)

    # P0-X1: Open via BOTH RawAudioWindowStore AND open_raw_audio_window_store with 0 FileNotFoundError
    enc_cfg = EncoderV3Config.tiny()
    store = t731.RawAudioWindowStore(win_dir, vocal_dim=enc_cfg.teacher_vocal_lyric_dim)
    store_fac = t731.open_raw_audio_window_store(win_dir, vocal_dim=enc_cfg.teacher_vocal_lyric_dim)
    try:
        for st in (store, store_fac):
            assert isinstance(st, t731.RawAudioWindowStore)
            assert st.storage_mode == storage_mode
            assert st.n_slots == 4
            assert st.n_items == 4
            assert st.item_to_slot is not None and st.item_to_slot.shape == (2,)
            assert st.has_vocal_teachers is False
            assert st.content_hash == meta["content_hash"]

        # P0-X2: Stage-2 full-lake AudioCatalogSampler covers ALL 4/4 lake tracks (2 catalog + 2 lake-only)
        s2_sampler = t731.AudioCatalogSampler(store.n_slots, item_to_slot=None, use_slot_ids=True, seed=17)
        assert s2_sampler.valid_item_ids.tolist() == [0, 1, 2, 3]
        seen_slots: set[int] = set()
        for _ in range(12):
            u_ids, u_vm = s2_sampler.sample_unique_items(4)
            seen_slots.update(int(x) for x in u_ids.tolist())
        assert seen_slots == {0, 1, 2, 3}

        # Fetch all 4 lake slots directly via by_slot=True (bypassing catalog item_to_slot)
        wb_all_slots = store.fetch_windows(
            np.array([0, 1, 2, 3], dtype=np.int64),
            np.array([True, True, True, True], dtype=bool),
            device=torch.device("cpu"),
            by_slot=True,
        )
        assert wb_all_slots["window_feats"].shape == (4, 2, 240, 1440)
        assert wb_all_slots["window_aux"].shape == (4, 2, 1440, 4)
        assert wb_all_slots["window_mask"].shape == (4, 2)
        assert torch.isfinite(wb_all_slots["window_feats"]).all()
        # Absent vocal teachers -> strictly None
        assert wb_all_slots["vocal_teacher_emb"] is None
        assert wb_all_slots["vocal_teacher_mask"] is None
        assert wb_all_slots["vocal_teacher_weight"] is None

        if storage_mode == "on_the_fly":
            assert store._backend is not None
            # Handle cache reused cleanly across 2 tars
            assert len(store._backend._tar_handles) == 2

        # P0-X2: Stage-3 catalog mapping (by_slot=False) maps catalog IDs [0, 1] -> exact non-identity lake slots!
        wb_cat = store.fetch_windows(
            np.array([0, 1], dtype=np.int64),
            np.array([True, True], dtype=bool),
            device=torch.device("cpu"),
            by_slot=False,
        )
        cat0_slot = fx["cat0_slot"]
        cat1_slot = fx["cat1_slot"]
        assert cat0_slot != 0 or cat1_slot != 1  # non-identity mapping!
        assert torch.allclose(wb_cat["window_feats"][0], wb_all_slots["window_feats"][cat0_slot], atol=1e-4)
        assert torch.allclose(wb_cat["window_feats"][1], wb_all_slots["window_feats"][cat1_slot], atol=1e-4)
        # Lake-only track cannot be indexed as catalog ID 2 when by_slot=False
        with pytest.raises(IndexError):
            store.fetch_windows(np.array([2], dtype=np.int64), np.array([True], dtype=bool), device=torch.device("cpu"), by_slot=False)

        # Executable Stage-2 step (`run_stage1_encoder_step`) over full 4-slot lake batch (vocal absent)
        torch.manual_seed(11)
        encoder = EncoderV3ChunkAggNet(enc_cfg)
        cfg_s2 = t731.Train731Config(
            mode="stage1_encoder",
            preset="tiny",
            anchor_622b_weight=0.0,
            vocal_teacher_weight=0.5,
        )
        res_s2 = t731.run_stage1_encoder_step(
            encoder=encoder,
            unique_window_feats=wb_all_slots["window_feats"],
            unique_window_aux=wb_all_slots["window_aux"],
            unique_window_mask=wb_all_slots["window_mask"],
            unique_valid_mask=torch.ones(4, dtype=torch.bool),
            micro_bs=2,
            cfg=cfg_s2,
            vocal_teacher_emb=wb_all_slots["vocal_teacher_emb"],
            vocal_teacher_mask=wb_all_slots["vocal_teacher_mask"],
            vocal_teacher_weight=wb_all_slots["vocal_teacher_weight"],
            use_bf16=False,
        )
        assert bool(torch.isfinite(res_s2["loss_total"]).item())
        assert float(res_s2["loss_vocal_teacher"].item()) == 0.0
        assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in encoder.parameters())

        # Executable Stage-3 step (`run_v3_gradcache_step`) on catalog items [0, 1]
        encoder.zero_grad(set_to_none=True)
        hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
        hstu = AudioHSTUColBERT(hstu_cfg)
        loss_fn = AudioHSTULoss(AudioHSTULossConfig(q_vicreg_weight=0.5, gate_entropy_weight=0.2))
        moco = t731.MoCoAspectQueue(
            queue_size=4,
            n_aspects=enc_cfg.n_aspects,
            d_aspect=enc_cfg.d_aspect,
            n_arc=enc_cfg.n_arc_tokens,
            dyn_dim=enc_cfg.dynamics_dim,
        )
        mega_dir = _make_verified_mega_shard(tmp_path / f"mega_{storage_mode}", n_users=8, n_items=2, seq_len=8)
        sampler = t731.MegaTasteGraphSampler(mega_dir, batch_size=2, l_fast=4, l_slow=4, k_causal=2, n_shared_negs=2, seed=5)
        rb = sampler.sample_batch()
        pk = t731.pack_mega_batch_to_static_u(rb, u_static=4, device="cpu")
        wb_s3 = store.fetch_windows(
            pk["unique_item_ids"],
            pk["unique_valid_mask_np"],
            device=torch.device("cpu"),
            by_slot=False,
        )
        cfg_s3 = t731.Train731Config(
            mode="joint_cotrain",
            preset="tiny",
            anchor_622b_weight=0.0,
            anchor_v3_aspect_weight=0.0,
            vocal_teacher_weight=0.5,
        )
        res_s3 = t731.run_v3_gradcache_step(
            encoder=encoder,
            hstu=hstu,
            hstu_loss_fn=loss_fn,
            moco_queue=moco,
            unique_window_feats=wb_s3["window_feats"],
            unique_window_aux=wb_s3["window_aux"],
            unique_window_mask=wb_s3["window_mask"],
            unique_valid_mask=pk["unique_valid_mask"],
            hist_local_idx=pk["hist_local_idx"],
            hist_mask=pk["hist_mask"],
            eng=pk["eng"],
            slow_local_idx=pk["slow_local_idx"],
            slow_plays=pk["slow_plays"],
            slow_sticky=pk["slow_sticky"],
            slow_mask=pk["slow_mask"],
            cand_local_idx=pk["cand_local_idx"],
            pos_mask_live=pk["pos_mask_live"],
            pos_weights_live=pk["pos_weights_live"],
            oad_neg_mask_live=pk["oad_neg_mask_live"],
            skip_neg_mask_live=pk["skip_neg_mask_live"],
            self_exclude_mask_live=pk["self_exclude_mask_live"],
            unique_item_ids=pk["unique_item_ids_t"],
            hist_item_ids_raw=pk["hist_item_ids_raw"],
            slow_item_ids_raw=pk["slow_item_ids_raw"],
            pos_item_ids_raw=pk["pos_item_ids_raw"],
            micro_bs=2,
            cfg=cfg_s3,
            vocal_teacher_emb=wb_s3["vocal_teacher_emb"],
            vocal_teacher_mask=wb_s3["vocal_teacher_mask"],
            vocal_teacher_weight=wb_s3["vocal_teacher_weight"],
            use_bf16=False,
        )
        assert bool(torch.isfinite(res_s3["loss_total"]).item())
        assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in encoder.parameters())
        assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in hstu.parameters())
    finally:
        store.close()
        store_fac.close()

    # Now add vocal_teacher_{emb,mask,weight}.npy (continuous p_vocal + NaN mutant) and verify ALL 3 modes!
    rng = np.random.default_rng(77)
    v_emb = rng.standard_normal((4, enc_cfg.teacher_vocal_lyric_dim)).astype(np.float32)
    v_emb /= np.maximum(np.linalg.norm(v_emb, axis=-1, keepdims=True), 1e-6)
    v_msk = np.array([True, True, True, True], dtype=bool)
    v_wgt = np.array([0.25, 0.85, float("nan"), 0.0], dtype=np.float32)
    np.save(win_dir / "vocal_teacher_emb.npy", v_emb.astype(np.float16))
    np.save(win_dir / "vocal_teacher_mask.npy", v_msk)
    np.save(win_dir / "vocal_teacher_weight.npy", v_wgt)

    store_voc = t731.open_raw_audio_window_store(win_dir, vocal_dim=enc_cfg.teacher_vocal_lyric_dim)
    try:
        assert store_voc.has_vocal_teachers is True
        assert store_voc.content_hash == meta["content_hash"]
        wb_v = store_voc.fetch_windows(
            np.array([0, 1, 2, 3], dtype=np.int64),
            np.array([True, True, True, True], dtype=bool),
            device=torch.device("cpu"),
            by_slot=True,
        )
        assert wb_v["vocal_teacher_emb"] is not None
        assert wb_v["vocal_teacher_mask"] is not None
        assert wb_v["vocal_teacher_weight"] is not None
        assert abs(float(wb_v["vocal_teacher_weight"][0].item()) - 0.25) < 1e-6
        assert abs(float(wb_v["vocal_teacher_weight"][1].item()) - 0.85) < 1e-6
        assert float(wb_v["vocal_teacher_weight"][2].item()) == 0.0  # NaN sanitized!
        assert bool(wb_v["vocal_teacher_mask"][2].item()) is False
        assert float(wb_v["vocal_teacher_weight"][3].item()) == 0.0
        assert bool(wb_v["vocal_teacher_mask"][3].item()) is False

        # Stage-3 catalog lookup returns vocal weights for exact mapped slots
        wb_vc = store_voc.fetch_windows(
            np.array([0, 1], dtype=np.int64),
            np.array([True, True], dtype=bool),
            device=torch.device("cpu"),
            by_slot=False,
        )
        assert abs(float(wb_vc["vocal_teacher_weight"][0].item()) - float(wb_v["vocal_teacher_weight"][fx["cat0_slot"]].item())) < 1e-6
        assert abs(float(wb_vc["vocal_teacher_weight"][1].item()) - float(wb_v["vocal_teacher_weight"][fx["cat1_slot"]].item())) < 1e-6

        encoder_v = EncoderV3ChunkAggNet(enc_cfg)
        res_v = t731.run_stage1_encoder_step(
            encoder=encoder_v,
            unique_window_feats=wb_v["window_feats"],
            unique_window_aux=wb_v["window_aux"],
            unique_window_mask=wb_v["window_mask"],
            unique_valid_mask=torch.ones(4, dtype=torch.bool),
            micro_bs=2,
            cfg=t731.Train731Config(mode="stage1_encoder", preset="tiny", anchor_622b_weight=0.0, vocal_teacher_weight=0.5),
            vocal_teacher_emb=wb_v["vocal_teacher_emb"],
            vocal_teacher_mask=wb_v["vocal_teacher_mask"],
            vocal_teacher_weight=wb_v["vocal_teacher_weight"],
            use_bf16=False,
        )
        assert bool(torch.isfinite(res_v["loss_total"]).item())
        assert float(res_v["loss_vocal_teacher"].item()) > 0.0
    finally:
        store_voc.close()


# ---------------------------------------------------------------------------
# Full `run_mega_training` Integration: Stage-2 (4/4 lake) & Stage-3 (catalog)
# ---------------------------------------------------------------------------


def test_x1x2_run_mega_training_stage2_full_lake_and_stage3_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _build_4track_lake_and_catalog(tmp_path)
    out_extract = tmp_path / "extract_otf"
    rc = ex731.main(
        [
            "--lake-manifest",
            str(fx["lake_man"]),
            "--catalog-manifest",
            str(fx["cat_man"]),
            "--local-tar-root",
            str(fx["tar_root"]),
            "--tar-source",
            "local",
            "--window-storage-mode",
            "on_the_fly",
            "--max-windows",
            "2",
            "--preset",
            "tiny",
            "--batch-size",
            "2",
            "--decode-workers",
            "2",
            "--device",
            "cpu",
            "--out-dir",
            str(out_extract),
        ]
    )
    assert rc == 0
    win_dir = out_extract / "v3_windows"
    mega_dir = _make_verified_mega_shard(tmp_path / "mega", n_users=10, n_items=2, seq_len=8)

    # Forbid O(N) sequential tarfile.open during training!
    def _forbid_tar_open(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("FORBIDDEN: O(N) tarfile.open called during training!")

    monkeypatch.setattr(tarfile, "open", _forbid_tar_open)

    # Spy on RawAudioWindowStore.fetch_windows to verify Stage-2 uses by_slot=True on all 4/4 slots
    recorded_calls: list[tuple[bool, list[int]]] = []
    orig_fetch = t731.RawAudioWindowStore.fetch_windows

    def _spy_fetch(self: Any, item_ids: np.ndarray, valid_mask: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        by_slot = bool(kwargs.get("by_slot", False))
        ids = np.asarray(item_ids, dtype=np.int64)[np.asarray(valid_mask, dtype=bool)].tolist()
        recorded_calls.append((by_slot, ids))
        return orig_fetch(self, item_ids, valid_mask, *args, **kwargs)

    monkeypatch.setattr(t731.RawAudioWindowStore, "fetch_windows", _spy_fetch)

    # 1. Stage-2 full-lake encoder pretraining: must cover ALL 4/4 lake slots (including 2 lake-only!)
    cfg_s2 = t731.Train731Config(
        mode="stage1_encoder",
        preset="tiny",
        batch_size=2,
        l_fast=4,
        l_slow=4,
        k_causal=2,
        u_static=4,
        micro_bs=2,
        steps=2,
        anchor_622b_weight=0.0,
        audio_catalog_mix_prob=1.0,
        log_every=1,
        save_every=2,
        seed=42,
    )
    sum_s2 = t731.run_mega_training(
        cfg_s2,
        mega_shard_dir=mega_dir,
        out_dir=tmp_path / "run_s2",
        audio_shard_dir=win_dir,
        device_spec="cpu",
    )
    assert sum_s2["status"] == "completed"
    assert len(recorded_calls) == 2
    assert all(bs is True for bs, _ in recorded_calls)
    s2_seen = {i for _, ids in recorded_calls for i in ids}
    assert s2_seen == {0, 1, 2, 3}, f"Stage-2 truncated lake slots: saw {s2_seen} instead of {{0, 1, 2, 3}}"

    # 2. Stage-3 joint_cotrain: must use by_slot=False with catalog IDs [0, 1] mapped via item_to_slot
    recorded_calls.clear()
    cfg_s3 = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        batch_size=2,
        l_fast=4,
        l_slow=4,
        k_causal=2,
        u_static=4,
        micro_bs=2,
        queue_size=4,
        steps=2,
        anchor_622b_weight=0.0,
        anchor_v3_aspect_weight=0.0,
        log_every=1,
        save_every=2,
        seed=42,
    )
    sum_s3 = t731.run_mega_training(
        cfg_s3,
        mega_shard_dir=mega_dir,
        out_dir=tmp_path / "run_s3",
        audio_shard_dir=win_dir,
        device_spec="cpu",
    )
    assert sum_s3["status"] == "completed"
    assert len(recorded_calls) == 2
    assert all(bs is False for bs, _ in recorded_calls)
    s3_seen = {i for _, ids in recorded_calls for i in ids}
    assert s3_seen.issubset({0, 1}) and len(s3_seen) > 0


# ---------------------------------------------------------------------------
# Adversarial Mutants: Tamper, Missing Offsets, Truncated Tar, LRU Cap, Killer #10
# ---------------------------------------------------------------------------


def test_x1x2_adversarial_mutants_fail_closed(tmp_path: Path) -> None:
    fx = _build_4track_lake_and_catalog(tmp_path)
    out_otf = tmp_path / "extract_otf"
    assert (
        ex731.main(
            [
                "--lake-manifest",
                str(fx["lake_man"]),
                "--catalog-manifest",
                str(fx["cat_man"]),
                "--local-tar-root",
                str(fx["tar_root"]),
                "--tar-source",
                "local",
                "--window-storage-mode",
                "on_the_fly",
                "--max-windows",
                "2",
                "--preset",
                "tiny",
                "--batch-size",
                "2",
                "--decode-workers",
                "2",
                "--device",
                "cpu",
                "--out-dir",
                str(out_otf),
            ]
        )
        == 0
    )
    win_dir = out_otf / "v3_windows"

    # Mutant 1: LRU open handle cap (max_open_tars=1 across 2 tars) + clean close()
    otf_lru = ex731.OnTheFlyTarWindowStore(win_dir, max_open_tars=1)
    wb = otf_lru.fetch_windows(
        np.array([0, 2], dtype=np.int64),
        np.array([True, True], dtype=bool),
        device=torch.device("cpu"),
        by_slot=True,
    )
    assert torch.isfinite(wb["window_feats"]).all()
    assert len(otf_lru._tar_handles) == 1
    otf_lru.close()
    assert len(otf_lru._tar_handles) == 0

    # Mutant 2: Out-of-bounds by_slot=True fails closed
    store_ok = t731.RawAudioWindowStore(win_dir)
    try:
        with pytest.raises(IndexError, match="slot_idx out of bounds"):
            store_ok.fetch_windows(np.array([4], dtype=np.int64), np.array([True], dtype=bool), device=torch.device("cpu"), by_slot=True)
        with pytest.raises(IndexError, match="slot_idx out of bounds"):
            store_ok.fetch_windows(np.array([-1], dtype=np.int64), np.array([True], dtype=bool), device=torch.device("cpu"), by_slot=True)
    finally:
        store_ok.close()

    # Mutant 3: Tampering member_offsets.npy fails closed via content_hash verification
    orig_offs = np.load(win_dir / "member_offsets.npy").copy()
    bad_offs = orig_offs.copy()
    bad_offs[0] = bad_offs[0] + 512
    np.save(win_dir / "member_offsets.npy", bad_offs)
    with pytest.raises(ValueError, match="content_hash mismatch"):
        t731.RawAudioWindowStore(win_dir)
    np.save(win_dir / "member_offsets.npy", orig_offs)

    # Mutant 4: Missing/negative member_offset (-1) with cleared meta hash fails closed (no O(N) fallback!)
    meta_p = win_dir / "window_store_meta.json"
    orig_meta_txt = meta_p.read_text(encoding="utf-8")
    meta_no_hash = json.loads(orig_meta_txt)
    meta_no_hash["content_hash"] = ""
    meta_p.write_text(json.dumps(meta_no_hash), encoding="utf-8")
    neg_offs = orig_offs.copy()
    neg_offs[0] = -1
    np.save(win_dir / "member_offsets.npy", neg_offs)
    st_neg = t731.RawAudioWindowStore(win_dir)
    try:
        with pytest.raises(RuntimeError, match="missing valid O\\(1\\) tar byte offset"):
            st_neg.fetch_windows(np.array([0], dtype=np.int64), np.array([True], dtype=bool), device=torch.device("cpu"), by_slot=True)
    finally:
        st_neg.close()

    # Mutant 5: Truncated read (member_size larger than remaining tar bytes) fails closed
    huge_szs = np.load(win_dir / "member_sizes.npy").copy()
    orig_szs = huge_szs.copy()
    huge_szs[0] = 10_000_000
    np.save(win_dir / "member_offsets.npy", orig_offs)
    np.save(win_dir / "member_sizes.npy", huge_szs)
    st_trunc = t731.RawAudioWindowStore(win_dir)
    try:
        with pytest.raises(RuntimeError, match="truncated O\\(1\\) tar read"):
            st_trunc.fetch_windows(np.array([0], dtype=np.int64), np.array([True], dtype=bool), device=torch.device("cpu"), by_slot=True)
    finally:
        st_trunc.close()
    np.save(win_dir / "member_sizes.npy", orig_szs)

    # Mutant 6: Duplicate non-negative slots in item_to_slot.npy fails closed (Killer #10) on on_the_fly
    orig_i2s = np.load(win_dir / "item_to_slot.npy").copy()
    np.save(win_dir / "item_to_slot.npy", np.array([1, 1], dtype=np.int32))
    with pytest.raises(ValueError, match="duplicate non-negative slot"):
        t731.RawAudioWindowStore(win_dir)
    np.save(win_dir / "item_to_slot.npy", orig_i2s)
    meta_p.write_text(orig_meta_txt, encoding="utf-8")
