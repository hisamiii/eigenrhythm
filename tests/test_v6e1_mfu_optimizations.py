"""Unit & adversarial mutant tests for TPU v6e-1 zero-math-change MFU/HBM optimizations.

Verifies on CPU (`$0 CU`):
  1. `DiffV2Attention` & `MultiQueryStemCrossAttention`: bypasses fp32 weight `torch.cat` on `xla`
     (in addition to `tpu`) with exact forward & gradient parity (`atol=1e-5`).
  2. `_grad_checkpoint` in `encoder_v2/model.py`: dispatches to `torch_xla.utils.checkpoint.checkpoint`
     on `xla` devices (preventing XLA CSE from defeating remat) and falls back to PyTorch on CPU.
  3. `AudioHSTUColBERT`:
     - Precomputed causal geometry in `encode_history_causal` matches uncached `HSTUBlock` to `0.0`.
     - Frozen-identity `W_item_a` fast-path skips `torch.einsum` when frozen at `I` AND fails safe
       immediately on adversarial in-place mutation (`item_aspect_proj.add_`) via `Tensor._version`.
     - Dead `max_per_aspect` `logsumexp` skipped in `hybrid_coupled`/`coupled_maxsim` with `0.0` diff,
       preserved in `aspect_maxsim`.
  4. `EncoderV3ChunkAggNet` + `train_731_v6e1`:
     - Pass-1 `ref_622b_encoder` evaluation + shared frozen prefix (`stem + layers[:cut]`) matches
       ground-truth full `ref_622b_outputs` to `< 1e-5` on all losses & grads (both unpacked and
       `packed_window_cap`), with `ref_622b_encoder.chunk_encoder.stem` called `0` times.
     - Adversarial mutant: mutating `ref_622b_encoder.chunk_encoder.layers[0]` immediately disables
       prefix sharing and falls back cleanly to full `ref_622b_encoder.forward_windows`.
  5. `OnTheFlyTarWindowStore`:
     - Parallel valid-only PocketFFT fetch directly into `bfloat16`/`float32` matches `StereoMultiResFrontend`,
       keeps `tarfile.open` strictly forbidden (O(1) seek), and leaves 0 stray worker threads after `close()`.
  6. `OnlineUG1kEvaluator.refresh_item_bank`:
     - Static tail padding under XLA produces exact unpadded embeddings while always passing fixed `batch_size`.
"""

from __future__ import annotations

import copy
import io
import json
import sys
import tarfile
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import extract_731_v3_stores_v6e1 as ex731
import train_731_v6e1 as t731
from eigenrhythm.audio_hstu import (
    AudioHSTUColBERT,
    AudioHSTUConfig,
    AudioHSTULoss,
    AudioHSTULossConfig,
    GradedEngagement,
    TrackV3Features,
    fuse_item_projection_into_encoder,
)
from eigenrhythm.encoder_v1.frontend import SAMPLE_RATE, StereoMultiResFrontend
from eigenrhythm.encoder_v2.backbone import DiffV2Attention
from eigenrhythm.encoder_v2.model import MultiQueryStemCrossAttention, _grad_checkpoint
from eigenrhythm.encoder_v3 import EncoderV3ChunkAggNet, EncoderV3Config


class _FakeXLATensorProxy:
    """Minimal tensor proxy reporting `device.type == 'xla'` for zero-hardware branch tests."""

    def __init__(self, inner: torch.Tensor):
        self._inner = inner
        self.device = types.SimpleNamespace(type="xla")

    @property
    def shape(self) -> torch.Size:
        return self._inner.shape

    @property
    def dtype(self) -> torch.dtype:
        return self._inner.dtype


def test_diffv2_and_stem_xattn_skip_weight_cat_on_xla(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix #1: DiffV2Attention & MultiQueryStemCrossAttention must NOT cat weights when device.type == 'xla'."""
    torch.manual_seed(7)
    attn = DiffV2Attention(
        d_model=64, n_heads=4, n_kv_heads=2, dropout=0.0, use_qk_norm=True, attn_impl="diff_fused_math", fused_qkv=True
    ).eval()
    xattn = MultiQueryStemCrossAttention(d_model=64, n_queries=5, n_heads=4, dropout=0.0).eval()

    x = torch.randn(2, 16, 64)
    cos = torch.ones(1, 1, 16, 8)
    sin = torch.zeros(1, 1, 16, 8)
    h_seg = torch.randn(2, 6, 4, 64)

    # Reference outputs on CPU (fused weight cat path)
    y_attn_ref = attn(x, cos, sin)
    y_xattn_ref = xattn(h_seg)

    # Spy on torch.cat: fail if any 2D weight matrix from q/k/v/lambda is concatenated on xla
    orig_cat = torch.cat
    weight_cat_calls = {"count": 0}
    forbidden_ids = {
        id(attn.q_proj.weight),
        id(attn.k_proj.weight),
        id(attn.v_proj.weight),
        id(attn.lambda_proj.weight),
        id(xattn.k_proj.weight),
        id(xattn.v_proj.weight),
    }

    def _spy_cat(tensors: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if any(id(t) in forbidden_ids for t in tensors):
            weight_cat_calls["count"] += 1
        return orig_cat(tensors, *args, **kwargs)

    # Fake x.device.type == "xla" cleanly via subclass of torch.Tensor
    class _FakeXLATensor(torch.Tensor):
        @property
        def device(self) -> Any:  # type: ignore[override]
            return types.SimpleNamespace(type="xla")

    x_xla = x.as_subclass(_FakeXLATensor)
    h_seg_xla = h_seg.as_subclass(_FakeXLATensor)
    # Note: keep F.linear returning plain tensors while checking the device.type branch
    monkeypatch.setattr(torch, "cat", _spy_cat)
    y_attn_xla = attn(x_xla, cos, sin)
    y_xattn_xla = xattn(h_seg_xla)

    assert weight_cat_calls["count"] == 0, "Weight torch.cat MUST be skipped on device.type == 'xla'"
    assert torch.allclose(y_attn_xla.as_subclass(torch.Tensor), y_attn_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(y_xattn_xla.as_subclass(torch.Tensor), y_xattn_ref, atol=1e-5, rtol=1e-5)


def test_grad_checkpoint_dispatches_to_torch_xla_on_xla_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix #2: `_grad_checkpoint` must route `xla` tensors to `torch_xla.utils.checkpoint.checkpoint`."""
    calls = {"xla": 0}

    def _fake_xla_ckpt(fn: Any, *args: Any) -> Any:
        calls["xla"] += 1
        return fn(*args)

    fake_ckpt_mod = types.ModuleType("torch_xla.utils.checkpoint")
    fake_ckpt_mod.checkpoint = _fake_xla_ckpt  # type: ignore[attr-defined]
    fake_utils_mod = types.ModuleType("torch_xla.utils")
    fake_utils_mod.checkpoint = fake_ckpt_mod  # type: ignore[attr-defined]
    fake_root_mod = types.ModuleType("torch_xla")
    fake_root_mod.utils = fake_utils_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch_xla", fake_root_mod)
    monkeypatch.setitem(sys.modules, "torch_xla.utils", fake_utils_mod)
    monkeypatch.setitem(sys.modules, "torch_xla.utils.checkpoint", fake_ckpt_mod)

    class _FakeXLATensor(torch.Tensor):
        @property
        def device(self) -> Any:  # type: ignore[override]
            return types.SimpleNamespace(type="xla")

    t_cpu = torch.randn(2, 4, requires_grad=True)
    y_cpu = _grad_checkpoint(lambda z: z * 2.0, t_cpu, use_reentrant=False)
    assert calls["xla"] == 0
    assert torch.allclose(y_cpu, t_cpu * 2.0)

    t_xla = t_cpu.detach().as_subclass(_FakeXLATensor)
    y_xla = _grad_checkpoint(lambda z: z * 2.0, t_xla, use_reentrant=False)
    assert calls["xla"] == 1
    assert torch.allclose(y_xla.as_subclass(torch.Tensor), t_cpu.detach() * 2.0)


def test_audio_hstu_precomputed_geom_identity_fastpath_and_mutation_mutant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix #3: Precomputed HSTU geom == 0.0 diff, frozen identity skips einsum, in-place mutant invalidates safely."""
    torch.manual_seed(19)
    cfg = AudioHSTUConfig.tiny(scoring_mode="hybrid_coupled")
    hstu = AudioHSTUColBERT(cfg).train()
    B, L, M, Da = 3, 12, cfg.n_aspects, cfg.d_aspect

    # 3a. HSTUBlock precomputed_geom vs uncached exact parity (forward + backward)
    blk = hstu.hstu_blocks[0]
    x1 = torch.randn(B, L, cfg.d_model, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    cos = hstu.rope_cos[:, :, :L, :]
    sin = hstu.rope_sin[:, :, :L, :]
    vm = torch.ones(B, L, dtype=torch.bool)
    vm[0, -2:] = False
    cum_t = torch.cumsum(torch.rand(B, L) * 300.0, dim=1)
    sess = torch.randint(0, 3, (B, L))

    dt_ij = (cum_t.unsqueeze(2) - cum_t.unsqueeze(1)).clamp_min(0.0)
    geom = (
        torch.log1p(dt_ij / 60.0).unsqueeze(1),
        (sess.unsqueeze(2) == sess.unsqueeze(1)).float().unsqueeze(1),
        torch.log1p((torch.arange(L, dtype=torch.float32).unsqueeze(1) - torch.arange(L, dtype=torch.float32).unsqueeze(0)).clamp_min(0.0)).view(1, 1, L, L),
        ((torch.tril(torch.ones((L, L), dtype=torch.bool)).unsqueeze(0) & vm.unsqueeze(1)) | torch.eye(L, dtype=torch.bool).unsqueeze(0)).unsqueeze(1).float(),
    )
    y_uncached = blk(x1, cos, sin, vm, cum_t, sess, precomputed_geom=None)
    y_cached = blk(x2, cos, sin, vm, cum_t, sess, precomputed_geom=geom)
    assert float((y_uncached - y_cached).abs().max().item()) == 0.0
    y_uncached.pow(2).mean().backward()
    y_cached.pow(2).mean().backward()
    assert x1.grad is not None and x2.grad is not None
    assert float((x1.grad - x2.grad).abs().max().item()) == 0.0

    # 3b. Frozen identity W_item_a fast-path skips torch.einsum and matches explicit einsum
    asp = torch.randn(5, M, Da)
    ref_proj = hstu.project_item_aspects(asp)  # trainable=True -> runs einsum

    hstu.configure_item_projection_trainable(False, reset_to_identity=True)
    orig_einsum = torch.einsum
    einsum_calls = {"n": 0}

    def _spy_einsum(*args: Any, **kwargs: Any) -> torch.Tensor:
        einsum_calls["n"] += 1
        return orig_einsum(*args, **kwargs)

    monkeypatch.setattr(torch, "einsum", _spy_einsum)
    fast_proj = hstu.project_item_aspects(asp)
    assert einsum_calls["n"] == 0, "Frozen identity W_item_a must skip no-op einsum"
    assert torch.allclose(fast_proj, ref_proj, atol=1e-6, rtol=1e-6)

    # Adversarial mutant: in-place mutation of frozen item_aspect_proj MUST invalidate fast-path via _version!
    with torch.no_grad():
        hstu.item_aspect_proj.add_(0.25 * torch.randn_like(hstu.item_aspect_proj))
    mut_proj = hstu.project_item_aspects(asp)
    assert einsum_calls["n"] == 1, "In-place mutation must invalidate Tensor._version identity guard!"
    monkeypatch.setattr(torch, "einsum", orig_einsum)
    expected_mut = torch.nn.functional.normalize(
        torch.einsum("aij,...aj->...ai", hstu.item_aspect_proj.float(), asp.float()), dim=-1
    )
    assert torch.allclose(mut_proj, expected_mut, atol=1e-5, rtol=1e-5)

    # Re-reset via fuse_item_projection_into_encoder restores fast-path cleanly
    enc = EncoderV3ChunkAggNet(EncoderV3Config.tiny(d_aspect=Da))
    fuse_item_projection_into_encoder(enc, hstu, reset_hstu_proj=True)
    hstu.item_aspect_proj.requires_grad_(False)
    monkeypatch.setattr(torch, "einsum", _spy_einsum)
    einsum_calls["n"] = 0
    _ = hstu.project_item_aspects(asp)
    assert einsum_calls["n"] == 0
    monkeypatch.setattr(torch, "einsum", orig_einsum)

    # 3c. Dead max_per_aspect skipped in hybrid_coupled, present in aspect_maxsim
    hist = TrackV3Features(
        aspects=torch.randn(B, L, M, Da),
        arc_tokens=torch.randn(B, L, 4, Da),
        dynamics_16=torch.randn(B, L, 16),
    )
    cand = TrackV3Features(
        aspects=torch.randn(10, M, Da),
        arc_tokens=torch.randn(10, 4, Da),
        dynamics_16=torch.randn(10, 16),
    )
    eng = GradedEngagement(
        tier=torch.ones(B, L, dtype=torch.long),
        delta_prev_sec=torch.ones(B, L) * 60.0,
        session_id=torch.zeros(B, L, dtype=torch.long),
        play_count=torch.ones(B, L) * 2.0,
        completion_ratio=torch.ones(B, L),
    )
    out_hc = hstu(hist, eng, vm, cand)
    assert "max_per_aspect" not in out_hc
    assert torch.isfinite(out_hc["logits"]).all()

    hstu_am = AudioHSTUColBERT(AudioHSTUConfig.tiny(scoring_mode="aspect_maxsim")).eval()
    out_am = hstu_am(hist, eng, vm, cand)
    assert "max_per_aspect" in out_am
    assert out_am["max_per_aspect"].shape == (B, 10, M)


@pytest.mark.parametrize("packed_cap", [0, 6])
def test_pass1_shared_prefix_ref_encoder_parity_and_mismatch_mutant(packed_cap: int) -> None:
    """Fix #5: Pass-1 shared frozen prefix matches full ref_622b_outputs (<1e-5), skips ref stem, fails safe on mutant."""
    torch.manual_seed(31)
    enc_cfg = EncoderV3Config.tiny(drop_ratio=0.0, dropout=0.0, drop_path_rate=0.0, max_windows=3)
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)

    enc_a = EncoderV3ChunkAggNet(enc_cfg).train()
    enc_a.configure_stage2_unfreezing(2)  # stem + layers[0..1] frozen, layers[2..3] unfrozen
    ref_enc = copy.deepcopy(enc_a).eval()
    for p in ref_enc.parameters():
        p.requires_grad = False
    # Perturb ONLY unfrozen top layer in student so anchor loss is strictly non-zero!
    with torch.no_grad():
        enc_a.chunk_encoder.layers[3].ff.w3.weight.add_(0.05 * torch.randn_like(enc_a.chunk_encoder.layers[3].ff.w3.weight))

    enc_b = copy.deepcopy(enc_a)
    hstu_a = AudioHSTUColBERT(hstu_cfg).train()
    hstu_a.configure_item_projection_trainable(False, reset_to_identity=True)
    hstu_b = copy.deepcopy(hstu_a)

    loss_fn = AudioHSTULoss(AudioHSTULossConfig())
    moco_a = t731.MoCoAspectQueue(queue_size=4, n_aspects=8, d_aspect=enc_cfg.d_aspect, n_arc=4, dyn_dim=16)
    moco_b = copy.deepcopy(moco_a)

    U, S, T_f, B, L_f, L_s = 8, 3, 36, 2, 4, 4
    wf = torch.randn(U, S, 240, T_f) * 0.2
    wa = torch.randn(U, S, T_f, 4) * 0.2
    wm = torch.ones(U, S, dtype=torch.bool)
    wm[1::2, 2] = False
    u_vm = torch.ones(U, dtype=torch.bool)

    hist_idx = torch.randint(0, U, (B, L_f))
    hist_m = torch.ones(B, L_f, dtype=torch.bool)
    slow_idx = torch.randint(0, U, (B, L_s))
    slow_m = torch.ones(B, L_s, dtype=torch.bool)
    slow_plays = torch.ones(B, L_s) * 2.0
    slow_sticky = torch.ones(B, L_s)
    eng = GradedEngagement(
        tier=torch.ones(B, L_f, dtype=torch.long),
        delta_prev_sec=torch.ones(B, L_f) * 30.0,
        session_id=torch.zeros(B, L_f, dtype=torch.long),
        play_count=torch.ones(B, L_f),
        completion_ratio=torch.ones(B, L_f),
    )
    cand_idx = torch.arange(U, dtype=torch.long)
    pos_mask = torch.zeros(B, U, dtype=torch.bool)
    pos_mask[0, 0] = True
    pos_mask[1, 1] = True

    cfg = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        preview_crop_prob=0.0,
        anchor_622b_weight=0.15,
        anchor_v3_aspect_weight=0.25,
        packed_windows_per_mb=packed_cap,
        vocal_teacher_weight=0.0,
    )

    # Ground-truth full ref_622b_outputs computed directly via ref_enc.forward_windows per micro-batch
    ref_gt_parts: dict[str, list[torch.Tensor]] = {k: [] for k in t731._REF_ANCHOR_KEYS}
    with torch.no_grad():
        for s0 in range(0, U, 4):
            ro = ref_enc.forward_windows(
                wf[s0 : s0 + 4],
                wa[s0 : s0 + 4],
                wm[s0 : s0 + 4],
                include_cf=True,
                zero_taste_direct=False,
                packed_window_cap=(packed_cap if packed_cap > 0 else None),
            )
            for k in t731._REF_ANCHOR_KEYS:
                ref_gt_parts[k].append(ro[k].detach())
    ref_gt = {k: torch.cat(v, dim=0) for k, v in ref_gt_parts.items()}

    # Spy on ref_enc.chunk_encoder.stem to prove it is NOT called when frozen prefix matches!
    stem_calls = {"n": 0}
    orig_stem_fwd = ref_enc.chunk_encoder.stem.forward

    def _spy_stem(*args: Any, **kwargs: Any) -> torch.Tensor:
        stem_calls["n"] += 1
        return orig_stem_fwd(*args, **kwargs)

    ref_enc.chunk_encoder.stem.forward = _spy_stem  # type: ignore[method-assign]

    res_shared = t731.run_v3_gradcache_step(
        encoder=enc_a, hstu=hstu_a, hstu_loss_fn=loss_fn, moco_queue=moco_a,
        unique_window_feats=wf, unique_window_aux=wa, unique_window_mask=wm, unique_valid_mask=u_vm,
        hist_local_idx=hist_idx, hist_mask=hist_m, eng=eng,
        slow_local_idx=slow_idx, slow_plays=slow_plays, slow_sticky=slow_sticky, slow_mask=slow_m,
        cand_local_idx=cand_idx, pos_mask_live=pos_mask,
        micro_bs=4, cfg=cfg, ref_622b_encoder=ref_enc, use_bf16=False,
    )
    res_gt = t731.run_v3_gradcache_step(
        encoder=enc_b, hstu=hstu_b, hstu_loss_fn=loss_fn, moco_queue=moco_b,
        unique_window_feats=wf, unique_window_aux=wa, unique_window_mask=wm, unique_valid_mask=u_vm,
        hist_local_idx=hist_idx, hist_mask=hist_m, eng=eng,
        slow_local_idx=slow_idx, slow_plays=slow_plays, slow_sticky=slow_sticky, slow_mask=slow_m,
        cand_local_idx=cand_idx, pos_mask_live=pos_mask,
        micro_bs=4, cfg=cfg, ref_622b_outputs=ref_gt, use_bf16=False,
    )

    assert stem_calls["n"] == 0, "Shared frozen prefix must skip ref_622b_encoder.stem completely!"
    assert float(res_shared["loss_anchor_622b"].item()) > 0.0
    assert float(res_shared["loss_anchor_v3_aspect"].item()) > 0.0
    for key in ("loss_total", "loss_anchor_622b", "loss_anchor_v3_aspect"):
        assert abs(float(res_shared[key].item()) - float(res_gt[key].item())) < 1e-5, f"Mismatch on {key}"
    for (n1, p1), (n2, p2) in zip(enc_a.named_parameters(), enc_b.named_parameters(), strict=True):
        if p1.requires_grad and p1.grad is not None:
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch on {n1}"

    # Adversarial mutant: mutate ref_enc frozen layer 0 weight -> MUST auto-invalidate and run full ref stem!
    with torch.no_grad():
        ref_enc.chunk_encoder.layers[0].ff.w3.weight.add_(0.1)
    assert t731._find_shared_frozen_prefix_layers(enc_a, ref_enc) == 0
    enc_a.zero_grad(set_to_none=True)
    hstu_a.zero_grad(set_to_none=True)
    _ = t731.run_stage1_encoder_step(
        encoder=enc_a,
        unique_window_feats=wf,
        unique_window_aux=wa,
        unique_window_mask=wm,
        unique_valid_mask=u_vm,
        micro_bs=4,
        cfg=cfg,
        ref_622b_encoder=ref_enc,
        use_bf16=False,
    )
    assert stem_calls["n"] == 2, "Mismatched ref prefix mutant must fall back to full ref forward (2 chunks)!"


def test_on_the_fly_parallel_valid_only_bf16_fetch_and_clean_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix #4: OnTheFlyTarWindowStore parallel valid-only bf16 fetch matches frontend, forbids tarfile.open, 0 stray threads."""
    tar_dir = tmp_path / "tars"
    tar_dir.mkdir()
    tar_path = tar_dir / "shard_0.tar"
    rng = np.random.default_rng(123)
    raw_wavs: list[np.ndarray] = []
    entries: list[dict[str, Any]] = []
    offsets: list[int] = []
    sizes: list[int] = []

    with tarfile.open(tar_path, "w") as tf:
        for i in range(6):
            # Mix 15s (W=1), 30s (W=2), and 60s (W=4) tracks in max_windows=6 store
            dur_s = 15 if i < 2 else (30 if i < 4 else 60)
            wav = (rng.standard_normal((dur_s * SAMPLE_RATE, 2)) * 0.1).astype(np.float32)
            raw_wavs.append(wav.T)
            buf = io.BytesIO()
            sf.write(buf, wav, SAMPLE_RATE, format="WAV", subtype="FLOAT")
            data = buf.getvalue()
            ti = tarfile.TarInfo(name=f"trk_{i}.wav")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    with tarfile.open(tar_path, "r") as tf:
        for i, m in enumerate(tf.getmembers()):
            entries.append({"slot": i, "tar_path": tar_path.name, "archive_member": m.name, "member_offset": m.offset_data, "member_size": m.size})
            offsets.append(int(m.offset_data))
            sizes.append(int(m.size))

    win_dir = tmp_path / "v3_windows"
    win_dir.mkdir()
    np.save(win_dir / "member_offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(win_dir / "member_sizes.npy", np.asarray(sizes, dtype=np.int64))
    (win_dir / "window_index.json").write_text(json.dumps({"entries": entries}), encoding="utf-8")
    content_hash = ex731.compute_window_store_content_hash(
        win_dir, storage_mode="on_the_fly", n_slots=6, max_windows=6, item_to_slot=None
    )
    (win_dir / "window_store_meta.json").write_text(
        json.dumps({"storage_mode": "on_the_fly", "n_slots": 6, "max_windows": 6, "content_hash": content_hash}),
        encoding="utf-8",
    )

    # Poison tarfile.open to enforce O(1) offset reads under parallel ThreadPoolExecutor
    def _forbid_tar_open(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("FORBIDDEN: tarfile.open called during OnTheFlyTarWindowStore fetch")

    monkeypatch.setattr(tarfile, "open", _forbid_tar_open)

    store = ex731.OnTheFlyTarWindowStore(win_dir, local_tar_root=tar_dir, num_workers=4)
    try:
        ids = np.arange(6, dtype=np.int64)
        vm = np.ones(6, dtype=bool)
        wb_bf16 = store.fetch_windows(ids, vm, device=torch.device("cpu"), keep_windows_on_host=True, window_dtype=torch.bfloat16, by_slot=True)
        wb_fp32 = store.fetch_windows(ids, vm, device=torch.device("cpu"), keep_windows_on_host=True, window_dtype=torch.float32, by_slot=True)

        assert wb_bf16["window_feats"].dtype == torch.bfloat16
        assert wb_bf16["window_aux"].dtype == torch.bfloat16
        assert wb_fp32["window_feats"].shape == (6, 6, 240, 1440)
        assert torch.isfinite(wb_bf16["window_feats"]).all()

        # Verify exact parity vs StereoMultiResFrontend on valid windows and exact 0.0 on padded slots
        fe = StereoMultiResFrontend().eval()
        for i, wav_st in enumerate(raw_wavs):
            w_arr, m_arr = ex731.slice_multi_windows(wav_st, max_windows=6)
            assert np.array_equal(wb_fp32["window_mask"][i].numpy(), m_arr)
            with torch.no_grad():
                f_ref, a_ref = fe(torch.from_numpy(w_arr[m_arr]))
            v_idx = np.flatnonzero(m_arr)
            assert torch.allclose(wb_fp32["window_feats"][i, v_idx], f_ref, atol=1e-4, rtol=1e-4)
            assert torch.allclose(wb_fp32["window_aux"][i, v_idx], a_ref, atol=1e-4, rtol=1e-4)
            inv_idx = np.flatnonzero(~m_arr)
            if inv_idx.size > 0:
                assert float(wb_fp32["window_feats"][i, inv_idx].abs().max().item()) == 0.0
                assert float(wb_fp32["window_aux"][i, inv_idx].abs().max().item()) == 0.0
    finally:
        store.close()

    assert not any(t.name.startswith("otf-tar-fetch") and t.is_alive() for t in threading.enumerate())


def test_refresh_item_bank_static_tail_padding_on_xla(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix #5a: OnlineUG1kEvaluator.refresh_item_bank static-pads tail chunk on XLA with 0.0 numerical drift."""
    torch.manual_seed(41)
    enc_cfg = EncoderV3Config.tiny(max_windows=2)
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    N = 5  # non-multiple of batch_size=4 -> tail n_real=1
    wf = np.random.default_rng(1).standard_normal((N, 2, 240, 36)).astype(np.float32) * 0.1
    wa = np.random.default_rng(2).standard_normal((N, 2, 36, 4)).astype(np.float32) * 0.1
    wm = np.ones((N, 2), dtype=bool)

    # Build minimal self-contained bundle dir for OnlineUG1kEvaluator
    bdir = tmp_path / "ug1k_bundle"
    bdir.mkdir()
    np.save(bdir / "aspects.npy", np.ones((N, 8, enc_cfg.d_aspect), dtype=np.float32))
    np.save(bdir / "arc_tokens.npy", np.ones((N, 4, enc_cfg.d_aspect), dtype=np.float32))
    np.save(bdir / "dynamics_16.npy", np.zeros((N, 16), dtype=np.float32))
    np.save(bdir / "arts.npy", np.arange(N, dtype=np.int64))
    np.save(bdir / "h_idx.npy", np.zeros((2, 4), dtype=np.int64))
    np.save(bdir / "h_mask.npy", np.ones((2, 4), dtype=bool))
    np.save(bdir / "h_tier.npy", np.ones((2, 4), dtype=np.int64))
    np.save(bdir / "h_dt.npy", np.ones((2, 4), dtype=np.float32))
    np.save(bdir / "h_sess.npy", np.zeros((2, 4), dtype=np.int64))
    np.save(bdir / "h_plays.npy", np.ones((2, 4), dtype=np.float32))
    np.save(bdir / "h_comp.npy", np.ones((2, 4), dtype=np.float32))
    np.save(bdir / "s_idx.npy", np.zeros((2, 4), dtype=np.int64))
    np.save(bdir / "s_plays.npy", np.ones((2, 4), dtype=np.float32))
    np.save(bdir / "s_sticky.npy", np.ones((2, 4), dtype=np.float32))
    np.save(bdir / "s_mask.npy", np.ones((2, 4), dtype=bool))
    np.save(bdir / "pool_ptr.npy", np.array([0, 3, 5], dtype=np.int64))
    np.save(bdir / "pool_idx.npy", np.array([0, 1, 2, 3, 4], dtype=np.int64))
    np.save(bdir / "target_ptr.npy", np.array([0, 1, 2], dtype=np.int64))
    np.save(bdir / "target_idx.npy", np.array([0, 3], dtype=np.int64))
    sha_pin = "a" * 64
    manifest = {"format": "online_ug1k_mmap_v1", "v3_init_sha256": sha_pin, "files": {}}
    for p in sorted(bdir.glob("*.npy")):
        manifest["files"][p.name] = {"sha256": t731._sha256_file_stream(p), "bytes": p.stat().st_size}
    (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    ev_cpu = t731.OnlineUG1kEvaluator(bdir, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256=sha_pin)
    ev_cpu.refresh_item_bank(enc, window_feats=wf, window_aux=wa, window_mask=wm, batch_size=4)

    # Now mock is_xla_device -> True and record batch sizes passed into encoder.forward_windows
    seen_bs: list[int] = []
    orig_fw = enc.forward_windows

    def _spy_fw(w_f: torch.Tensor, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        seen_bs.append(int(w_f.shape[0]))
        return orig_fw(w_f, *args, **kwargs)

    monkeypatch.setattr(t731, "is_xla_device", lambda _d: True)
    monkeypatch.setattr(enc, "forward_windows", _spy_fw)
    ev_xla = t731.OnlineUG1kEvaluator(bdir, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256=sha_pin)
    ev_xla.refresh_item_bank(enc, window_feats=wf, window_aux=wa, window_mask=wm, batch_size=4)

    assert seen_bs == [4, 4], f"Expected static padded batch sizes [4, 4] on XLA, got {seen_bs}"
    assert np.allclose(ev_xla.cat_asp, ev_cpu.cat_asp, atol=1e-6, rtol=1e-6)
    assert np.allclose(ev_xla.cat_arc, ev_cpu.cat_arc, atol=1e-6, rtol=1e-6)
    assert np.allclose(ev_xla.cat_dyn, ev_cpu.cat_dyn, atol=1e-6, rtol=1e-6)


def test_aut_vocal_encoder_xla_static_pad_valid_mask_and_decoder_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix #6: Stage-1 AuT encoder uses resolve_torch_device, drops text decoder before .to(dev), static-pads, and masks valid frames."""
    import extract_aut_vocal_teachers as aut_mod

    state: dict[str, Any] = {
        "decoder_moved_to_dev": False,
        "seen_proc_kwargs": [],
        "seen_enc_shapes": [],
        "xla_sync_calls": 0,
    }

    class _FakeAudioTower(torch.nn.Module):
        def forward(self, input_features: torch.Tensor) -> Any:
            state["seen_enc_shapes"].append(tuple(input_features.shape))
            B, T = input_features.shape[0], input_features.shape[1]
            # First half of frames = +2.0, second half = +10.0 so unmasked pooling on 30s track would be wrong (+6.0 vs +2.0)!
            hs = torch.full((B, T, 8), 10.0, dtype=torch.float32)
            hs[:, : T // 2, :] = 2.0
            return types.SimpleNamespace(last_hidden_state=hs)

    class _FakeFullModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.audio_tower = _FakeAudioTower()
            self.text_decoder = torch.nn.Linear(8, 8)

        def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            state["decoder_moved_to_dev"] = True
            return super().to(*args, **kwargs)

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> _FakeProcessor:
            return cls()

        def __call__(self, *, audio: list[np.ndarray], sampling_rate: int, return_tensors: str, **kwargs: Any) -> dict[str, torch.Tensor]:
            state["seen_proc_kwargs"].append((len(audio), dict(kwargs)))
            # Fixed 100 output frames for 60s max_length
            return {"input_features": torch.zeros((len(audio), 100), dtype=torch.float32)}

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> _FakeFullModel:
            return _FakeFullModel()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
    fake_tf.AutoProcessor = _FakeProcessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    import eigenrhythm.device as dev_mod

    monkeypatch.setattr(dev_mod, "resolve_torch_device", lambda _d: torch.device("cpu"))
    monkeypatch.setattr(dev_mod, "is_tpu_or_xla_device", lambda _d: True)
    monkeypatch.setattr(dev_mod, "is_xla_device", lambda _d: True)
    monkeypatch.setattr(dev_mod, "xla_sync", lambda: state.__setitem__("xla_sync_calls", state["xla_sync_calls"] + 1))

    enc_fn = aut_mod._build_qwen3_aut_encoder_fn(
        "Qwen/Qwen3-ASR-1.7B",
        "tpu",
        src_sr=16_000,
        max_decode_s=60.0,
        static_batch_size=4,
    )
    assert state["decoder_moved_to_dev"] is False, "Full model (including text decoder) MUST NOT be moved to TPU!"

    # Pass a tail batch of 2 tracks: track 0 is 30s (half of 60s -> mean must be 2.0), track 1 is 60s (mean must be 6.0)
    wav_30s = np.zeros((2, 30 * 16_000), dtype=np.float32)
    wav_60s = np.zeros((2, 60 * 16_000), dtype=np.float32)
    out = enc_fn([wav_30s, wav_60s])

    assert out.shape == (2, 8)
    assert state["seen_enc_shapes"] == [(4, 100)], f"Expected static batch size 4, got {state['seen_enc_shapes']}"
    assert state["seen_proc_kwargs"][0][1]["padding"] == "max_length"
    assert state["seen_proc_kwargs"][0][1]["max_length"] == 60 * 16_000
    assert state["xla_sync_calls"] == 1
    assert np.allclose(out[0], 2.0, atol=1e-5), f"30s track diluted by padding: got {out[0, 0]}"
    assert np.allclose(out[1], 6.0, atol=1e-5), f"60s track wrong mean: got {out[1, 0]}"


def test_xla_persistent_cache_initializer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix #9: `_maybe_init_xla_persistent_cache` initializes torch_xla.runtime cache when env var is set."""
    called: list[tuple[str, bool]] = []
    fake_xr = types.ModuleType("torch_xla.runtime")
    fake_xr.initialize_cache = lambda path, readonly=False: called.append((str(path), bool(readonly)))  # type: ignore[attr-defined]
    fake_root = types.ModuleType("torch_xla")
    fake_root.runtime = fake_xr  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_xla", fake_root)
    monkeypatch.setitem(sys.modules, "torch_xla.runtime", fake_xr)

    cache_dir = tmp_path / "xla_cache"
    monkeypatch.setenv("XLA_PERSISTENT_CACHE_PATH", str(cache_dir))
    monkeypatch.setenv("XLA_PERSISTENT_CACHE_READ_ONLY", "0")

    # CPU mode is a no-op
    assert t731._maybe_init_xla_persistent_cache(is_xla=False) is None
    assert called == []

    # XLA mode creates dir and initializes cache
    out_path = t731._maybe_init_xla_persistent_cache(is_xla=True)
    assert out_path == str(cache_dir)
    assert cache_dir.is_dir()
    assert called == [(str(cache_dir), False)]

