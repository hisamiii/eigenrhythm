#!/usr/bin/env python3
"""Comprehensive regression & adversarial mutant suite closing ALL Eigen Gate R2 findings.

Verifies every R2-P0 (1..3), R2-P1 (1..4), and R2-P2 (1..2) closure:
  - R2-P0-1: Every inline `python -c` snippet in `launch_commands.sh`, `PRELAUNCH_RUNBOOK.md`,
    and `cat5_run_online_ug1k_bundle.sh` compiles cleanly via `compile(..., '<inline>', 'exec')`
    and Preflight `0b` executes fail-closed against matching & mismatched manifests.
  - R2-P0-2 + R2-P2-2a: `_build_qwen3_aut_encoder_fn` handles real `bfloat16` `nn.Linear` audio
    towers under `Qwen3ASRForConditionalGeneration` (`model.model.audio_tower`) + `feature_extractor`
    + `input_features_mask`, verifies `thinker.audio_tower.*` safetensors weights (fail-closed on
    missing tensors), masks padded frames on CPU/CUDA (not only TPU), and `launch_commands.sh`
    Preflight `0c` drops `--dry-run`.
  - R2-P0-3: `extract_731_v3_stores_v6e1.py --init-encoder-ckpt` loads `encoder_cfg` + `encoder_state`
    strictly (cos > 0.9999 across all 8 aspects vs SVD-seeded `v3_init`), writes `v3_init_sha256`
    into `v3_aspects/store_meta.json`, and `PreExtractedV3EmbeddingStore` fails closed on missing or
    mismatched `v3_init_sha256`.
  - R2-P1-1: `_eval_val_loss` passes `packed_window_cap` matching `cfg.packed_windows_per_mb`.
  - R2-P1-2: `launch_commands.sh` cleanly decouples `stage2` from `RUN_STAGE=all` and wires
    `USE_STAGE2_ENCODER=1` (`stage2_encoder_best.pt`) explicitly into Phase-2.
  - R2-P1-3: `scripts/cat3_build_v3_init_local.py` is tracked in git and `PRELAUNCH_RUNBOOK.md`
    post-run commands preserve `$REPO` cwd (`PYTHONPATH`) and stage a flat `--ckpt-dir`.
  - R2-P1-4: `V4SDPODRPOLoss.forward` has zero unguarded `.item()` calls and returns detached
    tensors on XLA (0 host syncs) while preserving exact Python float metrics on eager CPU.
  - R2-P2-1: `cat5_run_online_ug1k_bundle.sh` uses `online_ug1k_mmap_v1` (zero legacy `.npz`).
  - R2-P2-2b: `--save-every 0` cleanly disables checkpoint writing in `train_731_v6e1.py`.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as st_save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eigenrhythm.v4.sdpo_drpo as sdpo_mod
import extract_731_v3_stores_v6e1 as ext731
import extract_aut_vocal_teachers as aut
import train_731_v6e1 as t731
from eigenrhythm.v4.sdpo_drpo import V4SDPODRPOConfig, V4SDPODRPOLoss


def _resolve_outputs_v3_dir() -> Path | None:
    direct = REPO_ROOT / "outputs/v3_731_v6e1_v3"
    if direct.is_dir():
        return direct
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        cand = Path(common).resolve().parent / "outputs/v3_731_v6e1_v3"
        if cand.is_dir():
            return cand
    except Exception:
        pass
    return None


def _extract_inline_python_c_snippets(text: str) -> list[str]:
    """Extract single-quoted inline `python -c '...'` or `"$PY" -c '...'` snippets."""
    pattern = re.compile(r"""(?:python3?|"\$PY")\s+-c\s+'([^']*)'""", re.DOTALL)
    return pattern.findall(text)


def _make_tiny_mega_shards(shard_dir: Path, *, n_items: int = 24, n_train: int = 8, n_val: int = 4) -> None:
    """Create minimal valid wave0 mega shards for fast CPU `run_mega_training` verification."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    n_users = n_train + n_val
    u_ptr = [0]
    i_list: list[int] = []
    a_list: list[int] = []
    dt_list: list[float] = []
    sb_list: list[int] = []
    tier_list: list[int] = []
    plays_list: list[int] = []
    comp_list: list[float] = []
    sticky_list: list[int] = []
    for _ in range(n_users):
        n_ev = 12
        items = rng.integers(0, n_items, size=n_ev, dtype=np.int32)
        arts = (items % 8).astype(np.int32)
        dt = np.full(n_ev, 180.0, dtype=np.float32)
        sb = np.zeros(n_ev, dtype=np.uint8)
        sb[0] = 1
        sb[6] = 1
        tiers = np.array([3, 4, 3, 2, 3, 4, 3, 3, 4, 3, 4, 3], dtype=np.uint8)
        plays = np.ones(n_ev, dtype=np.int32)
        comp = np.full(n_ev, 0.9, dtype=np.float32)
        sticky = (tiers == 4).astype(np.uint8)
        i_list.extend(items.tolist())
        a_list.extend(arts.tolist())
        dt_list.extend(dt.tolist())
        sb_list.extend(sb.tolist())
        tier_list.extend(tiers.tolist())
        plays_list.extend(plays.tolist())
        comp_list.extend(comp.tolist())
        sticky_list.extend(sticky.tolist())
        u_ptr.append(len(i_list))

    np.save(shard_dir / "user_ptr.npy", np.asarray(u_ptr, dtype=np.int64))
    np.save(shard_dir / "user_split.npy", np.array([0] * n_train + [1] * n_val, dtype=np.uint8))
    np.save(shard_dir / "item_idx.npy", np.asarray(i_list, dtype=np.int32))
    np.save(shard_dir / "artist_id.npy", np.asarray(a_list, dtype=np.int32))
    np.save(shard_dir / "delta_prev_sec.npy", np.asarray(dt_list, dtype=np.float32))
    np.save(shard_dir / "session_boundary.npy", np.asarray(sb_list, dtype=np.uint8))
    np.save(shard_dir / "causal_engagement_tier.npy", np.asarray(tier_list, dtype=np.uint8))
    np.save(shard_dir / "plays_so_far_track.npy", np.asarray(plays_list, dtype=np.int32))
    np.save(shard_dir / "causal_completion_v2.npy", np.asarray(comp_list, dtype=np.float32))
    np.save(shard_dir / "sticky_flag.npy", np.asarray(sticky_list, dtype=np.uint8))
    (shard_dir / "manifest.json").write_text(
        json.dumps(
            {
                "format": "wave0_multi_source_mega_v2",
                "repack_version": 2,
                "n_users": n_users,
                "n_items": n_items,
                "zero_overlap_verified": True,
                "final_test_touched": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


# =============================================================================
# R2-P0-1 + R2-P0-2c + R2-P1-2: launch_commands.sh inline python, 0c, stage2 handoff
# =============================================================================


def test_r2_p0_1_all_inline_python_snippets_compile_and_preflight_0b_executes(tmp_path: Path) -> None:
    out_dir = _resolve_outputs_v3_dir()
    if out_dir is None:
        pytest.skip("local gitignored outputs/v3_731_v6e1_v3 absent")

    launch_p = out_dir / "launch_commands.sh"
    subprocess.run(["bash", "-n", str(launch_p)], check=True)
    launch = launch_p.read_text(encoding="utf-8")

    snippets = _extract_inline_python_c_snippets(launch)
    assert len(snippets) >= 2, f"Expected >=2 inline python -c snippets in launch_commands.sh, got {len(snippets)}"
    for idx, code in enumerate(snippets):
        compile(code, f"<launch_commands.sh:inline_{idx}>", "exec")

    # Execute both Preflight 0b inline snippets live (positive + fail-closed mutants)
    good_sha = "86f3f8827c9c8cade1234f7d49da6c9745c13f25027daab64bdeb48e5151ed20"
    bad_sha = "0" * 64

    bundle_manifest = tmp_path / "manifest.json"
    bundle_manifest.write_text(
        json.dumps({"format": "online_ug1k_mmap_v1", "v3_init_sha256": good_sha, "has_windows": True}),
        encoding="utf-8",
    )
    store_meta = tmp_path / "store_meta.json"
    store_meta.write_text(
        json.dumps({"v3_init_sha256": good_sha, "index_mode": "legacy_catalog_mega"}),
        encoding="utf-8",
    )

    r_ok_0 = subprocess.run([sys.executable, "-c", snippets[0], str(bundle_manifest), good_sha], capture_output=True, text=True)
    assert r_ok_0.returncode == 0, r_ok_0.stderr
    r_bad_0 = subprocess.run([sys.executable, "-c", snippets[0], str(bundle_manifest), bad_sha], capture_output=True, text=True)
    assert r_bad_0.returncode != 0 and "bundle sha mismatch" in r_bad_0.stderr

    r_ok_1 = subprocess.run([sys.executable, "-c", snippets[1], str(store_meta), good_sha], capture_output=True, text=True)
    assert r_ok_1.returncode == 0, r_ok_1.stderr
    r_bad_1 = subprocess.run([sys.executable, "-c", snippets[1], str(store_meta), bad_sha], capture_output=True, text=True)
    assert r_bad_1.returncode != 0 and "v3_aspects sha mismatch" in r_bad_1.stderr

    # Mutant: lake_manifest_full index_mode in v3_aspects/store_meta.json must fail closed!
    store_meta.write_text(
        json.dumps({"v3_init_sha256": good_sha, "index_mode": "lake_manifest_full"}),
        encoding="utf-8",
    )
    r_bad_mode = subprocess.run([sys.executable, "-c", snippets[1], str(store_meta), good_sha], capture_output=True, text=True)
    assert r_bad_mode.returncode != 0 and "index_mode" in r_bad_mode.stderr


def test_r2_p0_2c_preflight_0c_drops_dry_run_and_p1_2_stage2_handoff() -> None:
    out_dir = _resolve_outputs_v3_dir()
    if out_dir is None:
        pytest.skip("local gitignored outputs/v3_731_v6e1_v3 absent")

    launch = (out_dir / "launch_commands.sh").read_text(encoding="utf-8")

    # R2-P0-2c: Preflight 0c must run a real 1-batch probe (no --dry-run)
    p0c = launch.split("[preflight] 0c.")[1].split("[preflight] 0d.")[0]
    assert "--dry-run" not in p0c, "Preflight 0c must not pass --dry-run!"
    assert "--max-items 64" in p0c
    assert "--teacher-dim 2048" in p0c
    assert "--batch-size 64" in p0c
    assert "--rms-norm-dbfs -16.0" in p0c
    assert "--device tpu" in p0c

    # R2-P1-2: Stage-2 is decoupled from RUN_STAGE=all and USE_STAGE2_ENCODER=1 wires stage2_encoder_best.pt
    s2_block = launch.split("# STAGE-2:")[1].split("# STAGE-3 PHASE-1:")[0]
    assert 'if [[ "$RUN_STAGE" == "stage2" ]]; then' in s2_block
    assert '"$RUN_STAGE" == "stage2" || "$RUN_STAGE" == "all"' not in s2_block
    assert 'STAGE2_BEST="${STAGE2_BEST:-$STAGE2_OUT/stage2_encoder_best.pt}"' in launch
    assert 'if [[ "$USE_STAGE2_ENCODER" == "1" ]]; then' in launch
    assert 'ACTIVE_ENCODER_CKPT="$STAGE2_BEST"' in launch
    p2_block = launch.split("# STAGE-3 PHASE-2:")[1]
    assert '--init-encoder-ckpt "$ACTIVE_ENCODER_CKPT"' in p2_block
    assert '--online-ug1k-expected-sha256 "$ACTIVE_ENCODER_SHA256"' in p2_block

    # R2-P0-3: Phase-1 & Preflight 0e pass --preextracted-expected-sha256
    p1_block = launch.split("# STAGE-3 PHASE-1:")[1].split("# STAGE-3 PHASE-2:")[0]
    assert '--preextracted-expected-sha256 "$ACTIVE_ENCODER_SHA256"' in p1_block


# =============================================================================
# R2-P0-2 + R2-P2-2a: Real bfloat16 Qwen3ASR audio_tower + feature_extractor + mask + CPU masked pooling
# =============================================================================


def test_r2_p0_2_real_bf16_qwen3_audio_tower_and_cpu_masked_pooling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real bfloat16 nn.Linear audio_tower under model.model.audio_tower with float32 feature_extractor + CPU mask."""
    seen_calls: list[dict[str, Any]] = []

    class _RealBF16AudioTower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(d_model=1024, output_dim=2048)
            self.proj = torch.nn.Linear(16, 2048, bias=True, dtype=torch.bfloat16)
            with torch.no_grad():
                self.proj.weight.fill_(0.01)
                self.proj.bias.zero_()

        def forward(
            self,
            input_features: torch.Tensor,
            input_features_mask: torch.Tensor | None = None,
        ) -> Any:
            seen_calls.append(
                {
                    "input_dtype": input_features.dtype,
                    "has_mask": input_features_mask is not None,
                    "mask_shape": tuple(input_features_mask.shape) if input_features_mask is not None else None,
                }
            )
            # Real bfloat16 nn.Linear matmul: crashes with RuntimeError if input_features is float32!
            hs = self.proj(input_features)
            return types.SimpleNamespace(last_hidden_state=hs)

    class _FakeQwen3ASR(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = types.SimpleNamespace(audio_tower=_RealBF16AudioTower())

        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> _FakeQwen3ASR:
            return cls()

    class _FakeFeatureExtractor:
        def __call__(
            self,
            audio: list[np.ndarray],
            *,
            sampling_rate: int,
            return_tensors: str = "pt",
            return_attention_mask: bool = True,
            padding: Any = True,
            max_length: int | None = None,
            truncation: bool = True,
        ) -> dict[str, torch.Tensor]:
            assert sampling_rate == aut.AUT_TARGET_SR
            assert return_tensors == "pt" and return_attention_mask is True
            # Emit float32 input_features (matching real HF WhisperFeatureExtractor / Qwen3 processor)
            # with explicit padded poison tail (100.0) on shorter tracks to prove R2-P2-2a CPU masking!
            b = len(audio)
            lens = [max(1, min(8, int(round(a.shape[0] / 4000.0)))) for a in audio]
            t_max = max(lens)
            feats = torch.full((b, t_max, 16), 100.0, dtype=torch.float32)
            mask = torch.zeros((b, t_max), dtype=torch.long)
            for i, ln in enumerate(lens):
                feats[i, :ln, :] = 1.0 + 0.25 * i
                mask[i, :ln] = 1
            return {"input_features": feats, "attention_mask": mask}

    class _FakeProcessor:
        def __init__(self) -> None:
            self.feature_extractor = _FakeFeatureExtractor()

        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> _FakeProcessor:
            return cls()

    # Save valid thinker.audio_tower.* safetensors in a local snapshot dir to test weight reload & verification!
    snap_dir = tmp_path / "qwen3_snap"
    snap_dir.mkdir()
    w_ref = torch.full((2048, 16), 0.02, dtype=torch.bfloat16)
    b_ref = torch.full((2048,), 0.5, dtype=torch.bfloat16)
    st_save_file(
        {
            "thinker.audio_tower.proj.weight": w_ref,
            "thinker.audio_tower.proj.bias": b_ref,
            "thinker.text_model.unused": torch.zeros((2, 2), dtype=torch.bfloat16),
        },
        str(snap_dir / "model.safetensors"),
    )

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoProcessor = _FakeProcessor  # type: ignore[attr-defined]
    fake_tf.Qwen3ASRForConditionalGeneration = _FakeQwen3ASR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    enc_fn = aut._build_qwen3_aut_encoder_fn(
        str(snap_dir),
        "cpu",
        expected_dim=2048,
        rms_norm_dbfs=-16.0,
    )

    # Short track (0.5s -> 2 valid frames) + Long track (2.0s -> 8 valid frames)
    wav_short = np.ones((2, 12_000), dtype=np.float32) * 0.1
    wav_long = np.ones((2, 48_000), dtype=np.float32) * 0.1
    out_mixed = enc_fn([wav_short, wav_long])
    out_single = enc_fn([wav_short])

    assert out_mixed.shape == (2, 2048)
    assert np.isfinite(out_mixed).all()
    assert seen_calls[0]["input_dtype"] == torch.bfloat16
    assert seen_calls[0]["has_mask"] is True
    # Because thinker.audio_tower.* weights (w=0.02, b=0.5) were loaded (NOT initial w=0.01, b=0.0):
    # valid frames of track 0 have input=1.0 -> 16 * 0.02 + 0.5 = 0.82 (padded poison frames would give 32.5!)
    assert abs(float(out_mixed[0].mean()) - 0.82) < 0.05, f"Got {out_mixed[0].mean()} (unmasked pad or unloaded weights!)"
    np.testing.assert_allclose(out_mixed[0], out_single[0], atol=1e-4)

    # Mutant: missing thinker.audio_tower.* weight tensor MUST fail closed!
    bad_snap = tmp_path / "qwen3_snap_missing"
    bad_snap.mkdir()
    st_save_file({"thinker.audio_tower.proj.weight": w_ref}, str(bad_snap / "model.safetensors"))
    with pytest.raises(RuntimeError, match="missing pretrained weights"):
        aut._load_thinker_audio_tower_weights_from_dir(_RealBF16AudioTower(), bad_snap)

    # Also verify _resolve_qwen3_audio_tower supports all 4 layout attributes
    t_inner = torch.nn.Linear(4, 4)
    assert aut._resolve_qwen3_audio_tower(types.SimpleNamespace(model=types.SimpleNamespace(audio_tower=t_inner))) is t_inner
    assert aut._resolve_qwen3_audio_tower(types.SimpleNamespace(audio_tower=t_inner)) is t_inner
    assert aut._resolve_qwen3_audio_tower(types.SimpleNamespace(thinker=types.SimpleNamespace(audio_tower=t_inner))) is t_inner
    assert aut._resolve_qwen3_audio_tower(types.SimpleNamespace(encoder=t_inner)) is t_inner


# =============================================================================
# R2-P0-3: extract_731_v3_stores_v6e1 --init-encoder-ckpt & PreExtractedV3EmbeddingStore SHA guard
# =============================================================================


def test_r2_p0_3_init_encoder_ckpt_aspect_alignment_and_store_sha_guard(tmp_path: Path) -> None:
    # 1. Build a tiny SVD-seeded v3_init checkpoint with distinct seed_proj basis vs random init
    rng = np.random.default_rng(77)
    heads_tr = {
        "mulan_emb": rng.standard_normal((40, 32)).astype(np.float32),
        "clap2_l_emb": rng.standard_normal((40, 48)).astype(np.float32),
        "clap2_emb": rng.standard_normal((40, 32)).astype(np.float32),
        "mert_emb": rng.standard_normal((40, 32)).astype(np.float32),
        "acoustic_mrl_emb": rng.standard_normal((40, 32)).astype(np.float32),
    }
    svd_ckpt = tmp_path / "v3_init_svd.pt"
    enc_svd, _ = ext731.build_v3_init_ckpt(
        tmp_path / "unused_622b.pt",
        svd_ckpt,
        preset="tiny",
        seed=42,
        svd_seed_fit_heads=heads_tr,
    )
    svd_sha = ext731.sha256_file(svd_ckpt)

    # 2. Extract synthetic store strictly using --init-encoder-ckpt svd_ckpt
    out_dir = tmp_path / "v3_stores"
    args = ext731.argparse.Namespace(
        ckpt_622b=str(tmp_path / "unused_622b.pt"),
        init_encoder_ckpt=str(svd_ckpt),
        expected_v3_init_sha256=svd_sha,
        catalog_manifest="",
        mega_shard_dir="",
        out_dir=str(out_dir),
        hf_repo="",
        lake_manifest="",
        local_tar_root="",
        tar_source="auto",
        window_storage_mode="memmap_fp16",
        max_window_store_gb=100.0,
        shard_tracks=2048,
        max_windows=2,
        max_decode_s=0.0,
        stream_batch_size=8,
        preset="tiny",
        batch_size=8,
        decode_workers=1,
        pool_cf_temperature=3.0,
        device="cpu",
        max_tars=0,
        synthetic_smoke=True,
        seed=42,
    )
    summary = ext731.run_extraction(args)
    assert summary["status"] == "synthetic_smoke_ok"
    assert summary["v3_init_sha256"] == svd_sha

    # 3. Verify v3_aspects/store_meta.json provenance
    asp_dir = out_dir / "v3_aspects"
    meta = json.loads((asp_dir / "store_meta.json").read_text(encoding="utf-8"))
    assert meta["v3_init_sha256"] == svd_sha
    assert meta["has_svd_seed"] is True

    # 4. Verify cos > 0.9999 across ALL 8 aspects between extracted aspects.npy and enc_svd on exact windows
    wf = np.load(out_dir / "v3_windows/window_feats.npy").astype(np.float32)
    wa = np.load(out_dir / "v3_windows/window_aux.npy").astype(np.float32)
    wm = np.load(out_dir / "v3_windows/window_mask.npy")
    asp_saved = np.load(asp_dir / "aspects.npy")[:32].astype(np.float32)
    with torch.no_grad():
        out_ref = enc_svd.forward_windows(
            torch.from_numpy(wf), torch.from_numpy(wa), torch.from_numpy(wm), include_cf=True
        )["aspects"].float().numpy()
    for a in range(8):
        v1 = asp_saved[:, a, :] / np.clip(np.linalg.norm(asp_saved[:, a, :], axis=-1, keepdims=True), 1e-8, None)
        v2 = out_ref[:, a, :] / np.clip(np.linalg.norm(out_ref[:, a, :], axis=-1, keepdims=True), 1e-8, None)
        cos_a = float((v1 * v2).sum(axis=-1).mean())
        assert cos_a > 0.9999, f"Aspect {a} misalignment: cos={cos_a:.6f}"

    # 5. PreExtractedV3EmbeddingStore passes on matching SHA and fails closed on mismatch or missing store_meta.json
    st_ok = t731.PreExtractedV3EmbeddingStore(
        asp_dir,
        n_aspects=8,
        d_aspect=enc_svd.cfg.d_aspect,
        n_arc_tokens=4,
        dynamics_dim=16,
        expected_v3_init_sha256=svd_sha,
    )
    assert st_ok.v3_init_sha256 == svd_sha

    with pytest.raises(ValueError, match="v3_init_sha256 mismatch"):
        t731.PreExtractedV3EmbeddingStore(
            asp_dir,
            n_aspects=8,
            d_aspect=enc_svd.cfg.d_aspect,
            n_arc_tokens=4,
            dynamics_dim=16,
            expected_v3_init_sha256="f" * 64,
        )

    (asp_dir / "store_meta.json").unlink()
    with pytest.raises(ValueError, match="missing v3_init_sha256"):
        t731.PreExtractedV3EmbeddingStore(
            asp_dir,
            n_aspects=8,
            d_aspect=enc_svd.cfg.d_aspect,
            n_arc_tokens=4,
            dynamics_dim=16,
            expected_v3_init_sha256=svd_sha,
        )

    # 6. Mutant: load_v3_init_ckpt fails closed on wrong expected_sha256 and missing file
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ext731.load_v3_init_ckpt(svd_ckpt, expected_sha256="a" * 64)
    with pytest.raises(FileNotFoundError, match="not found"):
        ext731.load_v3_init_ckpt(tmp_path / "nonexistent.pt")

    # CLI flags parse cleanly
    ns = t731.parse_args(["--preextracted-expected-sha256", svd_sha])
    assert ns.preextracted_expected_sha256 == svd_sha


# =============================================================================
# R2-P1-1 + R2-P2-2b: _eval_val_loss packed_window_cap + --save-every 0 disables saving
# =============================================================================


def test_r2_p1_1_eval_val_loss_passes_packed_window_cap_and_p2_2b_save_every_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Static check that _eval_val_loss passes packed_window_cap
    src = inspect.getsource(t731.run_mega_training)
    ev_src = src.split("def _eval_val_loss()")[1].split("val_history:")[0]
    assert "packed_window_cap=" in ev_src

    # Live execution check: spy on EncoderV3ChunkAggNet.forward_windows during joint_cotrain val eval!
    shard_dir = tmp_path / "mega_shards"
    _make_tiny_mega_shards(shard_dir, n_items=24, n_train=8, n_val=4)

    win_dir = tmp_path / "v3_windows"
    win_dir.mkdir()
    rng = np.random.default_rng(5)
    np.save(win_dir / "window_feats.npy", (rng.standard_normal((24, 3, 240, 36)) * 0.1).astype(np.float16))
    np.save(win_dir / "window_aux.npy", (rng.standard_normal((24, 3, 36, 4)) * 0.1).astype(np.float16))
    np.save(win_dir / "window_mask.npy", np.ones((24, 3), dtype=bool))

    eval_caps_seen: list[int | None] = []
    orig_fw = t731.EncoderV3ChunkAggNet.forward_windows

    def _spy_fw(self: Any, *a: Any, **kw: Any) -> Any:
        if not self.training:
            eval_caps_seen.append(kw.get("packed_window_cap"))
        return orig_fw(self, *a, **kw)

    monkeypatch.setattr(t731.EncoderV3ChunkAggNet, "forward_windows", _spy_fw)

    out_dir_nosave = tmp_path / "run_save0"
    cfg_jc = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        steps=2,
        batch_size=4,
        l_fast=8,
        l_slow=8,
        k_causal=4,
        u_static=16,
        micro_bs=8,
        packed_windows_per_mb=12,
        queue_size=8,
        n_uniform_negs=4,
        log_every=1,
        save_every=0,
        seed=42,
    )
    summary = t731.run_mega_training(
        cfg_jc,
        mega_shard_dir=shard_dir,
        out_dir=out_dir_nosave,
        audio_shard_dir=win_dir,
        val_batches=1,
        eval_every=1,
    )
    assert summary["status"] == "completed"
    assert len(eval_caps_seen) >= 2
    assert all(c == 12 for c in eval_caps_seen), f"Expected packed_window_cap=12 in _eval_val_loss, got {eval_caps_seen}"

    # R2-P2-2b: save_every=0 wrote ZERO .pt checkpoint files (not clamped to 1!)
    assert list(out_dir_nosave.glob("*.pt")) == []
    assert summary["checkpoint"] is None and summary["best_checkpoint"] is None


# =============================================================================
# R2-P1-3 + R2-P2-1: cat3_build_v3_init_local.py tracked, PRELAUNCH_RUNBOOK.md, cat5_run script
# =============================================================================


def test_r2_p1_3_tracked_cat3_script_runbook_postrun_and_p2_1_cat5_mmap() -> None:
    # R2-P1-3a: scripts/cat3_build_v3_init_local.py exists, valid Python, and tracked in git
    cat3_p = REPO_ROOT / "scripts/cat3_build_v3_init_local.py"
    assert cat3_p.is_file()
    compile(cat3_p.read_text(encoding="utf-8"), str(cat3_p), "exec")
    ls_out = subprocess.check_output(
        ["git", "ls-files", "scripts/cat3_build_v3_init_local.py"],
        cwd=str(REPO_ROOT),
        text=True,
    ).strip()
    assert ls_out == "scripts/cat3_build_v3_init_local.py"

    out_dir = _resolve_outputs_v3_dir()
    if out_dir is None:
        pytest.skip("local gitignored outputs/v3_731_v6e1_v3 absent")

    # R2-P1-3b: PRELAUNCH_RUNBOOK.md post-run snippet preserves $REPO cwd and stages flat eval_ckpts
    runbook = (out_dir / "PRELAUNCH_RUNBOOK.md").read_text(encoding="utf-8")
    post_sec = runbook.split("### Post-run verification")[1]
    assert '(cd "$OUT_ROOT" &&' in post_sec
    assert 'PYTHONPATH="$REPO:$REPO/src' in post_sec
    assert 'EVAL_CKPT_DIR="$OUT_ROOT/eval_ckpts"' in post_sec
    assert '--ckpt-dir "$EVAL_CKPT_DIR"' in post_sec
    assert '--ckpt-dir "$OUT_ROOT"' not in post_sec
    for idx, code in enumerate(_extract_inline_python_c_snippets(runbook)):
        compile(code, f"<PRELAUNCH_RUNBOOK.md:inline_{idx}>", "exec")

    # R2-P2-1: cat5_run_online_ug1k_bundle.sh migrated from legacy .npz to online_ug1k_mmap_v1
    cat5_p = out_dir / "cat5_run_online_ug1k_bundle.sh"
    subprocess.run(["bash", "-n", str(cat5_p)], check=True)
    cat5_txt = cat5_p.read_text(encoding="utf-8")
    assert "online_ug1k_bundle.npz" not in cat5_txt
    assert "bundle_extract_ckpt.npz" not in cat5_txt
    assert "online_ug1k_mmap_v1" in cat5_txt
    assert "manifest.json" in cat5_txt
    assert "extract_state.json" in cat5_txt
    for idx, code in enumerate(_extract_inline_python_c_snippets(cat5_txt)):
        compile(code, f"<cat5_run_online_ug1k_bundle.sh:inline_{idx}>", "exec")


# =============================================================================
# R2-P1-4: V4SDPODRPOLoss.forward XLA .item() guard (0 host syncs on XLA, floats on CPU)
# =============================================================================


def test_r2_p1_4_sdpo_drpo_forward_xla_no_item_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    # Static AST check: zero .item() calls inside V4SDPODRPOLoss.forward
    fwd_src = inspect.getsource(V4SDPODRPOLoss.forward)
    tree = ast.parse(inspect.cleandoc(fwd_src))
    item_calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "item"
    ]
    assert len(item_calls) == 0, f"Found {len(item_calls)} unguarded .item() calls in V4SDPODRPOLoss.forward"

    crit = V4SDPODRPOLoss(V4SDPODRPOConfig(artist_cap=2))
    p = torch.randn((2, 6), requires_grad=True)
    r = p.detach().clone()
    tiers = torch.tensor([[4, 3, 2, 1, 0, 0], [3, 2, 2, 1, 0, 0]], dtype=torch.long)
    arts = torch.tensor([[1, 1, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10]], dtype=torch.long)
    vm = torch.ones((2, 6), dtype=torch.bool)

    # 1. Eager CPU path: returns Python floats & exact KL == 0.0 when policy == ref
    loss_cpu, met_cpu = crit(p, r, tiers=tiers, cand_arts=arts, valid_mask=vm, return_metrics=True)
    assert torch.isfinite(loss_cpu)
    assert len(met_cpu) == 7
    assert all(isinstance(v, float) for v in met_cpu.values())
    assert met_cpu["loss_kl"] == 0.0

    # 2. XLA path: returns detached 0-d tensors with ZERO calls to _materialize_eager_metrics / .item()
    monkeypatch.setattr(sdpo_mod, "is_tpu_or_xla_device", lambda _d: True)
    monkeypatch.setattr(
        sdpo_mod,
        "_materialize_eager_metrics",
        lambda _m: (_ for _ in ()).throw(AssertionError("XLA path must never call _materialize_eager_metrics")),
    )
    loss_xla, met_xla = crit(p, r, tiers=tiers, cand_arts=arts, valid_mask=vm, return_metrics=True)
    assert torch.isfinite(loss_xla)
    assert set(met_xla.keys()) == set(met_cpu.keys())
    for k, v in met_xla.items():
        assert isinstance(v, torch.Tensor), f"Expected Tensor on XLA for {k}, got {type(v)}"
        assert not v.requires_grad, f"XLA metric {k} must be detached"
        assert v.ndim == 0
        assert abs(float(v.cpu()) - met_cpu[k]) < 1e-6
