"""Unit & CPU `--dry-run` tests for Phase 8 Wave 2B Colab GPU Probe Harness (#573).

Strictly CPU-only: ZERO live Google Colab calls, ZERO HuggingFace network uploads,
ZERO local GPU training. Verifies:
  1. Hard GPU snipe discipline: `G4 -> A100:HM -> A100 -> H100` (`--high-mem`),
     multi-round backoff, NEVER includes `L4` by default (`allow_l4_after_rounds=0`),
     NEVER includes `L4` in round 1, and permanently forbids `T4`.
  2. Remote payload tarball packs full `src/eigenrhythm` + worker and imports cleanly
     in an isolated temp directory subprocess (`PYTHONPATH=<tmp>/src:<tmp>/scripts`).
  3. PID/crash liveness (`DEAD_NO_STATUS` aborts polling immediately), transient error
     resilience on heartbeat/download/HF push, warm VM preservation in `finally:` on
     any error (even with `stop_on_done=True`), and incremental HF push per probe.
  4. Live mode (`dry_run=False`) strictly forbids silent synthetic fallback and raises
     loudly on missing real data (isolated per-probe in `run_wave2b_suite`).
  5. Every Wave 2B module (`A07` scale-invariant `EP`/`ALF`, `A12` Middle-Block Looped
     Conformer + `LoopCD`, `A15` `Block AttnRes`/`DIFF V2`/`Mamba-3` honest backend +
     graceful skip, `A43` 32 kHz dual-res stereo frontend full mid+energy mono-safety +
     `<=24 kHz` live skip guard, `A47` 5x12s `AggNet` unit-norm renormalization +
     dedicated 1x30s baseline) passes Gate 1 + Gate 4 and end-to-end `--dry-run` (<15s).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.bench.eval_harness import HardGateViolation, assert_neural_health, assert_zero_leakage  # noqa: E402
from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1  # noqa: E402
from run_wave2b_colab import (  # noqa: E402
    DEFAULT_SNIPE_GPUS,
    HEARTBEAT_INTERVAL_S,
    Wave2BDriverConfig,
    build_remote_launcher_script,
    build_remote_payload_tarball,
    build_snipe_plan,
    parse_accel_spec,
    run_wave2b_colab,
    snipe_colab_gpu,
)
from wave2b_remote_worker import (  # noqa: E402
    HF_CACHE_REPO,
    HF_WAVE2B_PREFIX,
    PROBE_ORDER,
    PROMOTE_THRESHOLDS,
    AttentiveMultilayerFusion,
    BlockAttnResNanoEncoder,
    DiffV2NanoEncoder,
    DualResStereo32kFrontend,
    EfficientProbingPooling,
    LoopCDProjector,
    Mamba3NanoEncoder,
    MiddleBlockLoopedNanoEncoder,
    Nano32kDualResEncoder,
    NanoMultiCropAggNet,
    Phase7V12ArrayDataset,
    ProbeSkippedError,
    WorkerConfig,
    _extract_clean_multi_crops,
    _full_head_distill_loss,
    _make_synthetic_batch,
    _make_synthetic_teacher_probe_data,
    apply_ep_alf_frozen_np,
    apply_whitener,
    discover_real_distill_shards,
    evaluate_frozen_embedding_probe,
    fit_train_only_ridge_probe,
    fit_train_only_whitener,
    make_nano_config,
    run_micro_ablation_steps,
    run_probe_a07,
    run_probe_a15,
    run_probe_a31_a46,
    run_probe_a43,
    run_wave2b_suite,
)


# ---------------------------------------------------------------------------
# 1. Hard GPU Snipe Discipline & `--high-mem` Flag
# ---------------------------------------------------------------------------


def test_snipe_plan_never_includes_l4_or_t4_by_default() -> None:
    dcfg = Wave2BDriverConfig()
    plan = build_snipe_plan(dcfg)

    assert tuple(plan["primary_gpus"]) == ("G4", "A100:HM", "A100", "H100")
    assert plan["hm_flag"] == "--high-mem"
    assert plan["snipe_rounds"] == 6
    assert plan["allow_l4_after_rounds"] == 0
    assert plan["l4_allowed_in_any_round"] is False
    assert plan["heartbeat_interval_s"] == HEARTBEAT_INTERVAL_S == 150.0
    assert plan["stop_on_exception"] is False
    for rp in plan["rounds"]:
        assert "L4" not in rp["gpus"]
        assert "T4" not in rp["gpus"]
        assert rp["gpus"] == list(DEFAULT_SNIPE_GPUS)
    assert all(rp["backoff_after_round_s"] > 0 for rp in plan["rounds"][:-1])
    assert plan["rounds"][-1]["backoff_after_round_s"] == 0.0


def test_snipe_plan_l4_opt_in_never_in_round_one() -> None:
    dcfg = Wave2BDriverConfig(snipe_rounds=5, allow_l4_after_rounds=3)
    plan = build_snipe_plan(dcfg)
    assert plan["l4_allowed_in_any_round"] is True
    for rp in plan["rounds"]:
        if rp["round"] <= 3:
            assert "L4" not in rp["gpus"]
        else:
            assert rp["gpus"][-1] == "L4"
    assert "L4" not in plan["rounds"][0]["gpus"]


def test_snipe_rejects_l4_and_t4_in_primary_gpus() -> None:
    with pytest.raises(ValueError, match="L4"):
        Wave2BDriverConfig(gpus=("G4", "L4")).validate()
    with pytest.raises(ValueError, match="T4|forbidden"):
        Wave2BDriverConfig(gpus=("G4", "T4")).validate()
    with pytest.raises(ValueError, match="Invalid Colab session"):
        Wave2BDriverConfig(session="--all").validate()


def test_parse_accel_spec_a100_high_mem_uses_high_mem_flag() -> None:
    spec = parse_accel_spec("A100:HM")
    assert spec.label == "A100:HM"
    assert spec.gpu_name == "A100"
    assert spec.high_mem is True
    assert spec.colab_new_args("eigenrhythm-wave2b") == (
        "new",
        "-s",
        "eigenrhythm-wave2b",
        "--gpu",
        "A100",
        "--high-mem",
    )


def test_snipe_multi_round_retries_with_backoff_without_l4() -> None:
    calls: list[tuple[str, ...]] = []
    sleeps: list[float] = []

    def fake_colab(_cfg: Any, *args: str, **_kw: Any) -> str:
        calls.append(args)
        if len(calls) < 6:
            raise RuntimeError("GPU unavailable")
        return "OK"

    dcfg = Wave2BDriverConfig(snipe_rounds=3, allow_l4_after_rounds=0)
    res = snipe_colab_gpu(SimpleNamespace(), dcfg, colab_fn=fake_colab, sleep_fn=sleeps.append)
    assert res["gpu"] == "A100:HM"
    assert res["round"] == 2
    assert len(calls) == 6
    assert "--high-mem" in calls[5]
    assert len(sleeps) == 1 and sleeps[0] > 0.0
    assert all("L4" not in c for c in calls)


# ---------------------------------------------------------------------------
# 2. Isolated Tarball Unpack + Import Test & Launcher Contract
# ---------------------------------------------------------------------------


def test_remote_payload_tarball_unpacks_and_imports_in_isolated_dir(tmp_path: Path) -> None:
    tar_path = build_remote_payload_tarball(tmp_path / "wave2b_payload.tar.gz")
    assert tar_path.exists() and tar_path.stat().st_size > 0

    iso_dir = tmp_path / "isolated_colab_content"
    iso_dir.mkdir(parents=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(iso_dir, filter="data")

    assert (iso_dir / "scripts" / "wave2b_remote_worker.py").is_file()
    assert (iso_dir / "src" / "eigenrhythm" / "bench" / "eval_harness.py").is_file()

    # Run Python strictly from isolated dir with ONLY isolated src & scripts on PYTHONPATH
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = f"{iso_dir / 'src'}{os.pathsep}{iso_dir / 'scripts'}"
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                f"import sys; sys.path[:0] = [{str(iso_dir / 'src')!r}, {str(iso_dir / 'scripts')!r}]; "
                "import eigenrhythm.bench.eval_harness as eh, wave2b_remote_worker as w; "
                "assert str(eh.__file__).startswith(" + repr(str(iso_dir)) + "); "
                "assert str(w.__file__).startswith(" + repr(str(iso_dir)) + "); "
                "print('ISOLATED_IMPORT_OK')"
            ),
        ],
        cwd=str(iso_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Isolated import failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "ISOLATED_IMPORT_OK" in proc.stdout


def test_remote_launcher_script_has_pid_trap_bootstrap_hf_auth_and_phase7_only() -> None:
    dcfg = Wave2BDriverConfig(run_id="r42", remote_data_dir="/content/data_cache")
    sh = build_remote_launcher_script(dcfg)
    assert "/content/worker.pid" in sh
    assert "trap write_fail_status EXIT" in sh
    assert "/content/status" in sh
    assert "--data-dir /content/data_cache" in sh
    assert "--batch-size 24" in sh
    assert "phase7_v12" in sh
    assert "local_pack/*" in sh and "wave2b_inputs/*" in sh and "whiteners_v12.npz" in sh
    assert ".hf_token" in sh and "chmod 600" in sh
    assert "import eigenrhythm.bench.eval_harness, wave2b_remote_worker" in sh


def test_discover_real_distill_shards_rejects_audio_only_and_wave3_tars(tmp_path: Path) -> None:
    # Audio-only wave3_pack tar must NEVER be selected
    w3 = tmp_path / "wave3_pack" / "audio_shards"
    w3.mkdir(parents=True)
    with tarfile.open(w3 / "wave3_audio_000.tar", "w") as tf:
        dummy = tmp_path / "a.opus"
        dummy.write_bytes(b"OggS")
        tf.add(dummy, arcname="trk0.opus")

    # Audio-only phase7_v12 tar without `.npz` teachers must also be rejected
    p7 = tmp_path / "phase7_v12" / "shards"
    p7.mkdir(parents=True)
    with tarfile.open(p7 / "audio_only.tar", "w") as tf:
        tf.add(dummy, arcname="trk0.opus")

    with pytest.raises(RuntimeError, match="teacher-bearing"):
        discover_real_distill_shards(tmp_path)

    # Teacher-bearing tar with paired `.npz` IS accepted
    npz_f = tmp_path / "trk0.npz"
    np.savez(npz_f, mulan=np.zeros(4, dtype=np.float32))
    with tarfile.open(p7 / "teacher_shard_000.tar", "w") as tf:
        tf.add(dummy, arcname="trk0.opus")
        tf.add(npz_f, arcname="trk0.npz")

    tr_s, va_s, _ = discover_real_distill_shards(tmp_path)
    assert [p.name for p in tr_s] == ["teacher_shard_000.tar"]
    assert [p.name for p in va_s] == ["teacher_shard_000.tar"]


def test_phase7_array_dataset_exact_key_matching_and_clap2_960_to_512_projection(tmp_path: Path) -> None:
    import soundfile as sf

    pack_dir = tmp_path / "phase7_v12" / "local_pack"
    audio_dir = pack_dir / "audio"
    audio_dir.mkdir(parents=True)

    # Create 6 real WAV files; 5 match keys (including via cc_manifest.json), 1 key has NO matching audio!
    rng = np.random.default_rng(7)
    keys = ["track:0", "track:1", "track:2", "chunk_alias_3", "track:4", "missing_track:99"]
    for i, fname in enumerate(["track_0.wav", "track_1.wav", "track_2.wav", "file_three.wav", "track_4.wav"]):
        wav = (rng.standard_normal((24_000, 2)) * 0.1).astype(np.float32)
        sf.write(str(audio_dir / fname), wav, 24_000)

    (pack_dir / "cc_manifest.json").write_text(
        json.dumps([{"chunk_id": "chunk_alias_3", "filename": "file_three.wav"}]),
        encoding="utf-8",
    )
    np.savez(
        pack_dir / "bench_teachers_core.npz",
        keys=np.array(keys),
        mulan=rng.standard_normal((6, 512)).astype(np.float32),
        clap2_l=rng.standard_normal((6, 960)).astype(np.float32),
    )

    # Must raise loudly when matched pairs < min_matched (default 64; never silent modulo pairing!)
    with pytest.raises(RuntimeError, match="Refusing silent modulo fallback"):
        Phase7V12ArrayDataset(pack_dir, audio_dir, np.arange(6), min_matched=64)

    # Exact matching filters out `missing_track:99` (5 matched, 0 wrong pairings) and projects 960 -> 512!
    ds = Phase7V12ArrayDataset(pack_dir, audio_dir, np.arange(6), chunk_samples=24_000, min_matched=5)
    assert len(ds) == 5
    assert [r for r, _, _ in ds.matched_pairs] == [0, 1, 2, 3, 4]
    item = ds[3]
    assert item["track_id"] == "chunk_alias_3"
    assert item["teachers"]["clap2"].shape == (512,)
    assert abs(float(item["teachers"]["clap2"].norm().item()) - 1.0) < 1e-4

    # Also verify explicit `whiteners_v12.npz` 960 -> 512 projection path
    W_fixed = rng.standard_normal((960, 512)).astype(np.float32)
    np.savez(pack_dir / "whiteners_v12.npz", clap2_mean=np.zeros(960, dtype=np.float32), clap2_W=W_fixed)
    ds_w = Phase7V12ArrayDataset(pack_dir, audio_dir, np.arange(6), chunk_samples=24_000, min_matched=5)
    assert ds_w[0]["teachers"]["clap2"].shape == (512,)


# ---------------------------------------------------------------------------
# 3. Warm VM Preservation, PID Liveness, Transient Resilience & HF Push
# ---------------------------------------------------------------------------


def _make_mock_colab_harness(
    tmp_path: Path,
    *,
    worker_status: str,
    probe_sequence: list[list[str]],
    fail_on_upload: bool = False,
    dead_worker_on_poll: int | None = None,
    transient_heartbeat_fail_once: bool = False,
    transient_hf_fail_once: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    state: dict[str, Any] = {
        "ls_out_calls": 0,
        "liveness_calls": 0,
        "heartbeats": 0,
        "heartbeat_attempts": 0,
        "hf_attempts": 0,
        "stopped_sessions": [],
        "pushed_files": [],
        "now": 1000.0,
    }

    def fake_colab(_cfg: Any, *args: str, **kwargs: Any) -> str:
        cmd = args[0]
        if cmd == "new":
            return "ALLOCATED"
        if cmd == "upload":
            if fail_on_upload:
                raise RuntimeError("simulated upload error")
            return "UPLOADED"
        if cmd == "exec":
            inp = str(kwargs.get("input") or "")
            if "wave2b-heartbeat" in inp:
                state["heartbeat_attempts"] += 1
                if transient_heartbeat_fail_once and state["heartbeat_attempts"] == 1:
                    raise subprocess.TimeoutExpired(cmd="colab exec", timeout=45)
                state["heartbeats"] += 1
                return "wave2b-heartbeat"
            if "WAVE2B_STATE:" in inp:
                state["liveness_calls"] += 1
                if dead_worker_on_poll is not None and state["liveness_calls"] >= dead_worker_on_poll:
                    return "WAVE2B_STATE:DEAD_NO_STATUS"
                if state["liveness_calls"] >= len(probe_sequence):
                    return "WAVE2B_STATE:STATUS_READY"
                return "WAVE2B_STATE:ALIVE"
            return "OK"
        if cmd == "ls":
            target = args[-1]
            if target.endswith("/out"):
                idx = min(state["ls_out_calls"], len(probe_sequence) - 1)
                state["ls_out_calls"] += 1
                return " ".join(probe_sequence[idx])
            return ""
        if cmd == "download":
            remote_p = args[-2]
            local_dst = Path(args[-1])
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            if remote_p.endswith("/status"):
                local_dst.write_text(worker_status + "\n", encoding="utf-8")
            elif remote_p.endswith(".json"):
                pid = local_dst.name.removeprefix("probe_").removesuffix(".json")
                local_dst.write_text(
                    json.dumps({"probe_id": pid, "status": "completed", "verdict": "promote"}),
                    encoding="utf-8",
                )
            else:
                local_dst.write_text("remote log line\n", encoding="utf-8")
            return "DOWNLOADED"
        return ""

    def fake_stop(_cfg: Any, sess: str) -> tuple[str, float | None, int | None]:
        state["stopped_sessions"].append(sess)
        return ("", 90.0, 0)

    def fake_balance(_cfg: Any) -> tuple[float | None, int | None]:
        return (100.0, 1)

    def fake_hf_push(local_path: Path, **kw: Any) -> dict[str, Any]:
        state["hf_attempts"] += 1
        if transient_hf_fail_once and state["hf_attempts"] == 1:
            raise RuntimeError("transient 503 from HF")
        rec = {"file": local_path.name, **kw}
        state["pushed_files"].append(rec)
        return {"pushed": True, "remote_path": f"{kw['prefix']}/{kw['run_id']}/{kw['probe_id']}/{local_path.name}"}

    def fake_sleep(dt: float) -> None:
        state["now"] += max(float(dt), 80.0)

    def fake_time() -> float:
        return float(state["now"])

    return (
        {
            "colab_fn": fake_colab,
            "stop_session_fn": fake_stop,
            "balance_fn": fake_balance,
            "hf_push_fn": fake_hf_push,
            "sleep_fn": fake_sleep,
            "time_fn": fake_time,
        },
        state,
    )


def test_finally_never_stops_warm_vm_on_worker_error_and_preserves_incremental_hf_pushes(tmp_path: Path) -> None:
    hooks, state = _make_mock_colab_harness(
        tmp_path,
        worker_status="FAILED: RuntimeError: OOM on probe 2",
        probe_sequence=[
            ["probe_A07_mert_v2_clap2_ep_alf.json"],
            ["probe_A07_mert_v2_clap2_ep_alf.json"],
        ],
    )
    dcfg = Wave2BDriverConfig(
        session="eigenrhythm-wave2b-test",
        out_dir=tmp_path / "out",
        run_id="run_err",
        stop_on_done=True,
        poll_interval_s=80.0,
        heartbeat_interval_s=150.0,
    )
    with pytest.raises(RuntimeError, match="warm VM kept alive"):
        run_wave2b_colab(SimpleNamespace(), dcfg, dry_run=False, **hooks)

    assert state["stopped_sessions"] == []
    assert len(state["pushed_files"]) == 1
    assert state["pushed_files"][0]["probe_id"] == "A07_mert_v2_clap2_ep_alf"
    assert state["pushed_files"][0]["repo_id"] == HF_CACHE_REPO
    assert state["pushed_files"][0]["prefix"] == HF_WAVE2B_PREFIX
    assert state["heartbeats"] >= 1


def test_dead_worker_pid_aborts_polling_immediately_without_stopping_vm(tmp_path: Path) -> None:
    hooks, state = _make_mock_colab_harness(
        tmp_path,
        worker_status="OK",
        probe_sequence=[["probe_A07_mert_v2_clap2_ep_alf.json"]] * 10,
        dead_worker_on_poll=2,
    )
    dcfg = Wave2BDriverConfig(
        session="eigenrhythm-wave2b-dead",
        out_dir=tmp_path / "out",
        stop_on_done=True,
        poll_interval_s=10.0,
    )
    with pytest.raises(RuntimeError, match="PID exited unexpectedly"):
        run_wave2b_colab(SimpleNamespace(), dcfg, dry_run=False, **hooks)
    assert state["liveness_calls"] == 2
    assert state["stopped_sessions"] == []
    assert len(state["pushed_files"]) == 1


def test_transient_heartbeat_and_hf_errors_retry_cleanly(tmp_path: Path) -> None:
    hooks, state = _make_mock_colab_harness(
        tmp_path,
        worker_status="OK",
        probe_sequence=[
            ["probe_A07_mert_v2_clap2_ep_alf.json"],
            ["probe_A07_mert_v2_clap2_ep_alf.json"],
            ["probe_A07_mert_v2_clap2_ep_alf.json", "probe_A12_looped_conformer_loopcd.json"],
        ],
        transient_heartbeat_fail_once=True,
        transient_hf_fail_once=True,
    )
    dcfg = Wave2BDriverConfig(
        session="eigenrhythm-wave2b-resilient",
        out_dir=tmp_path / "out",
        run_id="run_retry",
        stop_on_done=True,
        poll_interval_s=160.0,
        heartbeat_interval_s=150.0,
    )
    res = run_wave2b_colab(SimpleNamespace(), dcfg, dry_run=False, **hooks)
    assert res["completed_cleanly"] is True
    assert res["vm_stopped"] is True
    assert state["stopped_sessions"] == ["eigenrhythm-wave2b-resilient"]
    pushed_ids = [p["probe_id"] for p in state["pushed_files"]]
    assert "A07_mert_v2_clap2_ep_alf" in pushed_ids
    assert "A12_looped_conformer_loopcd" in pushed_ids


def test_finally_never_stops_warm_vm_on_local_script_exception(tmp_path: Path) -> None:
    hooks, state = _make_mock_colab_harness(
        tmp_path,
        worker_status="OK",
        probe_sequence=[[]],
        fail_on_upload=True,
    )
    dcfg = Wave2BDriverConfig(
        session="eigenrhythm-wave2b-err2",
        out_dir=tmp_path / "out",
        stop_on_done=True,
    )
    with pytest.raises(RuntimeError, match="simulated upload error"):
        run_wave2b_colab(SimpleNamespace(), dcfg, dry_run=False, **hooks)
    assert state["stopped_sessions"] == []


# ---------------------------------------------------------------------------
# 4. Live-Mode Forbids Silent Synthetic Fallback & Per-Probe Isolation
# ---------------------------------------------------------------------------


def test_live_mode_forbids_silent_synthetic_fallback(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_data"
    empty_dir.mkdir()
    with pytest.raises(RuntimeError, match="Synthetic fallback is forbidden|Missing"):
        run_probe_a07(device=torch.device("cpu"), data_dir=empty_dir, dry_run=False)
    with pytest.raises(RuntimeError, match="Synthetic fallback is forbidden|Missing"):
        run_probe_a31_a46(device=torch.device("cpu"), data_dir=empty_dir, dry_run=False)
    cfg = make_nano_config(dry_run=True)
    with pytest.raises(RuntimeError, match="strictly forbidden outside `--dry-run`"):
        run_micro_ablation_steps(
            EigenRhythmEncoderV1(cfg),
            cfg,
            steps=1,
            device=torch.device("cpu"),
            dry_run=False,
        )


def test_suite_isolates_live_errors_and_gate_violations_and_pushes_per_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed: list[str] = []

    def fake_push(local_path: Path, **kw: Any) -> dict[str, Any]:
        assert local_path.exists()
        assert kw["repo_id"] == HF_CACHE_REPO
        assert kw["prefix"] == HF_WAVE2B_PREFIX
        pushed.append(str(kw["probe_id"]))
        return {"pushed": True, "remote_path": f"{kw['prefix']}/{kw['run_id']}/{kw['probe_id']}/{local_path.name}"}

    import wave2b_remote_worker as w

    def _boom_gate(**_kw: Any) -> dict[str, Any]:
        raise HardGateViolation("simulated Gate 1 violation")

    monkeypatch.setattr(w, "run_probe_a07", _boom_gate)
    wcfg = WorkerConfig(
        out_dir=tmp_path / "iso_out",
        data_dir=tmp_path / "missing_dir",
        probes=("A07_mert_v2_clap2_ep_alf", "A31_A46_sep_vocal_teachers"),
        steps=2,
        dry_run=False,
        push_hf=True,
        run_id="unit_iso",
    )
    summary = run_wave2b_suite(wcfg, hf_push_fn=fake_push)
    assert summary["probes"]["A07_mert_v2_clap2_ep_alf"]["status"] == "completed"
    assert summary["probes"]["A07_mert_v2_clap2_ep_alf"]["verdict"] == "kill"
    assert "HardGateViolation" in summary["probes"]["A07_mert_v2_clap2_ep_alf"]["reason"]
    assert summary["probes"]["A31_A46_sep_vocal_teachers"]["status"] == "error"
    assert summary["probes"]["A31_A46_sep_vocal_teachers"]["verdict"] == "kill"
    assert pushed == ["A07_mert_v2_clap2_ep_alf", "A31_A46_sep_vocal_teachers", "summary"]


# ---------------------------------------------------------------------------
# 5. All Nano Micro-Ablation Modules + Probe-Specific ML Invariants
# ---------------------------------------------------------------------------


def _assert_module_passes_gate4(model: torch.nn.Module, cfg: Any, *, n_samples: int = 12_000, n_crops: int = 1) -> None:
    model.train()
    audio, targets = _make_synthetic_batch(
        cfg, batch_size=2, n_samples=n_samples, device=torch.device("cpu"), seed=19, n_crops=n_crops
    )
    out = model(audio, return_teacher=True)
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"Non-finite output in {k}"
    loss = _full_head_distill_loss(out, targets)
    assert torch.isfinite(loss)
    model.zero_grad(set_to_none=True)
    loss.backward()
    rep = assert_neural_health(model, max_dead_grad_frac=0.05)
    assert rep["passed"] is True
    assert rep["dead_elem_frac"] < 0.05
    assert rep["unconnected_tensor_frac"] == 0.0


def test_a12_middle_block_looped_conformer_and_loopcd_pass_gate4() -> None:
    cfg = make_nano_config(dry_run=True, with_teacher_heads=True)
    base_10 = EigenRhythmEncoderV1(
        cfg.__class__(**{**cfg.to_dict(), "mrl_dims": tuple(cfg.mrl_dims), "n_layers": 10})
    )
    looped = MiddleBlockLoopedNanoEncoder(cfg, n_entry=2, n_core=3, n_exit=2, n_loops=2, lora_rank=8)
    base_bb = sum(p.numel() for p in base_10.layers.parameters())
    loop_bb = (
        sum(p.numel() for p in looped.entry_layers.parameters())
        + sum(p.numel() for p in looped.core_layers.parameters())
        + sum(p.numel() for p in looped.exit_layers.parameters())
        + sum(p.numel() for p in looped.loop_adapters.parameters())
    )
    assert loop_bb < base_bb
    _assert_module_passes_gate4(looped, cfg)

    proj = LoopCDProjector(in_dim=32, out_dim=32, hidden_dim=64, n_loops=2)
    x = torch.randn(4, 32)
    y = F.normalize(torch.randn(4, 32), dim=-1)
    out_p = proj(x)
    (1.0 - (out_p * y).sum(dim=-1)).mean().backward()
    assert assert_neural_health(proj, max_dead_grad_frac=0.05)["passed"] is True


def test_a15_block_attnres_diffv2_mamba3_honest_backend_and_graceful_skip() -> None:
    cfg = make_nano_config(dry_run=True, with_teacher_heads=True)
    _assert_module_passes_gate4(BlockAttnResNanoEncoder(cfg, block_size=2), cfg)
    _assert_module_passes_gate4(DiffV2NanoEncoder(cfg), cfg)
    m3 = Mamba3NanoEncoder(cfg, chunk_size=8, use_cuda_kernel=False)
    assert m3.uses_cuda_kernel is False
    _assert_module_passes_gate4(m3, cfg)

    res_fb = run_probe_a15(device=torch.device("cpu"), steps=1, dry_run=True, seed=7, strict_mamba_kernel=False)
    assert res_fb["sub_results"]["mamba3"]["uses_cuda_kernel"] is False
    assert res_fb["sub_results"]["mamba3"]["backend"] == "pytorch_chunk_parallel_fallback"

    res_skip = run_probe_a15(device=torch.device("cpu"), steps=1, dry_run=True, seed=7, strict_mamba_kernel=True)
    assert res_skip["sub_results"]["mamba3"]["status"] == "skipped"
    assert res_skip["sub_results"]["mamba3"]["verdict"] == "skip"


def test_a43_32khz_dualres_full_mid_and_energy_mono_safe_and_24khz_skip_guard() -> None:
    cfg = make_nano_config(dry_run=True, with_teacher_heads=True)
    model = Nano32kDualResEncoder(cfg)
    assert isinstance(model.frontend, DualResStereo32kFrontend)
    assert model.cfg.sample_rate == 32_000
    _assert_module_passes_gate4(model, model.cfg, n_samples=16_000)

    # Full mono-safety across mid_long + mid_short + cqt + hpss + energy_feats!
    model.eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(43)
        st = torch.randn((2, 2, 16_000), generator=g) * 0.25
        mono = (0.5 * (st[:, 0:1, :] + st[:, 1:2, :])).expand(-1, 2, -1)
        f_st, _ = model.frontend(st)
        f_mo, _ = model.frontend(mono)
        n_mid = model.frontend.n_mono_safe_mid_channels
        cos = F.cosine_similarity(f_st[:, :n_mid].flatten(1), f_mo[:, :n_mid].flatten(1), dim=-1).mean()
        assert float(cos.item()) >= 0.9999
        assert float(f_mo[:, n_mid:].abs().max().item()) == 0.0

    # Live mode MUST explicitly skip if source pack is <=24 kHz (e.g. wave3_pack)
    with pytest.raises(ProbeSkippedError, match=">=32 kHz"):
        run_probe_a43(
            device=torch.device("cpu"),
            steps=1,
            dry_run=False,
            source_sample_rate=24_000,
        )


def test_a47_5x12s_aggnet_unit_norm_renorm_and_coverage_gate() -> None:
    cfg = make_nano_config(dry_run=True, with_teacher_heads=True)
    model = NanoMultiCropAggNet(cfg, arc_dim=32)
    _assert_module_passes_gate4(model, cfg, n_samples=6_000, n_crops=5)

    # Verify clean multi-crop extraction within 30s (zero artificial silence padding!)
    wav_30s = torch.ones((2, 24_000 * 30), dtype=torch.float32)
    crops = _extract_clean_multi_crops(wav_30s, n_crops=5, crop_samples=24_000 * 12)
    assert crops.shape == (5, 2, 24_000 * 12)
    assert float(crops.min().item()) == 1.0  # zero silent zero-padding!
    assert PROMOTE_THRESHOLDS["A47_5x12s_aggnet"]["max_wall_ratio"] == 2.80

    model.eval()
    with torch.no_grad():
        x = torch.randn(2, 5, 2, 6_000) * 0.2
        out_full = model(x, cov_span_s=torch.full((2, 1), 60.0), return_teacher=True)
        out_prev = model(x[:, :1], cov_span_s=torch.full((2, 1), 30.0), return_teacher=True)
        assert float(out_full["alpha_cov"].mean().item()) > 0.75
        assert float(out_prev["alpha_cov"].mean().item()) < 0.25
        # Verify L2 re-normalization after multi-crop averaging
        for k in ("mulan_emb", "cf_emb", "stream_compact", "clap2_teacher", "mert_teacher_groups", "cf_svd"):
            norms = out_full[k].norm(dim=-1)
            assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), f"{k} norm drifted from 1.0"


def test_a07_ep_alf_scale_invariance_and_zero_leakage_gate1() -> None:
    ep = EfficientProbingPooling(32, n_queries=6)
    alf = AttentiveMultilayerFusion(n_layers=6, d_model=32)
    x = torch.randn(2, 6, 10, 32)
    fused = alf(x)
    k_tok, summ = ep(fused)
    tk = F.normalize(torch.randn_like(k_tok), dim=-1)
    ts = F.normalize(torch.randn_like(summ), dim=-1)
    ((1.0 - (k_tok * tk).sum(-1)).mean() + (1.0 - (summ * ts).sum(-1)).mean()).backward()
    assert assert_neural_health(ep, max_dead_grad_frac=0.05)["passed"] is True
    assert assert_neural_health(alf, max_dead_grad_frac=0.05)["passed"] is True

    # Scale-invariance check: 40x MERT-scale tokens must produce identical EP+ALF outputs (no 1-hot collapse!)
    rng = np.random.default_rng(29)
    raw_1x = rng.standard_normal((24, 6, 10, 32)).astype(np.float32)
    out_1x = apply_ep_alf_frozen_np(raw_1x, n_segments=4)
    out_40x = apply_ep_alf_frozen_np(raw_1x * 40.0, n_segments=4)
    assert np.allclose(out_1x, out_40x, atol=1e-5)

    syn = _make_synthetic_teacher_probe_data(n_tracks=160, dim=32, seed=29)
    tr = syn["train_mask"]
    held = ~tr

    def clean_fit(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        ws = fit_train_only_whitener(data["X"][tr])
        z = apply_whitener(data["X"][tr], ws)
        W = fit_train_only_ridge_probe(z, data["Y"][tr])
        return {"mean": ws["mean"], "W_white": ws["W"], "W_probe": W}

    assert assert_zero_leakage(clean_fit, {"X": syn["cand_emb"], "Y": syn["y_tags"]}, held, atol=1e-5)["passed"] is True
    placebo_ev = evaluate_frozen_embedding_probe(
        cand_emb=syn["base_emb"],
        base_emb=syn["base_emb"],
        train_mask=tr,
        eval_labels=syn["y_tags"],
        seed=29,
    )
    assert placebo_ev["delta_auc"] == 0.0
    assert len(placebo_ev["null_aucs"]) == 3


# ---------------------------------------------------------------------------
# 6. End-to-End CPU `--dry-run` (<15s, Zero Colab, Zero HF)
# ---------------------------------------------------------------------------


def test_end_to_end_dry_run_passes_on_cpu_under_15s(tmp_path: Path) -> None:
    dcfg = Wave2BDriverConfig(
        out_dir=tmp_path / "dry_out",
        run_id="dry_e2e",
        seed=7,
    )
    t0 = time.perf_counter()
    res = run_wave2b_colab(None, dcfg, dry_run=True)
    dt = time.perf_counter() - t0

    assert dt < 15.0, f"--dry-run took {dt:.2f}s (limit < 15s)"
    assert res["dry_run"] is True
    assert res["colab_calls"] == 0
    assert res["hf_uploads"] == 0
    assert res["plan"]["l4_allowed_in_any_round"] is False
    assert res["plan"]["hm_flag"] == "--high-mem"

    smoke = res["smoke_summary"]
    assert set(smoke["probes"].keys()) == set(PROBE_ORDER)
    # A07 reports MERT-v2-30s and MERT-v2-FullSong separately
    a07_sv = smoke["probes"]["A07_mert_v2_clap2_ep_alf"]["sub_verdicts"]
    assert {"MERT_v2_30s_EP_ALF", "MERT_v2_FullSong_EP_ALF", "CLAP2_mid_NaFlex_EP_ALF"} <= set(a07_sv)
    # Nano ablations report honest None for MTT/p6 when real caches absent (never fake stem_active proxy)
    assert smoke["probes"]["A12_looped_conformer_loopcd"]["deltas"]["mtt_probe_auc"] is None
    assert smoke["probes"]["A12_looped_conformer_loopcd"]["deltas"]["p6_probe_ndcg20"] is None
    assert "val_placebo_cosine" in smoke["probes"]["A12_looped_conformer_loopcd"]["metrics"]
    for pid in PROBE_ORDER:
        p = smoke["probes"][pid]
        assert p["status"] == "completed"
        assert p["verdict"] in ("promote", "kill")
        assert p["gates"]["zero_leakage"]["passed"] is True
        probe_file = tmp_path / "dry_out" / f"probe_{pid}.json"
        assert probe_file.exists()
        loaded = json.loads(probe_file.read_text(encoding="utf-8"))
        assert loaded["probe_id"] == pid

    assert (tmp_path / "dry_out" / "wave2b_summary.json").exists()


def test_phase7_v12_remote_schema_and_clap2_sequential_blocks(tmp_path: Path) -> None:
    import soundfile as sf
    import torch.nn as nn
    from wave2b_remote_worker import _find_clap2_blocks, discover_a43_stereo44k_pack

    # 1. Verify actual HF phase7_v12/local_pack schema (bench_train_manifest, _w stems, svd_256/64, clap2_comp/inv)
    pack_dir = tmp_path / "phase7_v12" / "local_pack"
    ckpt_dir = tmp_path / "phase7_v12" / "checkpoints"
    audio_dir = pack_dir / "audio"
    audio_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)

    rng = np.random.default_rng(11)
    manifest = []
    for i in range(6):
        wav = (rng.standard_normal((24_000, 1)) * 0.1).astype(np.float32)
        sf.write(str(audio_dir / f"b{i:06d}_0.wav"), wav, 24_000)
        sf.write(str(audio_dir / f"b{i:06d}_1.wav"), wav, 24_000)
        manifest.append({"local_idx": i, "key": f"track:{i}", "artist_id": i // 2, "chunks": [f"b{i:06d}_0.wav", f"b{i:06d}_1.wav"]})
    (pack_dir / "bench_train_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    np.savez(
        pack_dir / "bench_teachers_core.npz",
        mulan=rng.standard_normal((6, 2, 512)).astype(np.float32),
        clap2_l=rng.standard_normal((6, 2, 960)).astype(np.float32),
        mert_330m=rng.standard_normal((6, 2, 3, 1024)).astype(np.float32),
        stem_active=np.ones((6, 2, 4), dtype=np.bool_),
        dynamics=rng.standard_normal((6, 2, 16)).astype(np.float32),
    )
    np.save(pack_dir / "bench_omar_temporal.npy", rng.standard_normal((6, 2, 6, 3, 1024)).astype(np.float16))
    np.save(pack_dir / "bench_omar_stems_w.npy", rng.standard_normal((6, 2, 4, 3, 1024)).astype(np.float16))
    np.savez(
        pack_dir / "stage2_cf_targets.npz",
        svd_256=rng.standard_normal((6, 256)).astype(np.float32),
        svd_64=rng.standard_normal((6, 64)).astype(np.float32),
        svd_mask=np.ones(6, dtype=np.bool_),
        track_artist_id=np.array([0, 0, 1, 1, 2, 2], dtype=np.int32),
    )
    np.savez(
        ckpt_dir / "whiteners_v12.npz",
        clap2_mean=np.zeros((1, 960), dtype=np.float64),
        clap2_comp=rng.standard_normal((960, 512)).astype(np.float64),
        clap2_inv=np.ones((1, 512), dtype=np.float64),
    )

    ds = Phase7V12ArrayDataset(pack_dir, audio_dir, np.arange(6), chunk_samples=24_000, min_matched=6, concat_chunks=True)
    assert ds.available_teacher_keys() == {
        "cf", "cf_svd", "clap2", "dynamics", "mert_groups", "mulan", "omar_mix", "omar_stems", "stem_active", "trajectory"
    }
    item = ds[0]
    assert item["teachers"]["clap2"].shape == (512,)
    assert item["teachers"]["cf"].shape == (256,)
    assert item["teachers"]["cf_svd"].shape == (64,)
    assert item["teachers"]["trajectory"].shape == (6,)

    # 2. Verify `_find_clap2_blocks` finds 12-layer `nn.Sequential` under `audio.encoder.vit.blocks`
    dummy_clap = nn.Module()
    dummy_clap.audio = nn.Module()
    dummy_clap.audio.encoder = nn.Module()
    dummy_clap.audio.encoder.vit = nn.Module()
    dummy_clap.audio.encoder.vit.blocks = nn.Sequential(*[nn.Identity() for _ in range(12)])
    found_blocks = _find_clap2_blocks(dummy_clap)
    assert found_blocks is dummy_clap.audio.encoder.vit.blocks and len(found_blocks) == 12

    # 3. Verify `discover_a43_stereo44k_pack` detects 44.1 kHz stereo pack
    a43_dir = tmp_path / "wave2b_inputs" / "a43_stereo44k"
    (a43_dir / "audio").mkdir(parents=True)
    np.savez(a43_dir / "a43_teachers.npz", keys=np.array(["c000001"]))
    sf.write(str(a43_dir / "audio" / "c000001.wav"), np.zeros((44_100, 2), dtype=np.float32), 44_100)
    a43_found = discover_a43_stereo44k_pack(tmp_path)
    assert a43_found is not None and a43_found[2] == 44_100
