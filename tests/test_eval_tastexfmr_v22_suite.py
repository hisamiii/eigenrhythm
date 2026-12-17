"""Adversarial mutant & chart smoke tests for `scripts/eval_tastexfmr_v22_suite.py`."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.taste_xfmr.eval_bridge import (
    evaluate_scores_apples_to_apples,
    score_user_histories_with_tastexfmr,
)
from eigenrhythm.taste_xfmr.model import TasteXfmrConfig, UserTasteTransformer
from eigenrhythm.taste_xfmr.train import CatalogAudioStore


def _load_suite_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "eval_tastexfmr_v22_suite.py"
    spec = importlib.util.spec_from_file_location("eval_tastexfmr_v22_suite", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gaussian_noise_store_mutant_and_nan_fail_closed() -> None:
    """Adversarial mutant: Gaussian noise embeddings yield chance-level metrics; NaN fails closed."""
    mod = _load_suite_module()
    n_cat, k = 120, 4
    cfg = TasteXfmrConfig.with_v22_heads("tiny", temporal_k=k, acoustic_mrl_dim=256, include_cf=True)
    model = UserTasteTransformer(cfg).eval()

    rng = np.random.default_rng(7)
    base_store = CatalogAudioStore(
        stream_compact=rng.standard_normal((n_cat, cfg.n_streams, k, cfg.compact_dim)).astype(np.float32),
        trajectory=rng.standard_normal((n_cat, cfg.trajectory_dim)).astype(np.float32),
        dynamics_16=rng.standard_normal((n_cat, cfg.dynamics_dim)).astype(np.float32),
        stem_active=rng.uniform(0.0, 1.0, size=(n_cat, k, cfg.n_stems_gate)).astype(np.float32),
        global_acoustic=rng.standard_normal((n_cat, cfg.global_acoustic_dim)).astype(np.float32),
        acoustic_mrl_emb=rng.standard_normal((n_cat, cfg.acoustic_mrl_dim)).astype(np.float32),
        cf_emb=rng.standard_normal((n_cat, cfg.cf_dim)).astype(np.float32),
    )
    noise_store = mod.make_gaussian_noise_store(base_store, seed=99)
    assert noise_store.stream_compact.shape == base_store.stream_compact.shape
    assert noise_store.cf_emb is not None and noise_store.cf_emb.shape == base_store.cf_emb.shape
    assert not np.allclose(noise_store.stream_compact, base_store.stream_compact)

    arts = np.arange(n_cat, dtype=np.int64) // 2
    n_u = 24
    val_hist = [(np.arange(0, 8, dtype=np.int64), np.ones(8, dtype=np.float32)) for _ in range(n_u)]
    test_hist = [(np.arange(8, 16, dtype=np.int64), np.ones(8, dtype=np.float32)) for _ in range(n_u)]
    val_cm = np.ones((n_u, n_cat), dtype=bool)
    val_cm[:, :8] = False
    test_cm = np.ones((n_u, n_cat), dtype=bool)
    test_cm[:, 8:16] = False
    val_pm = np.zeros((n_u, n_cat), dtype=bool)
    test_pm = np.zeros((n_u, n_cat), dtype=bool)
    for u in range(n_u):
        val_pm[u, 20 + (u * 3) % 80] = True
        test_pm[u, 20 + (u * 5) % 80] = True

    with torch.no_grad():
        val_sc, _ = score_user_histories_with_tastexfmr(model, noise_store, val_hist, hist_len=8, batch_size=8, device="cpu")
        test_sc, _ = score_user_histories_with_tastexfmr(model, noise_store, test_hist, hist_len=8, batch_size=8, device="cpu")
    m = evaluate_scores_apples_to_apples(
        val_scores=val_sc,
        val_pos_mask=val_pm,
        val_cand_mask=val_cm,
        test_scores=test_sc,
        test_pos_mask=test_pm,
        test_cand_mask=test_cm,
        track_artist_id=arts,
    )
    assert not m["nonfinite_logits"]
    assert 0.30 <= m["roc_auc"] <= 0.70

    splits = {"arts": arts, "val_pm": val_pm, "val_cm": val_cm, "test_pm": test_pm, "test_cm": test_cm}
    nan_res = mod.run_nan_fail_closed_mutant(splits)
    assert nan_res["passed"] is True
    assert nan_res["metrics"]["nonfinite_logits"] is True
    assert nan_res["metrics"]["ndcg@20_cap2"] == 0.0
    assert nan_res["metrics"]["roc_auc"] == 0.5


def test_generate_comparison_chart_warm_paper(tmp_path: Path) -> None:
    """Verify comparison chart renders cleanly with warm-paper `#faf9f5` background."""
    mod = _load_suite_module()
    fake = {
        "training": {"sft_best_step": 1500, "sft_best_val_bpp": 2.6088, "dpo_best_step": 200},
        "models": {
            "sft_best": {
                "bench_p6": {"modes": {"0pct_cf": {"ndcg@20_cap2": 0.06}, "s1_cf": {"ndcg@20_cap2": 0.08}}},
                "ug1k": {"modes": {"0pct_cf": {"ndcg@20_peak": 0.04}, "s1_cf": {"ndcg@20_peak": 0.05}}},
            },
            "sft_dpo_best": {
                "bench_p6": {"modes": {"0pct_cf": {"ndcg@20_cap2": 0.055}, "s1_cf": {"ndcg@20_cap2": 0.075}}},
                "ug1k": {"modes": {"0pct_cf": {"ndcg@20_peak": 0.042}, "s1_cf": {"ndcg@20_peak": 0.052}}},
            },
        },
        "mutants": {
            "bench_p6_gaussian_noise_s1_cf": {"ndcg@20_cap2": 0.004},
            "ug1k_gaussian_noise_s1_cf": {"ndcg@20_peak": 0.005},
        },
        "reference_baselines": {
            "bench_p6": {
                "v22_pure_audio_cap2": 0.0414,
                "v22_stage1_inductive_cap2": 0.0976,
                "v22_stage2_best_oof_cap2": 0.1199,
                "w2a_4teacher_cap2": 0.1480,
                "bayes_optimal_lo": 0.3923,
                "bayes_optimal_hi": 0.4763,
            },
            "ug1k": {
                "v22_pure_audio_peak": 0.1280,
                "v22_stage1_inductive_peak": 0.1723,
                "v22_stage2_best_oof_peak": 0.1788,
                "w2a_4teacher_peak": 0.2253,
            },
        },
    }
    out_png = tmp_path / "chart.png"
    mod.generate_comparison_chart(fake, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 10_000


def test_live_neural_health_check_passes(tmp_path: Path) -> None:
    """Verify Gate 4 live backward neural health check passes on a saved checkpoint."""
    from eigenrhythm.taste_xfmr.train import save_taste_checkpoint

    mod = _load_suite_module()
    cfg = TasteXfmrConfig.with_v22_heads("tiny", temporal_k=4, acoustic_mrl_dim=256, include_cf=True)
    model = UserTasteTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = save_taste_checkpoint(tmp_path / "ckpt.pt", model=model, optimizer=opt, step=1)
    health = mod.run_live_neural_health_check(ckpt_path, device="cpu")
    assert health["passed"] is True
    assert health["dead_elem_frac"] < 0.05


def _make_tiny_catalog_and_splits(tmp_path: Path, cfg: TasteXfmrConfig, *, n_cat: int = 80, n_u: int = 16):
    """Build a tiny synthetic native catalog `.npz` and aligned val/test splits on CPU."""
    rng = np.random.default_rng(123)
    k = int(cfg.temporal_k)
    npz_path = tmp_path / "tiny_cat.npz"
    np.savez(
        npz_path,
        stream_compact=rng.standard_normal((n_cat, cfg.n_streams, k, cfg.compact_dim)).astype(np.float32),
        trajectory=rng.standard_normal((n_cat, cfg.trajectory_dim)).astype(np.float32),
        dynamics_16=rng.standard_normal((n_cat, cfg.dynamics_dim)).astype(np.float32),
        stem_active=rng.uniform(0.0, 1.0, size=(n_cat, k, cfg.n_stems_gate)).astype(np.float32),
        global_acoustic=rng.standard_normal((n_cat, cfg.global_acoustic_dim)).astype(np.float32),
        acoustic_mrl_emb=rng.standard_normal((n_cat, cfg.acoustic_mrl_dim)).astype(np.float32),
        cf_emb=rng.standard_normal((n_cat, cfg.cf_dim)).astype(np.float32),
    )
    # Artists with depth 0 (singletons) and depth >= 4 so fallback_to_max_depth works
    arts = np.arange(n_cat, dtype=np.int64)
    arts[n_cat // 2 :] = 10_000 + (np.arange(n_cat - n_cat // 2, dtype=np.int64) // 5)
    val_hist = [(np.arange(0, 6, dtype=np.int64), np.ones(6, dtype=np.float32)) for _ in range(n_u)]
    test_hist = [(np.arange(6, 12, dtype=np.int64), np.ones(6, dtype=np.float32)) for _ in range(n_u)]
    val_cm = np.ones((n_u, n_cat), dtype=bool)
    val_cm[:, :6] = False
    test_cm = np.ones((n_u, n_cat), dtype=bool)
    test_cm[:, 6:12] = False
    val_pm = np.zeros((n_u, n_cat), dtype=bool)
    test_pm = np.zeros((n_u, n_cat), dtype=bool)
    for u in range(n_u):
        val_pm[u, 15 + (u * 3) % (n_cat - 20)] = True
        test_pm[u, 15 + (u * 5) % (n_cat - 20)] = True
    splits = {
        "arts": arts,
        "n_cat": n_cat,
        "pop_prior": np.ones(n_cat, dtype=np.float64),
        "val_hist": val_hist,
        "val_pm": val_pm,
        "val_cm": val_cm,
        "test_hist": test_hist,
        "test_pm": test_pm,
        "test_cm": test_cm,
    }
    return npz_path, splits


@pytest.mark.parametrize("poison_val", [float("nan"), float("inf")])
def test_gaussian_noise_mutant_fails_closed_on_nonfinite_weights(tmp_path: Path, poison_val: float) -> None:
    """Adversarial mutant: NaN- or Inf-poisoned model weights must NEVER pass `run_gaussian_noise_mutant`."""
    mod = _load_suite_module()
    cfg = TasteXfmrConfig.with_v22_heads("tiny", temporal_k=4, acoustic_mrl_dim=256, include_cf=True)
    npz_path, splits = _make_tiny_catalog_and_splits(tmp_path, cfg)
    model = UserTasteTransformer(cfg).eval()
    with torch.no_grad():
        next(model.parameters()).fill_(poison_val)

    res = mod.run_gaussian_noise_mutant(
        model,
        npz_path,
        splits,
        include_cf=True,
        hist_len=6,
        batch_size=8,
        device="cpu",
        use_bf16=False,
        seed=42,
    )
    assert res["passed"] is False
    assert res["nonfinite_logits"] is True
    assert not math.isfinite(float(res["bits_per_play"]))


def test_ug1k_gate3_uses_matching_peak_null_metric(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Gate 3 computes peak null directly when `metric_key='ndcg@20_peak'` (no cap=2 mismatch)."""
    from eigenrhythm.taste_xfmr.train import save_taste_checkpoint

    mod = _load_suite_module()
    cfg = TasteXfmrConfig.with_v22_heads("tiny", temporal_k=4, acoustic_mrl_dim=256, include_cf=True)
    # 800 items puts random-chance NDCG@20 (~0.008) inside the 0.005 +/- 0.02 gate tolerance.
    npz_path, splits = _make_tiny_catalog_and_splits(tmp_path, cfg, n_cat=800, n_u=16)
    model = UserTasteTransformer(cfg).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = save_taste_checkpoint(tmp_path / "ckpt.pt", model=model, optimizer=opt, step=1)

    called_cap2 = False
    orig_cap2 = mod._compute_capped_ranking_metrics

    def _spy_cap2(*a, **kw):
        nonlocal called_cap2
        called_cap2 = True
        return orig_cap2(*a, **kw)

    monkeypatch.setattr(mod, "_compute_capped_ranking_metrics", _spy_cap2)

    # Intentionally omit `null_ndcg@20_cap2_mean` so any stale cap=2 lookup would KeyError.
    res = mod.run_benchmark_hard_gates(
        model,
        ckpt_path,
        npz_path,
        splits,
        mode_metrics={"ndcg@20_peak": 0.25},
        noise_mutant={"ndcg@20_peak": 0.005},
        metric_key="ndcg@20_peak",
        include_cf=True,
        hist_len=6,
        batch_size=8,
        device="cpu",
        use_bf16=False,
        fallback_to_max_depth=True,
    )
    assert called_cap2 is False
    assert "placebo_and_null" in res["gates"]
    assert res["gates"]["placebo_and_null"]["passed"] is True


@pytest.mark.parametrize("fail_kind", ["hard_gate", "mutant"])
def test_main_fails_closed_and_runs_independent_dpo_mutants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_kind: str
) -> None:
    """Verify `main()` writes JSON, runs independent DPO Gaussian noise mutants, and exits 1 on any failure."""
    from eigenrhythm.taste_xfmr.train import save_taste_checkpoint

    mod = _load_suite_module()
    cfg = TasteXfmrConfig.with_v22_heads("tiny", temporal_k=4, acoustic_mrl_dim=256, include_cf=True)
    sft_dir = tmp_path / "sft"
    dpo_dir = tmp_path / "dpo"
    shard_dir = tmp_path / "shards"
    sft_dir.mkdir()
    dpo_dir.mkdir()
    shard_dir.mkdir()

    sft_model = UserTasteTransformer(cfg).eval()
    dpo_model = UserTasteTransformer(cfg).eval()
    opt_s = torch.optim.AdamW(sft_model.parameters(), lr=1e-3)
    opt_d = torch.optim.AdamW(dpo_model.parameters(), lr=1e-3)
    save_taste_checkpoint(sft_dir / "ckpt_best.pt", model=sft_model, optimizer=opt_s, step=1500)
    save_taste_checkpoint(sft_dir / "ckpt_latest.pt", model=sft_model, optimizer=opt_s, step=2500)
    save_taste_checkpoint(dpo_dir / "ckpt_dpo_best.pt", model=dpo_model, optimizer=opt_d, step=100)
    save_taste_checkpoint(dpo_dir / "ckpt_dpo_latest.pt", model=dpo_model, optimizer=opt_d, step=400)

    (sft_dir / "train_summary.json").write_text(
        json.dumps({"steps_completed": 2500, "best_val_bits_per_play": 2.61, "eval_history": []}), encoding="utf-8"
    )
    (dpo_dir / "p9_worker_summary.json").write_text(
        json.dumps({"dpo": {"steps_completed": 400, "best_val_ndcg@20": 0.71, "dpo_cfg": {}, "eval_history": []}}),
        encoding="utf-8",
    )
    (shard_dir / "manifest.json").write_text(json.dumps({"counts": {}, "leakage_audit": {}}), encoding="utf-8")

    p6_npz = tmp_path / "p6.npz"
    ug_npz = tmp_path / "ug1k.npz"
    p6_npz.write_bytes(b"stub")
    ug_npz.write_bytes(b"stub")

    fake_mode = {
        "ndcg@20_cap2": 0.065,
        "ndcg@20_peak": 0.052,
        "roc_auc": 0.80,
        "null_ndcg@20_cap2_mean": 0.004,
    }
    monkeypatch.setattr(
        mod,
        "evaluate_tastexfmr_on_bench_p6",
        lambda *a, **kw: {"benchmark": "bench_p6", "modes": {"0pct_cf": fake_mode, "s1_cf": fake_mode}},
    )
    monkeypatch.setattr(
        mod,
        "evaluate_tastexfmr_on_ug1k",
        lambda *a, **kw: {"benchmark": "ug1k", "modes": {"0pct_cf": fake_mode, "s1_cf": fake_mode}},
    )
    monkeypatch.setattr(mod, "_load_bench_p6_splits", lambda *a, **kw: {"arts": np.zeros(4, dtype=np.int64)})
    monkeypatch.setattr(mod, "_load_ug1k_splits", lambda *a, **kw: {"arts": np.zeros(4, dtype=np.int64)})
    monkeypatch.setattr(mod, "run_nan_fail_closed_mutant", lambda *a, **kw: {"passed": True})
    monkeypatch.setattr(mod, "generate_comparison_chart", lambda results, out_png: out_png.write_bytes(b"png"))

    mutant_model_ids: list[int] = []
    gate_noise_tags: list[tuple[int, str]] = []

    def _fake_noise(model, *a, **kw):
        mutant_model_ids.append(id(model))
        tag = f"noise_for_{id(model)}_seed_{kw.get('seed')}"
        return {
            "passed": (fail_kind != "mutant"),
            "nonfinite_logits": (fail_kind == "mutant"),
            "ndcg@20_cap2": 0.004,
            "ndcg@20_peak": 0.005,
            "roc_auc": 0.50,
            "bits_per_play": 13.0,
            "beats_null": False,
            "tag": tag,
        }

    def _fake_gates(model, *a, **kw):
        gate_noise_tags.append((id(model), kw["noise_mutant"]["tag"]))
        return {"passed": (fail_kind != "hard_gate"), "gates": {}}

    monkeypatch.setattr(mod, "run_gaussian_noise_mutant", _fake_noise)
    monkeypatch.setattr(mod, "run_benchmark_hard_gates", _fake_gates)

    out_json = tmp_path / "out.json"
    out_chart = tmp_path / "out.png"
    argv = [
        "--sft-dir",
        str(sft_dir),
        "--dpo-dir",
        str(dpo_dir),
        "--shard-dir",
        str(shard_dir),
        "--p6-catalog-npz",
        str(p6_npz),
        "--ug1k-catalog-npz",
        str(ug_npz),
        "--output-json",
        str(out_json),
        "--output-chart",
        str(out_chart),
        "--device",
        "cpu",
        "--no-bf16",
    ]
    with pytest.raises(SystemExit) as exc:
        mod.main(argv)
    assert exc.value.code == 1
    assert out_json.is_file()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    if fail_kind == "hard_gate":
        assert saved["all_hard_gates_passed"] is False
    else:
        assert saved["all_mutants_passed"] is False

    # Verify independent SFT and DPO models were each evaluated by run_gaussian_noise_mutant
    assert len(set(mutant_model_ids)) == 2
    # Verify every hard gate call received the noise_mutant computed on THAT same model (never reused SFT->DPO)
    assert len(gate_noise_tags) == 4
    for model_id, noise_tag in gate_noise_tags:
        assert f"noise_for_{model_id}_" in noise_tag
