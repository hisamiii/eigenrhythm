"""Adversarial mutant & chart smoke tests for `scripts/eval_tastexfmr_v22_suite.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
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
