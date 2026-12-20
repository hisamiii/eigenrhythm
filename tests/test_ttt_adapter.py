"""Unit, causality, mutant, and synthetic recovery tests for `eigenrhythm.taste_xfmr.ttt_adapter`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.taste_xfmr.train import compute_null_safe_ranking_metrics
from eigenrhythm.taste_xfmr.ttt_adapter import (
    MultiViewTrackBank,
    TTTAdapterConfig,
    causal_skip_ortho_steer,
    fit_and_score_user,
    fit_causal_skip_steer,
    fit_ttt_aspect_weights,
    fit_ttt_lowrank_adapter,
    verify_strict_causality_single_user,
)


def _make_random_bank(
    *,
    n_items: int = 240,
    dims: dict[str, int] | None = None,
    include_cf: bool = True,
    seed: int = 42,
) -> MultiViewTrackBank:
    g = torch.Generator(device="cpu").manual_seed(seed)
    view_dims = dims or {"mulan": 32, "clap2": 32, "clap2_l": 48, "mert": 32, "stems": 32, "cf": 32}
    raw = {k: torch.randn((n_items, d), generator=g) for k, d in view_dims.items()}
    return MultiViewTrackBank.from_dict(raw, include_cf=include_cf, device="cpu")


@pytest.mark.parametrize(
    "variant,overrides",
    [
        ("aspect", {"aspect_solver": "ridge"}),
        ("aspect", {"aspect_solver": "logreg"}),
        ("lowrank", {"lowrank_solver": "ridge"}),
        ("lowrank", {"lowrank_solver": "sgd", "lowrank_steps": 3}),
        ("lowrank", {"lowrank_solver": "adam", "lowrank_steps": 3}),
        ("skip", {"skip_alpha": 0.7}),
        ("all", {"aspect_solver": "logreg", "lowrank_solver": "adam", "lowrank_steps": 3, "skip_alpha": 0.7}),
    ],
)
def test_strict_prefix_and_last_valid_skip_causality(variant: str, overrides: dict) -> None:
    """Perturbing t >= T_cut OR flipping skip_mask at t == T_cut - 1 gives exact 0.0 diff."""
    bank = _make_random_bank(n_items=200, seed=11)
    rng = np.random.default_rng(7)
    items = rng.integers(0, bank.n_items, size=30)
    weights = rng.uniform(0.5, 5.0, size=30).astype(np.float32)
    skip_mask = np.zeros(30, dtype=bool)
    skip_mask[[2, 5, 11, 14, 15, 22]] = True  # index 14 is last_valid when cutoff=15
    cfg = TTTAdapterConfig(**overrides)

    diffs = verify_strict_causality_single_user(
        bank,
        items,
        cutoff=15,
        weights=weights,
        skip_mask=skip_mask,
        cfg=cfg,
        variant=variant,  # type: ignore[arg-type]
        seed=99,
    )
    assert all(v == 0.0 for v in diffs.values())


def test_causal_skip_steer_pushes_away_from_skipped_direction_and_exact_noop_without_skips() -> None:
    """Earlier causal skips (t < T_cut - 1) reduce skipped similarity; 0 skips gives exact identity."""
    g = torch.Generator(device="cpu").manual_seed(123)
    d = 32
    n_items = 100
    # Construct two orthogonal axes: e0 (liked), e1 (skipped)
    mat = 0.05 * torch.randn((n_items, d), generator=g)
    # Positive tracks lean strongly along e0 + mild e1 bleed
    for i in range(0, 12):
        mat[i, 0] += 1.0
        mat[i, 1] += 0.6
    # Skipped tracks sit strongly along e1
    for i in range(12, 16):
        mat[i, 1] += 2.0
    bank = MultiViewTrackBank.from_dict({"mulan": mat}, include_cf=False)

    seq = list(range(0, 12)) + [12, 13, 14, 15, 0, 1]
    # All skips strictly < T_cut - 1
    skip_mask = [False] * 12 + [True, True, True, False, False, False]
    cutoff = len(seq)

    cfg = TTTAdapterConfig(skip_alpha=0.85, skip_ridge=0.1, skip_max_rank=2)
    sc_base, st_base = fit_and_score_user(
        bank, bank.views, seq, variant="baseline", cutoff=cutoff, prefix_skip_mask=skip_mask, cfg=cfg
    )
    sc_skip, st_skip = fit_and_score_user(
        bank, bank.views, seq, variant="skip", cutoff=cutoff, prefix_skip_mask=skip_mask, cfg=cfg
    )
    assert st_skip.skip is not None and st_skip.skip.n_causal_skips == 3
    # Score of skipped track 15 (along e1) must drop substantially vs baseline
    assert float(sc_skip[15].item()) < float(sc_base[15].item()) - 0.15
    # Verify exact no-op when no causal skips exist
    empty_skip_state = fit_causal_skip_steer(bank, seq, [False] * len(seq), cutoff=cutoff, cfg=cfg)
    assert empty_skip_state.n_causal_skips == 0
    q_same = causal_skip_ortho_steer(st_base.q_base, empty_skip_state)
    assert float((q_same - st_base.q_base).abs().max().item()) == 0.0
    # Verify flipping ONLY last_valid skip gives exact 0.0 diff vs no-skip
    last_only_mask = [False] * (len(seq) - 1) + [True]
    last_only_state = fit_causal_skip_steer(bank, seq, last_only_mask, cutoff=cutoff, cfg=cfg)
    assert last_only_state.n_causal_skips == 0


def test_zero_percent_cf_isolation_and_prior_masking() -> None:
    """0%-CF mode strips CF completely; massive CF perturbation yields exact 0.0 diff."""
    raw = {
        "mulan": torch.randn((120, 24)),
        "stems": torch.randn((120, 24)),
        "cf": torch.randn((120, 24)),
    }
    raw_cf_mut = {
        "mulan": raw["mulan"].clone(),
        "stems": raw["stems"].clone(),
        "cf": raw["cf"] * 1e6 + 500.0,
    }
    bank_a = MultiViewTrackBank.from_dict(raw, include_cf=False)
    bank_b = MultiViewTrackBank.from_dict(raw_cf_mut, include_cf=False)
    assert "cf" not in bank_a.active_names
    assert "cf" not in bank_b.active_names

    seq = list(range(20))
    cfg = TTTAdapterConfig(aspect_solver="logreg", lowrank_solver="adam", lowrank_steps=3)
    sc_a, st_a = fit_and_score_user(bank_a, bank_a.views, seq, variant="all", cfg=cfg)
    sc_b, st_b = fit_and_score_user(bank_b, bank_b.views, seq, variant="all", cfg=cfg)
    assert float((sc_a - sc_b).abs().max().item()) == 0.0
    assert st_a.aspect is not None and st_b.aspect is not None
    assert float((st_a.aspect.weights - st_b.aspect.weights).abs().max().item()) == 0.0

    # Also verify constructing with include_cf=False rejects manual 'cf' injection
    with pytest.raises(ValueError, match="include_cf=False"):
        MultiViewTrackBank(views={"mulan": raw["mulan"], "cf": raw["cf"]}, include_cf=False)

    # With include_cf=True but prior_weights={"cf": 0.0}, CF weight stays strictly 0.0 after adaptation
    bank_cf = MultiViewTrackBank.from_dict(raw, include_cf=True)
    for solver in ("ridge", "logreg"):
        cfg_zero_cf = TTTAdapterConfig(
            prior_weights={"mulan": 0.5, "stems": 0.5, "cf": 0.0},
            aspect_solver=solver,  # type: ignore[arg-type]
        )
        ast = fit_ttt_aspect_weights(bank_cf, seq, cfg=cfg_zero_cf)
        assert ast.as_dict()["cf"] == 0.0
        assert abs(float(ast.weights.sum().item()) - 1.0) < 1e-5


def test_short_history_shrinkage_and_padding_safety() -> None:
    """0-play, 1-play, and padded users cleanly fall back to global prior with finite outputs."""
    bank = _make_random_bank(n_items=100, seed=55)
    cfg = TTTAdapterConfig(
        aspect_min_transitions=2,
        lowrank_min_transitions=3,
        lowrank_shrinkage_k=10.0,
    )
    w0 = bank.default_prior_weights()

    for seq in ([], [7], [7, -1, 9999]):
        sc, st = fit_and_score_user(bank, bank.views, seq, variant="all", cfg=cfg)
        assert bool(torch.isfinite(sc).all())
        assert st.aspect is not None
        assert float((st.aspect.weights - w0).abs().max().item()) == 0.0
        assert st.lowrank is not None
        assert st.lowrank.shrinkage_alpha == 0.0
        assert float(st.lowrank.diag_delta.abs().max().item()) == 0.0
        assert st.lowrank.B.numel() == 0

    # Shrinkage alpha strictly increases with valid history length
    lr_short = fit_ttt_lowrank_adapter(bank, list(range(6)), cfg=cfg)
    lr_long = fit_ttt_lowrank_adapter(bank, list(range(40)), cfg=cfg)
    assert 0.0 < lr_short.shrinkage_alpha < lr_long.shrinkage_alpha < 1.0


def test_nan_inf_fail_closed_and_gaussian_noise_null_mutant() -> None:
    """Mutant checks: NaN/Inf fail closed; pure Gaussian noise yields ~0.50 AUC."""
    bad = torch.randn((20, 8))
    bad[3, 2] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        MultiViewTrackBank.from_dict({"mulan": bad}, include_cf=False)

    inf_t = torch.randn((20, 8))
    inf_t[1, 0] = float("inf")
    with pytest.raises(ValueError, match="Non-finite"):
        MultiViewTrackBank.from_dict({"mulan": inf_t}, include_cf=False)

    bank = _make_random_bank(n_items=200, dims={"mulan": 16, "stems": 16}, include_cf=False, seed=303)
    rng = np.random.default_rng(303)
    n_u = 40
    scores = np.zeros((n_u, bank.n_items), dtype=np.float32)
    pos_mask = np.zeros((n_u, bank.n_items), dtype=bool)
    cand_mask = np.ones((n_u, bank.n_items), dtype=bool)
    cfg = TTTAdapterConfig(aspect_solver="logreg", lowrank_solver="adam", lowrank_steps=3)
    for u in range(n_u):
        perm = rng.permutation(bank.n_items)
        hist = perm[:20]
        tgt = perm[20:25]
        cand_mask[u, hist] = False
        pos_mask[u, tgt] = True
        sc, _ = fit_and_score_user(bank, bank.views, hist, variant="all", cfg=cfg)
        scores[u] = sc.numpy()
    m = compute_null_safe_ranking_metrics(scores, pos_mask, cand_mask)
    assert 0.35 <= m["roc_auc"] <= 0.65


def test_synthetic_ground_truth_aspect_and_subspace_recovery() -> None:
    """Prove Variants A & B decisively beat global equal-weight scoring on heterogeneous listeners."""
    rng = np.random.default_rng(2026)
    g = torch.Generator(device="cpu").manual_seed(2026)

    n_items = 600
    d = 32
    n_clusters = 6
    n_users_per_group = 16  # half care about stems, half care about mulan

    # Build 2 signal views with independent cluster labels + 2 pure noise views
    stems_centers = torch.nn.functional.normalize(torch.randn((n_clusters, d), generator=g), dim=-1)
    mulan_centers = torch.nn.functional.normalize(torch.randn((n_clusters, d), generator=g), dim=-1)

    item_stem_cls = rng.integers(0, n_clusters, size=n_items)
    item_mulan_cls = rng.integers(0, n_clusters, size=n_items)

    stems_emb = stems_centers[item_stem_cls] + 0.35 * torch.randn((n_items, d), generator=g)
    mulan_emb = mulan_centers[item_mulan_cls] + 0.35 * torch.randn((n_items, d), generator=g)
    clap_noise = torch.randn((n_items, d), generator=g)
    mert_noise = torch.randn((n_items, d), generator=g)

    bank = MultiViewTrackBank.from_dict(
        {"mulan": mulan_emb, "clap2": clap_noise, "mert": mert_noise, "stems": stems_emb},
        include_cf=False,
    )

    n_users = 2 * n_users_per_group
    hists: list[np.ndarray] = []
    pos_mask = np.zeros((n_users, n_items), dtype=bool)
    cand_mask = np.ones((n_users, n_items), dtype=bool)
    dominant_view: list[str] = []

    for u in range(n_users):
        cls_id = u % n_clusters
        if u < n_users_per_group:
            pool = np.flatnonzero(item_stem_cls == cls_id)
            dominant_view.append("stems")
        else:
            pool = np.flatnonzero(item_mulan_cls == cls_id)
            dominant_view.append("mulan")
        rng.shuffle(pool)
        h = pool[:28]
        t = pool[28:40]
        hists.append(h)
        cand_mask[u, h] = False
        pos_mask[u, t] = True

    def _eval_variant(variant: str, **overrides) -> tuple[dict[str, float], float]:
        cfg = TTTAdapterConfig(
            aspect_l2_lambda=0.08,
            aspect_temperature=10.0,
            aspect_steps=24,
            aspect_lr=1.5,
            lowrank_l2_lambda=0.15,
            lowrank_lr=0.2,
            lowrank_steps=3,
            **overrides,
        )
        sc_mat = np.zeros((n_users, n_items), dtype=np.float32)
        dom_w = []
        for u in range(n_users):
            sc, st = fit_and_score_user(bank, bank.views, hists[u], variant=variant, cfg=cfg)  # type: ignore[arg-type]
            sc_mat[u] = sc.numpy()
            if st.aspect is not None:
                dom_w.append(st.aspect.as_dict()[dominant_view[u]])
        metrics = compute_null_safe_ranking_metrics(sc_mat, pos_mask, cand_mask)
        return metrics, float(np.mean(dom_w)) if dom_w else 0.0

    m_base, _ = _eval_variant("baseline")
    m_ridge, w_ridge = _eval_variant("aspect", aspect_solver="ridge")
    m_log, w_log = _eval_variant("aspect", aspect_solver="logreg")
    m_lr_adam, _ = _eval_variant("lowrank", lowrank_solver="adam")
    m_lr_ridge, _ = _eval_variant("lowrank", lowrank_solver="ridge")

    # Equal-weight prior assigns 0.25 to dominant view; Variant A must strongly recover it
    assert w_ridge > 0.60, f"aspect ridge failed to recover dominant view: {w_ridge:.3f}"
    assert w_log > 0.65, f"aspect logreg failed to recover dominant view: {w_log:.3f}"

    # Variants A and B must meaningfully beat global equal-weight baseline on AUC and NDCG@20
    assert m_ridge["roc_auc"] > m_base["roc_auc"] + 0.05
    assert m_log["roc_auc"] > m_base["roc_auc"] + 0.05
    assert m_ridge["ndcg@20"] > m_base["ndcg@20"] + 0.05
    assert m_log["ndcg@20"] > m_base["ndcg@20"] + 0.05
    assert m_lr_adam["roc_auc"] > m_base["roc_auc"] + 0.03
    assert m_lr_ridge["roc_auc"] > m_base["roc_auc"] + 0.03


def test_real_data_ro_smoke_if_available() -> None:
    """Fast read-only smoke test against local v2.3.1 eval embedding cache when present."""
    cache_dir = Path("/home/q/Development/Projects/music-discovery/data/eval_emb_cache")
    matches = sorted(cache_dir.glob("bench_p6_*.npz")) if cache_dir.is_dir() else []
    if not matches:
        pytest.skip("local bench_p6 eval_emb_cache not present")
    npz_path = matches[-1]
    bank = MultiViewTrackBank.from_eval_emb_npz(npz_path, include_cf=False, device="cpu")
    assert "cf" not in bank.active_names
    assert bank.n_items > 1000
    seq = list(range(24))
    skip_mask = [i % 6 == 0 for i in range(24)]
    diffs = verify_strict_causality_single_user(bank, seq, cutoff=16, skip_mask=skip_mask, variant="all")
    assert all(v == 0.0 for v in diffs.values())
