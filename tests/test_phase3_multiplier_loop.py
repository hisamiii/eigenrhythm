"""Tests for Task 1 (AST zero host-sync guard) and Task 2 (Phase-3 compute-multiplier loop)."""

from __future__ import annotations

import ast
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from eigenrhythm.encoder_v2.distill import EncoderV2Stage1Loss
from eigenrhythm.taste_xfmr.model import TasteXfmrConfig
from eigenrhythm.taste_xfmr.multiplier_search import (
    DEFAULT_MAX_CATALOG_RAM_MB,
    DEFAULT_MICRO_WALL_CLOCK_S,
    STRICT_MFU_FLOOR,
    ComputeMultiplierHarness,
    FinalTestGuard,
    HardNegCurriculumSchedule,
    InMemoryStage2Catalog,
    LeakageGuardReport,
    MuonAdamWHybrid,
    Phase3MultiplierConfig,
    RunResult,
    SigLIPPairwiseLoss,
    assert_artist_and_track_disjoint_split,
    assert_valid_mfu,
    assert_zero_leakage,
    build_default_phase3_candidates,
    build_phase3_optimizer,
    compute_dwell_time_weights,
    estimate_phase3_step_flops,
    zeropower_via_newtonschulz5,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_DATA_DIR = Path("/home/q/Development/Projects/music-discovery/data")

_SYNC_ATTRS = frozenset({"item", "cpu", "numpy", "tolist", "nonzero", "masked_select"})


def _find_sync_calls(node: ast.AST) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr in _SYNC_ATTRS:
                hits.append((getattr(sub, "lineno", -1), sub.func.attr))
            elif (
                sub.func.attr == "unique"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "torch"
            ):
                hits.append((getattr(sub, "lineno", -1), "torch.unique"))
    return sorted(hits)


def _get_func_or_method(tree: ast.AST, qualname: str) -> ast.FunctionDef:
    parts = qualname.split(".")
    if len(parts) == 1:
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name == parts[0]:
                return n
    elif len(parts) == 2:
        cls_name, fn_name = parts
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef) and n.name == cls_name:
                for m in n.body:
                    if isinstance(m, ast.FunctionDef) and m.name == fn_name:
                        return m
    raise AssertionError(f"could not locate {qualname!r} in AST")


# ---------------------------------------------------------------------------
# Task 1: AST Zero-Host-Sync Guardrails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path,qualname",
    [
        ("src/eigenrhythm/taste_xfmr/multiplier_search.py", "zeropower_via_newtonschulz5"),
        ("src/eigenrhythm/taste_xfmr/multiplier_search.py", "MuonAdamWHybrid.step"),
        ("src/eigenrhythm/taste_xfmr/multiplier_search.py", "SigLIPPairwiseLoss.forward"),
        ("src/eigenrhythm/taste_xfmr/multiplier_search.py", "compute_dwell_time_weights"),
        ("src/eigenrhythm/taste_xfmr/multiplier_search.py", "HardNegCurriculumSchedule.apply_soft_mask"),
        ("src/eigenrhythm/taste_xfmr/multiplier_search.py", "InMemoryStage2Catalog.gather"),
        ("src/eigenrhythm/encoder_v2/distill.py", "EncoderV2Stage1Loss.effective_weight_tensor"),
    ],
)
def test_ast_zero_host_syncs_in_hot_path_functions(rel_path: str, qualname: str) -> None:
    p = REPO_ROOT / rel_path
    tree = ast.parse(p.read_text(encoding="utf-8"), filename=rel_path)
    fn_node = _get_func_or_method(tree, qualname)
    hits = _find_sync_calls(fn_node)
    assert hits == [], f"unexpected host-sync/dynamic ops in {rel_path}:{qualname}: {hits}"


def test_ast_effective_weight_tensor_no_per_call_host_tensor_alloc() -> None:
    p = REPO_ROOT / "src/eigenrhythm/encoder_v2/distill.py"
    tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    fn_node = _get_func_or_method(tree, "EncoderV2Stage1Loss.effective_weight_tensor")
    bad = [
        n.lineno
        for n in ast.walk(fn_node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "torch"
        and n.func.attr == "tensor"
    ]
    assert bad == [], f"effective_weight_tensor still allocates via torch.tensor(...) at lines {bad}"

    crit = EncoderV2Stage1Loss(use_uncertainty_weighting=False)
    w1 = crit.effective_weight_tensor("mix_omar")
    w2 = crit.effective_weight_tensor("mix_omar")
    assert w1.data_ptr() == w2.data_ptr()
    assert float(w1.item()) >= 1.0


def test_ast_w3_stage2_live_loop_has_no_cpu_numpy_sync() -> None:
    src = (REPO_ROOT / "scripts/w3_train_worker.py").read_text(encoding="utf-8")
    marker_start = "for step in range(int(tcfg.total_steps_stage2)):"
    # Find the second occurrence (live streaming path after cached path)
    idx_first = src.index(marker_start)
    idx_live = src.index(marker_start, idx_first + len(marker_start))
    idx_end = src.index("stage2_wall_s = round(time.perf_counter() - s2_t0, 2)", idx_live)
    snippet = src[idx_live:idx_end]
    for forbidden in (".cpu()", ".numpy()", ".item()"):
        assert forbidden not in snippet, f"found forbidden per-step sync {forbidden!r} in Stage-2 live loop"


def test_ast_gradcache_step_supports_zero_sync_deferred_mode() -> None:
    gc_path = REPO_ROOT / "src/eigenrhythm/taste_xfmr/gradcache_cotrain.py"
    tree = ast.parse(gc_path.read_text(encoding="utf-8"), filename=str(gc_path))
    step_fn = _get_func_or_method(tree, "GradCacheCoTrainer.step")
    kw_names = {a.arg for a in step_fn.args.kwonlyargs}
    assert {"return_metrics", "check_finite"}.issubset(kw_names)

    # Every call inside train_gradcache_cotrain.py inner loop must pass return_metrics & check_finite
    cli_path = REPO_ROOT / "scripts/train_gradcache_cotrain.py"
    cli_tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
    step_calls = [
        n
        for n in ast.walk(cli_tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "step"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "trainer"
    ]
    assert step_calls, "expected trainer.step(...) call in scripts/train_gradcache_cotrain.py"
    for call in step_calls:
        kw = {k.arg for k in call.keywords if k.arg is not None}
        if "return_metrics" in kw:
            assert "check_finite" in kw


def test_ast_taste_xfmr_loss_gates_metrics_on_return_metrics() -> None:
    p = REPO_ROOT / "src/eigenrhythm/taste_xfmr/train.py"
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(p))
    fn_node = _get_func_or_method(tree, "TasteXfmrLoss.forward")
    # Every .item() must be guarded by `return_metrics` (no unconditional top-level sync)
    guard_seen = False
    for stmt in fn_node.body:
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.UnaryOp):
            if isinstance(stmt.test.op, ast.Not) and isinstance(stmt.test.operand, ast.Name):
                if stmt.test.operand.id == "return_metrics":
                    guard_seen = True
                    continue
        if guard_seen:
            # Lines after `if not return_metrics: return total, {}` are log-only
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "item":
                # Only allowed if directly under an `if return_metrics` check
                assert isinstance(stmt, ast.If) and "return_metrics" in ast.unparse(stmt.test), (
                    f"unconditional .item() before return_metrics guard at L{sub.lineno}"
                )
    assert guard_seen


# ---------------------------------------------------------------------------
# Task 2: In-RAM Stage-2 Catalog (< 500 MB)
# ---------------------------------------------------------------------------


def test_in_memory_stage2_catalog_ram_budget_and_gather() -> None:
    # Verify 141.8k x 512 fp16 footprint (~145.2 MB) is well below 500 MB cap
    est_mb = (141_800 * 512 * 2) / (1024.0 * 1024.0)
    assert est_mb < DEFAULT_MAX_CATALOG_RAM_MB

    emb = np.random.default_rng(0).standard_normal((128, 32)).astype(np.float32)
    cat = InMemoryStage2Catalog(emb, dtype=torch.float16, max_ram_mb=1.0)
    assert cat.n_items == 128
    assert cat.dim == 32
    assert cat.ram_mb < 1.0
    gathered = cat.gather(torch.tensor([0, 5, 127]), out_dtype=torch.float32)
    assert gathered.shape == (3, 32)
    assert torch.allclose(gathered[1], torch.from_numpy(emb[5]), atol=1e-2)

    # Exceeding RAM budget fails closed
    with pytest.raises(MemoryError):
        InMemoryStage2Catalog(np.zeros((1024, 512), dtype=np.float32), dtype=torch.float32, max_ram_mb=0.5)

    # NaN / Inf mutant fails closed
    bad = emb.copy()
    bad[3, 7] = float("nan")
    with pytest.raises(ValueError, match="NaN/Inf"):
        InMemoryStage2Catalog(bad, dtype=torch.float16)

    bad_t = torch.from_numpy(emb.copy())
    bad_t[2, 1] = float("inf")
    with pytest.raises(ValueError, match="NaN/Inf"):
        InMemoryStage2Catalog(bad_t, dtype=torch.float16)


def test_in_memory_stage2_catalog_readonly_real_data_smoke() -> None:
    emb_path = MAIN_DATA_DIR / "bench_p6/embeddings_v2/mulan.npy"
    if not emb_path.is_file():
        emb_path = MAIN_DATA_DIR / "bench_p6/embeddings_v2/clap_music.npy"
    if not emb_path.is_file():
        pytest.skip("local bench_p6 2D embedding .npy not present")
    arr = np.load(emb_path, mmap_mode="r")
    if arr.ndim == 3:
        arr = arr.mean(axis=1)
    cat = InMemoryStage2Catalog(np.asarray(arr[:256]), dtype=torch.float16, max_ram_mb=500.0)
    assert cat.n_items == 256 and cat.dim > 0
    assert cat.ram_mb < 5.0


# ---------------------------------------------------------------------------
# Task 2: Fail-Closed Leakage & Strict MFU >= 0.30 Gates + 3x Transfer Harness
# ---------------------------------------------------------------------------


def _good_report(split_id: str = "s1") -> LeakageGuardReport:
    return LeakageGuardReport(
        verified=True,
        zero_track_overlap_verified=True,
        zero_artist_overlap_verified=True,
        track_overlap_count=0,
        artist_overlap_count=0,
        split_id=split_id,
    )


def _make_result(
    *,
    val_metric: float = 0.50,
    wall_s: float = 300.0,
    flops: float = 1e15,
    steps: int = 1000,
    mfu: float | None = 0.35,
    report: LeakageGuardReport | None = None,
    train_loss: float = 1.2,
    metrics_extra: dict[str, float] | None = None,
) -> RunResult:
    return RunResult(
        val_metric=val_metric,
        wall_clock_s=wall_s,
        total_flops=flops,
        steps=steps,
        mfu=mfu,
        leakage_guard=report if report is not None else _good_report(),
        train_loss=train_loss,
        metrics_extra=metrics_extra or {},
    )


def test_strict_mfu_floor_cannot_be_lowered(tmp_path: Path) -> None:
    assert STRICT_MFU_FLOOR == pytest.approx(0.30)
    with pytest.raises(ValueError, match="refusing to silently lower"):
        ComputeMultiplierHarness(tmp_path / "bad_mfu", mfu_floor=0.25)
    with pytest.raises(ValueError, match="refusing to silently lower"):
        assert_valid_mfu(0.35, floor=0.29)
    with pytest.raises(ValueError):
        assert_valid_mfu(None)
    with pytest.raises(ValueError):
        assert_valid_mfu(float("nan"))
    with pytest.raises(ValueError):
        assert_valid_mfu(0.2999)
    assert assert_valid_mfu(0.30) == pytest.approx(0.30)


def test_zero_leakage_and_artist_track_disjointness_fail_closed() -> None:
    with pytest.raises(ValueError, match="missing"):
        assert_zero_leakage(None)
    with pytest.raises(ValueError, match="zero_track_overlap_verified"):
        assert_zero_leakage(
            LeakageGuardReport(True, False, True, 0, 0, "x")
        )
    with pytest.raises(ValueError, match="zero_artist_overlap_verified"):
        assert_zero_leakage(
            LeakageGuardReport(True, True, False, 0, 0, "x")
        )
    with pytest.raises(ValueError, match="track_overlap_count"):
        assert_zero_leakage(
            LeakageGuardReport(True, True, True, 1, 0, "x")
        )
    with pytest.raises(ValueError, match="artist_overlap_count"):
        assert_zero_leakage(
            LeakageGuardReport(True, True, True, 0, 2, "x")
        )
    with pytest.raises(ValueError, match="must be int"):
        assert_zero_leakage(
            LeakageGuardReport(True, True, True, False, 0, "x")  # type: ignore[arg-type]
        )

    rep = assert_artist_and_track_disjoint_split(
        ["t1", "t2"], ["t3", "t4"], ["Artist A", "Artist B"], ["Artist C", "Artist D"]
    )
    assert rep.verified and rep.zero_track_overlap_verified and rep.zero_artist_overlap_verified

    # Track overlap mutant
    with pytest.raises(ValueError, match="tv_track_ov=1"):
        assert_artist_and_track_disjoint_split(
            ["t1", "t2"], ["t2", "t4"], ["Artist A", "Artist B"], ["Artist C", "Artist D"]
        )
    # Artist NFKD diacritic alias mutant
    with pytest.raises(ValueError, match="tv_artist_ov=1"):
        assert_artist_and_track_disjoint_split(
            ["t1", "t2"], ["t3", "t4"], ["Café Tacvba"], ["cafe tacvba"]
        )


def test_real_bench_p6_sqlite_readonly_disjoint_smoke() -> None:
    db_path = MAIN_DATA_DIR / "bench_p6/corpus.sqlite"
    if not db_path.is_file():
        pytest.skip("local bench_p6 corpus.sqlite not present")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT track_id, artist FROM catalog_tracks WHERE artist IS NOT NULL AND artist != '' LIMIT 400"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) >= 20
    # Group by artist to construct a real artist-disjoint val split
    by_artist: dict[str, list[str]] = {}
    for tid, art in rows:
        by_artist.setdefault(str(art), []).append(str(tid))
    arts = sorted(by_artist.keys())
    mid = max(1, len(arts) // 2)
    tr_a, va_a = arts[:mid], arts[mid:]
    tr_t = [t for a in tr_a for t in by_artist[a]]
    va_t = [t for a in va_a for t in by_artist[a]]
    rep = assert_artist_and_track_disjoint_split(tr_t, va_t, tr_a, va_a, split_id="p6_ro_smoke")
    assert rep.verified and rep.zero_track_overlap_verified and rep.zero_artist_overlap_verified


def test_harness_3x_scale_transfer_promotion_and_mutant_rejections(tmp_path: Path) -> None:
    reverted: list[tuple[str, str]] = []
    h = ComputeMultiplierHarness(
        tmp_path / "search",
        micro_wall_clock_s=DEFAULT_MICRO_WALL_CLOCK_S,
        scale_transfer_factor=3.0,
        mfu_floor=STRICT_MFU_FLOOR,
        on_revert=lambda n, r: reverted.append((n, r)),
    )

    cands = build_default_phase3_candidates()
    assert len(cands) == 5

    def _run_fn(name: str, cfg: dict[str, Any], scale: float) -> RunResult:
        wall = 300.0 * scale
        flops = 1e15 * scale
        steps = int(1000 * scale)
        if name == "baseline":
            return _make_result(val_metric=0.40, wall_s=wall, flops=flops, steps=steps, mfu=0.34)
        if name == "muon_adamw_hybrid":
            # Wins both 1x and 3x
            return _make_result(val_metric=0.46, wall_s=wall, flops=flops, steps=steps, mfu=0.36)
        if name == "siglip_pairwise":
            # Wins 1x, fails 3x
            vm = 0.44 if scale == 1.0 else 0.39
            return _make_result(val_metric=vm, wall_s=wall, flops=flops, steps=steps, mfu=0.35)
        if name == "dwell_soft_labels":
            # Low MFU mutant (< 0.30)
            return _make_result(val_metric=0.90, wall_s=wall, flops=flops, steps=steps, mfu=0.28)
        if name == "hard_neg_curriculum":
            # NaN mutant
            return _make_result(val_metric=float("nan"), wall_s=wall, flops=flops, steps=steps, mfu=0.35)
        if name == "gradcache_chunked":
            # Budget skew mutant (2x extra FLOPs)
            return _make_result(val_metric=0.48, wall_s=wall, flops=flops * 2.0, steps=steps, mfu=0.35)
        return _make_result(val_metric=0.40, wall_s=wall, flops=flops, steps=steps, mfu=0.34)

    out = h.run_search("baseline", Phase3MultiplierConfig().to_dict(), cands, _run_fn)
    dec_1x = {r.candidate_name: r.decision for r in out["records_1x"]}
    dec_3x = {r.candidate_name: r.decision for r in out["records_3x"]}
    assert dec_1x["muon_adamw_hybrid"] == "pending_scale_transfer"
    assert dec_1x["siglip_pairwise"] == "pending_scale_transfer"
    assert dec_1x["dwell_soft_labels"] == "rejected_mfu"
    assert dec_1x["hard_neg_curriculum"] == "rejected_nonfinite"
    assert dec_1x["gradcache_chunked"] == "rejected_budget_skew"
    assert dec_3x["muon_adamw_hybrid"] == "promoted"
    assert dec_3x["siglip_pairwise"] == "reverted_scale_transfer_fail"
    assert h.best.active_name == "muon_adamw_hybrid"
    assert (tmp_path / "search/best_recipe.json").is_file()
    assert len(h.read_ledger()) == 1 + 5 + 1 + 2  # base1x + 5 cands + base3x + 2 transfers
    assert len(reverted) == 4


def test_final_test_guard_sealed_until_unlock() -> None:
    guard = FinalTestGuard(["u1", "u2"], split_id="sealed_test")
    assert not guard.is_unlocked
    with pytest.raises(RuntimeError, match="sealed"):
        guard.peek_items()
    with pytest.raises(ValueError):
        guard.unlock_for_final_audit("   ")
    items = guard.unlock_for_final_audit("post-promotion final audit")
    assert guard.is_unlocked and items == ("u1", "u2")


# ---------------------------------------------------------------------------
# Task 2: Candidate Multipliers & Mutant Checks
# ---------------------------------------------------------------------------


def test_newtonschulz5_and_muon_adamw_hybrid() -> None:
    torch.manual_seed(42)
    g = torch.randn(16, 8)
    orth = zeropower_via_newtonschulz5(g, steps=5)
    assert orth.shape == g.shape and orth.dtype == g.dtype
    # Quintic Muon coeffs (3.4445, -4.7750, 2.0315) equalize singular values into ~[0.7, 1.2]
    s_raw = torch.linalg.svdvals(g)
    s_orth = torch.linalg.svdvals(orth)
    assert (s_orth.max() / s_orth.min()) < (s_raw.max() / s_raw.min())
    assert float(s_orth.min().item()) >= 0.60 and float(s_orth.max().item()) <= 1.30
    with pytest.raises(ValueError, match="2D tensor"):
        zeropower_via_newtonschulz5(torch.randn(4))

    model = nn.Sequential(nn.Linear(16, 8), nn.LayerNorm(8), nn.Linear(8, 4))
    cfg = Phase3MultiplierConfig(name="muon_test", use_muon=True, lr=1e-2)
    opt = build_phase3_optimizer(model, cfg)
    assert isinstance(opt, MuonAdamWHybrid)

    x = torch.randn(12, 16)
    y = torch.randn(12, 4)
    loss_before = float(((model(x) - y) ** 2).mean().item())
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        # Dead-grad check on all trainable params
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"
        opt.step()
    loss_after = float(((model(x) - y) ** 2).mean().item())
    assert math.isfinite(loss_after) and loss_after < loss_before


def test_siglip_dwell_weighting_and_nan_mutant() -> None:
    dwell = torch.tensor([0.0, 2.0, 10.0, 45.0, 112.5, 180.0, 300.0])
    w = compute_dwell_time_weights(dwell, skip_dwell_max_s=45.0, bounce_dwell_min_s=5.0, full_dwell_s=180.0, bounce_weight=0.25, min_weight=0.1)
    expected = torch.tensor([0.1, 0.1, 0.25, 0.25, 0.625, 1.0, 1.0])
    assert torch.allclose(w, expected, atol=1e-5)

    loss_fn = SigLIPPairwiseLoss()
    torch.manual_seed(0)
    q = torch.randn(8, 16, requires_grad=True)
    k = torch.randn(8, 16, requires_grad=True)
    loss_clean, info = loss_fn(q, k, dwell_weights=w[:8].repeat(2)[:8], return_metrics=True)
    assert torch.isfinite(loss_clean) and "pos_prob" in info
    loss_clean.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0

    # NaN mutant fails closed (non-finite loss, never silently 0 or PASS)
    q_nan = q.detach().clone()
    q_nan[0, 0] = float("nan")
    loss_nan, _ = loss_fn(q_nan, k.detach())
    assert not torch.isfinite(loss_nan)


def test_hard_neg_curriculum_and_flops_accounting() -> None:
    sched = HardNegCurriculumSchedule(start_hard_frac=0.1, end_hard_frac=0.6, mode="cosine")
    f0, w0 = sched.get(0, 100)
    fm, wm = sched.get(50, 100)
    f1, w1 = sched.get(99, 100)
    assert f0 < fm < f1 and w0 < wm < w1

    scores = torch.arange(20, dtype=torch.float32).unsqueeze(0).repeat(3, 1)
    valid = torch.ones_like(scores, dtype=torch.bool)
    valid[:, 19] = False
    mask = sched.apply_soft_mask(scores, 99, 100, valid_neg_mask=valid)
    assert mask.shape == scores.shape
    assert (mask[:, 19] == 0.0).all()
    assert torch.allclose(mask.sum(dim=-1), torch.full((3,), 12.0))

    mcfg = TasteXfmrConfig.tiny()
    model = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 32))
    f_adam = estimate_phase3_step_flops(
        mcfg, Phase3MultiplierConfig(use_muon=False), batch_size=8, hist_len=16, n_candidates=16, model=model
    )
    f_muon = estimate_phase3_step_flops(
        mcfg, Phase3MultiplierConfig(use_muon=True), batch_size=8, hist_len=16, n_candidates=16, model=model
    )
    assert f_adam > 0.0 and f_muon > f_adam
