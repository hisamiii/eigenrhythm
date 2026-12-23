"""Wave-7 gate-integrity adversarial regression tests (p0-2, p0-3, p0-4, p1-5). CPU, deterministic, $0 CU.

Covers the wave-7 audit findings patched in this worktree:
- p0-2: online ug1k gate must FAIL CLOSED when the item bank is stale (not merely emit telemetry).
- p0-3: bundle provenance is strict always (no warning-only bypass, no stale-key shadowing, resume pinned).
- p0-4: refresh_item_bank rejects any raw-vs-whitened ZCA mode change instead of silently flipping.
- p1-5: allow-only ZCA fitting excludes held-out ARTIST SIBLINGS as well as target tracks (train + eval).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.audio_hstu.config import AudioHSTUConfig
from eigenrhythm.audio_hstu.model import AudioHSTUColBERT
from eigenrhythm.encoder_v3.config import EncoderV3Config
from eigenrhythm.encoder_v3.model import EncoderV3ChunkAggNet

PROV_KEYS = ("v3_init_sha256", "source_ckpt_sha256", "ckpt_sha256")
VALID_SHA256 = "0123456789abcdef" * 4


def _write_bundle(
    path: Path,
    *,
    n: int,
    u: int,
    lf: int,
    ls: int,
    d_aspect: int,
    n_aspects: int = 8,
    n_arc: int = 4,
    dyn_dim: int = 16,
    arts: np.ndarray | None = None,
    target_idx: np.ndarray | None = None,
    provenance: dict[str, str] | None = None,
    aspect_zca_enabled: bool = False,
    asp: np.ndarray | None = None,
    seed: int = 0,
    extra: dict[str, np.ndarray] | None = None,
) -> Path:
    """Write a self-contained online-ug1k bundle npz (mirrors the w2_er_04 fixture shape)."""
    rng = np.random.default_rng(seed)
    if asp is None:
        asp = rng.standard_normal((n, n_aspects, d_aspect)).astype(np.float32)
        asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
    if arts is None:
        arts = np.arange(n, dtype=np.int64)
    if target_idx is None:
        target_idx = np.arange(u, dtype=np.int64) % n
    kwargs: dict[str, np.ndarray] = dict(
        aspects=asp,
        arc_tokens=rng.standard_normal((n, n_arc, d_aspect)).astype(np.float32),
        dynamics_16=rng.standard_normal((n, dyn_dim)).astype(np.float32),
        arts=np.asarray(arts),
        h_idx=np.zeros((u, lf), dtype=np.int64),
        h_mask=np.ones((u, lf), dtype=bool),
        h_tier=np.ones((u, lf), dtype=np.int64),
        h_dt=np.zeros((u, lf), dtype=np.float32),
        h_sess=np.zeros((u, lf), dtype=np.int64),
        h_plays=np.ones((u, lf), dtype=np.float32),
        h_comp=np.ones((u, lf), dtype=np.float32),
        s_idx=np.zeros((u, ls), dtype=np.int64),
        s_plays=np.ones((u, ls), dtype=np.float32),
        s_sticky=np.zeros((u, ls), dtype=np.float32),
        s_mask=np.ones((u, ls), dtype=bool),
        pool_ptr=np.arange(0, 2 * (u + 1), 2, dtype=np.int64),
        pool_idx=np.tile(np.arange(min(n, 2), dtype=np.int64), u),
        target_ptr=np.arange(0, u + 1, dtype=np.int64),
        target_idx=np.asarray(target_idx),
    )
    if aspect_zca_enabled:
        kwargs["aspect_zca_enabled"] = np.array(True)
    for k, v in (provenance or {}).items():
        assert k in PROV_KEYS
        kwargs[k] = np.array(v)
    kwargs.update(extra or {})
    np.savez(path, **kwargs)
    return path


# ---------------------------------------------------------------------------
# p0-3: strict provenance (no warning-only bypass, no stale-key shadowing)
# ---------------------------------------------------------------------------


def test_p03_missing_provenance_with_expected_sha_fails_closed(tmp_path: Path) -> None:
    """Wave-7 p0-3: missing provenance + expected sha must RAISE (old code only printed a warning)."""
    import train_731_v6e1 as tr

    npz_p = _write_bundle(tmp_path / "b.npz", n=8, u=2, lf=4, ls=4, d_aspect=16)
    with pytest.raises(ValueError, match="no provenance metadata"):
        tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="e861b2eab679927cfa36fe256e9deb1969b0468ad0744d61064f9d188333aec6")


def test_p03_mismatched_sha_fails_closed(tmp_path: Path) -> None:
    import train_731_v6e1 as tr

    npz_p = _write_bundle(
        tmp_path / "b.npz", n=8, u=2, lf=4, ls=4, d_aspect=16, provenance={"v3_init_sha256": "e861b2eab679927cfa36fe256e9deb1969b0468ad0744d61064f9d188333aec6"}
    )
    with pytest.raises(ValueError, match="provenance mismatch"):
        tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="11773c436328905af3515b45cc71b934fa8f8499f71abdaa06fd4311f98cebde")


def test_p03_matching_sha_constructs(tmp_path: Path) -> None:
    import train_731_v6e1 as tr

    npz_p = _write_bundle(
        tmp_path / "b.npz", n=8, u=2, lf=4, ls=4, d_aspect=16, provenance={"v3_init_sha256": "e861b2eab679927cfa36fe256e9deb1969b0468ad0744d61064f9d188333aec6"}
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="e861b2eab679927cfa36fe256e9deb1969b0468ad0744d61064f9d188333aec6")
    assert ev.npz_provenance_sha256 == "e861b2eab679927cfa36fe256e9deb1969b0468ad0744d61064f9d188333aec6"
    assert ev.npz_provenance_keys == {"v3_init_sha256": "e861b2eab679927cfa36fe256e9deb1969b0468ad0744d61064f9d188333aec6"}


def test_p03_conflicting_keys_never_shadow(tmp_path: Path) -> None:
    """Wave-7 p0-3: a stale v3_init key must never shadow a fresh source_ckpt key (old first-present scan)."""
    import train_731_v6e1 as tr

    npz_p = _write_bundle(
        tmp_path / "b.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=16,
        provenance={"v3_init_sha256": "95bd1d7308475369bb5fb89d5b6e76c98c91309236323df5f51fb9c56dc32143", "source_ckpt_sha256": "a77bb7cad9b9841616c6e318d3a83fac0b2a18001608bf63c2f9be84141a14b4"},
    )
    # Old code took the FIRST present key (stale v3_init): expected=fresh would mismatch-raise with the
    # wrong message, and expected=stale would PASS VACUOUSLY. Both must now raise on the conflict itself.
    with pytest.raises(ValueError, match="CONFLICTING provenance"):
        tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="a77bb7cad9b9841616c6e318d3a83fac0b2a18001608bf63c2f9be84141a14b4")
    with pytest.raises(ValueError, match="CONFLICTING provenance"):
        tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="95bd1d7308475369bb5fb89d5b6e76c98c91309236323df5f51fb9c56dc32143")
    with pytest.raises(ValueError, match="CONFLICTING provenance"):
        tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4)


def test_p03_same_value_in_multiple_keys_is_not_a_conflict(tmp_path: Path) -> None:
    import train_731_v6e1 as tr

    npz_p = _write_bundle(
        tmp_path / "b.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=16,
        provenance={"v3_init_sha256": "b0b5fd067861e4f43444de910c0ad77e5d584feb7dba17ed39a22b1292f4f3f1", "ckpt_sha256": "b0b5fd067861e4f43444de910c0ad77e5d584feb7dba17ed39a22b1292f4f3f1"},
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="b0b5fd067861e4f43444de910c0ad77e5d584feb7dba17ed39a22b1292f4f3f1")
    assert ev.npz_provenance_sha256 == "b0b5fd067861e4f43444de910c0ad77e5d584feb7dba17ed39a22b1292f4f3f1"
    assert set(ev.npz_provenance_keys) == {"v3_init_sha256", "ckpt_sha256"}


def test_p03_no_expected_sha_and_no_provenance_fails_closed(tmp_path: Path) -> None:
    """Wave-7 p0-3: with nothing verifiable at all, strict mode must raise (old code stayed silent)."""
    import train_731_v6e1 as tr

    npz_p = _write_bundle(tmp_path / "b.npz", n=8, u=2, lf=4, ls=4, d_aspect=16)
    with pytest.raises(ValueError, match="unverifiable"):
        tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4)


def test_p03_self_described_provenance_without_external_pin_fails_closed(tmp_path: Path) -> None:
    """A bundle's self-declared hash is not external verification, even when it is well formed."""
    import train_731_v6e1 as tr

    npz_p = _write_bundle(
        tmp_path / "b.npz", n=8, u=2, lf=4, ls=4, d_aspect=16, provenance={"source_ckpt_sha256": "3d4cddf091f39e54d8cca65dc03394afa97cdef900c0708a663e7f90e9333014"}
    )
    with pytest.raises(ValueError, match="no external expected sha256"):
        tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4)


@pytest.mark.parametrize("bad_pin", ["abc123", "g" * 64, "1" * 63, "1" * 65])
def test_p03_malformed_bundle_and_expected_pins_fail_closed(tmp_path: Path, bad_pin: str) -> None:
    """Both sides of a pin comparison must independently be exactly 64 hex characters."""
    import train_731_v6e1 as tr

    bad_bundle = _write_bundle(
        tmp_path / "bad_bundle.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=16,
        provenance={"v3_init_sha256": bad_pin},
    )
    with pytest.raises(ValueError, match="64 hexadecimal"):
        tr.OnlineUG1kEvaluator(bad_bundle, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256=bad_pin)
    with pytest.raises(ValueError, match="64 hexadecimal"):
        tr.OnlineUG1kEvaluator(bad_bundle, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256=VALID_SHA256)

    valid_bundle = _write_bundle(
        tmp_path / "valid_bundle.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=16,
        provenance={"v3_init_sha256": VALID_SHA256},
    )
    with pytest.raises(ValueError, match="64 hexadecimal"):
        tr.OnlineUG1kEvaluator(valid_bundle, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256=bad_pin)


def test_p03_sha256_pins_are_normalized_lowercase(tmp_path: Path) -> None:
    import train_731_v6e1 as tr

    for index, (bundle_pin, expected_pin) in enumerate(
        ((VALID_SHA256.upper(), VALID_SHA256), (VALID_SHA256, VALID_SHA256.upper()))
    ):
        npz_p = _write_bundle(
            tmp_path / f"normalized_{index}.npz",
            n=8,
            u=2,
            lf=4,
            ls=4,
            d_aspect=16,
            provenance={"v3_init_sha256": bundle_pin},
        )
        ev = tr.OnlineUG1kEvaluator(
            npz_p,
            n_users=2,
            l_fast=4,
            l_slow=4,
            expected_v3_init_sha256=expected_pin,
        )
        assert ev.npz_provenance_sha256 == VALID_SHA256
        assert ev.npz_provenance_keys == {"v3_init_sha256": VALID_SHA256}


# ---------------------------------------------------------------------------
# p0-2: stale item bank must fail the gate closed
# ---------------------------------------------------------------------------


def test_p02_guard_helper_fail_closed_unit() -> None:
    """Unit-level clause isolation incl. NaN/Inf mutants (NaN/Inf must never PASS)."""
    import train_731_v6e1 as tr

    healthy = {"xcorr": 0.10, "g_eff": 8.0, "aspect_cos_max": 0.10, "live_pr_ok": True, "mean_ndcg": 0.20, "min_ndcg_gate": 0.0}
    assert tr._online_ug1k_guard_ok(**healthy, bank_stale=False) is True
    # p0-2 regression: a stale bank never passes even when every geometric clause is healthy
    assert tr._online_ug1k_guard_ok(**healthy, bank_stale=True) is False
    # unhealthy geometry still fails
    assert tr._online_ug1k_guard_ok(**{**healthy, "xcorr": 0.50}, bank_stale=False) is False
    assert tr._online_ug1k_guard_ok(**{**healthy, "g_eff": 1.0}, bank_stale=False) is False
    assert tr._online_ug1k_guard_ok(**{**healthy, "aspect_cos_max": 0.50}, bank_stale=False) is False
    assert tr._online_ug1k_guard_ok(**{**healthy, "live_pr_ok": False}, bank_stale=False) is False
    assert tr._online_ug1k_guard_ok(**{**healthy, "mean_ndcg": 0.01, "min_ndcg_gate": 0.15}, bank_stale=False) is False
    # NaN mutants fail closed
    for key in ("xcorr", "g_eff", "aspect_cos_max", "mean_ndcg", "min_ndcg_gate"):
        assert tr._online_ug1k_guard_ok(**{**healthy, key: float("nan")}, bank_stale=False) is False, key
    # Inf mutants fail closed (g_eff=inf would otherwise satisfy g_eff >= 5.0!)
    for key in ("xcorr", "g_eff", "aspect_cos_max", "mean_ndcg"):
        assert tr._online_ug1k_guard_ok(**{**healthy, key: float("inf")}, bank_stale=False) is False, key


def test_p02_stale_bank_flips_guard_integration(tmp_path: Path) -> None:
    """Integration A/B: identical inputs; only the stale bank differs -> guard must flip PASS -> FAIL."""
    import train_731_v6e1 as tr

    torch.manual_seed(7021)
    rng = np.random.default_rng(7021)
    n, u, da = 64, 6, 32
    asp = rng.standard_normal((n, 8, da)).astype(np.float32)
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
    arc = rng.standard_normal((n, 4, da)).astype(np.float32)
    arc /= np.maximum(np.linalg.norm(arc, axis=-1, keepdims=True), 1e-6)
    # diverse per-user histories (mirrors the audit7_p0_2 fixture; identical histories would force xcorr=1.0)
    h_idx = rng.integers(0, n, size=(u, 8), dtype=np.int64)
    npz_p = _write_bundle(
        tmp_path / "b.npz",
        n=n,
        u=u,
        lf=8,
        ls=8,
        d_aspect=da,
        asp=asp,
        provenance={"v3_init_sha256": "e8c6119e16488d75702d4cca492d06d289e2c787b3017d2a11fb39360923150f"},
        seed=7021,
        extra={
            "arc_tokens": arc,
            "h_idx": h_idx,
            "s_idx": h_idx.copy(),
            "pool_ptr": np.arange(0, (u + 1) * n, n, dtype=np.int64),
            "pool_idx": np.tile(np.arange(n, dtype=np.int64), u),
            "target_ptr": np.arange(0, u + 1, dtype=np.int64),
            "target_idx": np.arange(u, dtype=np.int64),
        },
    )

    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=u, l_fast=8, l_slow=8, expected_v3_init_sha256="e8c6119e16488d75702d4cca492d06d289e2c787b3017d2a11fb39360923150f")
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=da, aspect_gate_floor=0.55)).eval()
    hstu.configure_item_projection_trainable(False, reset_to_identity=True)
    enc = EncoderV3ChunkAggNet(EncoderV3Config.tiny()).eval()
    live_healthy = F.normalize(torch.randn(32, 8, da), dim=-1)

    # Baseline: no live encoder -> frozen npz bank is by design, NOT stale.
    m_ok = ev.evaluate(hstu, torch.device("cpu"), live_aspects=live_healthy)
    assert m_ok["ug1k_bank_stale"] == 0.0
    assert m_ok["collapse_guard_pass"] == 1.0, f"healthy baseline must pass: {m_ok}"

    # Mutant: live encoder present but the bundle has no refresh windows -> bank is STALE.
    m_stale = ev.evaluate(hstu, torch.device("cpu"), encoder=enc, live_aspects=live_healthy)
    assert m_stale["ug1k_bank_stale"] == 1.0
    assert m_stale["ug1k_bank_refreshed"] == 0.0
    assert m_stale["collapse_guard_pass"] == 0.0, f"stale bank must fail closed: {m_stale}"
    # every other metric is bit-identical: the ONLY thing that changed is the stale clause
    for k in ("ug1k_cold_ndcg@20", "ug1k_roc_auc", "ug1k_xuser_score_corr", "ug1k_g_u_eff", "ug1k_aspect_cos_max"):
        assert m_stale[k] == m_ok[k], k


# ---------------------------------------------------------------------------
# p0-4: refresh_item_bank rejects raw-vs-whitened ZCA mode changes
# ---------------------------------------------------------------------------


def _tiny_enc_and_windows(n: int) -> tuple[EncoderV3ChunkAggNet, dict[str, torch.Tensor]]:
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    g = torch.Generator().manual_seed(0)
    bw = {
        "window_feats": torch.randn(n, enc_cfg.max_windows, 240, 36, generator=g),
        "window_aux": torch.randn(n, enc_cfg.max_windows, 36, 4, generator=g),
        "window_mask": torch.ones(n, enc_cfg.max_windows, dtype=torch.bool),
    }
    return enc, bw


def test_p04_raw_init_then_whitened_refresh_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """p0-4 mutant 1: raw bank (mode none) + live encoder with baked ZCA -> refresh must RAISE."""
    import train_731_v6e1 as tr

    enc, bw = _tiny_enc_and_windows(8)
    npz_p = _write_bundle(
        tmp_path / "b.npz", n=8, u=2, lf=4, ls=4, d_aspect=32, provenance={"v3_init_sha256": "661be6fd6785067adadb9085a857a4fa880b12b346e6fb5a73fcf31baf176803"}
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="661be6fd6785067adadb9085a857a4fa880b12b346e6fb5a73fcf31baf176803")
    assert ev.aspect_zca_mode == "none"
    monkeypatch.setattr(enc, "has_aspect_zca", lambda: True)
    with pytest.raises(ValueError, match="ZCA mode change"):
        ev.refresh_item_bank(enc, window_feats=bw["window_feats"], window_aux=bw["window_aux"], window_mask=bw["window_mask"])
    assert ev.bank_refresh_count == 0  # fail BEFORE touching the bank


def test_p04_whitened_init_then_raw_refresh_raises(tmp_path: Path) -> None:
    """p0-4 mutant 2 (reverse flip): npz-baked whitened bank + plain encoder, no saved state -> RAISE."""
    import train_731_v6e1 as tr

    enc, bw = _tiny_enc_and_windows(8)
    npz_p = _write_bundle(
        tmp_path / "b.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=32,
        provenance={"v3_init_sha256": "30c990f667662639a1f5334cc7c87e027b0fcaf93155623a2a1aed15c72ec907"},
        aspect_zca_enabled=True,
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="30c990f667662639a1f5334cc7c87e027b0fcaf93155623a2a1aed15c72ec907")
    assert ev.aspect_zca_mode == "npz_baked"
    with pytest.raises(ValueError, match="ZCA mode change"):
        ev.refresh_item_bank(enc, window_feats=bw["window_feats"], window_aux=bw["window_aux"], window_mask=bw["window_mask"])
    assert ev.bank_refresh_count == 0


def test_p04_consistent_raw_refresh_ok(tmp_path: Path) -> None:
    """p0-4 happy path: raw init + plain encoder (no zca anywhere) -> refresh allowed."""
    import train_731_v6e1 as tr

    enc, bw = _tiny_enc_and_windows(8)
    npz_p = _write_bundle(
        tmp_path / "b.npz", n=8, u=2, lf=4, ls=4, d_aspect=32, provenance={"v3_init_sha256": "cbefd6a3726706c70e4070816e5b7cb5ca8e141b8c92038d9f8197a50ccce435"}
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="cbefd6a3726706c70e4070816e5b7cb5ca8e141b8c92038d9f8197a50ccce435")
    ev.refresh_item_bank(enc, window_feats=bw["window_feats"], window_aux=bw["window_aux"], window_mask=bw["window_mask"])
    assert ev.bank_refresh_count == 1
    assert np.all(np.isfinite(ev.cat_asp))


def test_p04_consistent_whitened_refresh_ok_with_state_parity(tmp_path: Path) -> None:
    """p0-4 happy path: train_aspect_zca_state init + same saved state at refresh -> allowed + exact parity."""
    import train_731_v6e1 as tr

    enc, bw = _tiny_enc_and_windows(8)
    rng = np.random.default_rng(5)
    tr_asp = rng.standard_normal((64, 8, 32)).astype(np.float32)
    tr_asp /= np.maximum(np.linalg.norm(tr_asp, axis=-1, keepdims=True), 1e-6)
    mu_tr, mat_tr = tr.fit_aspect_p01_zca(tr_asp, eps_ratio=0.02)
    zca_state = {"mu": torch.from_numpy(mu_tr), "mat": torch.from_numpy(mat_tr), "enabled": True}
    npz_p = _write_bundle(
        tmp_path / "b.npz", n=8, u=2, lf=4, ls=4, d_aspect=32, provenance={"v3_init_sha256": "1184a0692b069cc92226c4b94064537d718523f49128bc8ab622747fb70a4eac"}
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, aspect_zca_state=zca_state, expected_v3_init_sha256="1184a0692b069cc92226c4b94064537d718523f49128bc8ab622747fb70a4eac")
    assert ev.aspect_zca_mode == "train_aspect_zca_state"
    ev.refresh_item_bank(enc, window_feats=bw["window_feats"], window_aux=bw["window_aux"], window_mask=bw["window_mask"])
    assert ev.bank_refresh_count == 1
    # exact parity: refresh output == normalize(live aspects) whitened with the SAME saved state
    with torch.no_grad():
        out = enc.forward_windows(
            bw["window_feats"], bw["window_aux"], bw["window_mask"], include_cf=True, zero_taste_direct=False, return_teacher_preds=False
        )
    live = out["aspects"].detach().float().cpu().numpy()
    live /= np.maximum(np.linalg.norm(live, axis=-1, keepdims=True), 1e-6)
    expected = tr.apply_aspect_p01_zca(live, mu_tr, mat_tr)
    np.testing.assert_allclose(ev.cat_asp, expected, atol=1e-5)


def _fit_tiny_zca(seed: int, n: int = 64, m: int = 8, da: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Fit a deterministic tiny P0-1 ZCA transform for refresh-identity tests."""
    import train_731_v6e1 as tr

    rng = np.random.default_rng(seed)
    asp = rng.standard_normal((n, m, da)).astype(np.float32)
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
    return tr.fit_aspect_p01_zca(asp, eps_ratio=0.02)


def test_p04_whitened_to_whitened_unverifiable_identity_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """p0-4 follow-up (cat2 residual gap): npz_baked init WITHOUT transform material +
    encoder-baked refresh are BOTH whitened, but transform identity is unverifiable.
    Previously this passed silently (test enshrined the fail-open); now must RAISE."""
    import train_731_v6e1 as tr

    enc, bw = _tiny_enc_and_windows(8)
    npz_p = _write_bundle(
        tmp_path / "b.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=32,
        provenance={"v3_init_sha256": "ad877a1d9050651a7b3e0aeb9ce363af942ad486ce71444ea327791ca7c70b85"},
        aspect_zca_enabled=True,
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="ad877a1d9050651a7b3e0aeb9ce363af942ad486ce71444ea327791ca7c70b85")
    assert ev.aspect_zca_mode == "npz_baked"
    assert ev._bank_zca_fingerprint is None  # bundle carries no zca material
    monkeypatch.setattr(enc, "has_aspect_zca", lambda: True)
    with pytest.raises(ValueError, match="transform identity"):
        ev.refresh_item_bank(enc, window_feats=bw["window_feats"], window_aux=bw["window_aux"], window_mask=bw["window_mask"])
    assert ev.bank_refresh_count == 0  # fail BEFORE touching the bank


def test_p04_whitened_to_whitened_matching_transform_allowed(tmp_path: Path) -> None:
    """p0-4 follow-up happy path: npz_baked bundle carrying zca_mu/zca_mat + encoder baked
    with the SAME transform -> fingerprints match -> refresh allowed."""
    import train_731_v6e1 as tr

    enc, bw = _tiny_enc_and_windows(8)
    mu, mat = _fit_tiny_zca(11)
    enc.set_aspect_zca(torch.from_numpy(mu), torch.from_numpy(mat))
    assert enc.has_aspect_zca()
    npz_p = _write_bundle(
        tmp_path / "b.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=32,
        provenance={"v3_init_sha256": "ad877a1d9050651a7b3e0aeb9ce363af942ad486ce71444ea327791ca7c70b85"},
        aspect_zca_enabled=True,
        extra={"zca_mu": mu, "zca_mat": mat},
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="ad877a1d9050651a7b3e0aeb9ce363af942ad486ce71444ea327791ca7c70b85")
    assert ev.aspect_zca_mode == "npz_baked"
    assert ev._bank_zca_fingerprint == tr.zca_transform_fingerprint(mu, mat)
    ev.refresh_item_bank(enc, window_feats=bw["window_feats"], window_aux=bw["window_aux"], window_mask=bw["window_mask"])
    assert ev.bank_refresh_count == 1
    assert np.all(np.isfinite(ev.cat_asp))


def test_p04_whitened_to_whitened_mismatched_transform_raises(tmp_path: Path) -> None:
    """p0-4 follow-up mutant: bundle baked with transform A, live encoder baked with a
    DIFFERENT transform B (both whitened) -> fingerprints differ -> must RAISE."""
    import train_731_v6e1 as tr

    enc, bw = _tiny_enc_and_windows(8)
    mu_a, mat_a = _fit_tiny_zca(11)
    mu_b, mat_b = _fit_tiny_zca(22)
    assert tr.zca_transform_fingerprint(mu_a, mat_a) != tr.zca_transform_fingerprint(mu_b, mat_b)
    enc.set_aspect_zca(torch.from_numpy(mu_b), torch.from_numpy(mat_b))
    npz_p = _write_bundle(
        tmp_path / "b.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=32,
        provenance={"v3_init_sha256": "ad877a1d9050651a7b3e0aeb9ce363af942ad486ce71444ea327791ca7c70b85"},
        aspect_zca_enabled=True,
        extra={"zca_mu": mu_a, "zca_mat": mat_a},
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256="ad877a1d9050651a7b3e0aeb9ce363af942ad486ce71444ea327791ca7c70b85")
    with pytest.raises(ValueError, match="transform identity"):
        ev.refresh_item_bank(enc, window_feats=bw["window_feats"], window_aux=bw["window_aux"], window_mask=bw["window_mask"])
    assert ev.bank_refresh_count == 0


def test_p04_stored_fingerprint_key_match_allowed_and_mismatch_raises(tmp_path: Path) -> None:
    """p0-4 follow-up: bundle carrying ONLY zca_transform_sha256 (no mu/mat) is verified
    against the encoder's baked transform; match allowed, mismatch raises."""
    import train_731_v6e1 as tr

    enc, bw = _tiny_enc_and_windows(8)
    mu_a, mat_a = _fit_tiny_zca(11)
    mu_b, mat_b = _fit_tiny_zca(22)
    fp_a = tr.zca_transform_fingerprint(mu_a, mat_a)
    enc.set_aspect_zca(torch.from_numpy(mu_a), torch.from_numpy(mat_a))
    sha = "ad877a1d9050651a7b3e0aeb9ce363af942ad486ce71444ea327791ca7c70b85"

    npz_ok = _write_bundle(
        tmp_path / "ok.npz", n=8, u=2, lf=4, ls=4, d_aspect=32,
        provenance={"v3_init_sha256": sha}, aspect_zca_enabled=True,
        extra={"zca_transform_sha256": np.asarray(fp_a)},
    )
    ev_ok = tr.OnlineUG1kEvaluator(npz_ok, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256=sha)
    assert ev_ok._bank_zca_fingerprint == fp_a
    ev_ok.refresh_item_bank(enc, window_feats=bw["window_feats"], window_aux=bw["window_aux"], window_mask=bw["window_mask"])
    assert ev_ok.bank_refresh_count == 1

    # mutant: stored fingerprint of a DIFFERENT transform than the encoder's baked one
    enc_b, bw_b = _tiny_enc_and_windows(8)
    enc_b.set_aspect_zca(torch.from_numpy(mu_b), torch.from_numpy(mat_b))
    npz_bad = _write_bundle(
        tmp_path / "bad.npz", n=8, u=2, lf=4, ls=4, d_aspect=32,
        provenance={"v3_init_sha256": sha}, aspect_zca_enabled=True,
        extra={"zca_transform_sha256": np.asarray(fp_a)},
    )
    ev_bad = tr.OnlineUG1kEvaluator(npz_bad, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256=sha)
    with pytest.raises(ValueError, match="transform identity"):
        ev_bad.refresh_item_bank(enc_b, window_feats=bw_b["window_feats"], window_aux=bw_b["window_aux"], window_mask=bw_b["window_mask"])
    assert ev_bad.bank_refresh_count == 0


def test_p04_malformed_stored_fingerprint_fails_closed_at_load(tmp_path: Path) -> None:
    """p0-4 follow-up: a malformed zca_transform_sha256 in the bundle fails closed at load."""
    import train_731_v6e1 as tr

    sha = "ad877a1d9050651a7b3e0aeb9ce363af942ad486ce71444ea327791ca7c70b85"
    npz_p = _write_bundle(
        tmp_path / "b.npz", n=8, u=2, lf=4, ls=4, d_aspect=32,
        provenance={"v3_init_sha256": sha}, aspect_zca_enabled=True,
        extra={"zca_transform_sha256": np.asarray("not-a-valid-hash")},
    )
    with pytest.raises(ValueError, match="64 hexadecimal"):
        tr.OnlineUG1kEvaluator(npz_p, n_users=2, l_fast=4, l_slow=4, expected_v3_init_sha256=sha)


def test_p04_state_init_vs_encoder_baked_transform_identity(tmp_path: Path) -> None:
    """p0-4 follow-up: train_aspect_zca_state init (saved state A applied to a raw bundle)
    vs an encoder-baked refresh: same transform A allowed, different transform B raises."""
    import train_731_v6e1 as tr

    sha = "1184a0692b069cc92226c4b94064537d718523f49128bc8ab622747fb70a4eac"
    mu_a, mat_a = _fit_tiny_zca(11)
    mu_b, mat_b = _fit_tiny_zca(22)
    zca_state = {"mu": torch.from_numpy(mu_a), "mat": torch.from_numpy(mat_a), "enabled": True}

    # same transform on both sides -> allowed
    enc_ok, bw_ok = _tiny_enc_and_windows(8)
    enc_ok.set_aspect_zca(torch.from_numpy(mu_a), torch.from_numpy(mat_a))
    npz_ok = _write_bundle(tmp_path / "ok.npz", n=8, u=2, lf=4, ls=4, d_aspect=32, provenance={"v3_init_sha256": sha})
    ev_ok = tr.OnlineUG1kEvaluator(npz_ok, n_users=2, l_fast=4, l_slow=4, aspect_zca_state=zca_state, expected_v3_init_sha256=sha)
    assert ev_ok.aspect_zca_mode == "train_aspect_zca_state"
    ev_ok.refresh_item_bank(enc_ok, window_feats=bw_ok["window_feats"], window_aux=bw_ok["window_aux"], window_mask=bw_ok["window_mask"])
    assert ev_ok.bank_refresh_count == 1

    # different transform on the refresh side -> must RAISE (both sides whitened)
    enc_bad, bw_bad = _tiny_enc_and_windows(8)
    enc_bad.set_aspect_zca(torch.from_numpy(mu_b), torch.from_numpy(mat_b))
    npz_bad = _write_bundle(tmp_path / "bad.npz", n=8, u=2, lf=4, ls=4, d_aspect=32, provenance={"v3_init_sha256": sha})
    ev_bad = tr.OnlineUG1kEvaluator(npz_bad, n_users=2, l_fast=4, l_slow=4, aspect_zca_state=zca_state, expected_v3_init_sha256=sha)
    with pytest.raises(ValueError, match="transform identity"):
        ev_bad.refresh_item_bank(enc_bad, window_feats=bw_bad["window_feats"], window_aux=bw_bad["window_aux"], window_mask=bw_bad["window_mask"])
    assert ev_bad.bank_refresh_count == 0


def test_zca_transform_fingerprint_helpers() -> None:
    """f1/p0-4 follow-up: fingerprint is deterministic, layout/dtype invariant, and fail-closed."""
    import torch

    from eigenrhythm.encoder_v3.zca import normalize_zca_fingerprint, zca_transform_fingerprint

    rng = np.random.default_rng(0)
    mu = rng.standard_normal((8, 32)).astype(np.float32)
    mat = rng.standard_normal((8, 32, 32)).astype(np.float32)
    fp = zca_transform_fingerprint(mu, mat)
    assert len(fp) == 64 and fp == fp.lower()
    # dtype / memory-layout invariance (canonicalized to C-contiguous float32)
    assert zca_transform_fingerprint(mu.astype(np.float64), mat.astype(np.float64)) == fp
    assert zca_transform_fingerprint(np.asfortranarray(mu), np.asfortranarray(mat)) == fp
    assert zca_transform_fingerprint(torch.from_numpy(mu), torch.from_numpy(mat)) == fp
    # different values -> different fingerprint
    mu2 = mu.copy()
    mu2[0, 0] += 1.0
    assert zca_transform_fingerprint(mu2, mat) != fp
    # shape mismatch and non-finite values fail closed
    with pytest.raises(ValueError, match="shape"):
        zca_transform_fingerprint(mu, mat[:, :16, :16])
    bad = mu.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        zca_transform_fingerprint(bad, mat)
    # stored-fingerprint normalization validates format, fail closed on malformed
    assert normalize_zca_fingerprint(fp.upper()) == fp
    for bad_fp in ("", "abc", "g" * 64, 123, None):
        with pytest.raises(ValueError, match="64 hexadecimal"):
            normalize_zca_fingerprint(bad_fp)


# ---------------------------------------------------------------------------
# p1-5: allow-only ZCA fit excludes held-out ARTIST SIBLINGS (train + eval paths)
# ---------------------------------------------------------------------------


def test_p15_train_allow_only_excludes_artist_siblings(tmp_path: Path) -> None:
    """Training path: sibling rows (same artist as a target) must not enter the allow-only ZCA fit."""
    import train_731_v6e1 as tr

    rng = np.random.default_rng(13)
    n, u, da = 20, 2, 16
    asp = rng.standard_normal((n, 8, da)).astype(np.float32)
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-8)
    # 5 artists x 4 tracks; user targets are track 4 (artist 1) and track 8 (artist 2)
    arts = np.repeat(np.arange(5, dtype=np.int64), 4)
    # outlier on track 5: artist-1 SIBLING of target track 4, but NOT itself a target
    asp[5] = 100.0
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-8)
    npz_p = _write_bundle(
        tmp_path / "b.npz",
        n=n,
        u=u,
        lf=4,
        ls=4,
        d_aspect=da,
        asp=asp,
        arts=arts,
        target_idx=np.array([4, 8], dtype=np.int64),
        provenance={"v3_init_sha256": "466aa16fd5054d4a4d496d5d2f42726f642a45739fd2d59fcc9b32f3441c4e61"},
        seed=13,
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=u, l_fast=4, l_slow=4, apply_p01_zca=True, expected_v3_init_sha256="466aa16fd5054d4a4d496d5d2f42726f642a45739fd2d59fcc9b32f3441c4e61")
    assert ev.aspect_zca_mode == "allow_only_p01_zca"
    # allowed rows = everything except artists {1, 2} (targets 4, 8 AND their siblings 5-7, 9-11)
    allowed = np.array([0, 1, 2, 3, 12, 13, 14, 15, 16, 17, 18, 19], dtype=np.int64)
    mu_ref, mat_ref = tr.fit_aspect_p01_zca(asp, eps_ratio=0.02, fit_indices=allowed)
    expected = tr.apply_aspect_p01_zca(asp, mu_ref, mat_ref)
    np.testing.assert_allclose(ev.cat_asp, expected, atol=1e-5)
    # mutant bites: the OLD target-only mask (exclude {4, 8} only) gives a DIFFERENT (poisoned) fit
    old_idx = np.array([i for i in range(n) if i not in (4, 8)], dtype=np.int64)
    mu_old, mat_old = tr.fit_aspect_p01_zca(asp, eps_ratio=0.02, fit_indices=old_idx)
    expected_old = tr.apply_aspect_p01_zca(asp, mu_old, mat_old)
    assert not np.allclose(ev.cat_asp, expected_old, atol=1e-5), "sibling outlier must change the old fit"


def test_p15_train_allow_only_nan_inf_mutants(tmp_path: Path) -> None:
    """NaN/Inf on EXCLUDED sibling rows must not poison the fit; NaN/Inf on ALLOWED rows must fail closed."""
    import train_731_v6e1 as tr

    rng = np.random.default_rng(21)
    n, u, da = 20, 2, 16
    arts = np.repeat(np.arange(5, dtype=np.int64), 4)
    allowed = np.array([0, 1, 2, 3, 12, 13, 14, 15, 16, 17, 18, 19], dtype=np.int64)

    def _asp_with(mut_row: int, value: float) -> np.ndarray:
        asp = rng.standard_normal((n, 8, da)).astype(np.float32)
        asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-8)
        asp[mut_row] = value  # post-normalization injection; NaN/Inf survive the evaluator's re-normalization
        return asp

    # NaN on excluded sibling row 5 (artist 1, sibling of target 4): fit stays clean on allowed rows
    asp_nan_excl = _asp_with(5, np.nan)
    npz_p = _write_bundle(
        tmp_path / "b_nan_excl.npz",
        n=n, u=u, lf=4, ls=4, d_aspect=da, asp=asp_nan_excl, arts=arts,
        target_idx=np.array([4, 8], dtype=np.int64), provenance={"v3_init_sha256": "01926c99a538d9c4c4a9ecf7fe43826e1cf3b93529897c7c7a45ba76fc8fd7f8"}, seed=21,
    )
    ev = tr.OnlineUG1kEvaluator(npz_p, n_users=u, l_fast=4, l_slow=4, apply_p01_zca=True, expected_v3_init_sha256="01926c99a538d9c4c4a9ecf7fe43826e1cf3b93529897c7c7a45ba76fc8fd7f8")
    with np.load(npz_p) as z:
        asp_loaded = np.asarray(z["aspects"], dtype=np.float32)
    with np.errstate(invalid="ignore"):
        asp_loaded = asp_loaded / np.maximum(np.linalg.norm(asp_loaded, axis=-1, keepdims=True), 1e-6)
    mu_ref, mat_ref = tr.fit_aspect_p01_zca(asp_loaded, eps_ratio=0.02, fit_indices=allowed)
    expected = tr.apply_aspect_p01_zca(asp_loaded, mu_ref, mat_ref)
    assert np.all(np.isfinite(ev.cat_asp[allowed]))
    np.testing.assert_allclose(ev.cat_asp[allowed], expected[allowed], atol=1e-5)

    # NaN on an ALLOWED row -> fit must fail closed
    asp_nan_allow = _asp_with(0, np.nan)
    npz_bad = _write_bundle(
        tmp_path / "b_nan_allow.npz",
        n=n, u=u, lf=4, ls=4, d_aspect=da, asp=asp_nan_allow, arts=arts,
        target_idx=np.array([4, 8], dtype=np.int64), provenance={"v3_init_sha256": "7ea63e41c52449b0ae6af7e9b80cd5e7c8f8d2f0963645744284f6e1ab5ba5c2"}, seed=22,
    )
    with pytest.raises(ValueError, match="NaN/Inf"):
        tr.OnlineUG1kEvaluator(npz_bad, n_users=u, l_fast=4, l_slow=4, apply_p01_zca=True, expected_v3_init_sha256="7ea63e41c52449b0ae6af7e9b80cd5e7c8f8d2f0963645744284f6e1ab5ba5c2")

    # Inf on an ALLOWED row -> fit must fail closed
    asp_inf_allow = _asp_with(1, np.inf)
    npz_bad2 = _write_bundle(
        tmp_path / "b_inf_allow.npz",
        n=n, u=u, lf=4, ls=4, d_aspect=da, asp=asp_inf_allow, arts=arts,
        target_idx=np.array([4, 8], dtype=np.int64), provenance={"v3_init_sha256": "d6e68ef2a0c115da016e60b552ed427311809fa6c505132ca08d46e9e5a4909e"}, seed=23,
    )
    with pytest.raises(ValueError, match="NaN/Inf"):
        tr.OnlineUG1kEvaluator(npz_bad2, n_users=u, l_fast=4, l_slow=4, apply_p01_zca=True, expected_v3_init_sha256="d6e68ef2a0c115da016e60b552ed427311809fa6c505132ca08d46e9e5a4909e")


def test_p15_eval_allow_mask_excludes_artist_siblings_bench_p6() -> None:
    """Eval path (bench_p6): mask excludes test tracks AND all tracks sharing their artists."""
    import eval_731_v3_hstu as ev731

    arts = np.repeat(np.arange(5, dtype=np.int64), 2)  # [0,0,1,1,2,2,3,3,4,4]
    mask = ev731.build_eval_allow_mask(
        10, suite="bench_p6", eval_users=[{"c_test_tracks": [2]}], track_artist_ids=arts
    )
    # track 2 (artist 1) held out -> tracks 2 AND 3 (artist-1 sibling) excluded
    np.testing.assert_array_equal(mask, np.array([1, 1, 0, 0, 1, 1, 1, 1, 1, 1], dtype=bool))
    # legacy key fallback behaves identically
    mask2 = ev731.build_eval_allow_mask(10, suite="bench_p6", eval_users=[{"test_tracks": [2]}], track_artist_ids=arts)
    np.testing.assert_array_equal(mask2, mask)
    # multi-user union of sibling sets
    mask3 = ev731.build_eval_allow_mask(
        10, suite="bench_p6", eval_users=[{"c_test_tracks": [2]}, {"c_test_tracks": [6]}], track_artist_ids=arts
    )
    np.testing.assert_array_equal(mask3, np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1], dtype=bool))


@pytest.mark.parametrize("bad_id", [-3, 999])
def test_p15_eval_allow_mask_rejects_negative_and_out_of_range_ids(bad_id: int) -> None:
    """Every held-out id is bounds-checked in both bench_p6 and corpus split paths."""
    import eval_731_v3_hstu as ev731

    arts = np.repeat(np.arange(5, dtype=np.int64), 2)
    with pytest.raises(ValueError, match="out of range"):
        ev731.build_eval_allow_mask(
            10,
            suite="bench_p6",
            eval_users=[{"c_test_tracks": [2, bad_id]}],
            track_artist_ids=arts,
        )
    corpus = {"c_splits": [SimpleNamespace(test_tracks=[2, bad_id])]}
    with pytest.raises(ValueError, match="out of range"):
        ev731.build_eval_allow_mask(10, suite="ug1k", corpus=corpus, track_artist_ids=arts)


def test_p15_eval_allow_mask_excludes_artist_siblings_ug1k() -> None:
    """Eval path (ug1k corpus c_splits): same sibling exclusion via corpus splits."""
    import eval_731_v3_hstu as ev731

    arts = np.repeat(np.arange(5, dtype=np.int64), 2)
    corpus = {"c_splits": [SimpleNamespace(test_tracks=[2, 6])]}
    mask = ev731.build_eval_allow_mask(10, suite="ug1k", corpus=corpus, track_artist_ids=arts)
    # artists of tracks 2 (art 1) and 6 (art 3) -> exclude 2,3,6,7
    np.testing.assert_array_equal(mask, np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1], dtype=bool))


def test_p15_eval_allow_mask_fail_closed_mutants() -> None:
    """Eval path mutants: missing artist ids, shape mismatch, and total sibling collapse all fail closed."""
    import eval_731_v3_hstu as ev731

    arts = np.repeat(np.arange(5, dtype=np.int64), 2)
    # missing track_artist_ids -> cannot verify sibling exclusion -> RAISE (old code built target-only mask)
    with pytest.raises(ValueError, match="requires track_artist_ids"):
        ev731.build_eval_allow_mask(10, suite="bench_p6", eval_users=[{"c_test_tracks": [2]}])
    # shape mismatch -> RAISE
    with pytest.raises(ValueError, match="track_artist_ids"):
        ev731.build_eval_allow_mask(10, suite="bench_p6", eval_users=[{"c_test_tracks": [2]}], track_artist_ids=arts[:9])
    # every track shares the target artist -> <2 allowed -> RAISE
    with pytest.raises(ValueError, match="<2 allowed"):
        ev731.build_eval_allow_mask(
            10, suite="bench_p6", eval_users=[{"c_test_tracks": [0]}], track_artist_ids=np.zeros(10, dtype=np.int64)
        )


@pytest.mark.parametrize("bad_id", [1.9, True, "1"])
def test_p15_eval_allow_mask_rejects_non_integer_held_out_ids(bad_id: object) -> None:
    import eval_731_v3_hstu as ev731

    arts = np.arange(10, dtype=np.int64)
    with pytest.raises(ValueError, match="non-integer"):
        ev731.build_eval_allow_mask(
            10,
            suite="bench_p6",
            eval_users=[{"c_test_tracks": [0, bad_id]}],
            track_artist_ids=arts,
        )
    corpus = {"c_splits": [SimpleNamespace(test_tracks=[0, bad_id])]}
    with pytest.raises(ValueError, match="non-integer"):
        ev731.build_eval_allow_mask(10, suite="ug1k", corpus=corpus, track_artist_ids=arts)


def test_p15_eval_allow_mask_validates_before_mask_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    import eval_731_v3_hstu as ev731

    eval_users = [{"c_test_tracks": [2]}]
    bad_arts = np.arange(10, dtype=np.float64)
    original_arts = bad_arts.copy()
    allocations: list[tuple[tuple[object, ...], dict[str, object]]] = []
    real_ones = np.ones

    def tracking_ones(*args: object, **kwargs: object) -> np.ndarray:
        allocations.append((args, kwargs))
        return real_ones(*args, **kwargs)

    monkeypatch.setattr(ev731.np, "ones", tracking_ones)
    with pytest.raises(ValueError, match="non-integer"):
        ev731.build_eval_allow_mask(
            10,
            suite="bench_p6",
            eval_users=eval_users,
            track_artist_ids=bad_arts,
        )
    assert allocations == []
    assert eval_users == [{"c_test_tracks": [2]}]
    np.testing.assert_array_equal(bad_arts, original_arts)


def test_strict_id_validator_supports_optional_catalog_dtype_gate() -> None:
    from eigenrhythm.bench.id_validation import validate_integer_ids

    assert validate_integer_ids(
        [1, np.int64(2)],
        label="catalog ids",
        require_integer_dtype=True,
    ).tolist() == [1, 2]
    assert validate_integer_ids(
        np.asarray([1, 2], dtype=object),
        label="object ids",
    ).tolist() == [1, 2]
    for bad_values in (
        np.asarray([1.0], dtype=np.float64),
        np.asarray([1], dtype=object),
        np.asarray([True], dtype=bool),
    ):
        with pytest.raises(ValueError, match="dtype"):
            validate_integer_ids(
                bad_values,
                label="catalog ids",
                require_integer_dtype=True,
            )
    with pytest.raises(ValueError, match="non-integer"):
        validate_integer_ids([1, True], label="catalog ids", require_integer_dtype=True)


def test_strict_id_scalar_wrapper_supports_negative_policy() -> None:
    from eigenrhythm.bench.id_validation import validate_integer_id_scalar

    result = validate_integer_id_scalar(np.int64(7), label="scalar id")
    assert type(result) is int and result == 7
    assert validate_integer_id_scalar(-4, label="scalar id", negative_policy="defer") == -4
    with pytest.raises(ValueError, match="negative"):
        validate_integer_id_scalar(-4, label="scalar id")
    for bad_value in (True, 1.9, "1", [1]):
        with pytest.raises(ValueError, match="non-integer"):
            validate_integer_id_scalar(bad_value, label="scalar id", negative_policy="defer")
    with pytest.raises(ValueError, match="unknown negative_policy"):
        validate_integer_id_scalar(1, label="scalar id", negative_policy="ignore")
    # positive out-of-int64-range raises in both modes (negative check does not fire first)
    for policy in ("reject", "defer"):
        with pytest.raises(ValueError, match="int64"):
            validate_integer_id_scalar(2**63, label="scalar id", negative_policy=policy)
    # negative out-of-int64-range: reject fires on "negative" first (same ordering as array path),
    # defer skips the negative check so the int64 range check fires
    with pytest.raises(ValueError, match="negative"):
        validate_integer_id_scalar(-(2**63) - 1, label="scalar id")
    with pytest.raises(ValueError, match="int64"):
        validate_integer_id_scalar(-(2**63) - 1, label="scalar id", negative_policy="defer")
    # exact int64 boundaries are accepted
    assert validate_integer_id_scalar(2**63 - 1, label="scalar id") == 2**63 - 1
    assert validate_integer_id_scalar(-(2**63), label="scalar id", negative_policy="defer") == -(2**63)


def test_strict_id_array_negative_policy_preserves_dtype_and_bounds() -> None:
    from eigenrhythm.bench.id_validation import validate_integer_ids

    deferred = validate_integer_ids(
        np.asarray([-2, 0, 3], dtype=np.int64),
        label="array ids",
        require_integer_dtype=True,
        negative_policy="defer",
    )
    assert deferred.dtype == np.int64
    assert deferred.tolist() == [-2, 0, 3]
    with pytest.raises(ValueError, match="negative"):
        validate_integer_ids(np.asarray([-2, 0, 3], dtype=np.int64), label="array ids")
    with pytest.raises(ValueError, match="out of range"):
        validate_integer_ids([0, 3], label="array ids", n_items=3, negative_policy="defer")
    with pytest.raises(ValueError, match="dtype"):
        validate_integer_ids(
            np.asarray([-1.0], dtype=np.float64),
            label="array ids",
            require_integer_dtype=True,
            negative_policy="defer",
        )
    with pytest.raises(ValueError, match="unknown negative_policy"):
        validate_integer_ids([1], label="array ids", negative_policy="ignore")


def test_strict_id_validator_rejects_non_1d_ndarray_inputs() -> None:
    """f1 follow-up: the SHARED validator itself must refuse non-1-D ndarrays instead of
    silently flattening them via reshape(-1) (previously fail-open for 2-D int arrays)."""
    from eigenrhythm.bench.id_validation import validate_integer_ids

    # happy paths still work: 1-D ndarray and plain python sequences
    assert validate_integer_ids(np.asarray([1, 2, 3], dtype=np.int64), label="ids").tolist() == [1, 2, 3]
    assert validate_integer_ids([1, 2, 3], label="ids").tolist() == [1, 2, 3]
    assert validate_integer_ids((x for x in [1, 2]), label="ids").tolist() == [1, 2]
    for bad in (
        np.asarray([[1, 2], [3, 4]], dtype=np.int64),  # 2-D int: previously silently flattened
        np.asarray([[1.0, 2.0]], dtype=np.float64),  # 2-D float
        np.asarray(5, dtype=np.int64),  # 0-d scalar array
        np.zeros((2, 2, 2), dtype=np.int64),  # 3-D
    ):
        with pytest.raises(ValueError, match="1-D"):
            validate_integer_ids(bad, label="ids")
    # the guard fires regardless of the other flags
    with pytest.raises(ValueError, match="1-D"):
        validate_integer_ids(
            np.asarray([[1, 2]], dtype=np.int64),
            label="ids",
            require_integer_dtype=True,
            negative_policy="defer",
        )
    # nested python lists are not ndarrays: rows are non-integer scalars -> fail closed
    with pytest.raises(ValueError, match="non-integer"):
        validate_integer_ids([[1, 2], [3, 4]], label="ids")


def test_p15_eval_allow_mask_accepts_numpy_integer_ids() -> None:
    import eval_731_v3_hstu as ev731

    arts = np.repeat(np.arange(5, dtype=np.int64), 2)
    mask = ev731.build_eval_allow_mask(
        10,
        suite="bench_p6",
        eval_users=[{"c_test_tracks": np.asarray([2], dtype=np.int64)}],
        track_artist_ids=arts,
    )
    expected = np.array([1, 1, 0, 0, 1, 1, 1, 1, 1, 1], dtype=bool)
    np.testing.assert_array_equal(mask, expected)
    legacy_mask = ev731.build_eval_allow_mask(
        10,
        suite="bench_p6",
        eval_users=[{"test_tracks": np.asarray([np.int64(2)], dtype=np.int64)}],
        track_artist_ids=arts,
    )
    np.testing.assert_array_equal(legacy_mask, expected)
    scalar_mask = ev731.build_eval_allow_mask(
        10,
        suite="bench_p6",
        eval_users=[{"c_test_tracks": np.asarray(2, dtype=np.int64)}],
        track_artist_ids=arts,
    )
    np.testing.assert_array_equal(scalar_mask, expected)


@pytest.mark.parametrize(
    "bad_arts",
    [
        np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 1.9], dtype=np.float64),
        np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, -1], dtype=np.int64),
        np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, True], dtype=object),
    ],
)
def test_p15_eval_allow_mask_rejects_invalid_artist_ids(bad_arts: np.ndarray) -> None:
    import eval_731_v3_hstu as ev731

    with pytest.raises(ValueError, match="non-integer|negative"):
        ev731.build_eval_allow_mask(
            10,
            suite="bench_p6",
            eval_users=[{"c_test_tracks": [2]}],
            track_artist_ids=bad_arts,
        )


@pytest.mark.parametrize("bad_id", [1.9, True, "1"])
def test_p15_direct_eval_scoring_rejects_non_integer_targets(bad_id: object) -> None:
    import eval_731_v3_hstu as ev731

    arts = np.arange(4, dtype=np.int64)
    scores = np.zeros((1, 4), dtype=np.float32)
    bench_user = {
        "c_seen_artists": [],
        "c_train_items": [[]],
        "c_test_tracks": [bad_id],
    }
    with pytest.raises(ValueError, match="non-integer"):
        ev731.eval_scores_bench_p6(scores, [bench_user], arts, verify_leakage=False)
    split = SimpleNamespace(seen_artists=[], train_events=[], test_tracks=[bad_id])
    corpus = {
        "c_splits": [split],
        "is_ultra_ug": np.zeros(4, dtype=bool),
        "ext_track_plays": np.zeros(4, dtype=np.float64),
    }
    with pytest.raises(ValueError, match="non-integer"):
        ev731.eval_scores_ug1k(scores, corpus, arts, verify_leakage=False)


def test_p15_artist_leakage_check_rejects_invalid_ids() -> None:
    import eval_731_v3_hstu as ev731

    with pytest.raises(ValueError, match="non-integer"):
        ev731.assert_zero_artist_leakage(
            np.asarray([0], dtype=np.int64),
            set(),
            np.asarray([0.0], dtype=np.float64),
        )
    with pytest.raises(ValueError, match="out of range"):
        ev731.assert_zero_artist_leakage(
            np.asarray([-1], dtype=np.int64),
            set(),
            np.asarray([0], dtype=np.int64),
        )


@pytest.mark.parametrize(
    "target_idx",
    [
        np.asarray([0.0, 1.9], dtype=np.float64),
        np.asarray([True, False], dtype=bool),
        np.asarray(["0", "1"]),
    ],
)
def test_p15_train_target_idx_rejects_non_integer_ids(tmp_path: Path, target_idx: np.ndarray) -> None:
    import train_731_v6e1 as tr

    npz_p = _write_bundle(
        tmp_path / "bad_target_types.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=16,
        target_idx=target_idx,
        provenance={"v3_init_sha256": VALID_SHA256},
    )
    with pytest.raises(ValueError, match="non-integer"):
        tr.OnlineUG1kEvaluator(
            npz_p,
            n_users=2,
            l_fast=4,
            l_slow=4,
            apply_p01_zca=True,
            expected_v3_init_sha256=VALID_SHA256,
        )


@pytest.mark.parametrize("bad_id", [-3, 999])
def test_p15_train_target_idx_rejects_negative_and_out_of_range_ids(tmp_path: Path, bad_id: int) -> None:
    import train_731_v6e1 as tr

    npz_p = _write_bundle(
        tmp_path / f"bad_target_bounds_{bad_id}.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=16,
        target_idx=np.asarray([0, bad_id], dtype=np.int64),
        provenance={"v3_init_sha256": VALID_SHA256},
    )
    with pytest.raises(ValueError, match="out of range"):
        tr.OnlineUG1kEvaluator(
            npz_p,
            n_users=2,
            l_fast=4,
            l_slow=4,
            apply_p01_zca=True,
            expected_v3_init_sha256=VALID_SHA256,
        )


@pytest.mark.parametrize(
    "bad_arts",
    [
        np.asarray([0, 1, 2, 3, 4, 5, 6, 1.9], dtype=np.float64),
        np.asarray([0, 1, 2, 3, 4, 5, 6, -1], dtype=np.int64),
        np.asarray([True] * 8, dtype=bool),
    ],
)
def test_p15_train_artist_ids_reject_invalid_values(tmp_path: Path, bad_arts: np.ndarray) -> None:
    import train_731_v6e1 as tr

    npz_p = _write_bundle(
        tmp_path / "bad_artist_types.npz",
        n=8,
        u=2,
        lf=4,
        ls=4,
        d_aspect=16,
        arts=bad_arts,
        target_idx=np.asarray([0, 1], dtype=np.int64),
        provenance={"v3_init_sha256": VALID_SHA256},
    )
    with pytest.raises(ValueError, match="non-integer|negative"):
        tr.OnlineUG1kEvaluator(
            npz_p,
            n_users=2,
            l_fast=4,
            l_slow=4,
            apply_p01_zca=True,
            expected_v3_init_sha256=VALID_SHA256,
        )


# ---------------------------------------------------------------------------
# p0-3 resume paths: provenance pinned into checkpoints and re-verified on resume
# ---------------------------------------------------------------------------


def _write_synthetic_mega_shard(shard_dir: Path, *, oad_value: int = 1) -> None:
    """Minimal wave0 mega-shard fixture (mirrors tests/test_731_v3_hstu.py::_write_synthetic_mega_shard)."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_users = 8
    seq_len = 24
    total_events = n_users * seq_len
    user_ptr = np.arange(0, total_events + 1, seq_len, dtype=np.int64)
    user_split = np.zeros((n_users,), dtype=np.int8)
    user_split[-2:] = 1
    rng = np.random.default_rng(12345)
    item_idx = rng.integers(0, 40, size=(total_events,), dtype=np.int64)
    artist_id = (item_idx % 20).astype(np.int64)
    for u in range(n_users):
        st = int(user_ptr[u])
        item_idx[st + 12 : st + seq_len] = 40 + (u * 12 + np.arange(12))
        artist_id[st + 12 : st + seq_len] = 100 + (u * 12 + np.arange(12))
    np.save(shard_dir / "user_ptr.npy", user_ptr)
    np.save(shard_dir / "user_split.npy", user_split)
    np.save(shard_dir / "item_idx.npy", item_idx)
    np.save(shard_dir / "artist_id.npy", artist_id)
    np.save(shard_dir / "delta_prev_sec.npy", np.full((total_events,), 180.0, dtype=np.float32))
    sess_b = np.zeros((total_events,), dtype=np.int8)
    sess_b[::6] = 1
    np.save(shard_dir / "session_boundary.npy", sess_b)
    np.save(shard_dir / "completion.npy", np.full((total_events,), 0.85, dtype=np.float32))
    np.save(shard_dir / "causal_completion_v2.npy", np.full((total_events,), 0.85, dtype=np.float16))
    plays_so_far = np.ones((total_events,), dtype=np.int32)
    plays_so_far[::3] = 3
    np.save(shard_dir / "plays_so_far_track.npy", plays_so_far)
    cet = np.where(plays_so_far >= 3, 2, 0).astype(np.int8)
    np.save(shard_dir / "causal_engagement_tier.npy", cet)
    np.save(shard_dir / "engagement_tier.npy", cet.copy())
    ras = np.zeros((total_events,), dtype=np.uint8)
    ras[2::8] = 1
    np.save(shard_dir / "rapid_advance_skip_flag.npy", ras)
    np.save(shard_dir / "is_skip_proxy.npy", np.zeros((total_events,), dtype=np.uint8))
    np.save(shard_dir / "sticky_flag.npy", (plays_so_far >= 3).astype(np.uint8))
    np.save(shard_dir / "explicit_feedback.npy", np.zeros((total_events,), dtype=np.int8))
    oad = np.full((total_events,), int(oad_value), dtype=np.uint8)
    oad[int(user_ptr[6]) :] = 0
    np.save(shard_dir / "one_and_done_flag.npy", oad)
    (shard_dir / "manifest.json").write_text('{"checks": {"final_test_touched": false}}', encoding="utf-8")


def test_p03_resume_reverifies_pinned_provenance(tmp_path: Path) -> None:
    """End-to-end: ckpt pins bundle provenance; resume with a different/legacy bundle fails closed."""
    import train_731_v6e1 as tr

    shard_dir = tmp_path / "mega_p03"
    _write_synthetic_mega_shard(shard_dir, oad_value=1)
    rng = np.random.default_rng(802)
    emb_npz = tmp_path / "pre_p03.npz"
    asp = rng.standard_normal((128, 8, 32)).astype(np.float32)
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
    np.savez(
        emb_npz,
        aspects=asp,
        arc_tokens=rng.standard_normal((128, 4, 32)).astype(np.float32),
        dynamics_16=rng.standard_normal((128, 16)).astype(np.float32),
    )
    bundle_a = _write_bundle(
        tmp_path / "bundle_a.npz", n=16, u=2, lf=16, ls=16, d_aspect=32,
        provenance={"v3_init_sha256": "912eebab32d1fdea82f01acb89ca507f00a6f8deda4efdf9abba874f4769863d"}, seed=31,
    )
    bundle_b = _write_bundle(
        tmp_path / "bundle_b.npz", n=16, u=2, lf=16, ls=16, d_aspect=32,
        provenance={"v3_init_sha256": "c4a9cb417c0298614f48a68c5af1abb0d94b6069a56ea1ea77c5170f2546fef2"}, seed=32,
    )
    bundle_noprov = _write_bundle(tmp_path / "bundle_c.npz", n=16, u=2, lf=16, ls=16, d_aspect=32, seed=33)

    cfg1 = tr.Train731Config(
        mode="hstu_only", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=16, micro_bs=8, queue_size=8, steps=1, log_every=1, save_every=1, n_uniform_negs=4,
    )
    res1 = tr.run_mega_training(
        cfg1, mega_shard_dir=shard_dir, out_dir=tmp_path / "p03_a",
        preextracted_emb_path=emb_npz, online_ug1k_npz=bundle_a, online_ug1k_users=2, device_spec="cpu",
        online_ug1k_expected_sha256="912eebab32d1fdea82f01acb89ca507f00a6f8deda4efdf9abba874f4769863d",
    )
    ck1 = torch.load(res1["checkpoint"], map_location="cpu", weights_only=False)
    pin = ck1.get("online_ug1k_provenance")
    assert isinstance(pin, dict) and pin.get("sha256") == "912eebab32d1fdea82f01acb89ca507f00a6f8deda4efdf9abba874f4769863d", f"ckpt must pin provenance: {pin}"

    # resume with the SAME bundle -> pinned sha matches -> OK
    cfg2 = tr.Train731Config(
        mode="hstu_only", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=16, micro_bs=8, queue_size=8, steps=2, log_every=1, save_every=1, n_uniform_negs=4,
    )
    res2 = tr.run_mega_training(
        cfg2, mega_shard_dir=shard_dir, out_dir=tmp_path / "p03_b",
        preextracted_emb_path=emb_npz, resume_path=Path(res1["checkpoint"]),
        online_ug1k_npz=bundle_a, online_ug1k_users=2, device_spec="cpu",
    )
    assert Path(res2["checkpoint"]).is_file()

    # resume with a DIFFERENT bundle -> pinned sha mismatch -> fail closed
    with pytest.raises(ValueError, match="provenance mismatch"):
        tr.run_mega_training(
            cfg2, mega_shard_dir=shard_dir, out_dir=tmp_path / "p03_c",
            preextracted_emb_path=emb_npz, resume_path=Path(res1["checkpoint"]),
            online_ug1k_npz=bundle_b, online_ug1k_users=2, device_spec="cpu",
        )

    # resume with a bundle that has NO provenance -> fail closed
    with pytest.raises(ValueError, match="no provenance metadata"):
        tr.run_mega_training(
            cfg2, mega_shard_dir=shard_dir, out_dir=tmp_path / "p03_d",
            preextracted_emb_path=emb_npz, resume_path=Path(res1["checkpoint"]),
            online_ug1k_npz=bundle_noprov, online_ug1k_users=2, device_spec="cpu",
        )

    # resume from a LEGACY ckpt with no pin and no CLI sha -> fail closed (old code skipped the check)
    legacy = {k: v for k, v in ck1.items() if k != "online_ug1k_provenance"}
    legacy_p = tmp_path / "legacy_ckpt.pt"
    torch.save(legacy, legacy_p)
    with pytest.raises(ValueError, match="pins no online_ug1k_provenance"):
        tr.run_mega_training(
            cfg2, mega_shard_dir=shard_dir, out_dir=tmp_path / "p03_e",
            preextracted_emb_path=emb_npz, resume_path=legacy_p,
            online_ug1k_npz=bundle_a, online_ug1k_users=2, device_spec="cpu",
        )

    # malformed explicit and resume pins must fail format validation, not compare as opaque strings
    with pytest.raises(ValueError, match="64 hexadecimal"):
        tr.run_mega_training(
            cfg1, mega_shard_dir=shard_dir, out_dir=tmp_path / "p03_bad_cli",
            preextracted_emb_path=emb_npz, online_ug1k_npz=bundle_a, online_ug1k_users=2, device_spec="cpu",
            online_ug1k_expected_sha256="abc123",
        )
    malformed = dict(ck1)
    malformed["online_ug1k_provenance"] = {**pin, "sha256": "abc123"}
    malformed_p = tmp_path / "malformed_pin_ckpt.pt"
    torch.save(malformed, malformed_p)
    with pytest.raises(ValueError, match="64 hexadecimal"):
        tr.run_mega_training(
            cfg2, mega_shard_dir=shard_dir, out_dir=tmp_path / "p03_f",
            preextracted_emb_path=emb_npz, resume_path=malformed_p,
            online_ug1k_npz=bundle_a, online_ug1k_users=2, device_spec="cpu",
        )
