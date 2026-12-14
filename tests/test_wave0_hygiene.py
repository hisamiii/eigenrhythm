"""Regression unit tests for Wave 0 Hygiene (#557).

Covers every fixed bug class across audio/teacher extraction, retrieval/CF/rerankers,
text normalization & remaster dedup, personal library/eval/ingestion, and serving.
Strictly offline, fast, and zero writes to `data/`.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import httpx
import numpy as np
import torch

# ---------------------------------------------------------------------------
# 1. Audio & Teacher Extraction (AUD-01..04)
# ---------------------------------------------------------------------------


def test_aud01_mix_db_is_col8_not_col0_across_codebase():
    from eigenrhythm.audio.encoders_v2 import compute_chunk_dynamics

    # Construct 2 chunks with identical mix RMS (-12 dB) but opposite drums energy (silent vs loud drums)
    sr = 24000
    t = torch.linspace(0.0, 1.0, sr)
    tone = 0.25 * torch.sin(2.0 * math.pi * 440.0 * t)
    mix = torch.stack([tone, tone], dim=0)
    stems = torch.zeros((2, 4, sr), dtype=torch.float32)
    stems[0, 0] = 0.0       # chunk 0: silent drums, all energy in other
    stems[0, 2] = tone
    stems[1, 0] = tone      # chunk 1: loud drums
    stems[1, 2] = 0.0
    dyn, _ = compute_chunk_dynamics(mix, stems, sr=sr)
    # col 0 (drums_db) differs sharply, while col 8 (mix_db) is identical!
    assert abs(float(dyn[0, 0] - dyn[1, 0])) > 0.5
    assert abs(float(dyn[0, 8] - dyn[1, 8])) < 1e-4

    # Verify none of the audited benchmark/test modules still index dynamics[:, 0] as mix_db
    root = Path(__file__).resolve().parents[1]
    for rel in (
        "src/eigenrhythm/bench/phase6e.py",
        "src/eigenrhythm/bench/phase6f.py",
        "src/eigenrhythm/bench/phase6f_probes.py",
        "src/eigenrhythm/bench/phase6g.py",
        "src/eigenrhythm/bench/bench_1k_p6.py",
        "src/eigenrhythm/bench/personal_p6f.py",
        "tests/test_ml_guardrails.py",
    ):
        txt = (root / rel).read_text(encoding="utf-8")
        assert "dynamics[:, 0]" not in txt, f"{rel} still indexes dynamics[:, 0]!"
        assert "p_dyn[:, 0]" not in txt, f"{rel} still indexes p_dyn[:, 0]!"


def test_aud02_single_pass_rms_norm_and_already_normalized_flag():
    from eigenrhythm.audio.encoders import OmarEncoder, rms_normalize_chunks as rms_v1
    from eigenrhythm.audio.encoders_v2 import OmarTemporalEncoder, rms_normalize_chunks as rms_v2

    # High-crest synthetic waveform where double RMS norm previously caused ~11.8 dB distortion
    rng = np.random.default_rng(7)
    w = torch.zeros(1, 24000, dtype=torch.float32)
    w[0, ::400] = 0.4  # sharp percussive transients
    w += 0.005 * torch.from_numpy(rng.standard_normal((1, 24000)).astype(np.float32))
    w1 = rms_v2(w)
    w1_v1 = rms_v1(w)
    assert torch.allclose(w1, w1_v1, atol=1e-6)
    w2 = rms_v2(w1)
    assert float((w2 - w1).abs().max()) > 0.05  # confirms double-norm would distort!

    # Verify OmarTemporalEncoder and OmarEncoder support `already_normalized=True` to prevent double pass
    assert "already_normalized" in inspect.signature(OmarTemporalEncoder.extract_mix).parameters
    assert "already_normalized" in inspect.signature(OmarTemporalEncoder.extract_pooled).parameters
    assert "already_normalized" in inspect.signature(OmarEncoder.__call__).parameters
    assert "already_normalized" in inspect.signature(OmarEncoder.extract_with_temporal).parameters

    # Mock extract_mix with already_normalized=True vs False to verify waveform is normalized once
    seen_wavs: list[torch.Tensor] = []

    class _FakeModel:
        def extract_embeddings(self, wav, layers):
            seen_wavs.append(wav.clone())
            return torch.zeros((len(layers), wav.shape[0], 12, 8), dtype=torch.float32)

    enc = object.__new__(OmarTemporalEncoder)
    enc.device = "cpu"
    enc.amp = "fp32"
    enc.rms_norm_omar = True
    enc.target_rms_db = -16.0
    enc.model = _FakeModel()
    enc.groups = [(0, 1)]
    enc.layers = [0, 1]
    enc._lidx = {0: 0, 1: 1}

    enc.extract_mix(w1, temporal_k=2, already_normalized=True)
    enc.extract_mix(w, temporal_k=2, already_normalized=False)
    assert torch.allclose(seen_wavs[0], seen_wavs[1], atol=1e-6)


def test_aud03_aud04_mulan_renorm_and_15s_mert_groups():
    from eigenrhythm.audio.encoders import MulanEncoder as MulanV1
    from eigenrhythm.audio.encoders_v2 import MulanEncoder as MulanV2
    from eigenrhythm.bench import extract_teachers_p6e, extract_teachers_p6f_probes

    # AUD-04: MuLan averaging of two orthogonal unit vectors must be re-normalized to unit norm!
    class _FakeMulanMod:
        def __init__(self):
            self.call = 0

        def get_audio_latents(self, wav):
            self.call += 1
            out = torch.zeros((wav.shape[0], 16), dtype=torch.float32)
            out[:, 0 if self.call % 2 == 1 else 1] = 1.0
            return out

    class _FakeMulan:
        def __init__(self):
            self.mulan_module = _FakeMulanMod()

    for cls in (MulanV1, MulanV2):
        m = object.__new__(cls)
        m.device = "cpu"
        m.amp = "fp32"
        m.model = _FakeMulan()
        vec = m.audio(torch.zeros((2, 24000 * 15), dtype=torch.float32))
        norms = vec.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # AUD-03: extract_teachers_p6e covers peak semantic layers 9-11 & 17-19 and uses 15s + soft clip
    ns_e: dict = {}
    exec(compile(extract_teachers_p6e.REMOTE_WORKER_PY.split("def main():")[0], "<p6e>", "exec"), ns_e)
    covered_layers = {l for lo, hi in ns_e["MERT_GROUPS"] for l in range(lo, hi)}
    assert {9, 10, 11, 17, 18, 19}.issubset(covered_layers)
    assert len(ns_e["MERT_GROUPS"]) == 3  # preserves (N, 3, 3, 1024) backward compat!
    assert inspect.signature(ns_e["load_opus_mono"]).parameters["max_s"].default == 15.0
    # Soft clipper stays smooth and strictly inside (-1, 1) without flat hard-clipping above knee=0.85
    clipped = ns_e["_soft_clip_np"](np.array([0.0, 0.5, 0.95, 1.2], dtype=np.float32))
    assert float(clipped[2]) < float(clipped[3]) < 1.0

    # extract_teachers_p6f_probes uses 15s + soft clip
    assert "max_s: float = 15.0" in extract_teachers_p6f_probes.REMOTE_WORKER_PY
    assert "_soft_clip_np" in extract_teachers_p6f_probes.REMOTE_WORKER_PY


# ---------------------------------------------------------------------------
# 2. Retrieval, CF Graph & Rerankers (RET-01..10, FM-1, RANK-01..04, LEG-01, EVL-02)
# ---------------------------------------------------------------------------


def test_ret01_fm1_symmetric_rdlae_pairs_and_negative_edges(tmp_path):
    from eigenrhythm.bench.external_lb_cf import (
        build_external_ease_cf_pairs_and_svd,
        build_external_rdlae_fease_cf_pairs_and_svd,
    )

    # Hub-and-spoke catalog: hubs sit at low indices [0..9], spoke tracks at high indices [10..99].
    # Old `if i < int(j):` starved high-index tracks of their own top-k neighbors (0 degree)!
    rng = np.random.default_rng(19)
    N = 100
    arts = np.arange(N, dtype=np.int64)  # 100 distinct artists
    ptr = [0]
    idxs_all: list[int] = []
    cnts_all: list[int] = []
    # 120 users: each listens to 2-3 hubs (0..9) + 1-2 late-index spokes (10..99)
    for u in range(120):
        cluster = u % 5
        hubs = [2 * cluster, 2 * cluster + 1]
        spokes = (10 + cluster * 18 + rng.choice(18, size=3, replace=False)).tolist()
        items = sorted(set(hubs + spokes))
        idxs_all.extend(items)
        cnts_all.extend([3] * len(items))
        ptr.append(len(idxs_all))

    ext_p = tmp_path / "ext_hub_spoke.npz"
    np.savez(
        ext_p,
        t_ptr=np.array(ptr, dtype=np.int64),
        t_idx=np.array(idxs_all, dtype=np.int32),
        t_cnt=np.array(cnts_all, dtype=np.int32),
        track_artist_id=arts,
        meta_json=np.frombuffer(b"{}", dtype=np.uint8),
    )

    res_r = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_p, ease_l2=5.0, top_k_per_track=5, svd_dim=16, preserve_negative_edges=True, seed=7
    )
    pairs = res_r["pairs"]
    deg = np.bincount(pairs.ravel(), minlength=N)
    # Late-index spokes (indices 80..99) MUST have healthy degree (never 0-starved!)
    assert float(deg[80:].mean()) >= 4.0
    assert (deg[80:] > 0).all()
    # Negative edges (FM-1) are preserved when requested
    assert "neg_pairs" in res_r and "neg_weights" in res_r
    assert len(res_r["neg_pairs"]) > 0
    assert np.all(res_r["neg_weights"] > 0.0)

    # EASE variant also symmetric + supports negative edges
    res_e = build_external_ease_cf_pairs_and_svd(
        ext_p, ease_l2=5.0, top_k_per_track=5, svd_dim=16, preserve_negative_edges=True, seed=7
    )
    deg_e = np.bincount(res_e["pairs"].ravel(), minlength=N)
    assert (deg_e[80:] > 0).all()
    assert len(res_e["neg_pairs"]) > 0


def test_ret02_siglip_b_normalization_and_collision_masking():
    # Verify unified_v3, heads_v2, and baselines all divide SigLIP by B (not B^2) and mask ia==ia / ib==ib
    from eigenrhythm.bench import baselines
    from eigenrhythm.model import heads_v2, unified_v3

    for mod, fn_name in (
        (unified_v3, "train_attentive_stats_cf_projector"),
        (heads_v2, "train_whitened_cf_projector"),
        (baselines, "train_bench_cf_projector"),
    ):
        src = inspect.getsource(getattr(mod, fn_name))
        assert "/ float(max(B, 1))" in src, f"{fn_name} missing SigLIP / B normalization"
        assert "(~same_art).float().sum()" not in src, f"{fn_name} still uses B^2 denominator"
        assert "ia[:, None] == ia[None, :]" in src or "i_t[:, None] == i_t[None, :]" in src


def test_ret03_ret10_rank04_setrank_v2_artist_bias_valid_mask_and_loss():
    from eigenrhythm.model.setrank_v2 import (
        SetRankTrainConfig,
        SetRankV2,
        _eval_val_ndcg20,
        predict_setrank_v2,
        setrank_listwise_loss,
        train_setrank_v2,
    )

    # RET-03: default n_inducing=24 keeps use_artist_bias=True active
    m = SetRankV2(in_dim=16, d_model=32, n_heads=4, n_layers=1, n_inducing=8, dropout=0.0, use_artist_bias=True)
    assert m.use_artist_bias is True
    assert m.blocks[0].use_artist_bias is True

    # Padding slots (cand_arts == -1) must be masked at inference EVEN when use_artist_bias=False!
    m_nobias = SetRankV2(in_dim=16, d_model=32, n_heads=4, n_layers=1, n_inducing=8, dropout=0.0, use_artist_bias=False)
    m_nobias.eval()
    X = np.random.default_rng(3).standard_normal((2, 10, 16)).astype(np.float32)
    cand_arts = np.array([[0, 1, 2, 3, -1, -1, -1, -1, -1, -1], [0, 1, 2, 3, 4, 5, -1, -1, -1, -1]], dtype=np.int64)
    preds = predict_setrank_v2(m_nobias, X, cand_arts=cand_arts)
    assert np.all(preds[0, 4:] <= -9999.0)
    assert np.all(preds[1, 6:] <= -9999.0)
    assert np.all(preds[0, :4] > -100.0)

    # RANK-04: zero-positive lists must NOT dilute ListNet or push logits negative via BCE
    logits = torch.zeros((2, 20), requires_grad=True)
    y_one_pos = torch.zeros((2, 20))
    y_one_pos[0, 0] = 3.0  # row 0 has positive; row 1 has ZERO positives
    loss_mixed = setrank_listwise_loss(logits, y_one_pos)
    loss_only_pos = setrank_listwise_loss(logits[:1], y_one_pos[:1])
    assert abs(float(loss_mixed.item()) - float(loss_only_pos.item())) < 1e-5
    loss_mixed.backward()
    assert float(logits.grad[1].abs().max().item()) == 0.0  # zero-positive row gets zero gradient!

    # RANK-04: _eval_val_ndcg20 rewards graded sticky (3.0) ranked above regular (1.0)
    y_v = np.array([[3.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    sc_good = np.array([[10.0, 5.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    sc_swap = np.array([[5.0, 10.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    assert _eval_val_ndcg20(sc_good, y_v) > _eval_val_ndcg20(sc_swap, y_v) + 0.05

    # End-to-end train_setrank_v2 with use_artist_bias=True and n_inducing=8
    rng = np.random.default_rng(5)
    X_tr = rng.standard_normal((8, 12, 16)).astype(np.float32) * 0.2
    Y_tr = np.zeros((8, 12), dtype=np.float32)
    Y_tr[:, 0] = 3.0
    X_tr[:, 0, 0] += 2.0
    A_tr = np.tile(np.arange(12, dtype=np.int64), (8, 1))
    trained, _ = train_setrank_v2(
        X_tr, Y_tr, A_tr, use_artist_bias=True, cfg=SetRankTrainConfig(d_model=32, n_inducing=4, epochs=2, batch_size=4)
    )
    assert trained.use_artist_bias is True


def test_ret04_ret07_ret08_ret09_two_sided_csls_and_whitening():
    from eigenrhythm.model.heads_v2 import LeanSignedMaxSimV2, compute_csls_hubness
    from eigenrhythm.model.unified_v3 import EigenRhythmUnifiedV3, UnifiedV3Config, UnifiedViewSpec
    from eigenrhythm.model.whitening import PCAWhitener, rank_quantile_bounded

    # RET-04: two-sided CSLS penalizes hub history items so its ranking differs from plain local kNN
    rng = np.random.default_rng(21)
    N, D = 50, 16
    E = rng.standard_normal((N, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    # History item 0 has artificially huge hubness; history item 1 has low hubness
    rh = np.zeros(N, dtype=np.float32)
    rh[0] = 5.0
    rh[1] = -2.0
    u_items = [(np.array([0, 1, 2, 3], dtype=np.int64), np.ones(4, dtype=np.float32))]
    arts = np.arange(N, dtype=np.int64)

    spec_loc = UnifiedViewSpec("v", E, rh, w_ridge=0.0, w_local=1.0, w_csls=0.0, knn_ks=(1,))
    spec_csls = UnifiedViewSpec("v", E, rh, w_ridge=0.0, w_local=0.0, w_csls=1.0, knn_ks=(1,), csls_alpha=0.5)
    s_loc = EigenRhythmUnifiedV3([spec_loc]).score(u_items, arts)[0]
    s_csls = EigenRhythmUnifiedV3([spec_csls]).score(u_items, arts)[0]
    # Because rh[0] >> rh[1], two-sided CSLS must NOT be rank-identical to plain local kNN
    assert not np.array_equal(np.argsort(-s_loc)[:10], np.argsort(-s_csls)[:10])

    # RET-07: LeanSignedMaxSimV2 accepts per-view hub vectors
    ms = LeanSignedMaxSimV2(
        [torch.randn(2, 8), torch.randn(2, 8)],
        [torch.randn(8), torch.randn(8)],
    ).eval()
    vt = [torch.randn(5, 8), torch.randn(5, 8)]
    h0, h1 = torch.zeros(5), torch.ones(5) * 3.0
    s_a = ms.score_views(vt, hub_vec=[h0, h0])
    s_b = ms.score_views(vt, hub_vec=[h0, h1])
    assert not torch.allclose(s_a, s_b)
    assert compute_csls_hubness(np.zeros((5, 8), dtype=np.float32), k=2).shape == (5,)

    # RET-08: known_artist_boost applies identical unit-variance z-scale when beta==0 vs beta>0
    from eigenrhythm.model.heads_v2 import zscore_rows
    spec_r = UnifiedViewSpec("v", E, rh, w_ridge=1.0, w_local=0.5)
    m0 = EigenRhythmUnifiedV3([spec_r], UnifiedV3Config(artist_coherence_beta=0.0))
    sc_base0 = m0.score(u_items, arts, known_artist_boost=0.0)
    sc_ka0 = m0.score(u_items, arts, known_artist_boost=1.0)
    # Unseen artists must equal exact unit-variance zscore_rows(sc_base0) with zero distortion
    unseen = np.arange(4, N)
    assert np.allclose(sc_ka0[0, unseen], zscore_rows(sc_base0)[0, unseen], atol=1e-5)
    assert abs(float(zscore_rows(sc_base0)[0].std()) - 1.0) < 1e-4

    # RET-09: rank_quantile_bounded assigns IDENTICAL values to tied inputs regardless of row index
    tied = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 0.0], dtype=np.float32)
    q = rank_quantile_bounded(tied)
    assert np.allclose(q[[0, 1, 2, 5]], q[0], atol=1e-7)

    # SERV-04: PCAWhitener serialization round-trip
    w = PCAWhitener.fit(E, k=8, lam=1e-3, drop_pc1=True, seed=7)
    w2 = PCAWhitener.from_dict(w.to_dict())
    assert np.allclose(w.transform(E), w2.transform(E), atol=1e-6)


def test_rank01_rank02_rank03_tiebreaking_and_evl02(tmp_path):
    from eigenrhythm.bench.bench_1k_p6 import tune_external_easer_l2
    from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
    from eigenrhythm.model.eval import cf_proj_cosine_scores, pr_auc
    from eigenrhythm.model.session import CausalSessionTransformer, SessionSample, eval_next_session
    from eigenrhythm.model.data import SplitLabels

    # RANK-01: fast_rank_subset_artist_capped honors tiebreak_zeros=True with different seeds!
    N = 200
    zeros = np.zeros(N, dtype=np.float32)
    cands = np.arange(N, dtype=np.int64)
    arts = np.arange(N, dtype=np.int64) // 2
    r1 = fast_rank_subset_artist_capped(zeros, cands, arts, top_k=20, max_per_artist=2, tiebreak_zeros=True, seed=1)
    r2 = fast_rank_subset_artist_capped(zeros, cands, arts, top_k=20, max_per_artist=2, tiebreak_zeros=True, seed=2)
    assert not np.array_equal(r1, r2)
    assert np.max(np.bincount(arts[r1])) <= 2

    # RANK-02: flat-zero pr_auc equals base rate (not 200x inflated 1.0!)
    y_early = np.zeros(200, dtype=bool)
    y_early[:2] = True
    ap_flat = pr_auc(np.zeros(200), y_early)
    assert abs(ap_flat - (2.0 / 200.0)) < 1e-12

    # RANK-02 / EVL-03: cf_proj_cosine_scores filters weights when some played keys are absent from cf_map
    lab = SplitLabels(
        train_keys=["t:1", "t:2", "t:3"],
        actr=np.array([0.5, 0.2, -np.inf]),
        n_plays=np.array([3, 2, 0]),
        hard_neg=np.array([False, False, False]),
        source=np.array([0, 0, 0]),
        artist_ids=np.array([0, 1, 2]),
        n_artists=3,
        session_pairs=[],
        hn_pairs=[],
    )
    cf_map = {"t:1": np.array([1.0, 0.0], dtype=np.float32), "t:3": np.array([0.0, 1.0], dtype=np.float32)}
    sc = cf_proj_cosine_scores(cf_map, lab, ["t:1", "t:3"])
    assert sc.shape == (2,) and float(sc[0]) > float(sc[1])

    # RANK-03: eval_next_session does NOT award rank=1 / Hit@20=1.0 on all-zero scores!
    N_s, D_s = 60, 8
    vecs = np.zeros((N_s, D_s), dtype=np.float32)  # degenerate all-zero embeddings -> zero scores everywhere
    m_s = CausalSessionTransformer(item_dim=D_s, d_model=8, n_layers=1, n_heads=2).eval()
    sample = SessionSample(
        hist_idx=np.array([0, 1], dtype=np.int64),
        ctx=np.zeros((2, 5), dtype=np.float32),
        mask=np.array([True, True], dtype=bool),
        ts=np.array([0.0, 100.0], dtype=np.float32),
        target_idx=5,
        target_ts=200,
        prev_idx=1,
        in_session=True,
    )
    res_s = eval_next_session(
        m_s, vecs, np.zeros(N_s, dtype=np.float32), [sample],
        pool_mask=np.ones(N_s, dtype=bool), artist_of_idx=[f"a{i}" for i in range(N_s)],
        cross_artist_only=False, in_session_only=False, k=20,
    )
    # Pool has 59 valid candidates -> expected tie rank = 30.0 > 20 -> Hit@20 MUST be 0.0, MRR ~ 1/30!
    assert res_s["static"]["hit@20"] == 0.0
    assert res_s["static"]["mrr"] < 0.1

    # EVL-02: tune_external_easer_l2 excludes val_users from G_base
    src_tune = inspect.getsource(tune_external_easer_l2)
    assert "user_idx" in src_tune and "keep_u" in src_tune


# ---------------------------------------------------------------------------
# 3. Text Normalization, Entity Resolution & Remaster Dedup (TEXT-01, DATA-01, FM-4)
# ---------------------------------------------------------------------------


def test_text01_fm4_textnorm_and_remaster_dedup():
    from eigenrhythm.textnorm import (
        dedup_remaster_indices,
        extract_url_artist_slugs,
        is_spam_or_digest_title,
        norm_artist,
        norm_title,
        split_artists,
    )

    # TEXT-01: bare `with` must NOT empty or truncate real titles or band names
    assert norm_title("With You Friends") == "with you friends"
    assert norm_title("With You, Friends (Long Drive)") == "with you friends"
    assert norm_title("with U") == "with u"
    assert norm_title("Dancing With Myself") == "dancing with myself"
    assert norm_title("Dancing With Tears In My Eyes") == "dancing with tears in my eyes"
    assert norm_artist("In Love With a Ghost") == "in love with a ghost"
    assert norm_artist("My Life with the Thrill Kill Kult") == "my life with the thrill kill kult"

    # TEXT-01: split_artists protects real atomic bands while still splitting genuine collabs
    assert split_artists("Above & Beyond") == ["above beyond"]
    assert split_artists("Chase & Status") == ["chase status"]
    assert split_artists("AC/DC") == ["ac dc"]
    assert split_artists("Tyler, the Creator") == ["tyler the creator"]
    assert split_artists("Nick Cave & the Bad Seeds") == ["nick cave the bad seeds"]
    assert split_artists("USAO & Kobaryo feat. Camellia") == ["usao", "kobaryo", "camellia"]
    assert split_artists("Kendrick Lamar, SZA") == ["kendrick lamar", "sza"]
    assert split_artists("Above & Beyond feat. Richard Bedford") == ["above beyond", "richard bedford"]

    # DATA-01: YYYY Remaster / Digital Master regex
    assert norm_title("Dreams - 2004 Remaster") == "dreams"
    assert norm_title("After Dark - 2015 Remastered Version") == "after dark"
    assert norm_title("Bizarre Love Triangle - 2024 Digital Master") == "bizarre love triangle"

    # FM-4: spam/digest detection & Bandcamp/SoundCloud/seed slug extraction
    assert is_spam_or_digest_title("MRX-039 VK2 XFD")
    assert is_spam_or_digest_title("Revoluntion BeatZ(Album Sample)")
    assert is_spam_or_digest_title("Track [From GTAVI: Original Score]")
    assert is_spam_or_digest_title("Obejrzano: Some Video")
    assert not is_spam_or_digest_title("With You Friends")
    assert "usao" in extract_url_artist_slugs("https://usao.bandcamp.com/track/onslaught", "mb-bandcamp:usao")
    assert "massive new krew" in extract_url_artist_slugs("https://soundcloud.com/massive-new-krew/x")

    # FM-4: remaster & acoustic duplicate dedup utility
    artists = ["Fleetwood Mac", "Fleetwood Mac", "New Artist", "Known Dup", "Spammer"]
    titles = ["Dreams", "Dreams - 2004 Remaster", "Fresh Track", "Onslaught", "Album Sample XFD"]
    emb = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.99, 0.14, 0.0, 0.0],  # remaster duplicate
            [0.0, 1.0, 0.0, 0.0],    # unique fresh track
            [0.0, 0.0, 1.0, 0.0],    # exact acoustic match to library!
            [0.0, 0.0, 0.0, 1.0],    # spam title
        ],
        dtype=np.float32,
    )
    lib_emb = np.array([[0.0, 0.0, 0.999, 0.04]], dtype=np.float32)
    kept = dedup_remaster_indices(
        [0, 1, 2, 3, 4], artists, titles, embeddings=emb, library_embeddings=lib_emb
    )
    assert kept.tolist() == [0, 2]


# ---------------------------------------------------------------------------
# 4. Personal Library, Ingestion & Serving (PERS-01..03, SERV-01..05, ING-01..02)
# ---------------------------------------------------------------------------


def test_pers01_pers02_feedback_cutoff_and_compilation_hard_negatives(tmp_path):
    from eigenrhythm.config import config_from_dict
    from eigenrhythm.db import connect
    from eigenrhythm.ingest.matching import hard_negatives
    from eigenrhythm.model.data import EmbeddingStore, build_universe, make_labels

    cfg = config_from_dict({"paths": {"db": str(tmp_path / "lib.db")}}, tmp_path)
    con = connect(cfg.path("paths.db"))
    # Insert 1 genuine single-artist album (3 tracks) + 1 multi-artist compilation folder (5 tracks, diff artists)
    # + 1 giant 40-track same-artist folder (>30 cap)
    tid = 1
    for i in range(3):
        con.execute(
            "INSERT INTO tracks (id, path, rel_path, folder, artist, album, title, norm_artist, norm_album, norm_title) "
            "VALUES (?, ?, ?, 'RealAlbum', 'SoloArtist', 'Real Album', ?, 'soloartist', 'real album', ?)",
            (tid, f"/m/{tid}.flac", f"RealAlbum/{tid}.flac", f"Song {i}", f"song {i}"),
        )
        tid += 1
    for i in range(5):
        con.execute(
            "INSERT INTO tracks (id, path, rel_path, folder, artist, album, title, norm_artist, norm_album, norm_title) "
            "VALUES (?, ?, ?, 'SDVX_Comp', ?, 'SDVX', ?, ?, 'sdvx', ?)",
            (tid, f"/m/{tid}.flac", f"SDVX_Comp/{tid}.flac", f"Artist{i}", f"Track {i}", f"artist{i}", f"track {i}"),
        )
        tid += 1
    for i in range(35):
        con.execute(
            "INSERT INTO tracks (id, path, rel_path, folder, artist, album, title, norm_artist, norm_album, norm_title) "
            "VALUES (?, ?, ?, 'HugeDump', 'BulkArtist', 'Bulk', ?, 'bulkartist', 'bulk', ?)",
            (tid, f"/m/{tid}.flac", f"HugeDump/{tid}.flac", f"Bulk {i}", f"bulk {i}"),
        )
        tid += 1

    # Add pre-cutoff play and post-cutoff feedback + skip_events for PERS-01
    con.execute("INSERT INTO feedback (ts, item_type, item_id, action, value) VALUES (500, 'track', 1, 'love', 1.0)")
    con.execute("INSERT INTO feedback (ts, item_type, item_id, action, value) VALUES (1500, 'track', 2, 'hate', 1.0)")
    con.execute("INSERT INTO skip_events (play_id, ts, track_id, source) VALUES (1, 1600, 3, 'spotify')")
    con.commit()

    # PERS-02: playing track 1 (5x), track 4 in SDVX_Comp (10x), track 9 in HugeDump (10x)
    pc = {1: 10, 4: 10, 9: 10}
    hns = hard_negatives(con, pc, max_plays=1, sibling_min=5)
    assert hns == {2, 3}  # ONLY same-artist album siblings! Zero compilation or >30-folder poisoning!

    # PERS-01: feedback & skip_events strictly filtered by ts < cutoff=1000
    keys = [f"track:{i}" for i in range(1, tid)]
    store = EmbeddingStore(
        keys,
        np.zeros((len(keys), 3, 3, 8), dtype=np.float16),
        np.zeros((len(keys), 3, 8), dtype=np.float16),
    )
    uni = build_universe(cfg, store)
    lab = make_labels(cfg, uni, cutoff=1000, include_feedback=True)
    idx_map = {k: i for i, k in enumerate(lab.train_keys)}
    assert lab.intensity[idx_map["track:1"]] > 0.0   # ts=500 < 1000 included
    assert lab.intensity[idx_map["track:2"]] == 0.0  # ts=1500 >= 1000 excluded!
    assert lab.intensity[idx_map["track:3"]] == 0.0  # ts=1600 >= 1000 excluded!
    con.close()


def test_pers03_eps_ratio_whitening_scale():
    from eigenrhythm.bench.personal_p6f import _fit_eps_ratio_whitener

    # Synthetic unit-norm 512-d cone with mean_eig ~ 0.001 (where raw lam=0.025 was 440x too large!)
    rng = np.random.default_rng(13)
    N, D = 300, 128
    cone = rng.standard_normal((1, D))
    cone /= np.linalg.norm(cone)
    X = 1.5 * cone + 0.15 * rng.standard_normal((N, D))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    w_s = _fit_eps_ratio_whitener(X, k=64, eps_ratio=0.005, seed=7)
    w_m = _fit_eps_ratio_whitener(X, k=64, eps_ratio=0.05, seed=7)
    assert w_s.lam < 1e-4
    assert w_m.lam > w_s.lam * 5.0
    Z_s = w_s.transform(X, l2_norm=True)
    # Whitened embeddings must be nearly isotropic (mean off-diag cos near 0)
    gram = Z_s @ Z_s.T
    off = gram[~np.eye(N, dtype=bool)]
    assert abs(float(off.mean())) < 0.05


def test_serv01_serv02_serv03_serv04_serv05(tmp_path):
    from eigenrhythm.db import connect
    from eigenrhythm.encoder_v1.compat import EncoderV1Store, to_signed_maxsim_inputs
    from eigenrhythm.find import _stem_unit_vectors
    from eigenrhythm.model import bandit
    from eigenrhythm.model.data import EmbeddingStore

    # SERV-01: _stem_unit_vectors centers + removes dominant PC1 so random-pair cos is NOT ~0.998!
    rng = np.random.default_rng(29)
    N, C = 40, 32
    pc1 = rng.standard_normal((1, 1, 1, C)).astype(np.float32)
    pc1 /= np.linalg.norm(pc1)
    stems = np.zeros((N, 3, 4, 3, C), dtype=np.float32)
    stems[:, :, 0] = 20.0 * pc1 + 0.2 * rng.standard_normal((N, 3, 3, C)).astype(np.float32)
    keys = [f"track:{i}" for i in range(N)]
    store = EmbeddingStore(
        keys,
        np.zeros((N, 3, 3, C), dtype=np.float16),
        np.zeros((N, 3, 16), dtype=np.float16),
        v2_keys=keys,
        omar_temporal=np.zeros((N, 3, 2, 3, C), dtype=np.float16),
        omar_stems=stems.astype(np.float16),
        stem_active=np.ones((N, 3, 4), dtype=bool),
        dynamics=np.full((N, 3, 16), -0.3, dtype=np.float16),
    )
    vecs, pres = _stem_unit_vectors(store, keys, stem_idx=0)
    assert pres.all()
    gram = vecs @ vecs.T
    off = gram[~np.eye(N, dtype=bool)]
    assert float(np.median(off)) < 0.25  # previously ~0.998!

    # SERV-04: missing v2 keys get catalog-mean dynamics imputation instead of 0.0!
    store_ext = EmbeddingStore(
        keys + ["track:999"],
        np.zeros((N + 1, 3, 3, C), dtype=np.float16),
        np.zeros((N + 1, 3, 16), dtype=np.float16),
        v2_keys=keys,
        omar_temporal=store.omar_temporal,
        omar_stems=store.omar_stems,
        stem_active=store.stem_active,
        dynamics=store.dynamics,
    )
    v2_out = store_ext.get_v2_arrays(["track:0", "track:999"], fields=("dynamics",))
    assert np.allclose(v2_out["dynamics"][1], -0.3, atol=1e-2)

    # SERV-02: compat preserves dynamics_16[..., 4:8] and round-trips clap2_emb
    sc = torch.randn(2, 1, 5, 6, 32)
    sa = torch.full((2, 1, 6, 4), 0.9)
    mu = torch.randn(2, 1, 16)
    cf = torch.randn(2, 16)
    dyn = torch.zeros(2, 1, 16)
    dyn[..., 4:8] = torch.tensor([0.4, 0.3, 0.2, 0.1])
    ms_in = to_signed_maxsim_inputs(sc, sa, mu, cf, dyn)
    assert torch.allclose(ms_in["raw_dynamics"][..., 4:8], dyn[..., 4:8], atol=1e-6)

    c2 = np.random.default_rng(1).standard_normal((2, 1, 16)).astype(np.float32)
    enc_st = EncoderV1Store.from_float_arrays(
        ["c:1", "c:2"], sc.numpy(), sa.numpy(), mu.numpy(), cf.numpy(), dyn.numpy(),
        np.zeros((2, 1, 6), dtype=np.float32), clap2_emb=c2,
    )
    assert enc_st.clap2_emb is not None and enc_st.clap2_emb.shape == (2, 1, 16)
    v2_enc = enc_st.get_v2_arrays(["c:1"], fields=("dynamics",))
    assert np.allclose(v2_enc["dynamics"][0, 0, 4:8], [0.4, 0.3, 0.2, 0.1], atol=1e-2)

    # SERV-03: db schema default for bandit_arms is 0,0 and reset_arms_on_retrain clears stale rewards
    tmp_db = tmp_path / "test_wave0_serv03.db"
    con = connect(tmp_db)
    con.execute("INSERT INTO bandit_arms (item_type, item_id) VALUES ('candidate', 1)")
    a0, b0 = con.execute("SELECT alpha, beta FROM bandit_arms WHERE item_id=1").fetchone()
    assert a0 == 0.0 and b0 == 0.0
    bandit.record_feedback(con, "candidate", 1, "completed")
    assert con.execute("SELECT alpha FROM bandit_arms WHERE item_id=1").fetchone()[0] > 0.0
    bandit.reset_arms_on_retrain(con)
    assert tuple(con.execute("SELECT alpha, beta FROM bandit_arms WHERE item_id=1").fetchone()) == (0.0, 0.0)
    con.close()


def test_serv05_opensubsonic_submission_false_is_noop(world):
    from fastapi.testclient import TestClient
    from eigenrhythm.db import connect
    from eigenrhythm.server.app import create_app

    app = create_app(world["cfg"])
    c = TestClient(app)
    auth = {"u": "me", "p": "pw", "v": "1.16.1", "c": "test", "f": "json"}
    con = connect(world["cfg"].path("paths.db"))
    n_before = con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    con.close()

    r_np = c.get("/rest/scrobble", params={**auth, "id": "c1", "submission": "false"}).json()["subsonic-response"]
    assert r_np["status"] == "ok"
    con = connect(world["cfg"].path("paths.db"))
    n_after_np = con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    con.close()
    assert n_after_np == n_before  # Now-Playing ping must NOT add positive feedback!


def test_ing01_ing02_lists_takeout_and_listenbrainz(tmp_path):
    from eigenrhythm.config import config_from_dict
    from eigenrhythm.db import connect
    from eigenrhythm.ingest.listenbrainz import _extract_listen, sync_api
    from eigenrhythm.ingest.lists import harvest_list
    from eigenrhythm.ingest.takeout import parse_date

    # ING-01: unique chunk prefixes + bucket='history' preservation on conflict
    cfg = config_from_dict({
        "paths": {"db": str(tmp_path / "lib.db"), "chunks_dir": str(tmp_path / "chunks"),
                  "previews_dir": str(tmp_path / "previews")},
        "harvest": {"deezer_base": "https://dz.test", "audio_resolvers": ["deezer"], "user_agent": "test"},
    }, tmp_path)
    con = connect(cfg.path("paths.db"))
    con.execute(
        "INSERT INTO candidates (source, source_id, bucket, query, artist, title, norm_artist, norm_title) "
        "VALUES ('deezer', '777', 'history', 'ytm-history', 'HistArt', 'HistSong', 'histart', 'histsong')"
    )
    con.commit()
    con.close()

    csv_p = tmp_path / "list1.csv"
    csv_p.write_text("Artist,Title\nHistArt,HistSong\n", encoding="utf-8")

    def dz_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{
            "id": 777, "title": "HistSong", "duration": 200, "rank": 10, "readable": True,
            "preview": "https://cdn.test/777.mp3", "link": "https://dz.test/777",
            "artist": {"name": "HistArt"}, "album": {"title": "Alb"},
        }]})

    harvest_list(cfg, csv_p, bucket="outside", download=False, include_heard=True, transport=httpx.MockTransport(dz_handler))
    con = connect(cfg.path("paths.db"))
    bkt, qry = con.execute("SELECT bucket, query FROM candidates WHERE source='deezer' AND source_id='777'").fetchone()
    con.close()
    assert bkt == "history" and qry == "ytm-history"  # NEVER overwritten to 'outside'!

    # ING-02: Takeout parses numeric & non-EU timezones accurately
    t_utc = parse_date("Dec 12, 2025, 8:15:00 PM UTC")
    t_u2 = parse_date("Dec 12, 2025, 8:15:00 PM UTC+2")
    t_g2 = parse_date("Dec 12, 2025, 8:15:00 PM GMT+02:00")
    t_ist = parse_date("Dec 12, 2025, 8:15:00 PM IST")
    t_aest = parse_date("Dec 12, 2025, 8:15:00 PM AEST")
    assert t_utc is not None and t_u2 == t_g2 == t_utc - 2 * 3600
    assert t_ist == t_utc - (5 * 3600 + 30 * 60)
    assert t_aest == t_utc - 10 * 3600

    # ING-02: ListenBrainz NEVER stores recording_msid as recording_mbid + backfill fetches older listens!
    rec_msid_only = {
        "listened_at": 1700000100,
        "recording_msid": "11111111-1111-1111-1111-111111111111",
        "track_metadata": {"artist_name": "Art", "track_name": "Song"},
    }
    extracted = _extract_listen(rec_msid_only)
    assert extracted is not None and extracted[4] is None

    cfg_lb = config_from_dict({
        "paths": {"db": str(tmp_path / "lb.db")},
        "listenbrainz": {"user": "tester", "base_url": "https://lb.test/1"},
    }, tmp_path)
    # Seed 1 newer listen, then backfill older listens
    con_lb = connect(cfg_lb.path("paths.db"))
    con_lb.execute(
        "INSERT INTO listenbrainz_listens (ts, artist, title, norm_artist, norm_title) "
        "VALUES (1700000500, 'A', 'New', 'a', 'new')"
    )
    con_lb.commit()
    con_lb.close()

    seen_max_ts: list[str | None] = []

    def lb_backfill_handler(request: httpx.Request) -> httpx.Response:
        seen_max_ts.append(request.url.params.get("max_ts"))
        return httpx.Response(200, json={
            "payload": {"listens": [
                {"listened_at": 1700000100, "track_metadata": {"artist_name": "A", "track_name": "Old"}},
            ]}
        })

    res_bf = sync_api(cfg_lb, backfill=True, count=10, transport=httpx.MockTransport(lb_backfill_handler))
    assert seen_max_ts == ["1700000500"]
    assert res_bf["inserted"] == 1 and res_bf["total_listenbrainz"] == 2
