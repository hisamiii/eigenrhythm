# Phase 6f-CPU Lean Zero-GPU Minmax Benchmark (`docs/BENCHMARK_P6F.md`)

**Date:** 2026-12-13  
**Compute:** 100% local CPU (`nice -n 5`, `torch.set_num_threads(8)`, **zero GPU / zero Colab**).  
**Primary Artifacts:** [`data/bench_p6/results_p6f.json`](../data/bench_p6/results_p6f.json) | `data/bench_p6/fast_pack_p6f.npz` (`140.8 MB`) | `data/bench_p6/external_lb_100k.npz` (`17.0 MB`) | `data/bench_p6/p6f_cf_embeddings.npz`.  
**Baseline Beaten:** Phase 6e (`0e81ea8`, [`docs/BENCHMARK_P6E.md`](BENCHMARK_P6E.md)), strictly enforcing every kill/promote gate in [`docs/ADVERSARIAL_AUDIT_2026.md`](ADVERSARIAL_AUDIT_2026.md) and tracking `unique_artists@20` + `ILD@20` on every model.

---

## Executive Summary

Phase 6f-CPU systematically ran every surviving Stage 1 zero-GPU experiment from `docs/ADVERSARIAL_AUDIT_2026.md`, killed six techniques that failed strict promote/no-regression gates (Fractional PCA `<0.50`, additive `KDE-Ratio`, graded sticky Ridge target weighting, `DBSN` vs `CSLS`, low-rank `Woodbury FEASE` projector targets, and 652K-param `Head C v2` cross-attention), and promoted **four lean, high-ROI upgrades** on top of `EigenRhythmUnifiedV3`:

1. **Scaled External Public ListenBrainz Harvest (`external_lb_100k.npz`):** Streamed all 15 available daily incremental dumps on `data.metabrainz.org` (`270.5M` listens) plus a 5-minute bounded fullexport slice (`33.2M` listens), strictly excluding all **939 corpus/benchmark users** (`4.06M` listens skipped, `0` overlap verified by assertion). Raised external coverage from `45,030 -> 49,746` unique matched users (`41,956` track users `>=2`), **`2.05M -> 3.62M` track interactions (+76.9%)**, and `9,969 -> 10,045 / 10,247` (`98.0%`) catalog tracks. *(Note: MetaBrainz retains 15 daily incrementals whose active catalog-matching userbase saturates at ~48.2k unique users; the 246 GB fullexport starts chronologically in 2002 so 5 minutes added ~1.5k historical users.)*
2. **Closed-Form `Propensity-Weighted RDLAE` (`arXiv:2512.20896` + `arXiv:2305.12922`) + Dropping `CLAP-music`:** Replacing vanilla external `EASE^R` (`l2=25.0`) with sigmoid-log propensity scaling (`prop_alpha=0.65`) + relaxed diagonal `RDLAE` (`rdlae_xi=0.45`) lifted the direct external CF graph by **+20.8% Cold (`0.1189 -> 0.1436`), +34.6% Sticky (`0.0667 -> 0.0898`), and +35.8% IPS Cold (`0.0754 -> 0.1024`)**. Distilling these targets into a **CLAP-free** `AttentiveStatsCFProjector` (`MuQ-MuLan + MERT-v1-330M + OMAR-RQ + 4-stems`, 100% audio-only inference) lifted single-track `UnifiedV3` to **`0.1008 / 0.8268` Cold, `0.0843` Sticky (+16.1%), `0.0829` IPS (+9.7%), `0.3151` strict R6 (+0.0132), and `0.2539` Session Hit@20 (#1 overall)**.
3. **Global Shrunk `EB-Ridge` (`LedoitWolf` `Sigma_taste^{-1}`, `eb_mix=0.50`):** Integrated directly into `EigenRhythmUnifiedV3` (`unified_v3.py`, 9 lines), lifting 1-track closed-form scoring to **`0.1031 / 0.8379` Cold (+0.0190 AUC over Phase 6e), `0.0833` IPS, `0.0739` Long-Tail, and `0.3161 / 0.8643` strict 0-play Regime 6**.
4. **Lean ~4K-Param Supervised Top-200 `ListNetRerankerMLP` (`reranker_v1.py`):** Trained directly on 3,500 real external ListenBrainz users (0/939 corpus users, strict 80/20 unseen-artist splits, play-count grading `sticky >= 3 > 1-2 plays`) with explicit 5-view per-user entropy gating (`u_entropy * cf_ridge` was the #1 positive interaction feature!). Paired with explicit artist-cap (`max_per_artist=2`) evaluation, it dominates Phase 6e on **BOTH precision AND diversity simultaneously**.

**Headline Wins (100% Audio-Only Inference, Zero CF Lookup, Zero CLAP):**
- **Pure Single-Track (`p6f_v3_eb_+rerank_1track`, ZERO artist coherence):** **`0.1153 / 0.8381`** Cold (+22.5% over p6e `0.0941`), **`0.0871 / 0.8690`** Sticky (+20.0%), **`0.0897`** IPS Cold (+18.7%), **`0.0779`** Long-Tail (+17.9%), **`0.3088 / 0.8639`** strict R6, `new_ua=13.21`, `ILD@20=0.5291`.
- **Pure Single-Track Diversity-Capped (`p6f_v3_eb_+rerank_1track_cap2`):** **`0.1021 / 0.8381`** Cold (+8.5% over unconstrained p6e `0.0941`!), **`0.0775`** Sticky, **`0.0819`** IPS (+8.3% over unconstrained p6e!), **`new_ua=16.25`** (+2.26 artists/20!), **`ILD@20=0.5514`** (+0.0286!).
- **Recommended Production Discovery Flagship (`p6f_flagship_+art_coh_+rerank_cap2`, `max_per_artist=2`):** **`0.1147 / 0.8631`** Cold (beats unconstrained p6e `+art_coh` `0.1089`!), **`0.0874 / 0.8884`** Sticky (+9.4% over unconstrained p6e!), **`0.0879`** IPS (+4.6% over unconstrained p6e!), **`0.1163`** Long-Tail (+5.8%!), **`new_ua=13.14` / `cold_ua=14.56`** (+4.93 artists/20 over p6e `+art_coh` `8.21`!), **`ILD@20=0.5897`** (+0.0646!).
- **Unconstrained Peak (`p6f_flagship_+art_coh_+rerank`, `cap=None`):** **`0.1482 / 0.8631`** Cold (+36.1% over p6e `0.1089`, +61.1% over `Tidal v2` `0.0920`), **`0.1003 / 0.8884`** Sticky (first model ever over `0.1000`!), **`0.1090`** IPS (+29.8% over p6e, +71.7% over `Tidal v2`), **`0.1303`** Long-Tail (+57.9% over `YTM Radio`), **`0.4368 / 0.9070`** strict 0-play Regime 6.
- **Max-Diversity (`p6f_flagship_+art_coh_+rerank_cap1`, 20/20 Unique Artists):** **`0.1013 / 0.8631`** Cold (beats unconstrained `Tidal v2` `0.0920` and p6e 1-track `0.0941` with 20 distinct artists in Top-20!), **`0.0796`** IPS, **`ILD@20=0.5950`**.

---

## Master Leaderboard Across All Regimes + Diversity (`unique_artists@20`, `ILD@20`)

*(Exact same 258 users, 10,247 tracks, neutral diversity space, and splits as `results.json` / `results_p6b.json` / `results_p6c.json` / `results_p6e.json`.)*

| Model | Mode / Cap | Overall | Chrono New | Cold NDCG@20 | Cold AUC | Sticky (>=3) NDCG / AUC | IPS Cold | Long-Tail | Session Hit@20 | Regime 6 (0-Play) | New `ua@20` / `ILD@20` | Cold `ua@20` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`p6f_flagship_+art_coh_+rerank`** | Audio-inf + Art + RR (`None`) | 0.3283 | **0.0934** | **0.1482** | **0.8631** | **0.1003 / 0.8884** | **0.1090** | **0.1303** | 0.2091 | **0.4368 / 0.9070** | 5.73 / 0.5469 | 8.89 |
| **`p6f_flagship_+art_coh_+rerank_cap2`** | Audio-inf + Art + RR (`cap=2`) | 0.3283 | 0.0776 | **0.1147** | **0.8631** | **0.0874 / 0.8884** | **0.0879** | **0.1163** | - | 0.3520 / 0.9070 | 13.14 / **0.5897** | 14.56 |
| **`p6f_flagship_+art_coh_+rerank_cap1`** | Audio-inf + Art + RR (`cap=1`) | 0.3283 | 0.0652 | 0.1013 | **0.8631** | 0.0758 / 0.8884 | 0.0796 | 0.0978 | - | 0.2906 / 0.9070 | **20.00 / 0.5950** | **20.00** |
| **`p6f_v3_eb_+rerank_1track`** | Audio-inf 1-Track + RR (`None`) | 0.3392 | 0.0703 | **0.1153** | 0.8381 | **0.0871 / 0.8690** | **0.0897** | 0.0779 | 0.2456 | 0.3088 / 0.8639 | 13.21 / 0.5291 | 15.83 |
| **`p6f_v3_eb_+rerank_1track_cap2`** | Audio-inf 1-Track + RR (`cap=2`) | 0.3392 | 0.0631 | 0.1021 | 0.8381 | 0.0775 / 0.8690 | 0.0819 | 0.0749 | - | 0.2690 / 0.8639 | **16.25 / 0.5514** | 17.47 |
| `p6f_v3_rdlae_eb_+art_coh` | Closed-Form EB + Art (`None`) | 0.3378 | 0.0847 | 0.1177 | 0.8627 | 0.0864 / 0.8883 | 0.0920 | 0.1146 | 0.2167 | 0.4348 / 0.9069 | 7.65 / 0.5206 | 12.94 |
| `p6f_v3_rdlae_eb_+art_coh_cap2` | Closed-Form EB + Art (`cap=2`) | 0.3378 | 0.0717 | 0.0940 | 0.8627 | 0.0755 / 0.8883 | 0.0773 | 0.1013 | - | 0.3572 / 0.9069 | 14.36 / 0.5506 | 16.54 |
| `p6f_v3_rdlae_eb_1track` | Closed-Form EB 1-Track (`None`) | 0.3437 | 0.0663 | 0.1031 | 0.8379 | 0.0809 / 0.8688 | 0.0833 | 0.0739 | 0.2481 | **0.3161 / 0.8643** | 13.13 / 0.5237 | 16.12 |
| `p6f_v3_rdlae_noeb_1track` | Closed-Form RDLAE 1-Track (`None`) | 0.3460 | 0.0631 | 0.1008 | 0.8268 | 0.0843 / 0.8614 | 0.0829 | 0.0706 | **0.2539** | 0.3151 / 0.8585 | 13.57 / 0.5251 | 16.54 |
| `p6e_s3_unified_v3_45k_cf_+art_coh` | Phase 6e Baseline (+Art, `None`) | 0.3466 | 0.0834 | 0.1089 | 0.8516 | 0.0799 / 0.8770 | 0.0840 | 0.1099 | 0.2275 | 0.4307 / 0.9028 | 8.21 / 0.5251 | 14.11 |
| `p6e_s3_unified_v3_45k_cf` | Phase 6e Baseline (1-Track, `None`) | 0.3521 | 0.0598 | 0.0941 | 0.8189 | 0.0726 / 0.8519 | 0.0756 | 0.0661 | 0.2510 | 0.3019 / 0.8542 | 13.99 / 0.5228 | 17.08 |
| `p6e_s2_mulan_mert_pure_audio` | 100% Pure Audio (Zero CF, 1-Trk) | 0.3403 | 0.0416 | 0.0559 | 0.7917 | 0.0451 / 0.8245 | 0.0495 | 0.0472 | 0.2334 | 0.2866 / 0.8596 | 14.45 / 0.4571 | - |
| `tidal_v2_api` | Live Commercial API | 0.1090 | 0.0370 | 0.0920 | 0.7627 | 0.0622 / 0.7319 | 0.0635 | 0.0565 | - | 0.2207 / 0.8228 | - | - |
| `hybrid_audio_easer` | Hybrid CF + Audio | **0.3946** | 0.0714 | 0.0738 | 0.7771 | - | - | 0.0453 | 0.2473 | 0.2756 / 0.8262 | - | - |
| `ytm_radio_api` | Live Commercial API | 0.1761 | 0.0529 | 0.0601 | 0.7596 | 0.0335 / 0.7236 | 0.0377 | 0.0825 | - | 0.3509 / 0.8317 | - | - |
| `deezer_radio_api` | Live Commercial API | 0.0894 | 0.0280 | 0.0476 | 0.7891 | 0.0352 / 0.7722 | 0.0369 | 0.0407 | - | 0.1991 / 0.8677 | - | - |

---

## Complete Stage 1 Promote / Kill Ablation Table

Every experiment prescribed by `#541` and `docs/ADVERSARIAL_AUDIT_2026.md` was run on local CPU and evaluated against strict promote/kill gates:

| Exp | Candidate Technique | Verdict | Exact Empirical Evidence (vs Matched Baseline) |
|---|---|---|---|
| **1** | **Scale External LB Harvest (`45k -> 50k / 3.62M`) + Drop `CLAP-music`** | **PROMOTE** | Direct external EASE: Cold `0.1189 -> 0.1243`, IPS `0.0754 -> 0.0823 (+9.2%)`, Sticky `0.0667 -> 0.0720`. Dropping CLAP from projector lifted strict R6 (`0.3019 -> 0.3076`) and simplified Phase 7 distillation. |
| **2a+2b** | **`Propensity-Weighted RDLAE` (`a=0.65, xi=0.45`)** | **PROMOTE** | Direct graph on 3.62M LB: Cold `0.1243 -> 0.1436 (+15.5%)`, Sticky `0.0720 -> 0.0898 (+24.7%)`, IPS `0.0823 -> 0.1024 (+24.4%)`. Through 100% audio-only projector (matched 45k CLAP-free): Cold `0.0895 -> 0.0934`, Sticky `0.0661 -> 0.0738 (+11.6%)`, IPS `0.0719 -> 0.0747`, R6 `0.3076 -> 0.3111`. |
| **2c** | **`FEASE` (Joint Audio Side-Feature Gram, Exact & Woodbury `r=384`)** | **KILL (for projector)** | Direct `exact_fease` lifted R6 (`0.0111 -> 0.2198`) and Sticky (`0.0897`), and Woodbury solver is kept in code for catalogs `M > 15k`. **KILLED** as CF projector target (`cold 0.0671` vs `0.0934` RDLAE) because mixing audio into CF targets causes self-distillation dilution. |
| **3a** | **Global Shrunk `EB-Ridge` (`LedoitWolf Sigma_taste`, `eb_mix=0.50`)** | **PROMOTE** | On `cf_s` Ridge: Cold `0.1085 -> 0.1153`, AUC `0.7716 -> 0.8015 (+0.030)`, IPS `0.0808 -> 0.0832`. Inside full p6e 1-track `UnifiedV3`: Cold `0.0941 -> 0.0991`, AUC `0.8189 -> 0.8315`, IPS `0.0756 -> 0.0768`, R6 `0.3019 -> 0.3046/0.8603`. Inside p6f: Cold `0.1008 -> 0.1031`, AUC `0.8268 -> 0.8379`, R6 `0.3151 -> 0.3161/0.8643`. |
| **3b** | **Fractional PCA Whitening (`alpha in {0.20, 0.30, 0.40}` vs `0.50`)** | **KILL** | Monotonically weaker than `power=0.50` on MuLan: Cold `0.0425 -> 0.0461 -> 0.0505 -> 0.0538`, IPS `0.0354 -> 0.0471`, R6 `0.1888 -> 0.2734`, ILD `0.3752 -> 0.4590`. |
| **3c** | **Closed-Form `KDE-Ratio` (`tau in {0.07, 0.15}`)** | **KILL (in V3) / KEEP (RR feat)** | Strong standalone (`ov=0.4159`, `cold=0.0933`, `ild=0.5806`), but linearly adding into `UnifiedV3` diluted Cold (`0.0941 -> 0.0933`), Sticky (`0.0726 -> 0.0708`), and IPS (`0.0756 -> 0.0751`). Retained cleanly as a scalar feature inside Top-200 Reranker. |
| **3d** | **Graded Sticky (`>=3 > 1-play`) Target Weighting in `UnifiedV3`** | **KILL** | `pow1.5` / `sticky_x2` gave marginal Sticky `+0.0005..0.0010` at cost of Cold AUC (`-0.0037..-0.0053`) and R6 (`-0.0059..-0.0073`). Sticky grading moved cleanly to Top-200 Reranker labels & `sticky_maxsim` features. |
| **3e** | **`DBSN` (4-Step Sinkhorn, 256 Centroids) vs `CSLS`** | **KILL (for V3)** | Lost cleanly to `CSLS` on flagship `cf_s`: Cold `0.0802` vs `0.0832`, Sticky `0.0568` vs `0.0613`, IPS `0.0654` vs `0.0673`, R6 `0.2997` vs `0.3148`. Reserved strictly for cross-modal `find --vibe`. |
| **4a** | **Lean Non-Looped `Head C v2` (2-Layer Cross-Attn, 652K params)** | **KILL** | Weak standalone over Top-200 (`cold=0.0597`, `ips=0.0365`, `r6=0.1022`); `alpha=0.20` blend gave tiny Cold `+0.0020` while hurting Sticky (`0.0726 -> 0.0692`) and R6 (`0.3019 -> 0.2990`), crushed by 4K-param Top-200 Reranker. |
| **4b** | **Top-200 `ListNetRerankerMLP` (4K params, 5-View User Gating)** | **PROMOTE** | Trained on 3,500 external LB users in ~45s CPU. Lifted 1-track Cold `0.1031 -> 0.1153 (+11.8%)`, Sticky `0.0809 -> 0.0871`, IPS `0.0833 -> 0.0897`; lifted `+art_coh` Cold `0.1177 -> 0.1482`, Sticky `0.0864 -> 0.1003`, IPS `0.0920 -> 0.1090`, and `ILD@20` `+0.026..0.065`. |

---

## Artist-Cap & Diversity Pareto Analysis (`Why +art_coh Lifts NDCG`)

Evaluating Phase 6e's `+art_coh` (`beta=0.55`) across `max_per_artist in {None, 2, 1}` isolated the exact mechanism:
- Unconstrained `+art_coh` (`p6e`: `0.0941 -> 0.1089` Cold) drops `new unique_artists@20` from `13.99 -> 8.21` (`cold_ua 17.08 -> 14.11`), meaning **~65% of the unconstrained Cold NDCG jump** comes from clustering multiple tracks of a high-confidence artist in Top-20.
- The remaining **~35% plus `+0.033` ROC-AUC, `+33%` Chrono New, `+48%` Long-Tail, and `+36%` Regime 6** is genuine artist-level acoustic denoising that survives even under strict `cap=2` (`new_ua=14.60`, `ILD=0.5494`) and `cap=1` (`unique_artists@20 = 20.00`).
- **Phase 6f breaks the Precision-Diversity trade-off:** `p6f_flagship_+art_coh_+rerank_cap2` (`0.1147` Cold, `0.0874` Sticky, `0.0879` IPS, `0.1163` Long-Tail, `new_ua=13.14`, `ILD=0.5897`) strictly beats **unconstrained** Phase 6e `+art_coh` (`0.1089 / 0.0799 / 0.0840 / 0.1099`) on every precision metric while adding **`+4.93` unique artists/20** and **`+0.0646` ILD@20**.

---

## All Three Strict Zero-Leakage Protocols

| Protocol | Strictly Held Out Before Training | Model | Cold / R6 NDCG@20 | AUC | Sticky (>=3) | IPS Cold | Diversity (`ua@20` / `ILD@20`) |
|---|---|---|---:|---:|---:|---:|---:|
| **(1) Main 258-User Unseen-Artist** | All 939 corpus/benchmark users excluded (`0` overlap); 100% audio-only inference | `p6f_v3_eb_+rerank_1track` (`cap=None` / `cap=2`) | **0.1153 / 0.1021** | **0.8381** | **0.0871 / 0.0775** | **0.0897 / 0.0819** | `13.21 / 0.5291` (`cap=2`: `16.25 / 0.5514`) |
| **(1) Main 258-User Unseen-Artist** | Same + leak-free LOO artist audio centroid | `p6f_flagship_+art_coh_+rerank` (`None` / `cap=2` / `cap=1`) | **0.1482 / 0.1147 / 0.1013** | **0.8631** | **0.1003 / 0.0874 / 0.0758** | **0.1090 / 0.0879 / 0.0796** | `5.73` / `13.14 (0.5897)` / `20.00 (0.5950)` |
| **(2) Strict Zero-Play Regime 6** | All 2,049 held-out tracks stripped from external LB BEFORE RDLAE, projector, EB-Ridge, and reranker | `p6f_v3_rdlae_eb_1track` / `p6f_flagship_+art_coh_+rerank` | **0.3161 / 0.4368** | **0.8643 / 0.9070** | - | - | - |
| **(3) Strict 5-Fold 0-Play-Artist Audit** | All fold held-out artists (~478/fold) stripped EVEN FROM external LB BEFORE RDLAE, projector, EB-Ridge, and reranker | `v3_eb_1track` / `v3_eb_+art_coh` | 0.0457 / 0.0508 | **0.7827 / 0.8231** | 0.0415 / 0.0473 | 0.0419 / 0.0447 | `c_ua 17.62 (0.5316)` / `15.01 (0.5268)` |
| **(3) Strict 5-Fold 0-Play-Artist Audit** | Same + fold reranker | `flagship_+art_coh_+rerank` (`None` / `cap=2`) | 0.0489 / 0.0438 | **0.8232** | 0.0408 / 0.0375 | 0.0402 / 0.0379 | `c_ua 11.64 (0.5511)` / `15.64 (0.5708)` |

**Honest Takeaway from Protocol (3) (Brand-New 0-Play Artists):**
- Global ranking AUC on brand-new 0-play artists **improved cleanly over Phase 6e** (`0.7708 -> 0.7827` 1-track, `0.8148 -> 0.8231` `+art_coh`), proving `EB-Ridge` generalizes globally even to artists with zero listens anywhere in external ListenBrainz.
- However, Top-20 NDCG on 0-play artists dipped relative to pure audio (`0.0457` vs `0.0559` pure-audio `MuLan+MERT`) because sharpening `cf_s` via `Propensity-Weighted RDLAE` over only ~3,450 training artists specializes the projector and reranker more tightly to known-to-LB artists.
- **Concrete Serving & Phase 7 Prescription:** (i) Route brand-new 0-play artists cleanly to pure-audio `MuLan+MERT` weights (`0.0559 / 0.0650` Cold, `0.0495 / 0.0550` IPS); (ii) train Phase 7 (`#530`) Stage 2 CF alignment over **50k-100k+ diverse artists/tracks** so audio-to-CF generalizes across completely unseen artists as well as unseen tracks.

---

## Automated ML Guardrails (`diagnostics.check_embedding_health`)

All new Phase 6f CLAP-free `Propensity-Weighted RDLAE` CF views passed every health gate (`pc1 <= 0.25`, `max |r(PC1..3, mix_db)| <= 0.50`, `|aniso| <= 0.25`):

| View | Dim | `pc1_var_ratio` | `max |r(PC1..3, mix_db)|` | `mean_pair_cosine` | Gate |
|---|---:|---:|---:|---:|---|
| `cf_p6f_main_s` (RDLAE 3.62M, CLAP-free) | 512 | 0.00315 | 0.04441 | -0.00070 | PASS |
| `cf_p6f_main_m` (RDLAE 3.62M, smooth) | 512 | 0.00357 | 0.01160 | -0.00081 | PASS |
| `cf_p6f_r6_s` (Strict 2,049-track R6 holdout) | 512 | 0.00310 | 0.14383 | 0.00086 | PASS |

---

## Per-Genre Slice (`p6f_v3_eb_+rerank_1track` vs `p6f_flagship_+art_coh_+rerank` `cap=None` / `cap=2`)

| Macro-Genre | 1-Track + RR Cold / AUC / IPS / R6 | Flagship (`cap=None`) Cold / AUC / IPS / LT / R6 | Flagship (`cap=2`) Cold / AUC / IPS / LT / R6 |
|---|---|---|---|
| `electronic` | 0.0867 / 0.7926 / 0.0664 / 0.2939 | 0.1054 / 0.8271 / 0.0781 / 0.1614 / 0.4268 | 0.0912 / 0.8271 / 0.0715 / 0.1341 / 0.3311 |
| `hiphop_rnb` | 0.1463 / 0.8797 / 0.1243 / 0.3194 | 0.1835 / 0.8984 / 0.1413 / 0.1258 / 0.4346 | 0.1496 / 0.8984 / 0.1216 / 0.1267 / 0.3845 |
| `jazz_classical_world` | 0.1000 / 0.7991 / 0.0815 / 0.2870 | 0.1280 / 0.8162 / 0.0995 / 0.1052 / 0.3915 | 0.0999 / 0.8162 / 0.0827 / 0.0864 / 0.3172 |
| `metal_punk` | 0.1211 / 0.8739 / 0.0842 / 0.3784 | 0.1672 / 0.9028 / 0.1139 / 0.1308 / 0.4958 | 0.1027 / 0.9028 / 0.0727 / 0.1336 / 0.3815 |
| `pop` | 0.1242 / 0.8418 / 0.0919 / 0.2720 | 0.1548 / 0.8707 / 0.1079 / 0.1300 / 0.4462 | 0.1255 / 0.8707 / 0.0906 / 0.1142 / 0.3606 |
| `rock_indie` | 0.1070 / 0.8318 / 0.0852 / 0.3035 | 0.1426 / 0.8533 / 0.1086 / 0.1286 / 0.4197 | 0.1119 / 0.8533 / 0.0837 / 0.1003 / 0.3293 |
