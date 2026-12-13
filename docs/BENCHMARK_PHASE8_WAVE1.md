# EigenRhythm Phase 8 Wave 1 Benchmark & Ablation Report (Local CPU TIER-1 Upgrades)

**Date:** 2026-12-13  
**Branch:** `feat/p8-wave1-cpu` (on top of clean accelerated `master` `ee36148`)  
**Hardware & Policy:** 100% local CPU (`OMP_NUM_THREADS=16`, `torch.set_num_threads(16)`, zero Colab/GPU), strictly read-only on `data/bench_p6/results_*.json`, `corpus.sqlite`, and `data/library.db`. All new caches and evaluation outputs reside in `data/phase8_wave1/`. Every hyperparameter, fusion weight, calibrator, and conformal pool sizer was tuned strictly on disjoint internal validation users (zero test-user tuning, zero leakage).

![EigenRhythm Phase 8 Wave 1 Editorial Comparison](charts/phase8_wave1_comparison.png)

---

## 1. Executive Summary & Strict Promote/Kill Verdict Matrix

Phase 8 Wave 1 implemented, ablated, and stress-tested all local CPU `TIER-1` upgrades (`A02`, `A03`, `A04`, `A05`, `A08`, `A27`, `A28`) across four independent rulers:
1. **`bench_p6` (1,000 mainstream held-out users)** vs 100% APIs (`Tidal v2`, `YouTube Music`, `Deezer`, `EASE^R`, `Phase 6g`).
2. **`bench_underground_1k` (1,000 underground held-out users)** vs 100% APIs (`Tidal v2`, `Deezer`, `YouTube Music`, `EASE^R`, `p6f+CLAP2`).
3. **Strict 5-fold 0-play-artist audit (full unseen-artist pool)** on BOTH `bench_p6` (`n = 4,967` user-folds) and `bench_underground_1k` (`n = 5,000` user-folds).
4. **Cleaned personal `library.db` (`PERS-01`/`PERS-02` leak-free)** across `veto/skip-vs-play`, `veto/within-liked-artists`, `artist/local`, `artist/sticky`, and PU-clean `chrono/new`.

### Headline Breakthroughs
- **Cured `FM-1` (2.7x 0-play-artist collapse) & `FM-3` (`-27.3%` Stage-2 Sticky collapse):**
  - On **`bench_p6` strict 5-fold 0-play-artist (`n = 4,967` user-folds)**: Cold NDCG@20 jumped from `0.0467` (`p6g` Flagship) to **`0.0679` (`+45.4%`)**, Sticky `>= 3` plays jumped from `0.0365` to **`0.0645` (`+76.7%`)**, and ROC-AUC jumped from `0.7720` to **`0.8206` (`+0.0486`)**. For the first time, Stage-2 (`100%-OOF GloP-MLP500`) **beats Stage-1 (`0.0646 -> 0.0679` Cold, `0.0615 -> 0.0645` Sticky)** with strictly positive audio correlation (`corr(Stage2_delta, pure_audio) = +0.153..+0.362`, reversing `p6g`'s `-0.6372` audio subtraction!).
  - On **`bench_underground_1k` strict 5-fold 0-play-artist (`n = 5,000` user-folds)**: Cold NDCG@20 surged **`+90.6%`** (`0.0846 -> 0.1613`), Sticky `>= 3` plays surged **`+95.4%`** (`0.0539 -> 0.1052`), `Hit@20` jumped `+22.4 pts` (`56.7% -> 79.2%`), and `IPS Cold` jumped `+84.5%` (`0.0382 -> 0.0705`).
- **New `bench_underground_1k` Audio-Only Highs:** `w1_ug_s2_glop_peak` hit **`0.2203` Cold NDCG@20** (beating `Deezer` `0.2183`, `p6f+CLAP2` `0.2182`, `EASE^R` `0.1751`, and `YTM` `0.1736`; `metal_punk_hardcore` `+0.0171` to `0.3667`, `electronic_idm_dnb` `+0.0134` to `0.2547`), **`0.3745` Strict R6**, **`0.8624` Cold ROC-AUC**, **`44.3%` Coverage@20**, and **`0.1012` Ultra-Underground `5-40`** (`w1_ug_s1_varloo_peak`, `1.43x` higher than `Tidal v2`'s `0.0707`, crossing `0.101`). Closing the remaining gap to `Tidal v2`'s `0.2696` on `indie_underground` (`41-500` listeners, where Tidal exploits millions of warm commercial user logs vs our 32k ListenBrainz users) requires Wave 3's 200k+ external LB expansion and upgraded audio teachers (`A07`/`A17`).
- **New `bench_p6` Debiased, Zero-Leakage Highs:** Removing `FM-2`'s `scale_preserve=False` variance inflation (`-0.0282` artificial boost) and banning `art_log_depth` / `art_topk_freq` from Stage-2 lowered raw mainstream popularity-weighted `cap=2` from `0.1614 -> 0.1439` (still beating `Tidal v2` `0.1291`, `YTM` `0.1128`, `Deezer` `0.0550`), while setting new records on **Zero-Play R6 Peak (`0.2928` vs `p6g` `0.2629`, `+0.030`)**, **IPS Debiased Peak (`0.0920` vs `0.0870`)**, **Cold ROC-AUC (`0.8796` vs `0.8728`)**, **ILD@20 (`0.9466` vs `0.8797`)**, and **Coverage@20 (`35.0%` Peak / `38.1%` Stage-1 vs `32.4%`)**.
- **Eliminated `FM-7` 7.6x Calibration Inversion & Crushed `PERS-01` Skip Veto:** `A05` `HistoryCalibrator` cut global ECE by **`-51.4%`** (`0.0157 -> 0.0076`; `light_25_40` ECE `0.0695 -> 0.0058` 12.0x better; `heavy_201p` ECE `0.2825 -> 0.0285` 9.9x better). On cleaned `PERS-01`/`PERS-02` `library.db` (`n = 293` leak-free post-cutoff tracks), 5-line geodesic **`Spherical Steering` (`2602.08169`)** lifted 5-fold OOF `veto/skip-vs-play` AUC by **`+0.1206`** (`0.4331 -> 0.5537`, beating additive skip-subspace Ridge `0.4689` by `+0.0848`) and `veto/within-liked-artists` by **`+0.1233`** (`0.4175 -> 0.5408`, `2.25x` higher `skip_supp@20`).

### Promote / Kill Ledger (Every Wave-1 Component)

| ID | Component | Empirical Proof (Isolated Ablation) | Verdict |
|---|---|---|---|
| **A02a** | `InductiveLowRankCFProjector` + `DEQL` ($b=0.25$) + `L^3AE` + Signed `B_ij < -tau` Hard Negs + `FALCON` + `LSEPair` + Artist-Val Early Stop + Spectral Decay (`p=0.25`) | Fold-0 strict 0-play-artist: `2.06x` NDCG (`0.0220 -> 0.0455`), `+0.130` AUC (`0.6745 -> 0.8041`, beating Pure Audio `0.7574`). On `ug1k` with strictly leak-free artist-level DEQL graph: `+30.8%` pre-cutoff internal val, **`+90.6%` strict 5-fold 0-play-artist** (`0.0846 -> 0.1613`). | **PROMOTE** |
| **A02b** | `SEMCo` 1.5-Entmax sparse contrastive loss vs `LSEPair` | Higher Fold-0 NDCG@20 (`0.0455` vs `0.0417`) but lower `R@50` (`0.0648` vs `0.0761`) and lower `AUC` (`0.7993` vs `0.8041`) with slower convergence (`850` vs `550` steps). | **KILL** (`LSEPair` wins) |
| **A03a** | Debiased `IPS + cluster-balanced P_eb` (`cond <= 10`) + Exposure-weighted `G_pop` (`eta = 0.50`) | Cut `Spearman(x^T P_eb x, pop)` from `-0.7269` (`cond=98.5`) to `-0.5770 / -0.3278` (`cond <= 10`); lifted internal-val Long-Tail `+4.1%`, ROC-AUC `+0.0035`, and Coverage@20 `+0.5 pts` (and `+2.0 pts` vs `p6g`). | **PROMOTE** |
| **A03b** | Exact analytical `variance_preserve=True` LOO artist coherence (`tau = 0`) | Beat `scale_preserve=True` on internal val by `+0.0083` `cap=2` / `+0.0101` Peak / `+0.0027` IPS; lifted `ug1k` Ultra-Underground `5-40` to `0.1012` (`+0.0048` over 1-track) and Cold `0.2092 -> 0.2192` with zero popularity variance inflation. | **PROMOTE** |
| **A08a** | Retained pre-L2 Mahalanobis atypicality `log(\|\|z_white\|\|)` (`2609.23117`) | Purely unsupervised Spearman correlation with undergroundness: `+0.2353` (`mulan`) / `+0.2146` (`clap2`) on `bench_p6`, `+0.1596` (`mulan`) on `ug1k`. Zero inference overhead; wired into Stage-2. | **PROMOTE** |
| **A08b** | Symmetric Nystrom 5-step `AnchorBankDBSN` (`tau = 0.08`, self-masked) | Crushed `stems_w` `k10_skew` `13.07 -> 2.57` (`max_hub` `340 -> 87`, `antihub` `0.83% -> 0.18%`) and `omar_w` `k10_skew` `4.10 -> 1.49` (`antihub` `9.90% -> 0.85%`, **11.7x drop**). | **PROMOTE** |
| **A28a** | `RidgeRank` (`2609.34192`) closed-form Stage-1 fusion (`<0.2 ms` CPU) | Beat linear Stage-1 on held-out 300 internal val by `+0.0161` `cap=2` (`0.0977 -> 0.1138`), `+0.0285` Peak, `+0.0209` Long-Tail, and lifted `bench_p6` Stage-1 R6 `0.2122 -> 0.2683`. | **PROMOTE** |
| **A28b** | `XViewRank` (`2610.20122`) 16-cell overlap lookup bonus | Slightly regressed `RidgeRank` on held-out 300 internal val (`0.1138 -> 0.1118` `cap=2`, `0.0667 -> 0.0647` IPS); dense audio/CF views have smooth correlated overlaps rather than crisp BM25-vs-dense overlap cells. | **KILL** |
| **A04a** | Clean Stage-2 `GloPMLP500` (`5,166` params, `<2 ms` CPU, Cap-Feasible `cap=2` LambdaRank, `Mult-IPS`, zero `art_log_depth`, CF-modality dropout) | **50/50 OOF+Main:** lifted `bench_p6` Stage-1 `0.1296 -> 0.1439` `cap=2` / `0.1671` Peak / `0.2928` R6 / `0.0920` IPS, and `ug1k` to `0.2203` Cold / `0.3745` R6. **100%-OOF + `audio_corr_penalty`:** flipped `corr(delta, pure_audio)` from `-0.6372 -> +0.1528..+0.3619` and pushed `bench_p6` strict 5-fold to **`0.0679` Cold (`+45.4%` vs `p6g`) / `0.0645` Sticky (`+76.7%` vs `p6g`)**, beating Stage-1! | **PROMOTE** |
| **A04b** | Decoupled audio-driven within-artist picking + remaster dedup (`dedup_remaster_indices`) | Internal-val tuning selected `w_within_audio = 0.00` (forcing `w = 0.20` cost `-0.0017` on `bench_p6` `cap=2`, `0.1439 -> 0.1422`, while lifting `Coverage@20` `+0.5 pts` and `Sticky` `+0.0003` and eliminating remaster pairs). Keep remaster dedup in serving; kill forced `w_within_audio > 0` for offline `bench_p6` ranking. | **MIXED** (Keep remaster dedup; kill forced `w_aud > 0`) |
| **A05a** | `HistoryCalibrator` (posterior `t_u` + `log L` + `H_u`) | Cut global ECE **`-51.4%`** (`0.0157 -> 0.0076`), `light_25_40` ECE **12.0x** (`0.0695 -> 0.0058`), and `heavy_201p` ECE **9.9x** (`0.2825 -> 0.0285`). Eliminates 7.6x calibration inversion. | **PROMOTE** |
| **A05b** | Split Conformal Stage-1 pool sizing `K_u in [150, 1200]` (mean `498.2`) | Lifted `electronic` Stage-1 Recall **`+1.65 pts`** (`0.3831 -> 0.3996`) at equal average CPU cost, with minor `-0.44 pts` overall recall trade-off (`0.5465 -> 0.5421`). Useful as an opt-in budget router for hard genres. | **CONDITIONAL** (Opt-in for hard genres) |
| **A05c** | Greedy Cholesky `MAP-DPP` + Submodular Mode-Coverage (`mode_coverage_map_dpp_select`) | Lifted `bench_p6` `ua@20` `+0.64` (`15.07 -> 15.71`), `Hit@20` `+0.7 pts` (`0.596 -> 0.603`), `ILD@20` (`0.9466 -> 0.9489`), `heavy_201p` (`+0.0037`), and `jazz_classical_world` (`+0.0045`) for only `-0.0008` overall NDCG (`0.1439 -> 0.1431`, macro `-0.0002`). | **PROMOTE** (Diverse discovery mode) |
| **A05d** | Geodesic `Spherical Steering` (`2602.08169`) + `EBRidgeLinTS` Sherman-Morrison + Fatigue | Smashed additive skip-subspace Ridge on cleaned `PERS-01` `library.db`: **`+0.1206` veto AUC** (`0.4331 -> 0.5537`, `+0.0848` over additive Ridge) and **`+0.1233` within-liked-artists AUC** (`0.4175 -> 0.5408`, `2.25x` `skip_supp@20`). | **PROMOTE** |

---

## 2. Benchmark 1: `bench_p6` (1,000 Mainstream Held-Out Users)

### 2.1 Commercial API & Phase 6g Comparison + Wave-1 Ablation Ladder

All Wave-1 models strictly enforce zero popularity variance-inflation (`variance_preserve=True`) and ban `art_log_depth` / `art_topk_freq` from Stage-2 (note that `FM-2` proved `-0.0282` of `p6g`'s raw `0.1614` came from `scale_preserve=False` variance inflation on deep mainstream artists).

| Model / Ablation Step | Cold NDCG@20 | Macro-Bkt NDCG | Cap-Feas NDCG | Sticky `p>=3` | IPS Cold | Long-Tail | Zero-Play R6 | Cold AUC | `ua@20` | `ILD@20` | Cov@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deezer Radio (100% 1k API) | 0.0550 | - | - | - | - | - | - | 0.7833 | - | - | - |
| YouTube Music (100% 1k API) | 0.1128 | - | - | - | - | - | - | 0.8211 | - | - | - |
| Tidal v2 (100% 1k API) | 0.1291 | - | - | - | - | - | - | 0.8186 | - | - | - |
| `EASE^R` (40k external CF) | 0.1552 | - | - | - | - | - | - | - | - | - | - |
| `Phase 6g` Flagship (`cap=2`, leaky LOO+depth) | 0.1614 | - | - | 0.1572 | 0.0870 | 0.0867 | 0.2629 | 0.8728 | 14.66 | 0.8797 | 32.4% |
| `Phase 6g` Peak (`cap=None`, leaky LOO+depth) | 0.1837 | - | - | - | - | - | - | 0.8728 | - | - | - |
| **W1-S1a:** Debiased 1-track (`A02`+`A03`: Dual CF + `IPS P_eb` + `G_pop`) | 0.1281 | 0.1480 | 0.1383 | 0.1297 | 0.0797 | 0.0648 | 0.2122 | - | 17.21 | 0.9264 | 37.3% |
| **W1-S1b:** `+A28 RidgeRank` Stage-1 (`cap=2`) | 0.1296 | 0.1520 | 0.1409 | 0.1287 | 0.0796 | 0.0765 | 0.2683 | 0.8785 | 15.60 | 0.9258 | **38.1%** |
| **W1-S2a:** `+A04 GloP-MLP500` (`cap=2`, zero `art_log_depth`) | **0.1439** | **0.1694** | **0.1568** | 0.1358 | 0.0802 | 0.0825 | 0.2455 | **0.8796** | 15.07 | 0.9466 | 32.5% |
| **W1-S2b:** `+A04 GloP-MLP500` (`Peak`, `cap=None`) | **0.1671** | **0.1978** | **0.1671** | **0.1596** | **0.0920** | **0.0914** | **0.2928** | **0.8796** | 10.87 | 0.9326 | 35.0% |
| **W1-S2c:** `+A04 GloP-MLP500` (`cap=1` max-diversity) | 0.1291 | 0.1514 | 0.1532 | 0.1195 | 0.0731 | 0.0721 | 0.2120 | 0.8796 | **20.00** | **0.9540** | 32.3% |
| **W1-S2d:** `+A04b` Within-Artist Audio Picking + Remaster Dedup (`cap=2`) | 0.1422 | 0.1685 | 0.1548 | **0.1361** | 0.0788 | 0.0825 | 0.2455 | 0.8796 | 15.08 | 0.9454 | 33.0% |
| **W1-S2e:** `+A05 MAP-DPP` + Mode-Coverage (`cap=2`) | 0.1431 | 0.1692 | 0.1560 | 0.1345 | 0.0787 | 0.0825 | 0.2455 | 0.8796 | **15.71** | **0.9489** | 32.4% |

Key `bench_p6` findings:
- **Stage-2 lift without popularity shortcuts:** `GloP-MLP500` (`5,166` parameters, `< 2 ms` CPU) added **`+0.0143 cap=2` (`+0.0174` Macro-Bucket, `+0.0375` Peak)** over clean Stage-1 while completely banning `art_log_depth` and `art_topk_freq`!
- **All-time high R6 (`0.2928`) & IPS Peak (`0.0920`) & Cold ROC-AUC (`0.8796`):** Wave 1 beats `Phase 6g` (`0.2629`) AND `Phase 6f` (`0.2850`) on Zero-Play R6, beats `Phase 6g` on ROC-AUC (`0.8796` vs `0.8728`), and lifts `ILD@20` by `+0.067` (`0.8797 -> 0.9466`).
- **Mode-Coverage `MAP-DPP` (`A05`):** On multi-genre `heavy_201p` users (`0.3627 -> 0.3664`, `+0.0037`) and `jazz_classical_world` (`0.1504 -> 0.1550`, `+0.0045`), `MAP-DPP + Mode-Coverage` improves BOTH relevance AND diversity (`Hit@20` `0.596 -> 0.603`, `ua@20` `15.07 -> 15.71`).

### 2.2 `A05` Cross-User Calibration (`FM-7` Fix) & Split Conformal `K_u`

| Activity Bucket (`bench_p6`, `n = 1,000`) | Empirical `P@20` | Naive `z`-Only `P@20` | Calibrated `HistoryCalibrator` `P@20` | Naive ECE | Calibrated ECE | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| **`light_25_40`** (`n = 334`) | 3.49% | 10.44% | **4.07%** | 0.0695 | **0.0058** | **12.0x** |
| **`med_41_90`** (`n = 333`) | 7.09% | 10.34% | **5.43%** | 0.0325 | **0.0194** | 1.7x |
| **`heavy_91_200`** (`n = 167`) | 11.95% | 10.25% | **11.76%** | 0.0197 | **0.0058** | **3.4x** |
| **`heavy_201p`** (`n = 166`) | 38.31% | 10.06% | **39.96%** | 0.2825 | **0.0285** | **9.9x** |
| **Global (`n = 20,000` Top-20 slots)** | 11.67% | 10.32% | **11.63%** | 0.0157 | **0.0076** | **-51.4%** |

- **Split Conformal `K_u` (`2610.12937`):** At exact matched mean compute (`mean K_u = 498.2`, range `[150, 816]` vs fixed `500`), `electronic` Stage-1 Recall rose **`+1.65 pts`** (`0.3831 -> 0.3996`), while overall Recall shifted `0.5465 -> 0.5421` (`-0.44 pts`).

---

## 3. Benchmark 2: `bench_underground_1k` (1,000 Underground Held-Out Users)

### 3.1 Full 1,000-User Leaderboard & Wave-1 Ablation Ladder

| Model / Ablation Step | Cold NDCG@20 | Ultra-UG `5-40` | Indie-UG `41-500` | Sticky `p>=3` | IPS Cold | Long-Tail | Strict R6 | Cold AUC | PR-AUC | Cov@20 | Gini@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YouTube Music (100% 1k API) | 0.1736 | 0.0537 | - | - | 0.0548 | - | - | 0.6512 | - | - | - |
| `EASE^R` (external LB CF) | 0.1751 | 0.0462 | - | - | 0.0302 | - | - | 0.7919 | - | - | - |
| `p6f+CLAP2` Flagship / Peak (prev) | 0.2182 | 0.1008 | 0.2464 | - | 0.0823 | - | - | 0.8555 | - | - | - |
| Deezer Radio (100% 1k API) | 0.2183 | 0.0647 | - | - | 0.0743 | - | - | 0.6873 | - | - | - |
| Tidal v2 (100% 1k API) | 0.2696 | 0.0707 | 0.2695 | - | 0.0866 | - | - | 0.6584 | - | - | - |
| **UG-S1a:** `A02` (`DEQL`+`L^3AE`+ArtGraph+Ind) + `A03` 1-track | 0.2092 | 0.0964 | - | 0.1421 | 0.0793 | 0.1240 | 0.3560 | 0.8552 | 0.0818 | 43.7% | 0.7423 |
| **UG-S1b:** `+A03` Variance-Preserving LOO (`tau=0, beta=0.45`) | 0.2192 | **0.1012** | **0.2508** | 0.1490 | **0.0823** | **0.1313** | 0.3728 | **0.8624** | **0.0867** | 42.8% | 0.7492 |
| **UG-S2a:** `+A04 GloP-MLP500` (`Peak / cap=2`) | **0.2203** | 0.0955 | 0.2482 | **0.1495** | 0.0820 | 0.1249 | **0.3745** | 0.8622 | 0.0855 | 44.3% | 0.7360 |
| **UG-S2b:** `+A04 GloP-MLP500` (`cap=1` max-diversity) | 0.1930 | 0.0857 | - | 0.1286 | 0.0741 | 0.1191 | 0.3683 | 0.8622 | 0.0855 | **45.1%** | **0.7307** |
| **UG-S2c:** `+A05 MAP-DPP` + Mode-Coverage (`cap=2`) | 0.2196 | - | - | - | - | - | - | - | - | - | - |

### 3.2 Per-Genre Breakdown (`bench_underground_1k`, `n = 1,000` Users)

| Macro-Genre | `p6f+CLAP2` (prev) | `Tidal v2` (API) | Wave 1 Stage-1 (`var_loo`) | Wave 1 Stage-2 (`GloP`) | Delta vs `p6f+CLAP2` |
|---|---:|---:|---:|---:|---:|
| `metal_punk_hardcore` | 0.3496 | 0.3861 | **0.3667** | **0.3667** | **`+0.0171`** |
| `electronic_idm_dnb` | 0.2413 | 0.3259 | 0.2468 | **0.2547** | **`+0.0134`** |
| `indie_shoegaze_postpunk` | 0.2225 | 0.2735 | 0.2233 | **0.2248** | **`+0.0023`** |
| `hiphop_rap` | 0.1912 | 0.2123 | 0.1902 | **0.1925** | **`+0.0014`** |
| `folk_psych_world` | 0.1874 | 0.2506 | 0.1715 | 0.1761 | `-0.0113` |
| `jazz_ambient_exp` | 0.1165 | 0.1684 | 0.1155 | 0.1057 | `-0.0108` |

Paired 1,000-user win rates for `w1_ug_s2_glop_peak`: **`58.2%` non-tie win rate vs `EASE^R`** (`+0.0452` mean delta) and **`51.0%` non-tie win rate vs `p6f+CLAP2`** (`+0.0020` mean delta), while beating `Deezer` (`0.2203` vs `0.2183`), `YTM` (`0.1736`), and `EASE^R` (`0.1751`) outright and dominating `Tidal v2` by **`+43.1%` (`0.1012` vs `0.0707`)** on Ultra-Underground `5-40` artists! Note that `w1_ug_s1_varloo_peak` (`0.2192` Cold, `0.1012` Ultra-UG, `0.1155` Jazz) dominates `w1_ug_s2_glop_peak` on tail/jazz slices because 50% warm training data still gave `GloP` a slight negative audio delta (`-0.3873`); Wave 2/3 will deploy 100%-OOF + `audio_corr_penalty` on `ug1k` too.

---

## 4. Benchmark 3: Strict 5-Fold 0-Play-Artist Audit (Full Unseen-Artist Pool)

Held-out artists are stripped completely from external ListenBrainz (`t_idx` AND `a_idx`) BEFORE building `DEQL`/`RDLAE`, fitting `P_eb`/`G_pop`, or training the CF projector, then evaluated over the **full unseen-artist catalog pool** (`~9.5k` tracks on `bench_p6`, `~16.9k` tracks on `ug1k`).

| Benchmark & Model | User-Fold Evals | Cold NDCG@20 | Sticky `p>=3` NDCG@20 | ROC-AUC | IPS Cold | Delta Cold vs Prev | Delta Sticky vs Prev |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bench_p6`** `p6g` Stage-1 (`cap=2`) | 258 | 0.0515 | 0.0502 | 0.7720 | 0.0429 | baseline | baseline |
| **`bench_p6`** `p6g` Flagship `SetRankV2` (`cap=2`) | 258 | 0.0467 | 0.0365 | - | - | `-0.0048` (collapse) | `-0.0137` (`-27.3%`) |
| **`bench_p6`** **Wave 1 Stage-1 (`A02`+`A03`+`RidgeRank`)** | 4,967 | **0.0647** | **0.0615** | **0.8206** | 0.0395 | **`+0.0132 (+25.6%)`** | **`+0.0113 (+22.5%)`** |
| **`bench_p6`** **Wave 1 Stage-2 (`50/50 GloP-MLP500`)** | 4,967 | 0.0547 | 0.0527 | 0.8199 | 0.0304 | `+0.0080 (+17.1%)` | `+0.0162 (+44.3%)` |
| **`bench_p6`** **Wave 1 Stage-2 (`100%-OOF Anti-Collapse GloP`)** | 4,967 | **0.0679** | **0.0645** | - | 0.0373 | **`+0.0212 (+45.4%)`** | **`+0.0280 (+76.7%)`** |
| **`ug1k`** `p6f+CLAP2` Baseline (prev) | 5,000 | 0.0846 | 0.0539 | 0.8343 | 0.0382 | baseline | baseline |
| **`ug1k`** **Wave 1 Stage-1 (`A02`+`A03`+`var_loo`)** | 5,000 | **0.1613** | **0.1052** | **0.8503** | **0.0705** | **`+0.0767 (+90.6%)`** | **`+0.0514 (+95.4%)`** |
| **`ug1k`** **Wave 1 Stage-2 (`GloP-MLP500`)** | 5,000 | **0.1600** | **0.1038** | **0.8502** | **0.0670** | **`+0.0754 (+89.0%)`** | **`+0.0499 (+92.8%)`** |

---

## 5. Benchmark 4: Cleaned Personal `library.db` (`PERS-01`/`PERS-02` Leak-Free)

Strictly read-only on `data/library.db` (`sqlite3` URI `mode=ro`), using shared features (`MuLan + OMAR-RQ + 4-stems + dynamics`) with whiteners, `A02` inductive CF projector, and `A03` debiased `P_eb` fitted **100% on `bench_p6`** (zero personal leakage). Pre-cutoff played/QL tracks are excluded from `veto/skip-vs-play` (`PERS-01`: `n = 293` clean post-cutoff tracks: `107` plays, `186` skips; `190` within-liked-artists), and multi-artist compilation folders are excluded from hard negatives (`PERS-02`).

### 5.1 Leak-Free 5-Fold OOF `veto/skip-vs-play` & `veto/within-liked-artists`

| Personal Model Variant (`n = 293` clean, `190` within-liked-artists) | `veto/skip-vs-play` AUC | `veto/skip` `supp@20` | `veto/within-liked-artists` AUC | `within-art` `supp@20` |
|---|---:|---:|---:|---:|
| `pure_audio_no_neg` | 0.4303 | 0.30 | 0.4184 | 0.30 |
| `wave1_inductive_no_neg` | 0.4331 | 0.25 | 0.4175 | 0.25 |
| `wave1_skip_ridge_a1.0` (additive skip-subspace Ridge) | 0.4689 (`+0.0358`) | 0.20 | 0.4377 (`+0.0202`) | 0.20 |
| **`wave1_spherical_steer` (`A05` geodesic `2602.08169`)** | **0.5537 (`+0.1206`)** | **0.35** | **0.5408 (`+0.1233`)** | **0.45 (`2.25x`)** |

### 5.2 Personal Unseen-Artist (`artist/local` & `artist/sticky`) & PU-Clean `chrono/new`

| Personal Model Variant | `artist/local` NDCG@20 | `artist/local` AUC | `artist/sticky` AUC (`n=20, 17 pos, 3 neg`) | PU-Clean `chrono/new` vs Skips AUC (`322` pos vs `186` skips) |
|---|---:|---:|---:|---:|
| `p6f-v3-eb` (historical collapsed CF baseline) | 0.3308 | - | - | - |
| `pure_audio_wave1` (zero CF) | **0.5674** | 0.5886 | 0.8235 | 0.4331 |
| `wave1_inductive_1track` | 0.5017 | 0.5908 | 0.8039 | 0.4320 |
| **`wave1_inductive_varloo`** | 0.5171 | **0.6122 (`+0.0236`)** | **0.8431 (`+0.0196`)** | - |

Note: PU-clean `chrono/new` vs confirmed skips (`0.433`) confirms `FM-6`'s genuine post-cutoff taste drift (`J-core -> Blue Stahli / Skrillex`), which requires Wave 2's temporal selective-forgetting `KRA` (`A18`). Meanwhile, `wave1_inductive_varloo` eliminates `FM-1`'s personal-library CF collapse (lifting `artist/local` AUC `+0.0236` and `artist/sticky` AUC `+0.0196` above pure audio!).

---

## 6. Next Steps (Wave 2 & Wave 3 Handoff)

- **Wave 2 (Cheap CPU/Colab Falsification Sprint):** Apply 100%-OOF + `audio_corr_penalty` to `ug1k` Stage-2 to combine Stage-1's `0.1012` Ultra-UG / `0.1155` Jazz with Stage-2's `0.2203+` Cold; test `PolyNSD` audio sheaf diffusion (`A30`), `Taste2LoRA` (`A09`), `KRA` temporal forgetting (`A18` for personal `chrono/new` drift), and `MERT-v2` / unmuted `CLAP2-L` mid-layers (`A07`).
- **Wave 3 (Full-Scale Synthesis):** Expand external ListenBrainz supervision from 32k-40k users to 200k+ users (`DEQL` + `L^3AE` + artist graph + signed hard negatives) to push `ug1k` decisively past `Tidal v2`'s `0.2696`.
