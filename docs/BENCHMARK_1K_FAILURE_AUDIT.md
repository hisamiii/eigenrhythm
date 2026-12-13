# 1,000-User Zero-Leakage Stress Test & Deep Failure-Mode Audit (`bench_p6`)

**Date:** 2026-12-13  
**Catalog:** `bench_p6` (`10,247` tracks, `3,956` artists, 100% local CPU evaluation, zero GPU, zero audio downloads)  
**Primary Artifacts:** `data/bench_p6/results_1k_p6.json` | [`src/eigenrhythm/bench/bench_1k_p6.py`](../src/eigenrhythm/bench/bench_1k_p6.py) | [`tests/test_bench_1k_p6.py`](../tests/test_bench_1k_p6.py) | [`docs/charts/bench_1k_failure_audit.png`](charts/bench_1k_failure_audit.png)

![EigenRhythm 1,000-User Failure-Mode Audit](charts/bench_1k_failure_audit.png)

---

## Executive Summary

Scaling the Phase 6f + `CLAP2-L` evaluation from 258 corpus users to **1,000 strictly held-out, activity-stratified external ListenBrainz users** (`334` light `25-40`, `333` medium `41-90`, `167` heavy `91-200`, `166` super-heavy `201+` tracks; `0/1,000` user overlap with the `40,956` refit training users and `0/939` overlap with the original corpus) confirms both **dominant head-to-head ranking strength** and **five concrete, high-ROI failure modes**:

1. **1,000-user headline performance (100% audio-only inference, zero test-time CF lookup):**
   - **`p6f+CLAP2-L Peak (cap=None)`**: Cold NDCG@20 **`0.1681`** `[0.1549, 0.1825]`, ROC-AUC **`0.8684`**, PR-AUC **`0.0991`**, Recall@50 **`0.1951`**, Sticky (`>=3`) **`0.1663`**, IPS Cold **`0.0968`**, Long-Tail **`0.0981`**, Strict 0-Play R6 **`0.3260`**. Beats warm 40,956-user `EASE^R` on Cold NDCG@20 (`0.1681` vs `0.1552`, `+8.3%`), ROC-AUC (`0.8684` vs `0.6906`, `+0.1778`), PR-AUC (`+28.4%`), IPS Cold (`+11.3%`), and R6 (`19.9x`).
   - **`p6f+CLAP2-L Flagship (cap=2)`**: Cold NDCG@20 **`0.1440`** `[0.1323, 0.1565]`, ROC-AUC **`0.8684`**, PR-AUC **`0.0991`**, MRR **`0.2758`**, Hit@20 **`61.2%`**, Sticky **`0.1410`**, IPS Cold **`0.0848`**, Strict R6 **`0.2850`**, `ua@20 = 14.62`, `ILD@20 = 0.8648`, `Catalog Coverage@20 = 35.9%` (`3,678/10,247` tracks), `Gini@20 = 0.8544`.
   - **Commercial APIs (stratified 300-user subset, 100.0% top-5 seed coverage across YTM, Tidal, and Deezer):** `p6f+CLAP2-L Flagship (cap=2)` (`0.1456` NDCG@20, `0.8627` AUC) beats `Tidal v2` (`0.1145`, `+27.2%`; **61.8% non-tie NDCG / 79.0% AUC win rate**), `YTM Radio` (`0.1060`, `+37.4%`; **64.6% / 74.7% win rate**), `YTM Radio + Related` (`0.1036`, `+40.5%`; **65.7% / 73.0% win rate**), and `Deezer Radio` (`0.0485`, `3.0x`; **85.1% / 81.7% win rate**).
2. **Core failure-mode discovery #1 (Stage-1 signal dilution bug, immediate free lift):** Pure linear `EB-Ridge` (`0.1442` Cold NDCG@20, `0.1467` Sticky) beats our full Stage-1 `UnifiedV3` (`0.1248`) by **`+0.0194` (+15.5%)** because `UnifiedV3` currently gives `0.48` total weight to `w_local + w_csls`, where local kNN scores only `0.0920`.
3. **Core failure-mode discovery #2 (Stage-1 vs Stage-2 headroom):** Stage-1 retrieves **`87.5%` Hit@200** (`Recall@200 = 0.3635`, `Recall@500 = 0.5375`), yielding an **Oracle Top-200 Reranker ceiling of `0.5651` (Peak) / `0.5039` (cap=2)**. We currently capture only **`28.6%-29.8%`** of the Top-200 oracle (`Stage-2 Reranking Gap = +0.3599..+0.3970`), while `Stage-1 Retrieval Miss` accounts for `0.4349..0.4961`. Expanding Stage-2 from Top-200 to Top-500 lifts the Oracle ceiling to **`0.7094`** (`Hit@500 = 95.4%`).
4. **Core failure-mode discovery #3 (Myth busted on eclectic users):** Single linear `EB-Ridge` beats both `Local kNN` (`k=10`) and `Multi-Cluster Spherical K-Means` (`K=3`) at **every** eclecticism quartile (`Q1 -> Q4`) and every history length (`25-40` through `201+`). Regularized Ridge in 512-d whitened space natively encodes a multi-modal linear subspace without overfitting noisy outlier seeds.
5. **Core failure-mode discovery #4 (Worst-100 autopsy & genre bottleneck):** The dominant failure driver is **train-to-test acoustic disconnect** (Spearman `rho = +0.7076, p = 1.0e-152` on ROC-AUC: worst-100 users have `0.0109` train-test audio cosine vs `0.1169` for best-100), compounded by **undergroundness** (`Q1 obscure` `0.8459` AUC / `0.3231` R@200 vs `Q4 mainstream` `0.9021` AUC / `0.4488` R@200) and **`electronic` catalog/CF sparsity** (`0.0960` Flagship NDCG@20, `0.0222` Pure Audio, `0.2454` R@200). Commercial CF (`Tidal v2`) rescues `61.0%` of our bottom-decile AUC users, proving that wider/multi-hop CF supervision in Phase 7 distillation is the key to bridging acoustically disconnected taste islands.

---

## 1. Zero-Leakage Protocol Verification

- **Source pool:** `external_lb_100k.npz` (`41,956` track users, strictly excluding all `939` original `corpus.sqlite` users upstream).
- **Eligible users (`>= 25` tracks, `>= 12` unique artists):** `17,691` (`light 25-40`: `4,542`; `medium 41-90`: `6,365`; `heavy 91-200`: `3,306`; `super-heavy 201+`: `3,478`).
- **Held-out 1,000-user stratified sample:** `334` light (`25-40`), `333` medium (`41-90`), `167` heavy (`91-200`), `166` super-heavy (`201+`). `585/1,000` users have held-out sticky tracks (`>= 3` plays); `1,000/1,000` have strict 0-play Regime 6 targets.
- **Refit training pool (`bench_1k_cache/ext_lb_train_40k.npz`):** `40,956` track users (`41,956 - 1,000`), verified `0` user overlap (`zero_user_overlap_verified = true`). Refit from scratch on the `40,956` train users: `Propensity-Weighted RDLAE` (main & R6), `EASE^R` (tuned `L2 = 150.0` on 300 internal val users), `Hybrid Audio-EASE^R`, `AttentiveStatsCFProjector` (`p6f+CLAP2-L` and `p6e`, main & R6), `LedoitWolf EB-Ridge` precision matrices (main & R6), `ListNetRerankerMLP` (`3,500` main / `3,000` R6 train users), `artist_coherence` beta (`p6f+CLAP2 = 0.55`, `p6e = 0.00`), and `Popularity` / `IPS` / `Long-Tail` statistics.
- **Strict 0-play Regime 6:** All `2,049` held-out tracks (`held_r6_indices`) stripped BEFORE every CF matrix, projector, EB-Ridge precision matrix, and reranker fit.

---

## 2. Full 1,000-User Leaderboard (with 95% Bootstrap CIs)

### 2a. Core Ranking, Recall & True-Discovery Metrics (`n = 1,000` Users)

| Model | Cold NDCG@20 `[95% CI]` | ROC-AUC | PR-AUC | MRR | Hit@5 / @10 / @20 | Rec@20 / @50 / @100 | Sticky (`>=3`) NDCG / AUC / AP | IPS Cold | Long-Tail | Strict R6 NDCG@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Popularity` (40k train) | 0.0564 `[0.0487, 0.0643]` | 0.8195 | 0.0303 | 0.1279 | .166 / .241 / .324 | .029 / .064 / .107 | 0.0443 / 0.8124 / 0.0241 | 0.0148 | 0.0045 | 0.0164 |
| `Deezer Radio` (100% cov) | 0.0550 `[0.0478, 0.0625]` | 0.7833 | 0.0403 | 0.1117 | .164 / .242 / .330 | .033 / .076 / .126 | 0.0532 / 0.8088 / 0.0387 | 0.0315 | 0.0550 | 0.1728 |
| `YTM Radio` (cache+ov) | 0.1070 `[0.0969, 0.1166]` | 0.7981 | 0.0624 | 0.2154 | .320 / .424 / .530 | .075 / .138 / .209 | 0.1006 / 0.8192 / 0.0651 | 0.0499 | 0.0518 | **0.3278** |
| `YTM Radio + Related` | 0.1043 `[0.0939, 0.1138]` | 0.8042 | 0.0593 | 0.2087 | .302 / .407 / .523 | .073 / .132 / .198 | 0.0993 / 0.8300 / 0.0624 | 0.0503 | 0.0494 | 0.3104 |
| `Tidal v2` (cache+ov) | 0.1155 `[0.1042, 0.1262]` | 0.7757 | 0.0673 | 0.2274 | .310 / .415 / .519 | .076 / .133 / .197 | 0.1124 / 0.8113 / 0.0722 | 0.0579 | 0.0540 | 0.2340 |
| `Pure Audio` (zero CF) | 0.0492 `[0.0434, 0.0552]` | 0.7780 | 0.0295 | 0.1132 | .175 / .247 / .348 | .034 / .066 / .111 | 0.0453 / 0.8052 / 0.0287 | 0.0327 | 0.0340 | 0.2400 |
| `EASE^R` (40k warm CF) | 0.1552 `[0.1424, 0.1681]` | 0.6906 | 0.0772 | **0.3036** | **.401 / .520 / .630** | .104 / .169 / .230 | **0.1684** / 0.7481 / 0.0938 | 0.0870 | **0.1287** | 0.0164 |
| `Hybrid Audio-EASE^R` | 0.1416 `[0.1281, 0.1553]` | 0.7829 | 0.0713 | 0.2796 | .383 / .463 / .552 | .087 / .141 / .200 | 0.1605 / 0.8260 / 0.0908 | 0.0796 | 0.1022 | 0.2344 |
| `Phase 6e` (1-track / +Art) | 0.1140 `[0.1042, 0.1242]` | 0.8324 | 0.0662 | 0.2092 | .317 / .421 / .544 | .087 / .150 / .217 | 0.1064 / 0.8680 / 0.0672 | 0.0748 | 0.0525 | 0.2432 |
| `p6f+CLAP2 Stage-1 (1-trk)` | 0.1248 `[0.1144, 0.1360]` | 0.8496 | 0.0743 | 0.2271 | .331 / .445 / .560 | .095 / .165 / .239 | 0.1180 / 0.8834 / 0.0764 | 0.0811 | 0.0640 | 0.2440 |
| **`p6f+CLAP2 (1-trk + RR)`** | **0.1446** `[0.1332, 0.1573]` | 0.8499 | 0.0812 | 0.2588 | .366 / .466 / .598 | .103 / .182 / .263 | 0.1447 / 0.8839 / 0.0897 | 0.0867 | 0.0700 | 0.2401 |
| **`p6f+CLAP2 Max-Div (cap=1)`** | 0.1289 `[0.1185, 0.1400]` | **0.8684** | **0.0991** | 0.2768 | .381 / .490 / .600 | .087 / .135 / .169 | 0.1206 / **0.8985 / 0.1069** | 0.0782 | 0.0764 | 0.2428 |
| **`p6f+CLAP2 Flagship (cap=2)`** | **0.1440** `[0.1323, 0.1565]` | **0.8684** | **0.0991** | 0.2758 | .374 / .478 / .612 | .096 / .160 / .213 | 0.1410 / **0.8985 / 0.1069** | 0.0848 | 0.0868 | 0.2850 |
| **`p6f+CLAP2 Peak (cap=None)`** | **0.1681** `[0.1549, 0.1825]` | **0.8684** | **0.0991** | 0.2728 | .367 / .468 / .586 | **.113 / .195 / .284** | 0.1663 / **0.8985 / 0.1069** | **0.0968** | 0.0981 | 0.3260 |

*Note on `Phase 6e`: internal validation on the 300 leak-free external users selected `beta = 0.00` for `p6e` (vs `0.55` for `p6f+CLAP2-L`), making `p6e_1track` and `p6e_art_coh` identical.*

### 2b. Diversity, Calibration & Catalog-Level Health (`n = 1,000` Users, Cold Top-20)

| Model | `unique_artists@20` | `ILD@20` | `Novelty@20` | `Genre Cal KL@20` (lower=better) | `Catalog Coverage@20` | `Gini@20` (lower=better) |
|---|---:|---:|---:|---:|---:|---:|
| `Popularity` | 14.44 | 0.9429 | 3.96 | 0.2504 | 1.0% (`106` trk) | 0.9973 |
| `Deezer Radio` | 12.20 | 0.9000 | 6.96 | 0.1773 | 23.7% (`2,432` trk) | 0.9125 |
| `YTM Radio` | 17.89 | 0.9082 | 5.15 | 0.0857 | 13.0% (`1,330` trk) | 0.9646 |
| `Tidal v2` | 12.48 | 0.9031 | 5.85 | 0.1171 | 21.4% (`2,192` trk) | 0.9265 |
| `Pure Audio` | 17.34 | 0.7055 | **7.91** | 0.2227 | **50.2%** (`5,147` trk) | **0.7571** |
| `EASE^R` (40k CF) | 19.06 | **0.9478** | 5.44 | **0.0821** | 26.3% (`2,690` trk) | 0.8988 |
| `Phase 6e` | 16.65 | 0.8092 | 6.98 | 0.1905 | 43.4% (`4,451` trk) | 0.8101 |
| `p6f+CLAP2 (1-trk + RR)` | 15.90 | 0.8440 | 6.27 | 0.1714 | 35.5% (`3,639` trk) | 0.8596 |
| **`p6f+CLAP2 Max-Div (cap=1)`** | **20.00** | 0.8775 | 6.33 | 0.1319 | 36.2% (`3,711` trk) | 0.8595 |
| **`p6f+CLAP2 Flagship (cap=2)`** | 14.62 | 0.8648 | 6.22 | 0.1435 | 35.9% (`3,678` trk) | 0.8544 |
| **`p6f+CLAP2 Peak (cap=None)`** | 10.00 | 0.8421 | 6.15 | 0.1890 | 37.8% (`3,878` trk) | 0.8340 |

*Catalog health highlight:* Even across 1,000 users, `p6f+CLAP2-L` recommends **2.8x more unique tracks** than `YTM Radio` (`35.9%` vs `13.0%` coverage) and **1.7x more** than `Tidal v2` (`35.9%` vs `21.4%`), with significantly lower popularity concentration (`Gini@20 = 0.854` vs `0.965` YTM / `0.927` Tidal / `0.899` EASE^R) and higher novelty (`6.22` vs `5.15` YTM / `5.85` Tidal / `5.44` EASE^R).

---

## 3. Commercial API Head-to-Head (Stratified 300-User Subset, 100.0% Seed Coverage) & Per-User Win Rates

All `1,113` unique top-5 seed tracks and `482` seed artists for the stratified 300-user subset (`100` light, `100` medium, `100` heavy) were resolved with **100.0% coverage** across `YTM Radio`, `YTM Related Artists`, `Tidal v2`, and `Deezer Radio`.

| Model (`n = 300` Stratified Subset) | Cold NDCG@20 `[95% CI]` | ROC-AUC | PR-AUC | MRR | Sticky (`>=3`) | IPS Cold | Strict R6 | `ua@20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Deezer Radio` | 0.0485 `[0.0371, 0.0605]` | 0.7768 | 0.0353 | 0.1030 | 0.0505 | 0.0251 | 0.1728 | 12.37 |
| `YTM Radio + Related` | 0.1036 `[0.0859, 0.1213]` | 0.8057 | 0.0577 | 0.2017 | 0.0942 | 0.0535 | 0.3173 | 17.07 |
| `YTM Radio` | 0.1060 `[0.0884, 0.1233]` | 0.8010 | 0.0604 | 0.2061 | 0.0974 | 0.0530 | 0.3313 | 17.76 |
| `Tidal v2` | 0.1145 `[0.0959, 0.1348]` | 0.7757 | 0.0657 | 0.2228 | 0.1187 | 0.0588 | 0.2279 | 12.37 |
| `Pure Audio` | 0.0503 `[0.0406, 0.0616]` | 0.7725 | 0.0282 | 0.1221 | 0.0447 | 0.0331 | 0.2457 | 17.30 |
| `Phase 6e (+Art)` | 0.1129 `[0.0959, 0.1317]` | 0.8260 | 0.0648 | 0.2238 | 0.1162 | 0.0766 | 0.2476 | 16.72 |
| `EASE^R` (40k warm CF) | 0.1540 `[0.1309, 0.1784]` | 0.6915 | 0.0759 | **0.3062** | 0.1664 | 0.0881 | 0.0180 | 19.02 |
| **`p6f+CLAP2 Flagship (cap=2)`** | **0.1456** `[0.1245, 0.1676]` | **0.8627** | **0.0975** | 0.2777 | 0.1597 | 0.0848 | 0.2966 | 14.63 |
| **`p6f+CLAP2 Peak (cap=None)`** | **0.1668** `[0.1407, 0.1925]` | **0.8627** | **0.0975** | 0.2748 | **0.1804** | **0.0970** | **0.3363** | 10.12 |

### Per-User Win Rates (`p6f+CLAP2-L` vs Competitors)

| Comparison | Subset | Flagship (`cap=2`) NDCG@20 Win Rate (Non-Tie / All, W-T-L) | Flagship ROC-AUC Win Rate | Peak (`cap=None`) NDCG@20 Win Rate (Non-Tie / All) |
|---|---|---:|---:|---:|
| vs **`Tidal v2`** | 300-user full-seed | **61.8%** / 42.7% (`128-93-79`) | **79.0%** | **63.4%** / 43.3% |
| vs **`YTM Radio`** | 300-user full-seed | **64.6%** / 45.7% (`137-88-75`) | **74.7%** | **67.0%** / 46.0% |
| vs **`YTM Radio + Related`** | 300-user full-seed | **65.7%** / 45.3% (`136-93-71`) | **73.0%** | **66.7%** / 45.3% |
| vs **`Deezer Radio`** | 1,000 users | **82.0%** / 53.7% (`537-345-118`) | **79.4%** | **82.5%** / 52.4% |
| vs **`Pure Audio`** | 1,000 users | **87.3%** / 55.6% (`556-363-81`) | **92.8%** | **87.2%** / 53.7% |
| vs **`Phase 6e`** | 1,000 users | **68.2%** / 44.5% (`445-348-207`) | **83.0%** | **70.7%** / 44.7% |
| vs **`Hybrid Audio-EASE^R`** | 1,000 users | **54.2%** / 36.4% (`364-328-308`) | **88.0%** | 56.1% / 37.0% |
| vs **`EASE^R` (40k warm CF)** | 1,000 users | 46.3% / 33.5% (`335-276-389`) | **87.9%** | 49.2% / 34.9% |

*(Ties on NDCG@20 occur primarily when both models score `0.0` on light users with only `4-6` held-out test tracks; on continuous `ROC-AUC`, `p6f+CLAP2-L` wins **73%-93%** of all users against every single baseline, including `87.9%` against warm 40k-user `EASE^R`!)*

---

## 4. Deep Failure-Mode Dissection (6 Diagnostic Axes Across All 1,000 Users)

### 4.1 By User History Length (`25-40` -> `201+` Tracks)

| History Bucket | `n` | Pure Audio | EASE^R | `1-trk + RR` | Flagship (`cap=2`) NDCG / AUC | Peak (`None`) | Pure EB-Ridge | Local kNN-10 | Multi-Clust K=3 | Stage-1 R@200 | Oracle@200 (`cap=2`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`25-40` (Light)** | 334 | 0.0298 | 0.1090 | 0.0900 | 0.0858 / **0.8423** | 0.0936 | 0.0890 | 0.0774 | 0.0736 | 0.3396 | 0.4207 |
| **`41-90` (Medium)** | 333 | 0.0303 | 0.1019 | 0.1018 | 0.0975 / **0.8757** | 0.1147 | 0.1017 | 0.0799 | 0.0845 | 0.3893 | 0.4491 |
| **`91-200` (Heavy)** | 167 | 0.0379 | 0.1382 | 0.1337 | 0.1291 / **0.8809** | 0.1472 | 0.1255 | 0.0895 | 0.0995 | 0.3699 | 0.4850 |
| **`201+` (Super-Heavy)** | 166 | 0.1377 | 0.3722 | 0.3514 | 0.3692 / **0.8937** | **0.4464** | 0.3594 | 0.1485 | 0.2896 | 0.3534 | 0.8000 |

- **Diagnosis:** Ridge / EB-Ridge does **NOT** underfit heavy users (`201+` hits `0.8937` AUC, `0.3692` Flagship, and `0.4464` Peak, crushing `EASE^R` by `+20%` and Local kNN `0.1485` by `3.0x`!). Instead, **light users (`25-40` tracks) suffer a `-0.0514` ROC-AUC deficit vs `201+` (`0.8423` vs `0.8937`)**, where `EASE^R` (`0.1090`) still beats Flagship (`0.0858`) because sparse 20-track histories need stronger shrinkage toward the global prior (`lam` / `eb_mix` currently fixed regardless of `L`!).

### 4.2 By User Taste Entropy / Eclecticism (`Q1` Narrow -> `Q4` Hyper-Eclectic)

*Controlling for history length via macro-genre Shannon entropy `H(p_genre)` (note: raw audio dispersion correlates with history length, confounding raw NDCG@20; `ROC-AUC` and genre entropy isolate eclecticism cleanly):*

| Genre Entropy Quartile | `n` | Mean `H` | Single Linear `EB-Ridge` | `Local kNN` (`k=10`) | `Multi-Cluster` (`K=3`) | Flagship (`cap=2`) NDCG / **AUC** | Peak (`None`) | `EASE^R` (40k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q1` Mono-Genre** | 250 | 1.960 | **0.1685** | 0.1229 | 0.1422 | 0.1654 / **0.8878** | 0.1960 | 0.1894 |
| **`Q2` Low Entropy** | 250 | 2.302 | **0.1395** | 0.0860 | 0.1110 | 0.1395 / **0.8673** | 0.1618 | 0.1432 |
| **`Q3` Multi-Genre** | 250 | 2.421 | **0.1209** | 0.0754 | 0.0987 | 0.1245 / **0.8620** | 0.1492 | 0.1127 |
| **`Q4` Hyper-Eclectic** | 250 | 2.510 | **0.1481** | 0.0838 | 0.1179 | 0.1465 / **0.8563** | 0.1655 | 0.1755 |

- **Key Finding (Hypothesis Refuted + Actionable Fix):**
  1. Hyper-eclectic `Q4` users DO lose `-0.0315` ROC-AUC relative to `Q1` mono-genre users (`0.8563` vs `0.8878`, Spearman `rho = -0.158, p = 5.1e-7`).
  2. **HOWEVER, naive multi-modal replacements (`Local kNN` and `Multi-Cluster K=3 MaxSim`) do NOT fix it** -- Linear `EB-Ridge` beats both `Local kNN` (`+76.7%` on Q4!) and `Multi-Cluster K=3` (`+25.6%` on Q4!) in **every single quartile** (and blending `Multi-Cluster` into Stage-1 actually *dropped* Stage-1 Recall@200 from `0.3635 -> 0.3578`!).
  3. **Why?** In 512-d whitened space, regularized Ridge `(X^T X + bg*G + lam*P)^{-1} X^T y` already spans a **superposition of multiple orthogonal taste directions**, while per-track MaxSim/kNN amplifies noisy isolated tracks. Even more importantly, **pure `EB-Ridge` (`0.1442` overall) beat our full Stage-1 `UnifiedV3` (`0.1248`) by `+0.0194` (+15.5%)**, proving that our current Stage-1 weights (`0.48` on noisy `w_local + w_csls`) are actively hurting Stage-1 retrieval!

### 4.3 By User Undergroundness / Mean Track Popularity Quartiles (`Q1` Obscure -> `Q4` Mainstream)

| Popularity Quartile | `n` | Mean `log1p(pop)` | Pure Audio | EASE^R | Flagship (`cap=2`) NDCG / **AUC** / IPS | Peak (`None`) | Stage-1 R@200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Q1` Most Obscure** | 250 | 6.01 | 0.0513 | 0.1640 | 0.1541 / **0.8459** / 0.0899 | 0.1898 | **0.3231** |
| **`Q2` Niche** | 250 | 6.40 | 0.0491 | 0.1431 | 0.1296 / **0.8627** / 0.0693 | 0.1548 | 0.3276 |
| **`Q3` Popular** | 250 | 6.64 | 0.0500 | 0.1703 | 0.1592 / **0.8628** / 0.0863 | 0.1761 | 0.3543 |
| **`Q4` Mainstream** | 250 | 6.91 | 0.0464 | 0.1434 | 0.1330 / **0.9021** / 0.0938 | 0.1517 | **0.4488** |

- **Diagnosis:** Underground/obscure-taste users (`Q1`) suffer a **massive `-0.0562` ROC-AUC drop (`0.8459` vs `0.9021`)** and a **`-28.0%` relative Stage-1 `Recall@200` collapse (`0.3231` vs `0.4488`)** compared to mainstream (`Q4`) users (Spearman `rho = +0.1933, p = 7.1e-10`). Obscure tracks have sparse co-listening neighborhoods in the 40,956-user ListenBrainz RDLAE matrix, so the CF projector relies more heavily on acoustic fallback (`Pure Audio`, which stays flat at `~0.05` across all popularity quartiles!).

### 4.4 By Dominant Macro-Genre (6 Catalog Macro-Genres)

| Dominant Macro-Genre | `n` Users | Mean Hist | Catalog Tracks (`%`) | Tracks / Artist | Median Track Users (40k) | Pure Audio | EASE^R | Tidal v2 | Flagship (`cap=2`) NDCG / **AUC** | Peak (`None`) | Stage-1 R@200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`electronic`** *(weakest)* | 56 | 246.2 | 1,267 (`12.4%`) | 1.75 | **139.0** | **0.0222** | 0.1311 | 0.0918 | **0.0960 / 0.8232** | 0.1313 | **0.2454** |
| **`rock_indie`** *(#2 weakest)* | 134 | 147.4 | 1,306 (`12.7%`) | **1.70** | 218.0 | 0.0399 | 0.1230 | 0.0927 | 0.1136 / 0.8558 | 0.1270 | 0.3160 |
| **`hiphop_rnb`** | 168 | 180.1 | 1,731 (`16.9%`) | 2.13 | 211.0 | 0.0340 | 0.1465 | 0.0821 | 0.1257 / 0.8595 | 0.1505 | 0.3816 |
| **`metal_punk`** | 265 | 152.2 | 2,138 (`20.9%`) | 2.38 | 254.0 | 0.0573 | 0.1387 | 0.1246 | 0.1440 / 0.8744 | 0.1786 | 0.3650 |
| **`jazz_classical_world`** | 77 | 187.9 | 1,575 (`15.4%`) | 1.79 | 185.0 | 0.0496 | 0.1426 | 0.1309 | 0.1497 / 0.8673 | 0.1757 | 0.3304 |
| **`pop`** *(strongest)* | 300 | 130.7 | 2,230 (`21.8%`) | **2.43** | 224.5 | **0.0596** | 0.1968 | 0.1369 | **0.1753 / 0.8823** | **0.1920** | **0.4037** |

- **Why `electronic` (`0.0960` Flagship, `0.8232` AUC, `0.2454` R@200) fails worst:** Three compounding bottlenecks hit `electronic` simultaneously: (a) **weakest pure-audio discrimination (`0.0222` NDCG@20, `2.7x` worse than `pop`)** because 30s audio chunks blur instrumental electronic subgenres (IDM / ambient / synthwave / house / techno), (b) **sparsest ListenBrainz CF graph** (`139` median train users/track vs `254` metal / `224.5` pop) + smallest catalog slice (`12.4%`), and (c) **thin artist depth (`1.75` tracks/artist)**, which weakens LOO artist-coherence (`rock_indie` shares this `1.70` tracks/artist bottleneck).

### 4.5 Bottom-Decile (`Worst 100 Users`) Autopsy

| Diagnostic Trait | Worst 100 (`ROC-AUC = 0.6062`) | Mid 800 (`ROC-AUC = 0.8863`) | Best 100 (`ROC-AUC = 0.9873`) | Spearman `rho` vs ROC-AUC | Worst 100 (`NDCG@20 = 0.0`) | Best 100 (`NDCG@20 = 0.6198`) | Spearman `rho` vs NDCG@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`train_test_audio_cos`** | **0.0109** | 0.0618 | **0.1169** | **`+0.7076`** (`p=1e-152`) | **0.0369** | **0.0914** | **`+0.4933`** |
| **`mean_train_log_pop`** | **6.378** | 6.498 | **6.520** | **`+0.1933`** (`p=7e-10`) | 6.448 | 6.458 | `+0.0370` |
| **`genre_entropy`** | **2.307** | 2.315 | **2.156** | **`-0.1580`** (`p=5e-7`) | 2.314 | 2.268 | `-0.0539` |
| **`n_train_artists`** | 23.3 | 54.9 | 25.8 | `+0.1207` (`p=1e-4`) | **16.8** | **166.1** | **`+0.4902`** |
| **`hist_len` (tracks)** | 73.2 | 178.4 | 77.6 | `+0.0944` (`p=3e-3`) | **31.7** | **619.8** | **`+0.4445`** |
| **`top_artist_share`** | **0.228** | 0.168 | 0.202 | `-0.0890` (`p=5e-3`) | **0.207** | **0.105** | **`-0.3281`** |
| **Stage-1 `Recall@200`** | **0.1019** | - | **0.7780** | - | **0.1874** | **0.5239** | - |

- **Two distinct failure regimes in the bottom decile:**
  1. **Acoustic-disconnect failures (worst-100 ROC-AUC, `0.6062`):** Held-out unseen artists sit in an acoustically unrelated cluster (`train_test_audio_cos = 0.0109` vs `0.1169` for best-100!). Over-represented in **`hiphop_rnb` (`1.49x`)** and **`electronic` (`1.43x`)**. Critically, **`Tidal v2` beats Flagship on `61.0%` of these 100 users** (`0.6274` vs `0.6062`), **`Deezer Radio` on `52.0%`**, and **`EASE^R` on `50.0%`**, proving these bridges exist in human co-listening graphs even when audio cosine is near zero!
  2. **Zero-hit sparse-user failures (`388/1,000` users score `0.0` NDCG@20 on Flagship `cap=2`):** Driven by short histories (`worst-100 mean = 31.7` tracks, `16.8` train artists, `6.4` held-out test tracks) and high artist concentration (`top_artist_share = 0.207` vs `0.105`), over-represented in `jazz_classical_world` (`1.56x`) and `electronic` (`1.43x`). **`EASE^R` rescues `30.0%`** and **`Tidal v2` rescues `22.0%`** of these zero-NDCG users.

### 4.6 Stage-1 Retrieval vs Stage-2 Reranker Headroom Decomposition

| Mode (`p6f+CLAP2-L`) | Stage-1 `Recall@20` | `Recall@50` | `Recall@100` | **`Recall@200`** (`Hit@200`) | **`Recall@500`** (`Hit@500`) | `Recall@1000` (`Hit@1000`) | Stage-1 NDCG@20 | Stage-2 NDCG@20 (Lift) | **Oracle Top-200 NDCG@20** | **Oracle Top-500 NDCG@20** | Stage-2 Capture of Top-200 Oracle | **Stage-2 Rerank Gap (`@200`)** | **Stage-1 Retrieval Miss (`@200`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1-track`** (unc) | 0.0948 | 0.1651 | 0.2390 | **0.3453** (`88.9%`) | **0.5036** (`94.8%`) | 0.6364 (`97.6%`) | 0.1248 | 0.1446 (`+0.0198`) | **0.5578** | **0.6900** | 25.9% | **`+0.4132`** | `0.4422` |
| **`Flagship` (`cap=2`)** | 0.0987 | 0.1751 | 0.2548 | **0.3635** (`87.5%`) | **0.5375** (`95.4%`) | 0.6695 (`97.5%`) | 0.1168 | 0.1440 (`+0.0272`) | **0.5039** | **0.6396** | **28.6%** | **`+0.3599`** | `0.4961` |
| **`Peak` (`cap=None`)** | 0.0987 | 0.1751 | 0.2548 | **0.3635** (`87.5%`) | **0.5375** (`95.4%`) | 0.6695 (`97.5%`) | 0.1351 | 0.1681 (`+0.0330`) | **0.5651** | **0.7094** | **29.8%** | **`+0.3970`** | `0.4349` |

- **Where the remaining headroom lives (split ~45% Stage-2 / ~55% Stage-1):**
  - **Stage-2 Reranking Gap is MASSIVE (`+0.3599` on cap=2, `+0.3970` on Peak):** Stage-1 ALREADY puts at least one true unseen-artist hit into the Top-200 for **`87.5%` of all 1,000 users** (`95.4%` in Top-500!), yet Stage-2 currently captures less than **30%** of the Top-200 Oracle ceiling (`0.1440 / 0.5039`)!
  - **Artist-cap (`cap=2`) cost is small (`-0.0241` vs Peak)** relative to the `+4.62` unique artists gained (`10.00 -> 14.62`).
  - **Expanding the Stage-2 candidate pool from Top-200 -> Top-500** adds `+0.1443` unconstrained Oracle ceiling (`0.5651 -> 0.7094`) and cuts total misses in half (`12.5% -> 4.6%` zero-hit users)!

---

## 5. Top-5 Highest-ROI Concrete Engineering Fixes Exposed by This Audit

1. **Reweight Stage-1 `UnifiedV3` toward `EB-Ridge` (Drop/Downweight Noisy `w_local + w_csls`) & Expand Stage-2 Candidate Pool to Top-500 (`EST. +0.015 to +0.025 Cold NDCG@20`, Zero Extra Compute):**
   - *Evidence:* Pure `EB-Ridge` alone (`0.1442`) crushed our current Stage-1 `UnifiedV3` (`0.1248`) by **`+0.0194` (+15.5%)** across all 1,000 users because `w_local + w_csls` (`0.48` weight, where `local kNN` scores `0.0920`) dilutes `EB-Ridge`. Shifting Stage-1 weight to `~0.80 EB-Ridge / ~0.20 CSLS` and widening the Stage-2 candidate pool from `K=200 -> K=500` (boosting Stage-1 Hit rate from `87.5% -> 95.4%` and Oracle ceiling from `0.5651 -> 0.7094`) immediately strengthens both stages.
2. **History-Length-Adaptive `EB-Ridge` Regularization (`lam(L)` & `eb_mix(L)`) for Light Users (`25-40` Tracks) (`EST. +0.010 to +0.018` on Light Users):**
   - *Evidence:* Light users (`25-40` tracks) have `-0.0514` lower AUC than `201+` users (`0.8423` vs `0.8937`) and dominate the zero-NDCG worst-100 (`mean 31.7` tracks), while `EASE^R` beats Flagship on `25-40` (`0.1090` vs `0.0858`). Replacing the fixed `lam=10, eb_mix=0.50` with length-adaptive shrinkage (`higher eb_mix` and stronger `artist_alpha` for `L < 50`, lighter `lam` for `L > 150`) directly attacks light-user variance without hurting heavy users.
3. **Listwise Set/Cross-Candidate Transformer Stage-2 Reranker (Replacing Pointwise MLP over Top-500) (`EST. +0.015 to +0.030`, Capturing the `+0.360` Stage-2 Gap):**
   - *Evidence:* Stage-2 currently scores each candidate *independently* via a 4K-param MLP and captures only `28.6%` of the Top-200 Oracle (`0.1440 / 0.5039`). A lightweight 2-layer cross-candidate Self-Attention / SetRank reranker over Top-500 candidates (with candidate-to-candidate artist/embedding context, relative percentile features, and listwise LambdaRank/NDCG loss trained on 15k+ external LB users) directly unlocks the `+0.36..+0.40` Stage-2 reranking gap and learns diversity-aware `cap=2` ordering natively instead of post-hoc greedy truncation.
4. **Scale External ListenBrainz CF Graph (100k+ Users + Multi-Hop 2nd-Order Artist/Track RDLAE) for Phase 7 Distillation (`EST. +0.015 to +0.025` on Underground `Q1` & Worst-100):**
   - *Evidence:* Underground `Q1` users lose `-0.0562` AUC (`0.8459` vs `0.9021`) and `-28%` Recall@200 (`0.3231` vs `0.4488`), and on the worst-100 acoustically-disconnected users (`train_test_audio_cos = 0.0109`), `Tidal v2` rescues `61%` and `EASE^R` rescues `50%`. Harvesting 100k-200k external ListenBrainz users (especially boosting obscure & electronic co-listening density) and adding 2-hop diffused RDLAE + artist-level CF targets to Phase 7 distillation gives audio-only embeddings the cross-genre bridges that 1-hop sparse track co-occurrence misses.
5. **Electronic & Thin-Artist Audio Upgrade: Beat/Rhythm/Timbre Full-Track Pooling + Subgenre-Balanced Contrastive Mining (`EST. +0.020+` on `electronic` & `rock_indie`):**
   - *Evidence:* `electronic` is our #1 genre failure (`0.0960` Flagship NDCG@20, `0.0222` Pure Audio, `0.2454` R@200, `1.43x` overrepresented in bottom-decile AUC) and `rock_indie` is #2 (`0.1136`, `1.70` tracks/artist). In Phase 7 (`#530`), add tempo/rhythm-sensitive `MERT` + `CLAP2-L` multi-scale chunk statistics (capturing percussive/synth envelope transitions beyond 3-chunk means), upweight `electronic`/`rock_indie` hard negatives during CF-projector contrastive training, and back off LOO artist-coherence smoothly by `1 - exp(-n_artist_tracks / 3)` so 1-2 track artists do not inject noisy LOO estimates.
