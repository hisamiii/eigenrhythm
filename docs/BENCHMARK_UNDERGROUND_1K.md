# Phase 7b: Wide-Genre Underground 1,000-User Discovery Benchmark (`bench_underground_1k`)

![Underground 1,000-User Benchmark](charts/bench_underground_1k.png)

## 1. Executive Summary & Experimental Protocol

- **Catalog:** `17,303` verified low-popularity underground tracks across `12,097` unique artists (`1.43` tracks/artist), spanning 6 balanced macro-genres (max single-genre share `17.23%`, strictly `<= 25%`).
- **Popularity Ceiling (Zero Mega-Mainstream):** Strict 15-day ListenBrainz artist listener ceiling `5..250` (actual max `250`), AND strict Deezer artist fan ceiling `< 100,000` (actual max `99522`), plus mainstream denylist.
- **Users & Zero-Leakage Guarantee:** `1,000` held-out ListenBrainz benchmark users (min `27` matched tracks, min `25` unique artists; median `363` tracks / `312` artists), strictly disjoint (`0/1000` overlap asserted) from `32,193` external ListenBrainz users used for Stage-2 RDLAE/CF alignment.
- **Locked Audio Teachers (100% Audio-Only at Inference):** `OpenMuQ/MuQ-MuLan-large` (512-d) + `laion/clap2-large-audioxl-s1B` (960-d) + `m-a-p/MERT-v1-330M` (3 layer groups + temporal std) + loudness-clean `mtg-upf/omar-rq-multifeature-25hz-fsq`, extracted on Colab `G4` (`3.06 CU` spent, `-16 dBFS` RMS normalized, `0` NaNs/Infs).
- **Evaluation Integrity Guarantees:** Tie-grouped exact PR-AUC (`sklearn` parity), seeded random zero-tie-breaking across all sparse rankers (commercial APIs, `EASE^R`, `Popularity`), symmetric-union RDLAE graph pairs (zero late-index starvation), disjoint external-LB IPS propensity weights, `tau=2.0` artist-size shrinkage on `+art_coh`, seen-artist sibling exclusion on Regime 6 (`0-play` tracks & artists), exact split-matched API seeds across all `1,000` users, and full unseen-artist candidate pool (`~16,900` tracks) on the strict 5-fold 0-play-artist audit. Note: because 100% of the `12,097` underground artists have `<= 2` catalog tracks (`max = 2`), `cap=2` is a no-op identical to uncapped `Peak`; the true diversity frontier is `Max-Div (cap=1, 20.00 unique artists@20)` vs `Peak (uncapped)`.

## 2. Corpus Distribution (Genre, Audio Source, Popularity Tier)

### Macro-Genre Balance

| Macro-Genre | Catalog Tracks | Catalog Share | Benchmark Users |
| :--- | ---: | ---: | ---: |
| `indie_shoegaze_postpunk` | 2,853 | 16.49% | 167 |
| `hiphop_rap` | 2,854 | 16.49% | 167 |
| `metal_punk_hardcore` | 2,853 | 16.49% | 167 |
| `electronic_idm_dnb` | 2,981 | 17.23% | 167 |
| `jazz_ambient_exp` | 2,909 | 16.81% | 166 |
| `folk_psych_world` | 2,853 | 16.49% | 166 |

### Multi-Source Audio Breakdown & Popularity Tiers

| Audio Source | Tracks | Share |
| :--- | ---: | ---: |
| `deezer` | 17,114 | 98.91% |
| `soundcloud` | 130 | 0.75% |
| `itunes` | 59 | 0.34% |

| Popularity Tier (15-Day LB Artist Listeners) | Tracks | Share |
| :--- | ---: | ---: |
| `indie_underground` | 12,324 | 71.22% |
| `ultra_underground` | 4,979 | 28.78% |

## 3. Full 1,000-User Underground Leaderboard (95% Bootstrap CIs)

### Cold Unseen-Artist (80/20 Artist Split) & Strict 0-Play Track Holdout (Regime 6)

| Model | Cold NDCG@20 (95% CI) | ROC-AUC | PR-AUC | MRR | Hit@5 | Hit@10 | Hit@20 | Rec@20 | Rec@50 | Rec@100 | Sticky NDCG@20 | IPS Cold | Long-Tail | R6 0-Play NDCG@20 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity (Ext LB) | 0.0103 [0.0079, 0.0128] | 0.5742 | 0.0082 | 0.0331 | 0.044 | 0.068 | 0.119 | 0.0019 | 0.0046 | 0.0085 | 0.0051 | 0.0005 | 0.0032 | 0.0253 |
| Deezer Radio API | 0.2183 [0.2062, 0.2304] | 0.6873 | 0.0671 | 0.4376 | 0.588 | 0.699 | 0.827 | 0.0467 | 0.0871 | 0.1340 | 0.1497 | 0.0743 | 0.1178 | 0.4048 |
| YTM Radio API | 0.1736 [0.1642, 0.1844] | 0.6512 | 0.0528 | 0.3661 | 0.541 | 0.732 | 0.844 | 0.0429 | 0.0835 | 0.1282 | 0.1228 | 0.0548 | 0.0938 | 0.3826 |
| Tidal OpenAPI v2 | 0.2696 [0.2578, 0.2826] | 0.6584 | 0.0737 | 0.5634 | 0.738 | 0.835 | 0.908 | 0.0600 | 0.1042 | 0.1549 | 0.1984 | 0.0866 | 0.1347 | 0.4702 |
| EASE^R (Ext LB) | 0.1751 [0.1642, 0.1847] | 0.7919 | 0.0566 | 0.3925 | 0.568 | 0.696 | 0.807 | 0.0406 | 0.0731 | 0.1115 | 0.1221 | 0.0302 | 0.0699 | 0.0253 |
| Hybrid Audio-EASE^R | 0.1981 [0.1868, 0.2092] | 0.8664 | 0.0781 | 0.4244 | 0.611 | 0.737 | 0.847 | 0.0472 | 0.0881 | 0.1394 | 0.1382 | 0.0369 | 0.1011 | 0.3317 |
| Pure Audio 1-Track (Zero CF) | 0.1440 [0.1356, 0.1532] | 0.8333 | 0.0574 | 0.3409 | 0.519 | 0.667 | 0.788 | 0.0325 | 0.0653 | 0.1110 | 0.0878 | 0.0668 | 0.0970 | 0.3317 |
| Pure Audio +Art Coh (Zero CF) | 0.1533 [0.1440, 0.1639] | 0.8389 | 0.0609 | 0.3426 | 0.505 | 0.655 | 0.790 | 0.0347 | 0.0706 | 0.1160 | 0.0931 | 0.0680 | 0.0966 | 0.3454 |
| EigenRhythm 1-Track + RR | 0.1963 [0.1855, 0.2065] | 0.8512 | 0.0743 | 0.4165 | 0.609 | 0.744 | 0.860 | 0.0475 | 0.0931 | 0.1418 | 0.1341 | 0.0781 | 0.1218 | 0.3460 |
| **EigenRhythm Max-Div (cap=1)** | 0.1968 [0.1863, 0.2073] | 0.8555 | 0.0802 | 0.4488 | 0.633 | 0.764 | 0.868 | 0.0450 | 0.0847 | 0.1261 | 0.1268 | 0.0747 | 0.1261 | 0.3804 |
| EigenRhythm Flagship (cap=2, =Peak) | 0.2182 [0.2060, 0.2310] | 0.8555 | 0.0802 | 0.4373 | 0.616 | 0.735 | 0.859 | 0.0521 | 0.0977 | 0.1485 | 0.1447 | 0.0823 | 0.1299 | 0.3842 |
| **EigenRhythm Peak (uncapped)** | 0.2182 [0.2060, 0.2310] | 0.8555 | 0.0802 | 0.4373 | 0.616 | 0.735 | 0.859 | 0.0521 | 0.0977 | 0.1485 | 0.1447 | 0.0823 | 0.1299 | 0.3842 |

### Diversity, Calibration, Catalog Exposure & Chrono-New Discovery (1,000 Users)

| Model | Unique Artists@20 | ILD@20 | Novelty@20 | Genre Cal KL@20 | Catalog Cov@20 | Gini@20 | Chrono-New NDCG@20 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity (Ext LB) | 19.03 | 0.9104 | 5.27 | 1.5801 | 0.3% | 0.9988 | 0.0077 |
| Deezer Radio API | 14.57 | 0.9600 | 5.44 | 0.6462 | 29.5% | 0.8462 | 0.0964 |
| YTM Radio API | 17.34 | 0.9635 | 5.70 | 0.4924 | 22.8% | 0.9078 | 0.1048 |
| Tidal OpenAPI v2 | 15.85 | 0.9695 | 5.17 | 0.4881 | 25.6% | 0.8746 | 0.0952 |
| EASE^R (Ext LB) | 18.19 | 0.9710 | 5.53 | 0.6259 | 14.3% | 0.9415 | 0.1004 |
| Hybrid Audio-EASE^R | 18.01 | 0.9541 | 5.56 | 0.6498 | 16.5% | 0.9305 | 0.1119 |
| Pure Audio 1-Track (Zero CF) | 18.92 | 0.7879 | 6.19 | 1.1847 | 37.0% | 0.8080 | 0.0762 |
| Pure Audio +Art Coh (Zero CF) | 16.66 | 0.7928 | 6.21 | 1.2525 | 35.5% | 0.8194 | 0.0843 |
| EigenRhythm 1-Track + RR | 18.73 | 0.8834 | 6.15 | 0.8347 | 46.0% | 0.7246 | 0.1002 |
| **EigenRhythm Max-Div (cap=1)** | 20.00 | 0.9068 | 6.12 | 0.8472 | 44.3% | 0.7422 | 0.1103 |
| EigenRhythm Flagship (cap=2, =Peak) | 15.04 | 0.8940 | 6.12 | 0.9920 | 41.4% | 0.7651 | 0.1109 |
| **EigenRhythm Peak (uncapped)** | 15.04 | 0.8940 | 6.12 | 0.9920 | 41.4% | 0.7651 | 0.1109 |

## 4. Strict 5-Fold Brand-New 0-Play-Artist Audit

Every fold strips 20% of catalog artists completely from external ListenBrainz BEFORE RDLAE, CF projector training, and EB-Ridge precision fitting, and ranks strictly over the FULL unseen-artist candidate pool (`~16,900` tracks, apples-to-apples with Cold Unseen-Artist).

- **Evaluated user-folds:** `5,000` (uncapped / full unseen-artist pool)
- **Cold NDCG@20:** `0.0846 [0.0812, 0.0878]` | **ROC-AUC:** `0.8343 [0.8327, 0.8360]` | **PR-AUC:** `0.0466`
- **MRR:** `0.1989` | **Hit@20:** `0.567` | **Recall@50:** `0.0488` | **IPS Cold:** `0.0382` | **Sticky (>=3):** `0.0539`

## 5. Live Commercial Streaming API Showdown (All 1,000 Underground Users)

### Ranking Performance & Underground Catalog Failure Gap

| Model / API | Cold NDCG@20 (95% CI) | ROC-AUC | PR-AUC | Hit@20 | Recall@50 | R6 0-Play NDCG@20 | Seed Artist Miss % | Held-Out Test Unreached % | Users w/ 0 Top-20 Hits |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deezer Radio API | 0.2183 [0.2062, 0.2304] | 0.6873 | 0.0671 | 0.827 | 0.0871 | 0.4048 | 0.2% | 50.2% | 17.3% |
| YTM Radio API | 0.1736 [0.1642, 0.1844] | 0.6512 | 0.0528 | 0.844 | 0.0835 | 0.3826 | 2.4% | 61.9% | 15.6% |
| Tidal OpenAPI v2 | 0.2696 [0.2578, 0.2826] | 0.6584 | 0.0737 | 0.908 | 0.1042 | 0.4702 | 3.0% | 60.8% | 9.2% |
| EASE^R (Ext LB) | 0.1751 [0.1642, 0.1847] | 0.7919 | 0.0566 | 0.807 | 0.0731 | 0.0253 | 0.0% | 0.0% | 19.3% |
| Pure Audio 1-Track (Zero CF) | 0.1440 [0.1356, 0.1532] | 0.8333 | 0.0574 | 0.788 | 0.0653 | 0.3317 | 0.0% | 0.0% | 21.2% |
| EigenRhythm 1-Track + RR | 0.1963 [0.1855, 0.2065] | 0.8512 | 0.0743 | 0.860 | 0.0931 | 0.3460 | 0.0% | 0.0% | 14.0% |
| **EigenRhythm Max-Div (cap=1)** | 0.1968 [0.1863, 0.2073] | 0.8555 | 0.0802 | 0.868 | 0.0847 | 0.3804 | 0.0% | 0.0% | 13.2% |
| **EigenRhythm Peak (uncapped / cap=2)** | 0.2182 [0.2060, 0.2310] | 0.8555 | 0.0802 | 0.859 | 0.0977 | 0.3842 | 0.0% | 0.0% | 14.1% |

### Head-to-Head Per-User Win Rates vs Commercial APIs (Cold Unseen-Artist NDCG@20)

| Our Model | vs Commercial API | Win % | Tie % | Loss % | Non-Tie Win % | Paired Delta NDCG@20 (95% CI) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Pure Audio (Zero CF) | Tidal v2 | 21.2% | 5.7% | 73.1% | **22.5%** | -0.1256 [-0.1365, -0.1143] |
| Pure Audio (Zero CF) | YTM Radio | 37.0% | 8.1% | 54.9% | **40.3%** | -0.0296 [-0.0382, -0.0206] |
| Pure Audio (Zero CF) | Deezer Radio | 29.7% | 8.7% | 61.6% | **32.5%** | -0.0743 [-0.0844, -0.0641] |
| EigenRhythm 1-Track + RR | Tidal v2 | 31.4% | 4.3% | 64.3% | **32.8%** | -0.0733 [-0.0844, -0.0612] |
| EigenRhythm 1-Track + RR | YTM Radio | 52.3% | 6.0% | 41.7% | **55.6%** | 0.0227 [0.0128, 0.0331] |
| EigenRhythm 1-Track + RR | Deezer Radio | 40.8% | 7.5% | 51.7% | **44.1%** | -0.0220 [-0.0320, -0.0110] |
| EigenRhythm Max-Div (cap=1) | Tidal v2 | 32.0% | 4.0% | 64.0% | **33.3%** | -0.0728 [-0.0824, -0.0621] |
| EigenRhythm Max-Div (cap=1) | YTM Radio | 51.7% | 6.4% | 41.9% | **55.2%** | 0.0232 [0.0130, 0.0333] |
| EigenRhythm Max-Div (cap=1) | Deezer Radio | 43.5% | 6.2% | 50.3% | **46.4%** | -0.0215 [-0.0316, -0.0110] |
| EigenRhythm Peak (uncapped / cap=2) | Tidal v2 | 36.2% | 4.2% | 59.6% | **37.8%** | -0.0514 [-0.0621, -0.0400] |
| EigenRhythm Peak (uncapped / cap=2) | YTM Radio | 56.1% | 6.5% | 37.4% | **60.0%** | 0.0446 [0.0336, 0.0554] |
| EigenRhythm Peak (uncapped / cap=2) | Deezer Radio | 47.2% | 6.3% | 46.5% | **50.4%** | -0.0001 [-0.0099, 0.0106] |

## 6. Per-Genre Breakdown (All 6 Macro-Genres, 1,000 Users)

| Macro-Genre | EASE^R Cold | Pure Audio Cold | EigenRhythm 1-Track | Max-Div (cap=1) Cold | Peak Cold | Peak ROC-AUC | Peak R6 0-Play |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `indie_shoegaze_postpunk` | 0.1714 | 0.1351 | 0.2093 | 0.2011 | **0.2225** | 0.8379 | 0.3726 |
| `hiphop_rap` | 0.1681 | 0.1223 | 0.1745 | 0.1720 | **0.1912** | 0.8577 | 0.3449 |
| `metal_punk_hardcore` | 0.2767 | 0.2401 | 0.3059 | 0.3177 | **0.3496** | 0.8804 | 0.5545 |
| `electronic_idm_dnb` | 0.2196 | 0.1652 | 0.2128 | 0.2133 | **0.2413** | 0.8518 | 0.4270 |
| `jazz_ambient_exp` | 0.0606 | 0.0780 | 0.1012 | 0.1059 | **0.1165** | 0.8458 | 0.2415 |
| `folk_psych_world` | 0.1531 | 0.1226 | 0.1737 | 0.1701 | **0.1874** | 0.8591 | 0.3635 |

## 7. Popularity-Tier Breakdown (`ultra_underground` vs `indie_underground`, 1,000 Users)

| Model | Ultra-UG (5-40) NDCG@20 | Ultra-UG ROC-AUC | Indie-UG (41-250) NDCG@20 | Indie-UG ROC-AUC |
| :--- | ---: | ---: | ---: | ---: |
| Popularity (Ext LB) | 0.0023 | 0.4715 | 0.0112 | 0.5195 |
| Deezer Radio API | 0.0647 | 0.5708 | 0.2205 | 0.6953 |
| YTM Radio API | 0.0537 | 0.5500 | 0.1768 | 0.6585 |
| Tidal OpenAPI v2 | 0.0707 | 0.5419 | 0.2695 | 0.6683 |
| EASE^R (Ext LB) | 0.0462 | 0.7036 | 0.1759 | 0.7783 |
| Pure Audio (Zero CF) | 0.0827 | 0.8458 | 0.1734 | 0.8318 |
| EigenRhythm 1-Track + RR | 0.1003 | 0.8600 | 0.2271 | 0.8499 |
| **EigenRhythm Max-Div (cap=1)** | 0.0923 | 0.8622 | 0.2218 | 0.8543 |
| **EigenRhythm Peak (uncapped)** | 0.1008 | 0.8622 | 0.2464 | 0.8543 |

## 8. Embedding Health Gate (`diagnostics.check_embedding_health`)

| View | OK | Dim | PC1 Var Ratio | Max |r(mix_db)| | Mean Pair Cosine |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `cf_main_s` | PASS | 512 | 0.00401 | 0.16760 | 0.00143 |
| `cf_r6_s` | PASS | 512 | 0.00367 | 0.18709 | 0.00053 |
| `clap2_m` | PASS | 512 | 0.01089 | 0.12683 | 0.00025 |
| `clap2_raw` | FAIL (raw) | 960 | 0.10828 | 0.45022 | 0.79252 |
| `clap2_s` | PASS | 512 | 0.00946 | 0.11937 | 0.00025 |
| `clap2_st` | PASS | 384 | 0.00413 | 0.06603 | 0.00133 |
| `mert_m` | PASS | 512 | 0.00335 | 0.07460 | 0.00060 |
| `mert_s` | PASS | 512 | 0.00328 | 0.06832 | 0.00064 |
| `mert_std` | PASS | 256 | 0.00661 | 0.29321 | -0.00031 |
| `mu_m` | PASS | 512 | 0.01178 | 0.14529 | 0.00082 |
| `mu_s` | PASS | 512 | 0.00605 | 0.16966 | 0.00055 |
| `mu_st` | PASS | 512 | 0.00406 | 0.13396 | 0.00036 |
| `omar_m` | PASS | 256 | 0.00833 | 0.04824 | -0.00014 |
| `omar_w` | PASS | 256 | 0.00720 | 0.04099 | 0.00014 |

## 9. Qualitative Findings & Failure-Mode Analysis

1. **Ultra-Underground Crossover (5-40 Listeners):** On the deepest underground tier (`4,979` tracks), **100% audio-only `EigenRhythm Peak` (`0.1008` NDCG@20, `0.8622` ROC-AUC) decisively beats every commercial streaming API** (`Tidal v2` `0.0707` / `0.5419`, `Deezer` `0.0647`, `YTM` `0.0537`) and `EASE^R` (`0.0462`). Even **zero-CF `Pure Audio`** (`0.0827`) outperforms all three commercial APIs on ultra-underground music.
2. **Why Commercial APIs Score Strongly on Indie-Underground Top-20 Yet Collapse Globally:** Because `98.9%` of catalog tracks were sourced via Deezer previews (for fast 30s audio acquisition), `97%+` of seed artists exist in Tidal/Deezer/YTM's global multi-million-user co-play graphs. On the upper `indie_underground` (`41-250`) tier, `Tidal v2` leverages orders of magnitude more proprietary listener data than our `32,193` external ListenBrainz users to lead top-20 `Cold NDCG@20` (`0.2696` vs `EigenRhythm Peak` `0.2182`). However, all three commercial APIs suffer severe graph sparsity: they leave **`50.2%` (Deezer) to `61.9%` (YTM) / `60.8%` (Tidal)** of held-out test tracks completely unreached (score `0`), collapse on full-catalog `ROC-AUC` (`0.6512-0.6873` vs `EigenRhythm` `0.8555`), trail `EigenRhythm` on exact tie-grouped `PR-AUC` (`0.0802` vs `Tidal` `0.0737`), trail on `Chrono-New` (`0.1109` vs `Tidal` `0.0952` / `Deezer` `0.0964` / `YTM` `0.1048`), and expose far less of the catalog (`22.8%-29.5%` vs `41.4%-46.0%`).
3. **Matched-Data Superiority Across All 6 Macro-Genres:** Given the exact same `32,193`-user external ListenBrainz training pool, `EigenRhythm Peak` beats `EASE^R` across **all 6/6 macro-genres** (`0.2182` vs `0.1751`, `+24.6%`), beats `Hybrid Audio-EASE^R` (`0.1981`) with **zero CF lookup at inference**, delivers `2.73x` higher IPS-debiased cold NDCG (`0.0823` vs `0.0302`), `+85.8%` higher Long-Tail NDCG, `15.2x` higher 0-play Regime 6 NDCG (`0.3842` vs `0.0253`), and `2.9x` higher catalog coverage (`41.4%` vs `14.3%`).
4. **Diversity Frontier & Structural Caveats:** Because every catalog artist has `<= 2` tracks (`12,097` artists / `17,303` tracks), `cap=2` equals uncapped `Peak`; `Max-Div (cap=1)` trades `0.0214` Cold NDCG (`0.1968`) for `20.00/20` unique artists, our highest `Hit@20` (`0.868`), and `44.3%` catalog coverage. On the strict 5-fold brand-new 0-play-artist audit (full `~16,900` candidate pool, artists stripped even from external LB), `EigenRhythm` sustains `0.0846` NDCG@20 and `0.8343` ROC-AUC purely from waveforms. Remaining opportunity: a future non-streaming-catalog benchmark (Bandcamp/SoundCloud/local files absent from Deezer/Tidal/YTM) would quantify the zero-index commercial failure mode that preview-sourced catalogs understate.

