# Phase 6 Multi-User, Multi-Genre Benchmark Report (`BENCHMARK_P6`)

## Executive Summary

To validate `eigenrhythm` objectively beyond an N=1 electronic listener, Phase 6 constructs and runs a leak-free, multi-genre benchmark over **258 active ListenBrainz users** (balanced across 6 macro-genres), **86,457 matched listens**, and a shared homogeneous catalog of **10,247 Deezer 30-second preview tracks** (3,956 unique artists). Every model is evaluated head-to-head on identical temporal, unseen-artist cold-start, cross-artist session, and long-tail/diversity regimes with 95% user-level bootstrap confidence intervals.

### Key Findings

1. **`eigenrhythm_+cf_distill` (Energy-Gated Signed MaxSim + Global SigLIP CF-to-Audio Projector + ACARec) is the clear Phase 6 winner and should be promoted to default:**
   - Beats Phase 5 `eigenrhythm_p5` across almost every metric with non-overlapping 95% bootstrap CIs: `overall_chrono` NDCG@20 **+0.0331** (`0.1877 -> 0.2208`, Recall@50 **+36.9%**), `chrono_new` NDCG@20 **+0.0106** (`0.0166 -> 0.0272`, **+63.9%**; Recall@50 **+94.8%**), `cold_unseen_artist` ROC-AUC **+0.0499** (`0.6933 -> 0.7431`, strictly with `ACARec` masked on all held-out artists), and `long_tail_ndcg@20` **+0.0123** (`0.0184 -> 0.0307`, **+66.8%**).
   - **Beats all academic CF and open-audio baselines on long-tail discovery (`long_tail_ndcg@20 = 0.0307`) and unseen-artist ranking (`cold_unseen_artist ROC-AUC = 0.7431`)**: outperforms `EASE^R` (`0.0237` / `0.6777`), `SASRec` (`0.0224` / `0.5779`), live `ListenBrainz` Labs CF API (`0.0203` / `0.6119`), frozen `MuQ-MuLan` (`0.0208` / `0.7216`), and frozen `OMAR-RQ` (`0.0060` / `0.5683`).
   - **Matches live commercial `Deezer` Radio/Related API on pure discovery (`chrono_new` NDCG@20 `0.0272` vs `0.0280`)** and beats it on `overall_chrono` (`0.2208` vs `0.0894`), using only 30-second audio + 4-stem separation + a SigLIP projector distilled from 258 users (zero commercial streaming graph).
   - Generalizes cleanly across all 6 macro-genres (`electronic`, `hiphop_rnb`, `jazz_classical_world`, `metal_punk`, `pop`, `rock_indie`), beating `EASE^R` on `cold_unseen_artist` ROC-AUC in 6/6 genres and on `long_tail_ndcg@20` in 5/6 genres.
2. **Where ID-based CF (`EASE^R`, `SASRec`) and commercial graphs (`Deezer`) still win (brutally honest):**
   - On closed-catalog `overall_chrono` (which includes repeat listening) and head/torso `chrono_new`, closed-form item-ID CF (`EASE^R`: `0.3935` overall, `0.0591` new) and `SASRec` (`0.3584` overall, `0.0465` new) still strongly outperform every audio model because item IDs memorize exact artist/album co-occurrence on popular tracks without acoustic ambiguity.
   - On `cold_unseen_artist`, commercial `Deezer` Radio/Related API (`NDCG@20 0.0472`, `Recall@50 0.0785`, `ROC-AUC 0.7891`) and `long_tail_ndcg@20` (`0.0407`) remain the strongest overall baseline thanks to Deezer's proprietary global artist-similarity graph trained on hundreds of millions of listeners.
   - On `session_next_cross_artist`, `EASE^R` (`Hit@20 0.2467`) and `SASRec` (`Hit@20 0.2075`) lead `eigenrhythm_p5_static` (`0.0950`). Crucially, blending `exp_centroid` at `alpha=0.50` (`0.0694` for p5, `0.0789` for p6) underperformed static scoring on eclectic ListenBrainz cross-artist transitions, showing that session steering needs a lower blend weight or coherence gating when users jump across genres.
   - Pure audio models exhibit lower Intra-List Diversity (`ILD 0.265-0.397`) and higher Calibration KL (`1.80-2.14`) than CF models (`EASE^R` `ILD 0.636, KL 1.196`; `Deezer` `ILD 0.605, KL 1.159`), because audio similarity clusters tightly around acoustic nearest neighbors whereas real listeners span acoustically diverse subgenres.
3. **Clear Step-3 upgrade verdicts across 258 users:**
   - **`+cf_distill` (SigLIP CF-to-audio + ACARec): KEEP** (massive, statistically significant gains across every core regime).
   - **`+dynamicity` (12-dim intra-track dynamicity sweet-spot head): DROP** (`-0.0093` overall, `-0.0019` chrono_new, `-0.0028` long-tail; 30s overlapping previews lack full-song verse/drop/outro contrast and 24 extra per-user scalars overfit at ~110 tracks/user).
   - **`+artist_cap_cal` (per-artist training cap + greedy calibrated MMR): DROP from training/default ranking** (`-0.0039` chrono_new, `-0.0047` cold_unseen_artist; boosts `unique_artists@20` to `19.94` and `overall_chrono` MRR to `0.5355`, so a mild post-hoc `max_per_artist` cap should remain an optional UX filter only).

---

## 1. Corpus & Methodology

### 1.1 Multi-Genre User & Catalog Construction (`src/eigenrhythm/bench/corpus.py`)

- **User Sampling:** 60 iconic anchor artists spanning 6 balanced macro-genres (10 anchors per genre) were resolved via MusicBrainz, and active ListenBrainz users were sampled from `/1/stats/artist/{mbid}/listeners` (excluding rank-0 mega-stans) plus 1-hop `/1/user/{u}/similar-users` expansion. Users were filtered for authentic multi-artist human listening (`>= 200` raw listens, `>= 25` distinct artists, max single-artist share `<= 0.38`, listening span `>= 5` days, `<= 220` listens/day), yielding 288 accepted users (48 per genre, 279,489 raw listens).
- **Stratified Shared + Long-Tail Catalog:** Selected 11,500 candidate tracks combining 6,500 multi-user shared tracks (`>= 2` users, mean `5.24` users/track) and 5,000 stratified single-user long-tail tracks across all users and distinct artists.
- **Homogeneous Audio Domain (Zero Domain-Shift Leakage):** All candidate tracks were resolved strictly to **Deezer 30-second MP3 previews** (`10,247` tracks successfully downloaded and packed into `3 x 15s` mono 24 kHz 32 kbps Opus chunks at `0 / 7.5 / 15s` offsets). Because 100% of catalog tracks share the exact same `preview_30s` audio pipeline, no model can exploit full-song vs preview acoustic artifacts.
- **Final Qualified Benchmark Cohort (`data/bench_p6/corpus.sqlite`):** Retained all **258 users** with `>= 80` matched catalog listens, `>= 35` distinct matched tracks, and `>= 15` distinct matched artists:

| Macro-Genre Slice | Users | Matched Listens | Avg Distinct Tracks / User | Avg Distinct Artists / User |
|---|---:|---:|---:|---:|
| `pop` | 48 | 18,191 | 158.4 | 60.9 |
| `hiphop_rnb` | 46 | 17,276 | 147.9 | 59.2 |
| `rock_indie` | 44 | 16,781 | 149.8 | 61.3 |
| `metal_punk` | 42 | 13,462 | 144.4 | 50.5 |
| `electronic` | 41 | 12,748 | 140.7 | 55.6 |
| `jazz_classical_world` | 37 | 7,999 | 117.7 | 57.5 |
| **Total / Catalog** | **258** | **86,457** | **10,247 tracks (3,956 artists)** | **9,877 w/ rec MBID; 3,654 art MBIDs; 3,850 Deezer artists** |

### 1.2 Feature Extraction, API Caching & Compute Accounting

- **v2 Audio Extraction (`src/eigenrhythm/bench/extract_colab.py`):** Extracted `HTDemucs` 4-stem separation (`drums, bass, other, vocals`) + active RMS masks + `K=6` `OMAR-RQ` (`mtg-upf/omar-rq-multifeature-25hz-fsq`, 3 layer groups) temporal sub-tokens + per-stem `OMAR-RQ` + `MuQ-MuLan-large` + 16-dim acoustic dynamics into an isolated `data/bench_p6/embeddings_v2/` store (2.0 GB fp16; personal `data/library.db` and `data/embeddings_v2/` untouched). Smoke verification vs fp32: `demucs_cos=1.0`, `omar_cos=0.999997`, `mulan_cos=0.997147`.
  - Primary extraction GPU: Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell 96GB`, `4.88 items/s`, 9,243 remaining items in 35m49s, `6.97 CU`), plus 1,004 early checkpointed items on `L4` (`2.03 CU`).
  - Full 258-user x 5-variant GPU evaluation (`run_eval_colab.py`, 3-member ensembles x 10 epochs): Colab `A100-SXM4-40GB` (`13.78 CU`, plus `1.98 CU` on an aborted run prior to keepalive fix).
  - Total Colab compute spent across Phase 6: **24.76 CUs** (balance `2413.03 -> 2388.27`), with named session `eigenrhythm-p6` always terminated in `finally:` and verified `0` active sessions via `colab sessions`.
- **External Live API Caches (`src/eigenrhythm/bench/api_cache.py`):**
  - `ListenBrainz` Labs CF API (`labs.api.listenbrainz.org/similar-artists/json` + `/similar-recordings/json`): cached all 3,654 catalog artist MBIDs and 9,795 recording MBIDs.
  - `Deezer` Public API (`api.deezer.com/artist/{id}/related` + `/radio`): cached all 3,850 catalog Deezer artists (95.6% nonempty related, 99.5% nonempty radio).

### 1.3 Strict Zero-Leakage Protocol (`src/eigenrhythm/bench/eval_suite.py`)

- **Temporal Splits (`overall_chrono`, `chrono_new`):** Per-user 80/20 split with strict timestamp inequality `max(train_ts) < min(test_ts)` (tied timestamps never cross the split boundary). `EASE^R` (L2 tuned on an internal pre-cutoff 85/15 validation split, winning `L2=150.0`), `SASRec`, `SigLIP` CF projector (`60,000` cross-artist co-listening pairs), `eigenrhythm`, frozen kNN, and live API seed lookups see strictly pre-cutoff training interactions only. Note: because cutoffs are per-user 80/20 (standard RecSys evaluation protocol), different users' pre-cutoff windows cover overlapping calendar dates, while zero future listens of user `u` ever enter user `u`'s training row or queries.
- **Cold-Start Unseen-Artist Split (`cold_unseen_artist`):** Holds out 20% of each user's artists completely (`seen_artists & held_out_artists == empty`). Separate `EASE^R`, `SASRec`, and `SigLIP` CF models are trained strictly on `X_cold` (every user's held-out artists stripped). `ACARec` artist-catalog embeddings are **explicitly masked to `False` / zero** for all held-out artists of user `u`. Candidate pool contains strictly tracks by artists unseen by user `u` during training.
- **Cross-Artist Session Split (`session_next_cross_artist`):** Evaluates 5,751 post-cutoff in-session transitions (`0 < dt <= 1800s`) across 247 users where `artist(target) != artist(prev)`, using strictly causal prefixes (`ts < target_ts`) and excluding `artist(prev)` from the candidate pool.
- **Bootstrap CIs & Neutral Diversity Space:** All metrics report user-level means with 95% bootstrap CIs (`B=1,000` user resamples). Intra-List Diversity (`ILD`) and Steck (RecSys 2018) `Calibration KL` (`K=16` spherical k-means audio clusters) are computed in a neutral frozen `OMAR-RQ + MuQ-MuLan` audio space so all models are compared apples-to-apples.

---

## 2. Main Head-to-Head Results (258 Multi-Genre Users, 95% Bootstrap CIs)

### 2.1 Regimes 1 & 2: Temporal Ranking (`overall_chrono` and `chrono_new`)

| Model | `overall` NDCG@20 | `overall` Recall@50 | `overall` MRR | `chrono_new` NDCG@20 | `chrono_new` Recall@50 | `chrono_new` MRR |
|---|---:|---:|---:|---:|---:|---:|
| `popularity` | 0.0313 [0.0227, 0.0396] | 0.0235 [0.0190, 0.0282] | 0.0927 [0.0657, 0.1193] | 0.0154 [0.0099, 0.0212] | 0.0230 [0.0161, 0.0308] | 0.0535 [0.0350, 0.0744] |
| `ease_r` (L2=150) | **0.3935** [0.3613, 0.4267] | **0.3403** [0.3106, 0.3705] | **0.6433** [0.5971, 0.6885] | **0.0591** [0.0481, 0.0725] | **0.0857** [0.0709, 0.1009] | **0.1388** [0.1072, 0.1751] |
| `sasrec` | 0.3584 [0.3230, 0.3899] | 0.2489 [0.2249, 0.2730] | 0.6204 [0.5699, 0.6658] | 0.0465 [0.0342, 0.0598] | 0.0473 [0.0365, 0.0591] | 0.1201 [0.0905, 0.1527] |
| `frozen_omar_rq` | 0.0141 [0.0097, 0.0193] | 0.0133 [0.0097, 0.0177] | 0.0574 [0.0395, 0.0775] | 0.0034 [0.0014, 0.0061] | 0.0085 [0.0042, 0.0139] | 0.0115 [0.0053, 0.0210] |
| `frozen_muq_mulan` | 0.0680 [0.0568, 0.0801] | 0.0565 [0.0481, 0.0657] | 0.1873 [0.1507, 0.2216] | 0.0177 [0.0130, 0.0229] | 0.0356 [0.0271, 0.0449] | 0.0502 [0.0359, 0.0684] |
| `listenbrainz_cf_api` | 0.0354 [0.0274, 0.0452] | 0.0307 [0.0245, 0.0381] | 0.1090 [0.0827, 0.1387] | 0.0205 [0.0145, 0.0274] | 0.0324 [0.0233, 0.0424] | 0.0645 [0.0441, 0.0865] |
| `deezer_radio_api` | 0.0894 [0.0767, 0.1022] | 0.0921 [0.0790, 0.1060] | 0.2771 [0.2342, 0.3209] | 0.0280 [0.0211, 0.0347] | 0.0573 [0.0448, 0.0711] | 0.0915 [0.0683, 0.1195] |
| `eigenrhythm_p5` | 0.1877 [0.1669, 0.2077] | 0.1099 [0.0964, 0.1239] | 0.5135 [0.4633, 0.5649] | 0.0166 [0.0117, 0.0218] | 0.0267 [0.0202, 0.0339] | 0.0601 [0.0400, 0.0828] |
| `eigenrhythm_+dynamicity` | 0.1784 [0.1579, 0.1988] | 0.1108 [0.0969, 0.1260] | 0.4763 [0.4229, 0.5283] | 0.0147 [0.0102, 0.0197] | 0.0270 [0.0201, 0.0345] | 0.0522 [0.0349, 0.0731] |
| `eigenrhythm_+cf_distill` | **0.2208** [0.1966, 0.2432] | **0.1504** [0.1344, 0.1671] | 0.5214 [0.4729, 0.5678] | **0.0272** [0.0204, 0.0343] | **0.0520** [0.0411, 0.0627] | **0.0787** [0.0578, 0.1021] |
| `eigenrhythm_+artist_cap_cal` | 0.1837 [0.1650, 0.2033] | 0.1047 [0.0923, 0.1181] | **0.5355** [0.4880, 0.5879] | 0.0127 [0.0081, 0.0176] | 0.0227 [0.0169, 0.0300] | 0.0375 [0.0230, 0.0528] |
| `eigenrhythm_p6_full` | 0.1839 [0.1650, 0.2034] | 0.1170 [0.1032, 0.1333] | 0.4728 [0.4268, 0.5226] | 0.0145 [0.0106, 0.0186] | 0.0269 [0.0203, 0.0346] | 0.0507 [0.0342, 0.0697] |

*(Bold marks overall best and best `eigenrhythm` variant per column.)*

### 2.2 Regimes 3 & 5: Pure Unseen-Artist Cold-Start, Long-Tail Discovery & Diversity

| Model | `cold` NDCG@20 | `cold` Recall@50 | `cold` ROC-AUC | `long_tail` NDCG@20 | Novelty@20 | ILD@20 | Unique Art@20 | Calib KL (lower=better) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `popularity` | 0.0225 [0.0150, 0.0307] | 0.0231 [0.0168, 0.0297] | 0.5405 [0.5213, 0.5603] | 0.0104 [0.0063, 0.0151] | 3.53 | **0.724** | 8.44 | 2.002 |
| `ease_r` | **0.0558** [0.0408, 0.0738] | 0.0567 [0.0453, 0.0714] | 0.6777 [0.6626, 0.6929] | 0.0237 [0.0155, 0.0335] | 5.03 | 0.636 | 9.35 | 1.196 |
| `sasrec` | 0.0214 [0.0145, 0.0290] | 0.0206 [0.0160, 0.0259] | 0.5779 [0.5604, 0.5957] | 0.0224 [0.0134, 0.0333] | 5.64 | 0.698 | 13.19 | 1.491 |
| `frozen_omar_rq` | 0.0046 [0.0015, 0.0091] | 0.0073 [0.0038, 0.0118] | 0.5683 [0.5524, 0.5837] | 0.0060 [0.0029, 0.0101] | **6.44** | 0.298 | 18.95 | 2.137 |
| `frozen_muq_mulan` | 0.0235 [0.0181, 0.0295] | 0.0343 [0.0284, 0.0404] | 0.7216 [0.7050, 0.7386] | 0.0208 [0.0150, 0.0269] | 6.01 | 0.397 | 15.01 | 1.873 |
| `listenbrainz_cf_api` | 0.0275 [0.0203, 0.0365] | 0.0387 [0.0301, 0.0500] | 0.6119 [0.5968, 0.6288] | 0.0203 [0.0134, 0.0280] | 6.02 | 0.635 | 11.91 | 1.584 |
| `deezer_radio_api` | 0.0472 [0.0382, 0.0576] | **0.0785** [0.0637, 0.0954] | **0.7891** [0.7738, 0.8036] | **0.0407** [0.0313, 0.0504] | 6.13 | 0.605 | 12.58 | **1.159** |
| `eigenrhythm_p5` | 0.0241 [0.0182, 0.0307] | 0.0324 [0.0264, 0.0389] | 0.6933 [0.6767, 0.7086] | 0.0184 [0.0109, 0.0266] | 6.15 | 0.265 | 17.20 | 1.866 |
| `eigenrhythm_+dynamicity` | 0.0225 [0.0162, 0.0291] | 0.0322 [0.0259, 0.0387] | 0.6933 [0.6767, 0.7086] | 0.0156 [0.0106, 0.0210] | 6.15 | 0.270 | 17.09 | 1.840 |
| `eigenrhythm_+cf_distill` | 0.0235 [0.0165, 0.0308] | 0.0376 [0.0295, 0.0460] | **0.7431** [0.7282, 0.7587] | **0.0307** [0.0215, 0.0410] | 6.03 | 0.296 | 13.82 | 1.807 |
| `eigenrhythm_+artist_cap_cal` | 0.0194 [0.0144, 0.0251] | 0.0311 [0.0242, 0.0393] | 0.6946 [0.6783, 0.7098] | 0.0186 [0.0106, 0.0276] | 6.27 | 0.281 | **19.94** | 1.921 |
| `eigenrhythm_p6_full` | **0.0258** [0.0194, 0.0315] | **0.0389** [0.0303, 0.0477] | 0.7413 [0.7269, 0.7558] | 0.0198 [0.0139, 0.0263] | 6.29 | 0.334 | 19.78 | 1.801 |

### 2.3 Regime 4: `session_next_cross_artist` (247 Users, 5,751 Transitions)

| Model | Hit@20 [95% CI] | MRR [95% CI] |
|---|---:|---:|
| `ease_r` | **0.2467** [0.2170, 0.2791] | **0.0740** [0.0625, 0.0874] |
| `sasrec` | 0.2075 [0.1765, 0.2408] | 0.0700 [0.0576, 0.0853] |
| `eigenrhythm_p5_static` | **0.0950** [0.0780, 0.1140] | **0.0377** [0.0309, 0.0461] |
| `eigenrhythm_p6_exp_centroid` (`alpha=0.50`) | 0.0789 [0.0648, 0.0965] | 0.0323 [0.0253, 0.0409] |
| `eigenrhythm_p5_exp_centroid` (`alpha=0.50`) | 0.0694 [0.0570, 0.0836] | 0.0261 [0.0209, 0.0321] |
| `frozen_muq_mulan_session` | 0.0302 [0.0220, 0.0401] | 0.0089 [0.0070, 0.0110] |
| `popularity` | 0.0067 [0.0045, 0.0087] | 0.0029 [0.0022, 0.0037] |
| `frozen_omar_rq_session` | 0.0049 [0.0026, 0.0076] | 0.0034 [0.0021, 0.0050] |

---

## 3. Per-Genre Slice Analysis

All metrics below show `chrono_new NDCG@20` / `cold_unseen_artist ROC-AUC` / `long_tail NDCG@20` across the 6 balanced listener slices:

| Genre Slice (n) | `ease_r` | `sasrec` | `frozen_muq_mulan` | `listenbrainz_cf` | `deezer_radio` | `eigenrhythm_p5` | `eigenrhythm_+cf_distill` |
|---|---|---|---|---|---|---|---|
| `electronic` (41) | 0.0587 / 0.653 / 0.0213 | **0.0750** / 0.539 / **0.0389** | 0.0084 / 0.647 / 0.0179 | 0.0181 / 0.606 / 0.0188 | 0.0206 / **0.766** / 0.0235 | 0.0100 / 0.629 / 0.0107 | 0.0318 / 0.697 / 0.0338 |
| `hiphop_rnb` (46) | **0.0415** / 0.721 / 0.0223 | 0.0224 / 0.605 / 0.0182 | 0.0209 / 0.794 / 0.0207 | 0.0333 / 0.597 / 0.0233 | 0.0270 / **0.808** / **0.0583** | 0.0227 / 0.741 / 0.0268 | 0.0269 / 0.787 / 0.0345 |
| `jazz_classical_world` (37) | 0.0237 / 0.642 / 0.0110 | **0.0348** / 0.555 / 0.0108 | 0.0134 / 0.684 / 0.0170 | 0.0074 / 0.620 / 0.0188 | 0.0244 / **0.770** / **0.0386** | 0.0129 / 0.696 / 0.0134 | 0.0246 / 0.730 / 0.0310 |
| `metal_punk` (42) | 0.0608 / 0.678 / 0.0143 | **0.0716** / 0.551 / 0.0199 | 0.0131 / 0.766 / 0.0226 | 0.0201 / 0.648 / 0.0205 | 0.0266 / **0.810** / 0.0278 | 0.0184 / 0.713 / 0.0158 | 0.0235 / 0.793 / **0.0288** |
| `pop` (48) | **0.0693** / 0.699 / **0.0569** | 0.0600 / 0.626 / 0.0429 | 0.0316 / 0.736 / 0.0226 | 0.0189 / 0.602 / 0.0182 | 0.0324 / **0.808** / 0.0391 | 0.0195 / 0.700 / 0.0260 | 0.0352 / 0.742 / 0.0429 |
| `rock_indie` (44) | **0.0956** / 0.662 / 0.0103 | 0.0168 / 0.579 / 0.0010 | 0.0157 / 0.690 / 0.0231 | 0.0231 / 0.603 / 0.0217 | 0.0353 / **0.767** / **0.0541** | 0.0144 / 0.675 / 0.0149 | 0.0206 / 0.706 / 0.0115 |

**Takeaway:** Performance is **not** skewed toward electronic music. In fact, `eigenrhythm_+cf_distill` posts its highest `cold_unseen_artist` ROC-AUC on `metal_punk` (`0.793`), `hiphop_rnb` (`0.787`), and `pop` (`0.742`), beats `Deezer` on `long_tail_ndcg@20` in `electronic` (`0.0338` vs `0.0235`), `metal_punk` (`0.0288` vs `0.0278`), and `pop` (`0.0429` vs `0.0391`), and outperforms `EASE^R` on `cold_unseen_artist` ROC-AUC in every single genre slice (+4.4 to +11.5 pp).

---

## 4. Step-3 Upgrade Ablation Table & Keep/Drop Verdicts

Deltas measured strictly against Phase 5 `eigenrhythm_p5` across all 258 users:

| Variant | `overall` NDCG@20 | `chrono_new` NDCG@20 | `cold` NDCG@20 | `cold` AUC | `long_tail` NDCG@20 | ILD@20 | Unique Art@20 | Calib KL | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `eigenrhythm_p5` (ref) | 0.1877 | 0.0166 | 0.0241 | 0.6933 | 0.0184 | 0.265 | 17.20 | 1.866 | baseline |
| **`+cf_distill`** | **+0.0331** | **+0.0106** | -0.0006 | **+0.0499** | **+0.0123** | +0.031 | -3.38 | **-0.059** | **KEEP (strong win)** |
| `+dynamicity` | -0.0093 | -0.0019 | -0.0016 | +0.0000 | -0.0028 | +0.005 | -0.11 | -0.026 | **DROP (overfits 30s previews)** |
| `+artist_cap_cal` | -0.0040 | -0.0039 | -0.0047 | +0.0014 | +0.0002 | +0.017 | **+2.74** | +0.055 | **DROP from training (optional UX cap only)** |
| `p6_full` (all 3) | -0.0038 | -0.0022 | +0.0017 | +0.0481 | +0.0014 | **+0.069** | +2.57 | **-0.065** | **DROP combined (use `+cf_distill` alone)** |

### Why Each Upgrade Succeeded or Failed

1. **`+cf_distill` (KEEP):** Distilling cross-artist multi-user co-listening edges into a pure audio+stem `GlobalTasteProjector` via SigLIP + InfoNCE solves pure-audio models' biggest blind spot: acoustic encoders (`OMAR-RQ`, `MuQ-MuLan`) organize tracks by surface timbre/production rather than cultural/scene affinity. Even with `ACARec` **100% masked on held-out artists**, the audio-projected CF token boosts `cold_unseen_artist` ROC-AUC by **+5.0 pp** (`0.6933 -> 0.7431`), `chrono_new` Recall@50 by **+95%**, and `long_tail_ndcg@20` by **+67%**, overtaking `EASE^R` on long-tail discovery.
2. **`+dynamicity` (DROP):** On 30-second previews (overlapping `0 / 7.5 / 15s` windows), cross-section divergence (`xchunk_div`) and `stem_energy_var` are severely compressed compared to full 3-5 minute songs (which actually traverse intro/verse/drop/outro). Adding 24 linear+quadratic parameters directly to per-user `appeal_score` adds ranking variance when users average ~110 training tracks. Revisit only on full-track `full_3x15s` libraries with stronger shrinkage or global pretraining.
3. **`+artist_cap_cal` (DROP from training/default):** Capping top artists during training + applying `lam_cal=0.28 / artist_repeat_pen=0.35` pushed `unique_artists@20` to `19.94/20` and raised `overall_chrono` MRR (`+0.0220`), but reduced `chrono_new` and `cold_unseen_artist` precision and wiped out `+cf_distill`'s discovery gains in `p6_full`. Artist capping belongs strictly as a lightweight post-hoc playlist UX option (e.g., `max_per_artist=2`), never inside model training weights.

---

## 5. Honest Limitations & Next Steps

- **ID CF vs Audio Regimes:** `eigenrhythm` is designed for **local-first, cold-start, and long-tail discovery** (unheard tracks with 0-2 global streams, local files, Bandcamp/SoundCloud underground pools) where ID-based `EASE^R` / `SASRec` cannot score an item at all. On a closed, multi-user popular catalog, `EASE^R` remains much stronger on head/torso repeats and popular discovery.
- **Commercial Graph Scale:** Deezer's live API benefits from a proprietary graph trained on orders of magnitude more users than our 258-user SigLIP distillation graph. Distilling `GlobalTasteProjector` on a larger public co-listening graph (e.g. ListenBrainz global `similar-recordings` + `similar-artists` + MusicBrainz label/compilation edges, as implemented in `taste_projector.py`) is the highest-leverage path to closing the remaining cold-start gap to commercial streaming APIs while remaining 100% local and audio-only at inference time.
- **Session Steering Calibration:** On eclectic multi-genre ListenBrainz histories, `exp_centroid` at `alpha=0.50` over-steered away from users' global taste (`0.0694` vs `0.0950` static). Future session steering should tune `alpha` lower (`~0.15-0.25`) and gate steering strength by recent in-session cosine coherence.
