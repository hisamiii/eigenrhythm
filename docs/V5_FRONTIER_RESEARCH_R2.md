# EigenRhythm V5 Frontier Research Blueprint (Round 2: Pushing Toward 75-85% Bayes Optimal)

- **Date:** 2026-12-25
- **Branch:** `research/frontier-r2` (base `master @ 0ba40ea`, building strictly **beyond** Round 1 `docs/V4_FRONTIER_RESEARCH.md` `Exp 1..8` and active sibling lanes `#863` `V4-NoSquash/BiLevel-CatRidge`, `#869` `H2-SetRank-Cap2/BayesCal`, `#871` `Signed-CF B^-/2-hop/SEMCo`, `#852` `V6E1 MFU`)
- **Scope:** Second-pass deep CPU forensics across the 5 hardest unsolved residual failure slices, empirical decomposition of the `11.8128 bpp` pure-audio Bayes floor, primary-source verification of 26 new 2025-2026 frontier arXiv papers, and **7 non-overlapping next-wave breakthroughs (`Exp 9..15`)** targeting **`75-85%` Bayes-optimal** 100% audio-inductive cold-start music discovery (`bench_p6 cap2: 0.210-0.255`, `ug1k cold@20: 0.300-0.350`, `ug1k uug@20: 0.165-0.200`, `bench_p6 inductive bpp <= 11.15`).
- **Safety & Verification Contract:** 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`, peak RSS `<= 4.13 GiB` across all 3 forensic suites, `stray_procs = 0`), SQLite `?mode=ro` strictly enforced, **zero `final_test` access**, zero GPU/TPU/Colab invocations, zero leakage (all hyperparameters/weights/temperatures fit strictly on disjoint `val_users`). Reproducible via:
  - `scripts/forensics_v5_r2_slices.py` (`bench_p6`: `338.6s`, `3.93 GiB`; `ug1k`: `375.1s`, `4.10 GiB`)
  - `scripts/forensics_v5_r2_bayes_duration.py` (`351.1s`, `2.51 GiB`)
  - `scripts/forensics_v5_r2_mechanisms.py` (`239.7s`, `4.13 GiB`)

---

## 0. Executive Summary: Six Empirical Surprises That Reshape the Post-V4 Path

Direct CPU forensic measurement on all 5 unsolved residual slices overturned several plausible hypotheses and exposed where the next `+150 to +350 bps` beyond Round 1 actually live:

1. **`DualGCN` Topology-Smoothed 3-Hop PPR Distillation (`arXiv:2610.19578`) Breaks the Strict 0-Play-Artist & `worst-100` Wall (`+190 bps` AUC, `+45.5 bps` NDCG@20, `+8.0 pp` `worst-100` Hit@500 at `$0 CU`):**
   - On 5-fold **strictly artist-disjoint** audio-to-CF distillation (`bench_p6`), raw 1-hop `EASE^R` spectral SVD is nearly un-distillable from audio (`5-fold R^2 = -0.0059`, `mean_cos = 0.0949`). Moving to 3-hop Personalized PageRank (`PPR`) jumps `worst-100` AUC by `+419 bps` (`0.5453 -> 0.5873`) and Hit@500 by **`+9.0 pp` (`46.0% -> 55.0%`)**. Anchoring 3-hop `PPR` with an audio-kNN topology-smoothed semantic prior *before* spectral SVD (`0.70*PPR + 0.30*S_aud + 0.25*(PPR@S_aud)`) lifts 5-fold alignment **`3.16x`** (`mean_cos 0.0949 -> 0.2993`, `R^2 -0.0059 -> +0.0615`), lifting 5-fold unseen-artist `all-1000` **NDCG@20 by `+45.5 bps` (`0.03646 -> 0.04101`), AUC by `+190 bps` (`0.7244 -> 0.7434`), Hit@20 by `+4.1 pp`, and Hit@500 by `+2.9 pp`** with just a linear Ridge projector!
2. **`ultra_underground` (`5-40` listeners) Is NOT an Acoustic-Signal Deficit -- It Is a Norm/Hubness Squeeze & OOD Atypicality Problem:**
   - On `ug1k`, `uug` ROC-AUC (`0.8345` S1, `0.8360` PA+AuT) is actually **HIGHER** than `indie_underground` (`0.8289` S1, `0.8142` PA), and **`Qwen3-ASR-1.7B AuT` (`0%` CF!) is the #1 solo modality on `uug` ROC-AUC (`0.8113`)**, beating `cf_main_m` (`0.8079`), `clap2_l_s` (`0.8087`), `mu_s` (`0.8051`), and `cf_main_s` (`0.8024`)!
   - Why does `uug_ndcg@20` (`0.0911`) still sit `2.3x` below `indie` (`0.2118`)? Because `uug` tracks are **`11.9x` more likely to have 0 CF plays** (`6.79%` vs `0.57%`), have `3.5x` lower CF support (`4` vs `14`), carry **significantly higher Mahalanobis semantic atypicality (`arXiv:2609.23117` pre-L2 whitened norm^2 = `89.30` vs `83.65`, Spearman `r = -0.1727` vs CF pop)**, and lose Top-20 slots to high-norm `indie` false positives (`4.982` mean score vs `5.301` `uug` hits). Adding zero-training **Sub-Manifold Local ZCA (`K=8`)** lifted `ug1k` PA immediately by **`+32.6 bps` overall, `+24.1 bps` `uug`, and `+33.3 bps` `jazz_ambient_exp`**!
3. **Instrumental `electronic` & `jazz` Are Starved of Production Craft & Early-Layer Acoustics (NOT Within-Genre Rank Collapse or Separated-Stem OMAR):**
   - Myth busted: within-genre effective rank (PR) is *higher* in `jazz_ambient_exp` (`195-348`) and `electronic` (`202-326`) than in top-scoring `metal_punk` (`145-282`), EXCEPT `stems_w` collapses in `jazz` (`PR = 165.6`). Separated `HTDemucs` `OMAR` stems are weak solo (`AUC 0.52-0.59`) and hurt instrumental NDCG when blended.
   - Instead, **40-d `craft_ab_dyn_40d` (`Audiobox Aesthetics PQ/PC/CE/CU` + `dynamicity_12d` + `dynamics_16` + `stem_active`)** alone achieves **`0.7042` solo `electronic` AUC** (matching the entire 234M 5-head student `0.7101`!) and blending 15% lifts **`electronic` AUC `+169 bps` (`0.7101 -> 0.7270`), `jazz` AUC `+118 bps` (`0.7170 -> 0.7288`), and all-1000 AUC `+184 bps`**! Early-layer **`mert_L0`** strictly beats late **`mert_L2`** (`+271 bps` AUC, `+81 bps` NDCG), and **`omar_temp_delta`** (late-minus-early arc) lifts `electronic` NDCG@20 by **`+35.5 bps`**!
4. **`acoustic-disconnect worst-100` (`mean_aud_cos = -0.0008`) Is `99.2%` Multi-Modal Centroid Cancellation + Multi-Hop Cultural Bridging (NOT True Acoustic Absence):**
   - Among the `127` `EASE^R`-rescued hits missed by `#714` in `worst-100`, `mean_aud_cos = +0.0017`, **YET `max_aud_cos = +0.2491` (`146x` higher than mean, HIGHER than `best-100`'s `0.2336`!), `top3_aud_cos = +0.2200`, `max_audiobox_cos = 0.9049`, and `99.21%` (`126/127`) match a training macro-genre!** Hard-partition `Mixture-of-Ridges` (`K=3` K-Means) failed top-20 (`-18..-24 bps`) due to small-cluster variance; **`RBF` Kernel Ridge** (`+146..+180 bps` AUC, `+1.1..+1.8 pp` Hit@200/500) + **`DualGCN` 3-hop PPR** (`+8.0 pp` `worst-100` Hit@500) + **Multi-Geometry Union Retrieval (`MGU-500`)** unlock those hits without splitting user histories!
5. **`light_25_40` Zero-Hit Users Already Have `85.6%` Hit@500; Per-User Temperature + `AKRR-Lin` + `Empirical GP` Fix Calibration & Recall:**
   - Even among the `215` zero-hit@20 `light_25_40` users, **`71.2%` already have a hit in Top-200 and `85.6%` in Top-500** (`Oracle@500 = 0.5902`), differing from hit users by `2.08x` lower `mean_audio_cos` (`0.0100` vs `0.0208`) at identical `n_train`/`n_test`.
   - Two clean falsifications: **PC subspace truncation (`k=64..384`) collapses `light_25_40` up to `4.7x`** (`0.0669 -> 0.0144`), and **positive-only `LOO-CV` collapses `lam -> 1.0`** (`-33.1 bps`). Meanwhile val-tuned bucket regularization wants **`33x` stronger L2 (`lam=100, bg=1` vs `lam=3, bg=10` for `heavy_201p`)**, `RBF` lifts `light_25_40` AUC by **`+180 bps`** (`0.7165 -> 0.7345`), `BayesCal` flips bucket calibration from **`rho_b = -0.80` -> `+0.80`** (`rho_u` `2.6x` higher), and a 5-feature per-user temperature `beta_u` slashes `#714` `bpp` by **`-78.7 mbpp` (`11.5824 -> 11.5036`)**!
6. **Honest Verdict on Breaking the `11.8128 bpp` Pure-Audio (`0%-CF`) Floor & `#751` Full-Length (`2-5m`) Signal:**
   - Val-optimal late fusion of all 7 pure-audio signals (`raw_mu + raw_c2l + rbf_hi_pa + whisper_v + craft_40d + raw_mert_std + raw_mert_l0`) + per-user `beta_u` drops `0%-CF` `bpp` to **`12.3055` (`65.12%` of old `L_inf`, `-50.4 mbpp` past `scale_250m_d1000`, `AUC 0.7834`)** -- proving ~`50-69 mbpp` comes from missing 30s acoustic/nonlinear features, **NOT** the full `543 mbpp` gap (`+493 mbpp` remains above `11.8128`). By contrast, 100% audio-inductive `#714` (zero test-time CF lookup) **already shatters `11.8128` at `11.5036 bpp` (`121.9%` of the old pure-audio floor)**!
   - Across `92,369` duration-resolved `#751` full tracks (`p50 = 218s`, `p90 = 420s`, mean `246.3s`), **`92.93%` exceed `EncoderV3`'s `S_max=6` (`90s`, mean `46.8%` coverage)** and **`41.59%` exceed `W=16` (`240s`, `88.2%` coverage; `W=24` covers `96.3%`)**. Real full songs (`3,616` local vs `4,000` previews) show **`1.844x` cross-chunk distance**, **`4.43x` `c1-c0` `mix_db` jump**, **`2.383x` vocal flip rate (`43.1%`)**, and **`15.4%` post-intro vocal emergence** -- **AND** raw duration (`AUC 0.5974`) and between-chunk dispersion (`AUC 0.5517`) predict **skips** on `library.db`, proving structural volatility must route to `SkipVetoHead`/`CAVE` fatigue rather than unconditioned positive relevance!

---

## 1. Deep CPU Forensics on the 5 Hardest Residual Failure Slices (Measured Numbers)

### 1.1 Slice (i): `ultra_underground` (`5-40` Listeners, `ug1k`, `n=961` Users, `4,979` Tracks)

#### Funnel & Geometry Comparison (`ultra_underground` vs `indie_underground`)

| Metric (100% CPU, `ug1k`) | `ultra_underground` (`n=4,979`) | `indie_underground` (`n=12,324`) | Ratio / Delta |
|---|---:|---:|---:|
| `PA 5-head` `NDCG@20` / `ROC-AUC` | `0.06990` / **`0.8286`** | `0.16622` / `0.8142` | `0.42x` NDCG / **`+144 bps` AUC** |
| `PA + Qwen3-ASR AuT` `NDCG@20` / `ROC-AUC` | **`0.07345`** (`+35.5`) / **`0.8360`** | -- | `+74 bps` AUC over PA |
| `S1 (PA+Whisp+CF)` `NDCG@20` / `ROC-AUC` | `0.09108` / **`0.8345`** | `0.21181` / `0.8289` | `0.43x` NDCG / **`+56 bps` AUC** |
| `S1` `Hit@20` / `Hit@200` / `Hit@500` | `51.4%` / `87.0%` / **`94.7%`** | `87.6%` / `98.6%` / `99.9%` | Only `5.3%` missed beyond 500 |
| `S1` `Oracle@200` / `Oracle@500` `NDCG@20` | `0.5328` / **`0.7122`** | `0.7765` / `0.8893` | `87.2%` of Oracle uncaptured! |
| `0`-play fraction in train `external_lb` | **`6.79%`** | `0.57%` | **`11.9x` higher zero-CF rate** |
| Median train `external_lb` user support | **`4.0`** | `14.0` | **`3.5x` sparser CF graph** |
| Mean audio hubness `r_mu_s` / CF hubness `r_cf_main_s` | `0.3574` / `0.2466` | `0.3456` / `0.2553` | Higher audio hub, lower CF hub |
| **`arXiv:2609.23117` Pre-L2 Whitened Norm^2 (`atyp_maha_sq`)** | **`89.301`** | `83.652` | **`+6.75%` higher OOD atypicality** (`r=-0.1727` vs CF pop) |
| Mean S1 z-score (`uug` hits / `indie` Top-20 FPs / `uug` misses) | `5.301` | `4.982` (FPs) / `1.516` (`uug` misses) | Tight `0.32 sigma` Top-20 margin! |

#### Solo Modality Ranking Inside `ultra_underground` (`ug1k`, sorted by `uug_auc`)

| Modality (Woodbury Ridge, `lam=10, bg=3`) | `all` `NDCG@20` (`AUC`) | **`uug` `NDCG@20` (`AUC`)** | `indie` `NDCG@20` (`AUC`) | Takeaway |
|---|---:|---:|---:|---|
| **`qwen3_aut_w` (`0%` CF!)** | `0.12457` (`0.7912`) | **`0.07377` (`0.8113`)** | `0.14512` (`0.7876`) | **#1 solo `uug` AUC -- beats ALL CF heads!** |
| `clap2_l_s` | `0.12118` (`0.7952`) | `0.06333` (`0.8087`) | `0.14789` (`0.7926`) | #2 solo `uug` AUC |
| `cf_main_m` (medium CF) | **`0.18110` (`0.8086`)** | **`0.08966`** (`0.8079`) | **`0.20956` (`0.8077`)** | Best Top-20 precision (`indie` & `uug`) |
| `acoustic_mrl_w` | `0.11553` (`0.7932`) | `0.06410` (`0.8052`) | `0.13983` (`0.7914`) | Strong compact pure-audio generalist |
| `mu_s` | `0.12589` (`0.7920`) | `0.06437` (`0.8051`) | `0.15305` (`0.7898`) | Core semantic backbone |
| `mert_std` (temporal flux!) | `0.11719` (`0.7923`) | `0.06193` (`0.8041`) | `0.14402` (`0.7905`) | Beats `mert_s` on `uug` AUC (`+37 bps`) |
| `cf_main_s` (sharp CF) | `0.17987` (`0.8031`) | `0.08916` (`0.8024`) | `0.20881` (`0.8022`) | Stronger Top-20, noisier tail than `cf_main_m` |
| `mert_s` / `cf_enc_s` / `clap2_s` | `0.125 / 0.126 / 0.121` | `0.8004 / 0.7963 / 0.7929` | `0.7869 / 0.7868 / 0.7751` | Complementary acoustic anchors |
| `stems_w` / `omar_w` / `whisper_v` | `0.080 / 0.064 / 0.054` | `0.7454 / 0.7096 / 0.6295` | `0.7314 / 0.6981 / 0.6160` | `AuT` crushes Whisper by `+1,818 bps` solo `uug` AUC! |

#### `$0 CU` Mechanistic Probes on `ug1k` (`all` vs `ultra_underground`)
- **Sub-Manifold Local ZCA (`K=8` audio-only spherical clusters, `0.75 PA + 0.25 local ZCA`):** `all` `0.13649 -> 0.13975` (**`+32.6 bps`**), `uug` `0.06990 -> 0.07231` (**`+24.1 bps`**), `jazz_ambient_exp` `0.0873 -> 0.09063` (**`+33.3 bps`**)!
- **`PA + RBF Kernel (0.30)`:** `all` `0.13750` (`+10.1 bps`, `AUC +36 bps`), `uug` `0.07052` (`+6.2 bps`, `AUC +35 bps`).
- **`PA + Local Top-3 MaxSim (0.20)`:** `uug` `AUC 0.8286 -> 0.8341` (`+55 bps`), `uug` NDCG `+9.2 bps` (`0.07082`), slight `-9.4 bps` on `all` (needs entropy gating).
- **Naive `nn_z` Sigmoid CF-Trust Gate vs Static Optimal Blend:** Lifted `uug` AUC by `+66 bps` (`0.8255 -> 0.8321`) and `all` AUC by `+31 bps` (`0.8241 -> 0.8272`), but dropped Top-20 NDCG (`0.1784 -> 0.1690`) because `nn_top10_cos` barely separates `uug` (`0.338`) from `indie` (`0.333`), whereas **`atyp_maha_sq` (`arXiv:2609.23117`) DOES separate them (`89.30` vs `83.65`, `r = -0.1727` vs CF pop)**!

---

### 1.2 Slice (ii): `jazz_ambient_exp` & `electronic` (`3x` Instrumental Ceiling, `ug1k` + `bench_p6`)

#### Within-Genre Effective Rank (PR) & CF-Lift Audit (`ug1k`, `17,303` tracks)

| `ug1k` Macro-Genre | `PA` NDCG (`AUC`) | `S1` NDCG (`AUC`) | `PA -> S1` Lift | `mu_s` PR | `clap2_l` PR | `stems_w` PR | `cf_main_s` PR | `S1` `Oracle@500` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`jazz_ambient_exp`** | `0.0873` (`0.7793`) | **`0.1033`** (`0.7843`) | **`+160 bps`** (weakest!) | `195.2` | `168.3` | **`165.6`** (lowest!) | `348.1` | `~0.72` |
| **`electronic_idm_dnb`** | `0.0952` (`0.7578`) | **`0.1148`** (`0.7788`) | **`+196 bps`** | `217.6` | `202.0` | `208.4` | `326.4` | `0.7385` |
| `folk_psych_world` | `0.0830` (`0.7618`) | `0.1078` (`0.7761`) | `+248 bps` | `227.3` | `234.9` | `213.8` | `343.0` | `0.7415` |
| `hiphop_rap` | `0.0791` (`0.7722`) | `0.1099` (`0.7884`) | `+308 bps` | `191.8` | `195.1` | `204.9` | `310.1` | `0.7576` |
| `indie_shoegaze_postpunk` | `0.0922` (`0.7547`) | `0.1263` (`0.7763`) | `+341 bps` | `252.4` | `241.0` | `221.3` | `368.4` | `~0.74` |
| `metal_punk_hardcore` | `0.1354` (`0.8083`) | **`0.1738`** (`0.8260`) | **`+384 bps`** (strongest!) | **`161.3`** | **`144.6`** | `194.5` | **`281.6`** | `~0.77` |

*Key Diagnostic:* Instrumental genres do **NOT** suffer global-whitening rank collapse (`jazz`/`electronic` PR is higher than `metal` on every head except empty-vocal `stems_w`). Instead, they suffer (a) `2.4x` weaker `PA -> S1` CF transfer (`+160` vs `+384 bps`) and (b) missing **production craft, early acoustic harmonic texture, and arrangement arc**, as proven directly on `bench_p6` below:

#### Fine-Grained Untapped Pure-Audio Feature Audit (`bench_p6`, `1,000` Users, `0.85 PA + 0.15 Feature`)

| Untapped Pure-Audio Feature | All-1000 Solo `NDCG` (`AUC`) | All-1000 Blend `NDCG` (`AUC`) | `electronic` Solo `AUC` / Blend `NDCG` (`AUC`) | `jazz_classical` Solo `AUC` / Blend `NDCG` (`AUC`) | Verdict |
|---|---:|---:|---:|---:|---|
| **`Baseline PA 5-head`** | `0.04677` (`0.7387`) | `0.04677` (`0.7387`) | `--` / `0.06271` (`0.7101`) | `--` / `0.07513` (`0.7170`) | Reference |
| **`craft_ab_dyn_40d`** (`Audiobox+dyn12+dyn16+sact`) | `0.01930` (`0.6983`) | `0.04635` (**`0.7571`**, **`+184`**) | **`0.7042`** / `0.06312` (**`0.7270`**, **`+169`**) | **`0.6831`** / **`0.07662`** (**`0.7288`**, **`+118`**) | **MASSIVE HIT (40 dims!)** |
| **`audiobox_8d`** (just `PQ/PC/CE/CU` mean+std!) | `0.00997` (`0.6587`) | **`0.04798` (`+12.1`)** / **`0.7544` (`+157`)** | `0.6611` / `0.06084` (**`0.7233`**, **`+132`**) | `0.6323` / `0.07551` (**`0.7254`**, **`+84`**) | **8 floats -> `+157 bps` AUC!** |
| **`mert_L0`** (early acoustic layer!) | **`0.03544` (`0.7090`)** | `0.04644` (`0.7489`) | **`0.6823`** / **`0.06364`** (`0.7150`) | **`0.6951`** / **`0.07645`** (`0.7213`) | **Strictly beats `L1` & `L2`!** |
| `mert_L1` / `mert_L2` (mid / late) | `0.0322` / `0.0274` (`0.700` / `0.682`) | `0.0469` / `0.0466` (`0.749` / `0.748`) | `0.667` / `0.650` | `0.678` / `0.663` | Monotonic decay `L0 > L1 > L2` |
| **`raw_mert_std`** (timbral/rhythmic flux) | `0.02914` (`0.6700`) | **`0.04742` (`+6.5`)** / `0.7489` | `0.6592` / `0.06300` (**`0.7177`**, `+76`) | `0.6532` / `0.07597` (`0.7210`, `+40`) | Strong orthogonal micro-timing |
| **`omar_temp_delta`** (late minus early arc) | `0.00486` (`0.5103`) | `0.04507` (`0.7441`) | `0.5232` / **`0.06626` (`+35.5 bps`!)** | `0.4988` / `0.07531` (`0.7143`) | **Drop/build-up signal in `electronic`!** |
| `stem_drums / bass / other / vocals` (`OMAR`) | `0.005..0.009` (`0.525..0.587`) | `0.0459..0.0461` (`0.744..0.747`) | `0.505..0.554` / `0.0604..0.0631` | `0.518..0.560` / `0.0723..0.0750` | **FALSIFIED** (kills phase/harmony) |

---

### 1.3 Slice (iii): `light_25_40` (`bench_p6`, `n=334` Users, High-Dim $D/L \approx 15\text{--}20$)

#### Activity-Bucket Recall Funnel & Calibration Inversion (`#714` Post-`P0-1`, `n=1,000`)

| Activity Bucket (`n`) | `NDCG@20` | `ROC-AUC` | `P@1` | `Zero-Hit@20` | `Hit@200` | `Hit@500` | `Oracle@500` | `top1_z` (Inverted!) | Med `n_test` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`light_25_40` (`334`)** | `0.08430` | `0.8294` | `8.68%` | **`64.37%`** | **`81.44%`** | **`90.72%`** | `0.5902` | **`+6.383`** (highest!) | `6.0` |
| `med_41_90` (`333`) | `0.08666` | `0.8646` | `9.91%` | `46.85%` | `89.19%` | `94.29%` | `0.6376` | `+5.865` | `11.0` |
| `heavy_91_200` (`167`) | `0.11273` | `0.8606` | `19.16%` | `35.33%` | `94.61%` | `98.80%` | `0.7102` | `+5.210` | `23.0` |
| `heavy_201p` (`166`) | `0.33320` | `0.8745` | **`46.99%`** | `5.42%` | `99.40%` | `100.00%` | `0.9607` | **`+4.119`** (lowest!) | `86.5` |

- **Zero-Hit (`n=215`) vs Hit (`n=119`) Anatomy inside `light_25_40`:** Identical `n_train` (`25.71` vs `25.47`), `n_test` (`6.14` vs `6.37`), and `spectral_entropy` (`3.131` vs `3.114`), **YET `71.16%` of zero-hit users ALREADY have a hit inside Top-200 and `85.58%` inside Top-500!** What separates them is **`2.08x` lower `mean_audio_cos` (`0.0100` vs `0.0208`)**, lower `top3_audio_cos` (`0.1111` vs `0.1409`), and lower unique train artists (`16.9` vs `18.9`).

#### `$0 CU` Mechanistic Ablations on `light_25_40` (512-d Joint S1 Space, Val-Tuned on `n=600` -> Eval `n=1,000`)

| Mechanism | `all` `NDCG@20` (`AUC`) | `light_25_40` `NDCG@20` (`AUC`) | `light` `Hit@200 / 500` | `bpp` (Global / User-Cond) | `rho_u` / `rho_b` (`top1` vs `P@1`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `ridge_fixed_zscore` (`lam=10, bg=3`) | `0.09277` (`0.7521`) | `0.06807` (`0.7165`) | `65.3% / 80.2%` | `12.292 / 12.272` | `+0.116 / -0.80` (inverted!) | Baseline |
| `ridge_fixed_raw` (no row z-score) | `0.09240` (`0.7539`) | `0.06690` (`0.7183`) | `65.3% / 80.2%` | `12.614 / ~12.27` | **`+0.305 / +0.80`** (`2.6x`!) | Monotonic scale! |
| `bayescal_cholesky_post_var` | `0.09240` (`0.7539`) | `0.06690` (`0.7183`) | `65.3% / 80.2%` | `12.614` (needs `beta_u`!) | **`+0.304 / +0.80`** (`1.58 -> 6.76`) | Cures `7.6x` inversion! |
| `val`-tuned bucket `(lam, bg)` (`100/1` vs `3/10`) | `0.09276` (`0.7530`) | `0.06738` (`0.7167`) | -- | `12.862` | `+0.198 / +0.40` | Sparse wants `33x` higher `lam` |
| **`rbf_kernel_ridge` (`gamma=3.5, lam=1`)** | `0.08841` (**`0.7667`**, **`+146`**) | `0.06447` (**`0.7345`**, **`+180`**) | **`67.1% / 81.4%`** (`+1.8/+1.2 pp`) | `12.413` (`-201 mbpp` vs raw!) | `+0.261 / +0.80` | **Huge recall + AUC expander!** |
| **`AKRR-Lin` (`0.65 Lin + 0.35 RBF`, val-opt)** | `0.09232` (`0.7562`, `+42`) | `0.06694` (`0.7210`, `+44`) | `66.2% / 80.8%` | **`12.291 / 12.260`** (`-12.7 mbpp`) | Monotonic | Best single-score `bpp` & recall |
| `ridge_gcv_loo_per_user` (positive-only) | `0.08985` (`0.7598`) | `0.06359` (`-33 bps`) | -- | -- | Collapses `lam -> 1.3` | **FALSIFIED** (pos-only trivial LOO) |
| `light_subspace_pc_sweep` (`k=64..384` vs `512`) | -- | `0.0144 / 0.0253 / 0.0332` vs `0.0669` | -- | -- | **`4.7x` collapse at `k=64`!** | **FALSIFIED** (never truncate PCs!) |

---

### 1.4 Slice (iv): `acoustic-disconnect worst-100` (`bench_p6`, `mean_aud_cos = -0.00079`)

#### Forensic Anatomy of the `127` `EASE^R`-Rescued Hits Missed by `#714` (`32` Rescued Users)
- **`mean_aud_cos = +0.0017`**, **YET `top3_aud_cos = +0.2200` and `max_aud_cos = +0.2491`** (`146x` higher than mean, **HIGHER** than `best-100`'s `max_aud_cos = 0.2336`!)
- **`max_audiobox_cos = 0.9049`** and **`same_dom_genre_as_any_train = 99.21%` (`126/127` rescued tracks!)**
- **Root Cause Proven:** "Acoustic disconnect" is almost NEVER pure acoustic orthogonality -- it is **multi-modal centroid cancellation** (disjoint user sub-tastes averaging to `0.0017`) compounded by **1-hop CF sparsity**!

#### Multi-Hop Cultural Bridge & 5-Fold Artist-Disjoint Audio Distillation Showdown (`bench_p6`)

| Model / Regime | 5-Fold Artist-Disjoint `mean_cos` / `R^2` | `worst-100` `NDCG@20` / `AUC` | `worst-100` `Hit@200 / 500` | `all-1000` `NDCG@20` / `AUC` | `all-1000` `Hit@200 / 500` |
|---|---:|---:|---:|---:|---:|
| `PA 5-head` (0% CF) | n/a | `0.01769` / `0.5201` | `22.0% / 42.0%` | `0.04833` / `0.7487` | `72.8% / 86.0%` |
| `Local MaxSim` (raw top-3 audio) | n/a | `0.00421` / `0.5609` (`+408`) | `27.0% / 47.0%` | -- | Hub-swamped (`2.4%` rescue) |
| `Mixture-of-Ridges` (`K=3` K-Means, S1) | n/a | `0.02341` (`-18`) / `0.5572` (`+98`) | `37.0% / 50.0%` | `0.09033` (`-24`) / `0.7587` (`+67`) | `79.4% / 88.7%` (**FALSIFIED** top-20) |
| `#714` `S1` / `Full` (inductive 1-hop) | n/a | `0.03134` / `0.04314` (`0.6648`) | `46%->54%` / `63%->65%` | `0.1286` / `0.8528` | `87.5% / 95.4%` |
| **5-Fold Audio -> `raw_1hop_S1` (inductive)** | `0.0949` / `-0.0059` | `0.01558` / `0.5453` | `27.0% / 46.0%` | `0.03646` / `0.7244` | `68.9% / 83.9%` |
| **5-Fold Audio -> `raw_3hop_PPR` (inductive)** | `0.1373` / `-0.0075` | `0.01127` / **`0.5873` (`+419`)** | **`33.0% / 55.0%` (`+9.0 pp`!)** | `0.03594` / `0.7340` (`+96`) | `70.9% / 86.3%` (`+2.4 pp`) |
| **5-Fold Audio -> `DualGCN` Smoothed PPR (inductive)** | **`0.2993` (`3.16x`!) / `+0.0615`** | `0.01341` / **`0.5807` (`+354`)** | `28.0% / 54.0%` (`+8.0 pp`) | **`0.04101` (`+45.5`) / `0.7434` (`+190`)** | **`71.9% / 86.8%` (`+2.9 pp`)** |
| *Warm Oracle Ref:* `warm_ease_r_1hop` | warm IDs | `0.09086` / `0.6201` | `70.0% / 82.0%` | `0.16430` / `0.7299` | `90.3% / 94.8%` |
| *Warm Oracle Ref:* `warm_cf_3hop_ppr` | warm IDs | `0.07009` / **`0.8175` (`+1,974`!)** | **`76.0% / 86.0%`** | `0.13324` / **`0.8951` (`+1,652`!)** | **`92.0% / 96.6%`** |

---

### 1.5 Slice (v): `#751` Full-Length (`2-5m`) Structural Variance & Breaking the `11.8128 bpp` Floor

#### A. `#751` Manifest Coverage (`92,369` tracks) & Local Full-Track vs 30s Preview Structural Variance

| Structural Measurement (`?mode=ro`) | Full-Length (`3,616` local / `92,369` `#751`) | 30s Previews (`4,000` local) | Ratio / Operational Impact |
|---|---:|---:|---|
| `#751` Duration Quantiles (`p10 / p25 / p50 / p75 / p90 / p99`) | `105 / 155 / 218 / 300 / 420 / 752s` (mean `246.3s`) | `30.0s` | **`92.93%` exceed `S_max=6` (`90s`)!** |
| Mean Song Coverage (`W=2 / W=6 / W=12 / W=16 / W=24`) | `16.4% / 46.8% / 77.6% / 88.2% / 96.3%` | `100%` | **`41.59%` STILL exceed `W=16` (`240s`); `W=24` hits `96.3%`** |
| Cross-chunk cosine distance (`1 - mean_cos`, `c0/c1/c2`) | **`0.0854`** (`c0-c1 cos = 0.9038`) | `0.0463` (`0.9561`) | **`1.844x` higher macro-structural drift** |
| Between-chunk share of total 18-token temporal variance | **`24.34%`** | `17.49%` | **`1.392x` higher inter-section variance** |
| `mix_db` jump (`chunk1 - chunk0`) / total `mix_db` range | **`+0.0399`** / `0.0465` | `+0.0090` / `0.0309` | **`4.43x` larger intro-to-body loudness rise!** |
| Vocal activity flip rate / post-chunk-0 vocal emergence | **`43.06%`** / **`15.35%`** | `18.07%` / `7.80%` | **`2.383x` vocal flip / `1.97x` delayed vocal entry** |
| `library.db` Sticky (`n=605`) vs Skip-Only (`n=138`) ROC-AUC | `duration_s = 0.4026` (**`0.5974` skip AUC!**), `between_share = 0.4483` (**`0.5517` skip AUC!**), `mix_db_range = 0.4568` | n/a | **Raw length/volatility predicts SKIPS, not likes!** |

#### B. Exact `0%-CF` Pure-Audio `bits_per_play` Waterfall (`bench_p6`, `val=600 -> test=1,000`)

| Pure-Audio (`0%-CF`) Stage | `bpp` (Global `tau`) | `bpp` (User-Cond `beta_u`) | `% of Old Bayes` (`L_inf=11.8128`) | `cap2 NDCG@20` | `ROC-AUC` | Attribution Insight |
|---|---:|---:|---:|---:|---:|---|
| *Scaling-grid refs:* `v2_base` / `scale_250m` (`+art_coh`) | `12.3743` / `12.3559` | -- | `60.25%` / `61.56%` | `0.0393` / `--` | `0.7796` | Point-estimate `L_inf = 11.8128`, `pop = 12.1877` |
| `0a` `#622b` 4-head Ridge (z-scored / raw) | `12.5617` / `12.8114` | `12.5584` / `12.5596` | `47.22%` | `0.04677` | `0.7387` | `-251.8 mbpp` from per-user `beta_u` on raw scores |
| `1` `#622b` + `clap2_l` + `whisper_v` + `mert_std` + `dyn` | `12.7273` | **`12.4450`** | `55.25%` | `0.04728` | `0.7646` | **`-114.7 mbpp`**, `+260 bps` AUC from missing views |
| `2` Raw un-distilled `4T` teachers | `12.6496` | **`12.3592`** | `61.32%` | **`0.04862`** | `0.7748` | `-199.2 mbpp` student-to-4T distillation gap |
| `4` Joint `768-d` single-matrix concatenation Ridge | `12.9931` | `12.8771` (**`+477 mbpp`!**) | `24.66%` | `0.03550` | `0.6662` | **FALSIFIED:** $D/L$ nuisance-dim curse! |
| **`D` Val-Optimal 7-View Late Fusion (`4T + Whisp + Craft40d + MERT-L0/std + RBF`)** | **`12.3176`** | **`12.3055`** | **`65.12%`** (**`+3.56 pp`**) | `0.04822` | **`0.7834`** | **Best 30s `0%-CF` (`42%` wt on `RBF+Whisp+Craft40d`!)** |
| **`Ref` `#714` Audio-Inductive CF (0 test-CF lookup)** | **`11.5824`** | **`11.5036`** (`-78.7 mbpp`!) | **`121.88%`** | **`0.13115`** | **`0.8538`** | **ALREADY breaks `11.8128` by `-309 mbpp`!** |

> **Honest Verdict on `11.8128 bpp`:** Adding missing 30s acoustic/vocal/craft/RBF features + per-user temperature saves `-50.4 mbpp` past `scale_250m` (`61.56% -> 65.12%`), leaving `+493 mbpp` above `11.8128`. Breaking `11.8128` purely inside `0%-CF` requires fundamentally new acoustic information (`Qwen3-ASR AuT` + `CoJEPA` + `StemFX` + `W=24` full-song + `700k` lake scale), whereas the **100% audio-inductive cultural distillation regime (`DualGCN` 3-hop PPR + `#714` + per-user `beta_u`) ALREADY operates at `11.5036 bpp` (`-309 mbpp` below `11.8128`)**!

---

## 2. Primary-Source Verified 2025-2026 Frontier Literature (Beyond Round 1)

All 26 papers below were verified directly against primary `https://arxiv.org/abs/<id>` records on 2026-12-25 (zero overlap with Round 1's `V4_FRONTIER_RESEARCH.md` citation list; secondary search-snippet hallucinations such as `2608.01633` were caught and purged!).

### 2.1 Post-MuQ/MERT/CLAP2 Music SSL, Mixing Craft & Symbolic Alignment
- **`CoJEPA` (`arXiv:2608.30974`, Meseguer-Brocal, Kong, Hennequin / Deezer Research, Aug 2026):** Combines JEPA masked local sequence token prediction + global CLS contrastive learning in a **single shared backbone with zero EMA teacher and +0 serving params**, delivering its strongest gains specifically on **tonal and harmonic understanding**. Directly attacks `jazz_ambient_exp` / `electronic` without blowing up param count (`Exp 12`).
- **`StemFX` (`arXiv:2607.15634`, Cheng, Wu, Chen, Yeh, Chen, Yang, Jul 2026):** Learns **mixing style representations** by autoregressively predicting variable-length FX chains on source-separated stems (trained on 105K songs x 85 effects with a band-split multi-band CNN + FiLM encoder). Outperforms all baselines on mixing-style retrieval -- exact orthogonal teacher for our `electronic`/`jazz` production-craft gap (`Exp 12`).
- **`MIDI-REPA` (`arXiv:2610.20967`, Yu, Tsai, Yang, Oct 2026) & `Score-Aware Training + REPA` (`arXiv:2606.07387`, Cheng et al., Jun 2026):** Aligns early transformer layers with AMT-derived symbolic piano-roll targets (`MIDI-REPA`) and routes noisy/misaligned segments via score-aware schedules (`2606.07387`). Transfers cleanly as an auxiliary early-layer harmonic loss for `EncoderV3` (`Exp 15`) without adopting heavy generative decoders.
- **`ChordFormer` (`arXiv:2502.11840`, Akram et al., Feb 2025) & `BeatFM` (`arXiv:2508.09790`, Ru et al., Aug 2025):** Large-vocabulary Conformer chord recognition (`2502.11840`) and plug-and-play multi-dimensional temporal/frequency semantic aggregation over music foundation models for beat/downbeat tracking (`2508.09790`).
- **`Audio-JEPA` (`arXiv:2507.02915`, Tuncay et al., Jun 2025) & `AudioMAE++` (`arXiv:2507.10464`, Yadav et al., Jul 2025):** Validate JEPA masked spectrogram latent prediction and macaron SwiGLU audio transformers (already echoed in `EncoderV2` SwiGLU Conformer).
- *Evaluated & Rejected as Serving Backbones (see Section 4 Killed Ledger):* `Music-JEPA` (`arXiv:2607.22000`, piano-roll action world model), `SAGE` (`arXiv:2609.32755`, VAE codec), `MuFun` (`arXiv:2508.01178`, generative MIR), `ACE-Step` (`arXiv:2506.00045`), `DiffRhythm` / `DiffRhythm+` (`arXiv:2503.01183`, `2507.12890`), `HeartMuLa` (`arXiv:2601.10547`), `Pitch-class Steering` (`arXiv:2609.04516`).

### 2.2 Cold-Start Inductive Graph Distillation, Whitening Geometry & Hubness Equalization
- **`DualGCN: Bridging the Topological Divide` (`arXiv:2610.19578`, Qiu, Oct 2026):** Solves cold-start graph collapse via (1) anchoring the collaborative teacher with a **topology-smoothed semantic prior**, (2) **magnitude-agnostic cosine distillation + residual mapping**, and (3) **dynamic norm reconstruction** calibrating warm vs novel item retrieval scales. Directly validated by our Probe C (`+190 bps` AUC, `+45.5 bps` NDCG@20, `3.16x` cosine alignment!) (`Exp 9`).
- **`DiffCold` (`arXiv:2606.12245`, Zhang et al., Jun 2026):** Resolves the warm-vs-cold "seesaw dilemma" via a **Retrieval-Enhanced Aggregator** (anchoring cold items via semantically similar *training-bank* warm items) + **Simulation-Based Representation Alignment** (`Exp 9`).
- **`Whitening Inverts the Hierarchy` (`arXiv:2609.23117`, Ahnouch & Elaachak, Sep 2026):** Proves standard whitening reverses the encoder's spectral hierarchy into near-degenerate noise directions (explaining our `P0-1` `-170..-264 bps` ROC-AUC drop!) AND proves the **pre-L2 squared whitened norm** is a training-free Mahalanobis measure of semantic atypicality (confirmed on `ug1k`: `uug 89.30` vs `indie 83.65`, `r = -0.1727` vs CF pop!) (`Exp 14`).
- **`Dual Bank Sinkhorn Normalization (DBSN)` (`arXiv:2508.02538`, Pan et al., ACMMM 2025) & `NeighborRetr` (`arXiv:2503.10526`, Lin et al., CVPR 2025):** `DBSN` explains why `#774`'s single-bank QueryBank LME failed OOD (`-35.9 bps`) and fixes it by pairing a query bank with a domain-matched target bank via Sinkhorn OT; `NeighborRetr` balances hub centrality *during training*, generalizing under domain shift (`Exp 10`).
- **`Selective Sinkhorn Routing (SSR)` (`arXiv:2511.08972`, Nguyen et al., Nov 2025):** Parameter-free OT expert load-balancing for `MAMEX`/aspect MoE without auxiliary z-loss tuning.

### 2.3 Empirical GP, Semi-Parametric Kernel Ridge & Uncertainty-Stratified User Modeling
- **`Empirical Gaussian Processes` (`arXiv:2602.12082`, Lin, Ament, Tiao, Eriksson, Balandat, Bakshy / Meta, Feb 2026):** Learns data-driven GP mean/covariance priors directly from historical corpora via closed-form EM, proven KL-closest to the true data-generating process. Directly cures `light_25_40`'s isotropic prior misspecification (`Exp 11`).
- **`Adaptive Kernel Ridge Regression with Linear Structure (AKRR-Lin)` (`arXiv:2605.11806`, Bing & Wang, May 2026):** Augments KRR with an explicit separately-regularized linear component at identical complexity and zero extra tuning knobs, achieving minimax-optimal risk -- directly matching our Probe A (`RBF` `+180 bps` `light` AUC + linear top-20 precision!) (`Exp 11`).
- **`Uncertainty-Calibrated Recommendations for Low-Active Users` (`arXiv:2605.17788`, Zou et al., KDD 2026):** Proves optimal policy flips across user lifecycle: **risk-averse uncertainty deboosting (LCB)** for Low-Active Users (`light_25_40`) vs **UCB exploration** for High-Active Users (`heavy_201p`) (`Exp 11`).
- **`SLSRec` (`arXiv:2604.04530`, Zhou et al., Apr 2026):** Self-supervised contrastive disentanglement of long-term preferences vs short-term session intent (`Exp 15`).

### 2.4 Non-Autoregressive Transport Slate Reranking, CCBQP Diversity & Consumption Calibration
- **`DIRECTOR` (`arXiv:2607.26418`, Pu et al., Jul 2026):** Parallel non-autoregressive slate reranker generating dynamic per-position retrieval queries trained with entropy-regularized OT (`Sinkhorn`) and decoded via hard linear matching, with prefix-anchored credit assignment (`Exp 13`).
- **`Principled Diversity-Aware Retrieval via CCBQP` (`arXiv:2604.02554`, Lu & Sidiropoulos, Apr 2026):** Tight continuous Frank-Wolfe relaxation of Cardinality-Constrained Binary Quadratic Programming (`max r^T x - lambda x^T S x`), provably dominating greedy MMR/DPP (`Exp 13`).
- **`CAVE` (`arXiv:2508.02242`, Zhang et al., Aug 2025) & `CapCal` (`arXiv:2604.10150`, Lv et al., Apr 2026):** `CAVE` models user-specific Weibull exit probabilities in listwise value estimation; `CapCal` removes listwise positional bias via content-free baseline subtraction (`Exp 13`).
- **`Cold-Starts in Generative Recommendation: A Reproducibility Study` (`arXiv:2603.29845`, Zhang, de Rijke, Ren et al., Mar 2026):** Confirms PLM/SID generative cold-start relies on text/title semantics and fragile identifier alignment (reinforcing our Killed Ledger!).

---

## 3. Next-Wave Breakthrough Roadmap: `Exp 9..15` (Strictly Beyond Round 1)

```mermaid
flowchart LR
    R1["Round 1 Baseline (Exp 1..8: #863, #869, #871)"] --> E9["Exp 9: DualGCN 3-Hop PPR + DiffCold Norm"]
    R1 --> E14["Exp 14: Asymmetric Spectral Whitening + Maha Atyp"]
    E9 --> E10["Exp 10: MGU-500 Union Pool + DBSN / NeighborRetr"]
    E14 --> E10
    E14 --> E11["Exp 11: Empirical GP + AKRR-Lin + LAU/HAU Cal"]
    R1 --> E12["Exp 12: CoJEPA + StemFX + Audiobox + MERT-L0"]
    E12 --> E15["Exp 15: W=24 Full-Song Transitions + Skip-Fatigue + SLSRec"]
    E10 --> E13["Exp 13: DIRECTOR OT Slate + CCBQP Cap2 + CAVE"]
    E11 --> E13
    E15 --> E13
```

### Summary Ranking Table (`Exp 9..15`, Incremental Over Converged Round 1)

| Exp | Breakthrough | Residual Slice(s) Attacked | Est. Incremental Lift (`bench_p6` / `ug1k`, bps) | `$0 CU` Falsification Gate | Est. `V6E1` Cost |
|---:|---|---|---:|---|---:|
| **9** | **`DualGCN` Topology-Smoothed 3-Hop PPR + `DiffCold` Warm-Bank Anchor** | `worst-100` (`+354 bps` AUC, `+8 pp` H@500); strict 0-play-artist (`+45.5 bps` linear alone!); `uug` | **`+80..+180` / `+70..+160`** | `$0 CU` CPU 5-fold MLP probe (`5-fold cos >= 0.35`, `all1000 >= +60 bps`, `worst100 H@500 >= +7 pp`) | `~1.5 CU` |
| **10** | **`MGU-500` Multi-Geometry Union Pool + `NeighborRetr` + `DBSN`** | `4.0-4.6%` missed-by-Top-500 wall; `uug` hub squeeze (`+24 bps` locZCA, `+1.8 pp` RBF H@200) | **`+60..+140` / `+80..+180`** | `$0 CU` CPU Top-500 union oracle (`Hit@500 >= 97.2%` p6, `uug H@500 >= 96.5%`, `OOD DBSN >= 0 bps`) | `~1 CU` |
| **11** | **`Empirical GP` Prior + `AKRR-Lin` + LAU/HAU Per-User Temp** | `light_25_40` (`+180 bps` RBF AUC, `33x` `lam`); `-78.7 mbpp` `#714` `bpp`; `rho_b: -0.8 -> +0.8` | **`+55..+130` / `+45..+110`** (`-60..-110 mbpp`) | `$0 CU` CPU probe (`light AUC >= +100 bps`, `light NDCG >= +25 bps`, `bpp <= -55 mbpp`, `rho_b >= +0.8`) | `~0.5 CU` |
| **12** | **`CoJEPA` SSL + `StemFX`/`Audiobox` Craft + `MERT-L0` + Local ZCA** | `3x` instrumental ceiling (`+169 bps` elec AUC, `+118 bps` jazz AUC, `+33 bps` jazz locZCA) | **`+50..+120` / `+70..+160`** | `$0 CU` CPU/ROCm probe (`elec+jazz AUC >= +120 bps`, `jazz NDCG >= +40 bps`, `CoJEPA` 0-param overhead) | `~2-3 CU` |
| **13** | **`DIRECTOR` Parallel OT Slate + `CCBQP` Cap2 + `CAVE`/`CapCal`** | `40-50% -> 65-75%` Top-500 Oracle gap; `1,138` greedy `cap=2` evicted hits; position bias | **`+70..+170` / `+50..+130`** | `$0 CU` CPU `CCBQP` Frank-Wolfe vs greedy `cap=2` (`>= +25 bps` on fixed Top-500) + `CapCal` bias `< 5 bps` | `~1 CU` |
| **14** | **Asymmetric Spectral-Tapered Whitening + Mahalanobis Atypicality Gate** | `P0-1` `-170..-264 bps` global `ROC-AUC` drop; `uug` OOD norm squeeze (`89.3` vs `83.7`) | **`+25..+70` / `+35..+90`** (`+150..+230 bps` AUC!) | `$0 CU` CPU sweep on cached `#714` (`AUC >= +150 bps` with `<= 2 bps` NDCG loss; `atyp` lifts `uug` `>= +15 bps`) | `~0 CU` (pure math / Stage-2 feat!) |
| **15** | **`W=24` (`360s`) Hierarchical Transition + Skip-Fatigue + `MIDI-REPA`/`SLSRec`** | `41.6%` `#751` tracks `>240s`; `electronic` `+35.5 bps` arc; `0.597` length-skip leak; session drift | **`+40..+100` / `+50..+120`** | `$0 CU` probe on 5k `#751` full tracks + `library.db` skip suite (`Play-vs-Skip AUC >= 0.72`, `elec >= +30 bps`) | `~2 CU` |

---

### Experiment 9: `DualGCN` Topology-Smoothed 3-Hop PPR Distillation + `DiffCold` Warm-Bank Anchor (`arXiv:2610.19578`, `2606.12245`)

- **Residual Slices Attacked:** `acoustic-disconnect worst-100`, strict 0-play-artist inductive collapse (`2.7x`), and `ultra_underground` (`11.9x` higher 0-CF rate).
- **Exact Math:**
  1. **Topology-Smoothed 3-Hop PPR Teacher (Train-Only, Zero Eval Leakage):** Let $S_1 = D^{-1/2} \max(B_{\text{RDLAE}}, 0) D^{-1/2}$ be the normalized train-only 1-hop co-listen graph (top-80 sparse CSR), $P_{\text{PPR}} = 0.55 S_1 + 0.30 S_1^2 + 0.15 S_1^3$, and $S_{\text{aud}}$ be the symmetric normalized top-40 audio-only cosine kNN graph (built from whitened `MuLan+CLAP2-L+MERT-L0+AuT+Craft40d`). Construct the `DualGCN` smoothed teacher matrix:
     $$M_{\text{dual}} = 0.70\, P_{\text{PPR}} + 0.30\, S_{\text{aud}} + 0.25\, (P_{\text{PPR}} S_{\text{aud}})$$
     Factorize $0.5(M_{\text{dual}} + M_{\text{dual}}^T) \approx Z_{\text{dual}} Z_{\text{dual}}^T$ (`k = 256` spectral targets).
  2. **Magnitude-Agnostic Cosine Distillation + `DiffCold` Retrieval-Enhanced Warm-Bank Refinement (100% Audio-Inductive at Inference):** Train the `v_taste_ppr` student head $f_\theta(x)$ with cosine + `DualGCN` dynamic norm reconstruction $\hat{z}_{\text{cf}}(x) = \gamma(a(x))\cdot \operatorname{L2Norm}\!\left(f_\theta(x) + \lambda_{\text{anc}} \sum_{j \in \mathcal{N}_k^{\text{train}}(x)} \alpha_{xj} z_{\text{dual}, j}\right)$, where $\mathcal{N}_k^{\text{train}}(x)$ queries ONLY the frozen *training-bank* audio index (zero test-item CF IDs ever touched!), and $\gamma(a(x))$ calibrates physical scale from Mahalanobis atypicality `a(x)` (`Exp 14`) so novel `ultra_underground` tracks match the warm retrieval norm distribution!
- **Measured Proof (`Probe C`, linear Ridge alone):** Already verified **`3.16x` 5-fold unseen-artist cosine jump (`0.0949 -> 0.2993`), `R^2: -0.0059 -> +0.0615`, `all-1000` NDCG@20 `+45.5 bps`, AUC `+190 bps`, Hit@20 `+4.1 pp`, Hit@500 `+2.9 pp`, `worst-100` AUC `+354 bps`, Hit@500 `+8.0 pp`**!
- **Expected Incremental Gain (over Round 1 `#871`):** **`+80 to +180 bps` `bench_p6`**, **`+70 to +160 bps` `ug1k`**.
- **`$0 CU` Falsification Gate:** Replace Probe C's linear projector with our existing 2-layer `AttentiveStatsCFProjector` on `bench_p6` and `ug1k` (5-fold strictly artist-disjoint): **KILL** if 5-fold `mean_cos < 0.35`, OR `all-1000` 5-fold unseen-artist NDCG gains `< +60 bps` vs `1-hop` baseline, OR `worst-100` Hit@500 gains `< +7.0 pp`, OR any test-artist ID overlap check fails.
- **Exact Codebase Integration:**
  - `src/eigenrhythm/bench/external_lb_cf.py:930-985`: add `build_dualgcn_smoothed_ppr_targets(..., audio_emb, ppr_weights=(0.55, 0.30, 0.15), audio_prior_beta=0.30, cross_diff_gamma=0.25)` emitting `svd_target_dual_ppr` alongside `B^-`.
  - `src/eigenrhythm/model/cf_projector.py` (or `v2_inductive_eval.py`): add `WarmBankRetrievalRefiner` (frozen train-only kNN lookup in audio space, strictly asserting `train_artist_ids.isdisjoint(test_artist_ids)`).

---

### Experiment 10: `MGU-500` Multi-Geometry Union Pool + `NeighborRetr` Hub Balancing + `DBSN` (`arXiv:2508.02538`, `2503.10526`, `2605.11806`)

- **Residual Slices Attacked:** Remaining `4.0-4.6%` missed-by-Top-500 recall ceiling (`9.3%` on `light_25_40`, `35%` on `worst-100`, `5.3%` on `uug`), and `ultra_underground` hubness squeeze (`r_mu_s 0.357` vs `0.346`).
- **Exact Math:**
  1. **Multi-Geometry Union Candidate Generation (`MGU-500`):** Instead of sending a single linear-Ridge Top-500 to Stage-2 (`#869`), construct each user's Top-500 pool as the de-duplicated union of **4 complementary audio-inductive retrievers**:
     $$\mathcal{C}_{500}(u) = \operatorname{Top}_{250}\!\left(s_{\text{CatRidge}}\right) \;\cup\; \operatorname{Top}_{125}\!\left(s_{\text{RBF/AKRR}}\right) \;\cup\; \operatorname{Top}_{75}\!\left(s_{\text{DualGCN-PPR}}\right) \;\cup\; \operatorname{Top}_{50}\!\left(s_{\text{LocZCA-K8}}\right)$$
     Pass all 4 geometry z-scores + reciprocal ranks `[1/(r_g + 10)]` + indicator flags into Stage-2 `H2-SetRank` / `DIRECTOR` (`Exp 13`).
  2. **`NeighborRetr` Training-Time Hub-Centrality Balancing (`arXiv:2503.10526`, CVPR 2025):** Inside Stage-3 InfoNCE (`audio_hstu/losses.py`), compute in-batch item hub centrality $h_j = \frac{1}{B}\sum_{u} p_{\text{soft}}(j|u)$ (detached EMA) and apply inverse-hub positive/negative margin adjustment $\Delta_{uj} = \gamma_{\text{hub}} \log(h_j / \bar{h})$ so `ultra_underground` anti-hubs receive amplified positive alignment gradients while over-retrieved hubs are damped during training!
  3. **Domain-Matched Dual-Bank Sinkhorn Normalization (`DBSN`, `arXiv:2508.02538`, ACMMM 2025):** Fixes `#774`'s OOD failure (`-35.9 bps`): pair a **train-user query bank** $Q_{\text{tr}}$ (`1,024` train users) with a **target catalog bank** $T_{\text{cat}}$ (`2,048` unlabeled catalog tracks from the *serving* catalog!) and run 4 Sinkhorn-Knopp iterations on the `[Q_tr; q_u] x T_cat` affinity matrix so row & column marginals equalize with zero test-batch leakage and zero query-target distribution gap!
- **Measured Proof:** Probe A (`RBF` `+1.2..+1.8 pp` Hit@200/500 on `light_25_40`), Probe C (`DualGCN-PPR` `+8.0 pp` `worst-100` Hit@500), and `ug1k` (`Sub-Manifold Local ZCA` `+32.6 bps` all, `+24.1 bps` `uug`, `+33.3 bps` `jazz_ambient_exp`)!
- **Expected Incremental Gain:** **`+60 to +140 bps` `bench_p6`**, **`+80 to +180 bps` `ug1k`**.
- **`$0 CU` Falsification Gate:** Evaluate `MGU-500` union recall & `Oracle@500` on `bench_p6` and `ug1k`, plus cross-suite OOD `DBSN` (`bench_p6` train queries -> `ug1k` catalog target bank): **KILL** `MGU-500` if `Hit@500` fails to gain `>= +1.2 pp` on `bench_p6` (`>= 97.2%`) and `>= +1.0 pp` on `uug`; **KILL** `DBSN` if cross-suite OOD regresses `> 0 bps` (unlike `#774`'s `-35.9 bps`!).
- **Exact Codebase Integration:**
  - `src/eigenrhythm/taste_xfmr/stage1_contract.py`: add `select_mgu_union_candidates_fp32(...)` with deterministic tie-breaking and SHA256-locked contract fingerprint.
  - `src/eigenrhythm/audio_hstu/losses.py`: add `neighbor_retr_hub_margin` term inside `AudioHSTULoss`.
  - `src/eigenrhythm/model/unified_v3.py`: add `apply_dbsn_sinkhorn(scores_u, query_bank_scores, n_iters=4, temp=0.07)`.

---

### Experiment 11: `Empirical GP` Prior + `AKRR-Lin` Semi-Parametric User Model + LAU/HAU Calibrated Temperature (`arXiv:2602.12082`, `2605.11806`, `2605.17788`)

- **Residual Slices Attacked:** `light_25_40` (`-514 bps` AUC, `64.4%` zero-hit@20), cross-user `7.6x` calibration inversion, and `bits_per_play` excess (`-78.7 mbpp` already demonstrated!).
- **Exact Math:**
  1. **Popularity-Debiased `Empirical GP` Prior (`arXiv:2602.12082`, Meta Feb 2026):** Using our `564k` train users (each weighted inversely by mean item popularity `w_u = pop_bar_u^{-0.5}` to strictly prevent `P_eb`'s `-0.727` popularity bias!), solve closed-form EM for the empirical prior covariance $\Sigma_{\text{emp}} = \frac{1}{U}\sum_u \left(\hat{w}_u \hat{w}_u^T + \operatorname{Cov}(w_u | \mathcal{D}_u)\right)$ with eigenvalues shrunk to `cond <= 10.0`. Sparse `light_25_40` users then replace isotropic $\lambda I$ with $\lambda(L) \Sigma_{\text{emp}}^{-1}$ (the provably KL-closest GP prior to real listener taste!).
  2. **Semi-Parametric `AKRR-Lin` (`arXiv:2605.11806`, Bing & Wang May 2026):** Solve jointly for a low-penalty global linear component $\beta_u$ plus a separately regularized RBF RKHS residual $g_u \in \mathcal{H}_K$:
     $$\min_{\beta_u, \alpha_u} \sum_{i=1}^L w_i \left(y_i - x_i^T \beta_u - (K \alpha_u)_i\right)^2 + (\text{bg}(L) \cdot L)\,\beta_u^T G_{\text{all}} \beta_u + \lambda_{\text{lin}}(L)\,\beta_u^T \Sigma_{\text{emp}}^{-1} \beta_u + \lambda_K(L)\,\alpha_u^T K \alpha_u$$
     where $K_{ij} = \exp(\gamma(\langle x_i, x_j\rangle - 1))$. Because $L \le 256$, this is a single exact `(L+D) x (L+D)` or block-Schur `L x L` solve (`< 0.8 ms/user` on CPU!) with exact Cholesky predictive variance $\sigma^2(u, c)$!
  3. **Lifecycle Uncertainty-Stratified Scoring (`arXiv:2605.17788`, KDD 2026) + Per-User Temperature $\beta_u$:**
     $$s_{\text{cal}}(u, c) = \beta_u \cdot \left(\hat{\mu}(u, c) - \kappa(L)\, \hat{\sigma}(u, c)\right), \qquad \log \beta_u = w_\beta^T \left[\log(1+L),\, L^{-1/2},\, \text{coh}_u,\, \text{std}(s_u),\, q_{99.5}(s_u)\right] + b_\beta$$
     with $\kappa(L) > 0$ (risk-averse LCB deboosting for `light_25_40` LAUs) smoothly transitioning to $\kappa(L) \le 0$ (exploration-friendly for `heavy_201p` HAUs), fit strictly on `val_users`!
- **Measured Proof:** Val-tuned bucket `lam` jumped `33x` for `light_25_40` (`100` vs `3`), `RBF` lifted `light_25_40` AUC **`+180 bps`**, `BayesCal` flipped `rho_b: -0.80 -> +0.80`, and `beta_u` cut `#714` `bpp` by **`-78.7 mbpp` (`11.5824 -> 11.5036`)**!
- **Expected Incremental Gain:** **`+55 to +130 bps` `bench_p6`** (`+90..+160 bps` on `light_25_40`), **`+45 to +110 bps` `ug1k`**, **`-60 to -110 mbpp`**.
- **`$0 CU` Falsification Gate:** Pure CPU validation on `bench_p6` (`val=600 -> test=1,000`): **KILL** if `light_25_40` AUC gains `< +100 bps` OR `light_25_40` NDCG@20 gains `< +25 bps` OR `bpp` saves `< -55 mbpp` OR `Spearman(x^T Sigma_emp^-1 x, log1p(pop))` exceeds `|0.20|` (popularity-leakage guard!).
- **Exact Codebase Integration:**
  - `src/eigenrhythm/model/unified_v3.py:766-920`: add `fit_debiased_empirical_gp_prior(...)`, `solve_akrr_lin_block_schur(...)`, and `UserCalibratedTemperatureHead`.

---

### Experiment 12: `CoJEPA` Global-Local Music SSL + `StemFX`/`Audiobox` Craft + `MERT-L0` + Local ZCA (`arXiv:2608.30974`, `2607.15634`, `2502.11840`, `2508.09790`)

- **Residual Slices Attacked:** `3x` instrumental genre ceiling (`jazz_ambient_exp` `0.1033`, `electronic` `0.1148` on `ug1k`; `electronic` `0.0627` PA on `bench_p6`).
- **Exact Math:**
  1. **EMA-Free `CoJEPA` Auxiliary Objective (`arXiv:2608.30974`, Deezer Aug 2026) on `EncoderV3` Trunk (+0 Serving Params!):** During Stage-1/2 chunk training, mask `40%` of contiguous time-frequency frames $M$ inside a `15s` window; predict the unmasked trunk's detached-gradient-free latent tokens $h_t$ (`t in M`) via a lightweight 2-layer predictor $P_\phi(h_{\text{ctx}})$ while the existing multi-teacher/InfoNCE contrastive loss stabilizes the global CLS/pooled vector (eliminating EMA teacher overhead!). Proven specifically strongest on **tonal & harmonic structure**!
  2. **Dedicated `v_craft_mix` Aspect (`StemFX` `arXiv:2607.15634` + `Audiobox Aesthetics` + `dynamicity_12d`):** Replace low-SNR duplicated `v_production_era` (`clap2 + mix_mean`) with a dedicated **Mixing & Production Craft aspect** distilled from:
     - `Audiobox Aesthetics` (`PQ, PC, CE, CU` mean+std, `8-d` -> already measured **`+157 bps` all-1000 AUC & `+132 bps` `electronic` AUC**!),
     - `StemFX` (`arXiv:2607.15634`, mixing FX-chain encoder on separated stems) extracted on a 50k instrumental-enriched slice of `#751`,
     - `dynamicity_12d` + loudness-masked `dynamics_16` (`dynamics[:, 8] = 0`).
  3. **Early-Layer `MERT-L0` + `MERT-std` Tap Re-Weighting + `ChordFormer`/`BeatFM` Auxiliary Probes (`2502.11840`, `2508.09790`):** Re-anchor `v_timbre_inst` and `v_harmony_melody` to **early acoustic `MERT-L0` + `MERT-std`** (our forensics proved `L0 > L1 > L2` monotonically by `+271 bps` AUC!), optionally adding frozen `ChordFormer` (large-vocab harmony) and `BeatFM` (rhythmic/downbeat) targets for `jazz`/`electronic`.
  4. **Unsupervised Audio-Only Sub-Manifold Local ZCA (`K=8`):** Fit `K=8` spherical k-means clusters strictly on unlabeled catalog audio (`allow_only`) + local regularized ZCA (`eps=0.02, k=128`) per cluster, blended softly by candidate cluster posterior (`+33.3 bps` `jazz_ambient_exp` and `+32.6 bps` all-1000 ALREADY measured at `$0 CU`!).
- **Expected Incremental Gain:** **`+50 to +120 bps` `bench_p6`**, **`+70 to +160 bps` `ug1k`** (`+120..+240 bps` specifically on `jazz_ambient_exp` and `electronic`!).
- **`$0 CU` Falsification Gate:** Local ROCm `500`-step `CoJEPA` ablation on `EncoderV3` chunk trunk + `$0 CU` CPU verification of `craft_ab_dyn_40d + MERT-L0 + Local ZCA` on `ug1k` & `bench_p6`: **KILL** `CoJEPA` if 5-fold chord/key/instrumental retrieval probe gains `< +20 bps`; **KILL** `StemFX` if its orthogonal residual over `Audiobox + CLAP2-L` adds `< +15 bps` on `electronic + jazz`!
- **Exact Codebase Integration:**
  - `src/eigenrhythm/encoder_v3/{model.py,losses.py}`: add `CoJEPAMaskedPredictor` (`train`-only module, dropped at inference!) + `compute_cojepa_token_loss` (static 40% block mask, XLA-safe!).
  - `src/eigenrhythm/model/whitening.py`: add `SubManifoldLocalWhitener` (`K=8` spherical k-means + local P0-1 ZCA).

---

### Experiment 13: `DIRECTOR` Transport-Optimized Parallel Slate Reranker + `CCBQP` Artist-Cap Solver + `CAVE`/`CapCal` (`arXiv:2607.26418`, `2604.02554`, `2508.02242`, `2604.10150`)

- **Residual Slices Attacked:** Climbing from `40-50%` (Round-1 pointwise `H2-SetRank`) to **`65-75%+` of Top-500 Oracle** (`0.657-0.733` `bench_p6`, `0.712-0.876` `ug1k`), recovering the `1,138` hits (`629` sticky) evicted by greedy `cap=2`, and eliminating listwise positional bias!
- **Exact Math:**
  1. **`DIRECTOR` Parallel OT Slate Generator (`arXiv:2607.26418`, Jul 2026) over `MGU-500`:** Given `H2-SetRank`'s contextualized candidate embeddings $H_u \in \mathbb{R}^{500 \times d}$ (`#869`), generate `20` slot-specific dynamic queries $Q_u \in \mathbb{R}^{20 \times d}$ in parallel (conditioned on user length $L$, entropy $H_u$, and history summary) and compute the `20 x 500` affinity matrix $A_u = Q_u H_u^T / \sqrt{d}$. During training, apply 6-step **Sinkhorn OT** over $A_u$ to enforce soft 1-to-1 slot exclusivity + artist-cap marginal constraints (`sum_{i in artist a} P_{:, i} <= 2`), trained with **prefix-anchored `CAVE` listwise value (`arXiv:2508.02242`)**:
     $$V_{\text{CAVE}}(\pi) = \sum_{k=1}^{20} \left(\prod_{j=1}^{k-1} (1 - p_{\text{exit}}(u, \pi_j))\right) r(u, \pi_k)$$
     where $p_{\text{exit}}(u, \pi_j)$ combines a Weibull fatigue hazard (`light_25_40` steeper early exit!) with `SkipVetoHead` probability!
  2. **`CCBQP` Artist-Cap & Acoustic-Diversity Solver (`arXiv:2604.02554`, Apr 2026):** At inference (or as a `$0 CU` drop-in replacement for greedy `cap=2` on `#869`!), select Top-20 slate $x \in \{0, 1\}^{500}$ solving:
     $$\max_{x \in [0,1]^{500}}\; r_u^T x - \frac{\lambda_{\text{div}}}{2}\, x^T S_{\text{audio}} x \quad \text{s.t.}\quad \mathbf{1}^T x = 20,\quad \sum_{i \in \text{art}(a)} x_i \le 2\;\;\forall a$$
     solved in `< 0.5 ms/user` via 15 iterations of **Frank-Wolfe** (each linear minimization oracle is just greedy top-20 with `cap=2` on the gradient `r_u - lambda_div * S_audio @ x`, an exact vertex of the capped-simplex polytope!).
  3. **`CapCal` Position-Bias Audit & Debiasing (`arXiv:2604.10150`, Apr 2026):** Because `H2-SetRank` receives Top-500 sorted by Stage-1 rank, pass a zero-content dummy candidate batch once to measure intrinsic slot-order bias `b_pos[0..499]` and subtract it (or verify permutation equivariance `< 5 bps` under random candidate shuffling!).
- **Expected Incremental Gain (over Round-1 `#869`):** **`+70 to +170 bps` `bench_p6`**, **`+50 to +130 bps` `ug1k`** (`+30..+60 bps` from `CCBQP` + `CAVE` alone!).
- **`$0 CU` Falsification Gate:** Test `CCBQP` Frank-Wolfe (`15` iters) directly on cached `#714` Top-500 scores (`bench_p6` `n=1,000`): **KILL** `CCBQP` if it fails to beat greedy `cap=2` by `>= +20 bps` `cap2` NDCG or fails to reduce `cap=2` evicted sticky hits by `>= 20%`; **KILL** `DIRECTOR` if 20-slot OT reranker fails to beat pointwise `#869 H2-SetRank` by `>= +35 bps` on local ROCm `50k` users!
- **Exact Codebase Integration:**
  - `src/eigenrhythm/bench/fast_eval.py`: add `select_top_k_ccbqp_frank_wolfe(scores, audio_emb, arts, k=20, max_per_artist=2, lam_div=0.15, n_iters=15)`.
  - `src/eigenrhythm/model/phase8_wave2.py`: add `DIRECTORSlateHead` (20 slot queries + 6-step Sinkhorn + `CAVE` Weibull hazard loss) on top of `STRMStage2Ranker`.

---

### Experiment 14: Asymmetric Spectral-Tapered Whitening + Zero-Cost Mahalanobis Atypicality Gating (`arXiv:2609.23117`)

- **Residual Slices Attacked:** `P0-1`'s `-170 to -264 bps` global `ROC-AUC` drop on BOTH `#714` and `4T` (`outputs/p01_whitening_reeval/summary.md`), AND `ultra_underground`'s OOD norm squeeze (`atyp_maha_sq = 89.30` vs `indie 83.65`).
- **Exact Math:**
  1. **Asymmetric Spectral-Tapered Whitening:** Ahnouch & Elaachak (`arXiv:2609.23117`) prove `eig_j^{-0.5}` across all `k=384..512` dims inverts the spectral hierarchy into trailing noise modes (`PR = 381/384 = 99.2%` flat!). Replace constant `power = 0.50` in `PCAWhitener.fit` with a smooth monotonic taper across sorted eigenvalues $\lambda_1 \ge \dots \ge \lambda_K$:
     $$p(j) = p_{\text{tail}} + (p_{\text{head}} - p_{\text{tail}})\cdot \sigma\!\left(\frac{\log(\lambda_j / \lambda_{\text{cut}})}{\tau_p}\right), \qquad \text{inv\_scale}_j = (\lambda_j + \epsilon_{\text{ratio}} \bar{\lambda})^{-p(j)}$$
     with `p_head = 0.50` (fully de-coning top anisotropic PCs!), `p_tail = 0.25` (suppressing noise-eigenvector amplification in the bottom half of the spectrum!), preserving Top-20 sharpness while restoring global tail `ROC-AUC`!
  2. **Zero-Cost Mahalanobis Semantic Atypicality (`a(c) = ||z_pre_l2||_2^2`):** Stop discarding `||proj||_2^2` before L2 normalization inside `PCAWhitener.transform` (`src/eigenrhythm/model/whitening.py:98`)! Emit `log_atyp_audio(c)` and `log_atyp_cf(c)` (`+0 FLOPs`!) as explicit features for:
     - `DualGCN` dynamic norm reconstruction (`Exp 9`),
     - Stage-2 `H2-SetRank` / `DIRECTOR` (specifically `log_atyp_cf - log_atyp_audio` flags CF-extrapolation uncertainty on `ultra_underground` and 0-play artists without touching test-item IDs or popularity!).
- **Expected Incremental Gain:** **`+150 to +230 bps` global `ROC-AUC` recovery** + **`+25 to +70 bps` `bench_p6` / `+35 to +90 bps` `ug1k` (`uug`)** at **`0 CU` compute**!
- **`$0 CU` Falsification Gate:** Pure CPU sweep on existing `#714` & `4T` cached embeddings (`bench_p6` + `ug1k`, tuned strictly on `val_users`): **KILL** if global `cold_roc_auc` recovers `< +150 bps` OR `cold_ndcg@20` loses `> 2 bps`; **KILL** atypicality gating if `uug_ndcg@20` gains `< +15 bps` inside Stage-2.
- **Exact Codebase Integration:**
  - `src/eigenrhythm/model/whitening.py:42-100`: add `power_tail: float | None = None`, `taper_frac: float = 0.5` to `PCAWhitener.fit`, and `return_atypicality: bool = False` to `PCAWhitener.transform`.

---

### Experiment 15: `W=24` (`360s`) Hierarchical Section-Transition & Fatigue-Aware Encoder + `MIDI-REPA` / `SLSRec` (`arXiv:2610.20967`, `2604.04530`)

- **Residual Slices Attacked:** `41.59%` of `#751` full tracks still truncated past `W=16` (`240s`), `electronic` arrangement arc (`+35.5 bps` `omar_temp_delta`), `0.5974` length/dispersion skip risk, and session-vs-long-term taste non-stationarity (`worst-100` & `session_next`).
- **Exact Math:**
  1. **2-Level Hierarchical `AggNet-24` (`W=24` `15s` windows = `360s`, `96.31%` `#751` coverage):** Group `24` static windows into `8` macro-sections x `3` windows (`45s` per section). Local 1-layer attention compresses each `3`-window block -> `8` section tokens -> 2-layer global `SongStructureAggNet` (`O(8^2)` global attention, static XLA shape, `< +12%` step time over `W=6` when operating on cached chunk latents!). Explicitly emit:
     - Preview-invariant `z_core` (DINO-A matched to random `W=2` crops; duration AUC `<= 0.55`),
     - Directional section transitions `v_arc_delta = h_peak - h_intro` and `v_voc_emerge = sa_body - sa_intro` (directly targeting `electronic` drop/build-up and the `15.4%` post-intro vocal emergence!).
  2. **Fatigue / Skip-Risk Routing (Honest Fix to Our `0.597` Skip Finding):** Route `[log_dur, cross_chunk_dist, between_var_share, mix_db_jump_01]` strictly to `SkipVetoHead` / `CAVE` exit hazard (NEVER into unconditioned positive relevance scoring!).
  3. **Early-Layer `MIDI-REPA` (`arXiv:2610.20967`) + `SLSRec` Long/Short Disentanglement (`arXiv:2604.04530`):**
     - On a `25k` instrumental subset of `#751`, align `EncoderV3` trunk layer `L=3` with AMT piano-roll/chroma targets (`MIDI-REPA` linear projection loss, dropped at inference -> `+0%` serving FLOPs!).
     - In Stage-3 user modeling (`audio_hstu/model.py`), split user state into **long-term manifold profile** $u_{\text{long}}$ (full history `BiLevel-CatRidge`) vs **short-term session intent** $u_{\text{short}}$ (last `8` tracks recency-weighted) trained with `SLSRec` self-supervised contrastive disentanglement (`L_disent = -log sim(u_long_1, u_long_2) + margin * |cos(u_long, u_short)|`), gating `u_short` by inter-session time gap `dt`!
- **Expected Incremental Gain:** **`+40 to +100 bps` `bench_p6`**, **`+50 to +120 bps` `ug1k`**, **`+300..+500 bps` on `Play-vs-Skip AUC`** (`>= 0.72`) and `session/next-cross-artist`!
- **`$0 CU` Falsification Gate:** Offline probe on `5k` zero-leakage `#751` full tracks + `library.db` `556`-track explicit skip benchmark + `session/next-cross-artist`: **KILL** if `W=24` fails to beat `W=16` by `>= +20 bps` on full tracks > `240s`, OR `Play-vs-Skip AUC < 0.72`, OR `z_core` preview-vs-full AUC exceeds `0.58`.
- **Exact Codebase Integration:**
  - `src/eigenrhythm/encoder_v3/{config.py,model.py}`: add `max_windows: 24`, `HierarchicalSectionAggNet` (`8 x 3`), `v_arc_delta` readout, and `skip_risk_scalars` side output.
  - `src/eigenrhythm/audio_hstu/{model.py,losses.py}`: add `SLSRecLongShortDisentangler` conditioned on timestamp deltas `dt_sec`.

---

## 4. Updated Killed-Paths Ledger (Round 2 Additions `#19..#27` Beyond Round 1 `#1..#18`)

Every path below looks attractive in recent papers or intuition, yet was **directly falsified by our CPU forensics or proven incompatible with our 100% audio-inductive cold-start contract**. Do NOT spend TPU CU or engineering cycles on them:

| # | Killed / Falsified Approach (Round 2) | Exact Falsifying Evidence (Primary Data / Papers) | Source |
|---:|---|---|---|
| **19** | **Concatenating all modalities into one high-dim joint Ridge (`768-d super-PA`)** | Collapsed **`+477 mbpp` worse `bpp`** (`12.400 -> 12.877`), **`-1,042 bps` AUC** (`0.7704 -> 0.6662`), and **`-131 bps` `cap2` NDCG** (`0.0486 -> 0.0355`) as low-SNR nuisance dims drowned `MuLan+CLAP2-L`. Always late-fuse per-aspect Ridge solves! | `forensics_bayes_duration.json` (Step 4) |
| **20** | **Hard PCA subspace truncation (`top_k_pcs = 64..384`) for sparse `light_25_40` users** | Monotonic **`4.7x` collapse**: `k=64: 0.01435`, `128: 0.01758`, `256: 0.02525`, `384: 0.03323` vs full `512: 0.06690`! Tail whitened PCs carry fine subgenre identity; regularize via `lam(L)` / `Empirical GP`, never truncation. | `forensics_p6.json` (`light_subspace_pc_sweep`) |
| **21** | **Unconstrained per-user `GCV / LOO-CV` $\lambda_u$ selection on positive-only (`y=1`) Ridge** | Collapsed to `lam = 1.0..1.3` across all buckets (trivial zero-residual loophole when all targets `y=1`), losing **`-33.1 bps` `light_25_40` NDCG** (`0.0669 -> 0.0636`). Use disjoint-val `lam(L)` or `Empirical GP` EM! | `forensics_p6.json` (`ridge_gcv_loo_per_user`) |
| **22** | **Hard-partition `Mixture-of-Ridges` (`K=3` K-Means -> separate Ridge per user cluster)** | Lost **`-24.4 bps` all-1000 NDCG** (`0.0928 -> 0.0903`) and **`-18..-30 bps` `worst-100` NDCG**, with `0 pp` Hit@200/500 lift (despite `+67..+98 bps` AUC) because splitting sparse histories to `L_k=8..12` explodes variance. Use non-partitioning `AKRR-Lin` (`RBF`) + `DualGCN` PPR + Stage-2 history cross-attn! | `forensics_mechanisms.json` (Probe B) |
| **23** | **Individual `HTDemucs` separated-stem `OMAR` embeddings (`stem_drums/bass/other/vocals`) to fix `electronic`/`jazz`** | Weak solo (`AUC 0.525..0.587`, `NDCG 0.005..0.009`); blending hurt `jazz`/`electronic` NDCG vs baseline PA. Separated-stem `OMAR` loses inter-stem phase/harmonic balance. Use `Audiobox` + `StemFX` (`2607.15634`) + `MERT-L0` + `CoJEPA` (`2608.30974`)! | `forensics_p6.json` (`p6_genre_fine_features`) |
| **24** | **Raw un-anchored 1-hop `EASE^R` spectral SVD distillation onto unseen artists** | Failed 5-fold artist-disjoint audio regression (`R^2 = -0.0059`, `mean_cos = 0.0949`), confirming `DualGCN`'s Topological Divide (`arXiv:2610.19578`). Always topology-smooth 3-hop PPR with audio kNN prior first (`R^2 +0.0615`, `cos 0.2993`, `+190 bps` AUC)! | `forensics_mechanisms.json` (Probe C) |
| **25** | **Unconditioned track duration / structural dispersion as a positive relevance feature** | On `library.db` (`605` sticky vs `138` skip-only), raw `duration_s` (`AUC 0.4026` = **`0.5974` skip AUC**) and `between_chunk_var_share` (`0.4483` = **`0.5517` skip AUC**) predict **SKIPS**, not likes! Route volatility to `SkipVetoHead` / `CAVE` exit risk. | `forensics_bayes_duration.json` (`library_sticky_vs_skip`) |
| **26** | **PLM/LLM/SID cold-start recommenders (`ColdRAG` `2505.20773`, `BAGEL` `2604.17906`, `PromptPRF` `2503.14887`, `OGR`/`OneTrans-GSR`) & generative music synthesizers as serving encoders (`ACE-Step` `2506.00045`, `DiffRhythm` `2503.01183`, `HeartMuLa` `2601.10547`, `Music-JEPA` `2607.22000`, `SAGE` `2609.32755`)** | `arXiv:2603.29845` (Mar '26) proves PLM/SID generative cold-start depends on text/title metadata and collapses without warm IDs; `Music-JEPA` requires piano-roll actions (piano-only); generative audio codecs/DiTs pay `10-50x` inference latency for waveform reconstruction rather than discriminative retrieval. Borrow *training signals* (`CoJEPA`, `MIDI-REPA`), NEVER heavy generative serving backbones! | Primary arXiv abstracts (`2603.29845`, `2607.22000`, `2601.10547`, `2506.00045`) |
| **27** | **Trying to break `11.8128 bpp` strictly inside 30s `0%-CF` pure audio via user-side kernel math alone** | Val-optimal 7-view 30s pure-audio (`4T + Whisp + Craft40d + MERT-L0/std + RBF + beta_u`) caps at **`12.3055 bpp`** (`65.12%` of `11.8128`, still `+493 mbpp` above `L_inf`), while 100% audio-inductive `#714 + beta_u` already hits **`11.5036 bpp`**. Breaking `11.8128` requires inductive cultural distillation (`DualGCN` PPR) + new orthogonal audio modalities (`AuT`, `CoJEPA`, `StemFX`, `W=24` full-song)! | `forensics_mechanisms.json` (Probe D) |

---

## 5. Cumulative Path to `75-85%` Bayes Optimal (Overlap-Discounted Waterfall)

| Wave / Milestone | `bench_p6 cap2` (Target `0.210-0.255`) | `ug1k cold@20` (Target `0.300-0.350`) | `ug1k uug@20` (Target `0.165-0.200`) | `bench_p6` Inductive `bpp` | Primary Mechanism |
|---|---:|---:|---:|---:|---|
| **Current V2 Reference (`#714`, post-`P0-1`)** | `0.1286` | `0.1971` | `0.1007` | `11.582` (`11.504` w/ `beta_u`) | `#622b` + Whisper + 40k 1-hop ind-CF |
| **+ Round 1 V4 Stack (`Exp 1..8`, `#863/#869/#871`)** | `~0.190-0.220` | `~0.275-0.310` | `~0.150-0.172` | `~11.30-11.42` | `V4-NoSquash/BiLevel-CatRidge`, `H2-SetRank-Cap2`, `Signed-CF/SEMCo`, `AuT/MAMEX`, `W=16` |
| **+ V5 Geometry & Graph (`Exp 9` + `Exp 10` + `Exp 14`)** | `~0.205-0.238` | `~0.292-0.332` | `~0.162-0.188` | `~11.20-11.32` | **`DualGCN` 3-hop PPR + `DiffCold` anchor + `MGU-500` union + `NeighborRetr`/`DBSN` + Tapered Whitening (`+150..230` AUC)** |
| **+ V5 Bayesian & Instrumental (`Exp 11` + `Exp 12`)** | `~0.215-0.248` | `~0.302-0.345` | `~0.168-0.196` | `~11.12-11.24` | **`Empirical GP` + `AKRR-Lin` + LAU/HAU `beta_u` + `CoJEPA` + `StemFX`/`Audiobox` + `MERT-L0` + Local ZCA** |
| **+ V5 Full-Song & OT Slate (`Exp 13` + `Exp 15`)** | **`~0.225-0.260`** | **`~0.310-0.355`** | **`~0.172-0.205`** | **`~11.05-11.18`** | **`DIRECTOR` parallel OT slate + `CCBQP` Frank-Wolfe + `CAVE` + `W=24` (`360s`) transitions & skip-fatigue** |

- **Compute Discipline:** Every single experiment in `Exp 9..15` carries a **`$0 CU` local CPU / ROCm falsification gate** before touching `V6E1`; total promoted `V6E1` spend across all 7 experiments is **`~8-9.5 CU`** (and `Exp 14` + `Exp 11` + `Exp 13 CCBQP` + `Exp 10 MGU-500` deliver **`+100..+200 bps` at `<= 1 CU`**!).
- **Irreducible Ceiling Reality Check:** Even at `100%` of Bayes optimal, `warm_cf_3hop_ppr` (`Hit@500 = 96.6%`) and `FMDA §1` (`24.3%` of sticky / `34.9%` of all LB test tracks missed by all warm+audio Top-500 combined) cap absolute `bench_p6 cap2` near `~0.28-0.31`; reaching **`0.225-0.260` (`bench_p6`) / `0.310-0.355` (`ug1k`)** corresponds directly to **`75-85%` of the true inductive Bayes optimum**!

---

## 6. Primary-Source Verification Ledger (All 26 New Papers Checked on `arxiv.org/abs/<id>`, 2026-12-25)

1. `arXiv:2608.30974` (2026-08-31): Meseguer-Brocal, Kong, Hennequin -- *CoJEPA: Combining Contrastive Learning and JEPA for Global-Local Music Representations*.
2. `arXiv:2507.02915` (2025-06-25): Tuncay, Labbe, Benetos, Pellegrini -- *Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning*.
3. `arXiv:2607.22000` (2026-07-24): Wang, Fang, LeCun -- *Music-JEPA: Learning a World Model of Sound from Action*.
4. `arXiv:2607.15634` (2026-07-17): Cheng, Wu, Chen, Yeh, Chen, Yang -- *StemFX: Learning Mixing Style Representations via Autoregressive FX Chain Prediction on Source-Separated Stems*.
5. `arXiv:2508.09790` (2025-08-13): Ru, Wang, Zhao, Wu et al. -- *BeatFM: Improving Beat Tracking with Pre-trained Music Foundation Model*.
6. `arXiv:2502.11840` (2025-02-17): Akram, Dettori, Colla, Buttazzo -- *ChordFormer: A Conformer-Based Architecture for Large-Vocabulary Audio Chord Recognition*.
7. `arXiv:2609.32755` (2026-09-26): Brigante, Cerovaz, Marincione, Strano et al. -- *SAGE: Semantic Audio Generative Encoder*.
8. `arXiv:2508.01178` (2025-08-02): Jiang, Wang, Guo, Liu et al. -- *Advancing the Foundation Model for Music Understanding* (`MuFun`).
9. `arXiv:2610.20967` (2026-10-14): Yu, Tsai, Yang -- *MIDI-REPA: Improving Text-to-Music Generation with Symbolic Representation Alignment*.
10. `arXiv:2606.07387` (2026-06-05): Cheng, Huang, Tan -- *Making the Most of Limited Data: Score-Aware Training for Text-to-Music Generation*.
11. `arXiv:2507.10464` (2025-07-14): Yadav, Theodoridis, Tan -- *AudioMAE++: Learning Better Masked Audio Representations with SwiGLU FFNs*.
12. `arXiv:2506.00045` (2025-05-28): Gong, Zhao, Wang, Xu, Guo -- *ACE-Step: A Step Towards Music Generation Foundation Model*.
13. `arXiv:2503.01183` (2025-03-03) & `arXiv:2507.12890` (2025-07-17): Ning/Chen et al. -- *DiffRhythm* & *DiffRhythm+*.
14. `arXiv:2601.10547` (2026-01-15): Yang, Xie, Yin, Wang et al. -- *HeartMuLa: A Family of Open Sourced Music Foundation Models*.
15. `arXiv:2609.04516` (2026-09-03): Ye, Zheng, Zang -- *Pitch-class Steering for Diffusion-based Music Generation via Latent-space Probes*.
16. `arXiv:2610.19578` (2026-10-14): Qiu -- *Bridging the Topological Divide: Dual-Branch Graph Distillation with Semantic Priors for Robust Cold-Start Recommendation* (`DualGCN`).
17. `arXiv:2606.12245` (2026-06-10): Zhang, Qin, Zhang, Yu, Lin -- *DiffCold: A Diffusion-based Generative Model for Cold-Start Item Recommendation*.
18. `arXiv:2609.23117` (2026-09-19): Ahnouch, Elaachak -- *Whitening Inverts the Hierarchy: What the Norm of a Whitened Embedding Measures*.
19. `arXiv:2508.02538` (2025-08-04): Pan, Wang, Wu, Zhang, Bu -- *Hubness Reduction with Dual Bank Sinkhorn Normalization for Cross-Modal Retrieval* (`DBSN`, ACMMM 2025).
20. `arXiv:2503.10526` (2025-03-13): Lin, Wang, Qian, Mu, Chan, Bai -- *NeighborRetr: Balancing Hub Centrality in Cross-Modal Retrieval* (CVPR 2025).
21. `arXiv:2511.08972` (2025-11-12): Nguyen, Ta, Duc, Nguyen et al. -- *Selective Sinkhorn Routing for Improved Sparse Mixture of Experts* (`SSR`).
22. `arXiv:2605.11806` (2026-05-12): Bing, Wang -- *Adaptive Kernel Ridge Regression with Linear Structure: Sharp Oracle Inequalities and Minimax Optimality* (`AKRR-Lin`).
23. `arXiv:2602.12082` (2026-02-12): Lin, Ament, Tiao, Eriksson, Balandat, Bakshy -- *Empirical Gaussian Processes*.
24. `arXiv:2605.17788` (2026-05-18): Zou, Li, Sun, Guo, Wang -- *Uncertainty-Calibrated Recommendations for Low-Active Users* (KDD 2026).
25. `arXiv:2604.04530` (2026-04-06): Zhou, Shen, Ji, Feng et al. -- *SLSREC: Self-Supervised Contrastive Learning for Adaptive Fusion of Long- and Short-Term User Interests*.
26. `arXiv:2607.26418` (2026-07-29): Pu, Zhang, Feng, Li, Lian -- *DIRECTOR: Dynamic Index-based Recommendation with Transport-Optimized Retrieval*; `arXiv:2604.02554` (2026-04-02): Lu, Sidiropoulos -- *Principled and Scalable Diversity-Aware Retrieval via Cardinality-Constrained Binary Quadratic Programming* (`CCBQP`); `arXiv:2508.02242` (2025-08-04): Zhang et al. -- *From Generation to Consumption: Personalized List Value Estimation for Re-ranking* (`CAVE`); `arXiv:2604.10150` (2026-04-11): Lv et al. -- *Learning from Emptiness: De-biasing Listwise Rerankers with Content-Agnostic Probability Calibration* (`CapCal`); `arXiv:2603.29845` (2026-03-31): Zhang, Zhao, Ma, Xin, de Rijke, Ren -- *Cold-Starts in Generative Recommendation: A Reproducibility Study*; `arXiv:2604.17906` (2026-04-20): Kim et al. -- *BAGEL*; `arXiv:2505.20773` (2025-05-26): Yang et al. -- *ColdRAG*. *(Rejected search-snippet mismatch: `arXiv:2608.01633` is `GraphIR`, not an OT cold-start paper.)*
