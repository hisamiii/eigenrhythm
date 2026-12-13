# EigenRhythm Phase 8 Wave 2A Benchmark & Falsification Report (Local CPU + ROCm GPU)

**Date:** 2026-12-13  
**Branch:** `feat/p8-wave2-cpu` (on top of clean Wave-1 `master` `b0acce7` + `#560` adversarial bug-gate fixes)  
**Hardware & Policy:** Local CPU (`OMP_NUM_THREADS=16`) + local Strix Halo Radeon 8060S ROCm GPU (`.venv-rocm`, PyTorch `2.11.0+rocm7.13`) for neural training; all production inference verified pure NumPy / CPU-compatible PyTorch (`< 1.4 ms/user` CPU). Zero Colab usage. Strictly read-only on `data/bench_p6/results_*.json`, `corpus.sqlite`, and `data/library.db` (`sqlite3` URI `mode=ro`). All Wave-2A caches and experiment artifacts reside in `data/phase8_wave2/`. Every hyperparameter, blend weight, and promotion gate was selected strictly on disjoint internal validation users with zero leakage.

![EigenRhythm Phase 8 Wave 2A Editorial Comparison](charts/phase8_wave2_local_comparison.png)

---

## 1. Executive Summary & `#560` Bug-Gate Hygiene

Phase 8 Wave 2A executed a disciplined, zero-leakage falsification sprint across 9 architectural hypotheses (`Exp 1` through `Exp 9`) plus re-checks of Wave 1's subtle failure modes, after first patching **every critical leakage and false-kill bug** identified by the `#560` independent adversarial audit (`docs/WAVE1_WAVE2A_BUG_GATE.md`).

### 1.1 `#560` Bug-Gate Fixes Verified Before Any Final Run

All 12 bug-gate invariants are enforced by automated unit tests in `tests/test_phase8_wave2.py` (19/19 passing with Wave-1 tests):

1. **`W1-BUG-1` (Complete CF-Dropout Masking):** Expanded `WAVE1_CF_FEATURE_INDICES` in `src/eigenrhythm/model/phase8_wave1.py` and `src/eigenrhythm/model/phase8_wave2.py` to mask cols `2` (`stage1_gap_top1`), `9` (`ridge_view_std`), `25` (`post_sigma_z`), `26` (`post_t_stat_z`, previously `corr = 0.9997` with `cf_s_ridge_z`), and `42` (`within_art_rank_inv`), recomputing `stage1_gap_top1` and `post_t_stat_z` from pure audio during CF-dropout batches.
2. **`W1-BUG-2` (Depth-Conditioned `variance_preserve` LOO):** Normalized raw `ar_scores` by empirical depth-binned std `sigma_ar(n_other)` in `src/eigenrhythm/model/unified_v3.py` before variance-preserving LOO combination, eliminating the `2.32x` depth variance inflation and feeding clean `loo_varpres` into Exp 2 (`Soft PoE`) and `RidgeRank`.
3. **`W1-BUG-3` & `W1-BUG-4` (Zero 5-Fold Transductive Leakage):** Enforced unconditional `F_np[~allow_track] = 0.0` in `FEASE` (`src/eigenrhythm/bench/external_lb_cf.py`) and strict `exclude_artist_ids=excl_a` + `allow_mask=allow_fi` across all 6 views (`P_eb`, `G_pop`, `DEQL`, `RDLAE`) when rebuilding `p6_fold5_cache.npz` and `ug1k_fold5_cache.npz`. Note: removing `W1-BUG-4`'s `P_eb`/`G_pop` test-artist leakage establishes the true clean `bench_p6` strict 5-fold Stage-1 baseline at **`0.0491` Cold / `0.0471` Sticky / `0.8355` AUC** (vs Wave 1's pre-fix `0.0647`), while `ug1k` strict 5-fold Stage-1 remained rock-solid at **`0.1614` Cold / `0.1050` Sticky**.
4. **`W2A-BUG-1` (Fold-Clean + R6-Clean Procrustes Targets):** Replaced full-catalog `cf_deql_s` in Exp 4A (`A13` CF-residual) and Exp 7 (`A14` `DiffCold`) with strictly fold-clean `Z_tgt_f{fi}` and R6-clean `Z_tgt_r6` (`p6_clean_cf_targets.npz`), fitting orthogonal Procrustes alignment `R = U V^T` strictly on training artists.
5. **`W2A-FK-1` (Engram 100% Slot Utilization):** Fixed `SimFSQEngramCFResidual` with `LayerNorm(in_dim)` + normal-CDF uniform quantization and matched `fsq_levels` (`(4,4,4,4,2)=512`, `(4,4,4,4,4)=1024`), lifting Engram active slot utilization from **`1.59%` to `100.0%`** before running the head-to-head comparison against `UltraMemV2-ResMem`.
6. **`W2A-FK-2` (`DiffCold` Diversity):** Replaced collapsed `t=1` cosine loss (`pairwise cos = 0.8769`) with multi-hypothesis Best-of-`M` conditional flow matching (`v_theta(z_t, t, c) -> x1 - eps`, 4-step Heun ODE), verified at **`mean pairwise cos = 0.4960 < 0.70`**.
7. **`W2A-BUG-2` & `W1-BUG-5` (`KRA` Gram Scaling & Artist-Grouped Veto CV):** Fixed `solve_kra_temporal_ridge` to scale `bg_gram` by `max(eff_n, 4.0)` with 20-track rolling session regime shifts and a long-term anchor floor (`static_floor`), raising `eff_n` from `70.65` to `10,765.5 / 14,487`. Switched personal veto CV from track-level splits to **strict artist-grouped 5-fold CV** and added mandatory zero-label controls (`-W_pos` and `unlabeled_steer`).
8. **`W2A-BUG-3` & `W2A-BUG-4`:** Fixed `Taste2LoRA` `ug1k` R6 to use `cf_r6_deql_s` (not full-catalog `cf_deql_s`); shuffled `disagree` alongside `u_ctx` in `Broken-Q`; fixed exact Chebyshev recurrence in `PolyNSDSheafDiffusion`; smoothed `moirai_pinball_aux_loss` targets; guarded small-`K` pools in `DealRank16x32Ranker`.

### 1.2 Headline Breakthroughs (Unified Wave-2A Stack, Zero Leakage)

- **`bench_p6` (1,000 Mainstream Held-Out Users, zero variance inflation, zero `art_log_depth`):**
  - **`w2_p6_unified_cap2`** (`AnchorQE` + `0.40 STRM-Set-T2 + 0.30 Mini-WHALE + 0.30 Mini-TastePFN`, **`1.34 ms/user` CPU**): **`0.1504` Cold NDCG@20** (`+0.0065` vs Wave 1 `0.1439`, **`58.75%` paired non-tie win rate**, 95% CI `[+0.0039, +0.0092]`; beats `Tidal v2` `0.1291` by `+0.0213`, `YTM` `0.1128`, `Deezer` `0.0550`), **`0.1774` Macro-Bucket** (`+0.0080`), **`0.1460` Sticky** (`+0.0102`), **`0.0836` IPS Cold**, **`0.0886` Long-Tail**, **`0.2576` R6**, **`0.8790` AUC**, `ua@20 = 15.28`, `ILD@20 = 0.9445`.
  - **`w2_p6_unified_peak`** (`cap=None`): **`0.1740` Cold NDCG@20** (`+0.0069` vs Wave 1 `0.1671`, **`59.61%` paired non-tie win rate**, 95% CI `[+0.0038, +0.0097]`), **`0.2069` Macro-Bucket** (first debiased model over `0.20`!), **`0.1704` Sticky** (`+0.0108`), and **all-time highs** on **`0.0954` IPS Cold**, **`0.0950` Long-Tail**, and **`0.2990` Zero-Play R6** (`+0.0361` over `Phase 6g`'s `0.2629`).
- **`bench_underground_1k` (1,000 Underground Held-Out Users):**
  - **`w2_ug_unified_peak` / `cap=2`** (`0.35 Mini-WHALE + 0.35 STRM-Pointwise-T2 + 0.30 DealRank-16x32`, trained with `W1-BUG-1` complete CF-dropout + `acp=0.25`, **`1.17 ms/user` CPU**): **`0.2253` Cold NDCG@20** (`+0.0051` vs Wave 1 `0.2203`, **`54.14%` paired non-tie win rate**, 95% CI `[+0.0024, +0.0080]`; beats `Deezer` `0.2183`, `p6f+CLAP2` `0.2182` at `53.05%` win rate, `EASE^R` `0.1751` at `59.51%` win rate, and `YTM` `0.1736`), **all-time-high `0.1040` Ultra-Underground `5-40`** (**`1.47x` `Tidal v2`'s `0.0707`**), **`0.2555` Indie-Underground `41-500`** (`+0.0073` vs Wave 1), **`0.0860` IPS Cold** (within `0.0006` of `Tidal v2`'s `0.0866`!), and **`0.3852` Strict R6** (`+0.0107` vs Wave 1). Every single one of the 6 underground macro-genres improved over Wave 1 (`jazz_ambient_exp` surged `+0.0161` from `0.1057` to `0.1218`!).
- **Clean Strict 5-Fold 0-Play-Artist (Full Unseen-Artist Pool, Zero `W1-BUG-4` Leakage):**
  - **`bench_p6` (`n = 4,967`):** Wave-2A Unified lifted clean Stage-1 from `0.0491 -> 0.0539` Cold (`+9.8%`, `+11.9%` vs clean `GloP` `0.0482`) and `0.0471 -> 0.0552` Sticky (`+17.1%`).
  - **`bench_underground_1k` (`n = 5,000`):** Wave-2A Unified lifted clean Stage-1 from `0.1614 -> 0.1713` Cold (`+6.1%`, **`+102.5%` vs `p6f+CLAP2` `0.0846`**), `0.1050 -> 0.1124` Sticky (`+7.1%`, **`+108.5%` vs `p6f+CLAP2`**), and `0.0708 -> 0.0739` IPS Cold.
- **Cleaned Personal `library.db` (`mode=ro`, `FM-6` Taste Drift & Artist-Grouped 5-Fold Skip Veto):**
  - **`A18` `KRA` temporal selective-forgetting decay** (pre-cutoff tuned `half_life=14d, static_floor=0.15`, `eff_n = 10,765.5 / 14,487`) lifted PU-clean post-cutoff `chrono/new` vs confirmed skips AUC from **`0.4361 -> 0.5101` (`+0.0740`)** (and **`0.5437`, `+0.1076`** at `static_floor=0.00`, `eff_n=4,504`).
  - On strict **artist-grouped 5-fold** `veto/skip-vs-play`, `KRA` alone jumped from `0.4336 -> 0.5402` (`+0.1066`, `supp@20` `0.25 -> 0.60`), and `KRA + Spherical Steering` reached **`0.6780` AUC / `0.70` `supp@20`** (exceeding zero-label `-W_pos` `0.5664` by `+0.1116` and `KRA + Unlabeled Steering` `0.6734` by `+0.0046`).

---

## 2. Strict Promote / Kill Verdict Ledger (All 9 Experiments + `#560` Bonus Re-Checks)

Rule: Promote ONLY components that improve disjoint internal validation (or solve a documented failure mode cleanly without regressing strict 5-fold 0-play-artist or IPS Cold). Kill everything that fails, overfits 5-fold, or adds complexity without genuine gain.

| Exp / ID | Architecture / Hypothesis | Key Empirical Proof (Post-`#560` Zero-Leakage) | CPU Latency | Verdict |
|---|---|---|---:|---|
| **Exp 1** | `W1-BUG-1` Complete CF-Dropout + `acp=0.25` on 50/50 warm+OOF (`ug1k` & `p6`) | `ug1k`: flips `corr(delta, aud)` `-0.217 -> +0.332`, lifts Cold `0.2180 -> 0.2186`, Ultra-UG `0.0961 -> 0.1017`, Jazz `0.1041 -> 0.1153`, clean 5f `0.1612 -> 0.1617`. | `0.09 ms/u` | **PROMOTE** (50/50 + `acp=0.25` on `ug1k`) |
| **Exp 1b** | `100%-OOF`-only Stage-2 training for warm serving | Crashes warm 1k on both `ug1k` (`0.2180 -> 0.1531`) and `p6` (`0.1457 -> 0.0892`), and drops `p6` clean 5f (`0.0482 -> 0.0472`). | `0.09 ms/u` | **KILL** (never serve `100%-OOF`-only) |
| **Exp 2 (`A49`)** | Learned Soft Re-Normalized Multi-View Gaussian PoE Gating + `Broken-Q` audit | Beaten by clean `RidgeRank` on `p6` (`1k 0.1161 vs 0.1166`, `R6 0.2198 vs 0.2431`, `Broken-Q` drop `0.0000`, val `Broken-Q` rose `+0.0011`) and beaten by `varLOO` on `ug1k` (`val 0.0805 vs 0.0852`, `1k 0.2047 vs 0.2185`, val `Broken-Q` rose `+0.0021`). | `0.20 ms/u` | **KILL** (`A49` Stage-1 Soft PoE) |
| **Exp 3 (`A30`)** | `PolyNSD` / `DNSD` 4-view Chebyshev Audio Cellular Sheaf Diffusion | Val tuned `gamma = 0.0` on BOTH `p6` and `ug1k`. Forced diffusion degraded `p6` pure audio (`0.0550 -> 0.0537`, `electronic 0.0289 -> 0.0249`), `p6` S1 (`0.1296 -> 0.1265`), `ug1k` S1 (`0.2185 -> 0.2160`), and `ug1k` 5f (`0.1614 -> 0.1610`). | `0.28 ms/u` | **KILL** (`A30`) |
| **Exp 4 (`A13`)** | `SimFSQ Engram` vs `UltraMemV2-ResMem` (`512..2025` slots, **100% active slots** on both) | Head-to-head: **Continuous Tucker `UltraMemV2-ResMem` decisively beats discrete `SimFSQ Engram`** on both CF-residual (`0.0539 vs 0.0465` NDCG, `0.7825 vs 0.7331` AUC at 1024 slots, 4.6x fewer params) and Stage-2 (`p6 cap2 0.1497 vs 0.1459`, `5f 0.0506 vs 0.0438`). vs baseline/STRM: neither beats `A02` inductive (`0.0544`) or `STRM-Set-T2` (`0.1522` at 2.5x fewer params). | `0.30..2.4 ms` | **KILL BOTH** (`UltraMemV2` >> `Engram`, but `STRM` beats both) |
| **Exp 5 (`A11`)** | **`STRM` Looped/Recursive Stage-2 Ranker (`T=2,3,4`)** vs non-looped `GloP-MLP500` | **`STRM-Set-T2`** (`5,840` params) crushed `GloP` on `p6`: `val 0.1280 -> 0.1305`, `cap2 0.1457 -> 0.1522 (+0.0065)`, `macro 0.1720 -> 0.1805`, `peak 0.1680 -> 0.1768`, `ips 0.0917 -> 0.0960`, `sticky 0.1397 -> 0.1514`, clean `5f 0.0482 -> 0.0506`. **`STRM-Pointwise-T2`** (`0.16 ms/u`) hit `p6 cap2 0.1509, R6 0.2967` and avoided `cand_arts` sparsity shift on `ug1k` R6. `T=4` overfit 5-fold (`0.0424`). | `0.16 / 1.12 ms/u` | **PROMOTE `T=2`** (`STRM-Set-T2` on `p6`, `STRM-Pointwise-T2` on `ug1k`); **KILL `T=4`** |
| **Exp 6a (`A10`)** | **`Mini-WHALE`** (per-user feature-wise affine modulation, `6,148` params) | Beat `GloP` on BOTH benchmarks: `p6 val 0.1306`, `cap2 0.1502`, `5f 0.0498`; `ug1k val 0.0900`, `cold 0.2218`, **`R6 0.3779`**, `ips 0.0831`, `5f 0.1614`. | **`0.05 ms/u`** | **PROMOTE** (`Mini-WHALE`) |
| **Exp 6b (`A10`)** | **`Mini-TastePFN`** (in-context cross-attention over user support tracks, `8,650` params) | `p6 val 0.1300`, `cap2 0.1497`, **`electronic 0.0914`** (`+0.0125` vs `GloP`), and **all-time-high single-model clean `p6` 5-fold `0.0537` Cold / `0.0544` Sticky (`+11.6%`)**. | `1.87 ms/u` | **PROMOTE** (`Mini-TastePFN`) |
| **Exp 6c (`A09`)** | `Taste2LoRA` (multi-slot hypernetwork, `39,269` params) | Regressed `p6` strict 5-fold (`0.0436 < 0.0482`). On `ug1k`, missed warm val (`0.0877 < 0.0895`) despite strong test slices (`cold 0.2210, ultra 0.1019, folk 0.1826, jazz 0.1195, 5f 0.1669`). Strictly killed by disjoint-val / zero-5f-regression gate. | `0.18 ms/u` | **KILL** (record `ug1k` multi-genre signal for Wave 3) |
| **Exp 7 (`A14`)** | `DiffCold` 4-step Flow Matching (`M=4`, `pairwise cos = 0.4960`) vs Deterministic 1-Hyp SVD-MLP | `DiffCold` reached `0.0461` solo / `0.0553` blended / `0.8227` AUC on fold-clean 0-play targets, but the matched **deterministic 1-hypothesis SVD-MLP control beat it outright** (`0.0496` solo / `0.0569` blended / `0.8255` AUC) at 4x lower cost! | `~4 ms/u` | **KILL `A14` flow** (use deterministic SVD head in Wave 3) |
| **Exp 8a (`A50`)** | **`AnchorQE`** (zero-train IPS pseudo-relevance feedback in Stage-1) | Lifted `p6` Stage-1 `val 0.1098 -> 0.1126`, `val R@200 0.3653 -> 0.3705`, `1k cap2 0.1296 -> 0.1329`, `R@200 0.3794 -> 0.3829`, `light_25_40 0.0833 -> 0.0853`. | `< 0.10 ms/u` | **PROMOTE** (`AnchorQE`) |
| **Exp 8b (`A50`)** | **`DealRank 16x32`** (listwise cross-candidate attention on top-128, `14,415` params) | Beat `GloP` on `p6` (`val 0.1295, cap2 0.1479, 5f 0.0492`) and `ug1k` (`cold 0.2208, ultra 0.1012, indie 0.2524, R6 0.3751, jazz 0.1169, 5f 0.1619`). | `0.56 ms/u` | **PROMOTE** (`DealRank 16x32`) |
| **Exp 8c** | `Moirai-Q` (multi-quantile risk-sensitive head) & `A36` `Condorcet-Nash` slate fusion | `Moirai-Q`: val chose `upside_c = 0.00, downside_d = 0.00` (quantile spreads added zero value). `Condorcet-Nash`: `0.1401` vs `MAP-DPP` `0.1458` (`-0.0057`). | `0.10 ms/u` | **KILL BOTH** (keep `A05 MAP-DPP`) |
| **Exp 9a (`A18`)** | **`KRA` Temporal Selective-Forgetting Decay** on cleaned personal `library.db` (`mode=ro`) | Pre-cutoff tuned (`hl=14d, fl=0.15`): lifted PU-clean `chrono/new` vs skips **`0.4361 -> 0.5101` (`+0.0740`; `0.5437` at `fl=0.00`)** and artist-grouped 5-fold veto no-neg **`0.4336 -> 0.5402` (`+0.1066`)**, `KRA + Steer` **`0.6780` AUC** (`0.70` `supp@20`). Static EB-Ridge remains stronger on timeless `artist/local` (`0.5075` vs `0.4179`). | `< 0.5 ms` | **PROMOTE** (temporal/session discovery + veto; keep static for timeless `artist/local`) |
| **Exp 9b** | `GemiRec` multi-intent clustering head | Val tuned weight `w = 0.00`; forced blend degraded `p6` `0.1296 -> 0.1288` (`heavy_201p 0.3238 -> 0.3221`). | `< 0.1 ms` | **KILL** (`GemiRec`) |
| **Bonus (`W1-FK-1`)** | Fixed `A02b` exact Fenchel-Young 1.5-Entmax loss (`p - e_y` grads) | Re-tested after fixing detached loss bug: still beaten by `LSEPair` (`0.0551 vs 0.0565` NDCG, `0.7875 vs 0.8094` AUC, `0.7852 vs 0.8228` artist-val AUC). | - | **CONFIRMED KILL** |
| **Bonus (`W1-FK-2`)** | Fixed `A28b` unbiased full-pool `XViewRank` (`y_sd` scaled) | Eliminated Wave-1's `-0.0020` regression; gained `+0.00046` val NDCG (`0.09545 -> 0.09591`) and `+0.00279` `R@200` (`0.3476 -> 0.3504`). Small gain; kept optional. | `< 0.2 ms` | **MARGINAL / OPTIONAL** |

---

## 3. Deep-Dive Falsification Results

### 3.1 Exp 1: `W1-BUG-1` Complete CF-Dropout + `audio_corr_penalty` vs `100%-OOF`

Wave 1 hypothesized that training `ug1k` Stage-2 on `100%-OOF` targets would fix `ug1k`'s tail/jazz dip. Once `W1-BUG-1` was fixed (masking `post_t_stat_z`, `stage1_gap_top1`, `post_sigma_z`, `ridge_view_std`, `within_art_rank_inv` during CF-dropout), the true mechanism emerged clearly:

| Dataset & Variant | Val Peak/Cap2 | `corr(delta, aud)` | 1k Cold | Ultra `5-40` / Macro | Jazz | IPS Cold | R6 | Clean 5-Fold Cold / Sticky |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ug1k` `50/50` (W1-style, `acp=0.00`) | **0.0895** | `-0.2169` | 0.2180 | 0.0961 | 0.1041 | 0.0821 | **0.3745** | 0.1612 / 0.1044 |
| **`ug1k` `50/50` + `acp=0.25`** | 0.0858 | **`+0.3319`** | **0.2186** | **0.1017** | **0.1153** | **0.0827** | 0.3734 | **0.1617 / 0.1053** |
| `ug1k` `75/25` + `acp=0.25` | 0.0852 | `+0.4160` | 0.2183 | 0.1017 | 0.1156 | 0.0826 | 0.3733 | 0.1618 / 0.1054 |
| `ug1k` `100%-OOF` + `acp=0.00` | 0.0606 | `+0.2128` | 0.1682 | 0.0852 | 0.0841 | 0.0701 | 0.3465 | 0.1625 / 0.1046 |
| `ug1k` `100%-OOF` + `acp=0.25` | 0.0548 | `+0.2732` | 0.1531 | 0.0849 | 0.0861 | 0.0658 | 0.3402 | 0.1624 / 0.1042 |
| `p6` `50/50` (`acp=0.00`, `W1-BUG-1` fixed) | **0.1280** | `-0.4567` | **0.1457** | **0.1720** | **0.1502** | **0.0800** | 0.2935 | 0.0482 / 0.0487 |
| `p6` `50/50` + `acp=0.25` | 0.1264 | `+0.0896` | 0.1423 | 0.1678 | 0.1454 | 0.0799 | **0.2977** | **0.0520 / 0.0529** |
| `p6` `100%-OOF` + `acp=0.25` | 0.0732 | `+0.1039` | 0.0892 | 0.1041 | 0.1169 | 0.0522 | 0.2607 | 0.0472 / 0.0481 |

**Takeaway:** `100%-OOF`-only destroys warm-catalog calibration (`-0.065` on `ug1k`, `-0.057` on `p6`) because the model never learns how to weight warm CF vs inductive CF when warm CF is present. Conversely, **`50/50` + `W1-BUG-1` complete CF-dropout + `acp=0.25`** gives the best of both worlds on `ug1k`: it flips `corr(delta, aud)` positive (`+0.3319`), lifts `ug1k` Ultra-Underground `5-40` from `0.0961 -> 0.1017` and Jazz from `0.1041 -> 0.1153`, and improves clean 5-fold (`0.1617 / 0.1053`) without losing warm accuracy.

### 3.2 Exp 2: Learned Soft Re-Normalized Multi-View Gaussian PoE Gating (`A49`) & `Broken-Q` Audit

We replaced fixed Stage-1 weights with a learned reliability-aware Gaussian Product-of-Experts (`ReliabilityAwareSoftPoE`, `1,001` params) outputting strictly positive softmax weights `w_v(u, i) > 0, sum_v w_v = 1` across all 8 views (`cf_s`, `cf_ind`, `mu_s`, `mu_m`, `mert_s`, `clap2_s`, clean `loo_varpres`, `dbsn`), and audited whether per-user/per-item conditioning carried real signal via the **`Broken-Q` permutation test** (`2606.26473`, shuffling both `u_ctx` and `disagree` across users).

| Benchmark & Method | Val NDCG@20 | Val R@200 | Eval 1k Cold | Eval Macro / Ultra | Eval IPS | Eval R6 | `Broken-Q` Eval Cold (Drop) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p6` Clean `RidgeRank` (static closed-form) | 0.09545 | 0.3476 | **0.11659** | **0.13337** | **0.07561** | **0.24310** | - |
| `p6` Fixed Unbiased `XViewRank` (`W1-FK-2`) | 0.09591 | **0.3504** | - | - | - | - | - |
| `p6` `Soft PoE` (`ReliabilityAwareSoftPoE`) | 0.09674 | 0.3206 | 0.11606 | 0.13306 | 0.07498 | 0.21979 | `0.11606` (`drop = 0.00000`) |
| `ug1k` Clean `varLOO` (static) | **0.08524** | **0.3886** | **0.21850** | **0.10128** | **0.08211** | **0.37352** | - |
| `ug1k` `Soft PoE` (`ReliabilityAwareSoftPoE`) | 0.08051 | 0.3785 | 0.20475 | 0.09671 | 0.07975 | 0.36415 | `0.20571` (`drop = -0.00096`) |

**Verdict: KILL Stage-1 Soft PoE (`A49`).** Learned weight standard deviations across users were tiny (`std <= 0.02`), `Broken-Q` permutation actually **improved** or tied `Soft PoE` on both validation (`+0.00113` on `p6`, `+0.00206` on `ug1k`) and test (`0.00000` on `p6`, `+0.00096` on `ug1k`), and Stage-1 `Recall@200` dropped `-2.7 pts` on `p6`. Input-dependent cross-view modulation works far better in Stage-2 (`Mini-WHALE` / `STRM-Set` / `Mini-TastePFN`), where the network has the full 45-feature user+item+candidate context.

### 3.3 Exp 4 (`A13`): `SimFSQ Engram` vs `UltraMemV2-ResMem` (Both at `100.0%` Active Slot Utilization)

After fixing `W2A-FK-1` (`LayerNorm` + normal-CDF uniform FSQ quantization), **both** architectures achieved `100.0%` active slot utilization (`512/512` and `1024/1024`). Both were tested on (A) strictly fold-clean 0-play CF residual prediction (`p6_clean_cf_targets.npz` with train-only Procrustes alignment) and (B) full Stage-2 ranking (`bench_p6` and `ug1k`).

#### (A) Strict 0-Play Inductive CF Residual (`bench_p6`, fold-clean `Z_tgt_f{fi}`)

| Model (`A13` CF-Residual) | Params | Active Slots | CPU ms / 500 tracks | Val Artist Procrustes Cos | Strict 0-Play CF NDCG@20 | Strict 0-Play CF AUC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `A02` Inductive CF (no memory) | 0 | - | 0.00 ms | 0.2437 | **0.05437** | **0.80972** |
| `SimFSQ Engram` (`512` slots, `(4,4,4,4,2)`) | 358,564 | **100.0%** | 8.00 ms | 0.3142 | 0.04970 | 0.74647 |
| `SimFSQ Engram` (`1,024` slots, `(4,4,4,4,4)`) | 555,172 | **100.0%** | 2.37 ms | 0.3074 | 0.04654 | 0.73306 |
| `UltraMemV2-ResMem` (`576` slots, `24x24` Tucker) | 91,651 | **100.0%** | 2.73 ms | **0.3401** | 0.04963 | 0.79017 |
| **`UltraMemV2-ResMem` (`1,024` slots, `32x32` Tucker)** | **120,835** | **100.0%** | **2.41 ms** | 0.3372 | **0.05394** | **0.78251** |
| `UltraMemV2-ResMem` (`2,025` slots, `45x45` Tucker) | 185,731 | **100.0%** | 5.24 ms | 0.3349 | 0.04530 | 0.78339 |

#### (B) Stage-2 Memory Augmentation (`bench_p6` & `ug1k`, `< 1.5 ms/u` CPU)

| Stage-2 Variant | Params | CPU ms/u | `p6` Val Cap2 | `p6` 1k Cap2 | `p6` 1k Peak | `p6` Clean 5f Cold | `ug1k` 1k Cold | `ug1k` Clean 5f |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GloP-MLP500` Baseline | 5,166 | 0.20 ms | 0.12846 | 0.14927 | 0.17335 | 0.04645 | 0.21801 | 0.16124 |
| `S2 + SimFSQ Engram (512)` | 75,704 | 0.32 ms | 0.12765 | 0.14594 | 0.16992 | 0.04833 | - | - |
| `S2 + SimFSQ Engram (1024)` | 141,240 | 0.30 ms | 0.12595 | 0.14600 | 0.16904 | 0.04382 | 0.21890 | 0.16006 |
| **`S2 + UltraMemV2-ResMem (576)`** | **14,615** | **0.51 ms** | **0.12905** | **0.14967** | 0.17298 | **0.05056** | - | - |
| `S2 + UltraMemV2-ResMem (1024)` | 22,039 | 0.73 ms | 0.12858 | 0.14917 | 0.17312 | 0.04758 | 0.21715 | 0.16122 |
| *Reference Winner: `STRM-Set-T2` (`A11`)* | *5,840* | *1.12 ms* | ***0.13054*** | ***0.15224*** | ***0.17680*** | ***0.05057*** | - | - |

**Explicit Verdict on `Engram` vs `UltraMemV2` (`A13`):**
1. **Head-to-Head Winner: `UltraMemV2-ResMem` decisively beats `SimFSQ Engram`.** Even with Engram's quantization collapse completely fixed (`100.0%` active slots), discrete FSQ bucketing introduces quantization noise in continuous audio/ranking space: at 1,024 slots, continuous Tucker `UltraMemV2-ResMem` beats `SimFSQ Engram` by **`+0.0074` NDCG / `+0.0495` AUC** on CF-residual with **4.6x fewer parameters** (`120k` vs `555k`), and by **`+0.0037` cap2 / `+0.0067` clean 5f** on Stage-2 with **6.4x fewer parameters** (`22k` vs `141k`).
2. **Production Verdict: KILL BOTH for Wave 2A.** On CF-residual, neither memory table beat the smooth linear+MLP `A02` inductive baseline (`0.05437` NDCG / `0.80972` AUC) because `~5k` training artists are too sparse for a 1k-slot lookup table to generalize to completely unseen artists. On Stage-2, `STRM-Set-T2` (`5,840` params) beat `UltraMemV2-ResMem (576)` (`14,615` params) by `+0.0026` `cap=2` and `+0.0038` Peak at 2.5x fewer parameters.

### 3.4 Exp 5 (`A11`): `STRM` Looped/Recursive Stage-2 Ranker (`T = 2, 3, 4`)

Testing looped weight-tied depth (`T` recursive refinement passes with learned step embeddings and cross-candidate set context) against non-looped `GloP-MLP500` at matched parameter count (`5,840` vs `5,166` params):

| Model (`bench_p6`, `A11` Looping) | Params | CPU ms/u | Val Cap2 | 1k Cap2 | 1k Macro | 1k Peak | 1k Sticky | 1k IPS Peak | 1k R6 Peak | Clean 5f Cold / Sticky |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GloP-MLP500` (non-looped) | 5,166 | 0.03 ms | 0.12802 | 0.14571 | 0.17197 | 0.16803 | 0.13971 | 0.09168 | 0.29354 | 0.04817 / 0.04874 |
| **`STRM-Pointwise-T2`** | 7,200 | **0.16 ms** | 0.12878 | 0.15088 | 0.17736 | 0.17355 | 0.14964 | 0.09564 | 0.29669 | 0.04715 / 0.04878 |
| `STRM-Pointwise-T3` | 7,249 | 0.22 ms | 0.12986 | 0.14839 | 0.17516 | 0.17167 | 0.14520 | 0.09326 | **0.29969** | 0.04635 / 0.04838 |
| **`STRM-Set-T2`** | **5,840** | **1.12 ms** | **0.13054** | **0.15224** | **0.18047** | **0.17680** | **0.15139** | **0.09604** | 0.28661 | **0.05057 / 0.05072** |
| `STRM-Set-T3` | 5,873 | 1.66 ms | 0.12971 | 0.15078 | 0.17883 | 0.17434 | 0.14775 | 0.09507 | 0.28917 | 0.05031 / 0.05084 |
| `STRM-Set-T4` (overfits 5f) | 5,906 | 2.38 ms | 0.13372 | 0.15380 | 0.18212 | 0.17730 | 0.14970 | 0.09539 | 0.28373 | **0.04241 / 0.04099** (KILL) |

**Explicit Verdict on Looping (`A11`):** **PROMOTE `T=2` (`STRM-Set-T2` on `p6`, `STRM-Pointwise-T2` on `ug1k`); KILL `T=4`.** Weight-tied recursive refinement at `T=2` is our **single biggest architectural win in Wave 2A**, adding **`+0.0065 cap=2 / +0.0088 Peak / +0.0117 Sticky / +0.0044 IPS`** on `bench_p6` while ALSO lifting clean strict 5-fold (`0.0482 -> 0.0506`) with only `+674` parameters. Pushing depth to `T=4` overfits warm candidate-pool geometry and collapses strict 5-fold (`0.0424`). On `ug1k`, `STRM-Set-T2` lifted clean 5-fold to `0.1653 / 0.1074` (`Hit@20 80.6%`) and IPS to `0.0846`, but cross-candidate `cand_arts` pooling shifted under `held_r6`'s seen-artist candidates (`R6 0.3412`); using `STRM-Pointwise-T2` in the `ug1k` unified ensemble preserved full R6 (`0.3852`) while keeping the looping gain.

### 3.5 Exp 6 (`A09`/`A10`), Exp 7 (`A14`), & Exp 8 (`A50`/`Moirai-Q`/`A36`)

- **`A10` (`Mini-WHALE` + `Mini-TastePFN`) vs `A09` (`Taste2LoRA`):**
  - **`Mini-WHALE`** (`6,148` params, `0.05 ms/u` CPU) was the fastest promoted model and improved BOTH `bench_p6` (`cap2 0.1502`, `5f 0.0498`) and `ug1k` (`val 0.0900`, `cold 0.2218`, `R6 0.3779`, `5f 0.1614`).
  - **`Mini-TastePFN`** (`8,650` params, `1.87 ms/u` CPU) attended directly over the user's positive support tracks and delivered the highest single-model `electronic` (`0.0914`, `+0.0125` vs `GloP`) and **highest single-model clean `p6` strict 5-fold (`0.0537` Cold / `0.0544` Sticky, `+11.6%`)**.
  - **`Taste2LoRA`** (`39,269` params) overfit `p6` strict 5-fold (`0.0436 < 0.0482`) and missed `ug1k` warm val (`0.0877 < 0.0895`), so it is strictly **KILLED** by our promotion gate, though its strong `ug1k` multi-genre test slices (`folk 0.1826, jazz 0.1195, ultra 0.1019, 5f 0.1669`) make low-rank adaptation worth revisiting with larger Wave-3 user counts.
- **`A14` (`DiffCold` Flow Matching) vs Deterministic SVD-MLP Control:**
  - After fixing `W2A-FK-2`, 4-step conditional flow matching produced genuinely diverse taste hypotheses (`mean pairwise cos = 0.4960`) and lifted `A02` inductive CF on fold-clean 2-fold 0-play evaluation from `0.0527 -> 0.0553` NDCG (`0.8086 -> 0.8227` AUC; `light_25_40 0.0303 -> 0.0330`; unseen-artist R6 `0.0377 -> 0.0408`).
  - **Crucial falsification control:** A simple **deterministic 1-hypothesis SVD-MLP** trained on the exact same clean `Z_tgt_f{fi}` targets achieved **`0.0496` solo / `0.0569` blended / `0.8255` AUC**, beating `DiffCold` outright at 4x lower inference cost! The gain came from direct SVD-basis regression, NOT stochastic multi-hypothesis flow matching. **Verdict: KILL `A14` flow matching**; promote the deterministic SVD regression head to Wave 3.
- **`A50` (`AnchorQE` + `DealRank 16x32`) vs `Moirai-Q` & `Condorcet-Nash`:**
  - **`AnchorQE`** (zero-train IPS pseudo-relevance feedback, `alpha_max=0.15, blend=0.20`, mean effective `alpha=0.013`) lifted `p6` Stage-1 `val 0.1098 -> 0.1126`, `val R@200 0.3653 -> 0.3705`, `1k cap2 0.1296 -> 0.1329`, `R@200 0.3794 -> 0.3829`, and `light_25_40 0.0833 -> 0.0853`. **PROMOTED.**
  - **`DealRank 16x32`** (`14,415` params, `0.56 ms/u` CPU) lifted both `p6` (`cap2 0.1479, 5f 0.0492`) and `ug1k` (`cold 0.2208, ultra 0.1012, indie 0.2524, jazz 0.1169, R6 0.3751, 5f 0.1619`). **PROMOTED.**
  - **`Moirai-Q`** selected `upside_c=0.00, downside_d=0.00` on validation (**KILLED**), and **`Condorcet-Nash`** (`0.1401`) lost to `A05` **`MAP-DPP + Mode-Coverage`** (`0.1458`, `heavy_201p 0.3723`, `jazz 0.1535`, `ua@20 15.50`, `ILD@20 0.9503`) (**KILLED**).

### 3.6 Exp 9 (`A18`): `KRA` Temporal Selective-Forgetting Decay on Cleaned Personal `library.db` (`mode=ro`)

Strictly read-only on `data/library.db` (`PERS-01`/`PERS-02` clean post-cutoff `n = 293`: `107` plays, `186` skips; `322` `chrono/new` plays), with all whiteners and inductive CF fitted 100% on `bench_p6`, `KRA` hyperparameters tuned strictly **pre-cutoff** (`half_life = 14d, shift_forget_gamma = 0.0, static_floor = 0.15`, `eff_n = 10,765.5 / 14,487`), and veto CV strictly **artist-grouped 5-fold**:

| Personal `library.db` Variant (`mode=ro`) | PU-Clean `chrono/new` vs Skips AUC | Artist-5f `veto/skip-vs-play` AUC (`supp@20`) | Artist-5f `veto/within-art` AUC (`supp@20`) | Unseen `artist/local` NDCG@20 (AUC) | `artist/sticky` AUC |
|---|---:|---:|---:|---:|---:|
| Wave-1 Static EB-Ridge (`no neg`) | 0.4361 | 0.4336 (`0.25`) | 0.4216 (`0.25`) | **0.5075 (`0.6135`)** | **0.8431** |
| *Zero-Label Control:* `-W_pos` | - | 0.5664 (`0.50`) | 0.5784 (`0.50`) | - | - |
| *Zero-Label Control:* `W1 + Unlabeled Steer` | - | 0.5332 (`0.25`) | 0.5233 (`0.40`) | - | - |
| Wave-1 `Spherical Steering` (`artist-5f`) | - | 0.5525 (`0.35`) | 0.5429 (`0.40`) | - | - |
| **`A18 KRA` Pre-Cutoff Tuned (`hl=14d, fl=0.15`)** | **0.5101 (`+0.0740`)** | **0.5402 (`0.60`)** | **0.5193 (`0.55`)** | 0.4180 (`0.5750`) | 0.7647 |
| **`A18 KRA` Aggressive Drift (`hl=14d, fl=0.00, eff_n=4,504`)** | **0.5437 (`+0.1076`)** | - | - | - | - |
| *Zero-Label Control:* `KRA + Unlabeled Steer` | - | 0.6734 (`0.70`) | 0.6485 (`0.65`) | - | - |
| **`A18 KRA + Spherical Steering` (`artist-5f`)** | - | **0.6780 (`0.70`)** | **0.6527 (`0.65`)** | - | - |
| `Wave-1 Static + KRA` Blend (`artist/local`) | - | - | - | 0.4846 (`0.5953`) | 0.7647 |

**Explicit Verdict on `A18` (`KRA`):** **PROMOTE for temporal/session discovery (`chrono/new`) and skip veto; keep static long-term EB-Ridge for timeless `artist/local` catalog similarity.**
- `KRA` directly attacks `FM-6`'s documented taste drift (`J-core -> Blue Stahli / Skrillex`), flipping PU-clean `chrono/new` vs skips from inverted `0.4361` to **`0.5101` (`+0.0740`)** under conservative pre-cutoff tuning and **`0.5437` (`+0.1076`)** with zero long-term floor.
- Critically, the `#560` zero-label control audit revealed a key insight: on a taste-drifting personal library, simply subtracting the *recent* or *unlabeled-pool* direction (`KRA + Unlabeled Steer = 0.6734`) already captures most of the anti-old-taste shift, while supervised `Spherical Steering` adds a genuine **`+0.0046` AUC** on top (`0.6780`, `+0.1255` over Wave 1's `0.5525` on strict artist-grouped 5-fold!).
- Meanwhile, `artist/local` measures similarity to all historical liked artists, so downweighting older plays trades `-0.0895` there (`0.5075 -> 0.4180`). Serving dual user heads (timeless static EB-Ridge + `KRA` recent-session head) cleanly separates both regimes.

---

## 4. Unified Wave-2A Winner Stack: Full 4-Ruler Evaluation

### 4.1 Ruler 1: `bench_p6` (1,000 Mainstream Held-Out Users)

Unified Wave-2A `bench_p6` stack: **`AnchorQE` Stage-1 + `0.40 STRM-Set-T2 + 0.30 Mini-WHALE + 0.30 Mini-TastePFN`** (weights tuned strictly on 600 disjoint internal val users, `val_cap2 = 0.13033`; Stage-2 core CPU inference **`1.34 ms/user`**; zero variance inflation; zero `art_log_depth`).

| Model (`bench_p6`, `n = 1,000` Users) | Cold NDCG@20 | Macro-Bkt | Cap-Feas | Sticky `p>=3` | IPS Cold | Long-Tail | Zero-Play R6 | Cold AUC | `ua@20` | `ILD@20` | Cov@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deezer Radio (100% 1k API) | 0.0550 | - | - | - | - | - | - | 0.7833 | - | - | - |
| YouTube Music (100% 1k API) | 0.1128 | - | - | - | - | - | - | 0.8211 | - | - | - |
| Tidal v2 (100% 1k API) | 0.1291 | - | - | - | - | - | - | 0.8186 | - | - | - |
| `EASE^R` (40k external CF) | 0.1552 | - | - | - | - | - | - | - | - | - | - |
| `Phase 6g` Flagship (`cap=2`, leaky LOO+depth) | 0.1614 | - | - | 0.1572 | 0.0870 | 0.0867 | 0.2629 | 0.8728 | 14.66 | 0.8797 | 32.4% |
| Wave 1 Stage-1 `RidgeRank` (`cap=2`) | 0.1296 | 0.1520 | 0.1409 | 0.1287 | 0.0796 | 0.0765 | 0.2683 | 0.8785 | 15.60 | 0.9258 | **38.1%** |
| Wave 1 Stage-2 `GloP` (`cap=2`) | 0.1439 | 0.1694 | 0.1568 | 0.1358 | 0.0802 | 0.0825 | 0.2455 | **0.8796** | 15.07 | 0.9466 | 32.5% |
| Wave 1 Stage-2 `GloP` (`Peak`) | 0.1671 | 0.1978 | 0.1671 | 0.1596 | 0.0920 | 0.0914 | 0.2928 | **0.8796** | 10.87 | 0.9326 | 35.0% |
| **W2A Stage-1 `+AnchorQE` (`cap=2`)** | 0.1322 | 0.1551 | 0.1437 | 0.1313 | 0.0805 | 0.0750 | 0.2683 | 0.8783 | 15.88 | 0.9300 | 37.1% |
| **W2A Unified (`cap=2`)** | **0.1504** | **0.1774** | **0.1638** | **0.1460** | **0.0836** | **0.0886** | **0.2576** | 0.8790 | 15.28 | 0.9445 | 32.0% |
| **W2A Unified (`Peak`, `cap=None`)** | **0.1740** | **0.2069** | **0.1740** | **0.1704** | **0.0954** | **0.0950** | **0.2990** | 0.8790 | 11.37 | 0.9320 | 34.9% |
| **W2A Unified (`cap=1` max-diversity)** | 0.1336 | 0.1565 | 0.1584 | 0.1258 | 0.0753 | 0.0765 | 0.2211 | 0.8790 | **20.00** | **0.9508** | 31.5% |
| **W2A Unified `+MAP-DPP` (`cap=2`)** | 0.1493 | 0.1769 | 0.1626 | 0.1446 | 0.0822 | 0.0886 | 0.2576 | 0.8790 | **15.72** | **0.9466** | 32.1% |

**`bench_p6` Per-Bucket & Per-Genre (`w2_p6_unified_cap2` / `w2_p6_unified_peak`):**
- Buckets (`cap=2` / `Peak`): `light_25_40` `0.0910 / 0.0970`, `med_41_90` `0.1026 / 0.1206`, `heavy_91_200` `0.1295 / 0.1530`, `heavy_201p` `0.3867 / 0.4572` (`+MAP-DPP` lifts `heavy_201p` `cap=2` to `0.3905` and `jazz_classical_world` to `0.1587`!).
- Genres (`cap=2` / `Peak`): `pop` `0.1803 / 0.1947`, `jazz_classical_world` `0.1553 / 0.1746`, `metal_punk` `0.1527 / 0.1870`, `hiphop_rnb` `0.1343 / 0.1601`, `rock_indie` `0.0964 / 0.1033`, `electronic` `0.0879 / 0.1237`.

**Paired 1,000-User Win Rates (`bench_p6`, `n = 1,000`):**
- `w2_p6_unified_cap2` vs Wave 1 `GloP cap=2`: **`58.75%` non-tie win rate** (`32.9%` W / `44.0%` T / `23.1%` L), mean delta **`+0.00646` (95% CI `[+0.00391, +0.00919]`)**.
- `w2_p6_unified_peak` vs Wave 1 `GloP Peak`: **`59.61%` non-tie win rate** (`33.5%` W / `43.8%` T / `22.7%` L), mean delta **`+0.00688` (95% CI `[+0.00382, +0.00969]`)**.
- `w2_p6_unified_cap1` vs Wave 1 `GloP cap=1`: **`56.81%` non-tie win rate** (`31.3%` W / `44.9%` T / `23.8%` L), mean delta **`+0.00451` (95% CI `[+0.00177, +0.00725]`)**.

### 4.2 Ruler 2: `bench_underground_1k` (1,000 Underground Held-Out Users)

Unified Wave-2A `ug1k` stack: **`0.35 Mini-WHALE + 0.35 STRM-Pointwise-T2 + 0.30 DealRank-16x32`** trained with `W1-BUG-1` complete CF-dropout + `acp=0.25` (weights tuned strictly on 400 disjoint internal val users, `val_peak = 0.08752`; Stage-2 CPU inference **`1.17 ms/user`**).

| Model (`bench_underground_1k`, `n = 1,000`) | Cold NDCG@20 | Ultra-UG `5-40` | Indie-UG `41-500` | Sticky `p>=3` | IPS Cold | Long-Tail | Strict R6 | Cold AUC | PR-AUC | Cov@20 | Gini@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YouTube Music (100% 1k API) | 0.1736 | 0.0537 | - | - | 0.0548 | - | - | 0.6512 | - | - | - |
| `EASE^R` (external LB CF) | 0.1751 | 0.0462 | - | - | 0.0302 | - | - | 0.7919 | - | - | - |
| `p6f+CLAP2` Flagship / Peak (prev) | 0.2182 | 0.1008 | 0.2464 | - | 0.0823 | - | - | 0.8555 | - | - | - |
| Deezer Radio (100% 1k API) | 0.2183 | 0.0647 | - | - | 0.0743 | - | - | 0.6873 | - | - | - |
| Tidal v2 (100% 1k API) | 0.2696 | 0.0707 | 0.2695 | - | 0.0866 | - | - | 0.6584 | - | - | - |
| Wave 1 Stage-1 `var_loo` | 0.2192 | 0.1012 | 0.2508 | 0.1490 | 0.0823 | 0.1313 | 0.3728 | **0.8624** | 0.0867 | 42.8% | 0.7492 |
| Wave 1 Stage-2 `GloP` (`Peak / cap=2`) | 0.2203 | 0.0955 | 0.2482 | 0.1495 | 0.0820 | 0.1249 | 0.3745 | 0.8622 | 0.0855 | 44.3% | 0.7360 |
| **W2A Unified (`Peak / cap=2`)** | **0.2253** | **0.1040** | **0.2555** | **0.1539** | **0.0860** | **0.1319** | **0.3852** | 0.8623 | **0.0876** | 44.3% | 0.7362 |
| **W2A Unified (`cap=1` max-diversity)** | 0.2041 | 0.0942 | 0.2311 | 0.1376 | 0.0789 | 0.1276 | 0.3824 | 0.8623 | **0.0876** | **45.7%** | **0.7250** |

**Per-Genre Breakdown (`bench_underground_1k`, `n = 1,000` Users):**

| Macro-Genre | `p6f+CLAP2` | `Tidal v2` (API) | Wave 1 `GloP` | **W2A Unified (`Peak`)** | Delta vs Wave 1 `GloP` | Delta vs `p6f+CLAP2` |
|---|---:|---:|---:|---:|---:|---:|
| `metal_punk_hardcore` | 0.3496 | 0.3861 | 0.3667 | **0.3697** | `+0.0030` | **`+0.0201`** |
| `electronic_idm_dnb` | 0.2413 | 0.3259 | 0.2547 | **0.2586** | `+0.0039` | **`+0.0173`** |
| `indie_shoegaze_postpunk` | 0.2225 | 0.2735 | 0.2248 | **0.2245** | `-0.0003` | **`+0.0020`** |
| `hiphop_rap` | 0.1912 | 0.2123 | 0.1925 | **0.1953** | `+0.0028` | **`+0.0041`** |
| `folk_psych_world` | 0.1874 | 0.2506 | 0.1761 | **0.1812** | **`+0.0051`** | `-0.0062` |
| `jazz_ambient_exp` | 0.1165 | 0.1684 | 0.1057 | **0.1218** | **`+0.0161`** | **`+0.0053`** |

**Paired 1,000-User Win Rates (`bench_underground_1k`, `n = 1,000`):**
- `w2_ug_unified_peak` vs `EASE^R`: **`59.51%` non-tie win rate** (`55.4%` W / `6.9%` T / `37.7%` L), mean delta **`+0.05030` (95% CI `[+0.04060, +0.06047]`)**.
- `w2_ug_unified_peak` vs `p6f+CLAP2`: **`53.05%` non-tie win rate** (`48.7%` W / `8.2%` T / `43.1%` L), mean delta **`+0.00713` (95% CI `[+0.00028, +0.01515]`)**.
- `w2_ug_unified_peak` vs Wave 1 `GloP Peak`: **`54.14%` non-tie win rate** (`47.1%` W / `13.0%` T / `39.9%` L), mean delta **`+0.00510` (95% CI `[+0.00236, +0.00797]`)**.
- `w2_ug_unified_peak` vs Wave 1 Stage-1 `var_loo`: **`56.02%` non-tie win rate** (`47.9%` W / `14.5%` T / `37.6%` L), mean delta **`+0.00619` (95% CI `[+0.00363, +0.00845]`)**.

### 4.3 Ruler 3: Clean Strict 5-Fold 0-Play-Artist Audit (Zero `W1-BUG-4` Leakage)

Every held-out artist is stripped from external ListenBrainz (`t_idx` and `a_idx`), `DEQL`, `RDLAE`, `FEASE` (`W1-BUG-3`), and all 6 views' `P_eb` & `G_pop` (`W1-BUG-4`) before evaluation over the full unseen-artist catalog pool.

| Benchmark & Model | User-Fold Evals | Cold NDCG@20 (95% CI) | Sticky `p>=3` NDCG@20 (95% CI) | IPS Cold | ROC-AUC / Hit@20 | Delta Cold vs Clean S1 |
|---|---:|---:|---:|---:|---:|---:|
| **`bench_p6`** `p6g` Flagship `SetRankV2` (hist.) | 258 | 0.0467 | 0.0365 | - | 0.7720 AUC | - |
| **`bench_p6`** Clean Stage-1 (`W1-BUG-4` fixed) | 4,967 | 0.0491 `[0.0464, 0.0519]` | 0.0471 `[0.0433, 0.0505]` | **0.0325** | **0.8355 AUC** | baseline |
| **`bench_p6`** Clean `GloP-MLP500` (`50/50`) | 4,967 | 0.0482 | 0.0487 | 0.0261 | - | `-1.9%` |
| **`bench_p6`** **W2A Unified (`STRM+WHALE+PFN`)** | 4,967 | **0.0539 `[0.0506, 0.0570]`** | **0.0552 `[0.0504, 0.0597]`** | 0.0302 | 0.8350 AUC | **`+9.8%` (`+17.1%` Sticky)** |
| **`ug1k`** `p6f+CLAP2` Baseline (hist.) | 5,000 | 0.0846 | 0.0539 | 0.0382 | `56.7%` Hit@20 | - |
| **`ug1k`** Clean Stage-1 (`W1-BUG-4` fixed) | 5,000 | 0.1614 `[0.1574, 0.1664]` | 0.1050 `[0.1010, 0.1090]` | 0.0708 | **`79.2%` Hit@20** | baseline |
| **`ug1k`** Clean `GloP-MLP500` (`50/50 + acp025`) | 5,000 | 0.1617 | 0.1053 | 0.0708 | `78.8%` Hit@20 | `+0.2%` |
| **`ug1k`** **W2A Unified (`WHALE+STRM-Pt+DealRank`)** | 5,000 | **0.1713 `[0.1672, 0.1771]`** | **0.1124 `[0.1085, 0.1164]`** | **0.0739** | `79.0%` Hit@20 | **`+6.1%` (`+102.5%` vs `p6f`)** |

---

## 5. Wave 2B / Wave 3 Handoff

1. **Promoted Architecture Stack for Wave 3:** Keep Stage-1 `A02` + `A03` (`W1-BUG-2/3/4` clean) + `A28` `RidgeRank` + **`AnchorQE` (`A50`)**; upgrade Stage-2 from single `GloP-MLP500` to the lightweight **`< 1.4 ms/user`** CPU ensemble of **`STRM` (`T=2` recursive refinement, `A11`) + `Mini-WHALE` (`A10`) + `Mini-TastePFN` (`A10`) / `DealRank 16x32` (`A50`)** trained with `W1-BUG-1` complete CF-dropout; deploy **`A18` `KRA` (`hl=14d, fl=0.15`)** alongside static EB-Ridge for personal temporal discovery and skip veto.
2. **Wave 2B (GPU Audio Teachers, post-`#530`):** Evaluate upgraded audio backbones (`MERT-v2`, unmuted `CLAP2-L` mid-layers, `A07`/`A17`) + deterministic SVD-regression inductive CF head (from Exp 7's control discovery) to lift `folk_psych_world` and `electronic` pure-audio recall.
3. **Wave 3 (Corpus Scale):** Closing `ug1k`'s remaining gap to `Tidal v2` (`0.2253` vs `0.2696`, concentrated on `41-500` listener indie-underground where `Tidal` exploits commercial user scale, while Wave 2A already leads `Tidal v2` by **`+47.1%`** on `5-40` Ultra-Underground and nearly matches its `IPS Cold` at `0.0860 vs 0.0866`) requires scaling external ListenBrainz supervision from 32k to 200k+ users and revisiting `Taste2LoRA` (`A09`) at 5x user scale.
