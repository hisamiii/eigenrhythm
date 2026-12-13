# EigenRhythm Phase 8 Wave 2A Benchmark & Falsification Report (Local CPU + ROCm GPU)

**Date:** 2026-12-13  
**Branch:** `feat/p8-wave2-cpu` (on top of clean Wave-1 `master` `b0acce7` + `#560` & `#568` adversarial merge-gate fixes)  
**Hardware & Policy:** Local CPU (`OMP_NUM_THREADS=16`) + local Strix Halo Radeon 8060S ROCm GPU (`.venv-rocm`, PyTorch `2.11.0+rocm7.13`) for neural training; all production inference verified pure NumPy / CPU-compatible PyTorch (`4.18 ms/user` full 3-model + `pair_sims` on `bench_p6`, `1.18 ms/user` on `ug1k`). Zero Colab usage. Strictly read-only on `data/bench_p6/results_*.json`, `corpus.sqlite`, and `data/library.db` (`sqlite3` URI `mode=ro`). All Wave-2A caches and experiment artifacts reside in `data/phase8_wave2/`. Every hyperparameter, blend weight, and promotion gate was selected strictly on disjoint internal validation users with zero leakage.

![EigenRhythm Phase 8 Wave 2A Editorial Comparison](charts/phase8_wave2_local_comparison.png)

---

## 1. Executive Summary & `#560` / `#568` Adversarial Gate Hygiene

Phase 8 Wave 2A executed a disciplined, zero-leakage falsification sprint across 9 architectural hypotheses (`Exp 1` through `Exp 9`) plus re-checks of Wave 1's subtle failure modes, after patching **every critical leakage, placebo, confound, and false-kill bug** identified by the `#560` bug-gate (`docs/WAVE1_WAVE2A_BUG_GATE.md`) and `#568` merge-gate audits.

### 1.1 `#560` & `#568` Gate Fixes Verified Before Final Evaluation

All bug-gate invariants are enforced by automated unit tests in `tests/test_phase8_wave2.py` (13/13 passing; 178/178 full repo suite):

1. **`W1-BUG-1` & `#568` (Complete CF-Dropout Masking, Including `pair_sims[..., 0]`):** Expanded `WAVE1_CF_FEATURE_INDICES` in `src/eigenrhythm/model/phase8_wave1.py` and `src/eigenrhythm/model/phase8_wave2.py` to mask cols `2` (`stage1_gap_top1`), `9` (`ridge_view_std`), `25` (`post_sigma_z`), `26` (`post_t_stat_z`, previously `corr = 0.9997` with `cf_s_ridge_z`), and `42` (`within_art_rank_inv`), recomputing `stage1_gap_top1` and `post_t_stat_z` from pure audio during CF-dropout batches, AND zeroing `pair_sims[..., 0]` (CF cosine channel in `MiniTastePFNRanker`) during `cf_dropout_prob=0.35`. Masking `pair_sims[..., 0]` alone lifted clean `bench_p6` strict 5-fold 0-play-artist Cold NDCG@20 from `0.0539` to **`0.0607` (`+12.6%`)**!
2. **`W1-BUG-2` & `#568` (Depth-Conditioned `variance_preserve` LOO in `p6_s1_cache.npz`):** Normalized raw `ar_scores` by empirical depth-binned std `sigma_ar(n_other)` in `src/eigenrhythm/model/unified_v3.py`, AND replaced raw `s1_ar` (`39.94%` weight, `1.400x` full / `1.0908` unseen depth std inflation) in `src/eigenrhythm/bench/phase8_wave2_cache.py` (`base_s1_val`/`base_s1_eval`/`base_s1_r6` and `_build_s2`) with `combine_track_and_artist_coherence(..., beta=0.25, tau=0.0, variance_preserve=True)`. Verified on rebuilt `p6_s1_cache.npz`: **unseen-artist pool `d16+/d0 = 0.9588 <= 1.05`** (down from `1.0908`), and full-catalog `d16+/d0 = 1.1695` (strictly below 1-track `s1_tr`'s `1.1776`, which reflects only seen training artists; zero artist-coherence depth inflation).
3. **`#568` Placebo Kill (`AnchorQE`):** `#568` proved `alpha_max=0.0, blend=0.20` (zero PRF, pure `W_cf` upweight) beats `AnchorQE` on both val (`0.11265` vs `0.11260`) and 1k eval (`0.13305` vs `0.13293`). `AnchorQE` was removed from the `bench_p6` unified stack and recorded as **KILL (placebo)**.
4. **`#568` Confound Retraction (`KRA + Spherical Steering`):** `#568` proved steering away from 200 random pre-cutoff tracks (`0.6958`) beats `KRA + Spherical Steering` (`0.6780`) by cancelling `static_floor=0.15`, with artist-cluster bootstrap 95% CI for `kra_steer - kra_unlabeled` of `[-0.0054, +0.0162]` (noise). Supervised `KRA + Spherical Steering` veto is retracted and recorded as **CONFOUNDED / NOT PROMOTED**; `A18 KRA` remains promoted strictly for temporal `chrono/new` drift (`+0.0740`, `p = 1.000`).
5. **`W1-BUG-3` & `W1-BUG-4` (Zero 5-Fold Transductive Leakage):** Enforced unconditional `F_np[~allow_track] = 0.0` in `FEASE` (`src/eigenrhythm/bench/external_lb_cf.py`) and strict `exclude_artist_ids=excl_a` + `allow_mask=allow_fi` across all 6 views (`P_eb`, `G_pop`, `DEQL`, `RDLAE`) in `p6_fold5_cache.npz` and `ug1k_fold5_cache.npz`.
6. **`W2A-BUG-1`, `W2A-FK-1`, `W2A-FK-2`, `W2A-BUG-2/3/4`:** Fold-clean `Z_tgt_f{fi}` + R6-clean `Z_tgt_r6` + train-only Procrustes alignment in Exp 4A/7; `SimFSQEngramCFResidual` lifted from `1.59%` to **`100.0%`** active slot utilization; `MeanFlowDiffCold` diversity verified at **`mean pairwise cos = 0.4960 < 0.70`**; `solve_kra_temporal_ridge` scales `bg_gram` by `max(eff_n, 4.0)` with 20-track rolling session shifts (`eff_n = 10,765.5 / 14,487`); strict artist-grouped 5-fold CV for personal veto; `Taste2LoRA` `ug1k` R6 uses `cf_r6_deql_s`; `Broken-Q` shuffles `disagree` alongside `u_ctx`; exact Chebyshev recurrence in `PolyNSDSheafDiffusion`; smooth pinball target in `moirai_pinball_aux_loss`; small-`K` guard in `DealRank16x32Ranker`.

### 1.2 Headline Breakthroughs (Post-`#568` Unified Wave-2A Stack, Zero Leakage)

- **`bench_p6` (1,000 Mainstream Held-Out Users, `unseen d16+/d0 = 0.9588`, zero `AnchorQE`, zero `art_log_depth`):**
  - **`w2_p6_unified_cap2`** (`0.35 STRM-Set-T2 + 0.30 Mini-WHALE + 0.35 Mini-TastePFN`, `acp = 0.10`, total end-to-end CPU **`4.18 ms/user`** including `_build_pair_sims_coord_free`): **`0.1480` Cold NDCG@20** (`+0.0255` Stage-2 lift over clean Stage-1 `0.1225`, `+0.0041` vs Wave 1 `0.1439`, **`55.08%` paired non-tie win rate**, 95% CI `[+0.0008, +0.0073]`; beats `Tidal v2` `0.1291` by `+0.0189`, `YTM` `0.1128`, `Deezer` `0.0550`), **`0.1748` Macro-Bucket** (`+0.0054`), **`0.1475` Sticky** (`+0.0117`), **`0.0834` IPS Cold** (`+0.0032`), **`0.0855` Long-Tail** (`+0.0030`), `0.2495` R6, `0.8737` AUC, `ua@20 = 15.19`, `ILD@20 = 0.9430`.
  - **`w2_p6_unified_peak`** (`cap=None`): **`0.1695` Cold NDCG@20** (`+0.0024` vs Wave 1 `0.1671`, `53.58%` non-tie win rate), **`0.2010` Macro-Bucket** (above `0.20` with zero depth inflation!), **`0.1694` Sticky** (`+0.0098`), **`0.0940` IPS Cold** (all-time high, `+0.0020` vs Wave 1), **`0.0918` Long-Tail** (all-time high), `0.2869` Zero-Play R6.
- **`bench_underground_1k` (1,000 Underground Held-Out Users):**
  - **`w2_ug_unified_peak` / `cap=2`** (`0.35 Mini-WHALE + 0.35 STRM-Pointwise-T2 + 0.30 DealRank-16x32`, trained with `W1-BUG-1` complete CF-dropout + `acp = 0.20`, total CPU **`1.18 ms/user`**): **`0.2253` Cold NDCG@20** (`+0.0051` vs Wave 1 `0.2203`, **`54.14%` paired non-tie win rate**, 95% CI `[+0.0024, +0.0080]`; beats `Deezer` `0.2183`, `p6f+CLAP2` `0.2182` at `53.05%` win rate, `EASE^R` `0.1751` at `59.51%` win rate, and `YTM` `0.1736`), **all-time-high `0.1040` Ultra-Underground `5-40`** (**`1.47x` `Tidal v2`'s `0.0707`**), **`0.2555` Indie-Underground `41-500`** (`+0.0073` vs Wave 1), **`0.0860` IPS Cold** (within `0.0006` of `Tidal v2`'s `0.0866`!), and **`0.3852` Strict R6** (`+0.0107` vs Wave 1). `jazz_ambient_exp` surged `+0.0161` from `0.1057` to `0.1218`.
- **Clean Strict 5-Fold 0-Play-Artist (Full Unseen-Artist Pool, Zero `W1-BUG-4` / `pair_sims` Leakage):**
  - **`bench_p6` (`n = 4,967`):** Wave-2A Unified surged from clean Stage-1 `0.0491` to **`0.0607` Cold (`+23.6%` over S1, `+26.0%` over clean `GloP` `0.0482`)**, **`0.0599` Sticky (`+27.1%` over S1)**, **`0.0325` IPS Cold**, and **`0.8359` ROC-AUC** (beating Stage-1 on every single metric!).
  - **`bench_underground_1k` (`n = 5,000`):** Wave-2A Unified lifted clean Stage-1 `0.1614 -> 0.1713` Cold (`+6.1%`, **`+102.5%` vs `p6f+CLAP2` `0.0846`**), `0.1050 -> 0.1124` Sticky (`+7.1%`, **`+108.5%` vs `p6f+CLAP2`**), and `0.0708 -> 0.0739` IPS Cold.
- **Cleaned Personal `library.db` (`mode=ro`, `FM-6` Taste Drift):**
  - **`A18` `KRA` temporal selective-forgetting decay** (pre-cutoff tuned `half_life=14d, static_floor=0.15`, `eff_n = 10,765.5 / 14,487`) lifted PU-clean post-cutoff `chrono/new` vs confirmed skips AUC from **`0.4361 -> 0.5101` (`+0.0740`, `p = 1.000`)** (and **`0.5437`, `+0.1076`** at `static_floor=0.00`, `eff_n=4,504`). Supervised `KRA + Spherical Steering` veto is **NOT PROMOTED (confounded)**.

---

## 2. Strict Promote / Kill Verdict Ledger (All 9 Experiments + `#560`/`#568` Audits)

Rule: Promote ONLY components that improve disjoint internal validation (or solve a documented failure mode cleanly without regressing strict 5-fold 0-play-artist or IPS Cold, and survive placebo/confound controls). Kill everything that fails, overfits 5-fold, or turns out to be a placebo/confound.

| Exp / ID | Architecture / Hypothesis | Key Empirical Proof (Post-`#560`/`#568` Zero-Leakage) | CPU Latency | Verdict |
|---|---|---|---:|---|
| **Exp 1** | `W1-BUG-1` Complete CF-Dropout (incl. `pair_sims[..., 0]`) + mild `acp` (`0.10` on `p6`, `0.20` on `ug1k` unified; `0.25` in isolated Exp 1) | `ug1k` isolated (`acp=0.25`): flips `corr(delta, aud)` `-0.217 -> +0.332`, lifts Cold `0.2180 -> 0.2186`, Ultra-UG `0.0961 -> 0.1017`, Jazz `0.1041 -> 0.1153`, clean 5f `0.1612 -> 0.1617`. Masking `pair_sims[..., 0]` lifted `p6` unified clean 5f `0.0539 -> 0.0607` (`+12.6%`). | `0.09 ms/u` | **PROMOTE** (50/50 + complete CF-dropout + mild `acp`) |
| **Exp 1b** | `100%-OOF`-only Stage-2 training for warm serving | Crashes warm 1k on both `ug1k` (`0.2180 -> 0.1531`) and `p6` (`0.1457 -> 0.0892`), and drops `p6` clean 5f (`0.0482 -> 0.0472`). | `0.09 ms/u` | **KILL** (never serve `100%-OOF`-only) |
| **Exp 2 (`A49`)** | Learned Soft Re-Normalized Multi-View Gaussian PoE Gating + `Broken-Q` audit | Beaten by clean `RidgeRank` on `p6` (`1k 0.1161 vs 0.1166`, `R6 0.2198 vs 0.2431`, `Broken-Q` drop `0.0000`, val `Broken-Q` rose `+0.0011`) and beaten by `varLOO` on `ug1k` (`val 0.0805 vs 0.0852`, `1k 0.2047 vs 0.2185`, val `Broken-Q` rose `+0.0021`). | `0.20 ms/u` | **KILL** (`A49` Stage-1 Soft PoE) |
| **Exp 3 (`A30`)** | `PolyNSD` / `DNSD` 4-view Chebyshev Audio Cellular Sheaf Diffusion | Val tuned `gamma = 0.0` on BOTH `p6` and `ug1k`. Forced diffusion degraded `p6` pure audio (`0.0550 -> 0.0537`, `electronic 0.0289 -> 0.0249`), `p6` S1 (`0.1296 -> 0.1265`), `ug1k` S1 (`0.2185 -> 0.2160`), and `ug1k` 5f (`0.1614 -> 0.1610`). | `0.28 ms/u` | **KILL** (`A30`) |
| **Exp 4 (`A13`)** | `SimFSQ Engram` vs `UltraMemV2-ResMem` (`512..2025` slots, **100% active slots** on both) | Head-to-head: **Continuous Tucker `UltraMemV2-ResMem` decisively beats discrete `SimFSQ Engram`** on both CF-residual (`0.0539 vs 0.0465` NDCG, `0.7825 vs 0.7331` AUC at 1024 slots, 4.6x fewer params) and Stage-2 (`p6 cap2 0.1497 vs 0.1459`, `5f 0.0506 vs 0.0438`). vs baseline/STRM: neither beats `A02` inductive (`0.0544`) or `STRM-Set-T2` (`0.1522` at 2.5x fewer params). | `0.30..2.4 ms` | **KILL BOTH** (`UltraMemV2` >> `Engram`, but `STRM` beats both) |
| **Exp 5 (`A11`)** | **`STRM` Looped/Recursive Stage-2 Ranker (`T=2,3,4`)** vs non-looped `GloP-MLP500` | **`STRM-Set-T2`** (`5,840` params) crushed `GloP` on `p6`: `val 0.1280 -> 0.1305`, `cap2 0.1457 -> 0.1522 (+0.0065)`, `macro 0.1720 -> 0.1805`, `peak 0.1680 -> 0.1768`, `ips 0.0917 -> 0.0960`, `sticky 0.1397 -> 0.1514`, clean `5f 0.0482 -> 0.0506`. **`STRM-Pointwise-T2`** (`0.35 ms/u`) hit `p6 cap2 0.1509, R6 0.2967` and avoided `cand_arts` sparsity shift on `ug1k` R6. `T=4` overfit 5-fold (`0.0424`). | `0.35 / 1.28 ms/u` | **PROMOTE `T=2`** (`STRM-Set-T2` on `p6`, `STRM-Pointwise-T2` on `ug1k`); **KILL `T=4`** |
| **Exp 6a (`A10`)** | **`Mini-WHALE`** (per-user feature-wise affine modulation, `6,148` params) | Beat `GloP` on BOTH benchmarks: `p6 val 0.1306`, `cap2 0.1502`, `5f 0.0498`; `ug1k val 0.0900`, `cold 0.2218`, **`R6 0.3779`**, `ips 0.0831`, `5f 0.1614`. | **`0.17 ms/u`** | **PROMOTE** (`Mini-WHALE`) |
| **Exp 6b (`A10`)** | **`Mini-TastePFN`** (in-context cross-attention over user support tracks, `8,650` params) | `p6 val 0.1300`, `cap2 0.1497`, **`electronic 0.0914`** (`+0.0125` vs `GloP`), highest single-model clean `p6` 5-fold (`0.0537` Cold / `0.0544` Sticky), and drove post-`#568` unified `p6` 5-fold to **`0.0607`**. | `2.72 ms/u` (`0.99` sims + `1.73` attn) | **PROMOTE** (`Mini-TastePFN`) |
| **Exp 6c (`A09`)** | `Taste2LoRA` (multi-slot hypernetwork, `39,269` params) | Regressed `p6` strict 5-fold (`0.0436 < 0.0482`). On `ug1k`, missed warm val (`0.0877 < 0.0895`) despite strong test slices (`cold 0.2210, ultra 0.1019, folk 0.1826, jazz 0.1195, 5f 0.1669`). Strictly killed by disjoint-val / zero-5f-regression gate. | `0.18 ms/u` | **KILL** (revisit at Wave-3 user scale) |
| **Exp 7 (`A14`)** | `DiffCold` 4-step Flow Matching (`M=4`, `pairwise cos = 0.4960`) vs Deterministic 1-Hyp SVD-MLP | `DiffCold` reached `0.0461` solo / `0.0553` blended / `0.8227` AUC on fold-clean 0-play targets, but the matched **deterministic 1-hypothesis SVD-MLP control beat it outright** (`0.0496` solo / `0.0569` blended / `0.8255` AUC) at 4x lower cost! | `~4 ms/u` | **KILL `A14` flow** (use deterministic SVD head in Wave 3) |
| **Exp 8a (`A50`)** | `AnchorQE` (IPS pseudo-relevance feedback in Stage-1) | `#568` placebo test proved zero-PRF `alpha_max=0.0, blend=0.20` (pure `W_cf` upweight) beats `AnchorQE` on BOTH val (`0.11265` vs `0.11260`) and 1k eval (`0.13305` vs `0.13293`). Removed from unified stack. | `< 0.10 ms/u` | **KILL (placebo)** |
| **Exp 8b (`A50`)** | **`DealRank 16x32`** (listwise cross-candidate attention on top-128, `14,415` params) | Beat `GloP` on `p6` (`val 0.1295, cap2 0.1479, 5f 0.0492`) and `ug1k` (`cold 0.2208, ultra 0.1012, indie 0.2524, R6 0.3751, jazz 0.1169, 5f 0.1619`). | `0.66 ms/u` | **PROMOTE** (`DealRank 16x32`) |
| **Exp 8c** | `Moirai-Q` (multi-quantile risk-sensitive head) & `A36` `Condorcet-Nash` slate fusion | `Moirai-Q`: val chose `upside_c = 0.00, downside_d = 0.00`. `Condorcet-Nash`: `0.1401` vs `MAP-DPP` `0.1458` (`-0.0057`). | `0.10 ms/u` | **KILL BOTH** (keep `A05 MAP-DPP`) |
| **Exp 9a (`A18`)** | **`KRA` Temporal Selective-Forgetting Decay** on cleaned personal `library.db` (`mode=ro`) | Pre-cutoff tuned (`hl=14d, fl=0.15`): lifted PU-clean `chrono/new` vs skips **`0.4361 -> 0.5101` (`+0.0740`, `p = 1.000`; `0.5437` at `fl=0.00`)**. Static EB-Ridge remains stronger on timeless `artist/local` (`0.5075` vs `0.4179`). | `< 0.5 ms` | **PROMOTE** (`chrono/new` temporal drift only) |
| **Exp 9a-veto** | `KRA + Spherical Steering` supervised skip veto (`artist-5f`) | `#568` proved steering away from 200 random pre-cutoff tracks (`0.6958`) beats `KRA + Spherical Steering` (`0.6780`) by cancelling `static_floor=0.15`; artist-cluster bootstrap CI for `kra_steer - kra_unlabeled` is `[-0.0054, +0.0162]` (noise). | `< 0.5 ms` | **CONFOUNDED / NOT PROMOTED** |
| **Exp 9b** | `GemiRec` multi-intent clustering head | Val tuned weight `w = 0.00`; forced blend degraded `p6` `0.1296 -> 0.1288` (`heavy_201p 0.3238 -> 0.3221`). | `< 0.1 ms` | **KILL** (`GemiRec`) |
| **Bonus (`W1-FK-1`)** | Fixed `A02b` exact Fenchel-Young 1.5-Entmax loss (`p - e_y` grads) | Re-tested after fixing detached loss bug: still beaten by `LSEPair` (`0.0551 vs 0.0565` NDCG, `0.7875 vs 0.8094` AUC, `0.7852 vs 0.8228` artist-val AUC). | - | **CONFIRMED KILL** |
| **Bonus (`W1-FK-2`)** | Fixed `A28b` unbiased full-pool `XViewRank` (`y_sd` scaled) | Eliminated Wave-1's `-0.0020` regression; gained `+0.00046` val NDCG (`0.09545 -> 0.09591`) and `+0.00279` `R@200` (`0.3476 -> 0.3504`). Small gain; kept optional. | `< 0.2 ms` | **MARGINAL / OPTIONAL** |

---

## 3. Deep-Dive Falsification Results

Note: Isolated single-architecture ablations in Sections 3.1 through 3.5 were run on the pre-`#568` `p6` Stage-1 cache (all architectures compared head-to-head on identical cached inputs), while Section 4 reports the full post-`#568` unified Wave-2A evaluation on the rebuilt `W1-BUG-2`-clean `p6` cache (`unseen d16+/d0 = 0.9588`, zero `AnchorQE`, masked `pair_sims[..., 0]`).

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

**Takeaway:** `100%-OOF`-only destroys warm-catalog calibration (`-0.065` on `ug1k`, `-0.057` on `p6`). Conversely, **`50/50` + `W1-BUG-1` complete CF-dropout + mild `acp`** (`0.20` in `ug1k` unified, `0.10` in `p6` unified) preserves warm accuracy while flipping `corr(delta, aud)` positive and lifting tail/jazz/5-fold performance.

### 3.2 Exp 2: Learned Soft Re-Normalized Multi-View Gaussian PoE Gating (`A49`) & `Broken-Q` Audit

We tested a learned reliability-aware Gaussian Product-of-Experts (`ReliabilityAwareSoftPoE`, `1,001` params) outputting strictly positive softmax weights `w_v(u, i) > 0, sum_v w_v = 1` across all 8 views (`cf_s`, `cf_ind`, `mu_s`, `mu_m`, `mert_s`, `clap2_s`, clean `loo_varpres`, `dbsn`), audited via the **`Broken-Q` permutation test** (`2606.26473`, shuffling both `u_ctx` and `disagree` across users).

| Benchmark & Method | Val NDCG@20 | Val R@200 | Eval 1k Cold | Eval Macro / Ultra | Eval IPS | Eval R6 | `Broken-Q` Eval Cold (Drop) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p6` Clean `RidgeRank` (static closed-form) | 0.09545 | 0.3476 | **0.11659** | **0.13337** | **0.07561** | **0.24310** | - |
| `p6` Fixed Unbiased `XViewRank` (`W1-FK-2`) | 0.09591 | **0.3504** | - | - | - | - | - |
| `p6` `Soft PoE` (`ReliabilityAwareSoftPoE`) | 0.09674 | 0.3206 | 0.11606 | 0.13306 | 0.07498 | 0.21979 | `0.11606` (`drop = 0.00000`) |
| `ug1k` Clean `varLOO` (static) | **0.08524** | **0.3886** | **0.21850** | **0.10128** | **0.08211** | **0.37352** | - |
| `ug1k` `Soft PoE` (`ReliabilityAwareSoftPoE`) | 0.08051 | 0.3785 | 0.20475 | 0.09671 | 0.07975 | 0.36415 | `0.20571` (`drop = -0.00096`) |

**Verdict: KILL Stage-1 Soft PoE (`A49`).** Learned weight stds across users were tiny (`<= 0.02`), `Broken-Q` permutation tied or beat `Soft PoE` on both validation and test, and Stage-1 `Recall@200` dropped `-2.7 pts` on `p6`.

### 3.3 Exp 4 (`A13`): `SimFSQ Engram` vs `UltraMemV2-ResMem` (Both at `100.0%` Active Slot Utilization)

After fixing `W2A-FK-1` (`LayerNorm` + normal-CDF uniform FSQ quantization), **both** architectures achieved `100.0%` active slot utilization (`512/512` and `1024/1024`).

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
1. **Head-to-Head Winner: `UltraMemV2-ResMem` decisively beats `SimFSQ Engram`.** At `100.0%` active slots on both, continuous Tucker `UltraMemV2-ResMem` beats discrete `SimFSQ Engram` by **`+0.0074` NDCG / `+0.0495` AUC** on CF-residual with **4.6x fewer params** (`120k` vs `555k`), and by **`+0.0037` cap2 / `+0.0067` clean 5f** on Stage-2 with **6.4x fewer params** (`22k` vs `141k`).
2. **Production Verdict: KILL BOTH for Wave 2A.** Neither beat smooth `A02` inductive CF (`0.05437` / `0.80972`) on unseen artists, and `STRM-Set-T2` (`5,840` params) beat `UltraMemV2-ResMem (576)` (`14,615` params) by `+0.0026` `cap=2` / `+0.0038` Peak at 2.5x fewer parameters.

### 3.4 Exp 5 (`A11`): `STRM` Looped/Recursive Stage-2 Ranker (`T = 2, 3, 4`)

| Model (`bench_p6`, `A11` Looping) | Params | CPU ms/u | Val Cap2 | 1k Cap2 | 1k Macro | 1k Peak | 1k Sticky | 1k IPS Peak | 1k R6 Peak | Clean 5f Cold / Sticky |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GloP-MLP500` (non-looped) | 5,166 | 0.03 ms | 0.12802 | 0.14571 | 0.17197 | 0.16803 | 0.13971 | 0.09168 | 0.29354 | 0.04817 / 0.04874 |
| **`STRM-Pointwise-T2`** | 7,200 | **0.16 ms** | 0.12878 | 0.15088 | 0.17736 | 0.17355 | 0.14964 | 0.09564 | 0.29669 | 0.04715 / 0.04878 |
| `STRM-Pointwise-T3` | 7,249 | 0.22 ms | 0.12986 | 0.14839 | 0.17516 | 0.17167 | 0.14520 | 0.09326 | **0.29969** | 0.04635 / 0.04838 |
| **`STRM-Set-T2`** | **5,840** | **1.12 ms** | **0.13054** | **0.15224** | **0.18047** | **0.17680** | **0.15139** | **0.09604** | 0.28661 | **0.05057 / 0.05072** |
| `STRM-Set-T3` | 5,873 | 1.66 ms | 0.12971 | 0.15078 | 0.17883 | 0.17434 | 0.14775 | 0.09507 | 0.28917 | 0.05031 / 0.05084 |
| `STRM-Set-T4` (overfits 5f) | 5,906 | 2.38 ms | 0.13372 | 0.15380 | 0.18212 | 0.17730 | 0.14970 | 0.09539 | 0.28373 | **0.04241 / 0.04099** (KILL) |

**Explicit Verdict on Looping (`A11`):** **PROMOTE `T=2` (`STRM-Set-T2` on `p6`, `STRM-Pointwise-T2` on `ug1k`); KILL `T=4`.** Weight-tied recursive refinement at `T=2` is Wave 2A's single biggest architectural win (`+0.0065 cap=2 / +0.0088 Peak / +0.0117 Sticky` + positive clean 5-fold gain for `+674` params), while `T=4` overfits warm candidate-pool geometry and collapses strict 5-fold (`0.0424`).

### 3.5 Exp 6 (`A09`/`A10`), Exp 7 (`A14`), & Exp 8 (`A50`/`Moirai-Q`/`A36`)

- **`A10` (`Mini-WHALE` + `Mini-TastePFN`) vs `A09` (`Taste2LoRA`):**
  - **`Mini-WHALE`** (`6,148` params, `0.17 ms/u` CPU) beat `GloP` on BOTH `bench_p6` (`cap2 0.1502`, `5f 0.0498`) and `ug1k` (`val 0.0900`, `cold 0.2218`, `R6 0.3779`, `5f 0.1614`). **PROMOTED.**
  - **`Mini-TastePFN`** (`8,650` params, `0.99 ms` `pair_sims` + `1.73 ms` cross-attention = `2.72 ms/u` CPU) delivered the best single-model `electronic` (`0.0914`, `+0.0125` vs `GloP`), best single-model clean `p6` 5-fold (`0.0537 / 0.0544`), and with `#568`'s `pair_sims[..., 0]` CF-dropout fix drove unified `p6` clean 5-fold to **`0.0607`**. **PROMOTED.**
  - **`Taste2LoRA`** (`39,269` params) overfit `p6` strict 5-fold (`0.0436 < 0.0482`) and missed `ug1k` warm val (`0.0877 < 0.0895`). **KILLED.**
- **`A14` (`DiffCold` Flow Matching) vs Deterministic SVD-MLP Control:**
  - 4-step conditional flow matching (`mean pairwise cos = 0.4960`) reached `0.0461` solo / `0.0553` blended / `0.8227` AUC on fold-clean 2-fold 0-play evaluation, but the matched **deterministic 1-hypothesis SVD-MLP** beat it outright (`0.0496` solo / `0.0569` blended / `0.8255` AUC) at 4x lower cost. **Verdict: KILL `A14` flow matching**; carry deterministic SVD regression head to Wave 3.
- **`A50` (`AnchorQE` Placebo Kill + `DealRank 16x32`) vs `Moirai-Q` & `Condorcet-Nash`:**
  - **`AnchorQE`: KILLED (placebo).** Initial Exp 8 showed `p6` Stage-1 `val 0.1098 -> 0.1126` and `1k cap2 0.1296 -> 0.1329`, but `#568`'s ablation proved setting `alpha_max=0.0, blend=0.20` (zero PRF, pure `W_cf` upweight) beat `AnchorQE` on BOTH val (`0.11265` vs `0.11260`) and 1k eval (`0.13305` vs `0.13293`). Removed from the unified stack.
  - **`DealRank 16x32`** (`14,415` params, `0.66 ms/u` CPU) beat `GloP` on both `p6` (`cap2 0.1479, 5f 0.0492`) and `ug1k` (`cold 0.2208, ultra 0.1012, indie 0.2524, jazz 0.1169, R6 0.3751, 5f 0.1619`). **PROMOTED.**
  - **`Moirai-Q`** (`upside_c=0.00, downside_d=0.00`) and **`Condorcet-Nash`** (`0.1401` vs `MAP-DPP` `0.1458`) were **KILLED**.

### 3.6 Exp 9 (`A18`): `KRA` Temporal Selective-Forgetting Decay on Cleaned Personal `library.db` (`mode=ro`)

Strictly read-only on `data/library.db` (`PERS-01`/`PERS-02` clean post-cutoff `n = 293`: `107` plays, `186` skips; `322` `chrono/new` plays), with whiteners and inductive CF fitted 100% on `bench_p6`, `KRA` tuned strictly **pre-cutoff** (`half_life = 14d, shift_forget_gamma = 0.0, static_floor = 0.15`, `eff_n = 10,765.5 / 14,487`), and veto CV strictly **artist-grouped 5-fold**:

| Personal `library.db` Variant (`mode=ro`) | PU-Clean `chrono/new` vs Skips AUC | Artist-5f `veto/skip-vs-play` AUC (`supp@20`) | Artist-5f `veto/within-art` AUC (`supp@20`) | Unseen `artist/local` NDCG@20 (AUC) | `artist/sticky` AUC |
|---|---:|---:|---:|---:|---:|
| Wave-1 Static EB-Ridge (`no neg`) | 0.4361 | 0.4336 (`0.25`) | 0.4216 (`0.25`) | **0.5075 (`0.6135`)** | **0.8431** |
| *Zero-Label Control:* `-W_pos` | - | 0.5664 (`0.50`) | 0.5784 (`0.50`) | - | - |
| *Zero-Label Control:* `W1 + Unlabeled Steer` | - | 0.5332 (`0.25`) | 0.5233 (`0.40`) | - | - |
| Wave-1 `Spherical Steering` (`artist-5f`) | - | 0.5525 (`0.35`) | 0.5429 (`0.40`) | - | - |
| **`A18 KRA` Pre-Cutoff Tuned (`hl=14d, fl=0.15`)** | **0.5101 (`+0.0740`)** | 0.5402 (`0.60`) | 0.5193 (`0.55`) | 0.4180 (`0.5750`) | 0.7647 |
| **`A18 KRA` Aggressive Drift (`hl=14d, fl=0.00, eff_n=4,504`)** | **0.5437 (`+0.1076`)** | - | - | - | - |
| *Zero-Label Control:* `KRA + Unlabeled Steer` | - | 0.6734 (`0.70`) | 0.6485 (`0.65`) | - | - |
| *Zero-Label Control (`#568`):* `KRA + 200 Rand Pre-Cut Steer` | - | **0.6958** | - | - | - |
| `A18 KRA + Spherical Steering` (`artist-5f`, **CONFOUNDED**) | - | 0.6780 (`0.70`) | 0.6527 (`0.65`) | - | - |
| `Wave-1 Static + KRA` Blend (`artist/local`) | - | - | - | 0.4846 (`0.5953`) | 0.7647 |

**Explicit Verdict on `A18` (`KRA`):**
- **PROMOTE `KRA` for temporal/session discovery (`chrono/new`):** Directly attacks `FM-6`'s taste drift (`J-core -> Blue Stahli / Skrillex`), lifting PU-clean `chrono/new` vs skips from `0.4361` to **`0.5101` (`+0.0740`, `p = 1.000`)** under pre-cutoff tuning and **`0.5437` (`+0.1076`)** at `fl = 0.00`. Keep static long-term EB-Ridge for timeless `artist/local` (`0.5075`).
- **RETRACT `KRA + Spherical Steering` as CONFOUNDED / NOT PROMOTED for skip supervision:** `#568` proved steering away from 200 random pre-cutoff tracks achieves `0.6958`, beating supervised `KRA + Spherical Steering` (`0.6780`) simply by cancelling `static_floor=0.15`'s stale pre-cutoff taste component, and artist-cluster bootstrap 95% CI for `kra_steer - kra_unlabeled` (`+0.0046` point diff) is `[-0.0054, +0.0162]` (indistinguishable from zero).

---

## 4. Unified Wave-2A Winner Stack: Full 4-Ruler Evaluation (Post-`#568`)

### 4.1 Ruler 1: `bench_p6` (1,000 Mainstream Held-Out Users)

Unified Wave-2A `bench_p6` stack: **Clean `W1-BUG-2` `variance_preserve=True` (`beta=0.25`, `unseen d16+/d0 = 0.9588 <= 1.05`) Stage-1 (no `AnchorQE`) + `0.35 STRM-Set-T2 + 0.30 Mini-WHALE + 0.35 Mini-TastePFN`** (`acp = 0.10`, `cf_dropout_prob = 0.35` with `pair_sims[..., 0]` masked, weights tuned strictly on 600 disjoint internal val users, `val_cap2 = 0.12715`; zero `art_log_depth`).

**Full End-to-End CPU Latency (`bench_p6` Stage-2):** **`4.176 ms/user`** total (`STRM-Set-T2` `1.284 ms` + `Mini-WHALE` `0.170 ms` + `_build_pair_sims_coord_free` `0.991 ms` + `Mini-TastePFN` `1.731 ms`).

| Model (`bench_p6`, `n = 1,000` Users) | Cold NDCG@20 | Macro-Bkt | Cap-Feas | Sticky `p>=3` | IPS Cold | Long-Tail | Zero-Play R6 | Cold AUC | `ua@20` | `ILD@20` | Cov@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deezer Radio (100% 1k API) | 0.0550 | - | - | - | - | - | - | 0.7833 | - | - | - |
| YouTube Music (100% 1k API) | 0.1128 | - | - | - | - | - | - | 0.8211 | - | - | - |
| Tidal v2 (100% 1k API) | 0.1291 | - | - | - | - | - | - | 0.8186 | - | - | - |
| `EASE^R` (40k external CF) | 0.1552 | - | - | - | - | - | - | - | - | - | - |
| `Phase 6g` Flagship (`cap=2`, leaky LOO+depth) | 0.1614 | - | - | 0.1572 | 0.0870 | 0.0867 | 0.2629 | 0.8728 | 14.66 | 0.8797 | 32.4% |
| Wave 1 Stage-1 `RidgeRank` (`cap=2`, pre-`W1-BUG-2`) | 0.1296 | 0.1520 | 0.1409 | 0.1287 | 0.0796 | 0.0765 | 0.2683 | 0.8785 | 15.60 | 0.9258 | **38.1%** |
| Wave 1 Stage-2 `GloP` (`cap=2`, pre-`W1-BUG-2`) | 0.1439 | 0.1694 | 0.1568 | 0.1358 | 0.0802 | 0.0825 | 0.2455 | **0.8796** | 15.07 | 0.9466 | 32.5% |
| Wave 1 Stage-2 `GloP` (`Peak`, pre-`W1-BUG-2`) | 0.1671 | 0.1978 | 0.1671 | 0.1596 | 0.0920 | 0.0914 | **0.2928** | **0.8796** | 10.87 | 0.9326 | 35.0% |
| **W2A Stage-1 Clean (`W1-BUG-2`, `cap=2`)** | 0.1225 | 0.1407 | 0.1323 | 0.1206 | 0.0779 | 0.0671 | 0.2333 | 0.8722 | 16.64 | 0.9246 | 36.8% |
| **W2A Unified (`cap=2`, clean)** | **0.1480** | **0.1748** | **0.1608** | **0.1475** | **0.0834** | **0.0855** | 0.2495 | 0.8737 | 15.19 | 0.9430 | 32.4% |
| **W2A Unified (`Peak`, `cap=None`, clean)** | **0.1695** | **0.2010** | **0.1695** | **0.1694** | **0.0940** | **0.0918** | 0.2869 | 0.8737 | 11.51 | 0.9315 | 34.8% |
| **W2A Unified (`cap=1` max-diversity)** | 0.1319 | 0.1538 | 0.1562 | 0.1246 | 0.0753 | 0.0753 | 0.2154 | 0.8737 | **20.00** | **0.9501** | 31.6% |
| **W2A Unified `+MAP-DPP` (`cap=2`)** | 0.1463 | 0.1733 | 0.1590 | 0.1448 | 0.0819 | 0.0855 | 0.2495 | 0.8737 | **15.65** | **0.9449** | 32.5% |

**`bench_p6` Per-Bucket & Per-Genre (`w2_p6_unified_cap2` / `w2_p6_unified_peak`):**
- Buckets (`cap=2` / `Peak`): `light_25_40` `0.0896 / 0.0952`, `med_41_90` `0.1004 / 0.1188`, `heavy_91_200` `0.1286 / 0.1481`, `heavy_201p` `0.3805 / 0.4420`.
- Genres (`cap=2` / `Peak`): `pop` `0.1801 / 0.1943`, `jazz_classical_world` `0.1551 / 0.1684`, `metal_punk` `0.1492 / 0.1801`, `hiphop_rnb` `0.1297 / 0.1541`, `rock_indie` `0.0924 / 0.0999`, `electronic` `0.0861 / 0.1167`.

**Paired 1,000-User Win Rates (`bench_p6`, `n = 1,000`, vs Wave 1 `GloP`):**
- `w2_p6_unified_cap2` vs Wave 1 `GloP cap=2`: **`55.08%` non-tie win rate** (`32.0%` W / `41.9%` T / `26.1%` L), mean delta **`+0.00410` (95% CI `[+0.00076, +0.00727]`)**.
- `w2_p6_unified_peak` vs Wave 1 `GloP Peak`: **`53.58%` non-tie win rate** (`31.4%` W / `41.4%` T / `27.2%` L), mean delta **`+0.00233` (95% CI `[-0.00109, +0.00597]`)**.
- `w2_p6_unified_cap1` vs Wave 1 `GloP cap=1`: **`52.54%` non-tie win rate** (`31.0%` W / `41.0%` T / `28.0%` L), mean delta **`+0.00281` (95% CI `[-0.00022, +0.00607]`)**.

### 4.2 Ruler 2: `bench_underground_1k` (1,000 Underground Held-Out Users)

Unified Wave-2A `ug1k` stack: **`0.35 Mini-WHALE + 0.35 STRM-Pointwise-T2 + 0.30 DealRank-16x32`** trained with `W1-BUG-1` complete CF-dropout + `acp = 0.20, floor = 0.10` (weights tuned strictly on 400 disjoint internal val users, `val_peak = 0.08752`).

**Full End-to-End CPU Latency (`ug1k` Stage-2):** **`1.180 ms/user`** total (`Mini-WHALE` `0.170 ms` + `STRM-Pointwise-T2` `0.353 ms` + `DealRank-16x32` `0.657 ms`).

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

### 4.3 Ruler 3: Clean Strict 5-Fold 0-Play-Artist Audit (Zero `W1-BUG-4` / `pair_sims` Leakage)

Every held-out artist is stripped from external ListenBrainz (`t_idx` and `a_idx`), `DEQL`, `RDLAE`, `FEASE` (`W1-BUG-3`), and all 6 views' `P_eb` & `G_pop` (`W1-BUG-4`) before evaluation over the full unseen-artist catalog pool.

| Benchmark & Model | User-Fold Evals | Cold NDCG@20 (95% CI) | Sticky `p>=3` NDCG@20 (95% CI) | IPS Cold | ROC-AUC / Hit@20 | Delta Cold vs Clean S1 |
|---|---:|---:|---:|---:|---:|---:|
| **`bench_p6`** `p6g` Flagship `SetRankV2` (hist.) | 258 | 0.0467 | 0.0365 | - | 0.7720 AUC | - |
| **`bench_p6`** Clean Stage-1 (`W1-BUG-4` fixed) | 4,967 | 0.0491 `[0.0464, 0.0519]` | 0.0471 `[0.0433, 0.0505]` | **0.0325** | 0.8355 AUC | baseline |
| **`bench_p6`** Clean `GloP-MLP500` (`50/50`) | 4,967 | 0.0482 | 0.0487 | 0.0261 | - | `-1.9%` |
| **`bench_p6`** **W2A Unified (`STRM+WHALE+PFN`, `#568` clean)** | 4,967 | **0.0607 `[0.0571, 0.0639]`** | **0.0599 `[0.0550, 0.0647]`** | **0.0325** | **0.8359 AUC** | **`+23.6%` (`+27.1%` Sticky)** |
| **`ug1k`** `p6f+CLAP2` Baseline (hist.) | 5,000 | 0.0846 | 0.0539 | 0.0382 | `56.7%` Hit@20 | - |
| **`ug1k`** Clean Stage-1 (`W1-BUG-4` fixed) | 5,000 | 0.1614 `[0.1574, 0.1664]` | 0.1050 `[0.1010, 0.1090]` | 0.0708 | **`79.2%` Hit@20** | baseline |
| **`ug1k`** Clean `GloP-MLP500` (`50/50 + acp025`) | 5,000 | 0.1617 | 0.1053 | 0.0708 | `78.8%` Hit@20 | `+0.2%` |
| **`ug1k`** **W2A Unified (`WHALE+STRM-Pt+DealRank`)** | 5,000 | **0.1713 `[0.1672, 0.1771]`** | **0.1124 `[0.1085, 0.1164]`** | **0.0739** | `79.0%` Hit@20 | **`+6.1%` (`+102.5%` vs `p6f`)** |

---

## 5. Wave 2B / Wave 3 Handoff

1. **Promoted Architecture Stack for Wave 3:** Keep Stage-1 `A02` + `A03` (`W1-BUG-2/3/4` clean, `unseen d16+/d0 = 0.9588`) + `A28` `RidgeRank` (no `AnchorQE`); upgrade Stage-2 to the CPU ensemble of **`STRM` (`T=2` recursive refinement, `A11`) + `Mini-WHALE` (`A10`) + `Mini-TastePFN` (`A10`, `4.18 ms/u` total on `p6`) / `DealRank 16x32` (`A50`, `1.18 ms/u` total on `ug1k`)** trained with `W1-BUG-1` complete CF-dropout (including `pair_sims[..., 0]`); deploy **`A18` `KRA` (`hl=14d, fl=0.15`)** alongside static EB-Ridge strictly for personal temporal `chrono/new` drift.
2. **Wave 2B (GPU Audio Teachers, post-`#530`):** Evaluate upgraded audio backbones (`MERT-v2`, unmuted `CLAP2-L` mid-layers, `A07`/`A17`) + deterministic SVD-regression inductive CF head (from Exp 7's control discovery) to lift `folk_psych_world` and `electronic` pure-audio recall.
3. **Wave 3 (Corpus Scale):** Closing `ug1k`'s remaining gap to `Tidal v2` (`0.2253` vs `0.2696`, concentrated on `41-500` listener indie-underground while Wave 2A already leads `Tidal v2` by **`+47.1%`** on `5-40` Ultra-Underground and nearly matches its `IPS Cold` at `0.0860 vs 0.0866`) requires scaling external ListenBrainz supervision from 32k to 200k+ users and revisiting `Taste2LoRA` (`A09`) at 5x user scale.
