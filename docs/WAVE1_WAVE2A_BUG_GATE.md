# Adversarial ML Bug Gate Audit: Phase 8 Wave 1 (`master` `b0acce7`) and Live Wave 2A (`292c5ea9`, Read-Only)

**Audit Date:** 2026-12-13  
**Audit Branch:** `audit/wave1-wave2a-bug-gate`  
**Scope:** Line-by-line independent code audit, cached artifact forensics (`data/phase8_wave1/`, `data/phase8_wave2/`), and live mechanical invariant testing across both **false-win bugs** (leakage, metric inflation, apples-to-oranges comparisons, confounding) and **false-kill bugs** (dead gradients, codebook collapse, sampling bias, basis misalignment).  
**Guards Verified:** Strictly read-only on `292c5ea9` worktree, `data/bench_p6/results_*.json`, `corpus.sqlite`, and `data/library.db` (`mode=ro`). Zero Colab interaction.

---

## 1. Executive Verdicts

| Scope | Verdict | Summary |
|---|---|---|
| **Phase 8 Wave 1 (`master` `b0acce7`)** | **PASS WITH FIXES** | Core inductive CF (`DEQL` + `L^3AE` + `ArtGraph` + `InductiveLowRankCFProjector` + `P_eb` + `G_pop`) passes exact zero-leakage invariance and genuinely cures `FM-1` (`ug1k` `+90.6%` 5-fold jump is **REAL**). However, Wave 1 contains 1 CRITICAL bug (CF-dropout proxy leakage + unannounced split-model reporting), 3 HIGH bugs (`FM-2` variance inflation re-injected by `RidgeRank` and residual `2.32x` LOO depth std growth; `Spherical Steering` `+0.1206` veto AUC confounded by inverted `W_pos`; `FEASE c0=0` audio leak + unexcluded audio `P_eb`/`G_pop` `+0.0021` 5-fold leak), 2 MEDIUM bugs, and 2 confirmed **FALSE-KILL** bugs (`A02b` 1.5-Entmax dead gradients; `A28b` `XViewRank` cell-0 sampling bias). |
| **Phase 8 Wave 2A (`292c5ea9`, read-only)** | **BLOCK** | Do **not** trust promote/kill verdicts from Exp 4, Exp 7, Exp 9, or Exp 2 until blocking bugs are fixed. Confirmed: (1) full-catalog `cf_deql_s` leaked into 5-fold and R6 targets in Exp 4A and Exp 7, plus orthogonal PCA basis misalignment (`cos = -0.0011`) in Exp 4A; (2) `SimFSQEngramCFResidual` suffers **98.4% codebook collapse** (`1.59%` active slots) on unit-norm audio (**FALSE-KILL**); (3) `MeanFlowDiffCold` collapses all `M=4` hypotheses (`cos = 0.8769`) (**FALSE-KILL**); (4) `KRA` omits `* eff_n` on `bg_gram` and collapses `T=14,487` plays to `eff_n = 70.65`, wiping out `half_life_days` and crashing `artist/local` `-38.3%`; (5) `Taste2LoRA` `ug1k` R6 leaks full-catalog `cf_deql_s`; (6) `train_stage2_ranker` inherits Wave 1's unmasked `post_t_stat_z` (`corr = 0.9997`) CF-dropout leak. |

---

## 2. Explicit Verdicts on Top 3 Headline Suspicious Jumps

### 2.1 `ug1k` Strict 5-Fold 0-Play-Artist `+90.6%` (`0.0846 -> 0.1613`): **GENUINE WIN (PASS, minor `+~0.002` audio-prior leak)**
- **Why it looked suspicious:** Cold NDCG@20 nearly doubled (`0.0846 -> 0.1613`) and `Hit@20` jumped `+22.4 pts` (`56.7% -> 79.2%`) while ROC-AUC only rose `+0.0160` (`0.8343 -> 0.8503`).
- **Forensic proof (live fold-0 decomposition on `ug1k`, `n = 1,000`):**
  - `track_artist_id` matches bit-for-bit between `load_ug1k_corpus` and `external_lb_underground.npz` (`True`). All 5 folds in `ug1k_a02_fold5.npz` partition all `12,097` artists disjointly (`[2420, 2420, 2419, 2419, 2419]`).
  - **Single-view pure audio `mu_s` ALONE** gets **`ndcg@20 = 0.1417`** (`auc = 0.8201`), and `clap2_s` ALONE gets **`0.1379`** (`auc = 0.7992`)!
  - **Wave 1 fold-0 inductive `cf_ind_f0` ALONE** gets **`ndcg@20 = 0.1483`** (`auc = 0.8394`), cleanly beating pure audio (`+0.0066` NDCG, `+0.0193` AUC) while sitting far below leaky full-catalog `cf_ind_g` (`0.1763`) and `cf_deql_s` (`0.2206`).
  - **Root cause of `+90.6%`:** Historical `p6f+CLAP2` (`0.0846` in `src/eigenrhythm/bench/underground_1k/evaluate.py:1188`) used 2.5M-param `AttentiveStatsCFProjector` (`eps_ratio=0.005, power=0.5`, 1100 steps, no artist-val early stop), which suffered extreme `FM-1` transductive memorization and pulled `p6f+CLAP2` **far below pure audio (`0.0846` vs `0.1417`)**! Wave 1's low-rank inductive projector eliminated that collapse and added real inductive lift on top of pure audio, reaching `0.1613` in multi-view fusion.
  - **Caveat:** `src/eigenrhythm/bench/phase8_wave1.py:1238-1244` reused full-catalog `precs_m[mu_s..clap2_s]` and `gpop_m[mu_s..clap2_s]` instead of excluding `excl_a` (same bug measured as `+0.0021` on `bench_p6`, tiny relative to `+0.0767`).

### 2.2 `bench_p6` Strict 5-Fold `+45.4%` Cold / `+76.7%` Sticky (`0.0467 -> 0.0679`): **PARTIALLY INFLATED / APPLES-TO-ORANGES (HIGH)**
- **Live forensic findings:**
  1. **Unannounced split-model reporting (`a04_pure_oof_audit.json` vs `results_p6_wave1.json`):** The main `50/50` `GloP-MLP500` reported in `BENCHMARK_PHASE8_WAVE1.md` Table 2.1 (`0.1439` `cap=2`, `0.1671` Peak) actually **collapsed on 5-fold** (`0.0585 -> 0.0547` in `results_p6_wave1.json`, with `corr(Stage2_delta, pure_audio) = -0.4553`!). The `0.0679` 5-fold headline came from a **separate `100%-OOF` model** (`a04_pure_oof_audit.json`) that **crashed `bench_p6` 1k from `0.1439` down to `0.08851`** (`-38.5%`, undisclosed in `BENCHMARK_PHASE8_WAVE1.md`!).
  2. **Audio `P_eb` / `G_pop` fold-exclusion leak (`+0.00210`):** `src/eigenrhythm/bench/phase8_wave1.py:786, 792` reused full-catalog `precs_deb[mu_s..clap2_s]` and `gpop_main[mu_s..clap2_s]` without `exclude_artist_ids=excl_a` or `allow_mask=allow_fi`. Live fold-0 A/B (`n = 992`): `0.05977` (unexcluded) vs `0.05766` (strictly excluded), a **`+0.00210` (`+3.6%`) false-win leak**.
  3. **Cohort and protocol mismatch vs `p6g` (`0.0515` / `0.0467`, `n = 258`):** `p6g` (`src/eigenrhythm/bench/phase6g.py:1550-1638`) evaluated 258 `corpus.sqlite` users using a user-fold artist holdout (holding out all test artists of 52 users at once, which strips a disproportionate share of popular artists from training), whereas Wave 1 evaluated 1,000 `external_lb_100k` users with a uniform 80/20 artist fold split (`mean train = 130.5` vs `115.1`). Under the exact same uniform fold-0 artist split, 1k vs 258 cohorts match closely (`0.05766` vs `0.05829`, gap `-0.00063`).
  4. **Misquoted `p6g` ROC-AUC baseline (`0.7720` vs `0.8171`):** `BENCHMARK_PHASE8_WAVE1.md:21, 127` cited `0.7720` (`p6g_s1_adaptive_1track`) as `p6g` Stage-1 `cap=2` ROC-AUC, claiming `+0.0486` gain to `0.8206`. In `data/bench_p6/results_p6g.json`, `p6g_s1_adaptive_loo_cap2` already scored **`0.8171`** (true gain: **`+0.0035`**, not `+0.0486`!).

### 2.3 `Spherical Steering` (`A05d`) `+0.1206` Veto AUC on `library.db` (`0.4331 -> 0.5537`): **SEVERELY CONFOUNDED (HIGH)**
- **Live forensic repro on cleaned `PERS-01` `library.db` (`mode=ro`, `n = 293`: 107 plays, 186 skips; 190 within-liked-artists):**
  - `ridge_only` (`strength=0.0`, no CSLS): `all_auc = 0.4336`, `in_art_auc = 0.4216`
  - **Literally negating `W_pos` (`-W_pos`, ZERO skip labels):** **`all_auc = 0.5664`**, **`in_art_auc = 0.5784`** (beats `Spherical Steering` by `+0.0122` / `+0.0368`!)
  - **Steering away from ALL 293 post-cutoff tracks UNLABELED (plays + skips equally, ZERO skip labels):** **`all_auc = 0.5263` (`+0.0927`)**, **`in_art_auc = 0.5166` (`+0.0950`)**!
  - Wave 1 track-level 5-fold `Spherical Steering` (`strength=0.40`, where **73.7% = 137/186** val skips share an artist with train skips!): `all_auc = 0.5542`, `in_art_auc = 0.5416`
  - Strict **artist-grouped 5-fold** `Spherical Steering` (0% same-artist overlap): `all_auc = 0.5511`, `in_art_auc = 0.5398`
  - Shuffled-label null (20 trials): `strength=0.0 -> 0.5001 +- 0.0314` | `steer(s=0.40) -> 0.5015 +- 0.0412`
- **Math explanation:** Pre-cutoff `W_pos` is inverted on post-cutoff tracks (`0.4336 < 0.50`) due to `FM-6` taste drift (`J-core -> Blue Stahli / Skrillex`). Because post-cutoff tracks have strong positive cosine with `W_pos` (`cos(v_all, W_pos) = +0.449`, `cos(v_neg, W_pos) = +0.438`), rotating `W_pos` away from *any* post-cutoff centroid shrinks the inverted `W_pos` component and moves toward `-W_pos` (`0.5664`). Thus **77% (`+0.0927` of `+0.1206`) of the reported lift requires ZERO skip labels**. The genuine skip-label lift above unlabeled steering is **`+0.0279`** track-5fold (**`+0.0248`** artist-grouped 5-fold) -- positive and real, but 4.5x smaller than `+0.1206`!

---

## 3. Confirmed Bugs in Phase 8 Wave 1 (`master` `b0acce7`)

### [CRITICAL] W1-BUG-1: CF-Modality Dropout Leaks `cf_s_ridge_z` (`corr = 0.9997`) via Unmasked `post_t_stat_z` and `stage1_gap_top1`
- **Location:** `src/eigenrhythm/model/phase8_wave1.py:1456`, `src/eigenrhythm/model/phase8_wave1.py:1613`, `src/eigenrhythm/model/phase8_wave1.py:1665`, `src/eigenrhythm/model/phase8_wave1.py:1954-1962`
- **Math & mechanism:** `train_glop_mlp500` intends to zero all CF features on 35% of training users (`VLM2Rec`/`MAMEX`) so Stage-2 cannot subtract pure audio in favor of warm CF. However, `WAVE1_CF_FEATURE_INDICES = (3, 4, 10, 11, 12, 17, 18, 21, 30, 32, 34, 38)` omits:
  - Col `26` (`post_t_stat_z = _zn(raw_cfr / sqrt(0.05 + sig_c^2))`), which is directly computed from `cf_s` Ridge scores (`raw_cfr`)!
  - Col `2` (`stage1_gap_top1 = s1_gz - max(s1_gz)`), computed from CF-dominated Stage-1!
  - Col `25` (`post_sigma_z`, computed on `cf_s`), col `9` (`ridge_view_std`), and col `42` (`within_art_rank_inv`, from Stage-1 rank).
- **Live repro output:** On `data/phase8_wave2/p6_s2_cache.npz` (`X_val`):
  - `corr(post_t_stat_z[26], cf_s_ridge_z[3]) = 0.9997`
  - `corr(post_t_stat_z[26], stage1_z[0]) = 0.7149`
  - `corr(stage1_gap_top1[2], stage1_global_z[1]) = 0.3795`
  - Directly explains why Wave 1 50/50 `GloP-MLP500` still exhibited `corr(Stage2_delta, pure_audio) = -0.4553` on `bench_p6` (`-0.3873` on `ug1k`) and collapsed on 5-fold (`0.0585 -> 0.0547`)!
- **Executable test:** `test_bug_a04a_cf_dropout_masks_all_cf_derived_features` (`xfail(strict=True)`).
- **Exact fix:** Add `(2, 9, 25, 26, 42)` to `WAVE1_CF_FEATURE_INDICES` (and during CF-dropout recompute `xb[drop_u, :, 2] = pab[drop_u] - pab[drop_u].max(dim=1, keepdim=True).values` and set col `26` to `pab[drop_u]` or `0.0`).

### [HIGH] W1-BUG-2: `RidgeRank` Re-Injects Unnormalized `FM-2` Artist-Depth Variance Inflation (`2.32x` LOO `std` Growth)
- **Location:** `src/eigenrhythm/bench/phase8_wave1.py:423-443`, `src/eigenrhythm/model/unified_v3.py:82-105`, `src/eigenrhythm/model/unified_v3.py:485-505`
- **Math & mechanism:** Two coupled issues:
  1. `make_loo_artist_embeddings` averages `n - 1` sibling tracks and re-normalizes to unit norm. Averaging cancels track-specific noise and concentrates norm onto the high-variance artist/genre subspace, inflating `std(s1_ar)` by **`2.32x`** from depth-1 (`0.5101`, `p99 = 1.6465`) to depth-16+ (`1.1816`, `p99 = 4.2305`)!
  2. `combine_track_and_artist_coherence(..., variance_preserve=True)` assumes `Var(az) = 1.0` uniformly across multi-track artists (`sqrt(1 + b^2 + 2*b*rho_ta)`), leaving residual depth-16+ inflation (`std = 1.1226, p99 = 4.0017` vs depth-1 `std = 0.8862, p99 = 2.8829`).
  3. Worse, on `bench_p6`, `best_beta_varloo` tuned to `0.0`, and `XViewRankFuser.fit([val_tr, val_ar, val_aud, val_dbsn])` selected `[0.6006, 0.3994, 0.0, 0.0]` (`use_rr_s1 = True`), which fuses `0.6006 * z(tr) + 0.3994 * z(ar)` with **zero variance preservation**, contradicting `BENCHMARK_PHASE8_WAVE1.md:52`!
- **Live repro output (`bench_p6` 1,000 eval users):**
  - `raw ar_scores`: depth `1` `std=0.5101, p99=1.6465` | depth `2` `std=0.5427` | depth `3-5` `std=0.7349` | depth `6-15` `std=0.9751` | depth `16+` `std=1.1816, p99=4.2305`
  - `RidgeRank (0.60*tr + 0.40*ar)`: depth `1` `std=0.7601, p99=2.4642` vs depth `16+` `std=1.0616, p99=3.8021` (`1.40x` std / `+1.34` p99 inflation)
  - `var_preserve (beta=0.45)`: depth `1` `std=0.8862, p99=2.8829` vs depth `16+` `std=1.1226, p99=4.0017` (`1.27x` std / `+1.12` p99 inflation)
- **Exact fix:** (1) Normalize `ar_scores` by empirical depth-binned (or `n_other`-conditioned) standard deviation `sigma_ar(n_other)` BEFORE `variance_preserve` combination so every depth bucket shares exact unit variance. (2) Pass the variance-preserved `s1_loo` (not raw `s1_ar`) as the input view to `RidgeRank` and Wave 2A's `ReliabilityGaussianPoEGater`.

### [HIGH] W1-BUG-3: `FEASE` (`fease_gamma > 0`, `l3ae_support_c0 == 0.0`) Leaks Held-Out Audio Into `G_t` and `svd_target`
- **Location:** `src/eigenrhythm/bench/external_lb_cf.py:924-930`
- **Math & mechanism:** `F_np[~allow_track] = 0.0` is only applied inside `if l3ae_support_c0 > 0.0:` via `sup_w[~allow_track] = 0.0`. When `fease_gamma > 0.0` and `l3ae_support_c0 == 0.0`, held-out tracks' raw audio features remain nonzero in `aud_t`, enter `G_t += fease_gamma * (aud_t @ aud_t.T)`, and perturb `P_t = (G_t + lam * I)^{-1}` across all training tracks! (Wave 1's own scripts used `l3ae_support_c0 = 15.0` and escaped this path, but the library function itself violates its zero-leakage docstring guarantee.)
- **Live repro output:** Corrupting held-out artists' audio with `fease_gamma=0.25, l3ae_support_c0=0.0` yields `svd_target max_diff = 1.2942` (vs `0.0` when `l3ae_support_c0 = 5.0`).
- **Executable test:** `test_bug_fease_c0_zero_leaks_held_artist_audio` (`xfail(strict=True)`).
- **Exact fix:** Move `F_np = F_np.copy(); F_np[~allow_track] = 0.0` unconditionally right after `F_np = np.asarray(audio_side_features, dtype=np.float32)`.

### [HIGH] W1-BUG-4: 5-Fold Audit Omits `exclude_artist_ids` on Audio `P_eb` and `G_pop` (`+0.00210` Leak)
- **Location:** `src/eigenrhythm/bench/phase8_wave1.py:786, 792` (`bench_p6`) and `src/eigenrhythm/bench/phase8_wave1.py:1238, 1244` (`ug1k`)
- **Mechanism:** `pm_fi` and `bgm_fi` only exclude `excl_a` for `cf_s`/`cf_ind`, reusing full-catalog `precs_deb[mu_s..clap2_s]` and `gpop_main[mu_s..clap2_s]` fitted on all external LB listens including held-out artists. (Also `glop_model`/`ug_glop` were trained on 50% warm full-catalog features.)
- **Live repro output (`bench_p6` fold 0, `n = 992`):** `0.05977` (unexcluded) vs `0.05766` (strictly excluded), **`+0.00210` inflation**.
- **Exact fix:** Fit `pm_fi[k]` with `exclude_artist_ids=excl_a` and `bgm_fi[k]` with `allow_mask=allow_fi` for all 6 views (`cf_s, cf_ind, mu_s, mu_m, mert_s, clap2_s`).

### [HIGH] W1-BUG-5: `Spherical Steering` (`A05d`) Veto-AUC Confound + Track-Level Artist Leakage (73.7%)
- **Location:** `src/eigenrhythm/bench/phase8_wave1.py:1514-1556`
- **Summary:** Detailed in Section 2.3. Track-level random 5-fold puts 137/186 (`73.7%`) validation skips in the same artist as training skips, and `W_pos`'s inverted baseline (`0.4336`) causes unlabeled steering away from all post-cutoff tracks to jump `+0.0927` (`0.4336 -> 0.5263`).
- **Exact fix:** (1) Use artist-grouped 5-fold CV for `veto/skip-vs-play`. (2) Always report unlabeled post-cutoff steering (`steer_all_unlabeled`) and `-W_pos` as mandatory control baselines alongside `Spherical Steering` whenever baseline AUC `< 0.50`.

### [FALSE-KILL] W1-FK-1: `A02b` (1.5-Entmax) Sabotaged by Non-Fenchel-Young NLL Loss (`69%-99.5%` Dead Gradients)
- **Location:** `src/eigenrhythm/model/phase8_wave1.py:653-658`
- **Math & mechanism:** Wave 1 computed `loss_nce = -log(_entmax15(inf_logits).diagonal().clamp(min=1e-6))`. Because 1.5-entmax produces exact sparse zeros AND exact ones (`k_star = 1`):
  - Whenever a hard positive falls outside the sparse support (`p_diag == 0`), `.clamp(min=1e-6)` has **exact zero gradient**.
  - Whenever a moderate positive is the sole support element (`k_star = 1`, `p_diag = 1.0`), `p / p.sum() == 1.0` identically, ALSO giving **exact zero gradient**!
- **Live repro output (`B = 384`, `scale = 14.0`):**
  - `pos_cos = 0.05`: `69.3%` `p_diag == 0`, **`69.3%` exact zero gradient**
  - `pos_cos = 0.15`: `8.6%` `p_diag == 0`, **`9.4%` exact zero gradient**
  - `pos_cos = 0.25`: `0.0%` `p_diag == 0`, **`20.1%` exact zero gradient** (`k_star = 1`)
  - `pos_cos = 0.40`: `0.0%` `p_diag == 0`, **`99.5%` exact zero gradient** (`k_star = 1`!)
- **Executable test:** `test_bug_a02b_entmax15_nll_dead_gradients` (`xfail(strict=True)`).
- **Exact fix:** Replace `-log(p_diag)` with the exact 1.5-entmax **Fenchel-Young loss** `L_FY(z, y) = 0.5 * (p * (z - tau)).sum(-1) + ...` via custom autograd whose backward is simply `grad_z = p - e_y` (strictly non-zero whenever `p_y < 1.0`, zero only at exact margin satisfaction), and re-ablate `A02b` before trusting the KILL verdict.

### [FALSE-KILL] W1-FK-2: `A28b` (`XViewRank`) Sabotaged by Cell-0 Positive-Only Sampling Bias (`80%` Negative Bonuses Even Under Null)
- **Location:** `src/eigenrhythm/model/phase8_wave1.py:814, 826-875`
- **Math & mechanism:** `XViewRankFuser.fit` samples negatives ONLY from `top_p` (top-400 of `avg_sc`, which lie in non-zero overlap cells `c > 0`), while forcing ALL positives `tgts` into `sel` (including positives outside top-400 that land in cell `c == 0`). Consequently, cell `0` is dominated by forced positives, inflating `bonus[0]`. Subtracting `bonus[0]` on line 875 (`bonus = np.clip(bonus - bonus[0], -0.35, 0.50)`) pushes almost all multi-view agreement cells to the `-0.35` clamp! Also `_compute_overlap_codes` thresholds over all `N` tracks including seen artists instead of `pool`.
- **Live repro output (`bench_p6` real val and shuffled-target null):**
  - Real `bench_p6` val: `overlap_bonus = [0.0, -0.35, -0.35, +0.5, -0.35, -0.35, -0.35, +0.5, -0.35, -0.35, -0.35, +0.5, -0.35, -0.35, -0.35, -0.35]` (**80% of non-zero cells hit `-0.35`**, including cell `15` where all 4 views agree!)
  - Shuffled-target null: `overlap_bonus = [0.0, -0.35, -0.35, ..., -0.35]` (**100% of non-zero cells hit `-0.35` on pure noise!**)
- **Executable test:** `test_bug_a28b_xviewrank_cell0_sampling_bias_under_null` (`xfail(strict=True)`).
- **Exact fix:** Compute overlap codes strictly inside `pool` (masking seen artists to `-inf`), and fit overlap bonuses over an **unbiased pool sample** (either all pool items or uniform negative sampling across cell `0` and cells `1..15` with exact Horvitz-Thompson cell weights, never forcing missed positives into an empty negative cell `0`), then re-test `A28b`.

### [MEDIUM] W1-BUG-6: `A04b` (`decoupled_within_artist_pick`) 2-Track Artist Z-Score Degeneracy
- **Location:** `src/eigenrhythm/model/phase8_wave1.py:2091-2097`
- **Math & mechanism:** Z-scoring any 2 distinct scalars `[a, b]` produces `[+1, -1]`. Thus for any 2-track artist in the candidate pool (which is the majority of multi-track artists in `ug1k`, where `max = 2` tracks/artist!), `comb = (1 - w_a) * d_z + w_a * a_z` has strictly the same sign as `d_z` for **every `w_a < 0.50`** (`0.15, 0.20, 0.25, 0.35` are exact mathematical no-ops!).
- **Live repro output:** With `disc = [10.0, 9.9]` and `pure_aud = [-5.0, +5.0]`, picked track index for `w_within_audio = (0.0, 0.35, 0.49, 0.51)` is `[0, 0, 0, 1]`.
- **Executable test:** `test_bug_a04b_within_artist_two_track_zscore_degeneracy` (`xfail(strict=True)`).
- **Exact fix:** Use global-pool z-scores `discovery_scores` and `pure_audio_scores` (already on matched z-scale across candidates) rather than per-artist 2-element z-scoring!

### [MEDIUM] W1-BUG-7: `a08_diagnostics.json` Stale Artifact & `BENCHMARK_PHASE8_WAVE1.md` Reporting Discrepancies
- `data/phase8_wave1/a08_diagnostics.json` still holds pre-self-masking DBSN stats (`antihub_pct = 18.99%`), whereas live `AnchorBankDBSN` with self-masking matches the report cleanly (`stems_w`: `k10_skew 13.07 -> 2.57`, `max_hub 340 -> 87`, `antihub 0.83% -> 0.18%`; `omar_w`: `k10_skew 4.10 -> 1.49`, `antihub 9.90% -> 0.85%`).
- `BENCHMARK_PHASE8_WAVE1.md` reports `0.7720` instead of `0.8171` for `p6g` Stage-1 `cap=2` 5-fold ROC-AUC and omits the `100%-OOF` `bench_p6` 1k drop (`0.1439 -> 0.08851`).

---

## 4. Confirmed Bugs in Live Wave 2A Worktree (`292c5ea9`, Strictly Read-Only)

All findings below were audited strictly read-only from `/home/q/.local/share/seimei/worktrees/292c5ea9-eigenrhythm-p8-wave2-cpu/` (`src/eigenrhythm/model/phase8_wave2.py`, `src/eigenrhythm/bench/phase8_wave2.py`, `src/eigenrhythm/bench/phase8_wave2_cache.py`, `tests/test_phase8_wave2.py`) and `data/phase8_wave2/exp9_a18_kra_personal.json`.

### [CRITICAL] W2A-BUG-1: Exp 4A (`Engram`/`UltraMemV2` CF-Residual) & Exp 7 (`MeanFlow`) Leak Full-Catalog `cf_deql_s` AND Suffer Orthogonal PCA Basis Misalignment (`cos = -0.0011`)
- **Locations:** `bench/phase8_wave2.py:1129-1178` (Exp 4A), `bench/phase8_wave2.py:1621-1654, 1712-1717` (Exp 7)
- **Dual bug (BOTH False-Win Leakage AND False-Kill Misalignment):**
  1. **Target leakage:** Both Exp 4A (strict 5-fold) and Exp 7 (strict 5-fold AND Regime 6!) set `Z_tgt = p6["cf_deql_s"]` -- the **full-catalog** main DEQL embedding trained on all 10,247 tracks and all 3,956 artists (including held-out fold-0/fold-1 artists AND all 2,049 `held_r6` tracks!). Training on `Z_tgt[fit_m]` and `Z_tgt[~is_r6]` leaks held-out artists' co-occurrence geometry and PCA whitening basis into the supervised target!
  2. **Orthogonal basis misalignment (Exp 4A):** Exp 4A computes `pred = F.normalize(B_f + mem(X_f))` against `T_f = Z_tgt` where `B_f = cf_ind_f{fi}` (fold-`fi` whitened projector basis) and `Z_tgt = cf_deql_s` (a completely different PCA basis!).
- **Live repro output:**
  - `cos(cf_ind_f0, cf_deql_s)`: **`mean = -0.0011, std = 0.0452, abs_mean = 0.0357`** (literally orthogonal!)
  - `cos(cf_ind_main, cf_deql_s)`: **`mean = +0.0010, std = 0.0462, abs_mean = 0.0367`**
  - Thus `B_f + mem(X_f) -> Z_tgt` forces `mem` to undo `B_f` and learn an arbitrary 512x512 orthogonal rotation from scratch!
- **Exact fix:** (1) Compute strictly fold-clean `Z_tgt_f{fi}` (`exclude_artist_ids=excl_a`) and R6-clean `Z_tgt_r6` (`exclude_track_ids=held_r6_set`). (2) In Exp 4A, fit an orthogonal Procrustes alignment `R = U V^T` (`SVD(B_f[fit_m]^T @ Z_tgt_f[fit_m])`) strictly on `fit_m` so `B_f @ R` and `Z_tgt_f` live in the exact same coordinate frame before predicting the residual!

### [CRITICAL / FALSE-KILL] W2A-FK-1: `SimFSQEngramCFResidual` Suffers 98.4% Codebook Collapse (`1.59%` Active Slots)
- **Location:** `model/phase8_wave2.py:907, 935, 952-960`
- **Math & mechanism:**
  1. `fsq_levels = (4, 4, 4, 4)` produces at most `4^4 = 256` distinct integer codes (`code in [0..255]`), yet `n_slots = 1024` (or `2048`). Regardless of `head_primes`, **75% (at 1024) to 87.5% (at 2048) of memory slots are mathematically unreachable dead parameters!**
  2. Worse, for Exp 4A's unit-norm 448-d `X_aud`, `z = x @ Q` (orthonormal columns) has `std(z) = 1 / sqrt(448) = 0.0470`. Dividing by `temp = 0.25` gives `std(z/temp) = 0.188`, so `scaled = 0.5 * (tanh(z/0.25) + 1) * 3` clusters tightly in `[1.2, 1.8]` and rounds almost exclusively to `{1, 2}` per bit -> **`2^4 = 16` active slots out of 1,024 (`1.59%` utilization!!)**.
  3. Notice contrast with `UltraMemV2ResMemCFResidual` (`1024/1024 = 100.0%` top-1 active slots at init). Comparing collapsed 16-slot Engram vs 1024-slot UltraMemV2 is a textbook **false-kill**.
- **Live repro output (`bench_p6` real data):**
  - `[EXP4A] SimFSQEngramCFResidual(1024 slots, 448-d unit audio)`: `std(z) = 0.0470`, active slots/head = **`[16, 17, 16, 16]` (`1.59%` of 1024!)**
  - `[EXP4B] Stage2MemoryRanker(engram, 1024 slots, LN 43-d)`: `std(z) = 0.9502`, active slots/head = **`[203, 195, 200, 253]` (`20.78%` of 1024!)**
  - `[EXP4A] UltraMemV2(1024 slots, init)`: `top1_active = 1024/1024 (100.0%)`, `top8_active = 1024/1024 (100.0%)`
- **Exact fix:** (1) Scale projections by `sqrt(in_dim)` (or apply `LayerNorm(in_dim)` / per-bit RMS normalization) before `tanh(z / temp)` with `temp = 1.0`. (2) Match `prod(fsq_levels)` to `n_slots` (e.g., `(4, 4, 4, 4, 4)` = `1024` or `(4, 4, 4, 4, 2)` = `512` for 512/1024 slots) so `>85%` of slots are actively utilized!

### [HIGH / FALSE-KILL] W2A-FK-2: `MeanFlowDiffCold` Collapses All `M = 4` Hypotheses to the Conditional Mean (`cos = 0.8769`)
- **Location:** `model/phase8_wave2.py:1579-1597`, `model/phase8_wave2.py:1516-1530`
- **Math & mechanism:** On 50% of training rows (`is_1step`: `t = 1, r = 0`), `z_t = eps` is pure Gaussian noise independent of `x1`, and `cos_loss = 1 - <model(eps, 1, 0, cb), x1>`. The Bayes-optimal minimizer of `E_eps[1 - <f(eps, c), x1>]` is the deterministic mean `E[x1 | c] / ||E[x1 | c]||`, **completely ignoring `eps`**! Furthermore, `cons_loss` matches `model(eps, 1, 0, cb)` to `model(x1, 0, 0, cb)` (which also pushes `t=1` toward the single point `x1` without a proper MeanFlow JVP velocity identity `u(z_t, r, t) = v(z_t, t) - (t - r) d/dt u`).
- **Live repro output:** After 25 epochs on `bench_p6`, pairwise cosine across `M = 4` orthogonal latent seeds = `[0.8670, 0.8634, 0.9010, 0.8576, 0.8777, 0.8946]` (**mean = `0.8769`**, heading to `1.0`!).
- **Exact fix:** Either train true 1-step MeanFlow via JVP velocity matching (`v_target = x1 - eps`, `u_tgt = v_t - (t - r) * du/dt` via `torch.func.jvp`) OR train a proper conditional flow ODE (`v_theta(z_t, t, c) -> x1 - eps`) with 4-step Heun/Euler sampling (`<1 ms` CPU for 4 steps!) so distinct orthogonal `eps` seeds map to genuinely diverse posterior modes (`pairwise cos ~ 0.3..0.6`).

### [HIGH] W2A-BUG-2: `KRA` (`solve_kra_temporal_ridge`) Omits `* eff_n` on `bg_gram` AND Collapses `14,487` Plays to `eff_n = 70.65`
- **Location:** `model/phase8_wave2.py:2078-2109`, `bench/phase8_wave2.py:2176-2185`
- **Math & mechanism:**
  1. **Missing `* eff_n` on `bg_gram` (line 2107):** `unified_v3.py` uses `(bg * L) * G_all` where `sum(wr) == L`. `solve_kra_temporal_ridge` scales `eff_w` to sum to `eff_n`, then adds `float(bg) * bg_gram` WITHOUT multiplying by `eff_n` (background regularization is `eff_n`-fold weaker than Wave 1!).
  2. **Per-event `shift_pen` wipes out `half_life_days` (line 2078):** `shift_pen = sg * max(0, 0.5 - cos_prev)` fires on almost every track transition (`~0.3-0.5` per event!). Over `T = 14,487` plays, `cum_log` decays exponentially per play, collapsing `eff_n` to `70.65` (`0.49%` of history) regardless of `half_life_days`.
  3. **Live repro output (`data/library.db` `mode=ro`, `T = 14,487` pre-cutoff plays):**
     - `KRA(hl=7.0, sg=1.20)`: `eff_n = 70.65`, last-10-events weight share = **`29.6%`** (`pre_cut_auc = 0.61100`)
     - `KRA(hl=1,000,000.0, sg=1.20)`: `eff_n = 78.93`, last-10-events weight share = **`27.7%`** (`pre_cut_auc = 0.61093` -- identical to 7-day half-life!)
     - `KRA(hl=30.0, sg=0.00)`: `eff_n = 9,848.24`, last-10-events weight share = `0.2%`
     - Directly explains why `exp9_a18_kra_personal.json` crashed `artist/local` NDCG@20 from **`0.4558 -> 0.2812` (`-38.3%`)**! Also `exp9` inherits Wave 1's track-level `Spherical Steering` veto split (`veto_skip_auc = 0.6546`).
- **Exact fix:** (1) Multiply `bg_gram` by `max(eff_n, 4.0)`. (2) Apply `shift_forget_gamma` only on **session/day-level centroid shifts** (not per-track transitions!) or clamp `shift_pen` to genuine regime shifts (`cos_prev < 0.15` on 20-track rolling windows) with a long-term anchor floor (`0.25 * w_static + 0.75 * w_kra`).

### [HIGH] W2A-BUG-3: `Taste2LoRA` `ug1k` R6 Leaks Full-Catalog `cf_deql_s`, Plus Inherited Wave-1 Leaks Across Exp 1, 2, 4B, 5, 6, 8
- **`bench/phase8_wave2.py:1565`:** `uhs_r = _build_hist_stats_coord_free(..., em_ug_m, ...)` passes `em_ug_m` (`cf_deql_s`, full catalog!) instead of `cf_r6_deql_s` on `ug1k` Regime 6! (Fix: load `cf_r6_deql_s` in `_load_ug1k_ctx` and pass `em_ug_r6`.)
- **`model/phase8_wave2.py:349-356`:** `train_stage2_ranker` imports `WAVE1_CF_FEATURE_INDICES`, inheriting W1-BUG-1 (unmasked `post_t_stat_z` `corr = 0.9997` and `stage1_gap_top1`) across Exp 1, 4B, 5, 6, and 8!
- **`bench/phase8_wave2_cache.py:476, 482, 858, 864`:** Inherits W1-BUG-4 (unexcluded audio `P_eb` and `G_pop` in 5-fold caches).
- **`bench/phase8_wave2.py:763-771, 852-863` (Exp 2 Soft PoE):** Feeds raw unnormalized `s1_ar`/`c_ar` (`2.32x` depth std inflation, W1-BUG-2) as a separate PoE view, and `Broken-Q` (`model/phase8_wave2.py:592-595`) shuffles `u_ctx` and `i_ctx` while leaving `agree_scale * disagree` unshuffled.

### [MEDIUM] W2A-BUG-4: `PolyNSD` Monomial Filter & `MoiraiQuantileGloP` Sparse-Target Pinball Collapse
- **`PolyNSDSheafDiffusion.diffuse_scores` (`model/phase8_wave2.py:880-884`):** Comment states Chebyshev recurrence `T_k(P) X = 2 P T_{k-1} - T_{k-2}`, but code computes plain monomial powers `T_next = self.P_combined @ T_cur` (`T_prev` is unused). Replace with `T_next = 2.0 * (self.P_combined @ T_cur) - T_prev` if Chebyshev bandpass filtering is intended.
- **`MoiraiQuantileGloP` (`model/phase8_wave2.py:1895-1913`):** Pinball loss targets `y_tgt = zscore(yb)`. With `~2%` positive rate inside Top-500, `q10..q90` of `y_tgt` all equal the negative class value (`~-0.14`), collapsing quantile spreads toward zero.
- **`DealRank16x32Ranker` (`model/phase8_wave2.py:1751`):** `.clamp(max=K - 1)` is safe for `K = 500`, but for `K < 32` padded slots can collide onto index `K - 1` during `scatter_add_`.

---

## 5. Live Mechanical Invariant Test Summary

All tests were executed live on CPU (`.venv/bin/python`) and Wave-1 invariants are codified in `tests/test_wave1_wave2a_invariants.py`:

| Test | Target | Live Result | Verdict |
|---|---|---|---|
| Zero-leakage invariance (corrupt held-out artists) | `DEQL`+`L^3AE(c0=5)`+`ArtGraph`, `P_eb`, `G_pop`, `InductiveLowRankCFProjector` | `max_diff = 0.0` (`<1e-4` float32 SVD ULP) | **PASS** |
| Zero-leakage invariance (corrupt held-out audio) | `FEASE` (`fease_gamma=0.25, l3ae_support_c0=0.0`) | `svd_target max_diff = 1.2942` | **FAIL (W1-BUG-3)** |
| Shuffled-target null test | `RidgeRank`, `GloPMLP500`, `Spherical Steering` | `RidgeRank` uniform `[0.25]*4`; `GloP` AUC `0.4533`; `Steer` AUC `0.5015 +- 0.0412` | **PASS** |
| Shuffled-target null test | `XViewRank` (`A28b`) `overlap_bonus` | All 15 non-zero cells hit **`-0.35`** on pure noise! | **FAIL (W1-FK-2)** |
| 1-batch overfit & gradient health (25 steps) | `GloPMLP500`, `InductiveLowRankCFProjector`, `Stage2Memory(engram/ultramem)`, `STRM`, `Taste2LoRA`, `MiniTastePFN`, `MiniWHALE`, `DealRank16x32`, `MoiraiQuantileGloP` | All 9 neural modules drop loss `+0.38..+0.99` with **`0` zero-grad tensors** at step 2 | **PASS** |
| Gradient health | `A02b` (`1.5-Entmax` NLL) | **`69.3%` (`cos=0.05`) to `99.5%` (`cos=0.40`) exact zero gradients** | **FAIL (W1-FK-1)** |
| Codebook utilization | `SimFSQEngramCFResidual` vs `UltraMemV2ResMemCFResidual` (`1024` slots) | Engram **`1.59%`** (Exp 4A) / **`20.78%`** (Exp 4B) vs UltraMemV2 **`100.0%`** | **FAIL (W2A-FK-1)** |
| Multi-hypothesis diversity | `MeanFlowDiffCold` (`M = 4` seeds) | Pairwise cosine = **`0.8769`** (mode collapse) | **FAIL (W2A-FK-2)** |
| Basis alignment | `Exp 4A` (`cf_ind_f0` vs `cf_deql_s`) | `cos = -0.0011 +- 0.0452` (orthogonal frames) | **FAIL (W2A-BUG-1)** |

---

## 6. Recommended Priority Fix Queue Before Wave 3

1. **P0 (Before trusting Wave 2A bake-offs):** Fix `W2A-BUG-1` (fold/R6-clean `Z_tgt` + Procrustes alignment in Exp 4A/7), `W2A-FK-1` (SimFSQ input norm scaling + 1024-code levels), `W2A-FK-2` (proper flow/MeanFlow JVP in Exp 7), `W2A-BUG-2` (KRA `* eff_n` + session-level shift decay), and `W2A-BUG-3` (`Taste2LoRA` `ug1k` R6 `cf_r6_deql_s` + full CF-dropout mask).
2. **P1 (Clean Wave 1 `master`):** Fix `W1-BUG-1` (expand `WAVE1_CF_FEATURE_INDICES` to mask cols `2, 9, 25, 26, 42`), `W1-BUG-2` (depth-conditioned `sigma_ar(n_other)` normalization before LOO fusion and Stage-1 `RidgeRank`/PoE), `W1-BUG-3` (unconditional `F_np[~allow_track] = 0.0`), `W1-BUG-4` (exclude `excl_a` from audio `P_eb`/`G_pop` in 5-fold), and `W1-BUG-5` (artist-grouped 5-fold + unlabeled-steer control for personal veto).
3. **P2 (Re-test false kills cheaply):** Re-ablate `A02b` with true Fenchel-Young 1.5-Entmax loss, `A28b` with unbiased cell-0 sampling, and `A04b` with global-pool z-scores for 2-track artists.
