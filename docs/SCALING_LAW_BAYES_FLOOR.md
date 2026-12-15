# Chinchilla (N, D) Scaling Grid & Bayes Floor `L_inf` (`#578` Part 3)

**Date:** 2026-12-15
**Branch:** `feat/w3-scaling-grid`
**Raw JSON:** `data/scaling_grid/scaling_law_bayes_floor.json` (mirrored on HF at `hisamiii/eigenrhythm-cache/wave3_scaling_grid/`)
**Chart:** [`docs/charts/scaling_law_bayes_floor.svg`](charts/scaling_law_bayes_floor.svg)
**Fitter:** `src/eigenrhythm/bench/eval_harness.py::fit_chinchilla_bayes_floor` via `scripts/fit_scaling_grid_bayes_floor.py`

## 1. Executive Summary

We trained and evaluated an orthogonal 12-cell Chinchilla scaling grid (`3 model tiers x 4 nested data fractions`, `log_nd_corr = 0.0`, `dof = 7`) of `EncoderV2Base` on Colab H100 (`eigenrhythm-t1`), then evaluated all 12 checkpoints on the frozen `bench_p6` cold-start user taste benchmark (`1,000` test users, `600` disjoint val users for temperature calibration, `uniform_bits = 13.2255`, `pop_bits = 12.1877`).

Every single row and column across all 12 cells is **strictly monotonic** in all three primary metrics (held-out Stage-1 distillation loss, downstream Pure Audio `0%-CF` `bits_per_play`, and downstream `S1+CF` `bits_per_play`).

**Headline findings:**

1. **Pure Audio (`0%-CF`) Bayes floor (`R^2 = 0.9856`, `RMSE = 0.00933` bpp):**
   - `L_inf = 11.8128` bpp (`95% CI [0.0000, 12.1863]`), `alpha = 0.248 [0.003, 1.013]`, `beta = 0.167 [0.006, 0.566]`.
   - Production `encoder_v2_base` (`125.0M` serving params, `106,266` Stage-1 tracks, `12.3743` bpp, `0.8511` bits saved vs uniform) achieves **`60.25%` of Bayes optimal** (`95% CI [6.4%, 81.9%]`), leaving **`0.5616` bits/play** of reducible audio headroom above `L_inf`.
   - Bottleneck at `(125M, 106.3k)`: **`data_limited` (`74.5%` data excess vs `25.5%` parameter excess)**. Doubling Stage-1 audio data yields **`0.0461` bpp** vs **`0.0228` bpp** for doubling parameters (**2.02x higher return from data**). Empirically at `D = 100%`, scaling `125M -> 284M` (`2.27x` params) gains only `0.0118` bpp (`12.3677 -> 12.3559`), while `50% -> 100%` data at `125M` gains `0.0626` bpp (`12.4303 -> 12.3677`).
   - Pure Audio `0%-CF` is already step-converged at the grid's 100% data budget: `scale_125m_d1000` (`3,500` Stage-1 steps, `12.3677` bpp) matches production `encoder_v2_base` (`20,000` Stage-1 steps, `12.3743` bpp, delta `-0.0066` bpp).

2. **Multi-Head Cold (`S1+CF`) scaling (`R^2 = 0.9972`, `RMSE = 0.00460` bpp):**
   - Unconstrained fit hits the lower entropy boundary: `L_inf = 0.0000` bpp (`95% CI [0.0000, 11.6329]`), `alpha = 0.203 [0.044, 0.484]`, `beta = 0.005 [0.005, 0.273]`.
   - **Why `L_inf` is not yet bounded away from zero on `S1+CF`:** while parameter scaling exhibits clean diminishing returns (`alpha = 0.203`; across the four `D` slices `25M -> 125M` saves `0.118-0.132` bpp, mean `0.124`, vs `125M -> 284M` saving `0.038-0.060` bpp, mean `0.049`), Stage-1 data scaling in `S1+CF` is **still log-linear with zero concavity up to `106,266` tracks** (`-0.030` to `-0.055` bpp per doubling of `D` across all three model tiers).
   - At the 95% CI upper bound (`L_inf <= 11.6329` bpp at the 1,000-step Stage-2 schedule), grid `125m_d1000` (`12.2389` bpp) is at **`<= 61.9%`** of Bayes optimal (unconstrained point `7.46%`) and production `encoder_v2_base` S1+CF (`11.9832` bpp, `6,000` Stage-2 steps) is at **`<= 78.0%`** vs the grid upper bound (`<= 67.2%` after subtracting the measured `0.2557` bpp 1k->6k Stage-2 step-convergence delta).
   - Under a physical Chinchilla curvature prior (`beta >= 0.15`, `R^2 = 0.9959`, `RMSE = 0.00558`), `S1+CF` gives `L_inf = 11.5849 [9.4504, 11.8049]` at `1,000` Stage-2 steps (`~11.33` bpp step-calibrated to `6,000` Stage-2 steps).

3. **Held-out Stage-1 distillation loss (`1,822` held-out tracks):**
   - Total `val_loss_total` (`R^2 = 0.9785`, `RMSE = 0.1125`): `L_inf = 2.8651 [0.0000, 5.1923]`, `alpha = 0.253`, `beta = 0.418`, `balanced` (`54.7%` param / `45.3%` data), driven by frame-level `mix_omar` + `stem_omar` reconstruction weight.
   - All three song-level semantic teacher heads are **strongly data-limited** (`R^2 = 0.982 - 0.994`): `MuQ-MuLan` (`85.2%` data excess), `CLAP2` (`80.4%` data excess), and `MERT` (`93.7%` data excess), explaining why downstream `bench_p6` Pure Audio (`74.5%` data excess) is data-limited.

4. **Strategic takeaway for Wave 4:**
   - Do **not** scale `EncoderV2` parameters beyond `125M` on the current `106k`-track Stage-1 audio corpus; `284M` buys only `0.012` bpp in Pure Audio (`0.038` bpp in `S1+CF`) at `2.27x` serving size.
   - Highest-ROI lever is **expanding Stage-1 clean audio + teacher corpus size (`2x - 4x` beyond `106k` tracks)** and **scaling Stage-2 CF supervision/steps** (`1k -> 6k` Stage-2 steps alone cuts `0.2557` bpp at fixed `125M` / `106k`).

---

## 2. Experimental Protocol & Integrity Gates

- **Grid design:** 3 `EncoderV2Base` presets (`25m`: `24,846,210` serving / `30,384,770` total params; `125m`: `125,025,302` serving / `132,923,926` total; `250m`: `283,956,658` serving / `293,428,658` total) crossed with 4 deterministic nested subsets of the Wave-3 clean Stage-1 train pool (`12.5%` = `13,283`, `25%` = `26,566`, `50%` = `53,133`, `100%` = `106,266` tracks), evaluated on the exact same untouched `1,822`-track Stage-1 validation split.
- **Step schedule:** Stage-1 steps scaled by `steps_scale = 0.35` times `sqrt(data_fraction)` (`742..2100` at `25m`, `1237..3500` at `125m`, `1485..4200` at `250m`; microbatch `256` for `25m`/`125m`, `128` for `250m`). Stage-2 CF alignment held fixed at `1,000` steps across all 12 cells on the `23,307`-track Stage-2 pack with frozen Stage-1 trunk (`stage2_invariance_max_diff = 0.0` on every cell).
- **Preflight & leakage gates:** All `12/12` cells passed `preflight_report.json` (`passed = true`), zero artist/title overlaps against `wave3_blocklist.json` + `wave3_vocal_boost_blocklist.json` (`0 / 108,088` overlaps on all 12 cells), and neural health dead-gradient fractions `0.18% - 0.27%` (strictly `< 5%`).
- **Downstream `bench_p6` evaluation:** Local AMD Radeon 8060S (`gfx1151`, `.venv-rocm`, `bf16`) reusing a single deterministic `p6_fe_mmap` frontend cache across all `10,247` active `bench_p6` tracks (`3` chunks/track). Temperature `tau` calibrated strictly on `600` disjoint validation users (`zero_overlap_verified = true`), scored on `1,000` held-out test users (`uniform_bits = 13.22548`, `pop_bits = 12.18772`, `seed = 7`, `cap = 2`).
- **Compute & session hygiene:** Total 12-cell GPU training wall time on H100 (`eigenrhythm-t1`) was `97.2` min (`67.2` min Stage 1 + `30.0` min Stage 2). Account balance moved from `1,933.27` CU (pre-grid) to `1,834.26` CU after terminating `eigenrhythm-t1` (`99.01` total account CU delta across all 13 runs + downloads, including `~8.7` CU from an unrelated concurrent `[?]` L4 session, so `~90.3` CU attributable to `eigenrhythm-t1`). Verified `colab status` = `[colab] No active sessions.` (zero `eigenrhythm-*` VMs running).

---

## 3. Full 12-Cell `(N, D)` Measurement Table

| cell_id | N_serving | D_train_s1 | S1 steps | S1 val_loss | PA 0%-CF bpp | PA NDCG@20 | PA AUC | S1+CF bpp | S1+CF NDCG@20 | S1+CF AUC | S1+CF vs pop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale_25m_d0125` | 24.85M | 13,283 | 742 | 7.9753 | 12.60520 | 0.0290 | 0.7499 | 12.49935 | 0.0280 | 0.7679 | -0.3116 |
| `scale_25m_d0250` | 24.85M | 26,566 | 1,050 | 7.3873 | 12.56318 | 0.0291 | 0.7562 | 12.44939 | 0.0290 | 0.7753 | -0.2617 |
| `scale_25m_d0500` | 24.85M | 53,133 | 1,485 | 6.6980 | 12.51133 | 0.0308 | 0.7645 | 12.41970 | 0.0301 | 0.7774 | -0.2320 |
| `scale_25m_d1000` | 24.85M | 106,266 | 2,100 | 6.0806 | 12.45759 | 0.0334 | 0.7729 | 12.37095 | 0.0325 | 0.7836 | -0.1832 |
| `scale_125m_d0125` | 125.03M | 13,283 | 1,237 | 7.3004 | 12.56984 | 0.0301 | 0.7528 | 12.37904 | 0.0337 | 0.7814 | -0.1913 |
| `scale_125m_d0250` | 125.03M | 26,566 | 1,750 | 6.5042 | 12.48473 | 0.0342 | 0.7661 | 12.33144 | 0.0343 | 0.7872 | -0.1437 |
| `scale_125m_d0500` | 125.03M | 53,133 | 2,475 | 5.8078 | 12.43025 | 0.0360 | 0.7751 | 12.29442 | 0.0372 | 0.7929 | -0.1067 |
| `scale_125m_d1000` | 125.03M | 106,266 | 3,500 | 5.5484 | 12.36769 | 0.0403 | 0.7831 | 12.23893 | 0.0378 | 0.7987 | -0.0512 |
| `scale_250m_d0125` | 283.96M | 13,283 | 1,485 | 6.9099 | 12.53195 | 0.0302 | 0.7594 | 12.31913 | 0.0333 | 0.7901 | -0.1314 |
| `scale_250m_d0250` | 283.96M | 26,566 | 2,100 | 6.1540 | 12.46216 | 0.0331 | 0.7710 | 12.28534 | 0.0345 | 0.7922 | -0.0976 |
| `scale_250m_d0500` | 283.96M | 53,133 | 2,970 | 5.7374 | 12.39619 | 0.0361 | 0.7816 | 12.24305 | 0.0389 | 0.7993 | -0.0553 |
| `scale_250m_d1000` | 283.96M | 106,266 | 4,200 | 5.4977 | 12.35585 | 0.0390 | 0.7867 | 12.20052 | 0.0411 | 0.8026 | -0.0128 |
| *ref* `25m_d0125_full` | 24.85M | 13,283 | 2,121 / 2k S2 | 7.1424 | 12.55671 | 0.0297 | 0.7561 | 12.35196 | 0.0349 | 0.7847 | -0.1642 |
| *prod* `encoder_v2_base` | 125.03M | 106,266 | 20k / 6k S2 | n/a | 12.37434 | 0.0393 | 0.7796 | 11.98320 | 0.0541 | 0.8234 | +0.2045 |
| *prod* `v2_base STRM S2` | 125.03M | 106,266 | 20k / 6k S2 | n/a | n/a | n/a | n/a | 11.58139 | 0.1172 | 0.8511 | +0.6063 |

*(All 12 grid cells used `1,000` Stage-2 steps; `ref_scale_25m_d0125_full` used `2,000` Stage-2 steps; `prod encoder_v2_base` used `20,000` Stage-1 + `6,000` Stage-2 steps.)*

---

## 4. Chinchilla `L(N, D) = L_inf + A N^-alpha + B D^-beta` Fits & Bootstrap CIs

Fitted via `eval_harness.fit_chinchilla_bayes_floor` (`huber_delta = 0.05`, `n_restarts = 32`, `n_boot = 500`, `ci_level = 0.95`, `seed = 7`, `N = N_params_serving`, `D = n_train_s1`).

| target metric | L_inf [95% CI] | alpha [95% CI] | beta [95% CI] | R^2 | RMSE | bottleneck @ (125M, 106k) | gain 2xN | gain 2xD |
|---|---|---|---|---:|---:|---|---:|---:|
| Stage-1 `val_loss_total` | `2.8651 [0.0000, 5.1923]` | `0.253 [0.070, 5.000]` | `0.418 [0.138, 1.114]` | 0.9785 | 0.11249 | balanced (54.7% N / 45.3% D) | 0.2359 | 0.3061 |
| Stage-1 `val_loss_mulan` | `0.0122 [0.0000, 0.1112]` | `0.730` | `0.296` | 0.9919 | 0.00469 | **data_limited** (85.2% D) | 0.0095 | 0.0254 |
| Stage-1 `val_loss_clap2` | `0.0885 [0.0000, 0.1414]` | `0.809` | `0.356` | 0.9937 | 0.00353 | **data_limited** (80.4% D) | 0.0087 | 0.0182 |
| Stage-1 `val_loss_mert` | `0.0788 [0.0000, 0.1416]` | `1.626` | `0.371` | 0.9816 | 0.00621 | **data_limited** (93.7% D) | 0.0034 | 0.0170 |
| **`bench_p6` Pure Audio (0%-CF)** | **`11.8128 [0.0000, 12.1863]`** | **`0.248 [0.003, 1.013]`** | **`0.167 [0.006, 0.566]`** | **0.9856** | **0.00933** | **`data_limited` (74.5% D)** | **0.0228** | **0.0461** |
| **`bench_p6` S1+CF (unconstrained)** | **`0.0000 [0.0000, 11.6329]`** | **`0.203 [0.044, 0.484]`** | **`0.005 [0.005, 0.273]`** | **0.9972** | **0.00460** | **`data_limited` (97.4% D)** | **0.0419** | **0.0420** |
| *diag* `bench_p6` S1+CF (`beta >= 0.15`) | `11.5849 [9.4504, 11.8049]` | `0.203` | `0.150` | 0.9959 | 0.00558 | balanced (47.97% N / 52.03% D) | 0.0419 | 0.0342 |

### Sensitivity to `N_total` vs `N_serving`
Replacing `N_serving` with `N_total` (including teacher-only Stage-1 projection heads) changes the fitted floor negligibly:
- Pure Audio (`0%-CF`): `L_inf = 11.8365 [0.0000, 12.1933]` vs `11.8128` (`+0.0237` bpp, `R^2 = 0.9856` unchanged).
- `S1+CF`: `L_inf = 0.0000 [0.0000, 11.7307]` vs `0.0000 [0.0000, 11.6329]` (`R^2 = 0.9972` unchanged).

---

## 5. Exact `% of Bayes Optimal` for `encoder_v2_base`

Using `pct_of_bayes_optimal = (uniform_bits - L) / (uniform_bits - L_inf)` with `uniform_bits = 13.22548` bpp:

| regime & checkpoint | measured bpp | bits saved vs uniform | L_inf reference | headroom to L_inf | % of Bayes optimal | 95% bootstrap CI |
|---|---:|---:|---:|---:|---:|---|
| **Pure Audio (0%-CF)**: `prod encoder_v2_base` | **12.37434** | **0.85114** | 11.81278 (grid) | 0.56156 | **60.25%** | **[6.4%, 81.9%]** |
| Pure Audio (0%-CF): `prod encoder_v2_base` (step-cal) | 12.37434 | 0.85114 | 11.81943 (cal) | 0.55491 | 60.53% | [6.4%, 82.4%] |
| Pure Audio (0%-CF): `scale_125m_d1000` | 12.36769 | 0.85779 | 11.81278 (grid) | 0.55491 | 60.72% | [6.5%, 82.5%] |
| Pure Audio (0%-CF): `scale_250m_d1000` | 12.35585 | 0.86963 | 11.81278 (grid) | 0.54307 | 61.56% | [6.6%, 83.7%] |
| **`S1+CF`**: `scale_125m_d1000` (1k S2) | 12.23893 | 0.98655 | 0.00000 (grid) | 12.23893 | 7.46% *(<= 61.9%)* | [7.5%, 61.9%] |
| **`S1+CF`**: `scale_250m_d1000` (1k S2) | 12.20052 | 1.02496 | 0.00000 (grid) | 12.20052 | 7.75% *(<= 64.4%)* | [7.7%, 64.4%] |
| **`S1+CF`**: `prod encoder_v2_base` (6k S2) | **11.98320** | **1.24229** | 0.00000 (grid) | 11.98320 | **9.39%** *(<= 78.0% grid / <= 67.2% cal)* | **[9.4%, 67.2%]** |
| **`STRM S2`** *(cross-head ref vs S1+CF `L_inf`)*: `prod encoder_v2_base` (6k S2) | **11.58139** | **1.64410** | 0.00000 (S1+CF cal) | 11.58139 | **12.43%** *(<= 89.0% vs S1+CF step-cal bound)* | **[12.4%, 89.0%]** |

---

## 6. Diagnostic Notes & Limitations

1. **Why Pure Audio `0%-CF` has a finite `L_inf = 11.81` while `S1+CF` hits `L_inf = 0.0`:**
   Per-doubling reductions (`dL` per `2x D`) across `12.5% -> 25% -> 50% -> 100%` show emerging curvature in Pure Audio (`125M`: `-0.085, -0.054, -0.063`; `250M`: `-0.070, -0.066, -0.040`) and strong curvature in Stage-1 `val_loss_total` (`125M`: `-0.796, -0.696, -0.259`; `250M`: `-0.756, -0.417, -0.240`), whereas `S1+CF` remains flat/accelerating in `log D` (`125M`: `-0.048, -0.037, -0.055`; `250M`: `-0.034, -0.042, -0.043`). Without a diminishing-returns bend in `D`, a 5-parameter Chinchilla curve has a flat ridge as `beta -> 0, L_inf -> 0`, so the bootstrap lower CI hits `0.0` while the 95% upper CI (`11.6329` bpp) remains tightly informative.
2. **Step-budget convergence offset:**
   Comparing `scale_25m_d0125` (`742` S1 / `1,000` S2) vs `ref_scale_25m_d0125_full` (`2,121` S1 / `2,000` S2) gives a `-0.0485` bpp step delta in Pure Audio and `-0.1474` bpp in `S1+CF`. At `(125M, 100% D)`, comparing `scale_125m_d1000` (`3,500` S1 / `1,000` S2) vs `prod encoder_v2_base` (`20,000` S1 / `6,000` S2) shows Pure Audio is already converged (`-0.0066` bpp), while Stage-2 CF alignment gains `-0.2557` bpp from `1,000 -> 6,000` steps.
3. **Why wide bootstrap CIs on `L_inf` are honest and expected:**
   With `12` points spanning `1.06` decades in `N` (`24.8M - 284.0M`) and `0.90` decades in `D` (`13.3k - 106.3k`), extrapolating to `(N, D) -> (inf, inf)` carries genuine curvature uncertainty reflected in the 500-draw bootstrap CIs. Pinning `L_inf` tighter on `S1+CF` requires at least one additional data doubling (`D >= 200k` clean tracks) and scaling Stage-2 CF supervision jointly with Stage-1.
