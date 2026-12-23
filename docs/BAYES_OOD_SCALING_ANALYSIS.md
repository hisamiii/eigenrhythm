# Bayes OOD Scaling Analysis: Path to 70-80% `pct_of_bayes_optimal` on `bench_p6`

**Date:** 2026-12-23
**Author:** cat2 (catbus mesh), requested by nekomata
**Raw JSON:** `data/scaling_grid/scaling_law_bayes_floor.json` (schema `eigenrhythm_chinchilla_bayes_floor_v1`)
**Sibling doc (full grid protocol + fit tables):** [`docs/SCALING_LAW_BAYES_FLOOR.md`](SCALING_LAW_BAYES_FLOOR.md)
**Scope:** CPU-only analysis, no training runs. All extrapolation numbers below are machine-verified against the fitted law (the law reproduces all 12 `predicted_bits_per_play` values in the JSON to <1e-6 bpp).

---

## 1. Executive Summary

1. **Current state:** best grid point `scale_250m_d1000` (283,956,658 serving params, 106,266 Stage-1 tracks) measures **12.35585 bpp = 61.56% of Bayes optimal** on `bench_p6` Pure Audio (0%-CF). Production `encoder_v2_base` (125M) is at **60.25%**. The fitted Chinchilla law says the run is **data_limited** (74.5% of excess loss is the data term; 2x data gains 0.0461 bpp vs 0.0228 bpp for 2x params).
2. **70% target (point estimate):** reachable, but only with **more data** — params alone cap out at **70.15%** even at infinite scale on the current 106,266 tracks. Required data: **~727k tracks (6.8x) at 250M**, ~403k (3.8x) at 1B, ~318k (3.0x) at 2B, ~262k (2.5x) at 4B.
3. **80% target (point estimate):** **not reachable with any identified data source.** Minimum possible is **~1.17M tracks (11x) even with infinite params**; realistically 5.0M-29.7M tracks (47x-280x) at 1B-250M params. The largest identified audio yield (~365k tracks from the #731 harvest plan) covers less than a third of the minimum.
4. **Critical caveat — the Bayes floor is barely identified:** `L_inf = 11.8128` with 95% bootstrap CI **[0.0, 12.186]**, and the current 61.56% itself carries a 95% CI of **[6.6%, 83.7%]**. Across that CI, the data required for 70% at 250M ranges from **~1.3k to ~56.7M tracks**. Every scale number in this report is conditional on the point estimate; pinning the floor is the highest-priority next step (see §7, recommendation R1).
5. **Data availability:** gdrive staging holds **raw_taste = 276.73 GB** (MLHD+ complete, MPD-1M, MusicBrainz dump, MSID-MBID mappings, ListenBrainz feedback — taste/CF raw material) and **raw_audio_731 = 543.6 GB / 98,890 tracks** (92,119 FMA-full + 6,771 Jamendo-full, verified by summing all 87 shard sidecars). The #731 harvest plan estimates a total yield of **~364,764 tracks (3.4x current)**, of which only ~99k are staged as audio so far. Local disk is **99% full (14 GB free)** — expansion must stay on gdrive/Colab.
6. **Bottom line:** under the point estimate, **70% is plausibly reachable** via the full #731 harvest yield (~365k tracks) **plus** scaling the model to ~2B params (predicted 70.6%), or via ~8x data (850k tracks) at 250M (70.6%). **80% requires a new audio acquisition engine or a re-scoped north star** (the CF-assisted metric already beats the pure-audio floor: prod STRM stage-2 = 11.581 bpp < 11.813 pure-audio `L_inf`).

---

## 2. Current State (summary; full protocol in the sibling doc)

North-star metric: `pct_of_bayes_optimal = (uniform_bits - bpp) / (uniform_bits - L_inf)` on `bench_p6` Pure Audio (0%-CF), with `uniform_bits = 13.22548` (1,000 held-out test users, 600 disjoint val users for temperature calibration, seed 7).

| checkpoint | N (serving) | D (s1 tracks) | measured bpp | pct of Bayes | 95% bootstrap CI |
|---|---:|---:|---:|---:|---|
| `scale_250m_d1000` (best grid) | 283.96M | 106,266 | 12.35585 | **61.56%** | [6.6%, 83.7%] |
| `scale_125m_d1000` | 125.03M | 106,266 | 12.36769 | 60.72% | [6.5%, 82.5%] |
| prod `encoder_v2_base` | 125.03M | 106,266 | 12.37434 | 60.25% | [6.4%, 81.9%] |
| prod `v2_base` STRM stage-2 (S1+CF metric) | 125.03M | 106,266 | 11.58139 | n/a (different metric) | — |

Fitted law (Pure Audio 0%-CF, `R^2 = 0.9856`, `RMSE = 0.00933` bpp, 12 cells, dof 7):

```
bpp(N, D) = L_inf + A * N^-alpha + B * D^-beta
L_inf = 11.812782   A = 14.679898   alpha = 0.247829
                       B =  2.913049   beta  = 0.167002
N = serving params, D = Stage-1 train tracks
```

Bottleneck at the reference point (125M, 106,266): **data_limited** — data excess 0.4216 bpp (74.5%) vs param excess 0.1446 bpp (25.5%); `gain_2x_data = 0.0461` bpp vs `gain_2x_params = 0.0228` bpp. All three Stage-1 semantic teacher heads (MuQ-MuLan, CLAP2, MERT) are independently data-limited (80-94% data excess), consistent with the downstream pure-audio bottleneck.

Sensitivity checks in the JSON: using `N_total` instead of `N_serving` moves `L_inf` by only +0.024 bpp (11.8365) and leaves conclusions unchanged (70% at the 250M tier needs 530k tracks, 5.0x, vs 727k under `N_serving`). The unconstrained S1+CF fit is degenerate (`L_inf = 0.0`, `beta = 0.005`); under a `beta >= 0.15` curvature prior it gives `L_inf = 11.5849 [9.45, 11.80]` and a **balanced** bottleneck — that fit describes the CF-assisted metric, not the pure-audio north star.

---

## 3. Extrapolation to the 70% / 80% Targets (point estimate)

Target bpp: 70% → `bpp <= 12.2366` (allowed excess over `L_inf` = 0.4238); 80% → `bpp <= 12.0953` (allowed excess = 0.2825).

### 3.1 Hard ceilings (what is impossible regardless of the other axis)

| fixed axis | ceiling |
|---|---|
| D = 106,266 (current data), N → ∞ | **70.15%** — 80% is **impossible** at current data; 70% only asymptotically |
| N = 250M, D → ∞ | 91.65% |
| N = 1B, D → ∞ | 93.89% |
| minimum D for 70% at any N (N → ∞) | **103,030 tracks (0.97x current)** |
| minimum D for 80% at any N (N → ∞) | **1,167,855 tracks (11.0x current)** |

### 3.2 Required data D at fixed model size N (direct solve of the fitted law)

| N (serving) | D for 70% | multiple of current | D for 80% | multiple of current |
|---:|---:|---:|---:|---:|
| 125M | 1,252,704 | 11.8x | 85,353,137 | 803x |
| 250M (current best tier) | **726,585** | **6.8x** | 29,708,179 | 280x |
| 500M | 541,078 | 5.1x | 17,368,619 | 163x |
| 1B | 403,142 | 3.8x | 10,372,545 | 98x |
| 2B | 318,050 | 3.0x | 6,937,909 | 65x |
| 4B | 262,324 | 2.5x | 5,043,414 | 47x |

### 3.3 Required params N at fixed data D (70% target)

| D | required N for 70% |
|---|---:|
| 106,266 (1x, current) | 2.8e15 (absurd — data term alone nearly exhausts the budget) |
| 212,532 (2x) | 10.5B |
| 425,064 (4x) | 872M |
| 850,128 (8x) | 219M (i.e. current 250M tier roughly suffices) |

For 80%, no D ≤ 8x current can reach the target at any N (the data term alone exceeds the allowed excess).

### 3.4 One-axis scaling curves (point estimate)

Data-only at N = 250M: 2x → 65.1%, 4x → 68.0%, **8x → 70.6%**, 16x → 72.9%, 32x → 74.9%, 64x → 76.8%, 128x → 78.4%, 256x → 79.8%.

Params-only at D = 106,266: 500M → 62.9%, 1B → 64.0%, 10B → 66.7%, ceiling 70.15%. **Params alone are a dead end** — each 10x of params buys ~2-3pp and the ceiling sits barely above the 70% target.

---

## 4. Uncertainty: the Bayes floor dominates every conclusion

`L_inf` is identified mostly by extrapolation beyond the grid (D ≤ 106,266, N ≤ 284M), so its bootstrap distribution is very wide: point 11.8128, 95% CI **[0.0, 12.186]**, std 5.48 (n_boot = 500). `alpha` CI [0.003, 1.013], `beta` CI [0.006, 0.566]. The current 61.56% carries CI [6.6%, 83.7%].

Anchored scenario table (excess terms rescaled so the law passes exactly through the measured `250m_d1000` point, 12.35585 bpp; only `L_inf` varies):

| assumed `L_inf` | current pct at 250m_d1000 | D needed for 70% at 250M | D needed for 80% at 250M | D needed for 70% at 1B | D needed for 80% at 1B |
|---:|---:|---:|---:|---:|---:|
| 11.00 (pessimistic) | 39.1% | 56.7M | 13.6B | 17.7M | 1.05B |
| 11.50 | 50.4% | 7.2M | 601M | 3.1M | 115M |
| **11.813 (point)** | **61.6%** | **766k** | **31.7M** | **423k** | **11.0M** |
| 12.00 | 71.0% (already past 70%) | 83k | 2.2M | 55k | 1.1M |
| 12.186 (CI high) | 83.7% | 1.3k | 23k | 1.1k | 17k |

Read: the fitted law cannot currently distinguish "we are at 39% and need 57M tracks" from "we are at 84% and need 1.3k tracks". **Any commit to a large scale-up before pinning `L_inf` is a gamble with 4+ orders of magnitude of uncertainty on the required data.** The in-grid fit quality (R² = 0.9856) does not help here — the uncertainty is in the extrapolated floor, not the interpolation.

---

## 5. Data Availability Assessment (verified 2026-12-23)

### 5.1 Current training data

- Stage-1 pool: **106,266 tracks** (100% = the wave-3 clean Stage-1 pool from cached HF teacher shards, `hisamiii/eigenrhythm-cache`); grid fractions 12.5/25/50/100% = 13,283 / 26,566 / 53,133 / 106,266.
- Personal `library.db`: 3,643 tracks (negligible for scaling).

### 5.2 Local (#731 wave0 assets, still on disk)

- `outputs/wave0_multi_source_mega/shards/` (9.7 GB): the #731 wave0 multi-source mega taste graph — **569,798 users (564,333 train), 152,137,294 train events, 63,963 covered tracks, 18,314 covered artists** (per `outputs/harvest_731/manifest_stats.json`, built 2026-12-21, `user_split==0` train only, val/final_test untouched). This is the CF/taste side, not audio-track scale.
- `outputs/harvest_731/manifest_stats.json` — the #731 harvest plan: 30s-baseline catalog 141,782 tracks; 232,433 raw candidates seen; 225,848 emitted rows (zero-leakage audit: **0 violations**); 160,229 concrete track rows; **estimated total track yield with artist targets: 364,764 (~3.4x current D)**. Source tiers include FMA-full taste upgrade 66,065 + open-CC 28,088; MTG-Jamendo full upgrade 3,728 + full new 50,794; Bandcamp catalog-full upgrade 11,554 + queued MB-archive 28,873; plus preview sources (Deezer 26,248, iTunes 5,296, Bandcamp 11,961).
- **Local disk constraint: `/` is 99% full (937G used / 14G available of 950G).** No significant new data can be staged locally.

### 5.3 gdrive staging (`gdrive:seimei-staging/eigenrhythm/`, via rclone, read-only)

| folder | size | objects | contents (verified) |
|---|---:|---:|---|
| `raw_taste` | **276.73 GB** (276,731,646,018 B) | 23 | MLHD+ complete (16 tars x ~16 GB, listenbrainz MLHD), MPD-1M zenodo (10.7 GB), MusicBrainz canonical dump 2026-12-17 (2.4 GB), MSID-MBID mapping x2 (~5.1 GB), ListenBrainz feedback dump 2026-12-21 (98 MB), manifest.json + md5sums. Taste/CF raw material: listening histories + track-ID universe for audio matching. |
| `raw_audio_731` | **543.6 GB** (506.3 GiB) | 174 (87 tars + 87 sidecars) | #731 harvest audio shards `harvest_731_shard_*` (~6.45 GB each). **Summing all 87 sidecar JSONs: 98,890 tracks total (92,119 `fma_full` + 6,771 `jamendo_full`), 6,754 hours of audio.** ~= 0.93x current D — upgrade/replacement audio for #731, not net-new scale by itself. |
| `v3_731` | n/a | runs/, runs_v2/ | v3 run outputs (checkpoints), not training data. |

Only ~99k of the ~365k estimated harvest yield is staged as audio so far (~27%); the rest (previews, queued artist-target rows, remaining Bandcamp/Jamendo tiers) is not yet harvested/staged.

### 5.4 What the identified data buys (point-estimate predictions)

| data level | 250M | 1B | 2B | 4B |
|---|---:|---:|---:|---:|
| 99k (staged gdrive audio) | 61.4% | 63.7% | 64.6% | 65.3% |
| 160k (concrete track rows) | 63.8% | 66.0% | 67.0% | 67.8% |
| **365k (full estimated harvest yield)** | 67.4% | 69.6% | **70.6%** | 71.4% |
| 727k (70% requirement at 250M) | 70.0% | 72.2% | 73.2% | 74.0% |

---

## 6. Conclusions

1. **70% is plausibly reachable under the point estimate**, via either (a) the full #731 harvest yield (~365k tracks, 3.4x) **plus** model scale-up to ~2B params (predicted 70.6%; 1B falls just short at 69.6%), or (b) ~8x data (850k tracks) at the current 250M tier (70.6%), or (c) intermediate combinations (e.g. 4x data + ~900M params).
2. **80% is not reachable with any identified data source.** It needs ≥1.17M tracks even at infinite params, and 5M-30M tracks at realistic model sizes (47x-280x current). The largest identified yield (~365k) is ~3x short of the absolute minimum. Reaching 80% on the pure-audio metric would require a new audio acquisition engine (e.g. full Bandcamp archive, SoundCloud, further FMA/Jamendo tiers beyond the current plan) — a months-scale data program, not a training run.
3. **Params alone cannot deliver either target** at current data (ceiling 70.15%; 1B buys only +2.2pp over 250M). Data is the binding constraint, consistent with the fitted `data_limited` bottleneck.
4. **All of the above is conditional on `L_inf = 11.81`.** Under the bootstrap CI the required data for 70% spans ~1.3k to ~56.7M tracks (§4). The single most valuable next action is measuring, not scaling.
5. **The CF-assisted metric already exceeds the pure-audio floor:** prod STRM stage-2 measures 11.581 bpp (S1+CF) vs the pure-audio `L_inf` of 11.813, with cold NDCG@20 0.117 vs 0.039. If the north star can be re-scoped to the CF-assisted setting, the taste side (raw_taste MLHD+ 276.73 GB, wave0 mega graph 152M events) becomes the scaling lever — but its own floor fit is currently degenerate and equally in need of larger-D grid points.

---

## 7. Recommendations (prioritized)

- **R1 (highest value, cheap): pin the Bayes floor before any scale-up.** Add grid points at **D = 2x and 4x current (212k / 425k tracks) at 125M and 250M** (4 cells; the original 12-cell grid cost ~97 min on H100, so this is ~30-60 min). Points beyond the current D range directly constrain `beta` and `L_inf` and would collapse the §4 uncertainty. Prerequisite: complete more of the #731 audio harvest (only ~99k of ~365k tracks staged). Refit with `scripts/fit_scaling_grid_bayes_floor.py` and re-run this extrapolation.
- **R2: plan the 70% push as data-first.** Complete the #731 harvest to its ~365k-track estimated yield, then train at ~2B params (predicted 70.6%) — or, if harvest stalls below ~400k tracks, pair whatever data lands with the largest affordable model using the §3.2 table. Do not spend TPU on params-only scaling at 106k tracks (ceiling 70.15%).
- **R3: treat 80% as out of scope for the pure-audio metric** until a new audio source program exists. If 80% remains a requirement, commission a data-acquisition spike (Bandcamp full archive / additional open catalogs matched via the raw_taste MSID-MBID + MusicBrainz mappings) and re-estimate; do not promise 80% from current assets.
- **R4: decide the north-star metric explicitly.** If the goal is user-facing OOD quality rather than audio-only generalization, the S1+CF/STRM metric is already past the pure-audio floor and scales with the taste data (raw_taste + wave0 mega). Its floor fit needs the same larger-D grid treatment (currently degenerate unconstrained; `L_inf = 11.58 [9.45, 11.80]` under the `beta >= 0.15` prior).
- **R5: ignore step-count scaling as a lever at ≥125M.** Prod (20k Stage-1 steps) vs grid (3.5k steps) at 125M differs by only −0.0066 bpp; the +0.048 bpp full-step gain seen at 25M does not transfer. Longer training alone will not close the gap.
- **R6: respect the storage constraint.** Local `/` is 99% full; all new audio/taste staging must go to gdrive/Colab. Coordinate harvest staging with cat3's V6E1 launch prep (fresh `online_ug1k_bundle.npz` must embed `v3_init_sha256` per the merged wave-7 provenance gate).

---

## Appendix A. Method notes

- All extrapolations solve the fitted law `bpp(N,D) = L_inf + A N^-alpha + B D^-beta` exactly (closed-form inverts for D at fixed N and N at fixed D); the law was verified to reproduce all 12 `predicted_bits_per_play` entries in the JSON to <1e-6 bpp before use.
- `% of Bayes optimal` uses the file's own definition: `(uniform_bits - bpp) / (uniform_bits - L_inf)`, `uniform_bits = 13.225482560914013`.
- §4 scenarios re-anchor the excess terms (`k * (A N^-alpha + B D^-beta)` with `k` chosen so the law passes through the measured 250m_d1000 point) so that each `L_inf` scenario remains consistent with the measurement; unanchored `L_inf` swaps would contradict the measured bpp.
- Data inventory was taken read-only: rclone `lsl`/`size`/`cat` against `gdrive:seimei-staging/eigenrhythm/` (87 sidecar JSONs downloaded to /tmp and summed for track counts), local `du`/`ls` on specific directories, and `sqlite3 mode=ro` on `library.db`. No files in `data/` were modified; no recursive grep inside `data/` was run (per AGENTS.md).
- Unverified claims are marked as such; gdrive object counts and sizes are as reported by rclone on 2026-12-23 and may change as staging continues.
