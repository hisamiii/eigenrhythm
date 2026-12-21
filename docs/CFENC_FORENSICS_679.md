# `#622` v1 / `#679` `cf_enc_s` & `clap2_l_s` Forensics Report

Branch: `feat/cfenc-forensics` (CPU-only, read-only against `/home/q/Development/Projects/music-discovery/outputs/step2_gradcache_cotrain_v1/`).
Zero tuning was performed on `eval_users` (`N=1000`); all sweeps, lambda/whitening grids, and inner 5-fold CV weight selection ran strictly on disjoint `val_users` (`N=600` from `ext_lb_train_40k.npz`).

## 1. Root Cause of the `-0.00462` Regression (`0.10052 -> 0.09590`)

The regression in `#679` was **NOT** caused by feeding `cf_enc_s` (or `clap2_l_s`) into `AttentiveStatsCFProjector`.
It was caused by **global linear weight rescaling (`scale = 1 - total_extra = 0.78`)** in `make_stage1_specs_with_optional_heads`, which stole `0.22 * 0.68 = 14.96` percentage points of Stage-1 weight directly from `cf_main_s + cf_main_m` (`0.68 -> 0.5304`) and replaced it with audio-grade views (`~0.036-0.043` standalone vs `~0.112-0.119` for `cf_main_s`).

Even `inductive_eval_c2l_only` (`clap2_l_weight=0.10`, `cf_enc_weight=0.0`) accounted for **`-0.00299` (65%)** of the `#679` drop (`0.10052 -> 0.09753`) for the exact same reason.

### Existing `#679` Eval JSON Summary (`bench_p6 [wave2]`, cap=2)
| run | `pure_audio` | `stage1_ind` | `strict_5fold` | `s2_strm` | `s2_w2a` |
|---|---:|---:|---:|---:|---:|
| `baseline` | `0.04417` | `0.10052` | `0.03780` | `0.12350` | `0.12335` |
| `c2l_only` (`w_c2l=0.10` global) | `0.04487` | `0.09753` | `0.03732` | `0.12725` | `0.12412` |
| `c2l_cfenc` (`0.10/0.12` global) | `0.04494` | `0.09590` | `0.03573` | `0.12114` | `0.12233` |

### Exact Factorial Decomposition (Reproducing `#679`)
| config | `eval_users` cap2 | `eval_users` peak | `val_users` cap2 | `val_users` peak |
|---|---:|---:|---:|---:|
| `base` (`proj=base`, no extra) | `0.10068` | `0.11362` | `0.10723` | `0.11592` |
| `c2l_only` (`proj=c2l`, `+c2l 0.10` global) | `0.09784` | `0.11079` | `0.10315` | `0.11131` |
| `c2l_cfenc` (`proj=c2l_cfenc`, `+0.10/0.12` global) | `0.09604` | `0.10851` | `0.10001` | `0.10760` |
| **PROJ ONLY:** `proj=c2l`, no extra linear | `0.10140` | `0.11479` | `0.10688` | `0.11568` |
| **PROJ ONLY:** `proj=c2l_cfenc`, no extra linear | **`0.10360`** | **`0.11585`** | `0.10655` | `0.11479` |
| **LIN ONLY:** `proj=base`, `+c2l 0.10` global | `0.09836` | `0.11022` | `0.10403` | `0.11162` |
| **LIN ONLY:** `proj=base`, `+cf_enc 0.12` global | `0.09815` | `0.11006` | `0.10263` | `0.11106` |
| **LIN ONLY:** `proj=base`, `+0.10/0.12` global | `0.09563` | `0.10657` | `0.10019` | `0.10741` |
| **FIXED (`audio_only`):** `proj=c2l_cfenc`, `+0.10/0.12` | **`0.10352`** | **`0.11593`** | **`0.10955`** | **`0.11854`** |

- Feeding `cf_enc_s` + `clap2_l_s` into `AttentiveStatsCFProjector` lifted `eval_users` `stage1_ind` by **`+0.00292`** (`0.10068 -> 0.10360`; `+0.00220` over `proj=c2l`).
- Global rescaling then crashed `proj=c2l_cfenc` by **`-0.00756`** (`0.10360 -> 0.09604`).
- Switching to `pool_mode="audio_only"` (preserving the `0.68` `cf_main` budget) recovered **`+0.00748`** over `#679` (`0.09604 -> 0.10352`, `+0.00284` over baseline).
- On disjoint `val_users` (`N=600`), **5/5 inner CV folds** independently selected `(clap2_l_s=0.10, cf_enc_s=0.12, pool_mode='audio_only')` (`0.10955` OOF vs `0.10723` base, `0.10001` global `#679`).

## 2. Standalone Scores & Geometry / Spectral Diagnostics

### Standalone Stage-1 NDCG@20 (`88%` EB-Ridge / `12%` CSLS, `lam=10, bg=3`)
| view | `val_users` cap2 | `val_users` peak | `eval_users` cap2 | `eval_users` peak |
|---|---:|---:|---:|---:|
| `cf_main_s[base]` | `0.11764` | `0.12794` | `0.10934` | `0.12378` |
| `cf_main_s[c2l]` | `0.11797` | `0.12782` | `0.11123` | `0.12574` |
| `cf_main_s[c2l_cfenc]` | **`0.11889`** | **`0.13010`** | **`0.11173`** | **`0.12556`** |
| `cf_enc_s` | `0.03724` | `0.04151` | `0.04319` | `0.04753` |
| `clap2_l_s` | `0.03623` | `0.04013` | `0.04069` | `0.04421` |
| `mu_s` | `0.03813` | `0.04036` | `0.03977` | `0.04409` |
| `clap2_s` | `0.03403` | `0.03750` | `0.04025` | `0.04371` |
| `mert_s` | `0.03805` | `0.04221` | `0.04537` | `0.05055` |

### Spectral & Hubness Issues
- `cf_raw`: `PR=49.1`, `cond95=14139.3`, 3-chunk cosine `0.7484 / 0.6074 / 0.7518`.
- `cf_enc_s(eps=0.01)`: `PR=107.5`, `cond95=2139.1` (43x worse than `cf_main_s=49.9`), `BG med=0.0003`, `r_pop=-0.065`, `r_loud=+0.250`.
- `c2l_raw`: `PR=107.8` out of `960`, `cond95=8,168,856.4`, 3-chunk cosine `0.8116 / 0.6977 / 0.8139`.
- `clap2_l_s(eps=0.005)`: `PR=152.0`, `cond95=25,617.3` (1000x worse than `clap2_s=25.4`), `BG med=0.0000`, `r_pop=-0.115`.
- Subspace overlap: `cf_enc_s <-> cf_main_s[base]` has `CKA=0.3043`, `R2=0.1955`. `R2(base4_audio -> cf_enc_s)=0.5679` (higher than `R2(base4_audio -> cf_main_s)=0.4971`).
- Orthogonalized residuals (`cf_orth_audio=0.01670`, `cf_orth_cfmain=0.01232`, `c2l_orth_c2=0.02957`) hurt when added globally.

## 3. Ridge / Whitening & Pure-Audio Findings (`val_users`, `N=600`)
- **`cf_enc_s` standalone (EB+BG):** `lam=10, bg=3 -> 0.03645` vs `lam=0.5, bg=10 -> 0.04010` (`+0.00365`). Without PCA whitening (`cf_raw`, plain ridge `lam=1.0`): `0.03961` vs `0.03708` (`e=0.01, l=10`).
- **`clap2_l_s` standalone (EB+BG):** `lam=10, bg=3 -> 0.03706` vs `lam=3.0, bg=1.0 -> 0.03836`.
- **`pure_audio` (`0%-CF`, `val_users`):** base `0.03810` (`ips=0.03891, lt=0.01698`) -> `+c2l_orig w=0.10: 0.03837` -> `+c2l_orig w=0.20: 0.03930` (`+0.00120`, `ips=0.04006, lt=0.01872`) -> `+c2l_e05_l10 w=0.25: 0.03975` (`+0.00165`).
- Note: `PCAWhitener.fit`'s `lam` parameter is an absolute additive constant, not a ratio of `eig[0]` (despite `fit_whiten_allow_only` naming it `eps_ratio`).

## 4. Actionable Recommendation for `#622b`
1. **Eval (`#622b`):** Keep `clap2_l_s` and `cf_enc_s` **enabled as inputs to `AttentiveStatsCFProjector`**, switch `make_stage1_specs_with_optional_heads` to **`pool_mode="audio_only"`** (default in this PR), and **never** steal weight from `cf_main_s/cf_main_m`.
2. **Pure audio:** Raise `clap2_l_weight` from `0.10` to `0.20-0.25` with milder whitening (`clap2_l_eps=0.05`) to avoid amplifying near-zero tail noise (`cond95=25,617`).
3. **Training (`#622b`):** Keep pushing `cf_emb` rank (`PR=49.1` raw -> target `>100`) and multi-chunk consistency (`0.6074` across chunk 0-2), because its higher-order acoustic-CF information already lifts `cf_main_s` (`+0.00220` on `eval_users`) even before direct linear fusion.
4. **Optional Stage-1 per-head regularization:** Try `cf_enc_ridge_lam=1.0, cf_enc_ridge_bg=10.0` (and `clap2_l_ridge_lam=3.0`) under `pool_mode="audio_only"` (improved `val_users` long-tail `0.03632 -> 0.03678`).
