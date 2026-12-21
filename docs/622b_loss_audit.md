# forensic ml audit: `#622` v1 checkpoints & `#622b` (`#678`) loss/lr/objective recipe

date: 2026-12-20
branch: `feat/622b-loss-audit` (base `610b9a6`)
mode: cpu-only (`<= 4 GiB` ram), read-only on `outputs/step2_gradcache_cotrain_v1/`, `data/wave4_v231_polish_embeddings/`, `outputs/step1_causal22k/`, and live `#678` code in `/home/q/Development/Projects/music-discovery/`. `$0` cu, zero `final_test` access, zero `STATUS.md` edits.

## executive summary (no-go on unmodified `#622b` preset)

`#622` v1 did not fail because `encoder_lr` was too small. It degraded pure-audio ranking because **`cross_head_vicreg_cov` (`w=0.30` in v1, still `0.08` in `#622b`) exploits a centered-covariance mean-shift loophole on L2-normalized heads**, driving **58%-93% of all L2^2 drift** as pure cone collapse on every single head inside it (`mulan`, `clap2_l`, `acoustic_mrl`, `clap2`, `mert`), while **every head outside it (`cf_emb`, `stream[0..4]`) stayed healthy or improved**.

Meanwhile, `#622b` raises `encoder_lr` **3.75x** (`2e-5 -> 7.5e-5`) and steps **4x** (`400 -> 1600`) (**15x more optimizer travel**) while:
1. keeping `cross_head_vicreg_cov_weight=0.08`, which is still **86.1x stronger than `anchor`** on `mulan` (`6.57e-3` vs `7.63e-5`) and **55.7x stronger than `vicreg_var`** (`6.57e-3` vs `1.18e-4`);
2. silently dropping `stream_compact` from `stage1_anchor_loss` when `anchor_include_cf=False` (live `gradcache_cotrain.py:1497`);
3. diluting `global_acoustic` into a single 2496-d concat cosine (`taste / anchor` grad ratio = `2,671x` on `mulan`, `5,461x` on `clap2_l`, `23,333x` on `clap2`, `30,917x` on `mert`);
4. leaving `loss_skip_veto` (`w=0.50`) completely dead on `lb_causal22k_csr_v1` (eroding `skip_veto_head` by pure AdamW weight decay: predicted `5.1555e-4`, observed `5.154e-4`).

**verdict: no-go for launching `#622b` with unmodified `vicreg_cov` / `stage1_anchor_loss`.** Fix the P0 items below before launching on Colab.

---

## 1. the 2x2 eval paradox (`TasteXfmr` x `Encoder Embeddings`)

All numbers directly from `outputs/step2_gradcache_cotrain_v1/eval_results_cotrain_true.json`, `eval_results_s2cache.json`, and `outputs/step1_causal22k/eval_results.json` (`hist_len=256`):

| TasteXfmr | Emb Cache | `ug1k` `0pct_cf` ndcg@20 (auc) | `ug1k` `s1_cf` ndcg@20 (auc) | `bench_p6` `0pct_cf` ndcg@20 (auc) | `bench_p6` `s1_cf` ndcg@20 (auc) |
|---|---|---:|---:|---:|---:|
| `step1_best` | `stage2_final` (matched) | **0.06200** (0.77070) | 0.05618 (0.76511) | 0.02627 (0.76953) | 0.02692 (0.76878) |
| `step1_best` | `cotrain` (mismatched) | 0.05396 (0.70944) | 0.04672 (0.70348) | 0.02824 (0.73118) | 0.02669 (0.72171) |
| `cotrain_latest` (step 400) | `stage2_final` (mismatched) | **0.05876** (0.76572) | **0.06178** (**0.77342**) | 0.02563 (0.76894) | 0.02618 (**0.77892**) |
| `cotrain_latest` (step 400) | `cotrain` (matched) | 0.05424 (0.75166) | 0.05717 (0.76431) | 0.02590 (0.75724) | 0.02634 (0.76866) |

Key observation: `cotrain_latest` evaluated on **`stage2_final` embeddings** beats itself on its **own `cotrain` embeddings** by **`+0.00461` ndcg@20 and `+0.00911` auc** on `ug1k s1_cf` (`0.06178` vs `0.05717`) and **`+0.00452` ndcg@20** on `ug1k 0pct_cf`. Meanwhile, pure-audio linear inductive eval dropped sharply on `ug1k` (`4t_pa` `0.15416` -> `cotrain_pa_lin` `0.13485`, **`-0.01931`**; `inductive_eval pure_audio_0pct_cf` = `0.13408`, auc `0.83256`).

This separates the two effects cleanly:
- **co-trained `TasteXfmr` actually learned better CF utilization** (`s1_cf` jumped `0.05618 -> 0.06178` on `stage2_final` embeddings, auc `0.76511 -> 0.77342`, `bench_p6` auc `0.76878 -> 0.77892`).
- **co-trained encoder global heads (`mulan`, `clap2_l`, `acoustic_mrl`) degraded**, pulling down every score computed on `cotrain` embeddings (`-0.0045` to `-0.0193` ndcg@20).

---

## 2. forensic weight drift (`stage2_final.ema` -> `encoder_cotrain_best.ema`, step 340)

Global encoder `rel_drift = 5.441e-03` (raw vs ema diff `3.103e-04`). Frozen `layers[0..9]` exact `0.000e+00`. Note: `stage2_final.ema_state['shadow']` contained 120 keys (`trainable_only=True`); effective init overlays `ema_state` onto `model_state` (0.0 diff on `stage2_final`).

| Encoder module | `rel_drift` | `max_key_rel` | `||b||/||a||` | `cos` | params |
|---|---:|---:|---:|---:|---:|
| `mulan_head` | **2.360e-02** | **6.114e-02** | 1.00058 | 0.999722 | 2,625,024 |
| `cf_branch.acoustic_cf_res_proj` | 1.486e-02 | 1.486e-02 | 0.99963 | 0.999890 | 786,944 |
| `clap2_l_head` | **1.462e-02** | **6.167e-02** | 1.00016 | 0.999893 | 3,084,224 |
| `cf_branch.fusion_gate` | 1.391e-02 | 1.875e-02 | 1.00016 | 0.999903 | 524,800 |
| `cf_branch.cf_out_proj` | 1.068e-02 | 1.068e-02 | 0.99999 | 0.999943 | 262,656 |
| `cf_branch.fusion_ffn` | 1.044e-02 | 1.055e-02 | 0.99911 | 0.999946 | 786,432 |
| `pool_clap2` | 8.361e-03 | 1.388e-02 | 0.99995 | 0.999965 | 526,337 |
| `stream_cross_attn` | 8.302e-03 | 1.138e-02 | 1.00008 | 0.999966 | 4,204,544 |
| `acoustic_mrl_head.1` / `.3` | 7.633e-03 / 7.031e-03 | 2.545e-02 | 0.99996 | 0.999971 | 1,573,632 |
| `pool_clap2_l` / `pool_mulan` | 7.591e-03 / 6.904e-03 | 2.958e-02 | 0.99990 | 0.999971 | 1,052,674 |
| `gate_cross_attn` | 6.193e-03 | 1.517e-02 | 0.99973 | 0.999981 | 4,203,520 |
| `layers[11]` / `layers[10]` | 6.034e-03 / 4.742e-03 | 3.408e-02 / 2.342e-02 | 0.99994 / 0.99992 | 0.999982 | 31,504,656 |
| `cf_branch.sem_proj` / `side_blocks` / `seq_proj` | 5.605e-03 / 5.572e-03 / 4.978e-03 | 2.306e-02 | ~1.000 | 0.999985 | 4,658,564 |
| `dynamics_head` / `clap2_head` / `mert_head` | 5.507e-03 / 5.052e-03 / 4.227e-03 | 1.073e-02 | ~1.000 | 0.999987 | 3,691,032 |
| `stream_projs.0..4` | 3.618e-03 to 4.650e-03 | 8.866e-03 | ~1.000 | 0.999993 | 1,317,120 |
| `cf_branch.pool_cf` | 3.589e-03 | 1.444e-02 | 1.00017 | 0.999994 | 51,841 |
| `layers[0..9]` (frozen) | `0.000e+00` | `0.000e+00` | 1.00000 | 1.000000 | 157,523,280 |

Key finding: **`mulan_head` drifted more than every single CF module and 4x-5x more than `layers[10]` / `mert_head`**, even though `encoder_lr` was only `2e-5` (decayed to `1e-6` by step 400) and `enc_grad_norm` was clipped from `6.28-7.02` down to `1.0` on every logged step.

### `TasteXfmr` weight drift (`step1_best` -> `cotrain_latest_ema`, step 400)

Global `rel_drift = 2.081e-02` (`step 340` best_ema: similar):
- `crucible_head.v_q` (`0 -> [-0.0056, -0.0077, -0.0072, -0.0055]`), `v_r` (`0 -> [0.0046, 0.0066, 0.006, 0.0047]`), `b_q` (`0 -> -0.0077`), `log_temperature` (`0 -> -0.0069`) were all zero-initialized in `step1_best` and began activating.
- `maxsim_head.query_weight_head`: `rel=1.836e-01` (step 340), `cos=0.9833` (largest relative change).
- `audio_tokenizer.sec_proj`: `rel=3.691e-02` (`sec_proj.0.weight` = `4.000e-02`), `pool_scorer`: `3.50e-02`, `section_head`: `3.10e-02`.
- `pos_cross_blocks.0 / .1`: `3.78e-02 / 3.31e-02`; `history_blocks.0..2`: `1.77e-02 to 1.81e-02`.
- **`skip_veto_head`: completely dead.** Biases/norms exact `0.000e+00` drift; every weight matrix exact `5.154e-04` drift, which matches pure AdamW decoupled weight-decay shrinkage with zero gradient over 400 steps (`warmup=40`, `lr=5e-5`, `wd=0.05`, `min_lr_ratio=0.05`, `ema=0.99`): predicted `5.1555e-04` vs observed `5.154e-04`.
- `catalog_mean` buffer (`256-d`): exact `0.0` in both `step1_best` and `cotrain_latest` (`crucible_head.raw_w_hub` exact `0.0` drift; intentional because `catalog_mean` is only populated at eval/calibration time for `CatMean_neg_only`, `model.py:1664, 1992-2000`).

---

## 3. root cause #1 (P0): `cross_head_vicreg_cov` mean-shift cone collapse

Comparing `data/wave4_v231_polish_embeddings/` (`stage2_final`) vs `outputs/step2_gradcache_cotrain_v1/embeddings/` (`cotrain_best`) across 141,782 tracks (aligned `track_ids`, `N=4096` for spectrum/PR/mean-shift):

| Head | inside `vicreg_cov`? | `raw_cos` | `centered_cos` | `||mu||` (`s2 -> co`) | `mean_cos` (`s2 -> co`) | `var_frac=1-||mu||^2` | `cov^2` factor | `% of L2^2` from mean shift | PR (`s2 -> co`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mulan`** | **YES** | **0.8309** | **0.9952** | **0.0319 -> 0.5607 (17.6x)** | **0.0251 -> 0.3312** | 0.999 -> 0.686 | **0.471x (-52.9%)** | **88.2%** | 124.6 -> 128.5 |
| **`clap2_l`** | **YES** | **0.9433** | **0.9959** | **0.2387 -> 0.4925 (2.1x)** | **0.0636 -> 0.2454** | 0.943 -> 0.757 | **0.645x (-35.5%)** | **84.3%** | 149.3 -> 149.6 |
| **`acoustic_mrl`** | **YES** | **0.8243** | 0.9247 | **0.0359 -> 0.4570 (12.7x)** | **0.0211 -> 0.2293** | 0.999 -> 0.791 | **0.628x (-37.2%)** | **58.1%** | **164.7 -> 153.2** |
| **`clap2`** | **YES** | 0.9983 | 0.9975 | 0.9782 -> 0.9825 | 0.9576 -> 0.9659 | 0.043 -> 0.035 | 0.643x | 80.6% | 341.4 -> 340.4 |
| **`mert`** | **YES** | 0.9993 | 0.9988 | 0.9886 -> 0.9897 | 0.9777 -> 0.9795 | 0.023 -> 0.021 | 0.828x | 92.7% | 323.0 -> 321.4 |
| `cf_emb` | no | 0.9618 | 0.9797 | **0.2134 -> 0.1211** | **0.1566 -> 0.0757** | 0.954 -> 0.985 | 1.066x | 46.4% | **57.4 -> 74.3** |
| `stream[0]` | no | 0.9797 | 0.9870 | 0.5104 -> 0.4919 | 0.6823 -> 0.6166 | 0.740 -> 0.758 | 1.051x | 51.0% | 20.0 -> 18.7 |
| `stream[1]` | no | 0.9950 | 0.9971 | 0.3601 -> 0.3447 | 0.1848 -> 0.1574 | 0.870 -> 0.881 | 1.025x | 48.6% | 18.8 -> 19.9 |
| `stream[2]` | no | 0.9899 | 0.9903 | 0.6731 -> 0.6704 | 0.4659 -> 0.4869 | 0.547 -> 0.551 | 1.013x | 55.9% | **5.6 -> 9.3** |
| `stream[3]` | no | 0.9663 | 0.9812 | **0.5337 -> 0.4324** | **0.5400 -> 0.1774** | 0.715 -> 0.813 | 1.292x | 53.6% | **59.8 -> 62.0** |
| `stream[4]` | no | 0.9927 | 0.9936 | 0.5872 -> 0.5555 | 0.3433 -> 0.4013 | 0.655 -> 0.691 | 1.114x | 36.0% | **6.5 -> 8.5** |

### mathematical proof of the cheat
`compute_cross_head_vicreg_loss` (`distill.py:938-1014`) L2-normalizes each head, scales by `sqrt(D_h)`, **centers** each head (`z - mean(z)`), and divides `cov_ij^2` by `d_cat` (not `d_cat^2`):
- On the hypersphere `||z|| = sqrt(D)`, shifting all embeddings toward a shared mean vector `mu` shrinks centered variance to `1 - ||mu||^2`, reducing **`cov_ij^2` quadratically** (`(1 - ||mu||^2)^2`) for free.
- **Direct mutant test on real `mulan` (`N=1920`)**: adding dummy bias `normalize(a + 0.5 * rand_dir)` (`||mu||: 0.0388 -> 0.4493`):
  - current `vicreg_cov` (`cen_cov`): **`2.7582 -> 1.7631` (`-36.1%` free drop)**
  - `clap2` self-cov: **`-41.9%`**; `mert`: **`-39.8%`**; `clap2_l`: **`-36.2%`**; `mrl`: **`-35.6%`**
  - `corr_offdiag` (normalized by per-dim `std`): **`2.7543 -> 2.7559` (`+0.06%`, immune)**
  - `||mu||^2` penalty: **`0.0015 -> 0.2019` (`135x` penalty)**
- **Gradient coherence of `vicreg_cov` at `stage2_final`:** `||E[g]||/E[||g||]` = `0.3525` (`clap2_l`, `cos(-g, mu_co)=+0.3058`), `0.1198` (`clap2`, `+0.1197`), `0.0869` (`mert`, `+0.0868`), `0.0603` (`mulan`, `+0.0340`). Even a small coherent drift overwhelms noisy per-user `taste` gradients in AdamW.
- **Where `vicreg_cov` came from (15-block breakdown, `N=1920`, `stage2_final`):** `vicreg_cov = 3.7840` (isotropic noise floor `(2752-1)/(1920-1) = 1.4336`; for v1 `N=1280` floor = `2.1509` and `cotrain_best` sat at `2.3051`, excess = **`0.1542`**):
  - `clap2_l x clap2_l`: `1.5486` (**40.9%**)
  - `mulan x clap2_l`: `0.7857` (**20.8%**)
  - `mulan x mulan`: `0.5132` (**13.6%**)
  - `mulan x mrl`: `0.4988` (**13.2%**)
  - `clap2_l x mrl`: `0.3439` (**9.1%**)
  - **97.6% of `vicreg_cov` is just `clap2_l`, `mulan`, and `mrl`** (natural semantic overlap + unwhitened spectra; `clap2` and `mert` had `~0.000` only because they are **already** collapsed in a narrow cone `||mu||=0.978/0.989` with `var_loss=0.792/0.850`).
- **And `var_loss` got worse on all three semantic heads:** `mulan` `0.0178 -> 0.1755` (**9.9x worse**), `clap2_l` `0.0836 -> 0.1500` (**1.8x worse**), `mrl` `0.1116 -> 0.1329`.

---

## 4. exact upstream gradient norms `||dL/dZ||` (`step1_best` + real `stage2_final` embeddings, `B=16, C=64, U=1920`)

| Term | Loss | `tot` | `stream` | `mrl` | `cf` | `mulan` | `clap2` | `mert` | `clap2_l` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `taste_randpos(h=64)` | 5.290 | `7.48e-01` | `1.69e-01` | `1.89e-01` | `1.52e-01` | `2.86e-01` | `3.55e-01` | `3.90e-01` | `3.32e-01` |
| `taste_randpos(h=128)` (`622b`) | 5.339 | **`5.63e-01`** | `1.47e-01` | `1.37e-01` | `1.41e-01` | `2.07e-01` | `2.59e-01` | `2.90e-01` | `2.49e-01` |
| `taste_randpos(h=256)` (`622b_h256`) | 5.326 | **`4.84e-01`** | `1.34e-01` | `1.20e-01` | `1.25e-01` | `1.76e-01` | `2.20e-01` | `2.41e-01` | `2.18e-01` |
| `vicreg_cov` v1 (`0.30`) | 1.135 | `4.91e-02` | `0` | `1.17e-02` | `0` | `2.46e-02` | `5.71e-03` | `4.18e-03` | `4.02e-02` |
| `vicreg_cov` `622b` (`0.08`) | 0.303 | **`1.31e-02`** | `0` | `3.13e-03` | `0` | **`6.57e-03`** | `1.52e-03` | `1.11e-03` | **`1.07e-02`** |
| `clap2_l_cons` v1 (`1.00`, sp=0.53) | 0.379 | `2.20e-02` | `0` | `0` | `0` | `0` | `0` | `0` | `2.20e-02` |
| `clap2_l_cons` `622b` (`0.50`, sp=0.53) | 0.189 | `1.10e-02` | `0` | `0` | `0` | `0` | `0` | `0` | `1.10e-02` |
| `cf_koleo` v1 (`0.50`) | 0.011 | `1.81e-02` | `0` | `0` | `1.81e-02` | `0` | `0` | `0` | `0` |
| `cf_koleo` `622b` (`0.10`) | 0.002 | `3.63e-03` | `0` | `0` | `3.63e-03` | `0` | `0` | `0` | `0` |
| `cf_var` `622b` (`0.05`) | 0.005 | `6.56e-04` | `0` | `0` | `6.56e-04` | `0` | `0` | `0` | `0` |
| `vicreg_var` `622b` (`0.05`) | 0.019 | `3.85e-04` | `0` | `1.34e-04` | `0` | `1.18e-04` | `2.23e-04` | `2.25e-04` | `1.26e-04` |
| `anchor` v1 (`0.05`, `cf=F`) | 0.002 | `1.36e-04` | **`0`** | `1.29e-04` | `0` | `3.23e-05` | `4.63e-06` | `3.91e-06` | `1.90e-05` |
| `anchor` `622b` (`0.12`, `cf=F`) | 0.006 | **`3.26e-04`** | **`0` (bug!)** | `3.09e-04` | `0` | **`7.75e-05`** | **`1.11e-05`** | **`9.38e-06`** | **`4.56e-05`** |
| `anchor` (`0.12`, `cf=T`) | 0.005 | `2.56e-04` | `1.21e-05` | `2.21e-04` | `1.07e-04` | `5.54e-05` | `7.94e-06` | `6.70e-06` | `3.25e-05` |

### critical ratios in live `#622b`
- `vicreg_cov / anchor` on `mulan`: **`86.1x`** (v1: **`775.0x`**)
- `vicreg_cov / anchor` on `clap2_l`: **`235x`**
- `vicreg_cov / vicreg_var` on `mulan`: **`55.7x`**, on `clap2_l`: **`84.9x`**
- `taste / anchor` (`h=128`): total **`1,730x`**, `mulan` **`2,671x`**, `clap2_l` **`5,461x`**, `clap2` **`23,333x`**, `mert` **`30,917x`**, `stream_compact` **`infinity`**
- `hist_len=64 -> 128 -> 256` mildly reduces `||dL_taste/dZ||` (`0.748 -> 0.563 -> 0.484`) while `taste_param_gn` stays ~`2.11-2.23` (already 2x clipped at `1.0`). Note: `dynamics_16` / `trajectory` / `stem_active` receive ~`1e-2` from `taste` vs `2e-6` to `5e-5` from `anchor`.

---

## 5. ranked recommendations & go/no-go tweaks for `#622b`

### P0 (launch blockers for `#622b`)
1. **fix `cross_head_vicreg_cov` mean-shift exploit (or disable it in `#622b`!)**
   - Immediate safe go/no-go tweak: set `cross_head_vicreg_cov_weight=0.0` (or `<= 0.005` **only after** replacing centered covariance with correlation matrix + mean-norm guard) AND **remove cross-head pairs** (`mulan x clap2_l`, `mulan x mrl`, `clap2_l x mrl`) that fight legitimate distilled semantic overlap.
   - Structural fix in `distill.py:compute_cross_head_vicreg_loss`: normalize centered vectors by per-dim `std` (`corr_offdiag`, proven `+0.06%` invariant to `+0.5*rand_dir` vs `-36.1%` drop) AND add a light `||mu_h||^2` or `anchor_mean` regularizer for heads that start isotropic (`mulan`, `clap2_l`, `mrl`), excluding already-coned heads (`clap2`, `mert`) from `var_gamma=1.0` or anchoring them to their `stage2_final` variance.
   - Note: `cf_emb` and `stream[0..4]` were NOT in `vicreg_cov`, and `cf_koleo=0.10` + `cf_var=0.05` clearly improved `cf_emb` (`PR 57.4 -> 74.3`, `mean_cos 0.1566 -> 0.0757`). Keep `cf_koleo` and `cf_var`!
2. **restore `stream_compact` in `stage1_anchor_loss` when `anchor_include_cf=False`**
   - Revert live `#678` line 1497 `if include_cf and "stream_compact" ...` back to `if "stream_compact" ...`. `stream_compact` is the core 5x6x256 acoustic representation, not CF.
3. **use per-head cosine anchor (`global_head_dims`) inside `stage1_anchor_loss` + raise `anchor_weight`**
   - Implemented & tested on this branch (`feat/622b-loss-audit`: `src/eigenrhythm/taste_xfmr/gradcache_cotrain.py`).
   - Also raise `anchor_weight` from `0.12` to `~0.5-1.0` (or apply stronger anchor on global acoustic heads relative to `cf_emb`), because at `0.12` `anchor` is currently `1,730x-30,917x` weaker than `taste`.

### P1 (high-leverage `#622b` quality upgrades)
4. **align `Causal22kCSRBatchSampler` objective with `step1_causal22k`**
   - `step1_causal22k` trained with `k_causal=32`, `n_extra_negs=192`, `hist_len=256`, `lr=6e-4`.
   - `#622` v1 / `#622b` uses `C=64` (1 pos + 63 uniform random negatives, **no `log_q_correction`**, **no `skip_cand_mask`**, **no hard negatives**). Raising `n_candidates` (`64 -> 192/256`) or adding popularity-debiased `log_q_correction` + in-batch / popular negatives gives far stronger ranking signal than 63 uniform random tracks.
5. **stop pure weight-decay erosion of dead `skip_veto_head`**
   - On `lb_causal22k_csr_v1`, `skip_cand_mask` is never emitted (`loss_skip_veto=0.0`), so `TasteXfmr` AdamW silently shrinks `skip_veto_head` every step (`5.154e-4` in v1; ~4x worse over 1600 steps!). Either freeze `skip_veto_head` when the sampler emits no skips, or expose `TasteLossConfig` (`w_skip_veto=0.0`) on the CLI.
6. **fix `clap2_l_chunk_consistency_loss` stop-grad cost & `encoder_lr`**
   - Lower `encoder_lr` from `7.5e-5` back to `2e-5` (or `1e-5` trunk / `3e-5` `cf_branch` only) for `1600` steps until the P0 `vicreg_cov` + `anchor` fixes are verified on a short run (`<= 100` steps). At `7.5e-5` x `1600` steps with `vicreg_cov=0.08`, cone collapse will be dramatically worse than v1.
   - Check `clap2_l_cons` weight: at `0.50` it contributes `1.10e-2` directly onto `clap2_l` (`241x` larger than `clap2_l` anchor `4.56e-5`) and costs an extra full `U_static` `no_grad` forward when `clap2_l_pair_k=0`.
7. **add validation-based best-checkpoint selection**
   - Live `train_gradcache_cotrain.py:1087` selects `best` by single-batch noisy training `loss_total`, which is polluted by `loss_aux`. Evaluate on a small held-out val slice (disjoint users/artists) or track `s1_cf` / `0pct_cf` validation `ndcg@10` + `mulan`/`mrl`/`clap2_l` `||mu||` drift alarm!

### P2 (hygiene & diagnostics)
8. **log per-head `||mu||`, `mean_cos`, `raw_cos_vs_ref`, and `centered_cos_vs_ref` every `log_every`** so cone collapse is caught at step 20 instead of after a full Colab run.
9. **use `tastexfmr_ema_decay=0.995` (matching `step1_causal22k`)** or `0.99` for 400-step runs; at `0.999` over `1600` steps, `TasteXfmr` EMA only reaches `~80%` update weight from late steps (fine for 1600 steps, too slow if stopped early).
10. **check `cf_dropout_prob` symmetry:** `loss_taste` runs `taste_model.train()` with `cf_dropout_prob=0.25`, while `cf_koleo`/`cf_var` fire 100% of steps; harmless once `cf_emb` is healthy, just keep in mind when comparing `0pct_cf` vs `s1_cf`.
11. **pre-existing `clap2` & `mert` cone in `stage2_final`:** `stage2_final` already has `clap2` `mean_cos=0.9576` (`||mu||=0.9782`, `var_loss=0.7922`) and `mert` `mean_cos=0.9777` (`||mu||=0.9886`, `var_loss=0.8498`). This is upstream of `#622`, worth flagging for future Stage-1/2 encoder audits (center/whiten at extraction or Stage-1!).

---

## 6. minimal drop-in diff for live `#678` (`/home/q/Development/Projects/music-discovery`)

Do NOT apply until `#683` releases the main checkout:
1. `src/eigenrhythm/taste_xfmr/gradcache_cotrain.py:1497`:
   - revert `if include_cf and "stream_compact" in z_mb ...` -> `if "stream_compact" in z_mb ...`
   - pass `global_head_dims=self.global_head_dims` into `stage1_anchor_loss(...)`
2. `src/eigenrhythm/taste_xfmr/gradcache_cotrain.py:153-194` (`GRADCACHE_COTRAIN_PRESETS["622b"]` and `"622b_h256"`):
   - set `cross_head_vicreg_cov_weight: 0.0` (until correlation-matrix + mean-norm fix lands in `distill.py`)
   - set `anchor_weight: 0.50` (with per-head `global_head_dims` enabled)
   - set `encoder_lr: 2.0e-5` (conservative safe start until 100-step drift probe confirms `raw_cos > 0.98` and `||mu||` flat on `mulan`/`clap2_l`/`mrl`)
   - keep `cf_koleo_weight: 0.10`, `cf_var_weight: 0.05` (proven to improve `cf_emb` PR `57.4 -> 74.3`!)
3. `src/eigenrhythm/encoder_v2/distill.py:990-1014`:
   - replace centered covariance with per-dim correlation (`zc / std.clamp(min=1e-4)`) and add explicit head-mean norm guard (or compute off-diag only within unwhitened semantic heads, never across `mulan`/`clap2_l`/`mrl`).

## 7. verified patch on `feat/622b-loss-audit` (rebased cleanly on `#678` baseline-sync `05a95f3`)

- **baseline sync commit (`05a95f3`):** synced live `#678` versions of `src/eigenrhythm/encoder_v2/distill.py`, `src/eigenrhythm/taste_xfmr/gradcache_cotrain.py`, `scripts/train_gradcache_cotrain.py`, and `tests/test_gradcache_cotrain.py` so the fix commit applies cleanly on top of `#678`.
- `src/eigenrhythm/encoder_v2/distill.py`: hardened `compute_cross_head_vicreg_loss` with per-dimension standardized Pearson correlation blocks (`corr_eps=1e-4`) plus explicit hypersphere mean-norm penalty (`mean_norm_weight=1.0`, `||mean(unit_vec)||^2` in `[0, 1]`). Verified on real `stage2_final` `mulan` (`N=1920`): `alpha=0.00 -> 0.50 -> 1.50 -> 10.00` strictly increases both `l_cov` (`2.7552 -> 2.9571 -> 3.4488 -> 3.6908`) and total (`2.7731 -> 3.0643 -> 3.8953 -> 4.5910`, eliminating the `-35.4%` / `-90.4%` collapse loophole). Zero-mean rank-2 collapse is caught by `var_loss` (`0.9861`).
- `src/eigenrhythm/taste_xfmr/gradcache_cotrain.py`:
  - restored `stream_compact` inside acoustic-only `stage1_anchor_loss(..., include_cf=False)` (only `cf_emb` is gated on `include_cf`).
  - added `global_head_dims: Sequence[int] | None = None` to `stage1_anchor_loss` with fail-closed positive/sum/shape validation, and wired `global_head_dims=self.global_head_dims` inside `GradCacheCoTrainer.step()`.
  - updated `GRADCACHE_COTRAIN_PRESETS` (`622b`, `622b_h256`): `encoder_lr=2.0e-5`, `anchor_weight=0.50`, `cross_head_vicreg_cov_weight=0.005` (with `cross_head_vicreg_var_weight=0.05`, `cf_koleo_weight=0.10`, `cf_var_weight=0.05`, `clap2_l_chunk_consistency_weight=0.50`).
- `tests/test_gradcache_cotrain.py`: updated preset, acoustic-only anchor, single-graph reference (`global_head_dims`), and dry-run tests; added `test_vicreg_cone_collapse_and_orthogonal_mutants` and `test_stage1_anchor_per_head_and_stream_invariants`.
- moved `scratch/622b_loss_audit.md` -> `docs/622b_loss_audit.md`.
