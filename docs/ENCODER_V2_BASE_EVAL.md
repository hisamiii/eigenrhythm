# Honest Evaluation & Mechanistic Interpretability Report: `encoder_v2_base` vs `encoder_v1_base` (`v1.2`)

Full apples-to-apples local AMD Radeon 8060S (`.venv-rocm`, 0 Colab CUs, 0 HF writes) evaluation and mechanistic interpretability audit comparing our newly trained `encoder_v2_base` (`v2.1-w3-base`, `hybrid_diffv2_drop60_qknorm`, `125.03M` serving params, trained at commit `ec10537`: `stage1_final.pt` @ 20k steps + `stage2_final.pt` @ 6k frozen-trunk steps) against the `encoder_v1_base` (`v1.2`, `113.62M` serving params) baseline from [`docs/BENCHMARK_V1_INTERP_BASELINE.md`](BENCHMARK_V1_INTERP_BASELINE.md).

- **Hardware & Runtime**: Local AMD Radeon 8060S (`gfx1151`, `.venv-rocm`, `torch.backends.cudnn.enabled = False`, `ROCFFT_RTC_PROCESS=0`), strictly read-only SQLite (`mode=ro`), 0 Colab CUs, 0 HF writes.
- **Checkpoint Compatibility (`ec10537` vs `master` `bba16e8`)**: Verified via `git show ec10537 -- src/eigenrhythm/encoder_v2/`. `ec10537` only batched `DiffV2Attention` SDPA (`q1, q2` fused; identical math) and added optional kwargs (`feats`, `aux_stats`, `include_cf=True`); zero `state_dict` keys changed. Both `stage1_final.pt` and `stage2_final.pt` load cleanly on `master` with `strict=True`. Note: `stage2_final.pt` initialized from Stage-1 `model_state` (0/415 non-CF parameter diffs), not `stage1_final.pt`'s separate `ema_state` shadow dict (`decay=0.999`, max diff `0.0771` vs `model_state`).
- **Artifacts (gitignored `data/eval_v2_base/`)**:
  - `data/eval_v2_base/encoder_v2_base_eval_suite.json` & `.md`
  - `data/eval_v2_base/encoder_v2_base_s2_mech_interp.json`
  - `data/eval_v2_base/encoder_v2_base_s1_mech_interp.json`
  - `data/eval_v2_base/emb_cache/encoder_v2_base_{p6_s1,p6_s2,ug1k,mtt,personal}.npz`
- **Hard Gates**: Gate 1 (zero leakage), Gate 2 (depth variance `<= 1.05` across every corpus/regime), Gate 3 (beats placebo/null on MTT & STRM), Gate 4 (encoder `dead_elem_frac = 0.01211 < 0.05`, STRM neural health) all **PASSED**; `library.db` verified strictly read-only (`mode=ro`).
- **Embedding Health Gate Warning (Diagnostic)**: Unlike `v1.2` (all heads PASS), `encoder_v2_base` fails two `check_embedding_health` checks on `bench_p6`: `mulan_emb` random-pair cosine anisotropy (`0.3818 > 0.25`) and `clap2_emb` loudness-PC correlation (`max |r(PC1..3, mix_db)| = 0.5557 > 0.50`).

---

## Executive Verdict

`encoder_v2_base` delivers **three decisive architectural/empirical wins** and exposes **two clear, fixable Stage-1 distillation issues** caught by our embedding health + Top-k SAE audit:

1. **Exact Frozen-Trunk Non-Forgetting (PASS)**: `max_acoustic_abs_diff == 0.0` across all 7 acoustic heads (`stream_compact`, `stem_active`, `mulan_emb`, `clap2_emb`, `mert_emb`, `dynamics_16`, `trajectory`), `S1 vs S2 cross-CKA == 1.00000` at all 15 trunk layers (`stem`, `early_0..1`, `upper_0..11`, vs `v1.2` collapse to `0.4804` at `layer_11`), while `cf_emb` is genuinely active (`cf_emb_max_abs_diff = 0.23433`, 26/26 CF params updated, 5x live temporal sensitivity jump).
2. **Major Cross-Platform Transfer, Tagging, & CF Manifold Gains**:
   - **Spotify MPD LB-CF Transfer (STRM `cap=2`)**: **`+42.8%` NDCG@20** (`0.1283` vs `0.0898`, Hit@20 `0.621` vs `0.531`, `-0.1532` bits/play); with `+ext_pop`: **`+29.1%` NDCG@20** (`0.2087` vs `0.1616`, Hit@20 `0.778` vs `0.717`, `-0.0770` bits/play).
   - **MagnaTagATune**: Concat Official PR-AUC **`0.4632` vs `0.4562`** (`+0.0070`), Official ROC-AUC **`0.9144` vs `0.9127`**, Unseen-Artist PR-AUC **`0.4377` vs `0.4316`**; `clap2_emb` Official PR-AUC **`0.4596` vs `0.4470`** (`+0.0126`); new `mert_emb` hits **`0.9105` ROC / `0.4578` PR**.
   - **Downstream STRM & Compression**: Beats `v1.2` on `bench_p6` STRM Stage-2 (`0.1172` vs `0.1162`, `R6` `0.2325` vs `0.2195`, `-0.0363` bits/play), `ug1k` Zero-Shot Stage-1 (`0.1215` vs `0.1193`), and `ug1k` STRM Stage-2 compression (`12.8067` vs `12.8441`, `-0.0374` bits/play, ROC-AUC `0.8229` vs `0.8189`).
   - **CF Manifold & Temporal Uniformity**: `cf_emb` SAE dead latents dropped from **`34.57%` (`v1.2`) to `0.49%` (`v2`)**; `clap2_emb`'s `5.39x` front-of-chunk skew (`v1.2`) is completely eliminated (`1.24x` max/min across all six 2.5s windows).
3. **Honest Regressions & Exact Mechanistic Root Causes**:
   - **Root Cause 1 (`mulan_emb` Cone Collapse)**: `mulan_emb` has **`79.25%` SAE dead latents** (`79.74%` in S1; `mean_pair_cosine = 0.3818` vs `0.0162` in `v1.2`; `pc1_var_ratio = 0.1565` vs `0.0302`), directly hurting `0%-CF` pure-audio top-20 ranking (`bench_p6` `0.0393` vs `0.0430`, `Spotify MPD` pure-audio `0.0461` vs `0.0495`, `library.db` unseen-artist `0.2830` vs `0.3695`, `mulan_emb` MTT `0.9035` vs `0.9087`). `training_summary.json` confirms `teacher_whitener_keys = ['mert_groups', 'omar_mix_g', 'omar_mix_k', 'omar_stems']` (neither `mulan` nor `clap2` teachers were whitened or given dispersive regularization in Stage-1).
   - **Root Cause 2 (Persistent Loudness / Mastering Encoding Across Depth)**: `mix_db` linear probe $R^2$ stays `0.45-0.50` all the way through `upper_11` (vs decaying from `0.537` at `layer_2` to `0.041` at `layer_11` in `v1.2`), pushing `clap2_emb` `max|r(PC1..3, mix_db)| = 0.5557` and `mulan_emb` single-latent `mix_db` `max|r| = 0.5256` (vs `0.3110` in `v1.2`).
   - **Root Cause 3 (Stage-2 `bench_p6` Zero-Shot CF Calibration)**: `bench_p6` Stage-1 Cold (Encoder CF) dipped (`0.0541` vs `0.0610`, `+0.2873` bits/play) and `ug1k` STRM top-20 NDCG dipped (`0.1440` vs `0.1496`) despite better `ug1k` ROC-AUC (`0.8229` vs `0.8189`), better `ug1k` bits/play (`-0.0374`), and `+42.8%` higher `Spotify MPD` cross-platform transfer.

---

## 1. Stage-1 vs Stage-2 Frozen-Trunk Invariance

Verified via `verify_stage1_vs_stage2_non_forgetting(..., strict=True, device="cuda")` and Pillar 2 live trunk CKA on 512 verified `bench_p6` `.opus` chunks:

| Check | `encoder_v1_base` (`v1.2`) | `encoder_v2_base` (`v2.1-w3`) | Verdict |
|---|---:|---:|---|
| Non-CF `model_state` params with `abs_diff > 0` | trunk fine-tuned | **`0 / 415`** | **EXACT ZERO** |
| CF branch `model_state` params updated | fine-tuned | **`26 / 26`** (`max_diff = 0.4256`) | **ACTIVE** |
| `max_acoustic_abs_diff` across all acoustic heads | `2.293e-01` (`stem_active`) | **`0.000e+00`** (all 7 heads) | **PASS** |
| `cf_emb_max_abs_diff` (forward output shift) | `2.818e-01` | **`2.343e-01`** | **ACTIVE** |
| `S1 vs S2` trunk cross-CKA (`min` / `final` layer) | `0.4804` (`layer_11`) | **`1.00000`** (all 15 layers) | **EXACT 1.0** |
| `S1 vs S2` trunk probe $R^2$ max abs diff | non-zero drift | **`0.00000`** | **EXACT ZERO** |

Per-head `max_abs_diff` on `encoder_v2_base`: `stream_compact = 0.0`, `stem_active = 0.0`, `mulan_emb = 0.0`, `clap2_emb = 0.0`, `mert_emb = 0.0`, `dynamics_16 = 0.0`, `trajectory = 0.0`, `cf_emb = 0.234332`.

---

## 2. Unified Honest Evaluation Scorecard (`encoder_v2_base` vs `v1.2`)

All softmax temperatures (`val tau`) were calibrated strictly on disjoint validation users (`eval_harness.calibrate_softmax_temperature`) and evaluated once on held-out test users (`eval_harness.compute_bits_per_play_metrics`). Note on metrics: `v2_suite.py` / `eval_harness.py` natively emits `Hit@20` on `bench_p6` Strict 5-Fold and all `Spotify MPD` regimes (reported below); `MRR` is not emitted by `eval_harness.py` for either `v1.2` or `v2` (marked `n/a`).

### 2.1 Core Ranking & Disjoint-Val Calibrated `bits_per_play`

| Benchmark / Regime | CF Regime | `v1.2` NDCG@20 | `v2` NDCG@20 ($\Delta$) | `v1.2` Hit@20 | `v2` Hit@20 | `v1.2` ROC-AUC | `v2` ROC-AUC | `v1.2` bits/play | `v2` bits/play ($\Delta$) | `v2` Saved vs Unif / Pop | `v2` `val tau` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bench_p6` Pure-Audio (`cap=2`) | `0%-CF` | `0.0430` (`peak 0.0473`) | `0.0393` (`-0.0037`, `peak 0.0433`) | n/a | n/a | `0.7747` | **`0.7796`** | `12.4000` | **`12.3743`** (`-0.0257`) | `+0.8511` / `-0.1866` | `1.139` |
| `bench_p6` Stage-1 Cold (`cap=2`) | Encoder CF | **`0.0610`** (`peak 0.0689`) | `0.0541` (`-0.0069`, `peak 0.0603`) | n/a | n/a | **`0.8577`** | `0.8234` | **`11.6959`** | `11.9832` (`+0.2873`) | `+1.2423` / `+0.2045` | `0.943` |
| `bench_p6` STRM Stage-2 (`cap=2`) | LB-CF + STRM | `0.1162` (`peak 0.1391`) | **`0.1172`** (`+0.0010`, `peak 0.1367`) | n/a | n/a | `0.8513` | `0.8511` | `11.6177` | **`11.5814`** (`-0.0363`) | **`+1.6441`** / **`+0.6063`** | `1.074` |
| `bench_p6` Strict 5-Fold 0-Play-Artist (`cap=2`) | `0%-CF` | `0.0174` (`sticky 0.0223`) | **`0.0176`** (`+0.0002`, `sticky 0.0204`) | `0.1274` | `0.1221` | n/a | n/a | n/a | n/a | n/a | n/a |
| `ug1k` Zero-Shot Stage-1 | Encoder CF | `0.1193` | **`0.1215`** (`+0.0022`) | n/a | n/a | `0.8237` | `0.8208` | `12.8442` | **`12.8414`** (`-0.0028`) | `+1.1942` / `+1.5521` | `0.972` |
| `ug1k` STRM Stage-2 | Ext-LB + STRM | **`0.1496`** | `0.1440` (`-0.0056`) | n/a | n/a | `0.8189` | **`0.8229`** | `12.8441` | **`12.8067`** (`-0.0374`) | **`+1.2290`** / **`+1.5868`** | `1.091` |
| `Spotify MPD` Pure-Audio (Stage-1) | `0%-CF` | **`0.0449`** | `0.0379` (`-0.0070`) | `0.336` | `0.303` | `0.8666` | **`0.8675`** | `11.6221` | `11.6437` (`+0.0216`) | `+1.6601` / `-1.0197` | `0.702` |
| `Spotify MPD` Pure-Audio (STRM `cap=2`) | `0%-CF` | **`0.0495`** (`ZTA 0.0534`) | `0.0461` (`-0.0034`, **`ZTA 0.0763`**) | `0.356` | `0.341` | `0.8673` | **`0.8686`** | `11.5659` | `11.6284` (`+0.0625`) | `+1.6754` / `-1.0044` | `0.769` |
| `Spotify MPD` LB-CF Transfer (Stage-1) | LB-CF (`no_ext_pop`) | `0.0627` | **`0.0722`** (`+0.0096`) | `0.429` | **`0.460`** | `0.9039` | `0.9007` | `11.1109` | **`11.0331`** (`-0.0778`) | `+2.2707` / `-0.4091` | `0.687` |
| `Spotify MPD` LB-CF Transfer (STRM `cap=2`) | LB-CF (`no_ext_pop`) | `0.0898` (`ZTA 0.1113`) | **`0.1283`** (**`+0.0385`**) | `0.531` | **`0.621`** | `0.9065` | `0.9039` | `10.9439` | **`10.7907`** (**`-0.1532`**) | **`+2.5131`** / **`-0.1667`** | `0.691` |
| `Spotify MPD` LB-CF + Ext-Pop (STRM `cap=2`) | LB-CF (`+ ext_pop`) | `0.1616` (`ZTA 0.0823`) | **`0.2087`** (**`+0.0471`**) | `0.717` | **`0.778`** | `0.9103` | `0.9071` | `10.4638` | **`10.3868`** (**`-0.0770`**) | **`+2.9170`** / **`+0.2372`** | `0.634` |
| `library.db` (`mode=ro`) Unseen-Artist | Personal RO | **`0.3695`** | `0.2830` (`-0.0865`) | n/a | n/a | **`0.5419`** (`sticky 0.6471`) | `0.5257` (`sticky 0.4902`) | `9.6706` | `9.6706` (`0.0000`) | `0.0000` / n/a | `1000.0` |

### 2.2 Detailed Sub-Splits (`bench_p6` & `ug1k` Ultra / Indie / R6 / Genre)

| Corpus / Split | Metric | `v1.2` | `v2` | $\Delta$ |
|---|---|---:|---:|---:|
| `bench_p6` Pure-Audio (`0%-CF`, `cap=2`) | `R6` / `Sticky` / `ILD@20` / `Cov@20` | `0.2145` / `0.0357` / `0.8936` / `0.4925` | **`0.2161`** / `0.0356` / **`0.9092`** / **`0.5148`** | `+0.0016` / `-0.0001` / `+0.0155` / `+0.0223` |
| `bench_p6` STRM Stage-2 (`cap=2`) | `R6` / `Sticky` / `Long-Tail` | `0.2195` / `0.1116` / `0.0631` | **`0.2325`** / **`0.1149`** / `0.0572` | **`+0.0130`** / `+0.0034` / `-0.0059` |
| `ug1k` Zero-Shot Stage-1 | `Cold` / `Ultra` / `Indie` / `IPS` / `R6` | `0.1193` / `0.0698` / `0.1488` / `0.0536` / `0.3061` | **`0.1215`** / `0.0689` / **`0.1505`** / **`0.0550`** / **`0.3086`** | `+0.0022` / `-0.0009` / `+0.0016` / `+0.0013` / `+0.0026` |
| `ug1k` STRM Stage-2 | `Cold` / `Ultra` / `Indie` / `IPS` / `R6` | `0.1496` / `0.0761` / `0.1804` / `0.0632` / `0.3284` | `0.1440` / `0.0748` / `0.1755` / **`0.0639`** / **`0.3308`** | `-0.0056` / `-0.0013` / `-0.0050` / `+0.0007` / `+0.0024` |
| `ug1k` Zero-Shot by Genre | `indie_shoegaze` / `jazz_ambient` / `hiphop_rap` | `0.0947` / `0.0571` / `0.1074` | **`0.1181`** / **`0.0649`** / `0.0985` | **`+0.0234`** / `+0.0078` / `-0.0089` |
| `Spotify MPD` LB-CF (`no_ext_pop`, STRM `cap=2`) | `Recall@20` / `PR-AUC` | `0.1047` / `0.0594` | **`0.1539`** / **`0.0836`** | **`+0.0492`** / **`+0.0242`** |
| `Spotify MPD` LB-CF (`+ext_pop`, STRM `cap=2`) | `Recall@20` / `PR-AUC` | `0.1896` / `0.1055` | **`0.2410`** / **`0.1374`** | **`+0.0514`** / **`+0.0319`** |

*(Note: `library.db` `chrono_new_vs_skip_auc` was `0.3920` vs `0.4006` for `v1.2`, so disjoint chrono temperature calibration saturated at `tau = 1000.0` = uniform floor `9.6706` bits for both models.)*

### 2.3 MagnaTagATune Official 12/1/3 + Unseen-Artist Linear Probes (`n = 21,108`, All Hard Gates PASS)

| Head | `v1.2` Off ROC | `v2` Off ROC ($\Delta$) | `v1.2` Off PR | `v2` Off PR ($\Delta$) | `v1.2` Unseen ROC | `v2` Unseen ROC | `v1.2` Unseen PR | `v2` Unseen PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `embeddings` (concat) | `0.9127` | **`0.9144`** (`+0.0017`) | `0.4562` | **`0.4632`** (**`+0.0070`**) | `0.9101` | **`0.9104`** | `0.4316` | **`0.4377`** (**`+0.0061`**) |
| `clap2_emb` | `0.9065` | **`0.9131`** (**`+0.0066`**) | `0.4470` | **`0.4596`** (**`+0.0126`**) | `0.9010` | **`0.9095`** | `0.4221` | **`0.4349`** (**`+0.0129`**) |
| `mert_emb` *(new in v2)* | n/a | **`0.9105`** | n/a | **`0.4578`** | n/a | **`0.9050`** | n/a | **`0.4293`** |
| `mulan_emb` | **`0.9087`** | `0.9035` (`-0.0052`) | **`0.4401`** | `0.4300` (`-0.0101`) | **`0.9056`** | `0.8994` | **`0.4132`** | `0.4062` |
| `stream_mix` | **`0.9107`** | `0.9001` (`-0.0106`) | **`0.4542`** | `0.4218` (`-0.0324`) | **`0.9059`** | `0.8958` | **`0.4277`** | `0.3989` |
| `cf_emb` | **`0.8972`** | `0.8826` (`-0.0146`) | **`0.4199`** | `0.3960` (`-0.0239`) | **`0.8935`** | `0.8768` | **`0.3882`** | `0.3825` |

### 2.4 Embedding Health Audit (`bench_p6`, `n = 10,247`)

| Head | `v1.2` `mean_pair_cos` | `v2` `mean_pair_cos` | `v1.2` `pc1_var` | `v2` `pc1_var` | `v1.2` `max\|r(PC1..3, mix_db)\|` | `v2` `max\|r(PC1..3, mix_db)\|` | `v2` Health Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `cf_emb_d256` | `0.0490` | `0.0829` | `0.1297` | **`0.0950`** | `0.3238` | `0.3837` | **PASS** |
| `mulan_emb` | `0.0162` | **`0.3818`** | `0.0302` | **`0.1565`** | `0.3299` | `0.4854` | **FAIL (anisotropy > 0.25)** |
| `clap2_emb` | `0.0116` | `0.1056` | `0.0284` | `0.0725` | `0.2554` | **`0.5557`** | **FAIL (loudness PC > 0.50)** |
| `mert_emb` | n/a | `0.0891` | n/a | `0.0542` | n/a | `0.4926` | PASS (borderline loudness) |
| `stream_mix` | `0.0118` | `0.1162` | `0.0289` | `0.1174` | `0.2672` | `0.4291` | **PASS** |

---

## 3. Mechanistic Interpretability Suite (`stage2_final.pt` & `stage1_final.pt` vs `v1.2`)

Ran `scripts/run_mech_interp.py` on **both** `stage2_final.pt` (`wall = 978.7s`, with `--stage1-ckpt` for S1 vs S2 CKA) and `stage1_final.pt` (`wall = 989.6s`) over all 6 heads (`cf_emb`, `mulan_emb`, `clap2_emb`, `mert_emb`, `stream_mix`, `concat`) on Radeon 8060S.

### 3.1 Pillar 1: Top-k SAE Shortcut Auditor (`n_latents = 2,048`, `k = 32`, 80/20 Disjoint Artists)

#### `encoder_v2_base` Stage-2 (`stage2_final.pt`) vs `v1.2`

| Head | Model | Recon $R^2$ | Recon Cos | Dead % | Pop `max\|r\|` (Probe $R^2$) | `mix_db` `max\|r\|` (Probe $R^2$) | `dyn_16` `max\|r\|` (Probe $R^2$) | Tempo/Energy `max\|r\|` | Genre `max\|r\|` | Vocals `max\|r\|` (Probe $R^2$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cf_emb` (256-d) | `v1.2` | `0.9315` | `0.9676` | `34.57%` | `0.2135` (`+0.115`) | `0.4431` (`0.597`) | `0.5304` (`0.777`) | `0.4963` | `0.5583` (`hiphop`) | `0.4964` (`0.699`) |
| `cf_emb` (256-d) | **`v2_s2`** | `0.7175` | `0.8594` | **`0.49%`** | **`0.1888`** (**`-0.098`**) | `0.4347` (**`0.470`**) | `0.6500` (`0.734`) | `0.5337` | `0.4816` (`hiphop`) | **`0.5443`** (**`0.725`**) |
| `mulan_emb` (512-d) | `v1.2` | `0.7589` | `0.8735` | `3.12%` | `0.1740` (`+0.059`) | `0.3110` (`0.679`) | `0.4103` (`0.857`) | `0.3471` | `0.4239` (`metal`) | `0.3040` (`0.780`) |
| `mulan_emb` (512-d) | **`v2_s2`** | `0.9712` | `0.9910` | **`79.25%`** | `0.1960` (`+0.079`) | **`0.5256`** (`0.607`) | **`0.6964`** (`0.857`) | `0.6964` | `0.5484` (`metal`) | **`0.6992`** (**`0.887`**) |
| `clap2_emb` (512-d) | `v1.2` | `0.7101` | `0.8449` | `0.39%` | `0.1615` (`-0.013`) | `0.2958` (`0.508`) | `0.3408` (`0.818`) | `0.2657` | `0.4448` (`hiphop`) | `0.2718` (`0.799`) |
| `clap2_emb` (512-d) | **`v2_s2`** | `0.7217` | `0.8693` | `7.52%` | `0.1709` (`-0.052`) | `0.3370` (`0.601`) | `0.6087` (`0.885`) | `0.4225` | `0.4278` (`metal`) | **`0.3877`** (**`0.922`**) |
| `mert_emb` (512-d) | **`v2_s2`** | `0.6914` | `0.8504` | `6.25%` | `0.1542` (`-0.022`) | `0.3128` (`0.618`) | `0.4374` (`0.855`) | `0.4032` | `0.4367` (`metal`) | `0.3435` (`0.837`) |
| `stream_mix` (256-d) | `v1.2` | `0.6227` | `0.7940` | `0.00%` | `0.1913` (`-0.049`) | `0.3237` (`0.608`) | `0.4493` (`0.835`) | `0.3144` | `0.4055` (`metal`) | `0.2999` (`0.757`) |
| `stream_mix` (256-d) | **`v2_s2`** | `0.8167` | `0.9175` | `4.93%` | `0.1855` (`-0.030`) | `0.4355` (`0.537`) | **`0.7635`** (`0.842`) | `0.7635` | `0.4929` (`hiphop`) | **`0.8232`** (**`0.912`**) |
| `concat` (2048-d / 1536-d) | `v1.2` | `0.6986` | `0.8399` | `0.73%` | `0.1521` (`+0.011`) | `0.3217` (`0.682`) | `0.3929` (`0.884`) | `0.3380` | `0.4190` (`hiphop`) | `0.3440` (`0.825`) |
| `concat` (2048-d) | **`v2_s2`** | `0.6684` | `0.8488` | `1.95%` | `0.1860` (`-0.003`) | `0.3460` (`0.652`) | `0.5582` (`0.889`) | `0.4150` | `0.4657` (`metal`) | **`0.4037`** (**`0.914`**) |

#### `encoder_v2_base` Stage-1 (`stage1_final.pt`) SAE Audit

| Head (`v2_s1`) | Recon $R^2$ | Recon Cos | Dead % | Pop `max\|r\|` (Probe $R^2$) | `mix_db` `max\|r\|` (Probe $R^2$) | `dyn_16` `max\|r\|` (Probe $R^2$) | Genre `max\|r\|` | Vocals `max\|r\|` (Probe $R^2$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cf_emb` *(untrained S1)* | `0.6117` | `0.9184` | `0.15%` | `0.1262` (`-0.087`) | `0.2403` (`0.530`) | `0.4143` (`0.808`) | `0.4651` | `0.3004` (`0.775`) |
| `mulan_emb` | `0.9710` | `0.9909` | **`79.74%`** | `0.1933` (`+0.109`) | `0.5230` (`0.601`) | `0.7102` (`0.852`) | `0.5280` | `0.7197` (`0.889`) |
| `clap2_emb` | `0.7221` | `0.8695` | `8.06%` | `0.1677` (`-0.027`) | `0.3522` (`0.605`) | `0.6143` (`0.889`) | `0.4315` | `0.4533` (`0.919`) |
| `mert_emb` | `0.6911` | `0.8503` | `5.96%` | `0.1770` (`-0.042`) | `0.3247` (`0.606`) | `0.4160` (`0.858`) | `0.4500` | `0.3274` (`0.822`) |
| `stream_mix` | `0.8163` | `0.9172` | `4.78%` | `0.1869` (`+0.005`) | `0.4295` (`0.572`) | `0.7552` (`0.848`) | `0.4860` | `0.8128` (`0.907`) |
| `concat` | `0.6866` | `0.8764` | `4.40%` | `0.1401` (`+0.017`) | `0.3723` (`0.638`) | `0.4971` (`0.894`) | `0.4695` | `0.4306` (`0.916`) |

**Pillar 1 Takeaways**:
1. **Zero popularity shortcuts**: `0.00%` active latents with `|r| > 0.30` on popularity across every head in both S1 and S2; `cf_emb` popularity probe $R^2$ improved from `+0.115` (`v1.2`) to `-0.098` (`v2_s2`).
2. **Vocal boost worked**: Vocal probe $R^2$ jumped substantially across every acoustic head (`clap2` `0.799 -> 0.922`, `stream_mix` `0.757 -> 0.912`, `concat` `0.825 -> 0.914`, `mulan` `0.780 -> 0.887`).
3. **`mulan_emb` cone collapse originates in Stage-1**: Both `v2_s1` (`79.74%` dead) and `v2_s2` (`79.25%` dead) show identical `mulan_emb` collapse (`recon R^2 = 0.971`), confirming it is a Stage-1 teacher-distillation geometry issue (missing whitening/dispersive loss on `mulan_emb`), not Stage-2 forgetting.
4. **CF manifold collapse fixed**: `cf_emb` dead latents fell `70x` from `34.57%` (`v1.2`) to `0.49%` (`v2_s2`).

### 3.2 Pillar 2: Layer-Wise Linear CKA, Learned Layer Weights, & Depth Probes (512 Verified Chunks)

| Trunk Stage | `S1 vs S2` Cross-CKA | Adj CKA (`l -> l+1`) | `mix_db` ($R^2$) | Vocal Activity ($R^2$) | Crest Punch ($R^2$) | Macro Genre (ROC-AUC) | Vocal Binary (ROC-AUC) | Popularity ($R^2$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stem` | **`1.0000`** | `0.9929` | `0.5893` | `0.5404` | `0.5171` | `0.6107` | `0.8587` | `-0.5949` |
| `early_0` | **`1.0000`** | `0.9880` | **`0.6216` (peak)** | `0.5856` | `0.5222` | `0.6153` | `0.8710` | `-0.5729` |
| `early_1` | **`1.0000`** | `0.9811` | `0.5963` | `0.6457` | `0.5543` | `0.6168` | `0.8717` | `-0.6011` |
| `upper_0` | **`1.0000`** | `0.9659` | `0.5324` | `0.6978` | `0.6608` | `0.6225` | `0.8553` | `-0.4864` |
| `upper_1` | **`1.0000`** | `0.9728` | `0.5358` | `0.7342` | **`0.6669` (peak)** | `0.6187` | `0.8357` | `-0.6968` |
| `upper_2` | **`1.0000`** | `0.9719` | `0.4653` | `0.8488` | `0.6191` | `0.6229` | `0.8548` | `-0.6810` |
| `upper_3` | **`1.0000`** | `0.9706` | `0.4939` | `0.8831` | `0.6569` | `0.6264` | `0.8694` | `-0.8043` |
| `upper_4` | **`1.0000`** | `0.9820` | `0.4975` | **`0.8924` (peak)** | `0.6496` | `0.6312` | `0.8558` | `-0.8226` |
| `upper_5` | **`1.0000`** | `0.9805` | `0.4646` | `0.8912` | `0.6576` | `0.6237` | `0.8386` | `-0.8524` |
| `upper_6` | **`1.0000`** | `0.9782` | `0.4920` | `0.8839` | `0.6428` | `0.6138` | `0.8532` | `-0.6840` |
| `upper_7` | **`1.0000`** | `0.9746` | `0.4500` | `0.8740` | `0.6182` | `0.6343` | `0.8670` | `-0.6858` |
| `upper_8` | **`1.0000`** | `0.9681` | `0.4756` | `0.8645` | `0.6026` | `0.6390` | `0.8686` | `-0.9727` |
| `upper_9` | **`1.0000`** | `0.9598` | `0.5026` | `0.8726` | `0.5580` | `0.6452` | `0.8634` | `-1.0674` |
| `upper_10` | **`1.0000`** | `0.8974` | `0.4739` | `0.8801` | `0.5444` | `0.6361` | **`0.8840` (peak)** | `-0.9583` |
| `upper_11` | **`1.0000`** | n/a | `0.4675` | `0.8718` | `0.4499` | **`0.6574` (peak)** | `0.8827` | `-0.7247` |

**Pillar 2 Takeaways**:
1. **Exact frozen trunk**: `cross_cka_diag == 1.0000` at every single layer (`first_to_last_cka = 0.3869`, smooth residual stream `adj_cka = 0.96-0.99`, final transition `upper_10 -> upper_11 = 0.8974`).
2. **Learned layer weight distribution**: `stream` puts `48.7%` weight on `upper_11` (final layer), `mulan` puts `25.5%` on `upper_11` + `11.7%` on `upper_10`, `clap2` spreads across `early_1..upper_3` (`10-12%`) plus `upper_11` (`14.9%`), `mert` concentrates in `early_0..upper_1` (`13-20%`) + `upper_11` (`11.1%`), and `cf` smoothly peaks in `upper_6..upper_9` (`8.2-8.9%`).
3. **Why loudness leaks into heads**: Because `mix_db` linear $R^2$ never decays below `0.45` even at `upper_11` (vs `0.041` at `layer_11` in `v1.2`), every head attending to `upper_11` inherits residual loudness information. Meanwhile `macro_genre_tags` peaks at `upper_11` (`0.6574` vs `0.6971` at `layer_5` in `v1.2`) and `popularity_log` stays `< 0` at every layer.

### 3.3 Pillar 3: Causal Head & Temporal Segment Ablations (`bench_p6` 1k)

Unweighted zero-shot multi-head EB-Ridge baselines:
- `v1.2`: `NDCG@20 = 0.05280`, `bits/play = 11.92630` (`+0.2614` saved vs pop, `tau = 1.0322`)
- `v2_s2`: `NDCG@20 = 0.04041`, `bits/play = 12.15212` (`+0.0356` saved vs pop, `tau = 1.0109`)
- `v2_s1`: `NDCG@20 = 0.03900`, `bits/play = 12.28265` (`-0.0949` saved vs pop, `tau = 1.0179`)

| Ablated Head (Zero) | `v2_s2` NDCG@20 ($\Delta$) | `v2_s2` `bits/play` fixed $\tau$ ($\Delta$) | `v2_s1` NDCG@20 ($\Delta$) | `v2_s1` `bits/play` fixed $\tau$ ($\Delta$) | `v1.2` `bits/play` fixed $\tau$ ($\Delta$) |
|---|---:|---:|---:|---:|---:|
| `cf_emb` | `0.03849` (**`-0.00192`**) | `12.37161` (**`+0.21949`**) | `0.03849` (`-0.00051`) | `12.36999` (`+0.08734`) | `+0.40786` |
| `mulan_emb` | `0.04222` (`+0.00181`) | `12.16786` (`+0.01574`) | `0.03842` (`-0.00058`) | `12.32895` (`+0.04630`) | `-0.05417` |
| `stream_mix` | `0.04126` (`+0.00085`) | `12.14726` (`-0.00486`) | `0.03907` (`+0.00007`) | `12.28223` (`-0.00042`) | `-0.01768` |
| `stream_stems` | `0.04185` (`+0.00144`) | `12.14172` (`-0.01040`) | `0.03938` (`+0.00038`) | `12.27655` (`-0.00610`) | `-0.01763` |
| `clap2_emb` | `0.04196` (`+0.00155`) | `12.13151` (`-0.02061`) | `0.04039` (`+0.00139`) | `12.27748` (`-0.00517`) | `-0.05747` |
| `mert_emb` | `0.04238` (`+0.00197`) | `12.12842` (`-0.02370`) | `0.03854` (`-0.00046`) | `12.27199` (`-0.01066`) | n/a |

#### Live Trunk `K=6` Window Causal Cosine Drift (64 Tracks, Mean Ablation on Radeon 8060S)

| Window (2.5s slice) | `v1.2` `clap2` | `v2` `clap2` | `v2` `mulan` | `v2` `mert` | `v2` `stream` | `v2_s1` `cf` | `v2_s2` `cf` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `window_0` (0.0-2.5s) | `0.4597` | `0.1425` | `0.0412` | `0.1703` | `0.3732` | `0.0918` | `0.4690` |
| `window_1` (2.5-5.0s) | `0.3671` | `0.1425` | `0.0485` | `0.1794` | `0.3750` | `0.0936` | `0.4771` |
| `window_2` (5.0-7.5s) | `0.3602` | `0.1366` | `0.0532` | `0.1831` | `0.3756` | `0.0926` | `0.4724` |
| `window_3` (7.5-10.0s) | `0.3290` | `0.1328` | `0.0556` | `0.1810` | `0.3775` | `0.0927` | `0.4649` |
| `window_4` (10.0-12.5s) | `0.1478` | `0.1415` | `0.0526` | `0.1855` | `0.3842` | `0.0944` | `0.4887` |
| `window_5` (12.5-15.0s) | `0.0853` | `0.1644` | `0.0555` | `0.2012` | `0.3929` | `0.0955` | `0.4567` |
| **Max / Min Skew** | **`5.39x`** | **`1.24x`** | `1.35x` | `1.18x` | **`1.05x`** | `1.04x` | **`1.07x`** |

- **`clap2_emb` 5.4x front-skew completely fixed**: Uniform `0.1328-0.1644` across all six 2.5s windows (all 5 heads are now within `1.05x-1.35x` temporal balance).
- **Stage-2 CF activation proof**: `cf_emb` causal sensitivity jumps `5.0x` from `v2_s1` (`0.092-0.095`) to `v2_s2` (`0.457-0.489`), and zero-ablating `cf_emb` degrades `bits/play` by `+0.2195` (`v2_s2`) vs `+0.0873` (`v2_s1`).

---

## 4. `#545` 100k-Track / 1k-User Needle-in-a-Haystack Harness Readiness & ETA

- **Code Readiness**: **Not yet implemented.** No needle-in-a-haystack (`#545`) harness script exists in `scripts/` or `src/eigenrhythm/bench/`.
- **Data Readiness**:
  - **Already local (`~89k` audio tracks, 0 downloads)**: `bench_p6` (`10,247` tracks, 3 chunks + 1,000 stratified test users), `bench_underground_1k` (`17,303` tracks, 3 chunks + 1,000 test users), personal `data/chunks` (`26,330` tracks, 3 chunks), `MTT` (`25,863` mp3s), and `data/wave3_vocal_boost/audio_shards` (`9,462` clean tracks in 10 tar shards, `1.61 GB`).
  - **Clean `106,000`-track distractor pool**: `data/wave3_dataprep/wave3_audio_manifest.jsonl` + `wave3_blocklist.json` are already local (0 artist overlap with `bench_p6`, `ug1k`, and personal library); the 106 Opus tar shards (`32.55 GB`) live on HF `hisamiii/eigenrhythm-cache`.
- **Grounded Local Radeon 8060S ETA (Measured Throughput)**:
  - Measured pipelined GPU-frontend + fp16 throughput on Radeon 8060S: **`46-73 chunks/s`** (`~55 chunks/s` sustained average across `ug1k`/`mtt`/`personal` at `bs=48`, up to `72.8 chunks/s` idle at `bs=64`).
  - **1-chunk distractor encoding (`100k` tracks = `100k` chunks)**: **`~23-30 min`** on local Radeon 8060S (0 Colab CUs).
  - **3-chunk distractor encoding (`100k` tracks = `300k` chunks)**: **`~69-90 min`** on local Radeon 8060S.
  - **Needle scoring (`1,000` users x `100k` catalog)**: `< 2 min` CPU/GPU (brute-force `MRL-64`/`256` matmul over 100k tracks).
  - **Implementation effort for `#545` script + unit tests**: `~20-30 min` to write `scripts/run_needle_100k.py` (reusing `extract_catalog_embeddings_torch` + `eval_harness` metrics + zero-leakage blocklist check), then fire immediately.

---

## 5. Actionable Recommendations for `v2.2` / Next Retrain

1. **Whiten / Disperse `mulan_emb` & `clap2_emb` in Stage-1**: Add `mulan` and `clap2` to Stage-1 teacher whitening (or add VICReg/dispersive regularization on `mulan_emb` and `clap2_emb`) to eliminate `mulan_emb`'s `79.25%` SAE dead-latent cone collapse (`mean_pair_cosine = 0.3818 -> < 0.05`).
2. **Strengthen Loudness Invariance (`mix_db`) in Upper Trunk**: Increase `SpectralMasteringAug` gain/EQ jitter or add a gradient-reversal / covariance penalty against `mix_db` on upper layers so `mix_db` probe $R^2$ decays cleanly in `upper_6..11` (targeting `clap2_emb` `max|r(PC1..3, mix_db)| < 0.35`, down from `0.5557`).
3. **Evaluate `stage1_final.pt` EMA Weights**: `stage1_final.pt` stores an `ema_state` shadow (`decay=0.999`, `max_diff=0.0771` vs `model_state`) that was not copied into `stage2_final.pt`; check whether Stage-2 initialization from Stage-1 EMA improves `0%-CF` and `bench_p6` cold-start.

---

## 6. Evaluation Harness Fixes & Integrity Notes

- **Two silent bugs fixed in `d0a3f56`**:
  1. `scripts/eval_encoder_v2_suite.py:_extract_catalog_from_sqlite_chunks` previously queried all `catalog_tracks` rows (`11,500` / `25,200`) instead of `WHERE chunk_status = 'ok'` (`10,247` / `17,303`) and emitted `b000001` instead of `track:1`.
  2. `scripts/eval_encoder_v2_suite.py:_extract_personal_cache` previously looked up `data/chunks/{key}_{c}.opus` using raw store keys (`candidate:2`) instead of `c000002_0.opus` / `t000012_0.opus` (which would have fallen back to 100% zero-audio).
  3. Added a `>= 95%` existing-audio guardrail in `src/eigenrhythm/bench/v2_suite.py:extract_catalog_embeddings_torch` plus prefetched wav decoding + GPU frontend + fp16 autocast with fp32 fallback (`~8.5x` faster extraction, `min_cos >= 0.999958` vs fp32 CPU STFT).
- **1-chunk ROCm AOTriton note**: In `personal`, 1 of `78,990` chunks (`track:268`, `t000268_0.opus`, loud clipped peak `1.509`) produced non-finite output under experimental `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`; it was cleanly re-extracted with standard fp32 forward (0 non-finite values verified across all 5 caches before running suites).
