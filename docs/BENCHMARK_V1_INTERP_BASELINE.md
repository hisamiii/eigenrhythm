# Benchmark & Mechanistic Interpretability Baseline: `encoder_v1_base` (`v1.2`)

Live local Radeon 8060S (`.venv-rocm`) baseline established for `#578` Part 2 using the unified honest evaluation runner (`scripts/eval_encoder_v2_suite.py`) and lightweight mechanistic interpretability suite (`scripts/run_mech_interp.py`), so `encoder_v2_base` has an exact apples-to-apples before/after table the minute Colab `#550` training finishes.

- **Model audited**: `encoder_v1_base` (`v1.2`, 113.6M serving params, `base_v12_s1.pt` + `base_v12_s2.pt`)
- **Hardware**: Local AMD Radeon 8060S (`gfx1151`, `.venv-rocm`), 0 Colab CUs used
- **Artifacts (gitignored `data/w3_interp_eval/`)**:
  - `data/w3_interp_eval/encoder_v1_base_v12_eval_suite.json`
  - `data/w3_interp_eval/encoder_v1_base_v12_eval_suite.md`
  - `data/w3_interp_eval/encoder_v1_base_v12_mech_interp.json`
- **Hard gates**: Gate 1 (zero leakage), Gate 2 (depth variance `<= 1.05`), Gate 3 (beats placebo/null), Gate 4 (encoder dead-grad fraction `0.00101 < 0.05`, STRM neural health) all **PASSED**; `library.db` verified strictly read-only (`mode=ro`).

---

## 1. Unified Honest Evaluation & Disjoint-Val Calibrated `bits_per_play`

All softmax temperatures (`val tau`) were calibrated strictly on disjoint validation users (`eval_harness.calibrate_softmax_temperature`) and evaluated once on held-out test users (`eval_harness.compute_bits_per_play_metrics`) with train-only popularity priors (`pop_prior`).

| Benchmark / Regime | CF Regime | `v1.2` NDCG@20 | `v1.2` ROC-AUC | `v1.2` bits/play | Saved vs Uniform | Saved vs Pop | `val tau` | `v2` Target / Slot |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `bench_p6` Pure-Audio (`cap=2`) | `0%-CF` | `0.0430` | `0.7747` | `12.4000` | `+0.8254` | `-0.2123` | `1.307` | *TBD (`encoder_v2`)* |
| `bench_p6` Stage-1 Cold (`cap=2`) | Encoder CF | `0.0610` | `0.8577` | `11.6959` | `+1.5296` | `+0.4919` | `0.873` | *TBD (`encoder_v2`)* |
| `bench_p6` STRM Stage-2 (`cap=2`) | LB-CF + STRM | `0.1162` (`peak 0.1391`) | `0.8513` | `11.6177` | `+1.6078` | `+0.5701` | `1.162` | *TBD (`encoder_v2`)* |
| `bench_p6` Strict 5-Fold 0-Play-Artist (`cap=2`) | `0%-CF` | `0.0174` (`sticky 0.0223`) | n/a | n/a | n/a | n/a | n/a | *TBD (`encoder_v2`)* |
| `ug1k` Zero-Shot Stage-1 | Encoder CF | `0.1193` (`Ultra 0.0698`, `R6 0.3061`) | `0.8237` | `12.8442` | `+1.1915` | `+1.5493` | `1.114` | *TBD (`encoder_v2`)* |
| `ug1k` STRM Stage-2 | Ext-LB + STRM (R6 leak-free) | `0.1496` (`Ultra 0.0761`, `R6 0.3284`) | `0.8189` | `12.8441` | `+1.1916` | `+1.5494` | `1.233` | *TBD (`encoder_v2`)* |
| `Spotify MPD` Pure-Audio (`STRM cap=2`) | `0%-CF (pure_audio_stage1)` | `0.0495` (`ZTA 0.0534`) | `0.8673` | `11.5659` | `+1.7379` | `-0.9419` | `1.042` | *TBD (`encoder_v2`)* |
| `Spotify MPD` LB-CF Transfer (`STRM cap=2`) | `LB-CF transfer (no_ext_pop)` | `0.0898` (`ZTA 0.1113`) | `0.9065` | `10.9439` | `+2.3599` | `-0.3199` | `0.971` | *TBD (`encoder_v2`)* |
| `Spotify MPD` LB-CF + Ext-Pop (`STRM cap=2`) | `LB-CF transfer (+ ext_pop)` | `0.1616` (`ZTA 0.0823`) | `0.9103` | `10.4638` | `+2.8400` | `+0.1602` | `0.845` | *TBD (`encoder_v2`)* |
| `library.db` (`mode=ro`) Unseen-Artist | Personal RO | `0.3695` | `0.5419` (`sticky 0.6471`) | `9.6706` | `0.0000` | n/a | `1000.0` | *TBD (`encoder_v2`)* |

### MagnaTagATune Official 12/1/3 + Unseen-Artist Linear Probes

| Head | Official ROC-AUC | Official PR-AUC (AP) | Unseen-Artist ROC-AUC | Unseen-Artist PR-AUC |
|---|---:|---:|---:|---:|
| `embeddings` (concat) | `0.9127` | `0.4562` | `0.9101` | `0.4316` |
| `stream_mix` | `0.9107` | `0.4542` | `0.9059` | `0.4277` |
| `mulan_emb` | `0.9087` | `0.4401` | `0.9056` | `0.4132` |
| `clap2_emb` | `0.9065` | `0.4470` | `0.9010` | `0.4221` |
| `cf_emb` | `0.8972` | `0.4199` | `0.8935` | `0.3882` |

### Key Eval Notes
- **`ug1k` MBID/NFKD Zero-Leakage Catalog Audit** vs `bench_p6`: `576` overlapping artist MBIDs (`964 / 25,200` tracks = `3.83%`, `91` ultra-underground tracks); external LB train users have `0` overlap with `ug1k` test users.
- **`library.db` (`mode=ro`) calibration note**: Because chronological `chrono_new_vs_skip_auc = 0.4006 < 0.50` (single-user distribution shift), disjoint chrono temperature calibration saturated at `tau = 1000.0` (uniform floor `9.6706` bits).
- **Stage-1 vs Stage-2 Non-Forgetting (`base_v12_s1.pt` vs `base_v12_s2.pt`)**: `exact_zero = False` because `v1.2` fine-tuned the trunk in Stage 2:
  - `stem_active`: `max_abs_diff = 0.2293`
  - `dynamics_16`: `max_abs_diff = 0.2107`
  - `clap2_emb`: `max_abs_diff = 0.0419`
  - `stream_compact`: `max_abs_diff = 0.0330`
  - `trajectory`: `max_abs_diff = 0.0319`
  - `mulan_emb`: `max_abs_diff = 0.0247`
  - (`cf_emb` shift = `0.2818`). **`encoder_v2_base` target**: `max_acoustic_abs_diff == 0.0` across all 7 acoustic heads.

---

## 2. Pillar 1: Top-k Sparse Autoencoder (SAE) Shortcut Auditor

Trained 5 Top-k SAEs (`n_latents = 2,048`, `k = 32`, `AuxK = 1/32`, 40 epochs on Radeon 8060S) strictly on 80% disjoint artists of `bench_p6` (`8,398` train tracks) and audited on the held-out 20% unseen artists (`1,849` eval tracks).

| Head | Recon $R^2$ | Recon Cos | $L_0$ | Dead % | Pop `max\|r\|` (Probe $R^2$) | `mix_db` `max\|r\|` (Probe $R^2$) | `dyn_16` `max\|r\|` (Probe $R^2$) | Tempo/Energy `max\|r\|` | Genre `max\|r\|` | Vocals `max\|r\|` (Probe $R^2$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cf_emb` (256-d) | `0.9316` | `0.9676` | `32.0` | `34.57%` | `0.2135` (`0.115`) | **`0.4431`** (`0.597`) | **`0.5304`** (`0.777`) | `0.4963` | **`0.5583`** (`hiphop_rnb`) | `0.4964` (`0.699`) |
| `mulan_emb` (512-d) | `0.7589` | `0.8735` | `32.0` | `3.12%` | `0.1740` (`0.059`) | `0.3110` (`0.679`) | `0.4103` (`0.857`) | `0.3471` | `0.4239` (`metal_punk`) | `0.3040` (`0.780`) |
| `clap2_emb` (512-d) | `0.7101` | `0.8449` | `32.0` | `0.39%` | `0.1615` (`-0.014`) | `0.2958` (`0.508`) | `0.3408` (`0.818`) | `0.2657` | `0.4448` (`hiphop_rnb`) | `0.2718` (`0.799`) |
| `stream_mix` (256-d) | `0.6227` | `0.7940` | `32.0` | `0.00%` | `0.1913` (`-0.049`) | `0.3237` (`0.608`) | `0.4493` (`0.835`) | `0.3144` | `0.4055` (`metal_punk`) | `0.2999` (`0.757`) |
| `concat` (1536-d) | `0.6986` | `0.8399` | `32.0` | `0.73%` | `0.1521` (`0.011`) | `0.3217` (`0.682`) | `0.3929` (`0.884`) | `0.3380` | `0.4190` (`hiphop_rnb`) | `0.3440` (`0.825`) |

### Shortcut Audit Takeaways
1. **No direct popularity shortcut**: Every head has `0.00%` active latents with `|r| > 0.30` against popularity (`max|r| = 0.15-0.21`), and held-out linear probe $R^2$ is near zero (`<= 0.059` on acoustic heads, `0.115` on `cf_emb`).
2. **Loudness/mastering (`mix_db`, `dynamics_16`) IS the primary confounder**: Single SAE latents in `cf_emb` reach `|r| = 0.443` on `mix_db` and `0.530` on `dyn16_10`, and linear probes recover `R^2 = 0.78-0.88` of `dynamics_16`. This validates `encoder_v2`'s `SpectralMasteringAug` (EQ/loudness invariance augmentation); we want `v2` to reduce `mix_db` single-latent `max|r|` while preserving genre/vocal monosemanticity.
3. **CF manifold bottleneck**: `cf_emb` has `34.57%` dead latents at `R^2 = 0.9316` (vs `0.0%-3.1%` dead latents on acoustic heads), confirming `cf_emb` occupies a much tighter, lower-effective-rank manifold than the acoustic heads.

---

## 3. Pillar 2: Layer-Wise Linear CKA & Depth Probes (512 Verified `.opus` Chunks)

Extracted mean-pooled hidden representations across all 13 trunk stages (`stem` + `layer_0..layer_11`) on 512 verified `bench_p6` middle chunks (`std = 0.8936`) on Radeon 8060S, with disjoint-artist train/eval probe splits.

| Trunk Stage | S1 vs S2 Cross-CKA | Adj CKA (`l -> l+1`) | Loudness `mix_db` ($R^2$) | Vocal Activity ($R^2$) | Crest Punch ($R^2$) | Macro Genre (ROC-AUC) | Vocal Binary (ROC-AUC) | Popularity ($R^2$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stem` | `0.9982` | `0.8278` | `0.4570` | `0.3781` | `0.5301` | `0.6320` | `0.8031` | `-0.5803` |
| `layer_0` | `0.9804` | `0.9115` | `0.5278` | `0.7269` | `0.5829` | `0.6325` | `0.8786` | `-0.7417` |
| `layer_1` | `0.9698` | `0.9278` | `0.5099` | `0.8291` | **`0.7138` (peak)** | `0.6431` | `0.8490` | `-0.7848` |
| `layer_2` | `0.9568` | `0.9352` | **`0.5370` (peak)** | **`0.8885` (peak)** | `0.6755` | `0.6414` | `0.8854` | `-0.7101` |
| `layer_3` | `0.9470` | `0.9204` | `0.4537` | `0.8792` | `0.6240` | `0.6551` | `0.9289` | `-0.7840` |
| `layer_4` | `0.9305` | `0.8921` | `0.4114` | `0.7916` | `0.5146` | `0.6820` | **`0.9612` (peak)** | `-0.6650` |
| `layer_5` | `0.8906` | `0.8347` | `0.3380` | `0.7841` | `0.4106` | **`0.6971` (peak)** | `0.9495` | `-0.3739` |
| `layer_6` | `0.7973` | `0.6680` | `0.3598` | `0.6944` | `0.3243` | `0.6775` | `0.9404` | `-0.4981` |
| `layer_7` | `0.7338` | `0.4789` | `0.2666` | `0.6466` | `0.0732` | `0.6529` | `0.9104` | `-0.5484` |
| `layer_8` | `0.5371` | `0.5006` | `0.2177` | `0.4037` | `0.0290` | `0.6742` | `0.9115` | `-0.5905` |
| `layer_9` | `0.5416` | `0.9823` | `-0.1624` | `0.2033` | `-0.1449` | `0.6615` | `0.8678` | `-0.3167` |
| `layer_10` | `0.5489` | `0.9658` | `0.1006` | `0.1915` | `0.0162` | `0.6446` | `0.8348` | `-0.2170` |
| `layer_11` | **`0.4804`** | n/a | `0.0414` | `0.1758` | `-0.1128` | `0.6217` | `0.8281` | `-0.1975` |

### Depth & Forgetting Takeaways
1. **Direct mechanistic proof of Stage-2 upper-trunk drift in `v1.2`**: `S1 vs S2 cross-CKA` falls from `0.9982` at `stem` to `0.8906` at `layer_5`, `0.5371` at `layer_8`, and `0.4804` at `layer_11`. All serving heads place low learned softmax weight on `layer_9..layer_11` (`0.045-0.072`), while `clap2` peaks at `layer_5/6` (`0.169/0.183`), `mulan` at `layer_6/7` (`0.135/0.130`), and `stream` at `layer_0/1` (`0.260/0.141`).
2. **Clean acoustic-to-semantic hierarchy**: Low-level mastering/energy (`crest_punch` peak `layer_1`, `mix_db` peak `layer_2`, `vocal_activity` peak `layer_2`) lives in early blocks; high-level semantics (`vocal_presence_binary` peak `layer_4 = 0.9612 AUC`, `macro_genre_tags` peak `layer_5 = 0.6971 AUC`) peak right in the mid-trunk where `mulan` and `clap2` attend.
3. **Zero linear popularity encoding in trunk**: `popularity_log` probe $R^2 < 0$ at every single trunk layer (`stem` through `layer_11`).

---

## 4. Pillar 3: Causal Head & Temporal Segment Ablations (`bench_p6` 1k)

Measured exact `bench_p6` 1k `cold_ndcg@20` and disjoint-val calibrated `bits_per_play` deltas (both fixed baseline `tau = 1.0322` direct causal intervention and re-calibrated `tau`) on the unweighted zero-shot multi-head EB-Ridge ranker (`baseline NDCG@20 = 0.05280`, `bits/play = 11.92630`, `saved vs uniform = +1.29918`, `saved vs pop = +0.26142`).

### Causal Head Ablation (Zero / Mean Ablation)

| Ablated Head | Zero NDCG@20 ($\Delta$) | Zero `bits/play` fixed $\tau$ ($\Delta$) | Zero `bits/play` recal $\tau$ ($\Delta$) |
|---|---:|---:|---:|
| `cf_emb` | `0.04873` (**`-0.00407`**) | `12.33416` (**`+0.40786`**) | `12.26374` (`+0.33744`) |
| `stream_mix` | `0.05196` (`-0.00084`) | `11.90862` (`-0.01768`) | `11.90706` (`-0.01924`) |
| `stream_stems` | `0.05257` (`-0.00023`) | `11.90867` (`-0.01763`) | `11.90751` (`-0.01879`) |
| `mulan_emb` | `0.05362` (`+0.00082`) | `11.87213` (`-0.05417`) | `11.85290` (`-0.07340`) |
| `clap2_emb` | `0.05457` (`+0.00177`) | `11.86883` (`-0.05747`) | `11.85039` (`-0.07591`) |

*(Note: Mean ablation matches zero ablation identically on EB-Ridge because EB-Ridge subtracts the background mean, so a constant head vector contributes zero score. Ablating `cf_emb` is by far the largest causal hit: `+0.4079` bits/play worse compression and `-0.00407` NDCG@20; in unweighted averaging without external taste precision, `clap2_emb`/`mulan_emb` slightly dilute `cf_emb`.)*

### Causal Temporal Chunk Ablation (3 Chunks: Early / Mid / Late)

| Ablated Chunk | Zero NDCG@20 ($\Delta$) | Zero `bits/play` fixed $\tau$ ($\Delta$) | Mean NDCG@20 ($\Delta$) | Mean `bits/play` fixed $\tau$ ($\Delta$) |
|---|---:|---:|---:|---:|
| `early_chunk_0` | `0.05111` (**`-0.00169`**) | `11.93603` (`+0.00973`) | `0.05155` (`-0.00125`) | `11.93685` (`+0.01055`) |
| `mid_chunk_1` | `0.05298` (`+0.00018`) | `11.92425` (`-0.00205`) | `0.05326` (`+0.00046`) | `11.92514` (`-0.00116`) |
| `late_chunk_2` | `0.05204` (`-0.00076`) | `11.95354` (**`+0.02724`**) | `0.05219` (`-0.00061`) | `11.95392` (**`+0.02762`**) |

### Live Trunk `K=6` Window Causal Cosine Drift (64 Tracks, Mean Ablation on 8060S)

| Window (2.5s slice of 15s chunk) | `mulan_emb` | `clap2_emb` | `cf_emb` | `stream_compact` |
|---|---:|---:|---:|---:|
| `window_0` (0.0-2.5s) | `0.0927` | **`0.4597`** | `0.0760` | `0.1577` |
| `window_1` (2.5-5.0s) | `0.0944` | `0.3671` | `0.0793` | `0.1601` |
| `window_2` (5.0-7.5s) | `0.1260` | `0.3602` | `0.1056` | `0.1676` |
| `window_3` (7.5-10.0s) | **`0.1402`** | `0.3290` | **`0.1158`** | **`0.1694`** |
| `window_4` (10.0-12.5s) | `0.1053` | `0.1478` | `0.0707` | `0.1605` |
| `window_5` (12.5-15.0s) | `0.0791` | **`0.0853`** | `0.0521` | `0.1465` |

- **Actionable finding for `encoder_v2`**: `clap2_emb` exhibits a **5.4x front-of-chunk causal skew** (`window_0 = 0.4597` vs `window_5 = 0.0853`), likely inherited from CLAP2's 10s crop window during Stage-1 distillation, while `stream_compact` (`0.1465-0.1694`) is almost perfectly uniform and `mulan_emb` / `cf_emb` peak symmetrically at the chunk center (`window_2/3`).

---

## 5. Chinchilla `L_inf` Parallel-GPU Scaling-Grid Plan (`--dry-run` Verified, 0 CU)

Verified via `scripts/run_scaling_grid_colab.py --dry-run --verify-chinchilla-smoke`:
- **Grid**: 3 model tiers (`25m = 24.85M`, `125m = 125.03M`, `250m = 283.96M` serving params) x 4 data fractions (`12.5%`, `25%`, `50%`, `100%` of `115k` cached HF teacher shards) = **12 cells**, `dof = 7`.
- **Identifiability Gate**: `|corr(log N, log D)| = 0.0000 < 0.70` (PASS).
- **Parallel 3-GPU LPT Load Balance**: `w0 = 418.1 PFLOPs` (5 cells), `w1 = 416.6 PFLOPs` (4 cells), `w2 = 427.0 PFLOPs` (3 cells); round-1 snipe strictly `("G4", "A100:HM", "A100", "H100")` (`round1_has_l4 = False`, `stop_on_exception = False`).
- **Synthetic `fit_chinchilla_bayes_floor` Recovery**: True `L_inf = 8.20` -> recovered `8.2156` (95% CI `[8.158, 8.267]`, `R^2 = 0.999995`, `identifiable = True`).
