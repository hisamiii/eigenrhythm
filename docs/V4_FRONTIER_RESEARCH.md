# EigenRhythm V4 Frontier ML Forensics & Post-V3 Research Roadmap

- **Date:** 2026-12-25
- **Branch:** `research/frontier-v4` (base `master @ 40b862f`, post-Audit-4 `CONDITIONAL-GO` for V3 Stages 1-3)
- **Scope:** Pure frontier ML forensics & post-`v3` algorithmic research to push 100% audio-inductive cold-start music discovery (zero test-time item-ID lookup tables, zero target CF leakage, sealed `final_test` untouched) from current baselines toward the **`70-80%` Bayes-optimal target band** (`bench_p6 cap2: 0.175-0.225`, `ug1k cold_ndcg@20: 0.260-0.315`, `ug1k uug_ndcg@20: 0.145-0.175`).
- **Methodology & Safety:** 100% CPU read-only forensic audit of primary eval logs, checkpoints/reports on disk, and source modules (`master @ 40b862f`), paired with primary-source arXiv verification of 2024-2026 frontier literature. Zero GPU/TPU/Colab invocations, zero `final_test` access, zero SQLite writes (`?mode=ro` only).

---

## 0. Executive Summary: Where the Biggest `bps` Are Still Left on the Table

Across `v1 -> v2 (#622b / #714) -> v3 (#731 v1/v2, #774, #819)`, `eigenrhythm` has already crossed a major milestone: under Audit #3 `P0-1` eigen-scaled whitening, `#714` (`#622b` + Whisper vocal + inductive CF) beats the legacy 4-teacher `S2w2` ensemble on every cold-start headliner (`bench_p6 cap2/peak: 0.12862 / 0.14380` vs `0.12620 / 0.14019`; `ug1k cold/uug: 0.19711 / 0.10068` vs `0.19660 / 0.09866`; `cov@20 +2.88 pp`). Yet our gap to the `70-80%` Bayes-optimal band remains **`+464 to +964 bps` on `bench_p6`** and **`+629 to +1,179 bps` on `ug1k`** (pure-audio `0%-CF` currently sits at `60.25-61.56%` of its point-estimate Bayes floor `L_inf = 11.8128 bpp`).

Direct forensic inspection of real eval logs on disk and line-by-line code audits on `master @ 40b862f` expose **six structural, non-systems bottlenecks** that bound `v3` even after all 13 `V6E1` systems P0 blockers were closed:

1. **Top-200/500 Stage-2 Reranking Oracle Gap (`+3,599 to +5,000 bps` raw Oracle headroom; Stage-4 `H2` unported on `master`):** Stage-1 already puts a true unseen-artist hit inside Top-200 for `87.5%` of users (`95.4-96.0%` inside Top-500, Oracle `cap=2` NDCG@20 = `0.5039@200 / 0.6573@500`), yet existing Stage-2 captures only `24.6-30.8%` of Oracle and collapses `-27.3%` on strict 0-play artists due to memorized `cf_s` training and `bce_weight=0.20`.
2. **Code-Verified `v3` Step-0 Aspect Compression & Incomplete In-Context Ridge (`-77.5 to -125.6 bps` thrown away before step 1):**
   - `AspectTapAdapterBank` (`src/eigenrhythm/encoder_v3/model.py:276-286`) randomly projects `1,472-d` `[mulan(512), clap2_l(960)]` into a single `256-d` slot (`5.75x` compression!), while dedicating 4 of 8 aspects (`[0, 1, 3, 4]`) to duplicated cone-collapsed `mert`/`clap2` (`||mu|| = 0.98-0.99`), degraded `stream_compact`, and `dynamics_16`. This directly explains why `v3_init` 8-aspect trails `#622b` 5-head by `-77.5..-125.6 bps` and why top-4 `[7,6,2,5]` jumped `+25.3 / +60.8 bps` in `#819` while still lagging 5-head!
   - `AudioHSTUColBERT`'s differentiable in-context Ridge (`src/eigenrhythm/audio_hstu/model.py:1553-1565`) **omits the full-catalog background Gram `(bg * L) * G_all`** (present in `unified_v3.py:760`), solves 8 uncoupled `(256, 256)` systems with fixed `lam_a` regardless of `L`, drops recency/tier/negative terms, and blindly L2-normalizes `sol_r` (destroying per-aspect SNR weighting).
3. **2.7x Inductive 0-Play-Artist Collapse & 90% Un-Graphed Audio Lake (`+526 to +721 bps` PA-to-CF gap):** `wave0_multi_source_mega` covers only `63,467` tracks (`<10%` of the new 700k audio lake), leaving `>636k` tracks with zero taste edges. Meanwhile `external_lb_cf.py:936` clips 100% of conditional hard-negative edges (`B_ij < 0`) to zero, `P0-1` `eps=0.005` on CF drops `-170..-264 bps` global `ROC-AUC`, and raw mainstream-fitted `P_eb` (`cond=98.5, r=-0.727` vs popularity) penalizes Long-Tail by `-30.2%`.
4. **3x Instrumental Genre Ceiling & Unrouted Cross-Modal Vocals (`non_ascii` `3.0x` miss rate; `jazz_ambient_exp` `0.1098` vs `metal` `0.3285`):** `Qwen3-ASR-1.7B AuT` already delivers `+145.2 bps` PA (`0.15110`, beating Whisper by `+60.7 bps` at `3.1x` speed) and `+34.8 bps` past `4T S2w2` (`0.19578`), yet `v3` lacks modality-completeness-aware MoE routing (`MAMEX`) to steer vocal tracks to `AuT` and non-vocal `electronic`/`jazz` tracks to `32 kHz` stereo dual-res / craft experts (cutting `low_voc_fp` `-33.5%`).
5. **Untapped Full-Length (`2-5m`) Acoustic Arc & `4.55x` Intra-Track Chunk Jitter:** `#751` (`raw_audio_731`) already staged `148,628` full-length tracks (`99.97%`, `612.9 GiB`, median `220.3s`), yet zero evaluated checkpoints have trained on full songs, `SongStructureAggNet` caps at `S_max=6` (`90s`, dropping `59%` of median full songs), `3x15s` misses `81.4%` of full tracks and `100%` of the `0-29s` intro skip zone, and full-vs-preview domain leakage sits at `0.9092` ROC-AUC.
6. **Training-vs-Eval Objective, Negative-Mining & Calibration Mismatches:** `wave0` has `gini = 0.95211` (`top 10% = 94.6%`) and `99.02%` zero-skip users (starving `SkipVetoHead` while `outputs/lb_2852_skips` already mined `184,851` exact skips + `515,528` OAD + `1,315,599` abandons!), `AudioHSTULoss` averages all `k_causal=24` positives into one scalar `p_mean_hn` in `l_hard_neg` (`audio_hstu/losses.py:338`), greedy `cap=2` evicts `1,138` hits (`629` sticky) across `31.7%` of users, and `zscore_rows` produces a **`7.6x` inverted cross-user calibration** (`light_25_40` top-1 `z=+6.57` at `7.5% P@1` vs `heavy_201p` `+4.31` at `57.2% P@1`).

---

## 1. Forensic Audit of `v1 -> v2 (#622b / #714) -> v3 (#731 / #774 / #819)` Failure Modes & Ceiling Gaps

### 1.1 Grounded Cross-Generation Scoreboard (Primary On-Disk Logs, Zero Leakage, `final_test` Untouched)

| Generation / Checkpoint | Eval Protocol & Regime | `bench_p6` `cap2` / `peak` | `bench_p6` `AUC` | `ug1k` `cold@20` | `ug1k` `uug@20` | `ug1k` `AUC` | Primary Source on Disk |
|---|---|---:|---:|---:|---:|---:|---|
| **V1 (`#530` `encoder_v1` v1.2)** | Broken raw teacher norm + `pw` as BCE label + mono-vs-stereo LN shift | Collapse (`P7-01..P7-08`) | -- | -- | -- | -- | `docs/ML_SILENT_BUG_AUDIT.md` |
| **V2 (`v2.3-w4-wide`)** | Pure Audio (`0%-CF`), pre-P0-1 | `0.04555` / `0.04997` | `0.8011` | `0.13538` | `-76.8 bps` vs 4T | -- | `outputs/v23_failure_audit/FAILURE_AUDIT.md` |
| **V2 (`#622b` 5-head PA)** | Pure Audio (`0%-CF`), post-`P0-1` (`eps=0.005`) | `0.04552` (`0.05606` v2 eval) / `0.06583` | `0.7892` | `0.14384` (`0.14411`) | `0.03572` (`0.03040`) | `0.8255` | `outputs/p01_whitening_reeval/summary.md`, `STATUS-HISTORY.md` |
| **V2 (`#714` = `#622b`+Whisper+ind-CF)** | Audio + Vocal + Ind-CF, post-`P0-1` | **`0.12862`** / **`0.14380`** | `0.8528` (`-264 bps` vs pre-P0-1) | **`0.19711`** | **`0.10068`** | `0.8445` (`-170 bps`) | `outputs/p01_whitening_reeval/metrics.json` |
| **V2+AuT (Bet 1.2 Shootout)** | `#622b` + `Qwen3-ASR-1.7B AuT` (`ug1k` PA / S2w2) | -- | -- | `0.15110` PA / `0.19578` S2w2 | `0.08615` PA / `0.09983` S2w2 | `0.8403` / `0.8622` | `outputs/bet12_vocal_shootout/REPORT.md` |
| **V3 (`#731 v1` Phase-1 / Phase-2)** | `AudioHSTU-ColBERT` raw MaxSim (collapsed) | `0.01763` / `0.00715` | `0.7003` / `0.6236` | `0.01874` / `0.01111` | `0.00230` / `0.00048` | `0.6056` / `0.5160` | `STATUS-HISTORY.md` |
| **V3 (`#731 v2` Phase-1 `allow_only` ZCA)** | Post-5-bug fix, step 3500 (`eval_refit +art_coh`) | `0.03535` (`0.03357`) | `0.7513` (`0.7702`) | `0.10906` (`0.11691`) | `0.02333` (`0.02607`) | `0.7993` (`0.8033`) | `STATUS-HISTORY.md`, `eigenrhythm.md` |
| **V3 (`#731 v2` Phase-2 `latest` st150)** | Raw MaxSim (mean-shift cone) / Re-centered P0-1 Ridge | `0.02408` / **`0.05310`** | `0.7281` / **`0.7967`** | `0.03277` / **`0.13391`** | `0.00630` / `0.02916` | `0.6811` / `0.8234` | `STATUS-HISTORY.md` |
| **V3 (`#774` Inductive Stack)** | In-domain 5-fold LME QueryBank + top-4 `[7,6,2,5]` + arc/dyn | **`0.06363`** / `0.07524` | **`0.8002`** | **`0.15956`** | -- | **`0.8271`** | `eigenrhythm.md` (note: OOD transfer `-35.9 / -6.7 bps`) |
| **V3 (`#819` Bake-Off, post-`4370974`)** | Tighter artist-sibling `allow_mask`: 8-asp vs top-4 `[7,6,2,5]` vs 5-head | `0.05521` -> **`0.05774`** (`+25.3`) vs `0.06010` | -- | `0.12353` -> **`0.12961`** (`+60.8`) vs `0.13128` | -- | -- | `outputs/tastexfmr_bakeoff/BAKEOFF_REPORT.md` |
| **North-Star Target (`70-80%` Bayes)** | Full-length V4 + Bi-Level Ridge + OOF Stage-2 | **`0.175-0.225`** | **`>= 0.89`** | **`0.260-0.315`** | **`0.145-0.175`** | **`>= 0.88`** | `eigenrhythm.md`, `docs/BAYES_OOD_SCALING_ANALYSIS.md` |

> **Protocol Drift Note (`A0_DRIFT_FINDINGS.md`):** Commit `4370974` tightened `build_eval_allow_mask` to exclude artist siblings in addition to test tracks, shifting absolute `ug1k` ref `#622b` 5-head from `0.14411 -> 0.13116` (`-130 bps`) and `bench_p6` from `0.05606 -> 0.06075` (`+47 bps`). All `v4` comparisons MUST use matched post-`4370974` in-run `A0` anchors.

### 1.2 Quantitative Ceiling & Failure Decomposition Across All 5 Mandate Axes

#### Axis 1: Cold-Start Tracks / Long-Tail Artists vs Head Popularity Bias
- **2.7x Strict 0-Play-Artist Inductive Collapse (`FAILURE_MODES_DEEP_AUDIT.md`, FM-1):** On 258-user strict 5-fold 0-play-artist holdout, seen-artist CF training (`0.1256` Flagship / `0.1585` Peak) plunges **`-62.8% / -67.2%`** to `0.0467 / 0.0520` (no better than zero-CF pure audio `0.0492` on 1k!). On Regime 6 (0-play tracks), `68.9%` (`1,411/2,049`) belong to seen artists (`Rec@20 -48.7%`, `0.0491 -> 0.0252`), while the `31.1%` (`638/2,049`) truly unseen-artist tracks score **`0.6169` CF-neighbor AUC -- worse than frozen pure `MuLan` (`0.6451`) and `CLAP2-L` (`0.7426`)**!
- **Disguised Popularity Bias in `P_eb` & Depth-Shrunk LOO (`FMDA FM-2`):**
  - `P_eb[cf_s]` (`cond = 98.5`, `cf_m cond = 120.1`) strongly correlates with inverse popularity: **`Spearman(x^T P_eb x, log1p(ext_lb_40k_users)) = -0.7269`**. Dropping `P_eb` (`eb_mix = 0`) lifts Long-Tail NDCG@20 by **`+30.2%`** (`0.0192 -> 0.0250`), Catalog Coverage@20 by **`+11.4 pp`** (`32.5% -> 43.9%`), and drops Gini@20 by `-0.062` (`0.8791 -> 0.8173`).
  - Catalog artist depth correlates with popularity at `Spearman rho = +0.5762` (`depth=1` median `27` LB users vs `depth>=11` median `378` = `14.0x`). Turning on `artist_coherence_scale_preserve=True` dropped `bench_p6` `-282 bps` (`0.1518 -> 0.1236`) while lifting Long-Tail **`+16.9%`** (`0.0195 -> 0.0228`), exposing popularity variance leakage in unpreserved LOO.
- **Underground & Long-Tail Attrition (`BENCHMARK_1K_FAILURE_AUDIT.md`, `FAILURE_AUDIT.md`, `BENCHMARK_UNDERGROUND_1K.md`):**
  - On `bench_p6`, `Q1 obscure` users lose **`-562 bps` ROC-AUC** (`0.8459` vs `Q4 mainstream 0.9021`, `p = 7.1e-10`) and **`-28.0%` Stage-1 Recall@200** (`0.3231` vs `0.4488`).
  - On `ug1k`, `v2.3` lost `ultra_underground` (`5-40` listeners) across **5/5 stages** (`-67.9 to -118.1 bps`), even when winning `indie` by `+162.3 bps`.
  - **Acoustic-disconnect worst-100 (`bench_p6`):** `train_test_audio_cos` separates worst-100 (`0.0109`, `AUC=0.6062`) from best-100 (`0.1169`, `AUC=0.9873`) at **`Spearman rho = +0.7076 (p = 1e-152)`**. `Tidal v2` rescues **`61.0%`** and `EASE^R` rescues **`50.0%`** of these 100 users (`1,443` tracks = `4.65%` of all test tracks, `494` sticky), proving multi-hop cultural CF bridges exist even where 1-hop acoustic cosine is ~0.
  - **Extreme Genre & Multilingual Gaps:** `non_ascii` tracks suffer **`3.0x` miss overrepresentation** (`10.04%` vs `3.36%`, `p = 1.1e-7`) and `-102.1 bps` probe AUC drop (`p6`). Instrumental / low-vocal genres collapse: `bench_p6` `electronic` (`37.3%` vocal-inactive) gets `0.0222` PA (`2.7x` below `pop`), `0.2454` R@200; `ug1k` `jazz_ambient_exp` gets `0.1098` Flagship (`3.0x` below `metal_punk_hardcore 0.3285`).
- **Pre-L2 Norm Growth & Mega-Graph Concentration:** `wave0_multi_source_mega` (`563,794` train users / `153.7M` events) has **`gini = 0.95211`** (top 1% = `57.23%`, top 10% = `94.61%`, bottom 50% = `0.094%`, `log-Q` span `14.05` nats). In `#731` Phase-2, pre-L2 norm vs play-count correlation jumped from `-0.0458 -> +0.2888` (`bench_p6`) and `-0.0028 -> +0.1350` (`ug1k`), directly confirming Atamanyuk (`arXiv:2612.08068`).

#### Axis 2: Short-History vs Power-User Personalization, Eclecticism & Single-Vector Bottleneck
- **Light-User Variance Deficit (`BENCHMARK_1K_FAILURE_AUDIT.md §4.1`):** `light_25_40` (`n=334`, `33.4%` of users) trails `heavy_201p` (`n=166`, `16.6%`) by **`-514 bps` ROC-AUC** (`0.8423` vs `0.8937`) and loses to warm `EASE^R` (`0.0858` vs `0.1090`), while `heavy_201p` crushes `EASE^R` (`0.4464` Peak vs `0.3722`) and drives **`43.8%`** of headline 1k NDCG@20 (`light_25_40` drives only `19.1%`, a `2.6x` tuning bias toward power users!). In $D=384\text{--}512$ whitened dims with $L=25\text{--}40$ ($D/L \approx 10\text{--}20$), fixed `lam`/`eb_mix` overfits ~350 null nuisance directions.
- **7.6x Inverted Cross-User Calibration (`FMDA FM-7`):** Standard `zscore_rows` gives `light_25_40` the **highest** `top1_z` (`+6.57`) despite the **lowest** `P@1` (`7.5%`, `Hit@20=39.5%`), while `heavy_201p` gets the **lowest** `top1_z` (`+4.31`, `-2.26 sigma`) despite **`57.2%` `P@1` (`7.6x` higher!)** and `94.0%` `Hit@20`. Within `light_25_40`, confidence IS real (`Spearman(top1_z, Hit@20) = +0.3365, p=2.76e-10`), proving calibration is fixable via Ridge posterior uncertainty!
- **Eclectic User Rank Wall vs Amortization Gap (`FAILURE_AUDIT.md §1B`, `DEEP_ARCH_RESEARCH_2026.md §2.2`, `BAKEOFF_REPORT.md`):**
  - Shared-trunk rank collapse (`v2.3` composite `PR = 359.0` vs `4T 845.5` on `ug1k`, `2.36x` drop; `#622c` `comp_4head_pr` fell `141.26 -> 93.39` from step 790 to 1600, `native_cf512_pr` stuck at `50.0/512`) hits eclectic `Q4` users **`3.5x-7x` harder** (`Q1 -86 bps` -> `Q4 -270 bps` PA; `S2w2 Q1 +10 bps` -> `Q4 -205 bps`).
  - Theoretical lower bound (`arXiv:2606.23475`): approximating multi-vector Chamfer similarity ($\max_y \langle x, y\rangle$) within $\epsilon$ via a single dot product requires $D = (\epsilon^2 m)^{\Omega(1/\epsilon)}$. Empirically, `568` tracks (`1.83%`, `165` sticky) missed by global Ridge Top-500 are rescued `<200` by Local Top-3 MaxSim, and multi-vector `Head B` beats `Head A` Ridge by `+45%` on `chrono_new` and `+61%` on `long_tail`.
  - **The Crucial Reconciliation (`#819` Bake-Off + ICL Theory):** Why did EVERY standalone neural / fast-weight user model (`AudioHSTU-ColBERT` `-166 bps`, `B1 Gated DeltaNet` `-313..-906 bps`, `B2 Longhorn` `-196..-460 bps`, `C1 ParaTTT` `-215..-341 bps`) STILL lose to closed-form Ridge? Because per-user inference on frozen continuous embeddings is a **per-user convex optimization problem** (`(X_p^T W X_p + bg*L*G + lam*P)^{-1} X_p^T w`), and transformers only approximate Ridge iteratively (`arXiv:2212.07677`, `2211.15661`), paying an **amortization gap** on every user! Even inside `AudioHSTUColBERT`'s own in-context Ridge (`audio_hstu/model.py:1553-1565`), **four code-verified omissions** keep it below `unified_v3.py`: (1) missing catalog background Gram `(bg * L) * G_all`, (2) 8 decoupled `(256, 256)` solves ignoring cross-aspect covariance & negative items, (3) blind L2-normalization of `sol_r` wiping out per-aspect SNR weighting, and (4) `sm_w = log1p(plays)` ignoring recency/tier weights and length-adaptive `lam(L)`.

#### Axis 3: Multi-Teacher Fusion & Untapped Nonlinear / Cross-Modal Interactions
- **Exact Code-Verified Root Cause of Why Ridge Top-4 `[7, 6, 2, 5]` Beat 8-Aspect by `+25.3 / +60.8 bps`:**
  Inspecting `AspectTapAdapterBank.forward` (`src/eigenrhythm/encoder_v3/model.py:249-286`) reveals two compounding step-0 defects:
  1. **Aspect SNR asymmetry & duplication:** Top-4 `[7, 6, 2, 5]` (`v_taste_direct = cf_emb[:256]`, `v_semantic_mood = [mulan, clap2_l]`, `v_vocal_lyric = [vocal_m, mulan]`, `v_section_arc = [ac_mrl, mix_std, traj_s]`) carry 100% of the high-SNR semantic and CF-aligned heads. Bottom-4 `[0, 1, 3, 4]` duplicate `#622b`'s cone-collapsed `mert` (`||mu||=0.989`, duplicated across `0` and `3`), cone-collapsed `clap2` (`||mu||=0.978`), degraded `stream_compact` (solo `omar_w = 0.0755` vs `0.1107` in `v23_s1`), and weak `dynamics_16` (solo `0.0179`)!
  2. **Catastrophic step-0 Johnson-Lindenstrauss squash:** `v_semantic_mood` concatenates `mulan (512) + clap2_l (960) = 1,472-d` (combined PR `> 700`, explaining `>90%` of pure-audio ranking per `#619 GAP_DIAGNOSIS`) and squashes it through an **untrained random orthogonal `Linear(1472, 256)`** (`5.75x` compression!). That single step-0 bottleneck causes `v3_init` 8-aspect P0-1 (`0.13192 / 0.05182`; post-`4370974` `0.12353 / 0.05521`) to lose **`-77.5 to -125.6 bps` `ug1k` / `-47.3 to -48.9 bps` `bench_p6`** vs the exact same trunk's 5-head P0-1 (`0.14448 / 0.05655`; post-`4370974` `0.13128 / 0.06010`) -- and even top-4 `[7, 6, 2, 5]` (`0.12961 / 0.05774`) STILL sits `-16.7 / -23.6 bps` below 5-head!
- **Quantified Untapped Cross-Modal & Nonlinear Signals:**
  - **`Qwen3-ASR-1.7B AuT` (`314M`, Apache-2.0) + Nonlinear Vocal-Activity Gating (`outputs/bet12_vocal_shootout/REPORT.md`):** Extracts `3.1x` faster than Whisper (`19.27 trk/s` on `8060S`, `~2.0 hr` for 141k), lifts `ug1k` PA by **`+119.8 bps` ungated (`0.14856`)** and **`+145.2 bps` score-gated (`0.15110`, `+60.7 bps` over Whisper!)**, lifts `S2w2` to **`0.19578` (`+34.8 bps` past `4T S2w2`, 4/4 gates PASS)**, lifts `non_ascii` 5-fold probe `0.6946 -> 0.7690`, and nonlinear `stem_active x vocal` gating slashes `low_voc_fp` by **`-33.5%` (`0.2747 -> 0.1827`)**! *(Mandatory fix before 700k extraction: RMS-normalize waveforms first, since unnormalized `vocal_orth` flagged `r(mix_db) = 0.5862 > 0.50`.)*
  - **`CLAP2-L` & `MuLan` Orthogonal Residuals (`FAILURE_AUDIT.md §3B`):** `32.6%` (`p6`) / `25.5%` (`ug1k`) of `clap2_l` variance is orthogonal to all 4 `v2.3` heads combined; orthogonal `R_clap2` alone predicts `Audiobox` production aesthetics at `PC R^2 = 0.508 / CE = 0.469 / CU = 0.461`, 50 fine-grained MusicBrainz tags at `0.7128` AUC (`synthwave 0.893`, `post-rock 0.784`, `dream pop 0.797`), and `non_ascii` at `0.7323` AUC.
  - **Acoustic Craft, Stems & Un-squashed `32 kHz` Stereo Input (`AISR §2.1`, `DAR26 §2.1`):** Current `24 kHz` mono Opus (`32.5 kbps`) brickwalls at `12.2 kHz` (`71.89 dB` Mid LSD in `12-16 kHz`), destroys `100%` of stereo (`130.69 dB` Side LSD, zeroing `20.8%` of audio channels), and single `n_fft=2048` leaves bass `C1-C3` adj-semitone cosine at `0.879` (`<197 Hz` unresolved). Switching to `32 kHz` stereo dual-res (`n_fft=512 + 4096`, `bass cos 0.747`, faster on CPU!) + `BS-RoFormer` clean stem ratios + `Audiobox`/`RelFx` craft targets attacks the `3x` instrumental (`electronic`/`jazz_ambient_exp`) gap directly.
  - **Linear-Only Fusion Misses Candidate x User-Modality Interactions:** Adding `#622b`'s own `stem_active` interaction (`user_voc_act * voc_act_cand`) inside Stage-2 lifted `bench_p6 cold_cap2` by `+527 bps` (`0.12162 -> 0.12689`, `bet12_vocal_prod_pilot/REPORT.md`), proving cross-modal multiplicative gating between user profile and candidate modality completeness is a major untapped lever.

#### Axis 4: 30s Preview vs Full-Length (`2-5m`) Acoustic Arc Representation
- **Massive Untapped Full-Length Asset Already Staged:** `#751` (`raw_audio_731`) finished **`148,628 / 148,675` (`99.97%`, `612.9 GiB`, median `220.3s`)** + `raw_audio_788_netlabels` (`146 GB` full-length) alongside `500,268` iTunes previews (`480 GiB`), totaling `~16k` audio hours (`13x` old 1.2k h). Yet **every single evaluated checkpoint (`#622b`, `#714`, `#731 v1/v2`) was trained exclusively on 30s previews (`W=2`)!**
- **Quantified Full-Track Blind Spots & Domain Leakage (`AISR §1.1-1.3`):**
  - Full tracks have median `226-242s` (`p90 = 340-356s`). `3x15s` misses **`81.4%`** of audio, skips the first **`29.1s` median (`40.9s` p90)** (100% of intros / skip-trigger zone), misses the last `45.7s`, and scrambles chunk order on `18.5%` of tracks.
  - Even `EncoderV3`'s `SongStructureAggNet` (`S_max = 6` `15s` windows = `90s` max) discards **`59%`** of a median `220s` song (`74%` of p90 songs) -- even though **`v_section_arc` was already the #1 solo aspect** in `#731 v1` (`0.01623 / 0.02080`)!
  - **Severe Full-vs-Preview Shortcut:** Cross-chunk stats classify full vs 30s preview at **`0.9092-0.9126` ROC-AUC** (`MuLan std` alone `0.768`, `peak-early` dB jump `8.7x` larger on full tracks, `voc_flip` `2.7x` larger), causing `22x` over-selection of full-length tracks (`43.3%` of Top-30 from `2.0%` of candidates).
  - **4.55x Intra-Track Chunk Jitter (`FAILURE_AUDIT.md §3B`):** `v2.3` `CLAP2` chunk spread (`0.4678`) is `4.55x` teacher spread (`0.1028`), collapsing `chunk_dev R^2` (`0.83 -> 0.24` MuLan, `0.65 -> 0.19` CLAP2) and correlating at **`Spearman r = -0.4699`** with `kNN@20` neighborhood distortion. Going from 1 chunk (`0-15s`) to 2 non-overlapping chunks (`0-30s`) already yielded `+15.7%` Cold NDCG, `+269 bps` AUC, and `+24.3%` Sticky NDCG (`AISR §1.2`), showing huge sensitivity to multi-section coverage when jitter is controlled.

#### Axis 5: Loss, Hard-Negative Mining, Calibration & `online_ug1k` Objective Mismatch
- **Sampled-Softmax & In-Batch False-Negative Pathologies (`audio_hstu/losses.py`, `train_731_v6e1.py`):**
  1. **Mean-pooled hard-negative bug (`audio_hstu/losses.py:338`):** `p_mean_hn = (log_f * target_dist).sum(dim=-1, keepdim=True)` collapses all `k_causal=24` future positives across multiple user genres into a **single average scalar** before contrasting against top-16 hard negatives -- smearing gradients across easy and hard positives!
  2. **Unmasked cross-user/same-artist false negatives in `C=1536`:** While own-history poisoning (`self_exclude_mask_live`) was fixed, candidate pools still treat other tracks by the user's future/seen artists and strong co-listen neighbors as hard negatives (on `B=384` RDLAE batches, `59.2` unmasked collisions/batch corrupted `14.2%` of rows, `ML_SILENT_BUG_AUDIT.md RET-02`).
  3. **Zero negative CF edges (`external_lb_cf.py:936`):** 100% of `B_ij < 0` conditional hard negatives in `RDLAE` are clipped to `0`, throwing away the cleanest possible acoustic-confuser hard negatives! (Switching from easy to 50% in-genre hard negatives previously boosted `Head B` overall **`+114%`**, `chrono_new +62%`, `long_tail +58%`!)
  4. **Skip-signal starvation (`wave0` vs `lb_2852_skips`):** `wave0_multi_source_mega` has only `39,778` rapid-advance skips (`0.026%` of `153.7M` events; **`99.02%` of users have zero future skips**, `skip_neg_mean = 0.23/batch` vs `75.78` OAD), starving `SkipVetoHead` -- even though `outputs/lb_2852_skips` **already mined `184,851` exact skips + `515,528` shared OAD + `1,315,599` abandoned plays** from 112k LB users!
- **Training Loss vs `online_ug1k` & `bench_p6` Metric Mismatch:**
  - Training optimizes multi-positive sampled softmax over a `gini = 0.952` head-heavy graph (`pop_prior_alpha=0.50`), whereas `ug1k` evaluates unseen-artist Top-20 NDCG over an underground-capped (`<= 250` listeners) catalog and `bench_p6` evaluates artist-capped (`cap=2`) Top-20 NDCG.
  - **38.2% Wasted Top-20 Gradient (`FMDA FM-3`):** `94.5%` of train users have `>2` tracks from one artist in Stage-1 Top-20; `38.2%` (`1,263/3,307`) of Top-20 positives sit at artist rank `>=3`, wasting gradient on slots greedy `cap=2` immediately discards, while greedy `cap=2` itself evicts `1,138` hits (`629` sticky) across `31.7%` of users!
  - **Whitening Tradeoff (`outputs/p01_whitening_reeval/summary.md`):** `P0-1` `eps_ratio = 0.005` on CF heads lifted top-20 `NDCG@20` (`+15..+75 bps`), `coverage@20` (`+1.1..+3.2 pp`), and `uug`, but over-amplified trailing noise eigenvectors (PR `381/384 = 99.2%` flat), dropping global `cold_roc_auc` by **`-170 to -264 bps`** identically on both `#714` and `4T`.
  - **Phase-2 Mean-Shift Cone Collapse (`STATUS-HISTORY.md`):** `#731 v2` Phase-2 actually **improved** the encoder under re-centered P0-1 Ridge (`ug1k 0.13192 -> 0.13391`, `bench_p6 0.05182 -> 0.05310`, `AUC +98 bps`), while raw MaxSim collapsed (`0.03277`) due to frozen step-0 `aspect_zca_mu`, `20x`-weak `loss_aux` vs InfoNCE, and only `150` Phase-2 steps (`0.85%` of 1 epoch on `564k` users!).

### 1.3 Bayes-Floor & Scaling-Law Reality Check (`docs/BAYES_OOD_SCALING_ANALYSIS.md`)

- **Pure Audio (`0%-CF`) Fitted Law (`R^2 = 0.9856, RMSE = 0.00933 bpp`):**
  $$\text{bpp}(N, D) = 11.8128 + 14.6799 \cdot N^{-0.2478} + 2.9130 \cdot D^{-0.1670}$$
  - At `(284M, 106.3k)`, pure audio sits at `12.3559 bpp` = **`61.56%`** of point-estimate Bayes optimal (`95% CI [6.6%, 83.7%]`, because `L_inf` CI spans `[0.0, 12.186]`).
  - **Data-limited (`74.5%` data excess):** Params alone cap at `70.15%` at $N \to \infty$ on `106k` tracks. Reaching `70%` at `250M` needs `~727k` tracks -- which our **700k audio lake (`148.6k` full + `146 GB` netlabels + `500.3k` previews) now achieves!** Reaching `80%` pure-audio under the *old* 30s 4T floor requires `>= 1.17M` tracks even at $N \to \infty$ (`29.7M` at 250M).
  - **Two strategic consequences for V4:** (1) Pin `L_inf` immediately with `D = 2x/4x` (`212k/425k`) grid points before any `>500M` param scaling; (2) **Shift `L_inf` downward AND exploit the inductive-CF regime** (`STRM S2` already hits `11.581 bpp < 11.813` pure-audio `L_inf`!) by injecting orthogonal modalities (`Qwen3-ASR AuT`, full-length `2-5m` `SongFormer` arc, `32 kHz` stereo craft) + bi-level Ridge + OOF Top-500 reranking!

---

## 2. Frontier 2025-2026 Literature Survey (Primary-Source Verified)

Every paper below was verified against primary arXiv records (Section 6 verification table) and filtered strictly through `eigenrhythm`'s **100% audio-inductive, zero-CF-at-inference, zero-leakage cold-start contract**.

### 2.1 Sequential & Generative Recommendation (`HSTU` / `ULTRA-HSTU` / `OneRec` / `SpecGR`)
- **`HSTU` (`arXiv:2402.17152`, Zhai et al., ICML 2024)** & **`ULTRA-HSTU` (`arXiv:2602.16986`, Ding et al., Feb 2026):** Pointwise aggregated attention scales recommendation like LLMs; `ULTRA-HSTU` introduces Semi-Local Attention (`SLA`) and non-interleaved sequences for `5x` faster training / `21x` faster inference and `+4-8%` production lift. **Verdict for `eigenrhythm`:** Useful ONLY for ultra-long (`L > 512`) **Stage-2 reranker / session-context** encoders, NOT as a standalone Stage-1 retriever replacing closed-form Ridge (our `#819` bake-off + ICL theory prove standalone amortized sequence models pay a `-166..-906 bps` amortization gap on continuous cold-start embeddings).
- **`OneRec` (`arXiv:2502.18965`) / `OneRec-V2` (`arXiv:2508.20900`, Kuaishou 2025):** Unifies retrieve-and-rank with an 8B decoder + iterative preference alignment. Overkill and ID-coupled for our zero-CF cold-start audio setting.
- **`SpecGR / SpecGR++` (`arXiv:2410.02939`, Ding et al.):** Directly relevant architectural blueprint! Uses a fast **inductive continuous drafter** to propose cold items and a **neural listwise verifier** to rerank them -- directly mirroring our **Exact Bi-Level Ridge Stage-1 Drafter + OOF Cross-Candidate SetRank Stage-2 Verifier** (`Exp #1` + `Exp #2`)!

### 2.2 Semantic IDs / TIGER / RQ-VAE & Cold-Start Failure Modes
- **`Can Generative Recommendation Reach Cold Items?` (`arXiv:2607.21101`, Jul 2026):** Evaluates RQ-VAE / Semantic-ID (SID) generative recommenders (`TIGER`, `LETTER`) under a strict temporal cold-start protocol. **Critical finding:** Autoregressive SID decoders suffer **cold-start collapse** on new items with unseen atomic tokens or unsupported SID paths because the decoder defaults heavily to high-frequency seen code paths! Even `DIGER` (differentiable Gumbel SIDs, 2026) targets warm/semi-cold catalogs where item IDs carry behavioral trajectories.
- **Verdict for `eigenrhythm`:** **KILL pure discrete SID / TIGER / RQ-VAE retrieval** under our 100% audio-inductive 0-play-artist contract. Continuous high-PR whitened aspect spaces (`PR >= 800-1,200`) + exact Ridge retrieval preserve fine-grained cold-item geometry without quantization collisions or unsupported-path unreachability.

### 2.3 Multi-Interest User Representations vs Single-Vector Bottleneck
- **Theoretical Rank Bound (`arXiv:2606.23475`) & Multi-Interest Survey (`arXiv:2506.15284`, Jun 2025):** Proves single-vector dot products require exponential dimension $D = (\epsilon^2 m)^{\Omega(1/\epsilon)}$ to approximate multi-vector Chamfer similarity, explaining why eclectic users lose minority clusters in global Ridge.
- **`MIMA` (`arXiv:2609.12842`, Sep 2026): *Multi-Interest Recommendation via Multi-Positive Exclusive Assignment*:** Directly solves the prototype collapse we observed in `#731` (`within_proto_cos = 0.9836`)! Instead of letting all `k_causal=24` future positives pull the same dominant prototype, `MIMA` solves a mini-batch **Hungarian / Sinkhorn exclusive assignment** mapping co-occurring positives to distinct interest vectors.
- **`Signed MaxSim` (`arXiv:2607.05803`, Killingback, Jul 2026):** Proves standard MaxSim only represents non-negative $k$-sparse soft-OR (cannot represent negations/exclusions!). Separating magnitude and sign lifts negation retrieval `nDCG@10` from `0.597 -> 1.000` (vocab shift) and **`0.008 -> 0.788`** (negation-only) -- directly enabling `Exp #6`'s `SkipVetoHead` on `lb_2852_skips`!
- **`ColBERT-Att` (`arXiv:2603.25248`, Mar 2026) & `Simple Projection Variants` (`arXiv:2510.12327`, Clavié et al., Oct 2025):** Replacing uniform MaxSim with learned attention-weighted importance (`ColBERT-Att`) and FFN/GLU residual projection blocks (`2510.12327`) mitigates filler/noise aspects drowning out taste-defining ones. **Verdict:** Adopt `MIMA` exclusive assignment + `Signed MaxSim` ONLY as an **entropy-gated residual on top of exact Ridge** (`Exp #6`), never replacing Ridge (`#819` falsification).

### 2.4 Debiased Contrastive, LogQ, Sparse Margin & Direct-NDCG / DPO Losses
- **`Correcting the LogQ Correction` (`arXiv:2507.09331`, Khrylchenko et al., RecSys 2025):** Fixes the classic sampled-softmax derivation flaw where deterministic positives (`p=1`) were erroneously treated as Monte Carlo draws from `Q`, yielding an interpretable misclassification-uncertainty weight. Already wired (`--corrected-logq`); MUST stay mandatory in `v4`.
- **`SEMCo` (`arXiv:2604.01994`, Meehan et al., Apr 2026): *Sparse Contrastive Learning for Content-Based Cold Item Recommendation*:** **Major `v4` discovery!** Generalizes sampled softmax using **$\alpha$-entmax** (`\alpha > 1`) sparse losses during multimodal cold-item distillation/retrieval, zeroing out gradients on easy far-away negatives ("semantic fog") and sharply mitigating popularity bias without fragile top-K truncation!
- **`Theoretical Grounds for Popularity Bias in Two-Tower Models` (`arXiv:2612.08068`, Atamanyuk, Nov/Dec 2026):** *(Note: corrects the mis-cited `arXiv:2611.03456` comment in `audio_hstu/model.py`, which is an unrelated Liouville PDE paper!)* Proves orthogonal gradient updates inflate item embedding norms monotonically with play frequency under cosine-based losses -- directly confirmed by our `#731` Phase-2 `+0.2888` norm-vs-playcount jump!
- **`S-DPO` (`arXiv:2406.09215`, Chen et al., NeurIPS 2024) & `DRPO` (`arXiv:2410.18127`, Zhou et al., Oct 2024):** Extends pairwise DPO to multi-negative **Plackett-Luce Softmax-DPO (`S-DPO`)** and **Differentiable NDCG (`DRPO`)**, directly aligning top-20 ranking order across graded tiers (`sticky > exploratory > OAD > skip`) with implicit hard-negative mining.
- **`AHNS` (`arXiv:2401.05191`, Lai et al.), `gSASRec` (`arXiv:2308.07192`), `uCTRL` (`arXiv:2305.12768`):** Adaptive hardness negative sampling curbs false hard negatives (FHNS) while dual-IPW contrastive alignment/uniformity (`uCTRL`) removes exposure bias in the latent geometry (`Exp #3`).

### 2.5 Test-Time User Adaptation, Hypernetworks & Closed-Form Inductive Models
- **`Shallow AutoEncoding Recommender with Cold Start Handling via Side Features` (`arXiv:2504.02288`, Cui et al., Apr 2025):** Extends closed-form `EASE` to cold-start items and sparse users via a joint closed-form side-feature regularized solve -- mathematically reinforcing our **Bi-Level Full-Catalog-Gram Ridge (`Exp #2`)**.
- **`Profile-to-PEFT` (`arXiv:2510.16282`, Tan et al., ACL 2026) & `Test-Time Personalization Scaling Laws` (`arXiv:2605.10991`, Zhang & He, NeurIPS 2026):** Instead of noisy per-user online SGD (`ParaTTT` `arXiv:2610.38255` / `Gated DeltaNet` `arXiv:2412.06464` / `Longhorn` `arXiv:2407.14207`, ALL empirically falsified by `-196..-906 bps` in `#819`!), a hypernetwork maps user history statistics directly to per-user low-rank adapter/metric parameters with zero test-time optimization noise (`Exp #7`), while Bayesian uncertainty prevents user-level collapse and reward hacking.

### 2.6 Audio Foundation Models, Full-Song Structure & Cross-Modal Gating
- **`Qwen3-ASR` (`arXiv:2601.21337`, Jan 2026):** Verified as our single-winner vocal/phonology teacher (`AuT` `314M`, Apache-2.0, `19.27 trk/s`, `+145.2 bps` PA on `ug1k`, `outputs/bet12_vocal_shootout/REPORT.md`).
- **`SongFormer` (`arXiv:2510.02797`, Hao et al., Oct 2025 / Apr 2026) & `All-In-One` (`arXiv:2307.16425`, Kim & Nam):** `SongFormer` fuses **short-window (`30s`) + long-window (`420s`)** SSL features (`MuQ`/`MusicFM`) with heterogeneous supervision to model functional song blocks (*intro, verse, chorus, bridge, outro*) across full-length audio -- the exact architectural missing piece for our `148,628` full-length `#751` tracks (`Exp #5`)!
- **`MAMEX` (`arXiv:2508.08042`, Nguyen et al., Aug 2025):** Modality-completeness-aware Mixture-of-Experts gating for cold-start items -- directly motivates routing vocal tracks to `AuT` and instrumental `electronic`/`jazz` tracks to acoustic/craft experts (`Exp #4`).
- **`MuQ` / `MuQ-MuLan` (`arXiv:2501.01108`, Jan 2025) & `OMAR-RQ` (`arXiv:2507.03482`, Jul 2025):** Watch pure mid-layer `MuQ-large` (layers 5-9, bypassing `MuLan`'s text-contrastive `-1` bottleneck, `ML_SILENT_BUG_AUDIT.md AUD-04`) and `OMAR-RQ` structure features strictly as *optional post-V3 auxiliary teachers* on `#751` full-length tracks if `AggNet` hits a ceiling -- NEVER throw away `#622b`'s `460/460` warm-started tensors.
- **`Residual Stream Expansion / Embedding Skip Connections (ESC)` (`arXiv:2612.36000`, Abreu et al., Dec 2026):** Zero-initialized skip `x_l = x_l + alpha_l * RMSNorm(x_0)` (`alpha_l = 0` at step 0 -> exact `#622b` warm-start parity, `+0%` FLOPs) preserves fine spectral/vocal texture in upper trunk layers (`Exp #4`).

---

## 3. Ranked V4 Research Roadmap: Top 8 Post-V3 Experiments

```mermaid
flowchart LR
    P0["Pre-Gate: Pin L_inf (2x/4x D) + Match A0"] --> E2["Exp 2: V4-NoSquash + BiLevel-CatRidge"]
    P0 --> E3["Exp 3: 700k Signed-CF + SEMCo"]
    E2 --> E4["Exp 4: MAMEX Vocal/Craft + 32kHz + ESC"]
    E3 --> E4
    E4 --> E5["Exp 5: SongFormer-AggNet W=16 Full-Song"]
    E5 --> E6["Exp 6: Gated-MIMA + SignedVeto (1.5M Skips)"]
    E5 --> E7["Exp 7: Profile2Metric + BayesCal"]
    E6 --> E1["Exp 1: Scale-Matched OOF Top-500 Reranker"]
    E7 --> E1
    E1 --> E8["Exp 8: Listwise S-DPO / DRPO Polish"]
```

### Summary Ranking Table (Ordered by Risk-Adjusted Expected `+bps` & Ceiling Impact)

| Rank | Experiment | Target Failure Mode / Ceiling Gap | Est. Lift (`bench_p6` / `ug1k`, bps) | Cheap Falsification Gate | Est. `V6E1` Cost |
|---:|---|---|---:|---|---:|
| **1** | **`H2-SetRank-Cap2` (Scale-Matched OOF Top-500 Reranker)** | `+3,599..+5,000 bps` Top-200/500 Oracle gap; `-27.3%` 0-play-artist collapse; `38.2%` `cap=2` wasted grad | **`+180..+380` / `+120..+280`** | `$0 CU` local ROCm on `50k` users w/ `stage1_contract.py` (`>= +80/+40 bps` & 0-play non-reg) | `~1-1.5 CU` |
| **2** | **`V4-NoSquash` + `BiLevel-CatRidge`** | `-77.5..-125.6 bps` step-0 random squash; missing `(bg*L)*G_all` & un-normalized SNR in in-context Ridge | **`+110..+220` / `+140..+280`** | `$0 CU` CPU parity (`0 bps` step-0 loss vs 5-head; `<= 5 bps` vs exact `unified_v3.py`) | `~2-3 CU` |
| **3** | **700k Semi-Supervised Signed-CF (`B^-` + 2-Hop) + `SEMCo`** | `2.7x` 0-play-artist collapse; `>90%` un-graphed 700k lake; clipped `B_ij < 0`; `-200 bps` `P0-1` AUC drop | **`+90..+200` / `+100..+220`** | `$0 CU` CPU 40k `RDLAE` probe (`>= +35 bps` 5-fold 0-play & `>= +120 bps` AUC) | `~2-3 CU` |
| **4** | **`MAMEX` Modality-Complete MoE (`AuT` + `32 kHz`/Craft + `ESC`)** | `3x` instrumental collapse (`electronic`/`jazz`); `3.0x` `non_ascii` miss; `low_voc_fp`; `12.2 kHz` mono wall | **`+70..+150` / `+90..+190`** | `$0 CU` local ROCm probe on cached `ug1k AuT` (`>= +30 bps` PA, `low_voc_fp <= 0.19`) | `~2-3 CU` |
| **5** | **`SongFormer-AggNet-V4` (`W=16` Full-Song + Spread Match)** | `148.6k` `#751` full tracks capped at `90s`; `0.909` preview leak; `4.55x` chunk jitter; missing `0-15s` intro | **`+60..+130` / `+70..+160`** | `$0 CU` probe on 5k `#751` full tracks (`z_core` leak AUC `<= 0.58`, spread `<= 1.5x`) | `~2 CU` |
| **6** | **`Gated-MIMA` Subspace + `SignedVeto` (`lb_2852_skips`)** | Single-vector Chamfer wall (`568` drowned hits); prototype collapse; `99%` zero-skip starvation | **`+50..+110` / `+60..+140`** | `$0 CU` probe (`Q4 >= +30 bps`, `Q1 >= -2 bps`, `Play-vs-Skip AUC 0.639 -> >= 0.690`) | `~1 CU` |
| **7** | **`Profile2Metric` Hypernet + Bayesian Uncertainty Cal** | `light_25_40` `-514 bps` AUC deficit; `7.6x` inverted cross-user calibration; non-stationary drift | **`+50..+120` / `+40..+90`** | `$0 CU` CPU probe (`Spearman(cal, P@1) > +0.50`, `light_25_40 >= +35 bps`, `bpp <= -0.04`) | `~1 CU` |
| **8** | **Listwise `S-DPO` / `DRPO` Post-Training + Soft-Cap2** | Full-catalog softmax vs Top-20 NDCG mismatch; `1,138` hits (`629` sticky) evicted by greedy `cap=2` | **`+40..+110` / `+40..+100`** | `$0 CU` mutant (`KL == 0` at `pi==pi_ref`) + 500-step local ROCm (`sticky >= +35 bps`) | `~0.5-1 CU` |

*(Note on synergy & overlap: experiments are NOT linearly additive; realistic cumulative capture after de-duplicating shared variance is estimated in Section 5.)*

---

### Experiment 1: Scale-Matched OOF Cross-Candidate Stage-2 Reranker (`H2-SetRank-Cap2`) over Top-500

- **Failure Mode & Ceiling Gap Attacked:** Attacks the single largest measured headroom in `eigenrhythm`: Stage-1 already hits `87.5%` Hit@200 / `95.4-96.0%` Hit@500 (`Oracle Top-200 = 0.5039`, `Oracle Top-500 = 0.6573` `cap=2` / `0.7328` Peak), yet Stage-2 captures only `24.6-30.8%`, `Stage-4 H2` is unported on `master`, `#819 H2` failed (`-55/-602 bps`) from train/eval Stage-1 scale mismatch, and `SetRankV2` suffered `-27.3%` 0-play-artist collapse from memorized `cf_s` training + `bce_weight=0.20` + `38.2%` gradient wasted on `cap=2`-evicted artist ranks `>=3`.
- **Mathematical Formulation:**
  1. **Strict Stage-1 Contract (`stage1_contract.py`):** Generate Top-`K=500` pools per user using the **exact** inference Stage-1 scorer (full-catalog-Gram EB-Ridge + CSLS + `allow_only` ZCA; zero `diff-ridge` vs full-scorer mismatch!).
  2. **Artist-Disjoint OOF + Stochastic CF-Aspect Dropout (`p_drop_cf = 0.35`):** During Stage-2 training, randomly zero all `v_taste_direct` / CF-derived score features on `35%` of batches (and compute CF features out-of-fold across artist splits) so the reranker is mathematically unable to subtract pure audio (`corr(delta, mu_s) >= 0`, curing `-27.3%` 0-play-artist collapse!).
  3. **Candidate-Set + History Cross-Attention (`STRM-Set-Cross`, `~3M` params):** Each candidate $c \in \{1..500\}$ gets `[s1_score_z, per_aspect_scores(8), local_top3_sim, max_hist_cos, cand_hubness_csls, cand_vocal_act, user_voc * cand_voc, rank_within_artist_in_top500]` (**strictly banning `art_log_depth` and `art_topk_freq`!**), runs 2 layers of `STRMStage2Ranker` (`use_set_context=True` with `_sparse_artist_group_mean_max`) + 1 cross-attention layer into the user's top-32 history aspect vectors (`d=128`).
  4. **Pure Cap-Feasible Listwise Loss (`bce_weight = 0.0`):** Train solely with `fast_cap_feasible_lambdarank_loss(..., max_per_artist=2)` (`src/eigenrhythm/model/phase8_wave2.py:95`) + `DRPO` (`arXiv:2410.18127`) smooth top-20 NDCG weights, eliminating `bce_weight=0.20` base-rate distortion and `38.2%` wasted rank `>=3` artist gradients.
- **Expected Gain:** **`+180 to +380 bps` `bench_p6 cap2`**, **`+120 to +280 bps` `ug1k cold_ndcg@20`**, capturing `40-50%` of Top-500 Oracle (up from `25-30%`).
- **Falsification Criterion (`$0 CU` Local Probe -> `1 CU` V6E1):**
  - Run `$0 CU` local ROCm (`gfx1151`) probe on `50k` timestamped `wave0` users using exact `stage1_contract.py` Top-200/500 pools.
  - **KILL / REDESIGN** if it fails to beat `baseline_top4` by `>= +80 bps` (`bench_p6`) AND `>= +40 bps` (`ug1k`), OR if strict 5-fold 0-play-artist NDCG@20 regresses `> 5 bps` vs Stage-1, OR if `corr(delta, pure_audio) < -0.10`, OR if Gaussian noise mutant exceeds `AUC > 0.52`.
- **Implementation Sketch against Codebase:**
  - Create `scripts/train_v4_h2_reranker.py` using `src/eigenrhythm/taste_xfmr/stage1_contract.py` (`score_user_candidates_fp32`, `compute_stage1_fingerprint`, `select_top_k_candidates_fp32`) to enforce SHA256-locked Stage-1 parity.
  - Extend `STRMStage2Ranker` (`src/eigenrhythm/model/phase8_wave2.py:555`) with an optional `hist_cross_attn` block (`d=128`) and wire `fast_cap_feasible_lambdarank_loss` (`:95`) + `cf_feature_dropout=0.35` (`infer_cf_feature_indices` at `:44`) + `valid_mask` independent of `use_artist_bias` (fixing `RET-03`).

---

### Experiment 2: Rank-Preserving Step-0 Aspect Bank (`V4-NoSquash`) + Bi-Level Differentiable Full-Catalog-Gram Ridge (`BiLevel-CatRidge`)

- **Failure Mode & Ceiling Gap Attacked:** Directly closes the two code-verified `v3` bottlenecks uncovered in `encoder_v3/model.py:276` and `audio_hstu/model.py:1553`: (1) step-0 `1472 -> 256` random compression of `[mulan, clap2_l]` and low-SNR/duplicated `[0, 1, 3, 4]` lose **`-77.5 to -125.6 bps` `ug1k` / `-47.3 to -48.9 bps` `bench_p6`** before step 1; (2) `AudioHSTUColBERT`'s in-context Ridge omits the full-catalog background Gram `(bg * L) * G_all`, drops recency/tier/negative terms, uses fixed `lam_a`, and blindly unit-norms `sol_r`; (3) standalone neural user models (`AudioHSTU`, `B1`, `B2`, `C1`) were falsified by `-166..-906 bps` due to the amortization gap.
- **Mathematical Formulation:**
  1. **Zero-Loss `V4-NoSquash` Aspect Bank (`D_total = 2,560`, 8 non-redundant P0-1 PCA-seeded slots):**
     - Replace random orthogonal `Linear(1472, 256)` with **uncompressed P0-1 whitened native subspaces** (initialized via train-only `allow_only` SVD of `#622b` heads so step-0 preserves `100.0%` of `#622b` 5-head rank!): `v0: mulan_a (256)` + `v1: mulan_b (256)` [full 512-d MuLan], `v2: clap2_l_a (256)` + `v3: clap2_l_b (256)` [top 512-d CLAP2-L], `v4: mert_clean (256)` [de-coned MERT], `v5: vocal_lyric (256)` [`AuT` + vocal stem], `v6: section_arc_rhythm (256)` [`ac_mrl + mix_std + rhythm`], `v7: taste_direct (512)` [full 512-d `cf_emb`, fixing the `512 -> 256` MRL truncation!].
  2. **Bi-Level Full-Catalog-Gram Differentiable Ridge (`BiLevel-CatRidge`):**
     For each user $u$ with history $X_{u,a} \in \mathbb{R}^{L \times D_a}$, recency/tier weights $w_{u,r}$ (with audio-only redundancy dedup), negative skip/OAD items $X_{u,n}$, and EMA-tracked catalog second-moment Gram $\hat{G}_a \leftarrow (1-\gamma)\hat{G}_a + \gamma \frac{1}{U} V_a^T V_a$:
     $$A_{u,a} = X_{u,a}^T \operatorname{diag}(w_{u,r}) X_{u,a} + (\text{bg}_a \cdot L_{\text{eff}}) \hat{G}_a + \lambda_a(L) \operatorname{diag}(e^{m_a}) + \alpha_n X_{u,n}^T \operatorname{diag}(w_{u,n}) X_{u,n}$$
     $$w_{u,a}^* = A_{u,a}^{-1}\!\left(X_{u,a}^T w_{u,r} - \alpha_n \tau_n X_{u,n}^T w_{u,n}\right), \qquad s(u, c) = \sum_{a=0}^{7} g_{u,a} \cdot \gamma_a \cdot \langle \tilde{v}_{c,a},\, w_{u,a}^* \rangle$$
     **Crucial fixes over `v3`:** (i) keep exact scale of $w_{u,a}^*$ (**do NOT L2-normalize `sol_r`**; normalize only across the candidate batch via learned scalar $\gamma_a$!), preserving natural per-aspect SNR weighting; (ii) differentiate through $A_{u,a}^{-1}$ via **implicit adjoint differentiation** (`_SPDRidgeSolveFunction` already solves $A_{u,a} z = \partial \mathcal{L}/\partial w^*$ in 1 backward PCG call -- zero 32-step unrolled HBM bloat!); (iii) maintain running EMA catalog mean $\hat{\mu}_a$ inside `SongStructureAggNet` (detached for centering during training + `mean_norm_weight = 5.0`) so Phase-2 can **never** repeat `v2`'s frozen-step-0 `mu` mean-shift cone collapse!
- **Expected Gain:** **`+110 to +220 bps` `bench_p6`**, **`+140 to +280 bps` `ug1k`** (immediately recovering `+77..+125 bps` at step 0, then pushing `EncoderV3` gradients directly aligned with exact inference Ridge across `564k` users!).
- **Falsification Criterion (`$0 CU` CPU Parity -> `2-3 CU` V6E1):**
  - Step-0 `$0 CU` CPU check MUST recover `>= 99.5%` of `#622b` 5-head (`0.13128 / 0.06010` post-`4370974`) and match `unified_v3.py` exact EB-Ridge within `<= 5 bps` before touching TPU.
  - On `V6E1` (1,500 steps on `564k` users): **KILL** if online `ug1k` does not beat step-0 `V4-NoSquash` by `>= +60 bps` with `xcorr < 0.35`, `asp_cos_max < 0.20`, and `|pre_l2_pc_corr| < 0.05`.
- **Implementation Sketch against Codebase:**
  - `src/eigenrhythm/encoder_v3/{config.py,model.py}`: add `aspect_dims: tuple[int, ...]` (supporting `512-d` `v_taste_direct` and split `mulan`/`clap2_l` PCA-seeded projections) + optional EMA-tracked centering buffer in `SongStructureAggNet`.
  - `src/eigenrhythm/audio_hstu/model.py:1535-1575`: add EMA `G_all` buffer (`(8, Da, Da)` updated from `U_static` unique tracks per step!), length-adaptive `lam_a(L) = softplus(raw_lam_a) * (L / 64.0)^(-rho_a)`, negative skip term `X_n^T W_n X_n`, remove `_safe_l2_normalize(sol_r)` (replace with per-aspect learned calibration scale `gamma_a`), and pass straight through `solve_spd_ridge` (`_SPDRidgeSolveFunction`).

---

### Experiment 3: 700k Semi-Supervised Signed-CF (`B^-` + 2-Hop Bandpass) + `SEMCo` $\alpha$-Entmax Contrastive Loss

- **Failure Mode & Ceiling Gap Attacked:** Attacks the `2.7x` strict 0-play-artist inductive collapse (`0.1256 -> 0.0467`), the `>90%` (`636k/700k`) un-graphed audio lake receiving zero taste supervision, `external_lb_cf.py:936` clipping 100% of `B_ij < 0` conditional hard negatives, `wave0` `gini = 0.952` popularity distortion + false-negative collisions ("semantic fog"), and `P0-1` `eps_ratio = 0.005` `-170..-264 bps` global `ROC-AUC` drop.
- **Mathematical Formulation:**
  1. **Signed Multi-Hop Bandpass CF Graph (`B^+` + `B^-`):** In `external_lb_cf.py`, stop clipping `B_ij < 0`! Extract BOTH top-`k=35` positive pairs $B^+_{ij} > 0$ (augmented with 2-hop hub-normalized bandpass transitions $\tilde{B}^{(2)} = \tilde{B} + 0.25 D^{-1/2} \tilde{B}^2 D^{-1/2}$ to bridge acoustically disconnected scenes like the `1,443` `EASE^R`-rescued tracks!) AND top-`k=16` **most negative** entries $B^-_{ij} < 0$ (conditional hard negatives: items sharing acoustic/genre space that co-listening *actively repels*!).
  2. **Semi-Supervised Acoustic-to-Taste Graph Propagation onto the 636k Un-Graphed Lake:** For every un-graphed track $x \in \mathcal{L}_{700\text{k}} \setminus \mathcal{G}_{63\text{k}}$, compute confidence-weighted $k$-NN (`k=10`, cosine `>= 0.55` in whitened `MuLan+CLAP2-L+AuT` space) into the `63k` taste-graphed tracks' Stage-2 `cf_emb` targets, creating soft pseudo-taste supervision weighted by neighbor agreement (`w_pseudo = max(0, cos_bar - 0.55)`), zeroing out any artist/track matching `ZeroLeakageBlocklist`!
  3. **`SEMCo` Sparse $\alpha$-Entmax Contrastive Loss (`arXiv:2604.01994`) + Per-Positive Hard-Neg Contrast + Norm-Growth Guard (`arXiv:2612.08068`):**
     - Replace standard dense InfoNCE softmax with **$\alpha$-entmax (`\alpha = 1.25..1.5`)** + `corrected_logq` (`arXiv:2507.09331`) + `AHNS` adaptive hardness (`arXiv:2401.05191`) + same-artist & known-positive false-negative masking in the `C=1536` pool.
     - Fix `audio_hstu/losses.py:338` (`l_hard_neg`): replace single mean-pooled `p_mean_hn` with **per-positive** contrast over `pm` (`log_softmax([s_p, s_{hn,1..K}])` averaged across valid positives `p`), stopping multi-genre positive smearing!
     - Add pre-L2 norm variance regularizer $\lambda_{\text{norm}} \operatorname{Var}(\log \|z_{\text{pre}}\|_2)$ (`arXiv:2612.08068`) and tune CF `P0-1` whitening `eps_ratio = 0.02..0.05` (with `P_eb^0.5`, `cond = 9.9` vs `98.5`!) to eliminate the `-170..-264 bps` ROC-AUC drop and `-30.2%` Long-Tail bias.
- **Expected Gain:** **`+90 to +200 bps` `bench_p6`**, **`+100 to +220 bps` `ug1k`** (`+120..+200 bps` global `ROC-AUC` recovery, `+50..+120 bps` on strict 5-fold 0-play artists and `ultra_underground`).
- **Falsification Criterion (`$0 CU` CPU Probe -> `2-3 CU` V6E1):**
  - `$0 CU` CPU probe on `40k` LB `RDLAE` + existing 512-d `AttentiveStatsCFProjector`: enabling signed `B_ij < 0` + 2-hop bandpass + `eps_ratio=0.03` + `P_eb^0.5` MUST lift strict 5-fold 0-play-artist NDCG@20 by `>= +35 bps`, recover `>= +120 bps` global `ROC-AUC`, and lift Long-Tail by `>= +15%` without losing top-20 `ug1k`.
  - Per-positive `l_hard_neg` + `SEMCo` $\alpha=1.25$ tested on local ROCm `50k` users: **KILL** `SEMCo` if it loses to `corrected_logq` dense softmax by `> 5 bps` after 800 steps.
- **Implementation Sketch against Codebase:**
  - `src/eigenrhythm/bench/external_lb_cf.py:936`: emit `neg_pairs` / `neg_weights` from top-`k` `B_ij < 0` alongside `pos_pairs`, plus opt-in `bandpass_2hop_alpha=0.25`.
  - `src/eigenrhythm/audio_hstu/losses.py:160-355`: implement exact `entmax15` / $\alpha$-entmax (`entmax_bisect` static 15-iter XLA-safe!) option in `AudioHSTULoss`, fix `l_hard_neg` to compute per-positive log-softmax instead of `p_mean_hn`, add `same_artist_cand_mask` false-negative masking, and add `pre_l2_norm_var_weight` in `encoder_v3/losses.py`.
  - `src/eigenrhythm/model/whitening.py` & `bench/v2_inductive_eval.py`: expose separate `cf_whiten_eps_ratio=0.03` and `eb_prec_power=0.5`.

---

### Experiment 4: `MAMEX` Modality-Complete Cross-Modal MoE (`Qwen3-ASR AuT` + `32 kHz` Dual-Res / Instrumental Craft + `ESC`)

- **Failure Mode & Ceiling Gap Attacked:** Attacks the **`3.0x` instrumental genre deficit** (`jazz_ambient_exp 0.1098` vs `metal 0.3285`; `electronic 0.0222` PA, `37.3%` vocal-inactive), the **`3.0x` `non_ascii` multilingual miss rate**, `low_voc_fp` false positives from ungated vocal embeddings, and the `24 kHz` mono `n_fft=2048` input ceiling (`12.2 kHz` brickwall, `130.69 dB` stereo loss, `C1-C3` bass cos `0.879`).
- **Mathematical Formulation:**
  1. **RMS-Clean `Qwen3-ASR-1.7B AuT` Distillation (`~1 CU` extraction):** Pre-apply single-pass `-16 dBFS` tanh-soft-limited RMS norm before `AuT` (`314M`, layers `[-1, -5, -9]` mean+std) to cure the `vocal_orth r(mix_db) = 0.586` loudness confound (`bet12_vocal_shootout/REPORT.md`), and distill into `v_vocal_lyric` weighted continuously by `p_vocal` (skipping `AuT` compute when `p_vocal < 0.10`, `-30-50%` compute!).
  2. **`MAMEX` Modality-Completeness Aspect Routing (`arXiv:2508.08042`):** Make candidate scoring weights jointly user-AND-candidate conditioned:
     $$g_{u,c,a} = \operatorname{softmax}_a\!\left(\text{logit}_{u,a} + W_{\text{mod}}[p_{\text{vocal}}(c),\, \text{stem\_act}(c),\, \text{tonal\_flat}(c)]_a\right)$$
     When $p_{\text{vocal}}(c) \approx 0$ (`electronic`, `jazz_ambient_exp`), candidate gating routes weight strictly away from `v_vocal_lyric` (cutting `low_voc_fp` `-33.5%`!) into harmonic, rhythmic, and production/craft experts (`Audiobox Aesthetics` `PQ/PC/CE/CU` + `RelFx` mixing + `BS-RoFormer` clean stem ratios).
  3. **Zero-Init Embedding Skip Connections (`ESC`, `arXiv:2612.36000`) + `32 kHz` Stereo Dual-Res Stem (`V4` fresh/continued audio stem):**
     - Immediate zero-risk V3.5 add-on: add `x = x + alpha_l * RMSNorm(x_0)` (`alpha_l = 0.0` init -> exact `#622b` step-0 parity, `+0%` FLOPs) to `EncoderV3` trunk blocks `4..11` to preserve fine vocal/timbral micro-texture.
     - V4 audio stem upgrade (for new `48 kHz` stereo Opus `88 kbps` full-length shards): `32 kHz` stereo dual-resolution STFT (`n_fft=512` `16 ms` drum transients + `n_fft=4096` `7.8 Hz` bass resolution; drops `C1-C3` bass cos `0.879 -> 0.747`, recovers `12-16 kHz` Mid LSD `71.89 -> 1.40 dB` and Side LSD `130.69 -> 2.35 dB`!).
- **Expected Gain:** **`+70 to +150 bps` `bench_p6`**, **`+90 to +190 bps` `ug1k`** (`+120..+200 bps` on `non_ascii`, `electronic`, and `jazz_ambient_exp`).
- **Falsification Criterion (`$0 CU` Local Probe -> `2-3 CU` V6E1):**
  - `$0 CU` local ROCm probe on already-extracted `outputs/bet12_vocal_shootout/ug1k_v_qwen3_asr.npz` + `#622b` `stem_active`: `MAMEX` item-conditioned routing MUST beat static ungated fusion by `>= +30 bps` on `ug1k PA`, cut `low_voc_fp <= 0.19`, and lift `electronic + jazz_ambient_exp` by `>= +40 bps`.
  - RMS-normalized `AuT` probe on 2,000 `ug1k` tracks MUST pass `max |r(PC1..3, mix_db)| <= 0.35` on `vocal_orth`.
  - `ESC` zero-init parity MUST verify `max_abs_diff < 1e-6` at step 0 and beat non-ESC by `>= +15 bps` in a 500-step ablation.
- **Implementation Sketch against Codebase:**
  - `scripts/extract_aut_vocal_teachers.py`: add single-pass `-16 dBFS` tanh RMS normalization before `AuT` mel spectrogram extraction.
  - `src/eigenrhythm/encoder_v2/backbone.py` (`PureRoPEDiffV2Block`): add `use_esc: bool = False` with zero-init `nn.Parameter(torch.zeros(1))` scalar `alpha_l` fed `x_0_norm` from stem output.
  - `src/eigenrhythm/audio_hstu/model.py` (`score_candidates`) & `model/unified_v3.py`: add candidate-side `modality_gate_mlp(cand_stem_active, cand_p_vocal)` modulating per-aspect weights `g_{u,c,a}`.
  - `src/eigenrhythm/encoder_v1/` (audio STFT input stem module): add opt-in `DualRes32kStereoStem` (`n_fft=512` + `n_fft=4096`, per-block independent LN per `P7-03` fix) for V4 full-length training.

---

### Experiment 5: Multi-Resolution Full-Length (`2-5m`) `SongFormer-AggNet-V4` (`W=16`) + Spread Matching + `0-15s` Intro Head

- **Failure Mode & Ceiling Gap Attacked:** Unlocks our `148,628` staged full-length `#751` tracks (median `220.3s`) + `146 GB` netlabels that `SongStructureAggNet`'s `S_max=6` (`90s`) currently truncates by `59-74%`; eliminates the `0.9092` full-vs-preview domain shortcut (`22x` full-track over-selection), `v2.3`'s `4.55x` intra-track chunk jitter (`r=-0.4699` with `kNN@20`), and the `0-29s` intro blind spot.
- **Mathematical Formulation:**
  1. **Decoupled Core-vs-Arc Multi-Resolution Pooling (`SongFormer`-inspired, `arXiv:2510.02797`):**
     - Expand `SongStructureAggNet` from `S_max=6` (`90s`) to **`S_max=16` (`240s`, covering `100%` of intro/verse/chorus/bridge on median `220s` songs!)** at near-zero extra training cost by running Stage-2/3 over pre-extracted or cached chunk aspects (or sampling `W=8` stratified + intro windows during live GradCache and full `W=16` during frozen-trunk `AggNet` training!).
     - Factor song representations explicitly into **preview-invariant `z_core`** and **length-gated macro-structure `z_arc`**:
       $$z_{\text{song}} = \operatorname{L2Norm}\!\left(z_{\text{core}} + \mathbb{I}[W > 2]\cdot \beta(W)\cdot z_{\text{arc}}\right)$$
     - Train `z_core` with **DINO-A preview-to-full parity** (`W=2` random 30s crop matches detached EMA `W=12..16` full-song `z_core`) + **adversarial/MMD duration-invariance penalty** so full-vs-preview classifier AUC on `z_core` collapses from `0.909 -> ~0.50`!
  2. **Explicit Intra-Track Spread Matching Loss (Cures `4.55x` Jitter):** On multi-window batches (`W >= 2`), match the student's intra-track pairwise chunk cosine dispersion to a calibrated target variance band (preventing both `4.55x` chunk explosion and trivial zero-variance collapse):
     $$\mathcal{L}_{\text{spread}} = \mathbb{E}_i\!\left[\operatorname{SmoothL1}\!\left(\operatorname{Std}_{w}(v_{i,w}^{\text{stu}}) - \tau_{\text{spread}}\right)\right] + \lambda_{\text{rel}} \mathcal{L}_{\text{rel-KL}}(\text{chunk\_sims})$$
  3. **Structural Section Supervision & `0-15s` Intro Hook Readout:** Supervise `AggNet`'s `K_s=4` arc queries (`intro, body, peak, outro`) weakly using `SongFormer` (`arXiv:2510.02797`) / `allin1` functional segment boundaries on a 20k subset of `#751` full tracks, plus a dedicated `v_intro_hook` (`w=0`, `0-15s`) token paired directly with rapid-advance skips (`dt < 60s`).
- **Expected Gain:** **`+60 to +130 bps` `bench_p6`**, **`+70 to +160 bps` `ug1k`** (via jitter-denoised `z_core` on 30s eval + `+120..+200 bps` on full-length track discovery!).
- **Falsification Criterion (`$0 CU` Offline Probe -> `2 CU` V6E1):**
  - Probe on 5,000 zero-leakage `#751` full-length tracks: (a) 5-fold linear classifier separating `W=12` full vs `W=2` preview on `z_core` MUST drop from `0.909 -> <= 0.58` AUC; (b) `CLAP2` intra-track chunk spread ratio drops `4.55x -> <= 1.5x`; (c) full-track `W=12` retrieval MUST beat `W=2` crop by `>= +80 bps` while 30s `ug1k` (`W=2`) improves `>= +15 bps` over `S_max=6` baseline.
- **Implementation Sketch against Codebase:**
  - `src/eigenrhythm/encoder_v3/{config.py,model.py}`: raise `max_windows: 6 -> 16`, split `SongStructureAggNet` output into `aspects_core` and `aspects_arc` (`z_core + use_dur * gate * z_arc`), add `intro_token` readout from `h[:, 0]` (`0-15s`).
  - `src/eigenrhythm/encoder_v3/losses.py`: add `compute_intra_track_spread_loss(chunk_aspects, window_mask)` + optional `SongFormer` boundary auxiliary head (`compute_section_boundary_loss`, static-masked XLA-safe).

---

### Experiment 6: Entropy-Gated `MIMA` Multi-Interest Subspace Residual + `Signed MaxSim` Veto (`lb_2852_skips`)

- **Failure Mode & Ceiling Gap Attacked:** Breaks the single-vector Chamfer rank wall ($D = (\epsilon^2 m)^{\Omega(1/\epsilon)}$; `568` minority-cluster tracks drowned in `FMDA FM-6`, `+45%` `chrono_new` / `+61%` `long_tail` advantage of multi-vector `Head B`) WITHOUT regressing narrow-taste users (why naive `K=3` and ungated dual-subspace failed!) and cures `SkipVetoHead` starvation (`99.02%` zero-skip users in `wave0`) by wiring in `outputs/lb_2852_skips` (`184,851` exact skips + `515,528` OAD + `1,315,599` abandoned plays!).
- **Mathematical Formulation:**
  1. **Entropy-Gated `MIMA` Multi-Interest Residual (`arXiv:2609.12842`):**
     $$s_{\text{pos}}(u, c) = s_{\text{CatRidge}}(u, c) + \eta(H_u) \cdot \tau \log\sum_{m=1}^{K_m} \exp\!\left(\frac{\langle p_{u,m}, v_c\rangle}{\tau}\right), \qquad \eta(H_u) = \sigma\!\left(\gamma_0 (H_u - H_0)\right)\cdot \eta_{\max}$$
     where $H_u$ is user audio-space spectral entropy (zero metadata/genre tags needed!), $K_m = 4\text{--}6$ prototypes are extracted by cross-attending over history, and during training **Sinkhorn/Hungarian exclusive assignment (`MIMA`)** assigns each user's `k_causal=24` future positives exclusively across the $K_m$ prototypes -- mathematically preventing prototype collapse (`within_proto_cos <= 0.45` vs `#731`'s `0.9836`)! For mono-genre `Q1` users ($H_u < H_0$), $\eta(H_u) \to 0$, guaranteeing zero outlier pollution.
  2. **Signed MaxSim Negative Veto (`arXiv:2607.05803`) Powered by `lb_2852_skips`:**
     - Join `outputs/lb_2852_skips/{skips_exact.bin, oad.bin}` (`184.8k` exact skips + `515.5k` OAD + `1.32M` abandoned plays, zero-leakage verified `0` violations!) directly into `wave0_multi_source_mega` v3 shards -> lifting skip-active users from `0.98%` to `>44%` of LB users!
     - Upgrade `AspectSkipVetoHead` (`audio_hstu/model.py:889`) to **Signed MaxSim** (magnitude-sign decomposition representing explicit acoustic exclusions across stems, vocals, and `0-15s` intros) paired with the closed-form negative Ridge term `X_n^T diag(alpha w_n) X_n` (`unified_v3.py:762`).
- **Expected Gain:** **`+50 to +110 bps` `bench_p6`** (`+80..+150 bps` on `Q4` eclectic & `chrono_new`), **`+60 to +140 bps` `ug1k`**, and **`+500..+800 bps` on Explicit Play-vs-Skip ROC-AUC** (`0.639 -> >= 0.69-0.72`).
- **Falsification Criterion (`$0 CU` Local Probe -> `1 CU` V6E1):**
  - `$0 CU` probe on `bench_p6` (`Q1..Q4` entropy split), `ug1k`, and `docs/EVAL.md` 556-track explicit skip benchmark: MUST lift `Q4` eclectic NDCG@20 by `>= +30 bps` with `<= 2 bps` drop on `Q1`, keep `within_proto_cos <= 0.45`, and lift Play-vs-Skip ROC-AUC from `0.639 -> >= 0.690` (`Skip-Suppression@20 >= 0.90`).
- **Implementation Sketch against Codebase:**
  - `scripts/pack_multi_source_taste_v2.py`: add `--merge-lb-skips-dir outputs/lb_2852_skips` to populate `rapid_advance_skip_flag`, `one_and_done_flag`, and `abandoned_flag` (preserving `zero_overlap_verified=True`).
  - `src/eigenrhythm/audio_hstu/losses.py`: implement 5-step differentiable Sinkhorn optimal-transport matching (`mima_exclusive_assign`) over `(B, K_pos, K_m)` positive-to-prototype similarities.
  - `src/eigenrhythm/audio_hstu/model.py`: gate `coupled_sim` residual by audio-history spectral entropy `eta(H_u)` (`<= 0.25`) and upgrade `AspectSkipVetoHead` to `SignedMaxSim` (`arXiv:2607.05803`, already prototyped in `src/eigenrhythm/model/signed_maxsim.py`!).

---

### Experiment 7: `Profile2Metric` Hypernetwork + Exact Bayesian Ridge Uncertainty Calibration (`BayesCal`)

- **Failure Mode & Ceiling Gap Attacked:** Attacks `light_25_40`'s **`-514 bps` ROC-AUC deficit** (`0.8423` vs `0.8937`) and `38.8%` zero-hit rate in the high-dimensional $D/L \approx 10\text{--}20$ regime, cures the **`7.6x` inverted cross-user calibration** (`top1_z = +6.57` at `7.5% P@1` vs `+4.31` at `57.2% P@1`), and resolves `#819` `A1`'s starvation by conditioning user metrics on history statistics across `564k` timestamped users rather than 382 count-only reference users.
- **Mathematical Formulation:**
  1. **Profile-to-Metric Hypernetwork (`arXiv:2510.16282`, ~`1M` params):** A tiny permutation-invariant Set-Transformer reads history summary statistics $z_u = [\log(1+L), H_u, \text{eff\_artists}_u, \bar{p}_{\text{vocal},u}, \text{drift}_u, \text{aspect\_coherence}_{u,0..7}]$ and outputs **per-user Ridge hyperparameters & low-rank metric factors**:
     $$(\lambda_{u,a},\, \text{bg}_{u,a},\, g_{u,a},\, \tau^{\text{KRA}}_u,\, U_{u,a} \in \mathbb{R}^{D_a \times r}), \quad M_{u,a} = I + \tanh(\delta_a) U_{u,a} U_{u,a}^T \quad (r = 8)$$
     Initialized to exact identity ($\delta_a = 0$, standard $\lambda_0, \text{bg}_0$) -> **exact step-0 parity with closed-form Ridge** and **zero amortization gap**! Crucially, `KRA` selective forgetting (`solve_kra_temporal_ridge`, `phase8_wave2.py:1056`) is gated by context (`session_next` / detected taste shift `drift_u > thresh`), leaving full long-term history intact for cold discovery (`FMDA FM-6`).
  2. **Closed-Form Bayesian Posterior Predictive Calibration (`BayesCal`):** Using the already-factored per-user Cholesky $A_u = L_u L_u^T$ from `unified_v3.py:766`, compute exact per-candidate predictive variance at almost zero cost (`1` triangular solve):
     $$\sigma^2(u, c) = \hat{\sigma}_u^2 \left(1 + \|L_u^{-1} e_c\|_2^2\right), \qquad \hat{p}_{\text{cal}}(u, c) = \Phi\!\left(\frac{\langle e_c, w_u^*\rangle - \mu_{\text{bg}}(u)}{\sqrt{\tau_0^2 + \kappa \cdot \sigma^2(u, c)}}\right)$$
     For sparse `light_25_40` users, $\|L_u^{-1} e_c\|_2^2$ is large on uncertain extrapolations, automatically pulling overconfident outlier spikes down and aligning score scale monotonically with true `P@1` across all 4 history-length buckets!
- **Expected Gain:** **`+50 to +120 bps` `bench_p6`** (`+80..+150 bps` on `light_25_40`), **`+40 to +90 bps` `ug1k`**, **`-0.04 to -0.10 bpp` calibration improvement**, and complete elimination of the `7.6x` cross-user calibration inversion.
- **Falsification Criterion (`$0 CU` CPU Probe -> `1 CU` V6E1):**
  - `$0 CU` CPU probe of `BayesCal` alone (zero training, pure closed-form Cholesky variance!) on `bench_p6` (`n=1,000`): MUST flip `Spearman(top1_score, P@1)` across the 4 length buckets from strongly negative to **`>= +0.50`**, improve `bpp` by `>= -0.04` bits/play, and lift `light_25_40` NDCG@20 by `>= +20 bps`.
  - Hypernetwork `Profile2Metric` trained on `564k` users (`1 CU`): **KILL** if it fails to beat static `lam(L)` by `>= +25 bps` on `light_25_40` or `>= +20 bps` overall.
- **Implementation Sketch against Codebase:**
  - `src/eigenrhythm/model/unified_v3.py:766-920`: add `return_posterior_var: bool = False` inside `solve_eb_ridge_weights_fast` using the existing `chol_K` / `c_fac` factor (`O(N D r)` via Woodbury!) + `calibrate_bayesian_scores()`.
  - `src/eigenrhythm/audio_hstu/model.py`: add `Profile2MetricHypernet` predicting `(lam_u, bg_u, g_u, U_u)` fed directly into `BiLevel-CatRidge` (`Exp #2`).

---

### Experiment 8: Listwise Softmax-DPO (`S-DPO`) / Differentiable-NDCG (`DRPO`) Post-Training + Soft Artist-Decay (`Soft-Cap2`)

- **Failure Mode & Ceiling Gap Attacked:** Bridges the final gap between surrogate likelihood/InfoNCE training and **exact Top-20 preference order** (sticky `>=3` plays vs exploratory `+1` vs OAD `-1` vs explicit skips `-2` vs high-scoring false positives), AND recovers the **`1,138` hits (`629` sticky)** evicted across `31.7%` of users by hard greedy `cap=2` truncation (`FMDA FM-9`, where soft repeat decay `pen=0.35 + cap=2` lost only `-42 bps` vs `-204 bps` for hard `cap=1` while gaining `+2.62` unique artists!).
- **Mathematical Formulation:**
  1. **Multi-Negative Plackett-Luce `S-DPO` + `DRPO` (`arXiv:2406.09215`, `arXiv:2410.18127`):** Freeze the converged Stage-3/4 model as $\pi_{\text{ref}}$. On each user's on-policy Top-200 list, construct graded preference sets $c^+ \in \mathcal{P}_{\text{sticky}} \cup \mathcal{P}_{\text{pos}}$ vs hard on-policy negatives $\mathcal{N}_{\text{hard}} = \mathcal{N}_{\text{skip}} \cup \mathcal{N}_{\text{oad}} \cup \mathcal{N}_{\text{top20-fp}}$ and optimize:
     $$\mathcal{L}_{\text{S-DPO}}(\theta) = -\mathbb{E}_{u, c^+}\!\left[w_{\text{DCG}}(c^+) \log \sigma\!\left(-\log \sum_{c^- \in \mathcal{N}_{\text{hard}}} \exp\!\left(\beta \left[\Delta_\theta(u, c^-) - \Delta_\theta(u, c^+)\right] + m(c^+, c^-)\right)\right)\right]$$
     where $\Delta_\theta(u, c) = \log \frac{\pi_\theta(c|u)}{\pi_{\text{ref}}(c|u)}$, $w_{\text{DCG}}$ weights sticky plays `2.0x` and top-rank inversions via `DRPO`, and margin $m(c^+, c^-)$ enforces graded separation (`skip > oad > unplayed_fp`).
  2. **End-to-End Soft-Decay Diversity (`Soft-Cap2`):** Inside Top-200 reranking and serving, apply differentiable soft artist-count decay (`score -= pen * max(0, art_rank - 1)`, `pen = 0.35`, with hard `cap=2` floor) so the second track of a strong artist stays only when genuinely high-margin rather than blindly evicting hits!
- **Expected Gain:** **`+40 to +110 bps` `bench_p6`**, **`+40 to +100 bps` `ug1k`**, **`+50..+120 bps` on `sticky_ndcg@20`**, and `>= 25%` reduction in `cap=2`-evicted sticky hits.
- **Falsification Criterion (`$0 CU` Invariants -> `0.5-1 CU` V6E1):**
  - Mandatory adversarial mutant tests (`AGENTS.md` Guardrail #2): `policy == ref` under `train()` -> **`KL == 0.0` exact**, `NaN`/`Inf` -> fail closed, Gaussian noise -> `AUC ~ 0.50`.
  - Local ROCm 500-step Stage-4 `S-DPO` pilot: **KILL** if `sticky_ndcg@20` gains `< +35 bps`, `cold_ndcg@20` gains `< +25 bps`, or `coverage@20` drops `> 1.5 pp` (mode collapse / reward hacking).
- **Implementation Sketch against Codebase:**
  - `src/eigenrhythm/taste_xfmr/dpo.py` (`TasteXfmrDPOLoss`, `mine_dpo_preference_indices`): upgrade pairwise DPO to multi-negative Plackett-Luce `S-DPO` with `DRPO` rank weights and `lb_2852_skips` tier margins (`skip > oad > top20_fp`).
  - `src/eigenrhythm/bench/fast_eval.py` & `scripts/train_v4_h2_reranker.py`: add `soft_artist_decay_rerank(scores, arts, pen=0.35, max_per_artist=2)` evaluated strictly against hard greedy `cap=2` on identical pools.

---

## 4. Explicit "Do Not Repeat / Killed" Ledger

Every approach below has been **empirically falsified or proven invalid** under `eigenrhythm`'s 100% audio-inductive zero-leakage contract. Do NOT spend engineering time or TPU CU revisiting them:

| # | Killed / Falsified / Invalid Approach | Exact Falsifying Evidence | Primary Source |
|---:|---|---|---|
| 1 | **Standalone neural / fast-weight user models replacing Ridge (`AudioHSTU`, `B1 Gated DeltaNet`, `B2 Longhorn`, `C1 ParaTTT`)** | Lose **`-166 to -906 bps`** vs closed-form Ridge on both `bench_p6` and `ug1k`; `B1` collapses coverage to `14-18%`; amortization gap confirmed structurally. | `BAKEOFF_REPORT.md`, `TASTEXFMR_ARCHITECTURE_RESEARCH_2026.md` |
| 2 | **Pure Semantic-ID / RQ-VAE / `TIGER` / `OneRec` generative retrieval** | Cold-start collapse on unseen atomic tokens / unsupported SID paths (`arXiv:2607.21101`); leaks CF/metadata or degenerates under 100% audio-inductive 0-play-artist contract. | `TASTEXFMR_ARCHITECTURE_RESEARCH_2026.md §5`, `arXiv:2607.21101` |
| 3 | **`ACARec` / artist-catalog CF at cold-start inference** | Degraded unseen-artist `artist/local` (`0.473 -> 0.399`, `-740 bps`) and strictly INVALID under 100% audio-inductive 0-play-artist eval. | `docs/EVAL.md`, `eigenrhythm.md` |
| 4 | **WSP (`best_wsp_encoder.pt`) drop-in weight surgery on `#622b`** | Fails `+50 bps` kill-bar post-`P0-1`: `ug1k PA +0.4 bps`, `S2w2 -14.5 bps`, `bench_p6 S1 -15.6 bps`. *(Keep only `pool_cf T=3.0` + `L10/11` rank-crush forensics.)* | `outputs/wsp_surgery/WSP_REPORT.md` |
| 5 | **Re-extracting legacy 4 teachers (`OMAR-RQ`/`MERT`/`CLAP`/`MuLan`) on 500k+ tracks** | `#714` (`#622b` warm-start `460/460` tensors + `P0-1`) already beats inductive `4T` on every cold-start headliner (`cov@20 +2.88 pp`). Only extract new orthogonal teachers (`Qwen3-ASR AuT`). | `eigenrhythm.md`, `SPEC_731_V3_HSTU.md` |
| 6 | **Scaling `EncoderV2/V3` params beyond `250M` on `106k` tracks or scaling Stage-1 steps at `>=125M`** | `106k` tracks is `74.5%` data-limited; params-only caps at `70.15%` even at $N \to \infty$ (`125M -> 284M` buys only `0.012 bpp`); `3.5k -> 20k` S1 steps changes `bpp` by `-0.0066`. | `docs/BAYES_OOD_SCALING_ANALYSIS.md`, `docs/SCALING_LAW_BAYES_FLOOR.md` |
| 7 | **Zero-shot cross-suite / external-LB QueryBank `LME` hubness (`#774`)** | Fails OOD transfer: `bench_p6 -> ug1k` **`-35.9 bps`** (`corr=0.197`), `ug1k -> bench_p6` **`-6.7 bps`**, external LB -> `bench_p6` **`-16.3 bps`** (`corr=0.139`). Valid ONLY with in-domain ref bank or in-batch LOO training. | `eigenrhythm.md`, `BAKEOFF_REPORT.md` |
| 8 | **Post-hoc CSLS tuning to fix student hubness (`w_csls = 0.0..0.6`)** | Zero closure of `v2.3` vs `4T` `ug1k` gap (`delta` stays `-181 to -233 bps`). Hubness must be fixed upstream in representation geometry (`BiLevel-CatRidge` + uniformity). | `outputs/v23_failure_audit/FAILURE_AUDIT.md §3A` |
| 9 | **`ListNet` alongside InfoNCE in Stage-3** | Cosine similarity `0.997-1.000` with InfoNCE (100% redundant compute). Replaced by `proto_balance` / `MIMA` / cap-feasible LambdaRank. | `eigenrhythm.md`, `audio_hstu/losses.py` |
| 10 | **Raw `cross_head_vicreg_cov` (unstandardized centered covariance on unit-norm heads)** | Exploits mean-shift loophole (`-36.1%` free loss drop by collapsing `||mu||` `17.6x`), driving `58-93%` of L2^2 drift in `#622 v1`. Always use per-dim correlation + explicit `||mu||^2` guard. | `docs/622b_loss_audit.md` |
| 11 | **Training Stage-2 (`SetRankV2`/`H2`) on memorized `cf_s`, detached Stage-1 scales, `bce_weight=0.20`, or `art_log_depth`** | Subtracts pure audio (`corr=-0.637`), destroys `-27.3%` 0-play-artist Sticky NDCG, fails `-55/-602 bps` on scale mismatch (`#819`), regresses R6 (`0.285 -> 0.263`) & Coverage (`35.9% -> 32.4%`). | `FAILURE_MODES_DEEP_AUDIT.md FM-2/3`, `BAKEOFF_REPORT.md` |
| 12 | **Naive multi-interest (`K=3` K-Means, Local kNN, ungated Dual-Subspace `max`, un-gated `mean_pool`)** | Lose to linear `EB-Ridge` in **every** eclecticism quartile `Q1..Q4` (`Local kNN` `-76.7%` on Q4; `K=3` `-25.6%`; ungated `max` `0.1382 vs 0.1389`; `mean_pool` `-132/-181 bps`). | `BENCHMARK_1K_FAILURE_AUDIT.md §4.2`, `FMDA FM-6`, `eigenrhythm.md` |
| 13 | **`artist_coherence_scale_preserve=False` depth-shrunk LOO & raw mainstream `P_eb` (`cond=98.5`)** | Leak popularity (`rho=+0.576` depth, `r=-0.727` `P_eb`), penalizing Long-Tail `-16.9%` to `-30.2%` and crashing `session_next_258` by `-30.3%`. | `FAILURE_MODES_DEEP_AUDIT.md FM-2, FM-6` |
| 14 | **Standalone `v_production_era` DSP (80-d) & quadratic `deg=2` loudness projection** | Val selected `wp=0.00` in S1 (hurt `ultra -8.9 bps`); `deg=2` `mix_db` hurts every head (`-10..-20 bps`). Keep only linear `deg=1` `mix_db` masking (`dynamics[:, 8]`). | `bet12_vocal_prod_pilot/REPORT.md`, `GAP_DIAGNOSIS.md §3` |
| 15 | **50%-overlapping 3rd preview chunk (`7.5-22.5s`), 3-chunk `MaxSim`, `24 kHz` mono Opus, `24 kHz` stereo `lvl=0.80`** | `+50%` compute for `-1 bps` NDCG / `-9 bps` IPS / `-22 bps` R6; `24k` mono kills `>12.2 kHz` (`71.9 dB` LSD) & stereo (`130.7 dB`); `24k` stereo `lvl=0.80` is `28.8%` larger than `48k` stereo `lvl=0.85` yet worse! | `AUDIO_INPUT_AND_SPREAD_RESEARCH.md §1.2, §2.1` |
| 16 | **Global linear weight rescaling (`pool_mode="global"`) when adding auxiliary views** | Stole `14.96 pp` from `cf_main` (`0.68 -> 0.53`), causing `-46.2 bps` regression in `#679`. Always use `pool_mode="audio_only"`. | `docs/CFENC_FORENSICS_679.md` |
| 17 | **Cumulative `Block/Full AttnRes`, full-token audio looping, `nGPT`+`Delta`, `MoR`, Lorentz/Hyperbolic cones** | Routing collapse (`PPL 29.70 -> 31.76/33.36`), AudioSet mAP drop (`0.3247 -> 0.3099` at `8x` MACs), Riemannian instability for zero gain at 256-d. | `docs/DEEP_ARCH_RESEARCH_2026.md §3-4`, `docs/EVAL.md` |
| 18 | **Hard `cap=1` truncation, `bandit.py` independent scalar arms, & `val_loss`-only checkpointing** | Hard `cap=1` costs `-204 bps` vs `-42 bps` for soft decay `0.35 + cap=2`; `#731 v1` dropped `val_loss` by `-0.81` while collapsing `ug1k` to `0.01111` (`xcorr=0.9995`). Always gate on fail-closed `online_ug1k` (`xcorr < 0.40`, `asp_cos_max < 0.25`, `g_eff >= 5.0`, `bank_stale == 0`). | `FMDA FM-8/9`, `STATUS-HISTORY.md`, `V6E1_AUDIT4_GATE.md` |

---

## 5. Execution Sequence & Realistic Path to `70-80%` Bayes Optimal

### Prerequisite #0 (Before Any V4 TPU Spend, `~0.5-1 CU` total)
1. **Finish V3 Stages 1-3 on `master @ 40b862f`** (after closing Audit-4's 4 ops gates: Drive sync of B1/B2, sync of `online_ug1k_bundle/`, updated `launch_commands.sh`, and 1-batch live `V6E1` MFU/HBM preflight `>= 25%` MFU).
2. **Pin the Bayes floor `L_inf` (`docs/BAYES_OOD_SCALING_ANALYSIS.md` R1):** Run 4 quick scaling cells at `D = 212k` and `425k` (`125M` & `250M`, `~1-1.5 CU`) using our now-staged 700k audio lake so `L_inf` CI collapses from `[0.0, 12.19]` to `< +/- 0.10 bpp` before deciding whether V4 ever needs `>284M` params.
3. **Establish frozen post-`4370974` `A0` baselines** on both `bench_p6` and `ug1k` (matching `allow_mask` artist-sibling exclusion) for apples-to-apples V4 tracking.

### Realistic Cumulative Waterfall (Conservative Overlap-Discounted Estimates)

| Milestone | `bench_p6 cap2` (Target `0.175-0.225`) | `ug1k cold@20` (Target `0.260-0.315`) | `ug1k uug@20` (Target `0.145-0.175`) | Primary Lever |
|---|---:|---:|---:|---|
| **Current V2 Reference (`#714`, post-`P0-1`)** | `0.1286` | `0.1971` | `0.1007` | `#622b` + Whisper + 40k ind-CF |
| **+ V3 Baseline (700k lake + `AuT` + 564k Stage-3)** | `~0.140-0.150` | `~0.215-0.230` | `~0.112-0.122` | `13x` audio hours, `25x` taste users, `Qwen3-ASR AuT` |
| **+ V4 Core (`Exp #2` + `Exp #3` + `Exp #4`)** | `~0.160-0.180` | `~0.240-0.265` | `~0.130-0.148` | `V4-NoSquash` + `BiLevel-CatRidge` + Signed 700k CF / `SEMCo` + `MAMEX` + `ESC` |
| **+ V4 Structure & Personalization (`Exp #5` + `Exp #6` + `Exp #7`)** | `~0.172-0.195` | `~0.255-0.285` | `~0.140-0.160` | `SongFormer-AggNet W=16` + `Gated-MIMA/SignedVeto` (`1.5M` skips) + `Profile2Metric/BayesCal` |
| **+ V4 Stage-2 & Preference Polish (`Exp #1` + `Exp #8`)** | **`~0.190-0.225`** | **`~0.275-0.315`** | **`~0.150-0.175`** | **Scale-matched OOF Top-500 Reranker (`H2-SetRank-Cap2`) + `S-DPO`/`DRPO` + `Soft-Cap2`** |

> **Honest Ceiling Caveats:**
> 1. **Irreducible noise floor (`FMDA §1`):** `24.30%` of sticky (`>=3`) and `34.87%` of all held-out ListenBrainz tracks are missed by Top-500 of Stage-1, Local kNN, Pure Audio, AND warm 40k `EASE^R` combined; this bounds absolute NDCG@20 even at `100%` of Bayes optimal.
> 2. **Pure Audio (`0%-CF`) vs Inductive-CF (`S1+CF`) Distinction:** On strictly `0%-CF` pure audio (`v_taste_direct = 0`), reaching `70%` of the old `L_inf = 11.81` is achieved by the 700k lake + `Exp #2/#4/#5`, whereas `80%` pure-audio requires lowering `L_inf` via orthogonal modalities (`AuT` vocals, full-length arc, `32 kHz` stereo craft) or expanding beyond 1M tracks. The `0.175-0.225` / `0.260-0.315` north-star band is achieved in the **100% audio-inductive (audio + distilled/inductive CF, zero test-time CF lookup)** regime!
> 3. **Total V4 Compute Budget:** Every experiment has a **`$0 CU` CPU/local ROCm falsification gate** first; full promoted V4 execution across all 8 experiments totals **`~11-15 CU` on `V6E1`** (assuming `>= 25-35%` MFU fix from Audit-4 holds).

---

## 6. Primary-Source Citation & Verification Ledger

### Verified arXiv Papers (Checked Against `arxiv.org` Abstract Records, 2026-12-25)
- `arXiv:2402.17152`: Zhai et al., *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations* (ICML 2024).
- `arXiv:2602.16986`: Ding et al., *Bending the Scaling Law Curve in Large-Scale Recommendation Systems* (`ULTRA-HSTU`, Feb 2026).
- `arXiv:2502.18965` / `arXiv:2508.20900`: Kuaishou, *OneRec* / *OneRec-V2 Technical Report* (2025).
- `arXiv:2410.02939`: Ding et al., *Inductive Generative Recommendation via Retrieval-based Speculation* (`SpecGR`/`SpecGR++`).
- `arXiv:2607.21101`: *Can Generative Recommendation Reach Cold Items? A Temporal Perspective on Semantic-ID Generation* (Jul 2026).
- `arXiv:2506.15284`: *Multi-Interest Recommendation: A Survey* (Jun 2025).
- `arXiv:2507.10097`: *ULIM: User Long-term Multi-Interest Retrieval Model* (Jul 2025).
- `arXiv:2609.12842`: *MIMA: Multi-Interest Recommendation via Multi-Positive Exclusive Assignment* (Sep 2026). *(Verified correction: `2512.10097` is an unrelated Muon Collider HEP paper.)*
- `arXiv:2607.05803`: Killingback, *Quantifying and Expanding the Theoretical Capacity of Late-Interaction Retrieval Models* (`Signed MaxSim`, Jul 2026).
- `arXiv:2603.25248`: *ColBERT-Att: Late-Interaction Meets Attention for Enhanced Retrieval* (Mar 2026).
- `arXiv:2510.12327`: Clavié et al., *Simple Projection Variants Improve ColBERT Performance* (Oct 2025).
- `arXiv:2507.09331`: Khrylchenko et al., *Correcting the LogQ Correction: Revisiting Sampled Softmax for Large-Scale Retrieval* (RecSys 2025).
- `arXiv:2604.01994`: Meehan et al., *Sparse Contrastive Learning for Content-Based Cold Item Recommendation* (`SEMCo`, Apr 2026).
- `arXiv:2612.08068`: Atamanyuk, *Theoretical Grounds for Popularity Bias in Two-Tower Models Trained with Cosine-Based Loss* (Nov/Dec 2026). *(Verified correction: replaces mis-cited `arXiv:2611.03456` Liouville PDE paper in repo comments.)*
- `arXiv:2406.09215`: Chen et al., *On Softmax Direct Preference Optimization for Recommendation* (`S-DPO`, NeurIPS 2024).
- `arXiv:2410.18127`: Zhou et al., *Optimizing Preference Alignment with Differentiable NDCG Ranking* (`DRPO`, Oct 2024).
- `arXiv:2308.07192`: Petrov & Macdonald, *gSASRec: Reducing Overconfidence in Sequential Recommendation Trained with Negative Sampling* (RecSys 2023).
- `arXiv:2401.05191`: Lai et al., *Adaptive Hardness Negative Sampling for Collaborative Filtering* (`AHNS`, 2024).
- `arXiv:2305.12768`: Lee et al., *uCTRL: Unbiased Contrastive Representation Learning via Alignment and Uniformity for Collaborative Filtering* (SIGIR).
- `arXiv:2504.02288`: Cui et al., *Shallow AutoEncoding Recommender with Cold Start Handling via Side Features* (Apr 2025).
- `arXiv:2510.16282`: Tan et al., *Profile-to-PEFT* (ACL 2026).
- `arXiv:2605.10991`: Zhang & He, *Test-Time Personalization Scaling Laws* (NeurIPS 2026).
- `arXiv:2509.24696`: Qu et al., *T-POP: Test-Time Personalization with Online Preference Feedback* (ICML 2026).
- `arXiv:2212.07677` (von Oswald et al.) & `arXiv:2211.15661` (Akyürek et al., ICLR 2023): In-context learning approximates gradient descent / ridge regression.
- `arXiv:2407.04620` (`TTT-Linear`), `arXiv:2412.06464` (`Gated DeltaNet`), `arXiv:2407.14207` (`Longhorn`), `arXiv:2610.38255` (`ParaTTT`, Liquid AI).
- `arXiv:2501.01108`: *MuQ: Self-Supervised Music Representation Learning with Mel Residual Vector Quantization* (`MuQ` / `MuQ-MuLan`, Jan 2025).
- `arXiv:2507.03482`: *OMAR-RQ: Open Music Audio Representation Model Trained with Multi-Feature Masked Token Prediction* (Jul 2025).
- `arXiv:2601.21337`: *Qwen3-ASR Technical Report* (Jan 2026).
- `arXiv:2510.02797`: Hao et al., *SongFormer: Scaling Music Structure Analysis with Heterogeneous Supervision* (Oct 2025 / Apr 2026).
- `arXiv:2307.16425`: Kim & Nam, *All-In-One Metrical And Functional Structure Analysis With Neighborhood Attentions on Demixed Audio*.
- `arXiv:2508.08042`: Nguyen et al., *Multi-modal Adaptive Mixture of Experts for Cold-start Recommendation* (`MAMEX`, Aug 2025).
- `arXiv:2612.36000`: Abreu et al., *Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections* (`ESC`, Dec 2026).

### Unverified Secondary Citations Inherited from Repo Docs (Explicitly Flagged)
- `arXiv:2606.23475` (Chamfer lower bound), `arXiv:2605.26575` (hubness vs anisotropy), `arXiv:2611.23677` (`STRM`), `arXiv:2611.23896` (`KRA`), and `arXiv:2404.23077` were quoted directly from `docs/DEEP_ARCH_RESEARCH_2026.md` and `src/eigenrhythm/model/phase8_wave2.py` without independent re-verification of those specific arXiv IDs in this session; treat their arXiv serials as unverified until individually checked.

### Primary On-Disk Code & Telemetry Sources Audited
- `STATUS.md`, `STATUS-HISTORY.md`, `/home/q/.local/share/seimei/research/eigenrhythm.md`
- `docs/BAYES_OOD_SCALING_ANALYSIS.md`, `docs/SCALING_LAW_BAYES_FLOOR.md`, `docs/622b_loss_audit.md`, `docs/CFENC_FORENSICS_679.md`, `docs/SPEC_731_V3_HSTU.md`, `docs/EVAL.md`, `docs/ML_SILENT_BUG_AUDIT.md`, `docs/BENCHMARK_1K_FAILURE_AUDIT.md`, `docs/BENCHMARK_UNDERGROUND_1K.md`, `docs/FAILURE_MODES_DEEP_AUDIT.md`, `docs/AUDIO_INPUT_AND_SPREAD_RESEARCH.md`, `docs/DEEP_ARCH_RESEARCH_2026.md`, `docs/V6E1_AUDIT4_GATE.md`, `docs/V6E1_TRAINING_DISASSEMBLY.md`, `docs/TASTEXFMR_ARCHITECTURE_RESEARCH_2026.md`
- `outputs/p01_whitening_reeval/{summary.md,metrics.json}`, `outputs/v23_failure_audit/FAILURE_AUDIT.md`, `outputs/v23_gap_diag/GAP_DIAGNOSIS.md`, `outputs/bet12_vocal_shootout/REPORT.md`, `outputs/bet12_vocal_prod_pilot/REPORT.md`, `outputs/wsp_surgery/WSP_REPORT.md`, `outputs/step2_gradcache_cotrain_v2/{cotrain_summary.json,head_mu_norms.jsonl}`, `outputs/step2_gradcache_cotrain_v3_622c/rep_health.json`, `outputs/lb_2852_skips/{feedback_stats,summary_pass1,summary_pass2}.json`, `outputs/wave0_multi_source_mega/shards/manifest.json`, `outputs/harvest_731/manifest_stats.json`, `outputs/v3_731_v6e1_v3/{launch_commands.sh,online_ug1k_bundle_summary.json,P0-2_REFRESH_WINDOW_ANALYSIS.md}`, and `exp/tastexfmr-bakeoff` `outputs/tastexfmr_bakeoff/{BAKEOFF_REPORT.md,A0_DRIFT_FINDINGS.md}`
- Source verified at `40b862f`: `src/eigenrhythm/encoder_v3/{config,model,losses}.py`, `src/eigenrhythm/audio_hstu/{config,model,losses}.py`, `src/eigenrhythm/model/{unified_v3,phase8_wave2}.py`, `src/eigenrhythm/encoder_v2/hard_neg_miner.py`, `scripts/train_731_v6e1.py`.
