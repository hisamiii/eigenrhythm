# EigenRhythm Calibrated Adversarial Research Audit & Post-#530 Execution Ladder (2026)

**Date:** 2026-12-13  
**Branch:** `research/adversarial-audit-2026`  
**Audited Inputs (Read Completely):**
1. `FRONTIER_RESEARCH_2026.md` (140 verified 2025-2026 frontier papers, Part I + Part II)
2. `FAILURE_MODES_DEEP_AUDIT.md` (11 empirically proven failure modes + 29 frontier remedies)
3. `ML_SILENT_BUG_AUDIT.md` (34 empirically verified code, math, teacher, eval, and ONNX bugs across Round 1 + Round 2)

**Constraint Verification:** Strictly read-only on all `data/` and existing source code; zero Colab/GPU runs; zero em dashes.

---

## 0. Executive Summary & Cross-Report Reality Check

Before ranking a single 2026 moonshot, cross-referencing all three forensic reports exposes **four foundational collisions** that invalidate naive extrapolation from the frontier scout alone:

1. **The Inflated Baseline & Ghost-Oracle Trap (`#551` vs `#550`):** `FRONTIER_RESEARCH_2026.md` anchors moonshots against `p6g`'s `0.1614` Flagship / `0.1837` Peak NDCG@20 and `0.6573 / 0.7328` Top-500 Oracle. However, `FAILURE_MODES_DEEP_AUDIT.md` empirically proved that:
   - **`-0.0282` of `p6g`'s `+0.0270` LOO gain was variance-inflation popularity leakage (`scale_preserve=False`)**, where deep mainstream artists got `1.4x` wider score std (`Spearman(depth, pop) = +0.5762`);
   - `P_eb` (`cond = 98.5`) imposes `Spearman = -0.7269` popularity bias, shrinking `electronic` and `jazz` hardest;
   - `SetRankV2` actively **subtracts pure audio** (`corr(delta, mu_s) = -0.6372`) and destroys **`-27.3%`** of 5-fold 0-play-artist Sticky NDCG (`0.0502 -> 0.0365`);
   - **`24.3%` of sticky (`>= 3` plays) and `34.9%` of all test tracks are an irreducible noise floor** unrecoverable even by 40k warm `EASE^R` + audio + local kNN. The real Bayes ceiling on `bench_p6` is **not `1.000`**, and the true Stage-2 headroom is concentrated in the `54.47%` of sticky targets already sitting inside Stage-1 Top-500.
2. **Stop-Ship Corruption Inside Live `#530` & Core Pipelines (`#554`):** `ML_SILENT_BUG_AUDIT.md` proved that live `#530` `encoder_v1` v1.2 is currently undermined by **8 critical training/eval bugs** (`P7-01` raw un-centered teachers with `rand_cos = 0.9974` causing constant-mean collapse; `P7-02` `pair_weights` passed as BCE label `y` pushing `78.92%` of positive CF pairs to negative logits; `P7-03`/`V12-02` mono-vs-stereo joint norm crushing mono `mid_mel` std to `0.388x`; `P7-04` Stage-2 pairing random unrelated tracks; `P7-05` zero DataLoader worker sharding; `P7-06` WSD decay never triggering; `P7-07` circular 1.5s time-shift breaking `K=6` targets; `P7-08`/`UG1K-04` 6 fatal eval crashes + silent all-zero audio on 48 kHz `ug1k`; `V12-01` fp16 `RMSNorm` silent zero-collapse) plus **system-wide retrieval/extraction bugs** (`RET-01` `if i < int(j)` causing `22.17x` late-index RDLAE out-degree starvation; `RET-02` `B^2` SigLIP `~200x` dilution + `59.2` unmasked collisions/batch; `AUD-01` `drums_db` indexed as `mix_db` across 7 files; `AUD-02` double RMS norm; `AUD-03` 10s truncation & dropped MERT layers `9-11` and `17-19`; `RET-04` one-sided CSLS `100%` identical to plain kNN). Testing any 2026 moonshot on top of broken targets, inverted labels, and leaky splits produces meaningless noise.
3. **Data-Scale & Hardware Reality of `eigenrhythm`:** Active catalogs are **`10k-26k` tracks today (`100k-250k` next)** and **`40k-250k` ListenBrainz users** (not 10T web tokens or 100M users). Serving runs on consumer CPU (`flowz13`, AMD Ryzen AI MAX+ 395, 8 threads, ONNX opset-18 INT8) where `nano` (`22.4 MB`) already hits `175x` RTF and `base` (`119.7 MB`) already hits `126x` RTF. And **`97.9%` of personal discovery candidates (`22,188/26,330`) plus `100%` of `bench_p6`/`ug1k` tracks are 30-second previews** (`ug1k` chunks are `10.0s`).
4. **Live Web Fact-Check of 2026 Citations (Anti-Hype Audit):**
   - **Verified Real:** `m-a-p/MERT-v2-FullSong` (`2609.33757`, `CC BY-NC 4.0`, 632M, 24L, 25 Hz), `laion/clap2-large-audioxl-s1B` (**Apache 2.0!**), `HeartMuLa`/`HeartCodec-oss` (`2601.10547`, Apache 2.0), `Doc-to-LoRA` (`2602.15902`, + `2611.30825` distractor study), `DeepSeek Engram` (`2601.07372`), `UltraMemV2` (`2508.18756`), `C-RADIOv4` (`2601.17237`), `TurboQuant` (`2504.19874`), `LEMUR` (`2601.21853`), `Mamba-3` (`2603.15569`), `STRM` (`2611.23677`), `CRAM` (`2611.17309`), `Shared Memory in Looped Transformers` (`2610.02383`), `Adaptive-Depth Is a Finishing Stage` (`2610.14252`), `Audio Looped TTS` (`2609.29768`), `TabPFN-3` (`2605.13986`), `Whitening Inverts the Hierarchy` (`2609.23117`), `What Makes a Good Layer?` (`2608.14819`), `DEQL` (`2603.07402`), `CSRv2` (`2602.05735`), `GloP` (`2612.02056`), `ResMem / From Lookups to Lessons` (`2611.00450`), `Kernel Ridge Attention` (`2611.23896`), `BITCOS` (`2609.16338`), `nGPT 4-bit` (`2605.06067`), `AttnRes` (`2603.15031`), `AudioFM` (`2610.34183`), `Unified Music ID` (`2608.19919`), `SongFormer` (`2510.02797`), `MSAF` (`2601.12222`), `DiffCold` (`2606.12245`), `FdAudio` (`2607.10421`), `SEMCo` (`2604.12990`).
   - **Citation Errors / Domain Stretches Caught:**
     - `arXiv:2610.13809` cited in `FRONTIER_RESEARCH_2026.md` is an unrelated GPU sensor-timing paper; the real *"How to Loop Your Transformer"* (Ekbote et al., Meta FAIR & MIT) is **`arXiv:2610.40325`**.
     - `SourceFlow` is **`arXiv:2611.04455`** (not `2611.04576`).
     - **`Music-JEPA` (`arXiv:2607.22000`)** is a **piano world model conditioned on explicit pianoroll + pedal performance actions**, NOT an action-free mixed-audio drop/skip predictor.
     - **`SEMCo` (`arXiv:2604.12990`)** performs content-based cold-start *without* CF alignment; its directly transferable piece for `eigenrhythm` is sparse $\alpha$-entmax sampled softmax.

---

## 1. Master Calibrated Verdict Table (All 26 Audited Proposals & Moonshots)

| ID | Proposal / Moonshot | Source | Failure-Source Class | Calibrated Verdict | 10-30 Min Falsification / Gate |
|---|---|---|---|---|---|
| **A01** | **Wave-0 Bug Fixes + Entity/Remaster Dedup (`#554` + `FM-4` + `FM-11`)** | `#554`, `#551` | N/A (Proven Bugs) | **`TIER-1: IMMEDIATE`** | Zero crashes, `0%` ear-test artist leak, symmetric RDLAE |
| **A02** | **Inductive CF Overhaul (`DEQL`, Signed `B_ij<0`, `L^3AE`, Low-Rank + 5-Fold OOF Early Stop, `FM-1`)** | `#551`, `S5` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 15m CPU: `>= +0.015` 5-fold 0-play-artist NDCG |
| **A03** | **Popularity Debiasing (`IPS P_eb`, `cond<=10`, `G_pop`, `scale_preserve=True`, Ban `art_log_depth`, `FM-2`)** | `#551` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 10m CPU: `>= +10%` Long-Tail & higher IPS/Coverage |
| **A04** | **Stage-2 Anti-Collapse + `GloP` + `VLM2Rec`/`MAMEX` Dropout + Cap-Feasible LambdaRank (`FM-3`, `R3`)** | `#551`, `R3` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 20m CPU: `corr(delta, audio) > 0`, `>= +0.015` 5-fold Sticky |
| **A05** | **Closed-Form Calibration, `EB-Ridge LinTS`, Sherman-Morrison, Fatigue, MAP-DPP + `Spherical Steering` + Conformal `K_u`** | `FM-7..9`, `L7`, `P3.4` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 15m CPU: fixes `7.6x` calibration, `+2.6 ua@20`, skip AUC |
| **A06** | **Stage-1 Teacher Squeezing: `C-RADIOv4` + `DINOv3` Gram Anchor + `Dispersive` + `CWD` + `2608.14819` Layers** | `S1`, `S4`, `P4.1`, `P4.3` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 20m GPU/CPU: all 5 heads beat raw baseline, `>=98%` stem retention |
| **A07** | **`MERT-v2-30s` / `MERT-v2-FullSong` (632M) + Unmuted `CLAP2-L` (`PE` Mid-Layers + `NaFlex` `K=6`) + `EP`/`ALF`** | `T1`, `T3`, `S2`, `P4.1` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 20m Colab probe: `>= +0.005` Pure Audio / `electronic` lift |
| **A08** | **Retained Whitened Norm Atypicality `log(\|\|z_white\|\|)` + Ledoit-Wolf ZCA (`S3`) + `LHF` Per-User Router (`R4`) + `DBSN` (`FM-5`)** | `S3`, `R4`, `FM-5` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 10m CPU: `k10_skew < 2.0` on `stems_w`, `>= +0.005` `Q1`/macro NDCG |
| **A09** | **`Taste2LoRA` History-to-LoRA Hypernetwork (`M1`)** | `M1` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU: `>= +0.008` macro NDCG, `>=0` 5-fold, `+0.025` veto AUC |
| **A10** | **`Mini-TastePFN` Coordinate-Free Cross-Attention Ranker (`M2`) + `Mini-WHALE` (`R4`)** | `M2`, `R4` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 25m CPU: `>= +0.010` `light_25_40` NDCG, `0` R6 regression |
| **A11** | **`STRM` 2-Layer Recursive Stage-2 Set Reranker (`P1.2`)** | `P1.2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 20m CPU: `>= +0.005` cap=2 NDCG over `GloP-MLP500`, `<10ms` |
| **A12** | **Middle-Block Looped Conformer (`2610.40325`) + Fixed-First Adaptive Depth (`P1.1`, `P1.3`)** | `P1.1`, `P1.3` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 25m GPU: iso-param looped `nano` beats static by `>= +0.005` cos |
| **A13** | **`Acoustic-Engram` (`M3`) vs `UltraMemV2` Tucker + `ResMem` Parametric Residual (`P2.1`, `P2.2`)** | `M3`, `P2.1`, `P2.2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU: `>= +0.008` 5-fold 0-play-artist / `Worst-100` AUC |
| **A14** | **1-Step `MeanFlow` / `DiffCold` / `JiT` Multi-Hypothesis Cold Transport (`M4`, `P4.3`)** | `M4`, `P4.3` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 20m CPU: `>= +0.015` Worst-100 AUC or `>= +0.008` unseen-art R6 |
| **A15** | **`Mamba-3` Complex-MIMO SSM Block (`L2`) + `Block AttnRes` / `DIFF V2` (`L1`, `L3`)** | `L1`, `L2`, `L3` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 5m ONNX latency gate `<=1.2x` + 20m GPU `>= +0.008` `electronic` |
| **A16** | **`TurboQuant` 3-Bit Compression + `LEMUR` Single-Vector MaxSim (`M5a`)** | `M5` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 10m CPU: `TurboQuant` `<0.002` NDCG loss; `LEMUR` `>=95%` R@1000 |
| **A17** | **Generative & Critic Teachers (`ACE-Step 1.5` DiT, `HeartCodec`/`HeartCLAP`, `Music Flamingo` 556-pair Skip Probe)** | `T2`, `T5`, `T6` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 25m Colab: `ACE-Step` `+0.010` `electronic`; `Flamingo` `+0.04` veto |
| **A18** | **`Kernel Ridge Attention (KRA)` Selective Forgetting (`FM-6`) + `GemiRec` Dictionary Multi-Interest** | `FM-6`, `L5` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU: `>= +0.015` `session_next_258` or `+0.04` PU `chrono/new` |
| **A19** | **Skip & Stem Micro-Upgrades: `MSAF` Cross-Stem + `Opposing Skip` + `CaIRec` + `Moirai 2.0` Quantiles + `CRAM` + `CSRv2` + `PopSteer` + `Rabtriever` + Action-Free `k->k+1` JEPA** | `P3.1`, `P3.3`, `P3.4`, `P4.2`, `L8`, `R1`, `FM-1/2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m each on cached `bench_p6`/`library.db`; strict Pareto gates |
| **A20** | **Elastic In-Place `LaCT` TTT (`M7`) & `MIRAS-Yaad` Continual Memory (`L5`)** | `M7`, `L5` | `(B) SOFT` | **`TIER-3: DEFER`** | Deferred per user direction + redundant with closed-form `LinTS` |
| **A21** | **`RaBitQ-SSD` / `SymphonyQG` 10M-Track NVMe ANN (`M5b`) + `FusID`/`AST` 4B SIDs (`R2`) + `BiSpace` Patching (`P2.3`)** | `M5`, `R2`, `P2.3` | `(B) SOFT` | **`TIER-3: DEFER`** | Blocked on `>= 1M` local catalog scale (`MRL-64` is `6.3 MB` at 100k) |
| **A22** | **`nGPT` Native 4-Bit (`M6`), `Manifold Muon`/`Dion3` (`L4`), `Range-GRPO` (`L6`), `MuS3D`/`SynthFlow` (`A2`/`A5`), `Impatient Bandits` (`R5`), `Arousal` (`P3.2`), `Long-ECG` Plug-In (`P4.2`)** | Multi | `(B) SOFT` | **`TIER-3: DEFER`** | Revisit only after Phase 8 hits `250k+` tracks or months of live logs |
| **A23** | **`BITCOS` `1.485-Bit` Ternary Quantization for `<120M` ONNX Audio Encoders (`M6b`)** | `M6` | **`(A) HARD WALL`** | **`TIER-4: HARD-WALL KILL`** | Zero ONNX opset-18 kernel; ternary ruins `<120M` continuous cos |
| **A24** | **Action-Conditioned `Music-JEPA` (`arXiv:2607.22000`) As Cited (`A1-literal`)** | `A1` | **`(A) HARD WALL`** | **`TIER-4: HARD-WALL KILL`** | Requires MIDI pianoroll+pedal action stream absent from mixed audio |
| **A25** | **Full-Song `4-Min` Native Encoder (`H-Net`/`FlexiCodec` `3 Hz`) as Primary Discovery Model (`M6a`)** | `M6` | **`(A) HARD WALL`** | **`TIER-4: HARD-WALL KILL`** | `97.9%` personal & `100%` bench candidates are 30s/10s previews |
| **A26** | **Pure-Audio-Only Recovery of Zero-MI Cultural Disconnects (`B2` Extreme Tail) + Legacy 5-Member Perceiver & Flat-Whitened Transductive CF MLP** | `B2`, `FM-1`, `FM-8` | **`(A) HARD WALL`** | **`TIER-4: HARD-WALL KILL`** | Data Processing Inequality (`I(audio; bridge) ~ 0`); dominated |

---

## 2. Deep Calibrated Audits (Red-Team Attack + Hard/Soft Split + Steelman + Micro-Test)

Every major proposal is subjected to the **Anti-Lazy-Kill Calibration Protocol**: we never dismiss an idea because an adjacent paper or naive implementation struggled. Every non-Hard-Wall item receives our strongest possible steelman for `eigenrhythm` and a 10-30 min falsifiable test capable of proving our own skepticism wrong.

---

### Group A: High-Conviction Immediate Upgrades (`TIER-1`)

#### A01. Wave-0 Bug Fixes, Entity/Remaster Deduplication & Honest Benchmarks (`#554` + `FM-4` + `FM-11`)
- **Red-Team Attack:** Fixing bugs has zero paper glamour, and cleaning `11.1%` collab leakage (`FM-4`) plus removing `scale_preserve=False` variance-inflation (`FM-2`) will make *raw headline `bench_p6` NDCG@20 drop on paper* before real gains appear. Teams frequently resist clean rulers because the dashboard temporarily goes down.
- **Failure-Source Separation:** Not an uncertainty; 34 bugs and 40% ear-test leakage are **empirically proven defects** on local tensors.
- **Steelman & Verification Gate:** Apply all P0 `#554` fixes (`P7-01..12`, `V12-01..04`, `AUD-01..04`, `RET-01..07`, `UG1K-01..07`, `DATA-01..02`), atomic multi-artist credit splitting + Bandcamp subdomain/SoundCloud slug/`source_seed` blocking + `XFD`/`GTAVI` regex + audio duplicate gate (`cos > 0.96` vs library, `cos > 0.92` within-slate), macro-bucket-equalized NDCG@20, cap-feasible `IDCG@20`, and PU-clean personal `chrono/new`. **Gate:** `100%` unit tests pass, `0/30` known-artist leaks in personal ear-test, `0` decile drop in RDLAE pairs, and `~0.0` random-pair cosine on all Stage-1 targets.
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`** (Mandatory prerequisite before EVERY other experiment).

#### A02. Inductive CF Overhaul (`DEQL`, Signed `B_ij < 0`, `L^3AE`, Low-Rank Bottleneck + 5-Fold Artist Early Stop)
- **Red-Team Attack:** `FM-1` proved the current 2.5M-param `AttentiveStatsCFProjector` + `eff_rank = 511/512` flat whitening collapses `2.7x` on strict 5-fold 0-play artists (`0.1256 -> 0.0467`). Risks of the proposed remedies: (a) over-regularizing `RDLAE` toward audio via `L^3AE` (`2508.13500`) could wash out genuine non-acoustic cultural bridges (`B2` Worst-100); (b) retaining noisy negative `RDLAE` edges (`B_ij < 0`) without magnitude thresholding could push apart genuinely compatible tracks that simply never co-occurred due to sparsity; (c) `SEMCo` (`2604.12990`) originally runs content-only without CF alignment.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Every risk is controlled by regularization strength and inductive validation.
- **Steelman & 15-Min CPU Falsification Test:** (1) Fix `RET-01` (`if i < int(j)`) and `RET-02` (`B^2` SigLIP + collision masking); (2) replace `RDLAE` with **`DEQL` (`2603.07402`, $b > 0$)** + mild **`L^3AE`** audio shrinkage (tuned strictly monitoring Worst-100 AUC); (3) keep only strong negative conditional precision edges (`B_ij < -tau`, top 10% most negative pairs among acoustically *similar* tracks) as **explicit hard negatives** alongside $\alpha$-entmax (`SEMCo` $\alpha=1.5$) sparse contrastive loss; (4) shrink projector capacity to a **low-rank residual adapter (`rank=64` + strong weight decay, `<300K` params, `AnchorRec` geometry preservation)**, replace flat `lam=0.002` whitening with `eff_rank` spectral decay (`eps_ratio=0.02`), and early-stop **strictly on held-out 0-play-artist validation AUC**.
  - *Micro-Test (15 min CPU on `bench_p6`):* Run strict 5-fold 0-play-artist + unseen-artist R6 + `ug1k` evaluation. **GO:** Strict 5-fold 0-play-artist Cold NDCG@20 lifts `>= +0.015` (`0.0467 -> 0.062+`), unseen-artist R6 CF-Nb AUC beats frozen `CLAP2-L` (`> 0.743`), and Worst-100 AUC drops `< 0.002`.
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

#### A03. Popularity & Catalog-Multiplicity Debiasing (`IPS P_eb`, `cond <= 10`, `G_pop`, `scale_preserve=True`, Ban `art_log_depth`)
- **Red-Team Attack:** Removing disguised popularity shortcuts (`scale_preserve=False`, raw `P_eb` `cond=98.5`, `art_log_depth`) WILL reduce raw popularity-weighted `bench_p6` NDCG@20 on mainstream `pop`/`metal` users (`-0.0282` in `#551`'s counterfactual) if not paired with genuine inductive quality lifts.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Raw unweighted NDCG rewards popularity bias; true discovery quality is measured by `IPS Cold`, `Long-Tail NDCG`, `Coverage@20`, `Gini@20`, `electronic`, `Q1 obscure`, and `bench_underground_1k`.
- **Steelman & 10-Min CPU Falsification Test:** (1) Compute `Sigma_taste` on IPS/genre-cluster-balanced external users (`e-means` weights) and power-damp eigenvalues to `cond <= 10`; (2) replace uniform background Gram `G_all` with exposure-weighted **`G_pop`** (already verified `+7.8%` Long-Tail & higher IPS in `#551`!); (3) enforce exact variance-preserving LOO (`scale_preserve=True` with `sqrt(1 + beta^2 + 2*beta*rho_ta)`); (4) remove `art_log_depth` and raw `art_topk_freq` from Stage-2 discovery features.
  - *Micro-Test (10 min CPU on `bench_p6` + `ug1k`):* **GO:** `IPS Cold` increases (`>= +0.003`), `Long-Tail NDCG` jumps `>= +10%`, `Coverage@20` increases `>= +4 pts`, `electronic` & `ug1k` `jazz_ambient_exp` improve, and `bench_underground_1k` improves.
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

#### A04. Stage-2 Anti-Modality-Collapse + `GloP` Global-Preference Distillation + Cap-Feasible LambdaRank (`FM-3`, `R3`)
- **Red-Team Attack:** `GloP` (`arXiv:2612.02056`, Dec 2026) trains a fast pointwise reranker (`MLP500`, 6K params, `<2 ms` CPU) using global listwise preference supervision, which cannot explicitly see cross-candidate same-artist competition *at test time*. Meanwhile `SetRankV2` currently overfits R6 at Epoch 1 (`corr(total, delta) = -0.6738`) and subtracts pure audio (`-0.6372`).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Both failures were caused by concrete training pipeline bugs (`FM-3` + `RET-03/05`), not fundamental limits of Stage-2 reranking.
- **Steelman & 20-Min CPU Falsification Test:** (1) Generate Stage-2 training pools using the **exact** serving Stage-1 scorer (with 2-sided CSLS/DBSN + `mu_m`); (2) replace memorized `cf_s` during Stage-2 training with **5-fold artist-held-out OOF `cf_s` + 35% CF-modality dropout** (`VLM2Rec` / `MAMEX` cold-aware gating); (3) drop unnormalized global BCE (`RET-10`) and replace unconstrained LambdaRank with **cap-feasible `cap=2` LambdaRank** (zero Top-20 gradient on 3rd+ tracks of an artist!); (4) fix `valid_mask` + add sparse same-artist group-pooled residual to `InvariRank`/`SetRankV2` teacher, then distill into `MLP500` via **`GloP`** (paired with `MAP-DPP` at test time for artist/diversity interaction!).
  - *Micro-Test (20 min CPU):* **GO:** `corr(Stage2_delta, pure_audio) > 0`, 5-fold 0-play-artist Sticky NDCG stops collapsing (`>= +0.015` over current `0.0365`), Strict R6 beats `p6f` (`> 0.2850`), and `GloP-MLP500` retains `>= 98%` of `InvariRank` teacher Peak/Sticky/IPS at `15x` lower CPU latency.
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

#### A05. Closed-Form Calibration, `EB-Ridge LinTS`, Sherman-Morrison Online Updates, Wired Fatigue, MAP-DPP + `Spherical Steering` + Conformal `K_u`
- **Red-Team Attack:** (a) Cholesky predictive variance `x^T A_u^{-1} x` costs `O(N * D^2)` if implemented naively (`10k * 512^2` is slow!); (b) Conformal adaptive `K_u` (`2610.12937`) can leak if calibrated on test users; (c) MAP-DPP can trade away Top-1 `MRR` if diversity weight is too aggressive.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** `L_u^{-1} X^T` is one batched triangular solve `O(N * D^2 / 2)` -> `<3 ms` on CPU for `N=10k, D=256` (or `<0.2 ms` on Top-1000 candidates!).
- **Steelman & 15-Min CPU Falsification Test:** (1) Compute `t_u(x) = w_hat^T x / sqrt(sigma_0^2 + ||L_u^{-1} x||^2)` + 4-param logistic calibration $P(\text{hit} \mid t, \log L, H_u)$ on 600 internal val users; (2) wire exact **`EB-Ridge LinTS`** (`w ~ N(w_hat, nu^2 A_u^{-1})`) + **rank-1 Sherman-Morrison skip/like updates** + **`n_shown`/`last_shown` exponential fatigue** into `bandit.py`/`recommend.py`; (3) apply **Sequential Conformal Calibration** (`2610.12937`) on 600 val users to route `K_u in [150, 1200]` at fixed mean `K=500`; (4) replace greedy `cap=2` with **`O(K^2 D)` greedy MAP-DPP + soft artist decay + `cos > 0.92` remaster blocking**; (5) test 5-line geodesic **`Spherical Steering` (`2602.08169`)** for skip repulsion vs additive subtraction.
  - *Micro-Test (15 min CPU):* **GO:** Cross-user ECE drops `> 50%` (eliminating `7.6x` calibration inversion), Conformal `K_u` lifts `Q1`/`electronic`/`Q4` Stage-1 Recall at equal average CPU time, MAP-DPP adds `>= +2.0 ua@20` at `<= 0.004` NDCG cost, and `Spherical Steering` improves `library.db` skip AUC.
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

#### A06. Stage-1 Teacher Squeezing: `C-RADIOv4` Loss + `DINOv3` Gram Anchoring + `Dispersive Loss` + `CWD` + `2608.14819` Layer Selection
- **Red-Team Attack:** (a) Shift-equivariant overlap (`C-RADIOv4`, `2601.17237`) is easy to misalign across `25 Hz` (`OMAR-RQ`/`MERT-v2`) vs `16 Hz` (`encoder_v1`), and reduces effective frames/batch by ~15%; (b) `Dispersive Loss` (`2506.09027`) with large `lambda` can degrade tight same-artist clustering; (c) `DINOv3` Gram anchoring (`2508.10104`) is rotation-invariant, so it must NOT replace `mulan_emb` text-space alignment (which requires fixed basis orientation for `--vibe`!).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Every detail is a clean 5-10 line implementation invariant.
- **Steelman & 20-Min Ablation Test:** (1) Center + whiten all Stage-1 targets (`P7-01`) AND add `C-RADIOv4` running angular-dispersion loss scaling + stochastic clip-duration crops (`{10s, 15s}` matching `ug1k` & `bench_p6`!) + `SongFormer` source/span conditioning (`FM-5`); (2) run `arXiv:2608.14819` pitch-transposition equivariance probe (`+/- 2, 4` semitones) on 500 `bench_p6` tracks to replace arbitrary `0-7/8-15/16-23` teacher groups; (3) apply `DINOv3` `(30x30)` intra-track Gram anchoring strictly to `stream_compact` during Stage-2 CF fine-tuning (while keeping coordinate cosine anchor on `mulan_emb` for `--vibe`!); (4) add `Dispersive Loss` (`lambda=0.02`) + 1-line `Cautious Weight Decay` (`2510.12402`) in `AdamW`.
  - *Micro-Test (20 min GPU on 8k `bench_p6` pack):* **GO:** Higher held-out validation cosine across all 5 heads (`>= +0.01` on minority contrastive heads `CLAP2`/`MuLan` vs raw loss), `>= 98%` `stream_compact` Pure-Audio retention after Stage-2 CF training, and zero serving FLOPs added.
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

#### A07. `MERT-v2-30s` / `MERT-v2-FullSong` (632M) + Unmuted `CLAP2-L` (`PE` Mid-Layers + `NaFlex` `K=6`) + `EP`/`ALF`
- **Red-Team Attack:** (a) `MERT-v2-FullSong` (`m-a-p/MERT-v2-FullSong`, `CC BY-NC 4.0`) was adapted for 30-360s full songs; on our `10s-15s` chunks, `MERT-v2-30s` may strictly beat `MERT-v2-FullSong`! (b) Extracting 632M takes ~2x more Colab GPU time than 330M; (c) Caching raw 24-layer x 375-frame tensors to disk (`>5 TB` at 100k tracks) is impossible; (d) `CLAP2-L` `PE` intermediate layers (`2504.13181`) are unaligned with the text tower (cannot replace final layer for `--vibe`).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** All four constraints are trivial to design around.
- **Steelman & 20-Min Colab Probe:** Before launching `#530` full extraction, run a 20-min A100 probe on `bench_p6` (full 15s chunks, single-pass RMS norm, soft-clip, fixing `AUD-02`/`AUD-03`): (1) compare `MERT-v2-30s` vs `MERT-v2-FullSong` vs fixed `MERT-v1-330M` (all 24 layer means); (2) probe `CLAP2-L` `NaFlex` intermediate layers `16, 18, 20, 22, 24` AND `K=6` time-pooled + 4-band frequency-pooled patch tokens; (3) apply **`EP` (`2506.10178`) / `ALF` (`2601.09322`)** on-the-fly during extraction to compress `24L x 375f` down to compact `(K=6, D)` tokens (zero disk bloat!).
  - *Micro-Test (20 min Colab A100 + 5 min local CPU eval):* **GO:** Promote `MERT-v2-{30s|FullSong}` if it beats fixed `MERT-v1-330M` by `>= +0.005` Pure-Audio NDCG@20 or `>= +0.010` `electronic`/`jazz` AUC; promote `CLAP2-L` mid-layer / `NaFlex` `K=6` if it beats final pooled `CLAP2-L` by `>= +0.004` Cold/Pure-Audio NDCG@20 (keeping final layer for `--vibe`).
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

#### A08. Retained Whitened Norm Atypicality `log(||z_white||)` (`S3`) + `LHF` Per-User Router (`R4`) + `DBSN` Hubness Removal (`FM-5`)
- **Red-Team Attack:** (a) Silent/clipped tracks (`DATA-03`) can produce false `||z_white||` spikes; (b) `DBSN` (`2508.02538`) 5-step Sinkhorn requires a query/target similarity matrix, so online single-track serving needs a fixed reference bank (`~2,000` catalog anchors) to stay `O(1)`; (c) `LHF` (`2606.29947`) router can overfit if given too many user features on 600 val users.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** All three run in `<1 ms` CPU with minimal parameters.
- **Steelman & 10-Min CPU Falsification Test:** (1) Compute `log(||z_white_clap2||)` and `log(||z_white_mulan||)` via Ledoit-Wolf shrinkage ZCA (`eps_ratio=0.01`, winsorized at `p99` and gated by `mix_db > -50 dB`); (2) replace 1-sided CSLS on `stems_w` (`k10_skew = 13.08`) and `omar_w` (`9.9%` antihubs) with **5-step anchor-bank `DBSN`**; (3) fit a tiny `<500`-param **`LHF` gating MLP** on `[log(L), genre_entropy, audio_dispersion, mean_atypicality]` routing `EB-Ridge`, `DBSN`, `Pure Audio`, and `Local Top-3`.
  - *Micro-Test (10 min CPU):* **GO:** `DBSN` cuts `stems_w` `k10_skew` `13.08 -> < 2.0` and `omar_w` antihubs `9.9% -> < 2.0%`; `log(||z_white||)` correlates `|rho| >= 0.25` with undergroundness; combined `S3 + DBSN + LHF` lifts macro-NDCG@20 `>= +0.005` and `Q1`/obscure Recall@200 `>= +0.010`.
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

---

### Group B: High-Upside Cheap Falsification Sprint (`TIER-2`)

Every item below carries genuine technical skepticism (unproven in audio/recsys, scale mismatch, or adjacent-domain fragility), **yet cannot be proven impossible and costs only 10-30 minutes to test decisively**.

#### A09. `Taste2LoRA` History-to-LoRA Hypernetwork (`M1`)
- **Red-Team Attack:** (a) **Distractor interference (`arXiv:2611.30825`, Nov 2026):** Compressing a noisy, multi-genre `Q4` listening history (300 tracks across 6 scenes) into one single low-rank LoRA matrix `(A_u, B_u)` smears conflicting decision boundaries; (b) **Scale & Overfitting:** `Doc-to-LoRA` (`2602.15902`) and Google's on-device hypernet (`2609.24979`) adapt multi-billion-param LLMs with massive pretraining data, whereas a 4M-param hypernetwork trained on 10k-40k ListenBrainz users over 10k tracks will effortlessly memorize warm catalog coordinates and collapse on Strict R6 / 5-fold 0-play artists!
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Memorization and distractor smearing stem from naive hypernet size and raw coordinate inputs, NOT an impossibility of low-rank per-user non-linear adaptation.
- **Steelman Implementation for `eigenrhythm`:** Build a **tiny `~150K`-param Multi-Slot `Taste2LoRA`** (2 Perceiver latent slots for primary + secondary taste clusters, eliminating single-slot distractor interference!). Feed ONLY **coordinate-invariant** per-history statistics (per-stream cosines to user centroid, `dynamics_16`, `stem_active`, `log(||z_white||)`, `skip_flag`, `actr`) -> emit a **rank-4 zero-init residual adapter `Delta_W_u`** (`~4K` personalized floats, L2-shrunk toward global `GloP-MLP500`!). Train on 5-fold OOF `cf_s` + 35% CF dropout + random orthogonal basis rotation on audio inputs so warm-track memorization is structurally impossible.
- **15-Min CPU Falsification Micro-Test:** Train on 10k disjoint `ext_lb_train_40k` users, evaluate on 600 internal val users + 5-fold 0-play-artist + `library.db` 5-fold skip veto (`n=556`).
  - **GO Threshold:** `>= +0.008` macro-equalized Flagship NDCG@20 over Wave-0 `GloP-MLP500` **AND** `>= 0.000` (zero regression) on 5-fold 0-play-artist Sticky **AND** `>= +0.025` `veto/skip-vs-play` AUC (`<8 ms/user` CPU).
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A10. `Mini-TastePFN` In-Context Bayesian Ranker (`M2`) & `Mini-WHALE` (`R4`)
- **Red-Team Attack:** (a) `TabPFN-3` (`2605.13986`) required massive synthetic causal pretraining on H100 clusters; hand-crafting realistic synthetic music-taste causal priors is notoriously brittle (bad priors bias real users); (b) naive `O((L+M)^2)` self-attention over `L=200 + M=500` (`700^2`) takes `40-80 ms` on CPU (20-40x slower than `MLP500`); (c) feeding raw track embeddings into an in-context transformer risks memorizing warm `bench_p6` coordinates, failing Strict R6.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Factorized cross-attention over coordinate-free pairwise interactions fixes both latency and R6 leakage.
- **Steelman Implementation for `eigenrhythm`:** Build a **`~300K`-param Coordinate-Free Factorized `Mini-TastePFN`** (and test `Mini-WHALE`'s `Wukong + HSTU` SiLU pointwise aggregation as a direct variant in the same harness!): `M=500` candidate tokens cross-attend ONLY to `L <= 64` ACT-R-top history plays + skips (`O(M*L)` = `<12 ms` CPU!), where attention keys/values carry **pure pairwise candidate-to-history multi-stream similarities** (`mix, drums, bass, other, vocals, mulan, clap2, cf_oof, dyn_delta, skip_flag, actr`): zero absolute catalog coordinates! Pretrain on 30k real `ext_lb_train_40k` users + 100k synthetic light users (`L=15..40`, drawn from empirical multi-cluster audio GMMs + explicit vocal-veto rules) with multi-task heads `[P(play), P(sticky), P(skip)]`.
- **25-Min CPU Falsification Micro-Test:** Evaluate on 600 internal val users (highlighting `light_25_40` and `Q4` eclectic) + 5-fold 0-play-artist + Strict R6.
  - **GO Threshold:** `>= +0.010` Cold NDCG@20 on `light_25_40` **OR** `>= +0.012` overall macro-equalized NDCG@20 over `GloP-MLP500`, with zero 5-fold/R6 regression and `<15 ms/user` CPU.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A11. `STRM` 2-Layer Recursive Stage-2 Set Reranker (`P1.2`)
- **Red-Team Attack:** `STRM` (`arXiv:2611.23677`, Nov 2026) beat `TRM` on deterministic combinatorial reasoning (ARC-AGI, Sudoku-Extreme), where iterative constraint propagation has exact ground truth. In Stage-2 ranking with `24-35%` irreducible label noise, iterative recurrence can amplify feedback errors (remember `SetRankV2`'s transformer delta fought its linear skip at `corr = -0.6738`!).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** The exact reason `STRM` is exciting here is its **tiny parameter count (`~65K-120K`) + EMA-damped single state**, which acts as a strong structural regularizer against `SetRankV2`'s overfitting!
- **Steelman Implementation for `eigenrhythm`:** Build a **1-Block `STRM` Recursive Set Reranker (`d=64`, ~70K params, `K_steps=4`)** over Top-500 candidates combining (a) sparse same-artist mean/max pooling (restoring artist competition at `O(K)` cost!) and (b) global top-20 summary context, updated via `STRM`'s jittered EMA rule `h_{t+1} = (1 - alpha_t) h_t + alpha_t f_theta(h_t, x)` with slow readout detachment and truncated BPTT (last 2 steps), trained on Wave-0 clean Stage-2 data with cap-feasible LambdaRank.
- **20-Min CPU Falsification Micro-Test:** Head-to-head vs `GloP-MLP500` and fixed `SetRankV2` on 600 internal val users + 5-fold 0-play-artist + Strict R6.
  - **GO Threshold:** Beats `GloP-MLP500` by `>= +0.005` macro-equalized Flagship (`cap=2`) NDCG@20 **AND** beats on 5-fold 0-play-artist Sticky **AND** runs `<10 ms/user` on CPU.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A12. Middle-Block Looped Conformer (`arXiv:2610.40325`) + Fixed-First Adaptive Depth (`P1.1`, `P1.3`)
- **Red-Team Attack:** (a) **Citation fix:** `FRONTIER_RESEARCH_2026.md` cited `2610.13809` (GPU sensor timing); the real Meta FAIR/MIT paper is **`arXiv:2610.40325`**. (b) **Wall-clock latency trap:** Weight-sharing `2 + 4x3 + 2 = 16` effective layers shrinks ONNX *disk size* (`120 MB -> 68 MB`), NOT compute FLOPs: it makes CPU indexing **~33% slower** than 12 unshared layers! (c) **`2610.02383` KV-cache sharing does NOT transfer:** `LPT` saves *autoregressive decoding* KV-cache memory, whereas `encoder_v1` is a bidirectional single-pass audio encoder with no decoding KV-cache! (d) Dynamic per-token halting breaks fixed-shape TPU (`V6E1`) batching.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Earlier 2025 `LAST` looping failed on full-stack sharing without loop specialization; `2610.40325` (middle-block placement + loop-specific LoRA adapters) + `2609.29768` (audio flow-matching recurrence) + `2610.14252` (fixed-first adaptive-depth finishing stage) genuinely resolve those 2025 failure modes.
- **Steelman Implementation for `eigenrhythm`:** Test **Middle-Block Looped `nano`** (`2 unshared entry + 3-layer shared core looped 3x with tiny rank-8 loop-step LoRA adapters + 2 unshared exit = 13 effective layers, ~14M params`) vs static 10-layer `nano` (`18M` params) on Wave-0 fixed pre-whitened Stage-1 targets. If fixed-loop wins, run a 10% **track-level** (never intra-batch token-level!) `Adaptive-Depth Finishing Stage` (`2610.14252`) so easy tracks exit at loop 1-2 (`<1x` latency!) while dense `electronic`/metal tracks run loop 3-4.
- **25-Min GPU Falsification Micro-Test (Colab A100/H100):** Train `nano-static-10L` vs `nano-loop-2+3x3+2` for 2,000 steps on the exact same 8,198-track Wave-0 `bench_p6` local pack.
  - **GO Threshold:** Looped `nano` beats static `nano` by `>= +0.005` mean held-out validation cosine across `OMAR`/`MERT`/`CLAP2` **OR** `>= +0.004` `electronic` Pure-Audio NDCG@20 at equal-or-smaller param count (and adaptive track-level exit keeps mean CPU latency `<= 1.05x` static).
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A13. `Acoustic-Engram` (`M3`, `2601.07372`) vs `UltraMemV2` Continuous Tucker Memory (`P2.1`) + `ResMem` Parametric Residual (`P2.2`, `2611.00450`)
- **Red-Team Attack:** (a) **Discrete hash jitter (Engram):** DeepSeek's `Engram` hashes discrete LLM token N-grams (`100%` invariant to noise). Continuous audio quantized via SimHash/FSQ suffers boundary flips under `-6 dB` gain, MP3/Opus transcoding, or 50ms crop shifts: sending identical songs to random unrelated memory buckets! (b) **Compute mismatch:** `Engram`'s headline benefit is replacing dense FFN FLOPs in 27B LLMs; our `nano` (`175x` RTF) and `base` (`126x` RTF) are ALREADY fast on CPU! (c) **Overfitting / `FM-1` Memorization Risk (`UltraMemV2` / `ResMem`):** Packing `50M-150M` memory parameters (`65k-262k` slots) onto a `10k-track` (`3,956`-artist) training set has `>10,000` parameters per training artist! Without extreme regularization, a massive lookup table will memorize every training track to `0.000` training loss and completely fail on 0-play artists!
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Discrete hashing is shaky for continuous audio, and 150M slots is absurd for 10k tracks: **HOWEVER**, a **right-sized (`256-2,048` slots, NOT `262,144`!)** `UltraMemV2` continuous Tucker memory OR multi-head SimFSQ `Engram` table trained strictly as a **`ResMem` (`2611.00450`) entropy-gated residual predictor** (`r_i = z_DEQL_RDLAE - z_linear_audio`) could capture genuine non-linear micro-scene bridges (`2008 J-core`, `UK garage`, `atmospheric black metal`) that a smooth 256-d linear/MLP projector washes out!
- **Steelman Implementation for `eigenrhythm`:** Right-size slot count to catalog scale (`N_slots = 512..2,048`, `<4 MB` int8, matching ~0.2-0.5 slots per training artist so memorization is mathematically bounded!), test TWO variants side-by-side on cached `bench_p6` audio embeddings: (1) **Multi-Head SimFSQ `Engram`** (`H=4` orthogonal random projections with audio-augmentation jitter) vs (2) **Continuous Tucker `UltraMemV2` Top-8 Soft Lookup** with load-balancing + entropy confidence gate (`alpha = 0` on OOD queries!), both predicting the collaborative residual `r_i = z_warm_RDLAE - z_base_audio_proj` under strict **5-fold artist-held-out CV**.
- **15-Min CPU Falsification Micro-Test:** Train both `Engram-ResMem` and `UltraMemV2-ResMem` on 5-fold artist-held-out `bench_p6` splits; measure **held-out 0-play-artist** Cold NDCG@20, Strict R6 (unseen-artist), and Worst-100 ROC-AUC vs Wave-0 inductive linear/low-rank CF projector.
  - **GO Threshold:** Beats Wave-0 inductive CF projector by `>= +0.008` on strict 5-fold 0-play-artist NDCG@20 **OR** `>= +0.012` on Worst-100 ROC-AUC with `< 1 ms` CPU lookup. (Whichever beats the other between `Engram` and `UltraMemV2` wins!)
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A14. 1-Step `MeanFlow` / `DiffCold` / `SourceFlow` / `JiT` Multi-Hypothesis Cold-Start Transport (`M4`, `P4.3`)
- **Red-Team Attack:** (a) **Information-theoretic limit:** On zero-MI acoustic disconnects (`Deftones -> Rebecca Black`), no audio-conditioned generative model can identify the exact disconnected scene; sampling from the conditional prior risks hallucinating high-density mainstream pop attractors, hurting `Q1` obscure precision! (b) **Index overhead:** Emitting `M=4` hypotheses per track multiplies `cf_emb` index size and Stage-1 dot-product cost by `4x`; (c) **Citation fix:** `SourceFlow` is `arXiv:2611.04455` (not `2611.04576`).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK** for *ambiguous* multi-scene tracks (where `P(z_cf | audio)` is genuinely bimodal/trimodal, e.g., crossover synth-pop/indie/electronic, and deterministic regression outputs the dead-zone mean!). Only extreme zero-MI disconnects are a hard wall (`A26`).
- **Steelman Implementation for `eigenrhythm`:** Train a compact `~500K`-param **1-Step `MeanFlow` (`FdAudio`, `2607.10421`) with `JiT` clean `x`-prediction (`2511.13720`) + Fréchet-Distance covariance anchor + IPS popularity-debiased target coupling** on 5-fold artist-held-out `bench_p6` splits. For each unseen track, sample `M=4` fixed deterministic orthogonal latent seeds -> emit 4 plausible CF-scene vectors `{z_cf^(1..4)}` in `0.05 ms` CPU -> score via `tau * LogSumExp_m(w_u^T z_cf^(m) / tau)`!
- **20-Min CPU Falsification Micro-Test:** Evaluate on `bench_p6` 5-fold 0-play-artist + Strict R6 (unseen-artist split) + Worst-100 ROC-AUC + `Q1` obscure NDCG@20 vs deterministic Wave-0 inductive projector.
  - **GO Threshold:** `>= +0.015` Worst-100 ROC-AUC **OR** `>= +0.008` unseen-artist R6 NDCG@20 with `>= -0.002` delta on `Q1` obscure (no pop hallucination!).
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A15. `Mamba-3` Complex-MIMO SSM (`L2`, `2603.15569`) + `Block AttnRes` (`L1`, `2603.15031`) + `DIFF V2` (`L3`)
- **Red-Team Attack:** (a) **`Mamba-3` CPU/ONNX latency wall:** Complex-valued recurrent scans have no fused ONNX Runtime CPU op; naive `Loop`/`Scan` lowering over `T=240` frames can run `3x-10x` slower than `ConvModule` (`k=15` depthwise Conv1d), and at `T=240` (`15s @ 16 Hz`), global self-attention ALREADY connects every frame in 1 hop! (b) **`Block AttnRes` depth mismatch:** PreNorm residual dilution is huge at 64-96 layers (Kimi LLMs), modest at 10-12 layers (`encoder_v1`); (c) **`DIFF V2` param overhead:** Extra `Q_2/K_2` projections add compute on tiny `nano` (`d=320`).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Music's rhythmic/harmonic periodicity makes complex oscillators (`Mamba-3`) uniquely well-motivated if lowered via chunk-parallel matmuls (zero sequential ONNX `Loop`), and `Block AttnRes` is only ~3 KB of pure ONNX ops!
- **Steelman & 25-Min Falsification Micro-Test:**
  - *Gate 1 (5 min CPU ONNX micro-benchmark, zero training):* Export a single chunk-parallel real-2x2-rotation `Mamba-3` block (`T=240, d=320`) to ONNX opset-18 INT8 and benchmark on `flowz13` (`threads=8`) vs `ConvModule`. **Hard hardware gate:** if `Mamba-3` ONNX latency `> 1.25x` `ConvModule`, STOP immediately!
  - *Gate 2 (20 min Colab GPU):* Independently ablate `Block AttnRes` (4 blocks of 3L), `DIFF V2`, and (if Gate 1 passed) `Mamba-3` on `nano` for 2,000 steps on the Wave-0 `bench_p6` pack. **GO:** `>= +0.004` held-out validation cosine on `stem_omar`/`mix_omar` (or `>= +0.008` `electronic` Pure-Audio NDCG) at `<= 1.05x` ONNX CPU latency.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A16. `TurboQuant` 3-Bit Vector Storage + `LEMUR` Single-Vector Multi-Stream MaxSim (`M5a`)
- **Red-Team Attack:** (a) `TurboQuant` (`2504.19874`) needs a small AVX2/AVX-512 C/Rust kernel for fast 3-bit unpacking + QJL popcount (naive Python bit-unpacking negates speed gains); (b) `LEMUR` (`2601.21853`) is a *supervised* neural reduction of multi-vector MaxSim (`30` vectors/track -> 1 vector) and can drop recall on out-of-distribution zero-shot stem queries (`--drums-like` + `--no-vocals`).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Purely empirical accuracy-vs-compression tradeoff.
- **Steelman & 10-Min CPU Falsification Micro-Test:** (1) Implement `TurboQuant` 3-bit (`PolarQuant` orthogonal rotation + 2-bit scalar + 1-bit QJL residual) in NumPy/PyTorch on `bench_p6` (`10,247` tracks) and measure exact Stage-1 Cold NDCG@20 and `Recall@500` drop vs FP32/INT8 (`3x` index compression!); (2) train `LEMUR` 1-hidden-layer map over `bench_p6` `5x6` stream tokens -> measure `Recall@1000` on BOTH standard user discovery AND synthetic OOD single-stem (`drums`-only, `vocals`-only) queries (always rescoring Top-1,000 with exact `TurboQuant` 30-token MaxSim!).
  - **GO Threshold:** `TurboQuant` 3-bit loses `< 0.002` NDCG@20 & `< 0.003` R@500 at `>= 2.6x` storage shrink vs INT8; `LEMUR` achieves `>= 95%` Top-1,000 MaxSim recall on BOTH discovery and OOD stem queries.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A17. Generative & Reasoning Teachers (`ACE-Step 1.5` DiT, `HeartCodec`/`HeartCLAP`, `Music Flamingo 8B` Skip Critic)
- **Red-Team Attack:** (a) `laion/clap2-large-audioxl-s1B` is already Apache 2.0 (reducing `HeartCLAP`'s licensing uniqueness), and codec encoders (`HeartCodec`) prioritize waveform reconstruction over semantic taste; (b) Generative DiT features (`ACE-Step 1.5`) may be redundant with `OMAR-RQ + MERT-v2 + CLAP2-L`; (c) Running an 8B Audio-LLM (`Music Flamingo`) over 100k tracks is wildly expensive and prone to timing/production hallucinations.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** All three can be probed cheaply on small targeted slices before committing a single hour of 100k-track extraction!
- **Steelman & 25-Min Colab A100 Falsification Micro-Test:**
  1. **`ACE-Step 1.5` Timbre Encoder + `t=0.15` Mid-DiT Block:** Extract on `bench_p6` (`electronic` + full 10k) and test **residual orthogonal lift** added on top of `CLAP2-L + MuQ-MuLan + MERT-v2`. **GO:** `>= +0.010` `electronic` Pure-Audio NDCG@20 or `>= +0.005` overall Pure-Audio NDCG@20.
  2. **`HeartCodec-oss-encoder` + `HeartCLAP` (Apache 2.0):** Extract on `bench_p6`. **GO:** Adds `>= +0.004` orthogonal lift on top of `CLAP2-L + MERT-v2` **OR** hits `>= 97%` of `MuQ-MuLan` Cold NDCG as an Apache-2.0 drop-in.
  3. **`Music Flamingo 8B` (`nvidia/music-flamingo-2601-hf`):** Run ONLY on the **`556` `library.db` in-album play-vs-skip pairs** (`~5 min` on A100!) to extract structured 16-d production/vocal/intro critique ratings (`critique_16`). **GO:** Lifts 5-fold OOF `veto/within-liked-artists` AUC by `>= +0.040` (`0.5821 -> 0.622+`). If it fails on `556` real in-album pairs, kill immediately!
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A18. `Kernel Ridge Attention (KRA)` (`2611.23896`) & `GemiRec` Catalog-Dictionary Multi-Interest (`FM-6`)
- **Red-Team Attack:** (a) On static ListenBrainz snapshots (`bench_p6` 1k cold), single global `EB-Ridge` already beat `Local kNN` and `K-Means K=3` across every eclecticism quartile (`Q1..Q4`), and `FM-6`'s naive residual max-ridge stayed flat (`0.1382` vs `0.1389`); (b) `KRA` recursive selective forgetting only helps when taste *actually drifts over time* (not static shuffled histories).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Naive K-means fails on small `L=25` histories due to clustering variance, whereas a **catalog-level Interest Dictionary (`GemiRec`)** has zero per-user clustering variance, and `KRA` targets the exact proven temporal failures (`session_next_258` `-30.3%` drop and personal `chrono/new` drift!).
- **Steelman & 15-Min CPU Falsification Micro-Test:** (1) On `session_next_258` (with `beta_loo = 0.0` decoupled!) and PU-clean personal `chrono/new` (`FM-11`), test **closed-form `KRA` recursive ridge with content-dependent Ornstein-Uhlenbeck forgetting** vs static ACT-R `EB-Ridge`; (2) on `bench_p6` `Q3/Q4` eclectic users, fit a `K=32` catalog-level spherical Interest Dictionary (`GemiRec`), activate only user clusters with `>= 4` plays AND tight intra-cluster coherence (`cos > 0.45`), and gate secondary-cluster boost strictly by residual coherence!
  - **GO Threshold:** `KRA` lifts `session_next_258` `Hit@20`/`MRR` by `>= +0.015` **OR** PU-clean personal `chrono/new` AUC by `>= +0.040`; `GemiRec` lifts `Q4` eclectic `Recall@200` by `>= +0.015` with `>= 0.000` delta on `Q1/Q2` mono-genre users.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A19. Rapid-Fire `TIER-2` Micro-Falsification Bundle (9 Targeted 10-15 Min Probes)
Rather than lazily dismissing or blindly adopting 9 smaller frontier mechanisms, each gets an exact steelman + 15-min falsification gate on Wave-0 clean data:
1. **`MSAF` Cross-Stem Chemistry (`2601.12222`) + Within-Cluster Z-Scored Aesthetics (`2607.13903`):** Lightweight cross-attention (`vocals` over `drums+bass+other`) + within-cluster z-scored `dynamics_16` scalars (`crest`, `stereo_width`). **15m CPU test on `library.db` `n=556`:** **GO** if within-artist skip AUC lifts `>= +0.025`.
2. **`Opposing Pos/Neg Skip Encoders` (`2508.14786`) + `Sonic Fatigue Gate` (`2405.11764`):** Separate positive-taste and negative-veto linear/MLP projections trained on in-album hard negatives + user-dispersion-scaled fatigue penalty on last 3 plays. **15m CPU test on `library.db` + `session_next_258`:** **GO** if skip AUC lifts `>= +0.025` or session flow improves.
3. **`CaIRec` Structural Missing-Stem Imputation (`2607.26720`):** Replace zero-filled `vocals` stream on instrumental tracks (`37.3%` of `electronic`!) with learned neutral manifold projection. **10m CPU test on `bench_p6` `electronic`:** **GO** if `electronic` Pure-Audio NDCG lifts `>= +0.004`.
4. **`Moirai 2.0` Multi-Quantile Uncertainty Head (`2511.11698`):** Add 5-quantile pinball head `[q10, q25, q50, q75, q90]` to `GloP-MLP500` to test asymmetric upside (`q90 - q50`) vs skip-downside (`q50 - q10`) scoring. **15m CPU test:** **GO** if `q50 + c*(q90-q50) - d*(q50-q10)` improves `Long-Tail`/`Sticky` NDCG by `>= +0.005` or skip veto by `>= +0.020`.
5. **`CRAM` Continuous Energy Crate Solver (`2611.17309`):** 10-step projected gradient energy relaxation over Top-500 jointly optimizing relevance + `cap=2` + `ILD` + `Genre KL`. **15m CPU test vs `MAP-DPP`:** **GO** if it strictly Pareto-dominates `MAP-DPP` (`>= +0.004` Flagship NDCG at equal `ua@20` & `ILD@20`, `<2 ms/user`).
6. **`CSRv2` Ultra-Sparse Progressive Coding (`2602.05735`):** Test `k=32/64` sparse codes (`d=1024`) vs dense MRL `[64, 128, 256]` (note red-team risk: `1024x1024` `EB-Ridge` Cholesky is `16x` slower than `256x256` unless solved in dual `L x L` form!). **15m CPU test (dual-form Ridge for `L < 500`!):** **GO** if 5-fold 0-play-artist NDCG beats dense MRL by `>= +0.008` at equal latency.
7. **`PopSteer` / `S&P Top-K` SAE Popularity Orthogonalization (`2509.10809`):** Post-hoc SAE on `cf_s` projecting out monosemantic popularity neurons *on top of* Wave-0 `IPS P_eb + G_pop`. **15m CPU test:** **GO** if it adds `>= +0.005` `IPS Cold` / `Long-Tail` NDCG beyond `IPS P_eb + G_pop` without hurting `Cold NDCG@20`.
8. **`Rabtriever` Artist-Held-Out On-Policy Hard-Negative Distillation (`2604.23336`):** Mine live `EB-Ridge` Top-200 false positives **strictly across disjoint artist folds** with Trust-Region KL clamping during CF projector / Stage-2 training. **20m CPU/GPU test:** **GO** if Stage-1 `Recall@200` lifts `>= +0.015` with zero 5-fold 0-play-artist degradation.
9. **Action-Free Next-Window Latent Prediction (`k -> k+1` `jepa_surprise`) & Axial Freq-Time Stem (`BandTok`/`SAME`):** Clean action-free substitute for killed `A24`; adds a 1-layer predictor `h_k -> sg(h_{k+1})` inside Stage-1 `encoder_v1` and exports 4-scalar surprise curve (`mean, std, max, early_shock`). **20m GPU test on 8k pack:** **GO** if `jepa_surprise` lifts `library.db` skip AUC `>= +0.020` or `electronic` Pure-Audio NDCG `>= +0.004`.

---

### Group C: Defer / Too Early (`TIER-3`)

Every item below is **NOT impossible** (Soft Risk), and has a clear steelman trigger condition for when to revisit: just poor ROI right now compared to Waves 0-2:

- **A20. Elastic In-Place `LaCT` TTT (`M7`, `2604.06169` / `2604.07350`) & `MIRAS-Yaad` Continual Memory (`L5`):** Explicitly deferred per user direction against continual learning / In-Place TTT right now. Also practically superseded in the near term by exact closed-form `EB-Ridge LinTS` + rank-1 Sherman-Morrison (`A05`) and zero-SGD `Taste2LoRA` (`A09`). *Revisit trigger:* Once Phase 8 has `>100k` timestamped users and closed-form `LinTS` + `Taste2LoRA` plateau.
- **A21. `RaBitQ-SSD` / `SymphonyQG` 10M-Track NVMe ANN (`M5b`), `FusID`/`DIGER`/`AST` 4-Byte Semantic IDs (`R2`), & `BiSpace` Persistent Scene Patching (`P2.3`):** At `10k-100k` tracks, exact brute-force `MRL-64` INT8 is `6.3 MB` (fits inside Zen 5 L3 cache and runs `<0.5 ms` exact!), and `arXiv:2603.29845` proved standalone Semantic IDs lose to dense vectors on strict item cold-start. *Revisit trigger:* Crossing `1M+` local indexed tracks (Phase 9/10).
- **A22. Secondary Optimization & Niche Pipelines (`nGPT` Native 4-Bit `2605.06067`, `Manifold Muon`/`Dion3` `2606.13276`, `Range-GRPO` `2610.00392`, `MuS3D` `2609.30912`, `Synth Inversion Flow` `2609.20677`, `Impatient Bandits` `2501.07761`, `Dynamic Arousal Forecasting` `2610.23063`, `Long-ECG` Zero-Retrain Full-Song Plug-In `2605.16975`, `FlashSinkhorn` `2602.03067`, Riemannian Geodesics `2603.28764`):**
  - *Why defer:* `nGPT 4-bit` matters only when squeezing `base` (`120 MB -> 60 MB`) into a mobile APK; `Manifold Muon`/`Dion3` matter only at `500k+` track pretraining scale; `MuS3D` + `Synth Inversion Flow` require massive custom synthetic/Colab preprocessing pipelines strictly for `electronic` before we even test `MERT-v2`, `ACE-Step 1.5`, `CLAP2 NaFlex`, `IPS P_eb`, and `CaIRec` on `electronic`; `Impatient Bandits` requires months of logged completion-% and 30-day realized sticky outcomes in `library.db` that do not exist yet; `Long-ECG` plug-in waits until full-length candidate audio exists beyond 30s previews.

---

### Group D: Proven Hard-Wall Kills (`TIER-4`)

Strictly reserved for ideas blocked by **hard math, information theory, data physics, or serving-runtime impossibility** where no clever implementation rescues the proposal as framed:

#### A23. `BITCOS` `1.485-Bit` Ternary Weight Quantization for `<120M` ONNX Audio Encoders (`M6b`, `arXiv:2609.16338`)
- **Hard-Wall Proof (Hardware + Representation Geometry):**
  1. **Runtime Impossibility:** `eigenrhythm` ships ONNX opset-18 models executed via standard `onnxruntime` CPU/mobile providers. `BITCOS` relies on a custom variable-length presence-bitmap + compacted-sign memory layout with specialized AVX-512/NEON bit-unpacking kernels that **do not exist in ONNX Runtime**.
  2. **Continuous-Regression Collapse at `<120M` Scale:** `BITCOS` exploits high ternary zero-sparsity (`>51.5%`) in multi-billion-parameter LLMs (`2B-70B`) trained on discrete next-token classification. In `encoder_v1` (`18M` `nano` / `115M` `base`), `ML_SILENT_BUG_AUDIT.md` (`V12-03`) already proved that even **8-bit per-tensor quantization** drops SwiGLU projection cosine to `0.9920`! Crushing continuous 5-stream + 512-d + MRL-64 regression weights at 18M params to `{-1, 0, +1}` destroys fine hyperspherical geometry while solving a nonexistent problem (`nano` INT8 is already `22.37 MB` at `175x` RTF!).
- **Verdict:** **`TIER-4: PROVEN HARD-WALL KILL`**.

#### A24. Action-Conditioned `Music-JEPA` (`arXiv:2607.22000`) As Cited (`A1-literal`)
- **Hard-Wall Proof (Missing-Modality / Ill-Posed Inverse Problem):**
  - Live web verification confirmed `Music-JEPA` (`2607.22000`, Wang, Fang, LeCun et al.) is a **solo-piano world model** predicting audio state transitions conditioned on explicit **MIDI pianoroll + sustain-pedal performance action streams**. Arbitrary polyphonic mixed recordings (FMA, Jamendo, ListenBrainz, 30s previews: metal, hip-hop, ambient, modular electronic) have NO ground-truth action/control signal, and recovering continuous multi-instrument synthesis/mixing control trajectories from stereo mixtures is a mathematically non-identifiable inverse problem.
  - *Anti-Lazy-Kill Safeguard:* We kill ONLY the action-conditioned transfer. Action-free next-window latent prediction (`k -> k+1` `jepa_surprise`) is cleanly separated and preserved in **`TIER-2` (`A19.9`)**!
- **Verdict:** **`TIER-4: PROVEN HARD-WALL KILL`**.

#### A25. Full-Song `4-Minute` Native Dynamic `3 Hz` Encoder (`H-Net`/`FlexiCodec`) as Primary Discovery Model (`M6a`)
- **Hard-Wall Proof (Physical Data Non-Existence + Proven Domain-Leakage Physics):**
  1. **Data Physics:** **`97.9%` (`22,188/26,330`)** of personal discovery candidates, **`100%` of `bench_p6` (`10,247`)**, and **`100%` of `bench_underground_1k` (`17,303`)** are **30-second previews** (and `ug1k` chunks are `10.0s`). A native 4-minute full-song encoder literally has no 4-minute waveforms to read on ~98% of discovery candidates!
  2. **Proven Domain-Leakage Amplification (`FM-5`):** `FAILURE_MODES_DEEP_AUDIT.md` proved that even the modest difference between `3x15s` full-track spans and `3x15s` overlapping preview spans already leaks at **`0.768-0.909` ROC-AUC**, causing `2.0%` full-length YouTube candidates to hijack **`43.3%` (`22x` over-representation)** of the personal ear-test Top-30. Scaling encoder context to 240s widens that full-vs-preview domain chasm by `8x`!
  - *Anti-Lazy-Kill Safeguard:* Duration-invariant `SongFormer` span conditioning (`A06`) is `TIER-1`, and zero-retrain long-horizon window aggregation (`2605.16975`) is preserved in `TIER-3` strictly for local full-file-to-full-file workflows.
- **Verdict:** **`TIER-4: PROVEN HARD-WALL KILL`**.

#### A26. Pure-Audio-Only Recovery of Zero-MI Cultural Disconnects (`B2` Extreme Tail) + Superseded Legacy Components (`Perceiver` 5-Member Ensemble & Flat-Whitened 2.5M Transductive CF MLP)
- **Hard-Wall Proof (Information Theory + Strict Mathematical Dominance):**
  1. **Data Processing Inequality on `B2` Extreme Tail:** In `FAILURE_MODES_DEEP_AUDIT.md` (`eval_uid=867`: `Deftones`/`Metallica`/`Tool` -> `Slayyyter`/`Rebecca Black`/`Chappell Roan`; `4.65%` of test tracks rescued ONLY by warm 40k `EASE^R`), `train_test_audio_cos ~ 0.01`. For any deterministic function $f(X_{\text{audio}})$ trained without broader cultural/collaborative supervision, $I(f(X_{\text{audio}}); Y_{\text{bridge}}) \le I(X_{\text{audio}}; Y_{\text{bridge}}) \approx 0$. No acoustic backbone swap (Looped, Mamba-3, 10B Conformer) can conjure non-acoustic sociological links from 15s of sound alone! Moving that `4.65%` requires **wider 200k-user multi-hop CF/tag/label distillation (`L^3AE`/`DEQL`/`ASPIRE`)** or **multi-hypothesis conditional priors (`M4`)**.
  2. **Dominated Legacy Components:** Legacy 5-member `Perceiver` ensemble (`5x` train/serve cost solely for `sigma`) is strictly dominated by exact closed-form `EB-Ridge LinTS` (`A_u^{-1}`, `<0.5 ms`, `A05`), and the 2.5M-param flat-whitened (`eff_rank = 99.8%`) transductive `AttentiveStatsCFProjector` (`FM-1`) is strictly dominated by low-rank inductive `DEQL`/`SEMCo` projectors (`A02`).
- **Verdict:** **`TIER-4: PROVEN HARD-WALL KILL`**.

---

## 3. Unified Post-#530 Execution Ladder ("Killing God" Roadmap)

This roadmap strictly orders work by **dependency hygiene -> guaranteed Bayes-ceiling lifts -> high-speed moonshot falsification -> full-scale synthesis**. Every wave has hard quantitative promotion gates; zero GPU is burned until Wave 0 is clean.

```mermaid
flowchart TD
  subgraph W0["Wave 0: Zero-GPU Hygiene, Bug Fixes & Honest Rulers (1-2 Days, Local CPU)"]
    W01["Fix ALL #554 Stop-Ship Bugs (P7-01..12, V12-01..04, AUD-01..04, RET-01..07, UG1K-01..07)"]
    W02["Entity & Remaster Dedup (FM-4: atomic artists, Bandcamp/SC/seed blocks, cos>0.96/0.92 gates)"]
    W03["Honest Rulers (FM-11: macro-bucket NDCG, cap-feasible IDCG, unseen-art R6, PU-clean chrono/new)"]
    W01 --> W02 --> W03
  end

  subgraph W1["Wave 1: High-Conviction Core ML & Teacher Squeezing (2-3 Days, CPU + 1 Short Colab Probe)"]
    W11["Inductive CF Overhaul (A02: DEQL, signed B_ij<0, L3AE, low-rank + 5-fold OOF early stop)"]
    W12["Popularity Debiasing + DBSN + S3 Atypicality + LHF Router (A03, A08: IPS P_eb, G_pop, scale_preserve=True)"]
    W13["Stage-2 Anti-Collapse + GloP-MLP500 + Cap-Feasible LambdaRank + LinTS/Calibration/MAP-DPP/Conformal Ku (A04, A05)"]
    W14["20-Min Colab Teacher Probe: MERT-v2-30s/FullSong + CLAP2-L PE Mid-Layers/NaFlex + EP/ALF + 2608.14819 Layers (A07)"]
    W15["encoder_v1.3 Loss Upgrade: C-RADIOv4 + DINOv3 Gram Anchor + Dispersive + CWD + SongFormer Span (A06)"]
  end

  subgraph W2["Wave 2: 10-30 Min Moonshot Falsification Sprint (1-2 Days, Crisp Go/No-Go Gates)"]
    W21["Stage-2 Bake-Off (CPU): Taste2LoRA (A09) vs Mini-TastePFN/WHALE (A10) vs STRM (A11) vs Moirai-Q/CRAM (A19)"]
    W22["CF-Bridge & Memory Bake-Off (CPU): Engram vs UltraMemV2-ResMem (A13) vs 1-Step MeanFlow/DiffCold (A14) vs CSRv2/PopSteer"]
    W23["Temporal, Skip & Index Micro-Tests (CPU): KRA/GemiRec (A18) + MSAF/Opposing/CaIRec (A19) + TurboQuant/LEMUR (A16)"]
    W24["Encoder Micro-Ablations (Colab 2k-step nano): Middle-Block Looped (A12) + AttnRes/DIFF-V2/Mamba-3 (A15) + ACE-Step/Heart/Flamingo (A17)"]
  end

  subgraph W3["Wave 3: Full-Scale Synthesis & Re-Distillation Toward the Bayes Boundary"]
    W31["Scale CF Graph to 200k+ LB Users (DEQL + ASPIRE Multi-Hop + L3AE + Signed Hard Negatives)"]
    W32["Re-Extract Winning Teachers (Full 15s, Single RMS, Unmuted Tokens, Winning Wave-1/2 Probes Only)"]
    W33["Train Final encoder_v2 (nano + base) with ONLY Verified Wave-1/2 Winners + Per-Channel QInt8 ONNX"]
    W34["Full Multi-Ruler Audit (Clean bench_p6 1k + Strict 5-Fold + Clean ug1k + Personal Ear-Test)"]
  end

  W0 --> W1 --> W2 --> W3
```

### Detailed Wave-by-Wave Execution Plan

#### Wave 0: Zero-GPU Bug, Leakage & Data-Hygiene Fixes (1-2 Days, 100% Local CPU)
1. **Patch all `#554` stop-ship bugs before any GPU run or `#530` evaluation:**
   - Pre-center & whiten every Stage-1 teacher target (`P7-01`, `P7-11`, verifying `rand_cos ~ 0.0`).
   - Fix `Stage2SigLIPTasteLoss` (`P7-02`, `P7-12`, `FM-10`): binary `y = eye(B)`, multiplicative `pair_weights`, same-anchor/target collision masking, normalized SigLIP 2 (`sum / B`), and per-prefix `(scale_d, bias_d)` for MRL `[64, 128, 256]`.
   - Fix mono-vs-stereo shift in BOTH `StereoMultiResFrontend` (`P7-03`) AND `FreqTimeConv2dStem` (`V12-02`) via 4 independent branch norms + `p=0.5` mono-fold aug; add `fp32` upcast in `RMSNorm` & `AttentiveStatsPool` (`V12-01`); switch ONNX dynamic quant to `per_channel=True, QInt8` (`V12-03`); separate per-head norms/pools & stem-ID embedding (`V12-04`).
   - Fix `train_colab.py` & `datasets.py` (`P7-04..07`, `P7-09`), `phase7_eval.py` (`P7-08`, `UG1K-04`), `dynamics[:, 8]` across all 7 files (`AUD-01`), symmetric RDLAE edge canonicalization (`RET-01`), `B^2` SigLIP & collision masking (`RET-02`), 2-sided CSLS & diagonal masking (`RET-04`, `RET-07`), `SetRankV2` `valid_mask` & train/serve parity (`RET-03`, `RET-05`, `RET-06`), `torch.cholesky_solve` (`FM-11`), and all `#537` `ug1k` eval bugs (`UG1K-01..07`).
2. **Eliminate entity/remaster leakage (`FM-4`, `DATA-01`, `DATA-02`):**
   - Atomic multi-artist splitting (fixing `textnorm.py` `\bwith\b` & `YYYY Remaster` regexes), Bandcamp subdomain / SoundCloud channel / `source_seed` blocking in `HeardIndex`, `XFD`/`GTAVI`/`Obejrzano:` filters, and acoustic duplicate gates (`cos > 0.96` vs library, `cos > 0.92` within-slate).
   - Mask the `422` `bench_p6`/`ug1k` overlapping artists during `ug1k` zero-shot reporting.
3. **Lock the Honest Benchmark Baseline (`FM-11`):** Re-score current models on the cleaned splits reporting **macro-bucket-equalized NDCG@20**, **cap-feasible `IDCG@20`**, **split `R6_unseen_artist` vs `R6_seen_artist`**, **mandatory 5-fold 0-play-artist**, **`ug1k`**, and **PU-clean personal `chrono/new`**. This becomes the immutable ruler for Waves 1-3.

#### Wave 1: High-Conviction Teacher-Squeezing & Core ML Upgrades (2-3 Days, Local CPU + One 20-Min Colab Probe)
1. **Stage-1 Retrieval & Inductive CF (`A02`, `A03`, `A08`: Local CPU):**
   - Rebuild external CF graph with `DEQL` ($b > 0$) + mild `L^3AE` + explicit `B_ij < -tau` hard negatives; train low-rank (`rank=64`) inductive projector with $\alpha$-entmax (`SEMCo`) early-stopped on 5-fold 0-play-artist validation.
   - Deploy `IPS/cluster-balanced P_eb` (`cond <= 10`) + `G_pop` + `scale_preserve=True` LOO + 5-step anchor-bank `DBSN` on `stems_w`/`omar_w` + retained `log(||z_white||)` atypicality (`S3`) + `<500`-param `LHF` per-user router.
2. **Stage-2 Reranking, Calibration & Online Bandit (`A04`, `A05`: Local CPU):**
   - Retrain Stage-2 on exact serving Stage-1 pools using 5-fold OOF `cf_s` + 35% CF dropout + cap-feasible `cap=2` LambdaRank (banning `art_log_depth`) + `GloP` distillation into fast `MLP500` (`<2 ms` CPU).
   - Ship closed-form `EB-Ridge` posterior t-statistic calibration, `EB-Ridge LinTS` + rank-1 Sherman-Morrison skip/like updates + wired `n_shown`/`last_shown` fatigue, Sequential Conformal `K_u`, greedy `MAP-DPP` + soft artist decay, and geodesic `Spherical Steering`.
3. **Single 20-Min Colab A100 Teacher Probe (`A07`, `A06`):**
   - Fix `AUD-02`/`AUD-03`/`AUD-04` (single-pass RMS norm, full 15s chunks, smooth soft-clip, re-normalized `MuLan`, `MuQ-large` mid-layers).
   - Probe `m-a-p/MERT-v2-30s` vs `MERT-v2-FullSong` vs fixed `MERT-v1-330M`, `CLAP2-L` `PE` intermediate layers `16..22` + `NaFlex` `K=6` tokens, and `2608.14819` pitch-equivariance layer routing on `bench_p6`. Lock the winning teacher ensemble and `C-RADIOv4 + DINOv3 Gram + Dispersive + CWD + SongFormer` loss stack for `encoder_v1.3`.

#### Wave 2: Fast 10-30 Min Moonshot Falsification Sprint (1-2 Days, Strict Go/No-Go Thresholds)
Run four tight parallelizable bake-offs on top of the clean Wave-1 baseline; **keep ONLY winners that clear their quantitative Go threshold without regressing 5-fold 0-play-artist, `ug1k`, or CPU latency**:
1. **Stage-2 Architecture Bake-Off (CPU, ~90 min total):** `Taste2LoRA` (`A09`) vs `Mini-TastePFN` / `Mini-WHALE` (`A10`) vs `STRM` recursive ranker (`A11`) vs `Moirai 2.0` quantiles & `CRAM` crate solver (`A19.4-5`) against Wave-1 `GloP-MLP500 + MAP-DPP`.
2. **Cold-Start Bridge & Memory Bake-Off (CPU, ~60 min total):** `SimFSQ Engram-ResMem` vs `UltraMemV2-ResMem` (`A13`) vs `1-Step MeanFlow/DiffCold/JiT` (`A14`) vs `CSRv2` & `PopSteer` & `Rabtriever` (`A19.6-8`) on Worst-100 AUC & unseen-artist R6.
3. **Temporal, Skip & Index Micro-Tests (CPU, ~60 min total):** `KRA` + `GemiRec` (`A18`), `MSAF` + `Opposing Skip` + `CaIRec` (`A19.1-3`), and `TurboQuant` 3-bit + `LEMUR` (`A16`).
4. **Encoder & Exotic Teacher Micro-Ablations (Colab A100, ~90 min total):** 2,000-step `nano` ablations on Wave-0 8k pack testing **Middle-Block Looped Conformer (`A12`)**, **`Block AttnRes` / `DIFF V2` / chunk-parallel `Mamba-3` (`A15`, after 5m ONNX latency gate)**, **action-free `k -> k+1` `jepa_surprise` (`A19.9`)**, plus targeted probes of **`ACE-Step 1.5` DiT** (`electronic`), **`HeartCodec`/`HeartCLAP`** (Apache 2.0), and **`Music Flamingo 8B`** (strictly on the `556` `library.db` skip pairs, `A17`).

#### Wave 3: Full-Scale Synthesis & Re-Distillation Against the Bayes Boundary (Phase 8 Final)
1. **Widen Cultural Supervision to Move the `B2` Wall:** Expand external ListenBrainz CF graph from 40k to **`200k+` users** (`DEQL` + `ASPIRE` multi-hop bandpass + `L^3AE` + signed negative precision edges + MusicBrainz/Discogs label/scene tags): the ONLY mathematically valid way past the zero-MI acoustic-disconnect wall (`A26`).
2. **Re-Extract Winning Teachers Cleanly:** Full 15s chunks, single-pass RMS norm, `tanh` soft-clip, `32-48 kHz` lossless/high-bitrate sources where available (breaking the 12 kHz Opus ceiling from `AUD-03`), on-the-fly `EP`/`ALF` token unmuting, using ONLY Wave-1/2 promoted teachers.
3. **Train Final `encoder_v2` (`nano` + `base`) & Export Per-Channel `QInt8` ONNX:** Combine Wave-0 hygiene + Wave-1 `C-RADIOv4`/`DINOv3 Gram`/`Dispersive`/`CWD` + ONLY Wave-2 winning encoder blocks (`Looped`/`AttnRes`/`Mamba-3`/`jepa_surprise` if promoted!).
4. **Final Multi-Ruler Verification & Personal Ear-Test:** Verify simultaneously on cleaned `bench_p6` (1k + macro-bucket + cap-feasible), strict 5-fold 0-play-artist, cleaned `bench_underground_1k` (422 overlapping artists masked), `session_next_258`, PU-clean personal `chrono/new`, `library.db` skip veto, and a clean zero-leakage personal morning ear-test!


---

# Part II Addendum: Adversarial Audit of `FRONTIER_RESEARCH_2026.md` Part III (65 Net-New 2026 Papers, 205 Total) & `#554` Round 3 Bugs

**Date:** 2026-12-13  
**Audited Additions:**
1. `FRONTIER_RESEARCH_2026.md` Part III (`commit 02b0054`, Pillars 5 through 10, 65 net-new 2026 papers, bringing cumulative frontier total to 205 papers).
2. `ML_SILENT_BUG_AUDIT.md` Round 3 (`6` new CRITICAL, `9` new HIGH, `2` new MEDIUM bugs, bringing cumulative totals to `25 CRITICAL / 27 HIGH / 12 MEDIUM`).

---

## 4. Round 3 `#554` Critical Impact on Wave 0 & Benchmark Validity

Before auditing a single Part III paper, `#554` Round 3 uncovered **four new stop-ship findings** that directly alter Wave 0 and invalidate unpatched local micro-tests:

1. **Personal Skip-Veto Benchmark Contamination (`PERS-01`, CRITICAL) & Compilation Poisoning (`PERS-02`, CRITICAL):**
   - **`42.1%` (`172/409`)** of personal `veto/skip-vs-play` eval tracks ALREADY had pre-cutoff YTM training plays (`tr_counts[k] > 0`), and `feedback`/`skip_events` store zero timestamps.
   - **`45.1%` (`1,643/3,643`)** of the entire personal library was falsely marked `hard_negative = 1` because multi-artist rhythm-game compilations (`SOUND VOLTEX` 273 tracks, `beatmania IIDX` 113 tracks) share one folder.
   - **Audit Consequence:** Every skip-veto micro-test across Part I, Part II, and Part III (`Taste2LoRA`, `Music Flamingo`, `TAPE`, `MSAF`, `Opposing Skip`, `Spherical Steering`, `jepa_surprise`) MUST run strictly on the **leakage-fixed `PERS-01`/`PERS-02` split**, never the contaminated `0.5935` baseline.
2. **Live `#530` Crashes & Silent Precision Loss (`P7-13`, `P7-14`, `P7-15`):**
   - `phase7_eval.py:686-696` has a guaranteed `TypeError` (`out_dim`/`epochs`) + reversed tuple unpack `(model, emb)` (`P7-13`).
   - `train_colab.py` Stage 2 never wires `idx_a`, `idx_b`, `neg_weight_matrix`, or `svd_target_a/b`, and unnormalized `pair_weights` (`mean=0.4118`) shrinks positive CF edges by **`2.43x`** (`P7-14`).
   - `torch.amp.autocast("cuda", dtype=bfloat16)` overrides `.float()` at `@` matmuls inside loss functions (`14,000x` similarity error, up to `0.156` logit error; `P7-15`). By contrast, `NUM-01` verified PyTorch `bf16` `log_softmax` and BCE reductions are clean (`fp32` internal accumulation).
3. **Production Serving & Matching Breakage (`TEXT-01`, `SERV-01`, `SERV-02`, `SERV-03`):**
   - `_FEAT` regex `\bwith\b.*$` empties `"With ..."` titles (`4` real personal tracks reduced to `""`, `70` `bench_p6` and `103` `ug1k` titles truncated) and `split_artists` shatters `"Above & Beyond"`, `"Chase & Status"`, `"AC/DC"` (`TEXT-01`).
   - `find.py` zero-shot stem search uses raw uncentered `omar_stems` (`median=0.9979`, `p95-p05=0.0165`), drowned **`42.4x`** by `norm_taste` (`SERV-01`).
   - `encoder_v1/compat.py` overwrites `dynamics_16[..., 4:8]` (`stem_energy_ratio`) with `stem_active` probabilities (breaking `--no-vocals`) and drops `clap2_emb` (`SERV-02`).
   - `bandit.py` permanently double-counts retrained feedback and conflicts with `db.py` schema default `1` vs `0` (`SERV-03`).
4. **Silent Ranking/Tie-Breaking Inflation (`RANK-01..04`, `TEST-01`):**
   - `max_per_artist` disables `tiebreak_zeros=True` (`RANK-01`); `eval.py` `pr_auc` inflates flat-zero scores `200x` and slices raw `froz_u[:, :256]` (`RANK-02`); `session.py` awards `rank=1 / Hit@20=1.0` on degenerate zero scores (`RANK-03`); `SetRankV2` dilutes zero-positive lists and validates binary NDCG on graded targets (`RANK-04`); `test_ml_guardrails.py:107` itself tests wrong `col 0` (`TEST-01`).

---

## 5. Part III Web Citation Integrity Audit (Caught Errors & Domain Stretches)

Live web verification of Part III's 2026 arXiv claims confirmed most core papers as real (`PolyNSD` `2512.00242`, `DNSD` `2605.19021`, `HypRQ-VAE` `2609.03369`, `BusemannFormer` `2611.27167`, `Hyper3-CLIP` `2608.29313`, `How Hyperbolic Are VLMs?` `2611.13384`, `AsymRec` `2605.14512`, `HyVol` `2609.15320`, `MIPIC` `2604.24374`, `FALCON` `2505.11192`, `SigLIP Minimizers` `2509.18552`, `LSEPair` `2602.12727`, `SDE` `2602.09066`, `Bootleg` `2603.15553`, `FIM-PP` `2509.24762`, `HoloMambaRec` `2601.08360`, `TAPE` `2610.40759`, `WEALY` `2510.08176`, `AudioSphere` `2611.09275`, `XViewRank` `2610.20122`, `RidgeRank` `2609.34192`, `Mult-IPS` `2609.35041`, `Condorcet->Nash` `2503.10990`, `WaveScat` `2602.02980`, `Fourier is Frontier` `2608.19843`, `CIBM` `2602.14626`), while catching **six critical citation errors or domain stretches**:

| Cited ID / Claim | Actual Verified Reality | Audit Action |
|---|---|---|
| **`arXiv:2604.01531`** (`RankUp`, Tencent) | Wrong ID (points to radiometer RFI diffusion!). Real paper *"RankUp: Towards High-rank Representations for Large Scale Advertising Recommender Systems"* exists separately. | Quarantine wrong ID; evaluate technique on merits (`TIER-2`). |
| **`arXiv:2611.03362`** (Cosine Pop-Bias Proof) | Wrong ID (points to *"Optimal bounds for design curves on the torus"*!). Real paper *"Theoretical Grounds for Popularity Bias in Two-Tower Models Trained with Cosine-Based Loss"* exists separately. | Quarantine wrong ID; keep valid norm-control math (`TIER-1`). |
| **`arXiv:2611.11142`** (`Harmonic Circuit`) | Wrong ID (points to mod p Hecke algebras!) **AND** real paper is mechanistic interpretability of **symbolic MIDI/ABC text LLMs (`ChatMusician`, `MuPT`)**, NOT waveform audio! | **`TIER-4: HARD-WALL KILL`** as waveform distillation target. |
| **`arXiv:2610.26824`** (`SpecMRL`) | Unindexed / unverified arXiv ID (zero search hits even by title). | Do not cite; promote verified `MIPIC` (`2604.24374`) to `TIER-1` instead. |
| **`arXiv:2609.03369`** (`HypRQ-VAE`) | Real paper by Longfeng Wu et al. (*Long-Tail-Aware Generative RecSys*), conflated with a separate Zhang et al. differential-length codebook subtitle. | Correct attribution; defer discrete SIDs (`TIER-3`), micro-test continuous Lorentz radius (`TIER-2`). |
| **`arXiv:2602.02980`** (`WaveScat`) | Real paper, specifically for **speech deepfake detection** (not electronic music LFOs). | Strip hype; test 2nd-order scattering modulation physics strictly as `TIER-2`. |

---

## 6. Part III Calibrated Verdict Table (A27 - A41)

| ID | Part III Proposal / Moonshot | Pillar | Failure-Source Class | Calibrated Verdict | 10-30 Min Falsification / Gate |
|---|---|---|---|---|---|
| **A27** | **`FALCON` FN Cancel (`2505.11192`) + `LSEPair` Multi-Pos (`2602.12727`) + `SigLIP` Init (`2509.18552`) + Cosine Norm Control + `Mult-IPS` (`2609.35041`)** | `P7.2`, `P10.2` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 15m CPU/GPU: `>= +0.008` `Q1`/`IPS Cold`, `>= +0.005` 5-fold NDCG |
| **A28** | **`XViewRank` Overlap-Conditioned Fusion (`2610.20122`) + `RidgeRank` (`2609.34192`)** | `P10.1` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 10m CPU: `>= +0.004` macro Stage-1 NDCG, `>= +0.010` R@200 |
| **A29** | **`MIPIC` Intra-Relational MRL Self-Distillation (`2604.24374`)** | `P7.1` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 15m GPU/CPU: `d=64` retains `>= 96%` of `d=256` R@200 |
| **A30** | **`PolyNSD` (`2512.00242`) + `DNSD` (`2605.19021`) Zero-CF Multi-View Audio Sheaf Diffusion** | `P6.1` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU: `>= +0.012` Worst-100 AUC or `>= +0.015` `electronic`/`Q1` R@200 |
| **A31** | **`WEALY` Whisper-Decoder Zero-ASR Lyric & Language Embeddings (`2510.08176`)** | `P9.2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 20m Colab: `>= +0.010` `hiphop_rnb` NDCG or `>= +0.012` Worst-100 AUC |
| **A32** | **`TAPE` (`2610.40759`) & `Fx-Encoder++` (`2507.02273`) Production/Mastering DNA (`fx_dna_32`)** | `P9.1` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 20m Colab: `\|r(mix_db)\| < 0.15`, `>= +0.025` clean `PERS-01` skip AUC |
| **A33** | **`WaveScat` 2nd-Order Modulation Scattering (`2602.02980`) + `Fourier is Frontier` (`2608.19843`)** | `P10.4` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU: `>= +0.005` `electronic` Pure-Audio NDCG, `< 2 ms` ONNX |
| **A34** | **`HyVol` Shared-Space Hypergraph Gramian-Volume Consensus (`2609.15320`)** | `P6.2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU/GPU: `>= +0.004` macro NDCG or `>= +0.005` multi-head cos |
| **A35** | **`CIBM` Concept Bottleneck (`2602.14626`) + `RankUp` + `SDE` (`2602.09066`) + `Bootleg` (`2603.15553`)** | `P7.3`, `P10.5` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 20m GPU: `CIBM` `-20%` artist leak; `RankUp`/`Bootleg` `>= +0.005` cos |
| **A36** | **Condorcet-to-Nash Low-Rank Multi-Facet Crate Lottery (`2503.10990`)** | `P10.3` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU: beats `MAP-DPP` by `>= +0.005` on `Q4` eclectic NDCG |
| **A37** | **`Hyper3-CLIP` Tiny 64-d Lorentz Entailment Head (`2608.29313`) + `Dual-Horizon` Session Tokens (`2601.03479`)** | `P5.2`, `P8.2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15-20m CPU: Lorentz beats `S3` `\|rho\|` by `>= +0.08`; Dual-H `+0.015` session |
| **A38** | **`HypRQ-VAE` (`2609.03369`) / `BusemannFormer` (`2611.27167`) / `AsymRec` (`2605.14512`) / `FIM-PP` (`2509.24762`) / `HoloMambaRec` (`2601.08360`)** | `P5.1/3`, `P8.1/2` | `(B) SOFT` | **`TIER-3: DEFER`** | Revisit at `1M+` catalog scale or dense multi-year timestamp corpora |
| **A39** | **`AudioSphere` (`2611.09275`) / `GRAM` Stereo Spatial MAE & `ChordNet` (`2602.19778`)** | `P9.3` | `(B) SOFT` | **`TIER-3: DEFER`** | Blocked on migrating mono `.opus` chunks (`side=0`) to stereo in Wave 3 |
| **A40** | **`Harmonic Circuit` (`2611.11142` wrong ID) as Waveform Audio Distillation Target** | `P9.3` | **`(A) HARD WALL`** | **`TIER-4: HARD-WALL KILL`** | Symbolic MIDI/ABC LLM circuit analysis; non-transferable to raw waveforms |
| **A41** | **Unaligned Cross-Space `HyVol` Determinant (`det(V V^T)` on mismatched dims) & Unverified `SpecMRL` (`2610.26824`) Citation** | `P6.2`, `P7.1` | **`(A) HARD WALL`** | **`TIER-4: HARD-WALL KILL`** | Math impossibility without shared-space projection (`A34`) + unindexed ID |

---

## 7. Deep Part III Audits (Red-Team + Hard/Soft Split + Steelman + 10-30 Min Tests)

### Newly Promoted `TIER-1: HIGH-CONVICTION IMMEDIATE`

#### A27. `FALCON` False-Negative Cancellation + `LSEPair` Multi-Positive + `SigLIP` Minimizer Init + Cosine Norm Control + `Mult-IPS` (`P7.2`, `P10.2`)
- **Red-Team Attack:** (a) **Wrong ID caught:** `arXiv:2611.03362` points to design curves on the torus (real two-tower cosine popularity-bias proof exists separately); (b) **Hard-negative collision risk:** Naive `FALCON` (`2505.11192`) masks off-diagonal pairs with high acoustic similarity, which could accidentally excuse **true explicit hard negatives (`B_ij < -tau`)** from `A02` (acoustically similar tracks listeners actively separate!); (c) **IPS variance:** Naive IPS reweighting explodes gradients on 2-user tail tracks.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Trivial to guard cleanly inside our Wave-0 `Stage2SigLIPTasteLoss` rewrite.
- **Steelman & 15-Min Falsification Test:** (1) Combine `FALCON` adaptive FN down-weighting (strictly EXCLUDING explicit `B_ij < -tau` hard negatives!) with `LSEPair` (`2602.12727`) multi-positive batch aggregation and `2509.18552` exact `(temp, bias)` initialization; (2) add explicit **pre-normalization embedding norm-variance penalty** (`lambda_norm * Var(||z_pre||)`) so rare `Q1` tracks receive identical angular step sizes to mainstream tracks; (3) apply **`Mult-IPS` Progressive Bi-Weighting (`2609.35041`)** ramping listwise IPS weight linearly `0 -> target` in Stage-2 `GloP-MLP500`.
  - **GO Threshold:** `>= +0.008` `Q1` obscure / `IPS Cold` NDCG@20 AND `>= +0.005` strict 5-fold 0-play-artist NDCG@20 at zero serving cost.
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

#### A28. `XViewRank` Overlap-Conditioned Multi-View Score Fusion (`2610.20122`) + `RidgeRank` (`2609.34192`) (`P10.1`)
- **Red-Team Attack:** With `V` views, an unrestricted `2^V` overlap lookup table overfits rare combinations on `600` internal val users, and `XViewRank` was validated on sparse/dense LLM text retrieval where view overlap is crisp (`BM25` vs dense), whereas music Stage-1 views are all dense cosine/ridge scores.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Thresholding each view at Top-200 membership yields a clean `2^4 = 16`-cell overlap signature regularized back toward linear blending.
- **Steelman & 10-Min CPU Falsification Test:** Define Top-200 membership indicators across `V=4` orthogonal Stage-1 views (`EB-Ridge cf_oof`, `Pure Audio CLAP2+MuLan`, `DBSN stems+omar`, `Local Top-3` or `PolyNSD`), fit shrinkage-regularized overlap multipliers + `RidgeRank` closed-form linear score readout strictly on the 600 disjoint internal val users (`<0.2 ms/user` CPU).
  - **GO Threshold:** `>= +0.004` macro-equalized Stage-1 NDCG@20 AND `>= +0.010` Recall@200 over Wave-1 linear Stage-1 blend with zero 5-fold regression.
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

#### A29. `MIPIC` Intra-Relational MRL Self-Distillation (`2604.24374`) (`P7.1`)
- **Red-Team Attack:** `SpecMRL` (`arXiv:2610.26824`) is unindexed/unverified and MUST NOT be promoted blindly. Adding naive MSE self-distillation from `d=256 -> d=64` fails because norms and cosine variance scale as `1/sqrt(d)` (confirmed by `FM-10`).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** `MIPIC`'s top-`k` CKA / relational KL alignment is scale-invariant and verified real (`2604.24374`).
- **Steelman & 15-Min Falsification Test:** Inside `Stage2SigLIPTasteLoss`, add `MIPIC` top-`k` relational KL/CKA self-distillation matching batch neighbor rankings of `cf_emb[:, :256].detach()` into `cf_emb[:, :128]` and `cf_emb[:, :64]` (paired with per-prefix `(scale_d, bias_d)` from Wave 0!).
  - **GO Threshold:** `d=64` coarse `cf_emb` retains `>= 96%` of `d=256` `Recall@200` on `bench_p6` and `ug1k` (`0` extra serving FLOPs).
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

---

### Newly Promoted `TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`

#### A30. `PolyNSD` (`2512.00242`) + `DNSD` (`2605.19021`) Zero-CF Multi-View Audio Cellular Sheaf Diffusion (`P6.1`)
- **Red-Team Attack:** (a) **Hub leakage on sparse catalogs:** On `10k`-track `bench_p6`, `stems_w` has `max_hub = 341` and `omar_w` has `9.9%` antihubs (`FM-5`); running 3-hop diffusion on raw kNN graphs floods obscure subgraphs with mainstream pop hubs; (b) **Preview-vs-full graph disconnection:** In `library.db`, full tracks (`local_full`) and 30s previews separate at `0.768-0.909` AUC (`FM-5`), creating two weakly linked components unless preview-invariance is applied first; (c) **Over-parameterized restriction maps** can overfit 10k nodes.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Using **100% audio-only** edges is strictly legal for `Strict R6`, and pruning with mutual-kNN/`DBSN` directly stops hub leakage!
- **Steelman & 15-Min CPU Falsification Test:** Build a 100% zero-CF 4-view **mutual-kNN + `DBSN`-normalized** sparse graph (`k=12` per view: `cf_oof`, `mulan`, `drums+bass`, `vocals+other`) on `bench_p6`. Use lightweight **diagonal restriction maps** (4 learned per-view scalars + signed skip attenuation on `vocals` edges!) and run `PolyNSD` degree `K=2..3` Chebyshev recurrence (`<3 ms` sparse CPU SpMV) fused with `EB-Ridge` via `XViewRank`.
  - **GO Threshold:** `>= +0.012` Worst-100 ROC-AUC **OR** `>= +0.015` `electronic`/`Q1` Recall@200 **AND** `>= +0.006` strict 5-fold 0-play-artist NDCG@20.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`** (Top Wave-2 CPU priority!).

#### A31. `WEALY` Whisper-Decoder Zero-ASR Audio Lyric & Language Embeddings (`2510.08176`) (`P9.2`)
- **Red-Team Attack:** (a) `WEALY` was built for *audio-to-lyrics matching*, not taste similarity; (b) Whisper hallucinates gibberish on instrumental tracks (`37.3%` of `electronic`) and distorted/screamed metal vocals; (c) `15s` chunks often hit an instrumental intro/chorus with zero lyrics; (d) running `Whisper-large-v3` on 100k tracks adds real Colab extraction cost.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** `hiphop_rnb` is empirically **`1.49x` over-represented in Worst-100 failures**, where lyric cadence, slang, and language (`Japanese` vs `English` vs `Spanish`) are genuinely invisible to pure-timbre encoders!
- **Steelman & 20-Min Colab A100 Falsification Test:** Run frozen `Whisper-small` / `medium` strictly on `bench_p6` chunks gated by `stem_active[:, vocal] > 0.3` (zero instrumental runs!), mean-pool penultimate decoder hidden states (`WEALY`), Ledoit-Wolf whiten, and measure **residual orthogonal lift** added onto `CLAP2-L + MuQ-MuLan + MERT-v2` on `hiphop_rnb`, `pop`, Worst-100, and multilingual tracks.
  - **GO Threshold:** `>= +0.010` `hiphop_rnb` Cold/Pure-Audio NDCG@20 **OR** `>= +0.012` Worst-100 ROC-AUC.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`** (Top Wave-2 Colab probe!).

#### A32. `TAPE` (`2610.40759`) & `Fx-Encoder++` (`2507.02273`) Production/Mastering DNA (`fx_dna_32`) (`P9.1`)
- **Red-Team Attack:** **`bench_p6` chunks are 32.5 kbps 24 kHz mono Opus (12 kHz hard Nyquist ceiling, `AUD-03`)!** Heavy lossy Opus coding + mono fold-down destroys subtle high-frequency air EQ, analog saturation harmonics, and stereo reverb imaging, risking `TAPE` encoding codec/loudness artifacts instead of musical production DNA.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Mid-band EQ tilt, dynamic compression pumping, and mono reverb decay still survive below 12 kHz, and local personal tracks are lossless FLACs!
- **Steelman & 20-Min Colab Falsification Test:** Extract `TAPE` embeddings on `-20 dBFS` normalized `bench_p6` (`electronic`/`rock_indie`) AND leakage-fixed `PERS-01` `library.db` `n=556` in-album skip pairs (testing both lossless FLAC and 32k Opus!). First verify loudness cleanliness (`|r(fx_dna, mix_db)| < 0.15`), then test residual lift on top of `CLAP2-L + MERT-v2`.
  - **GO Threshold:** `|r(mix_db)| < 0.15` **AND** (`>= +0.025` clean `PERS-01` within-artist skip AUC **OR** `>= +0.008` `electronic`/`rock_indie` Pure-Audio NDCG@20).
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A33. `WaveScat` 2nd-Order Modulation Scattering (`2602.02980`) + `Fourier is Frontier` (`2608.19843`) (`P10.4`)
- **Red-Team Attack:** `WaveScat` (`2602.02980`) was actually designed for **speech deepfake detection** (not music LFOs), and `encoder_v1`'s `FreqTimeConv2dStem` + 12-layer Conformer already learns multi-scale temporal modulations natively over `16 Hz` frames, so hand-crafted scattering coefficients may be redundant while adding CPU frontend latency.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Purely empirical signal-physics question on `electronic` (`0.0222` Pure Audio) and `ug1k` `jazz_ambient_exp`.
- **Steelman & 15-Min CPU Falsification Test:** Compute parameter-free 2nd-order `1-32 Hz` amplitude-modulation scattering descriptors (`32-d` summary via pure real 1D Conv1d Morlet filters) directly on `bench_p6` `electronic` & `ug1k` `jazz_ambient_exp` audio chunks (zero encoder training!) and measure residual ridge lift over `CLAP2-L + OMAR-RQ + dynamics_16`, plus ONNX Conv1d latency.
  - **GO Threshold:** `>= +0.005` `electronic` Pure-Audio NDCG@20 (or `>= +0.015` AUC) **AND** `< 2 ms` ONNX CPU overhead.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A34. `HyVol` Shared-Space Hypergraph Gramian-Volume Consensus (`2609.15320`) (`P6.2`)
- **Red-Team Attack:** Computing `det(G)` across heterogeneous spaces (`cf_384`, `mulan_512`, `clap2_512`, `stems_256`) directly is mathematically invalid (`A41`), and near-collinear modalities make `det(G)` numerically brittle.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK** once projected into a shared aligned space with Tikhonov jitter (`G + 1e-3 I`).
- **Steelman & 15-Min CPU/GPU Falsification Test:** Project `[cf_oof, mulan, clap2, omar]` via Procrustes/CCA into a shared 128-d space and add `log det(G_cand_user + 1e-3 I)` as a 1-scalar multimodal consensus feature in Stage-2 `GloP-MLP500` (and test training-time `HyVol` loss over aligned `encoder_v1` heads).
  - **GO Threshold:** `>= +0.004` macro-equalized Stage-2 NDCG@20 **OR** `>= +0.005` Stage-1 held-out multi-head cosine.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A35. `CIBM` Concept Bottleneck (`2602.14626`) + `RankUp` (ID Corrected) + `SDE` (`2602.09066`) + `Bootleg` (`2603.15553`) (`P7.3`, `P10.5`)
- **Red-Team Attack:** `arXiv:2604.01531` is a wrong ID; `SDE` batch SVD adds GPU overhead and overlaps with Wave-1's `Dispersive Loss` + `P7-01` pre-whitening; `Bootleg` self-distillation adds value mainly on teacher-free unlabeled data; over-tight `CIBM` KL penalties can degrade head MSE.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.**
- **Steelman & 20-Min GPU Falsification Test:** On 2,000-step `nano` ablation: (1) apply lightweight `CIBM` variational bottleneck strictly to `stem_active` & `dynamics_16` (checking artist-ID leakage probe vs MSE); (2) test `RankUp` randomized feature-split + `Bootleg` internal hidden self-distillation on teacher-free FMA/Jamendo batches on top of `Dispersive Loss`.
  - **GO Threshold:** `CIBM` cuts artist-ID probe accuracy in `dynamics_16`/`stem_active` by `>= 20%` with `<= 0.5%` MSE loss; `RankUp`/`Bootleg` adds `>= +0.005` held-out cosine beyond `Dispersive Loss`.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A36. Condorcet-to-Nash Low-Rank Multi-Facet Crate Lottery (`2503.10990`) (`P10.3`)
- **Red-Team Attack:** Estimating an unconstrained `200 x 200` pairwise dominance matrix `P(i > j | u)` per user from sparse `L=25-90` plays creates noisy fake cycles that hurt `NDCG@20` vs deterministic `MAP-DPP`.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** Low-rank multi-facet tournament scoring eliminates estimation noise!
- **Steelman & 15-Min CPU Falsification Test:** Form the `200 x 200` skew-symmetric win matrix directly from 5 calibrated Stage-2 facets `(cf_relevance, pure_audio_fit, minority_cluster_fit, novelty_atypicality, artist_freshness)` via smooth majority voting (`<0.5 ms` CPU), solve for the Nash / Maximal Lottery `p*` via 20-step multiplicative weights, and rank Top-20 by `p*` on `Q4` hyper-eclectic users vs `MAP-DPP`.
  - **GO Threshold:** Beats `MAP-DPP` by `>= +0.005` on `Q4` eclectic Flagship NDCG@20 at equal-or-better `Genre KL@20` & `ua@20`.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

#### A37. `Hyper3-CLIP` Tiny 64-d Lorentz Entailment Head (`2608.29313`) & `Dual-Horizon` Session Tokens (`2601.03479`) (`P5.2`, `P8.2`)
- **Red-Team Attack:** (a) **`arXiv:2611.13384` (Nov 2026)** proved standard hyperbolic VLMs collapse near the origin where Euclidean dot products match them, and `S3` (`log(||z_white||)`, `TIER-1`) already provides a free Euclidean undergroundness radius; (b) `Dual-Horizon` session tokens only help on timestamped session streams, not static snapshots.
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.**
- **Steelman & 15-20 Min CPU Falsification Test:** (1) Train a tiny fp32 64-d Lorentz entailment head on frozen `bench_p6` embeddings enforcing `chunk < track < artist < macro_genre` (checking Gromov delta-hyperbolicity!) -> **GO** if Lorentz radius beats `S3` undergroundness `|rho|` by `>= +0.08` OR lifts hierarchical `--vibe` recall@20 by `>= +0.03`; (2) test `K=8` compressed long-term tokens + exact last 16 plays/skips on `session_next_258` (with `RANK-03` tie-break fixed!) & PU-clean `chrono/new` -> **GO** if `>= +0.015` `session_next_258` `Hit@20`/`MRR`.
- **Verdict:** **`TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`**.

---

### Newly Deferred (`TIER-3`) & Hard-Wall Kills (`TIER-4`)

- **A38 (`TIER-3: DEFER`):** `HypRQ-VAE` (`2609.03369`) discrete SIDs, `BusemannFormer` (`2611.27167`), `AsymRec` (`2605.14512`), `FIM-PP` (`2509.24762`), and `HoloMambaRec` (`2601.08360`) FFT circular binding. Discrete generative IDs still lose on item cold-start (`2603.29845`) and are premature below `1M+` tracks; `FIM-PP` requires dense multi-year timestamp corpora beyond `bench_p6`; FFT holographic binding adds cross-talk noise when simple 256-d linear projections already run `<1 ms` at `L <= 500`.
- **A39 (`TIER-3: DEFER`):** `AudioSphere` (`2611.09275`) / `GRAM` (`2506.00934`) Spatial Stereo MAE & `ChordNet` (`2602.19778`). **100% of current `bench_p6`, `ug1k`, and `personal` `.opus` chunks are MONO (`side == 0`)**, giving zero stereo spatial signal until Wave 3 stereo re-chunking! `ChordNet` overlaps with `MERT-v2`/`OMAR-RQ` tonal layers (`2608.14819`).
- **A40 (`TIER-4: PROVEN HARD-WALL KILL`):** **`Harmonic Circuit` (`2611.11142` wrong ID) as Waveform Distillation Target.** Web verification proved `2611.11142` is a pure-math Hecke algebra paper, and the real paper analyzes internal attention circuits of **symbolic MIDI/ABC text LLMs (`ChatMusician`, `MuPT`)**: non-transferable to raw polyphonic audio waveforms without symbolic transcription.
- **A41 (`TIER-4: PROVEN HARD-WALL KILL`):** **Unaligned Cross-Space `HyVol` Determinant & Unverified `SpecMRL` (`2610.26824`).** Computing `det(V V^T)` across mismatched embedding spaces (`384-d`, `512-d`, `256-d`) is mathematically ill-posed without shared-space projection (`A34`); `arXiv:2610.26824` is unindexed and quarantined (verified `MIPIC` `2604.24374` promoted in `A29`).

---

## 8. Updated Unified Post-#530 Execution Ladder (All 205 Papers + 11 FMs + 64 Bugs)

### Wave 0 Delta (Add Immediately to Local CPU Hygiene Gate)
- **Live `#530` fixes:** Fix `phase7_eval.py:686` `TypeError`/tuple unpack (`P7-13`), wire `idx_a`/`idx_b`/`neg_weight_matrix`/`svd_target` + mean-normalize `pair_weights` (`P7-14`), wrap loss matmuls in `autocast(enabled=False)` (`P7-15`).
- **Personal & serving fixes:** Filter `PERS-01` `veto/skip-vs-play` by `tr_counts[k]==0` + timestamped feedback/skips; restrict `PERS-02` `hard_negatives` to same primary artist + `2 <= len <= 30`; fix `TEXT-01` `\bwith\b` & `split_artists`; whiten + z-score `find.py` stems (`SERV-01`); stop overwriting `dynamics_16[..., 4:8]` & keep `clap2_emb` in `compat.py` (`SERV-02`); fix `bandit.py` conjugate update + retrain reset + `db.py` default `0` (`SERV-03`).
- **Ranking & CI fixes:** Pass `tiebreak_zeros` through `fast_rank_subset_artist_capped` (`RANK-01`); fix `eval.py` tie-grouped `pr_auc` & `froz_u` (`RANK-02`); fix `session.py` average tie rank (`RANK-03`); mask zero-positive lists & graded val NDCG in `SetRankV2` (`RANK-04`); upgrade tautological ML tests (`TEST-01`).

### Wave 1 Delta (High-Conviction Core ML & Teacher Squeezing)
- **Add `A27` (`FALCON` FN cancellation excluding `B_ij < -tau` + `LSEPair` + `SigLIP` minimizer init + pre-norm variance penalty + `Mult-IPS` progressive bi-weighting)** directly into the Wave-1 `Stage2SigLIPTasteLoss` & `GloP-MLP500` upgrade.
- **Add `A28` (`XViewRank` overlap-conditioned multi-view fusion + `RidgeRank`)** into Stage-1 (`<0.2 ms` CPU).
- **Add `A29` (`MIPIC` top-`k` CKA self-distillation `d256 -> d64`)** into `encoder_v1.3` Stage-2 MRL loss.

### Wave 2 Delta (Fast 10-30 Min Falsification Sprint Additions)
- **Top CPU Additions:** **`A30` (`PolyNSD` mutual-kNN/`DBSN` zero-CF 4-view audio sheaf diffusion)** fused via `XViewRank`; **`A33` (`WaveScat` 1-32 Hz modulation scattering on `electronic`)**; **`A34` (shared-space `HyVol`)**; **`A36` (low-rank multi-facet Condorcet-Nash crate lottery on `Q4`)**; **`A37` (64-d Lorentz entailment head + Dual-Horizon session tokens)**.
- **Top Colab Additions:** **`A31` (`WEALY` Whisper-decoder lyric probe on vocal `bench_p6` tracks targeting `hiphop_rnb` Worst-100)**; **`A32` (`TAPE` FX DNA probe on clean `PERS-01` skip pairs & `electronic`)**; **`A35` (`CIBM` concept bottleneck + `RankUp`/`Bootleg` on 2k-step `nano`)**.

### Wave 3 Delta (Full-Scale Synthesis & Re-Distillation)
- Upgrade `chunks.py` to native **stereo `32-48 kHz` lossless-decoded chunks** where source audio allows (breaking BOTH the `12 kHz` Opus ceiling `AUD-03` AND unblocking `AudioSphere` stereo spatial MAE `A39` + full-fidelity `TAPE` mastering DNA `A32` if Wave 2 validates them!).
- Train final `encoder_v2` (`nano` + `base`) on the `200k+`-user `DEQL`/`ASPIRE`/`L^3AE` graph using ONLY Wave-1/2 promoted teachers, losses (`C-RADIOv4` + `DINOv3` Gram + `Dispersive` + `FALCON`/`LSEPair`/`MIPIC` + `CWD`), and architecture winners, exporting per-channel `QInt8` ONNX validated across every cleaned, leakage-free ruler.


---

# Part III (Final) Addendum: Adversarial Audit of `FRONTIER_RESEARCH_2026.md` Part IV (58 Net-New Papers, 263 Total) & `#556` Audio Input / Spread Research

**Date:** 2026-12-13  
**Audited Additions:**
1. `FRONTIER_RESEARCH_2026.md` Part IV (`commit 92a0ddf`, Pillars 11 through 16, 58 net-new live title-verified papers, bringing total frontier coverage to **263 papers**).
2. `AUDIO_INPUT_AND_SPREAD_RESEARCH.md` (`#556`, `commit 6d4c79c`, local empirical audit of `340` real audio files, `25` paired FLAC->Opus transcodes, `10,247`-track chunk ablation, `26,330`-item preview-vs-full leakage probe, and `32 kHz` dual-res stereo STFT / `AggNet` architecture).

---

## 9. Citation Verification & Cross-Report Collision Catches (Part IV + `#556`)

1. **Part IV & `#556` Citation Integrity Result (100% Clean on Checked IDs!):** Every spot-checked arXiv ID in Part IV (`2610.29621`, `2609.38455`, `2606.26473`, `2611.08130`, `2512.18099`, `2605.04613`, `2602.15012`, `2611.22392`, `2608.25521`, `2609.35034`, `2605.21066`, `2601.05590`, `2502.08606`, `2605.27346`, `2611.15463`, `2604.18360`) and `#556` (`2608.10659` `DINO-A`, `2601.12594` `SLAP`, `2604.20847` `TASTE`) verified verbatim against live titles!
   - **Two Domain-Nuance Catches Found:** (a) `AdaM-Rec` (`2609.38455`) is an **LLM-based agentic modality router** (NOT a `<0.2 ms` CPU numerical gate); (b) `VocalParse` (`2605.04613`) is a **chain-of-thought Large Audio Language Model** emitting symbolic vocal scores (far heavier offline than `WEALY` `Whisper-small` decoder hidden states).
2. **Three High-Impact `#556` vs `#554` Engineering Collisions Caught:**
   - **Collision 1 (New Mono-vs-Stereo Shift Trap in `#556` P1-1):** Adding `16`-band `ILD`, `16`-band `ICC_cos`, and `16`-band `IPD_sin` onto `encoder_v1` introduces a fresh mono discontinuity (`ICC_cos = 1.0`, `ILD = 0`, `IPD = 0` on mono files vs `ICC = 0.48` on stereo!). Unless every branch has **independent per-branch norms** (`P7-03`/`V12-02`) AND explicitly masks `spatial` + `side_mel` when `||side|| < 1e-5` (plus `p=0.50` mono-fold aug), legacy mono `24 kHz` chunks will suffer the exact `0.388x` shift bug all over again!
   - **Collision 2 (`#556` P1-1 Broken `0.999` INT8 Parity Gate & `1.38x` Stem Width):** `#556` P1-1 expands input channels from `240 -> ~332` (`1.38x` wider `FreqTimeConv2dStem`) and specifies `min_cosine >= 0.999` on INT8, which `#554` `V12-03` ALREADY proved fails on trained SwiGLU projections (`0.992` per-tensor -> `0.999` only on untrained Gaussian weights; use `per_channel=True, QInt8` with `min_cosine >= 0.995` on trained weights!).
   - **Collision 3 (`#556` P2-2 Intro Skip Eval Uses Leaky `0.5935` Baseline):** `#556` P2-2 benchmarks the `0-12s` intro skip head against Phase 6g's `0.5935` AUC on `library.db` `n=556`, which `#554` `PERS-01` proved had `42.1%` (`172/409`) pre-cutoff training leakage. It MUST evaluate on the cleaned `PERS-01`/`PERS-02` split!
3. **Validation & Refinement of Earlier `TIER-4` Kill `A25`:** `#556` empirically confirmed the **`0.9126` AUC preview-vs-full domain leak** that motivated killing native 4-min `3 Hz` encoders (`A25`), while introducing a genuinely valid steelman: **`2x15s` non-overlapping previews (`-33%` compute, `0.000` NDCG loss!) + factorized `z_core` (preview=full invariant via `DINO-A`) + coverage-gated `alpha(cov) * z_arc` (`0.0` neutral prior on 30s previews, active on `5x12s` full tracks)**.

---

## 10. Part IV & `#556` Calibrated Verdict Table (A42 - A54)

| ID | Proposal / Moonshot | Source | Failure-Source Class | Calibrated Verdict | 10-30 Min Falsification / Gate |
|---|---|---|---|---|---|
| **A42** | **`48 kHz` Stereo `88k` Opus (`lvl=0.85`) Cache + `2x15s` Non-Overlapping Previews + Chronological Chunk Sort + `P0-2` Dynamicity Fix** | `#556` `P0-1/2` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 5m CPU: domain leak `0.9126 -> <=0.55`; 500-trk stereo `CLAP2`/`Demucs` lift |
| **A43** | **`32 kHz` Dual-Res Stereo STFT (`n_fft=512` + `4096`) + `ILD/ICC/IPD` + `avg_pool2d` HPSS + K-Weighted LUFS (w/ Per-Branch Mono-Safe Norms!)** | `#556` `P1-1` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 15m CPU ONNX: `2x15s <=260 ms`, stereo/mono `mid_mel` cos `>=0.999`, `per_channel QInt8` |
| **A44** | **Two-Stage Cascading Distillation (`Teachers -> base 115M -> nano 18M`, `2502.08606`, `2604.08880`)** | `P16.1` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | `nano` from `base + 20%` anchor beats direct giant-teacher `nano` at `<=0.3x` GPU |
| **A45** | **Same-Track Stem-Drop Counterfactual Mixup + `TRACE` (`2611.15463`) Audit + `2606.26473` "Broken-Q" Gate Audit + `ED-DR` (`2609.35034`) SQLite Logging + `EchoTrace` Rollout** | `P11.2`, `P14.1/2`, `P16.2` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | Zero serving cost; `TRACE` vocal-drop `<0.1` / drums `>0.95`; `2` SQLite cols logged |
| **A46** | **Offline Stage-1 Separator Upgrade: `HTDemucs` -> `SCNet-XL` / `SubRoformer` (`2611.08130`, `2607.23395`, `2609.04224`) on Stereo Chunks** | `P12.1a` | `(B) SOFT` | **`TIER-1: IMMEDIATE`** | 15m colab probe (200 stereo trks): lower vocal bleed + `>=+0.005` `electronic` AUC at `<=1.5x` time |
| **A47** | **`5x12s` Salience Spread + Variable-Bag `AggNet` (`z_core + alpha(cov)*z_arc`) + `DINO-A` Local-to-Global (`2608.10659`)** | `#556` `P1-2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 25m probe on 5.3k full trks: `z_core` leak `<=0.58`, `5x12s` beats `2x15s` by `>=+0.005` NDCG |
| **A48** | **Dedicated `0-12s` Intro Skip-Trigger Head (on Cleaned `PERS-01` Split!)** | `#556` `P2-2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU on clean `PERS-01` full tracks: `>=+0.030` within-artist skip AUC |
| **A49** | **Reliability-Aware Gaussian PoE (`2610.29621`, Audited by `2606.26473` Broken-Q!)** | `P11.1`, `P11.2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU: `>=+0.004` macro NDCG over `LHF+XViewRank` AND Broken-Q shuffle drop `>=-0.004` |
| **A50** | **`DealRank` `16x32` Parallel Listwise Schedule (`2611.22392`) + `AnchorQE` IPS-Weighted PRF (`2608.25521`) + `Adaptive Re-Ranking` (`2606.25249`)** | `P15.1`, `P15.2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15m CPU: `AnchorQE` `>=+0.010` `light`/`Q1` R@200; `DealRank` `>=5x` speedup at `<=0.001` loss |
| **A51** | **`CAPE` D-Optimal Onboarding (`2602.15012`) + Conservative Multi-Dueling Slate IDS (`2603.18972`, `2610.36708`, `2607.15577`) + `DIF`/`PUID`/`CausalULTR` + Beat-Aligned Stem-Swap (`MERIT`) + `AuroLA`/`OEA` `--vibe` Exclusions** | `P13.1/2`, `P14.2`, `P16.2` | `(B) SOFT` | **`TIER-2: CHEAP FALSIFY`** | 15-20m each: `CAPE` 10-tap `>=75%` light NDCG; Slate IDS `-15%` regret; `DIF` `+0.005` IPS |
| **A52** | **`SAM Audio` + `SAJ` Open-Vocab Separation (`2512.18099`), `VocalParse` LALM (`2605.04613`), `Qwen3-ASR`/`omniASR` (`2511.09690`)** | `P12.1b`, `P12.2` | `(B) SOFT` | **`TIER-3: DEFER`** | Revisit only after `SCNet-XL` + `MERT-v2` (`electronic`) & `WEALY` (`A31`) finish |
| **A53** | **`AdaM-Rec` (`2609.38455`) Literal LLM-Agentic Modality Routing in Stage-1/2 Serving** | `P11.2` | **`(A) HARD WALL`** | **`TIER-4: HARD-WALL KILL`** | LLM agent incompatible with `<10 ms` local CPU, zero-LLM serving constraint |
| **A54** | **`Apollo` (`2409.08514`) `>16 kHz` Restoration on `32 kHz` Pipeline + Legacy 50%-Overlapping `3x15s` Preview Slicing (`0/7.5/15s`)** | `P12.2`, `#556` | **`(A) HARD WALL`** | **`TIER-4: HARD-WALL KILL`** | Nyquist discards `>16 kHz` synthesized air (`2.4 dB` gap below `16 kHz`); `3x15s` `+50%` cost for `-0.0001` NDCG |

---

## 11. Deep Audits of Key `#556` & Part IV Proposals

### Newly Promoted `TIER-1: HIGH-CONVICTION IMMEDIATE`

#### A42 & A43. `#556` Audio Pipeline Overhaul (`48 kHz` Stereo `88k` Opus + `2x15s` Previews + `32 kHz` Dual-Res Stereo STFT + `P0-2` Dynamicity Fix)
- **Red-Team Attack:** (a) Switching from `24 kHz` mono `32k` Opus to `48 kHz` stereo `88k` Opus requires re-chunking `bench_p6` from raw `data/previews/` (`~61.8 GiB / 100k` tracks: trivial on NVMe, zero cloud cost); (b) `#556`'s proposed `332`-channel dual-res STFT (`n_fft=512` + `4096` + `ILD/ICC/IPD` + `HPSS` + K-LUFS) will recreate the `P7-03`/`V12-02` mono-vs-stereo shift bug unless `spatial` (`ILD/ICC/IPD`) and `side_mel` are independently normalized AND zero-masked when `||side|| < 1e-5`; (c) `#556`'s `min_cosine >= 0.999` INT8 assertion fails on trained SwiGLU weights (`V12-03` -> use `per_channel=True, QInt8` and `>= 0.995` on trained checkpoints).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** The physical gains (`12-16 kHz` Mid LSD `71.89 -> 1.40 dB`, Side LSD `130.69 -> 2.35 dB`, `C1-C3` bass cosine `0.929 -> 0.747`, native `32 kHz` `CLAP2-L` parity, `-33%` preview compute via `2x15s`, and fixing `0.9126` AUC dynamicity leakage!) are empirically proven on real `eigenrhythm` audio files!
- **Steelman & Verification Gate:** Fix `P0-2` dynamicity (`<5 min` CPU -> leakage AUC `<= 0.55`), sort `chunks.py` chronologically (`18.5%` inverted peaks fixed!), switch preview chunking to `2x15s` non-overlapping `48 kHz` stereo `lvl=0.85` Opus, and benchmark the per-branch-normalized `32 kHz` dual-res frontend on `flowz13` ONNX `per_channel QInt8` (`2x15s <= 260 ms`, stereo-vs-mono `mid_mel`/`cqt` cos `>= 0.999`).
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

#### A44, A45 & A46. Cascading Distillation (`base -> nano`), Same-Track Stem-Drop + `TRACE` / `Broken-Q` / `ED-DR` Hygiene, & `SCNet-XL` / `SubRoformer` Offline Separator
- **Red-Team Attack:** (a) Pure `base -> nano` distillation can inherit `base`'s blind spots unless anchored by `20%` ground-truth `CLAP2-L` + `cf_emb` targets; (b) cross-track stem swaps clash rhythmically without beat-grid alignment (defer cross-track swap to `TIER-2`, promote zero-artifact **same-track stem-drop** to `TIER-1`!); (c) `SubRoformer` is heavier than `SCNet-XL` on Colab (use `SCNet-XL` for bulk 100k tracks, probe throughput vs bleed on 200 stereo tracks first!).
- **Failure-Source Separation:** **(B) SOFT / IMPLEMENTATION-DEPENDENT RISK.** All three add **ZERO serving FLOPs** while cutting `nano` Colab GPU cost by `~5x`, enforcing causal stem purity (`TRACE`), preventing decorative gates (`2606.26473`), and capturing unbiased online OPE propensities (`ED-DR` 2 SQLite columns).
- **Verdict:** **`TIER-1: HIGH-CONVICTION IMMEDIATE`**.

### Top Newly Promoted `TIER-2: HIGH-UPSIDE CHEAP FALSIFICATION`

- **A47 (`AggNet` `z_core + alpha(cov)*z_arc` + `5x12s` Spread + `DINO-A`):** Cleanly solves `A25`'s hard wall by keeping `z_core` preview=full invariant (`<= 0.58` leakage AUC) and gating `z_arc` to `0.0` on 30s previews! Only `TIER-2` (not `TIER-1`) because `bench_p6`/`ug1k` are 100% previews, so its upside must be falsified on our `5,377` full-audio local + `ytdlp` tracks (`>= +0.005` NDCG@20 or `>= +0.010` AUC over `2x15s` crops of the same tracks).
- **A48 (`0-12s` Intro Skip Head on Clean `PERS-01` Split):** Tests whether true intro acoustics (currently 100% unheard!) lift within-artist skip AUC by `>= +0.030` on leakage-free full tracks.
- **A49 (Reliability-Aware Gaussian PoE `2610.29621` + Broken-Q Audit `2606.26473`):** 15-min CPU test proving whether per-track Gaussian precision gating beats `LHF + XViewRank` AND survives test-time reliability shuffling.
- **A50 (`DealRank` `16x32` Schedule `2611.22392` + `AnchorQE` IPS-PRF `2608.25521`):** Two 15-min zero-GPU CPU probes: `AnchorQE` attacks light/obscure `Recall@200` (`>= +0.010` Go gate); `DealRank` cuts any winning set-reranker's CPU latency by `5x-10x` (`<= 0.001` NDCG drop).
- **A51 (`CAPE` D-Optimal Onboarding, Conservative Slate IDS, `DIF`/`PUID`/`CausalULTR`, Beat-Aligned `MERIT` Stem-Swap, `AuroLA`/`OEA` `--vibe` Exclusions):** Each has a clean 15-20 min falsification harness with strict Go/No-Go gates (see Verdict Table `A51`).

### Newly Confirmed `TIER-3` Defers & `TIER-4` Hard-Wall Kills

- **A52 (`TIER-3: DEFER`):** `SAM Audio` + `SAJ` (test `SCNet-XL` + `MERT-v2` + `ACE-Step 1.5` first), `VocalParse` CoT LALM & `Qwen3-ASR`/`omniASR` (falsify lightweight `WEALY` `A31` first!).
- **A53 (`TIER-4: HARD-WALL KILL`):** **`AdaM-Rec` (`2609.38455`) literal LLM-agentic routing**: incompatible with `<10 ms` local CPU, zero-LLM serving (numerical reliability gating lives cleanly in `A49`).
- **A54 (`TIER-4: HARD-WALL KILL`):** (1) **`Apollo` (`2409.08514`) `>16 kHz` bandwidth restoration on `32 kHz` pipeline** (Nyquist discards `>16 kHz` synthesized harmonics while raw previews already sit within `2.4 dB` of lossless across `12-16 kHz`); (2) **legacy 50%-overlapping `3x15s` preview slicing (`0/7.5/15s`)** (`+50%` compute/storage for `-0.0001` Cold NDCG & `-0.0022` R6 vs `2x15s` non-overlapping).

---

## 12. Final Locked Unified Post-#530 Execution Ladder ("Killing God" Blueprint: All 263 Papers + 11 FMs + 64 Bugs + `#556` Audio Physics)

This is the single, final, conflict-free execution order synthesizing every verified finding across `#550`/`#552` (Parts I-IV), `#551`, `#554` (Rounds 1-3), and `#556`:

### Wave 0: Zero-GPU Bug, Leakage, Audio-Hygiene & Ruler Lock (1-2 Days, Local CPU)
1. **Fix all 64 `#554` bugs (Rounds 1-3):** `P7-01..15`, `V12-01..04`, `AUD-01..04`, `RET-01..10`, `UG1K-01..07`, `PERS-01..02` (clean skip-veto split & artist-scoped `hard_negatives`!), `TEXT-01` (`\bwith\b` & `split_artists`), `SERV-01..03`, `RANK-01..04`, `TEST-01`.
2. **Entity/Remaster Dedup & Preview Hygiene (`FM-4`, `#556` P0-2):** Atomic artist credits, Bandcamp/SC/`source_seed` blocks, acoustic dup gates (`cos > 0.96` / `0.92`), within-domain dynamicity normalization (domain-leakage AUC `0.9126 -> <= 0.55`), chronological `chunks.py` sorting, `2` SQLite `ED-DR` propensity columns (`A45`).
3. **Lock Honest Rulers (`FM-11`):** Macro-bucket-equalized NDCG@20, cap-feasible `IDCG@20`, split `R6_unseen_artist`, mandatory 5-fold 0-play-artist, clean `ug1k` (`422` overlapping artists masked), clean `PERS-01` skip-veto, and PU-clean personal `chrono/new`.

### Wave 1: High-Conviction Core ML, `32 kHz` Stereo Audio & Teacher-Squeezing (`TIER-1`, 2-3 Days CPU + Short Colab Probe)
1. **Audio & Frontend Lock (`A42`, `A43`: Local CPU First):** Upgrade `chunks.py` to `48 kHz` stereo `88k` Opus (`lvl=0.85`) with `2x15s` non-overlapping previews; implement `32 kHz` dual-res stereo STFT (`n_fft=512` + `4096`) + `ILD/ICC/IPD` + `avg_pool2d` HPSS + K-LUFS with **strict per-branch mono-safe norms** (`P7-03`/`V12-02`) + `per_channel=True QInt8` ONNX benchmark (`2x15s <= 260 ms`).
2. **Retrieval, Debiasing & Stage-2 (`A02..A05`, `A08`, `A27..A29`: Local CPU):** `DEQL` ($b>0$) + mild `L^3AE` + signed `B_ij < -tau` hard negatives + low-rank inductive CF projector (`SEMCo` $\alpha$-entmax, 5-fold OOF early stop); `IPS P_eb` (`cond <= 10`) + `G_pop` + `scale_preserve=True` + anchor-bank `DBSN` + retained `log(||z_white||)` (`S3`) + `LHF` + `XViewRank`/`RidgeRank`; `GloP-MLP500` (5-fold OOF `cf_s` + 35% CF dropout + cap-feasible LambdaRank + `Mult-IPS` + `FALCON`/`LSEPair` + `MIPIC`); closed-form `EB-Ridge` calibration, `LinTS` + Sherman-Morrison + wired fatigue, Sequential Conformal `K_u`, greedy `MAP-DPP`, `Spherical Steering`, and `Broken-Q` (`2606.26473`) + `EchoTrace` audits.
3. **Short Colab A100 Teacher & Separator Probe (`A06`, `A07`, `A44..A46`):** On 500 stereo `bench_p6` tracks (`48k` stereo `88k` Opus), probe `SCNet-XL`/`SubRoformer` vs `HTDemucs`, `MERT-v2-30s`/`FullSong` vs fixed `MERT-v1-330M`, `CLAP2-L` `PE` mid-layers + `NaFlex` `K=6`, and `2608.14819` pitch-equivariance layer routing. Lock Stage-1/2 `encoder_v1.3` recipe: `C-RADIOv4` + `DINOv3` Gram + `Dispersive` + `FALCON`/`LSEPair`/`MIPIC` + `CWD` + same-track stem-drop (`TRACE` gate) + **Cascading Distillation (`Teachers -> base 115M -> nano 18M`)**.

### Wave 2: Fast 10-30 Min Moonshot Falsification Sprint (`TIER-2`, 1-2 Days, Strict Go/No-Go Gates)
1. **Stage-2 & Test-Time Compute Bake-Off (CPU):** `Taste2LoRA` (`A09`) vs `Mini-TastePFN`/`Mini-WHALE` (`A10`) vs `STRM` (`A11`) + `DealRank` `16x32` (`A50`) + `AnchorQE` IPS-PRF (`A50`) + Reliability-Aware Gaussian PoE w/ `Broken-Q` (`A49`) + `Moirai 2.0` quantiles & `CRAM` (`A19`) + Condorcet-Nash (`A36`).
2. **Zero-CF Graph, Memory & Flow Bridges (CPU):** `PolyNSD` mutual-kNN/`DBSN` 4-view audio sheaf diffusion (`A30`, top CPU moonshot!) + `SimFSQ Engram` vs `UltraMemV2-ResMem` (`A13`) + 1-step `MeanFlow`/`DiffCold`/`JiT` (`A14`) + `CSRv2`/`PopSteer`/`Rabtriever`/`HyVol` (`A19`, `A34`) + `64-d` Lorentz head (`A37`).
3. **Full-Track, Temporal, Skip & Signal Micro-Tests (CPU):** `5x12s` `AggNet` + `DINO-A` (`A47`), `0-12s` intro skip head on clean `PERS-01` (`A48`), `KRA` + `GemiRec` + Dual-Horizon (`A18`, `A37`), `MSAF`/`Opposing`/`CaIRec` (`A19`), `WaveScat` 1-32 Hz (`A33`), `TurboQuant` 3-bit + `LEMUR` (`A16`), `CAPE` onboarding + Slate IDS + `DIF`/`PUID` (`A51`).
4. **Encoder & Exotic Teacher Micro-Ablations (Colab A100, 2k-step `nano`):** Middle-block looped Conformer (`2610.40325`, `A12`), `Block AttnRes`/`DIFF V2`/chunk-parallel `Mamba-3` (`A15`, after 5m ONNX gate), `CIBM`/`RankUp`/`Bootleg`/action-free `jepa_surprise` (`A19`, `A35`), beat-aligned `MERIT` stem-swap (`A51`), plus targeted probes of **`WEALY` Whisper-decoder lyrics (`A31`, `hiphop_rnb`!)**, **`ACE-Step 1.5` DiT (`A17`, `electronic`)**, **`TAPE` FX DNA (`A32`)**, **`HeartCodec`/`HeartCLAP` (`A17`)**, and **`Music Flamingo` on 556 clean `PERS-01` skip pairs (`A17`)**.

### Wave 3: Full-Scale Synthesis & Re-Distillation Against the Bayes Boundary (Phase 8 Final)
1. **Widen Cultural Supervision (`B2` Wall):** Scale external ListenBrainz CF graph to **`200k+` users** (`DEQL` + `ASPIRE` multi-hop bandpass + `L^3AE` + signed `B_ij < -tau` hard negatives + MusicBrainz/Discogs label/scene tags).
2. **Re-Extract Winning Teachers Cleanly:** `48 kHz` stereo `88k` Opus (`2x15s` previews, `5x12s` chronological salience spread on full tracks), single-pass RMS / K-LUFS norm, `SCNet-XL`/`SubRoformer` stereo stems, `EP`/`ALF` unmuted tokens, using ONLY Wave-1/2 promoted teachers.
3. **Train Final `encoder_v2` (`base 115M` -> Cascading `nano 18M`) & Export Per-Channel `QInt8` ONNX:** Combine Wave-0 hygiene + Wave-1 `32 kHz` dual-res stereo frontend & loss stack + ONLY Wave-2 promoted architecture/objective winners (plus `AudioSphere` stereo spatial MAE `A39` now unblocked by stereo chunks!).
4. **Final Multi-Ruler Ship Verification:** Simultaneously clear every cleaned, leakage-free ruler (`bench_p6` 1k + macro-bucket + cap-feasible, strict 5-fold 0-play-artist, masked `ug1k`, `session_next_258`, clean `PERS-01` skip-veto, PU-clean `chrono/new`, `TRACE` stem counterfactual audit, `Broken-Q` gate audit, and zero-leakage personal ear-test).
