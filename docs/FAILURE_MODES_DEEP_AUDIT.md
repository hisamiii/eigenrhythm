# EigenRhythm End-to-End Failure-Mode Audit & 2026 Frontier Remedy Map

**Date:** 2026-12-13  
**Branch:** `research/failure-modes-deep-audit`  
**Audit Scope:** Full bottom-up empirical forensic audit across all subsystems of EigenRhythm (`bench_p6`, `bench_underground_1k`, `data/library.db`, `p6f_ear_test.json`, cached Stage-1/Stage-2 artifacts in `data/bench_p6/p6g_cache/`, `bench_1k_cache/`, `embeddings_v2/`, and the full `src/eigenrhythm/` codebase including `encoder_v1`, `unified_v3.py`, `setrank_v2.py`, `reranker_v1.py`, `external_lb_cf.py`, `chunks.py`, `bandit.py`, `recommend.py`, `session.py`, and `eval_suite.py`), strictly read-only on `data/`, 100% local CPU diagnostics, followed by a multi-hop 2026-frontier literature and open-source remedy search (tracing author groups and 2026 forward citations through December 2026).

---

## Executive Summary

Phase 6g pushed EigenRhythm's 1,000-user zero-leakage headline (`bench_p6`) to **`0.1614` Flagship (`cap=2`) / `0.1837` Peak (`MLP500`)** and **`0.2102`** on `bench_underground_1k`. However, a bottom-up empirical autopsy across **31,051 held-out test tracks (11,534 sticky `>= 3` plays)**, **10,247 `bench_p6` tracks**, **17,303 `bench_underground_1k` tracks**, **26,330 personal `library.db` items**, and cached model weights uncovers **11 systematic, empirically proven, fixable failure modes** that directly explain every remaining regression (Stage-2's `-27.3%` collapse on 5-fold 0-play-artist sticky discovery, Strict R6 regression `0.2850 -> 0.2629`, Coverage/Gini degradation `35.9% -> 32.4%`, `40.0%` known-artist leakage in the personal morning ear-test, `0.435` sub-random personal `chrono/new` AUC, `electronic` / `jazz_ambient_exp` bottlenecks, and `7.6x` inverted score calibration across history lengths).

### Master Failure-Mode & 2026 Frontier Remedy Matrix

| ID | Failure Mode (Layer) | Key Empirical Proof (Measured Locally) | Fixable vs Noise | Top 2026 Frontier Remedies | Priority |
|---|---|---|---|---|---|
| **FM-1** | **CF-Projector Transductive Memorization & Inductive Collapse** (Retrieval / Representation) | 2.7x NDCG collapse on strict 5-fold 0-play-artist (`0.1256 -> 0.0467`); 2.0x cross-artist CF-Nb `Rec@20` drop on 0-play R6 (`0.0491 -> 0.0252`); `cf_s` hard-whitened to `eff_rank = 511.0/512 (99.8%)`; 100% of negative `RDLAE` edges (`B_ij < 0`) clipped to 0 | Fixable (High) | **SEMCo** (`arXiv:2604.12990`, SIGIR '26) + **Sparse Multimodal Cold-Start** (`arXiv:2607.17184`, RecSys '26); **CSRv2** (`arXiv:2602.05735`, ICLR '26); **DEQL** (`arXiv:2603.07402`, ICLR '26) + **DualSpectralCF** (`arXiv:2608.10247`); **AnchorRec** (`arXiv:2603.12726`); **DIF** (`arXiv:2606.19658`) | **P0** |
| **FM-2** | **Disguised Popularity & Catalog-Multiplicity Leakage** (Stage-1 `P_eb` & `LOO` + Stage-2 `art_log_depth`) | `Spearman(x^T P_eb x, log1p(pop)) = -0.7269` (`cond = 98.5`, penalizing `electronic` & `jazz` hardest); `Spearman(catalog_artist_depth, LB_users) = +0.5762` (14x median pop gap); counterfactual `scale_preserve=True` cuts `bench_p6` `-0.0282` while lifting Long-Tail **`+16.9%`** (`0.0195 -> 0.0228`); dropping `P_eb` lifts Long-Tail **`+30.2%`** & Coverage **`+11.4 pts`** | Fixable (High) | **PopSteer** (WWW '26) & **S&P Top-K** (`arXiv:2509.10809`, NeurIPS '26); **Neural Nonlinear Shrinkage** (`arXiv:2601.15597`); **HERO** (`arXiv:2611.03272`); exposure-weighted background Gram `G_pop` (verified `+7.8%` LT, higher IPS) | **P0** |
| **FM-3** | **Stage-2 Modality Collapse (Pure-Audio Suppression), Train/Serve Skew & R6 Covariate Shift** (Reranking) | `47.19%` of all test tracks (`54.47%` sticky!) sit in Stage-1 Top-500 yet miss Top-20; `SetRankV2` actively **subtracts pure audio** (`corr(delta, mu_s) = -0.6372`, `mert_s = -0.3872`, `clap2_s = -0.3351`) & destroys **`-27.3%`** 5-fold 0-play-artist Sticky NDCG (`0.0502 -> 0.0365`); R6 reranker trains on 8,198 *seen* tracks, evals on 2,049 *0-play* tracks (`corr(total, transformer_delta) = -0.6738`); ISAB disables `same_art_bias` while `38.2%` of Top-20 positives sit at artist rank `>= 3` | Fixable (Critical) | **VLM2Rec** (`arXiv:2603.17450`, Weak-Modality Penalized Contrastive + Cross-Modal Topology Reg); **MAMEX** (`arXiv:2508.08042`) cold-aware MoE + CF modality dropout; **DFTopK** (`arXiv:2510.11472`, $O(n)$ diff Top-K); **SAGE** (`arXiv:2601.21452`); **DebiasFirst** (`arXiv:2604.03642`) / **InvariRank** (`arXiv:2604.27599`); cap-feasible within-user listwise loss | **P0** |
| **FM-4** | **Entity Resolution, Collab Fragmentation, Duplicate Remasters & Known-Artist Leakage** (Data / Catalog / Serving) | **`12/30` (`40.0%`)** of personal `p6f_ear_test` Top-30 (6/8 Top-8!) are known artists (`USAO`, `BlackY`, `Yooh`, `t+pazolite`, `MNK`, `MEGAREX`) + exact library duplicates; in `bench_p6`, 94 solo artists split across 140 collab IDs (`111/1000` users = `11.1%` collab leak, `17/1000` exact-audio duplicates, 130 dup `deezer_track_id`s); 45 remaster clusters (`med cf_s cos = 0.9999`) eat both `cap=2` slots in 3/5 user autopsies; 23 fake/spam (`GTAVI`, `Obejrzano:`) titles | Fixable (Critical) | **Unified Music Identification for Tracks & Versions** (`arXiv:2608.19919`, ISMIR '26, MTG-UPF/Sony AI CLEWS cliques); atomic multi-artist MusicBrainz credit sets; Bandcamp subdomain + `source_seed` + acoustic cosine `> 0.96` dedup gates | **P0** |
| **FM-5** | **Audio Representation & Chunking Pathologies (Preview-vs-Full Shift, Hubness/Antihubs, Instrumental/Jazz/Electronic Bottleneck)** (Audio) | `chunks.py` 50%-overlapping 30s preview crops cut `inter_chunk_dyn_std` by **-38%** (`0.0476 -> 0.0294`); linear probe on `MuLan std` separates full vs preview at **`0.7680` AUC** (`0.9090` mean); `stems_w` `k10_skew = 13.08 (max_hub=341)`, `omar_w` has **`1,013` antihubs (`9.9%` invisible)**; `electronic` is `37.3%` instrumental (`R@200=0.2902`); UG1K `jazz_ambient_exp` is **3x worse** than metal (`0.1098` vs `0.3285`) | Fixable (High) | **SongFormer** (`arXiv:2510.02797`, short+long SSL + learned source/duration token); **What Makes a Good Layer?** (`arXiv:2608.14819`, ISMIR '26, MTG-UPF); **DBSN** (`arXiv:2508.02538`) & **THOT** (`arXiv:2611.27951`, Nov '26) & `arXiv:2605.26575`; **UMMEC** (`arXiv:2503.22193`); **LOEV** selective equivariance | **P1** |
| **FM-6** | **Multi-Interest Minority Drowning, Cross-Genre CF Bridges & Temporal Taste Drift** (User Modeling) | `568` (`1.83%`) missed tracks drowned by global Ridge (rescued by local top-3); `1,443` (`4.65%`) cross-genre bridges rescued by warm `EASE^R`; personal `chrono/new` AUC = **`0.435`** (< 0.50!) due to post-cutoff drift (`Blue Stahli`, `Skrillex`) vs 73.9% unplayed J-core negatives; `session_next_258` drops **-30.3%** under artist-coherence (`0.1722 -> 0.1200`) | Partially Fixable (High) | **Kernel Ridge Attention (KRA)** (`arXiv:2611.23896`, Nov '26, recursive ridge + Ornstein-Uhlenbeck forgetting); **GemiRec** + **SIGIR '26 Diffusion Multi-Interest Distillation**; **TimeMM** (`arXiv:2604.26247`); **TTA-GREC** / Retrieval-Augmented TTA ('26); **GSPRec** (`arXiv:2505.11552`) multi-hop bandpass bridges | **P1** |
| **FM-7** | **Inverted Cross-User Score Calibration** (Calibration) | Per-user `zscore_rows` inverts confidence across history length: `light 25-40` `top1_z = +6.57 -> 7.5% P@1` vs `heavy 201+` `top1_z = +4.31 -> 57.2% P@1` (**7.6x higher precision at 2.26 sigma lower z!**), though within light users `Spearman(top1_z, Hit@20) = +0.3365 (p=2.76e-10)` | Fixable (Med-High) | **Split/Multi-Variable Conformal Prediction (MCP)** & **Soft-Elo** (NeurIPS '25/'26); **ACE** (ACL '26); length/entropy-conditioned Platt scaling + exact Bayesian Ridge posterior variance `sqrt(x^T A^{-1} x)` | **P1** |
| **FM-8** | **Serving Bandit & Online Feedback Pathologies** (`bandit.py`, `recommend.py`) | Independent per-item arms (`post_mu = mu + alpha - beta`) with zero cross-item skip transfer, unbounded positive drift pinning replays, `n_shown`/`last_shown` written by `mark_shown()` but **never read** in `rank_bucket()` (no fatigue!), and `p6g` closed-form Ridge lacks ensemble `sigma` | Fixable (Med-High) | Exact closed-form **EB-Ridge LinTS** (`w ~ N(w_hat, nu^2 A^{-1})` + rank-1 Sherman-Morrison online updates); **FGTS-VA** (Variance-Aware Feel-Good TS); **MOL-TS** (Multi-Objective Linear TS); **Exposure-Aware Linear Cascading Bandits** ('25/'26) + **Spotify KL-Calibrated Slate Bandits** | **P1** |
| **FM-9** | **Greedy `cap=2` Post-Processing & Slate Suboptimality** (Post-Processing) | Greedy hard `cap=2` evicts `>= 1` true hit for **`317/1000` (`31.7%`)** users (`1,138` hits, `629` sticky); `94.5%` of users have `> 2` tracks of one artist in Top-20; `rank_bucket()` lacks acoustic diversity or remaster dedup; soft artist-decay (`pen=0.35`) adds `+2.62` unique artists (`15.08 -> 17.70`) for only `-0.0042` NDCG | Fixable (Med) | **DRO for Recommendation Selection** (`arXiv:2603.22090`, Mar '26); fast greedy MAP **DPP** + soft artist diminishing returns + acoustic near-dup suppression | **P2** |
| **FM-10** | **Phase 7 `encoder_v1` Pre-Flight Distillation Flaws** (`encoder_v1/distill.py`) | `Stage2SigLIPTasteLoss` sums `loss_pos.mean() + loss_neg.mean()` (shifts optimal logit bias by `+log(B) = +5.95` at `B=384`, ignores `B_ij < 0`); `mrl_siglip_loss` shares 1 `(scale, bias)` across `d=64, 128, 256` despite 4x cosine variance gap; Stage 1 lacks duration/source conditioning | Fixable Pre-GPU (High) | Per-prefix `(scale_d, bias_d)` + standard normalized **SigLIP 2** (`arXiv:2502.14786`) or **CSRv2** (`arXiv:2602.05735`) + **SEMCo** $\alpha$-entmax; **C-RADIOv4 / RADIOv2.5** (`arXiv:2412.07679`); **SongFormer** source token (`arXiv:2510.02797`) | **P0 (Pre-Phase 7)** |
| **FM-11** | **Evaluation Traps, Silent Metric Bugs & Runtime Pitfalls** (Eval / Infra) | `201+` users (`16.6%`) drive **`43.8%`** of headline 1k NDCG@20; `IDCG@20` ignores `cap=2` feasibility (`eval_uid=827`: `AUC=0.989, NDCG_unc=1.000 -> cap2=0.232`); `68.9%` of R6 tracks have *seen* artists; personal `artist/sticky` has `n=20` (**3 negatives!**); `phase6g.py:517` logs `0.0` via wrong key `top20_skip_rate` vs `skip_supp@20`; batched `torch.linalg.solve` hits MKL `SLASWP` error on Zen 5 | Fixable (High) | Macro-bucket-equalized headline NDCG; cap-feasible `IDCG@20`; mandatory 5-fold 0-play-artist + UG1K gate; fix `phase6g.py:517` key; switch SPD Ridge solves to batched `torch.cholesky_solve` | **P1** |

---

## Section 1: Global Root-Cause Error Decomposition & Irreducible Noise Floor

Before dissecting individual failure modes, we decompose **every single one of the 31,051 held-out unseen-artist test tracks** across all 1,000 stratified `bench_p6` evaluation users (`11,534` sticky `>= 3` plays, `19,517` 1-2 play tracks) into **7 mutually exclusive, empirically measured buckets** comparing `p6g` Stage-1 (`EB-Ridge + Depth-Shrunk LOO`), Pure Audio (`MuLan + CLAP2-L` isotropic Ridge, zero CF/zero `P_eb`), Local Top-3 MaxSim in `cf_s`, and 40,956-user warm `EASE^R` (`L2=150`):

| Mutually Exclusive Outcome Bucket (31,051 Held-Out Test Tracks, `n=1,000` Users) | All Test Tracks (`n=31,051`) | Share | Sticky `>= 3` Plays (`n=11,534`) | Sticky Share | Root Cause Classification |
|---|---:|---:|---:|---:|---|
| **1. Hit in Stage-1 Top-20 (`cap=2`)** | 2,166 | 6.98% | 1,071 | 9.29% | Success |
| **2. Evicted from Top-20 by Greedy `cap=2`** | 1,138 | **3.66%** | 629 | **5.45%** | **Fixable (FM-9 / FM-11):** Post-processing + cap-unaware training (`317/1,000` users affected!) |
| **3. Inside Stage-1 Top-500, Missed Top-20** | 14,652 | **47.19%** | 6,283 | **54.47%** | **Fixable (FM-2 / FM-3):** Massive Stage-2 reranking headroom (currently capturing only 24.6% of Top-500 Oracle!) |
| **4. Missed Top-500, Rescued by Local Top-3 (`<200`)** | 568 | **1.83%** | 165 | 1.43% | **Fixable (FM-6):** Minority taste cluster drowned by single global linear Ridge vector |
| **5. Missed Top-500, Rescued by Pure Audio (`<200`)** | 258 | **0.83%** | 89 | 0.77% | **Fixable (FM-1 / FM-2):** CF projector / `P_eb` suppression of pure acoustic match |
| **6. Missed Top-500, Rescued by Warm `EASE^R` (`<200`)** | 1,443 | **4.65%** | 494 | **4.28%** | **Fixable (FM-1 / FM-6):** Acoustically disconnected cross-genre CF bridges (requires wider CF/multi-hop/metadata supervision) |
| **7. Missed by ALL Models (Stage-1, Local, Pure Audio, AND 40k `EASE^R`)** | 10,826 | **34.87%** | 2,803 | **24.30%** | **Largely Irreducible Label Noise / Unpredictable Long-Tail Variance** |

### Separating Fixable Failure Modes from Irreducible Noise

1. **Irreducible Label / Eval Noise Floor (`~24.3%` sticky, `~34.9%` all-track, `~41.1%` 1-2 play tracks):** Over 41% of 1-2 play held-out scrobbles cannot be recovered in Top-200/500 by *any* audio encoder, local neighbor, OR warm 40,956-user `EASE^R`. On sticky `>= 3` plays, this unexplainable floor drops sharply to **`24.30%`**, proving that a large share of single-play ListenBrainz misses is genuinely unpredictable listening noise (autoplay, shared links, curiosity listens, mood spikes).
2. **Total Empirically Fixable Headroom (`58.16%` of all test tracks, `66.40%` of all sticky discoveries):** Nearly **two-thirds (`66.4%`)** of all genuinely sticky unseen-artist discoveries that miss Top-20 (`cap=2`) are ALREADY proven recoverable by signals present inside our stack (`54.47%` already sitting inside Stage-1 Top-500, `5.45%` evicted by greedy `cap=2`, `4.28%` recoverable via better CF bridges, `1.43%` drowned minority clusters, and `0.77%` suppressed pure-audio matches).

---

## Section 2: Deep Forensic Analysis of All 11 Failure Modes & 2026 Frontier Remedies

---

### FM-1: Transductive Memorization & Inductive Collapse of the Audio-to-CF Projector

#### 1. Empirical Evidence & Root Cause
While EigenRhythm's `AttentiveStatsCFProjector` (`src/eigenrhythm/model/unified_v3.py:141-372`) consumes strictly audio embeddings at inference time, **it is severely overfitting transductively to the 10,247 seen training tracks / 3,956 seen artists** rather than generalizing inductively to brand-new artists:

- **2.7x Collapse on Truly 0-Play Artists (Strict 5-Fold Audit, 258 users, `results_p6g.json`):**
  - Seen-artist CF training (`p6g_flagship_cap2_discovery`): Cold NDCG@20 = **`0.1256`**, Peak = **`0.1585`**.
  - Strict 5-fold 0-play-artist (held-out artists stripped before CF projector fit): Cold NDCG@20 collapses to **`0.0467` Flagship** (`-62.8%`) and **`0.0520` Peak** (`-67.2%`), barely above zero-CF `Pure Audio` (`0.0492` on 1k)!
- **2.0x Cross-Artist CF Neighbor Collapse on 0-Play R6 Tracks (`projectors_1k.npz`):**
  Evaluating cross-artist PPMI co-listening neighbor recovery (`n=688..780` tracks with `>=15` ListenBrainz users, strictly excluding same-artist neighbors):
  - `CF-Proj R6` on **SEEN tracks**: Cross-Artist CF-Nb `Rec@20 = 0.0491`, `AUC = 0.6294`.
  - `CF-Proj R6` on **0-play R6 tracks (artist still in train, 68.9% of R6)**: `Rec@20 = 0.0252` (**-48.7% drop!**), `AUC = 0.5950`.
  - `CF-Proj R6` on **0-play R6 tracks (artist completely unseen, 31.1% of R6)**: `AUC = 0.6169`: **STRICTLY WORSE than frozen Pure MuLan (`0.6451`) and frozen Pure CLAP2-L (`0.7426`)**!
- **Out-of-Domain Personal Library Collapse (`data/p6f_ear_test.json`):** On the user's personal library (`library.db`, dominated by niche J-core / doujin rhythm-game artists largely absent from `bench_p6`'s 10k ListenBrainz pool), zero-CF `p6f-pure-audio` beats `p6f-v3-eb` on `chrono/all` (**`0.4183` vs `0.3394`**, `+0.0789`), `artist/local` (**`0.4298` vs `0.3308`**, `+0.0990`), and `veto/skip supp@20` (**`0.9000` vs `0.8000`**).
- **Three Concrete Mathematical Causes in the Code:**
  1. **Massive Overparameterization vs Catalog Size (`unified_v3.py:186-201`):** `AttentiveStatsCFProjector` concatenates `stats (1536-d)` + all raw whitened views (`~2300-d`) into a `~3836 -> 512 -> 512 -> 384` MLP (**~2.5M parameters**) trained for 900 steps on only **10,247 tracks (3,956 artists)**. A 2.5M-param MLP memorizes exact track/artist fingerprints from 2300-d input vectors to match seen RDLAE pairs, creating a sharp transductive-vs-inductive cliff.
  2. **Noise-Amplifying Flat Whitening (`eff_rank = 511.0 / 512 = 99.8%`):** Measuring the SVD spectrum of `cf_c2_main_s`, `cf_c2_r6_s`, and `fold5_proj_c2_f0` shows `eff_rank = 511.0..511.2 / 512` (`top10_var = 2.3%`, pure white-noise spectrum!). Aggressive `PCAWhitener(power=0.5, lam=0.002)` stretches the bottom ~300 noise dimensions of the 384-d/512-d projection up to the same norm as the top semantic dimensions, destroying inductive SNR (`pos_cos = 0.0212`).
  3. **100% Discarded Negative `RDLAE` Edges (`external_lb_cf.py:936`):** `B_sym = np.maximum(0.5 * (B_mat + B_mat.T), 0.0)` clips every negative conditional correlation `B_ij < 0` to zero! In `EASE^R`/`RDLAE`, negative precision entries encode **hard negative boundaries** (acoustically similar tracks listeners systematically separate, e.g., mainstream pop-rap vs underground abstract hip-hop). Throwing them away forces contrastive training to rely purely on easy random in-batch negatives.

#### 2. 2026 Frontier Remedies
- **Sparse Content-Based Cold-Start Alignment: `SEMCo` (Meehan & Pauwels, SIGIR 2026, `arXiv:2604.12990`) & Its RecSys 2026 Successor (`arXiv:2607.17184`):** From Queen Mary University of London's MIR group (same group as `ACARec`, `arXiv:2604.07090`). Instead of forcing a high-capacity MLP to memorize a dense cross-space CF mapping, **SEMCo** uses a sparse $\alpha$-entmax generalization of sampled softmax directly over item-item content similarities to **zero out gradients on uninformative easy negatives**, dramatically sharpening inductive cold-item boundaries. Their July 2026 RecSys follow-up (*Learning Sparse Representations of Multimodal Content for Enhanced Cold Item Recommendation*, `arXiv:2607.17184`) introduces a linear-attention-grounded pre-sparsification activation producing sparse cold embeddings that beat dense vectors on both cold-start NDCG and storage.
- **Ultra-Sparse Progressive Coding: `CSRv2` (ICLR 2026, `arXiv:2602.05735`, successor to ICML '25 `CSR`, `arXiv:2503.01776`):** Replaces flat-whitened dense projections (`eff_rank=99.8%`) with progressive $k$-annealing sparse autoencoding over frozen audio backbones, eliminating dead dimensions while acting as a strong inductive regularizer that prevents track memorization.
- **Anchored Indirect Alignment: `AnchorRec` (`arXiv:2603.12726`, Mar 2026):** Rather than overwriting native acoustic geometry in a single fused space (which collapses on out-of-domain personal tracks), performs indirect anchor-based alignment in a lightweight bottleneck projection domain, keeping native acoustic subspaces intact.
- **Signed Negative-Edge & Generalized LAE Supervision: `DEQL` (Guo et al., ICLR 2026, `arXiv:2603.07402`) + `DualSpectralCF` (Yang, Aug 2026, `arXiv:2608.10247`) + `SDCGCL` (NeurIPS):**
  - Replace standard `EDLAE`/`RDLAE` ($b=0$ restriction) with **DEQL**'s Miller-inverse closed-form solution unlocking $b > 0$ for stronger sparse collaborative reconstruction.
  - Stop clipping `B_ij < 0` in `external_lb_cf.py:936`! Retain the most negative conditional precision pairs (`B_ij < -tau`) as **explicit hard negatives** in the contrastive projector loss (inspired by `DualSpectralCF`'s sign-aware spectral filtering and `SDCGCL`'s signed dual-channel contrast), AND add artist-held-out **group cross-validation early stopping** (stopping projector training strictly on held-out-artist validation AUC, shrinking projector hidden bottleneck + strong weight decay / LoRA-style low-rank residual `rank <= 64`!).
- **Confidence-Weighted Cold Denoising: `DIF` (Chen et al., Kuaishou, Jun 2026, `arXiv:2606.19658`):** Uses content-similar warm items to synthesize confidence-weighted pseudo-targets for sparse/underground tracks, weighting training loss by relative-entropy uncertainty so sparse 2-user ListenBrainz tracks don't inject noisy memorization gradients.
- **Multi-Hop Bandpass Graph Targets: `GSPRec` (Rabiah & McAuley, `arXiv:2505.11552`) & `ASPIRE` (He et al., Apr 2026, `arXiv:2604.22549`):** Replace single-hop `B_sym` SVD with multi-hop diffused bandpass spectral targets (`ASPIRE` prevents low-frequency popularity explosion via bi-level filter learning), giving audio encoders the 2-hop scene structure needed to bridge sparse underground artists.

---

### FM-2: Disguised Popularity & Catalog-Multiplicity Leakage in Stage-1 (`P_eb`, `LOO`) and Stage-2 (`art_log_depth`)

#### 1. Empirical Evidence & Root Cause
Our bottom-up audit exposed **two hidden popularity shortcuts** masquerading as pure audio-only improvements in Phase 6g:

1. **EB-Ridge Precision Matrix `P_eb` Popularity & Genre Bias (`precs_1k_train40k.npz`, `external_lb_cf.py:996-1053`):**
   - `P_eb[cf_s]` has eigenvalue range `[0.0259, 2.5532]` (**condition number `98.5`**; `P_eb[cf_m]` has **`cond = 120.1`**).
   - Computing the exact directional regularization penalty $q_i = x_i^\top P_{\text{eb}} x_i$ for all 10,247 tracks reveals an extraordinary **`Spearman(x^T P_eb x, log1p(ext_lb_40k_users)) = -0.7269`** (`-0.7135` on `cf_m`)!
   - By macro-genre, `P_eb` imposes the **heaviest shrinkage** on `electronic` (`1.0416`) and `jazz_classical_world` (`1.0271`) and the **lightest shrinkage** on `metal_punk` (`0.9552`) and `pop` (`0.9600`).
   - **Why:** `fit_external_taste_precision` computes `LedoitWolf(assume_centered=False)` on raw, un-debiased user centroids `T = normalize(X @ emb)` from `ext_lb_train_40k`, where mainstream listeners outnumber niche listeners by >10x. Consequently, `Sigma_taste` concentrates variance along mainstream pop/metal directions, so `Sigma_taste^{-1}` gives mainstream directions a **~98x smaller regularization penalty** than obscure/electronic/jazz directions!
   - **Counterfactual Proof (1,000 Held-Out Users, `cf_s` only):**

     | Stage-1 `cf_s` Variant (`n=1,000` Users) | Cold NDCG@20 (`cap=2`) | Peak (`None`) | IPS Cold | Long-Tail NDCG@20 | Coverage@20 | Gini@20 |
     |---|---:|---:|---:|---:|---:|---:|
     | Current `P_eb` (`cond = 98.5, G_unif`) | 0.1389 | 0.1511 | 0.0833 | 0.0192 | 32.5% | 0.8791 |
     | Power-damped `P_eb^0.5` (`cond = 9.9`) | 0.1379 | 0.1500 | 0.0829 | **0.0201** (`+4.7%`) | **33.5%** | 0.8765 |
     | **Pop-weighted Background Gram `G_pop`** | 0.1380 | 0.1499 | **0.0837** | **0.0207** (`+7.8%`) | **33.0%** | 0.8763 |
     | **Isotropic Ridge (`eb_mix = 0`, no `P_eb`)** | 0.1293 | 0.1407 | 0.0814 | **0.0250** (**`+30.2%`**) | **43.9%** (**`+11.4 pts`**) | **0.8173** (`-0.062`) |

2. **Catalog Artist Depth = Disguised Popularity Shortcut (`Spearman rho = +0.5762, p = 0.0`):**
   - In `bench_p6`, catalog construction sampled more tracks from popular artists:
     - `depth = 1` (`2,854` tracks): median LB users = **27.0** (mean `116.8`).
     - `depth = 2` (`1,002` tracks): median = **87.5**.
     - `depth = 3..5` (`1,173` tracks): median = **198.0**.
     - `depth = 6..10` (`883` tracks): median = **314.0**.
     - `depth = 11..100` (`3,879` tracks): median = **378.0** (**14.0x higher median popularity than single-track artists!**).
   - **Smoking-Gun Counterfactual on `scale_preserve=False` (`phase6g.py:163`, `unified_v3.py:474`):** Phase 6g sets `artist_coherence_scale_preserve=False`, computing `tz + beta_eff(n) * az` where `beta_eff(0) = 0` and `beta_eff(20) = 0.55`. Deep mainstream artists thus get a **`~1.4x` wider score std** than 1-track underground artists, systematically inflating their Top-20 right tail! Flipping ONLY `scale_preserve=False -> True` on the exact same Stage-1 weights drops `bench_p6` headline `cap=2` NDCG by **`-0.0282` (`0.1518 -> 0.1236`)** while **LIFTING Long-Tail NDCG@20 by `+16.9%` (`0.0195 -> 0.0228`)**! That proves almost the entire `+0.0270` "depth-shrunk LOO" jump in Phase 6g was **variance-inflation popularity leakage**!
   - **Independent Confirmation on `bench_underground_1k`:** Where artist depth is decorrelated (`rho = +0.1411`, `57.0%` single-track artists, mean `1.43` tracks/artist), adding `+art_coh` to Pure Audio **HURT** NDCG@20 (`0.1440 -> 0.1404`)!
   - **Stage-2 Amplification:** `SetRankV2` receives `art_log_depth` (its **#5 most salient feature**, `corr(SetRank - Stage1, art_log_depth) = +0.1561`) and `art_topk_freq` (`corr(logit) = +0.2415`), explaining why Phase 6g regressed Coverage@20 (`35.9% -> 32.4%`), Gini@20 (`0.8544 -> 0.8764`), Novelty@20 (`6.22 -> 5.84`), and Strict R6 (`0.2850 -> 0.2629`)!

#### 2. 2026 Frontier Remedies
- **Mechanistic Popularity-Neuron Orthogonalization: `PopSteer` (Ahmadov & Mansoury, WWW 2026, successor to RecSys '25 `arXiv:2508.17297`) & `S&P Top-K` (Bărbălau et al., NeurIPS 2026, `arXiv:2509.10809`):** Train a lightweight post-hoc Sparse Autoencoder (SAE) over `cf_s` / Stage-2 hidden activations, probe synthetic popular-vs-obscure user profiles to isolate monosemantic popularity neurons (`PopSteer`), and apply **`S&P Top-K`'s encoder-centric orthogonal projection** directly in embedding space to zero out the popularity subspace at test time with a tunable discovery slider (zero retraining!).
- **Propensity-Debiased & Nonlinear Precision Shrinkage: `Neural Nonlinear Shrinkage` (Yang et al., Jan 2026, `arXiv:2601.15597`) + `Propensity-Weighted LAE` (`arXiv:2512.20896`):**
  1. Estimate `Sigma_taste` from **IPS/sigmoid-propensity-weighted** external user vectors (and genre-cluster-balanced users via `e-means`!) instead of raw mainstream-dominated `X[valid]`.
  2. Replace raw `cov^{-1}` (`cond = 98.5`) with **power-damped / learned nonlinear eigenvalue shrinkage** (`cond <= 10`) AND replace uniform `G_all` with **exposure/popularity-weighted background Gram `G_pop`** (which already beat baseline on both IPS `0.0837` and Long-Tail `+7.8%` in our counterfactual!).
  3. Enforce `scale_preserve=True` (variance-normalized LOO: `(tz + beta_eff * az) / sqrt(1 + beta_eff^2 + 2*beta_eff*rho_ta)`) and **ban `art_log_depth` / raw `art_topk_freq`** from discovery Stage-2 features (replacing them with depth-invariant artist coherence normalized within artist-depth strata).
- **Head/Tail Heterogeneous Distillation: `HERO` (Yi et al., Nov 2026, `arXiv:2611.03272`):** Train separate popularity-stratified head and tail teachers/experts and route samples dynamically so tail/underground genres (`electronic`, `jazz_ambient_exp`) are never drowned by head-user covariance.

---

### FM-3: Stage-2 Modality Collapse (Pure-Audio Suppression), Train/Serve Skew & R6 Covariate Shift

#### 1. Empirical Evidence & Root Cause
Stage-1 already places **`47.19%`** of all test tracks (`14,652/31,051`) and **`54.47%`** of all sticky tracks (`6,283/11,534`) into Top-500 (`Hit@500 = 96.0%`, Oracle Top-500 = **`0.7328` Peak / `0.6573` cap=2**). Yet Stage-2 (`MLP500` / `SetRankV2`) adds only `+0.0102` Peak / `+0.0133` cap=2 (capturing just **24.6%-30.8%** of Oracle headroom) AND **actively degrades** every cold-start and out-of-domain benchmark. Forensic inspection of `setrank_v2b_art_main.pt`, `setrank_v2b_art_r6.pt`, `phase6g.py`, and `setrank_v2.py` exposes **four exact bugs/pathologies**:

1. **Collaborative-Shortcut Modality Collapse (Active Subtraction of Pure Audio!):**
   Measuring correlations of `SetRankV2` score deltas (`z(SetRank_logit) - stage1_z`) across 500 users x 500 candidates (`250,000` scored items):
   - `mu_s_ridge_z` (`MuQ-MuLan`): `corr(SetRank_logit) = -0.1404` (**NEGATIVE!**), **`corr(SetRank - Stage1) = -0.6372`**!
   - `mert_s_ridge_z` (`MERT-v1-330M`): `corr(SetRank_logit) = -0.0138`, **`corr(SetRank - Stage1) = -0.3872`**!
   - `clap2_s_ridge_z` (`CLAP2-L`): `corr(SetRank_logit) = +0.0018`, **`corr(SetRank - Stage1) = -0.3351`**!
   - Meanwhile `cf_s_ridge_z` has `corr(logit) = +0.6766` and `art_log_depth` has `corr(SetRank - Stage1) = +0.1561`!
   - **Why:** Because Stage-2 trains exclusively on **in-catalog seen tracks** where `cf_s` memorized the 40k RDLAE graph, any candidate that entered Top-500 via pure audio instead of `cf_s` is statistically less likely to be a seen-graph ListenBrainz hit. Stage-2 therefore learns to **actively penalize pure audio**! On truly 0-play artists (5-fold audit), this **destroys `-27.3%` of Sticky Adoption NDCG@20 (`0.0502 -> 0.0365`)** and cuts Cold NDCG@20 from `0.0515 -> 0.0467`!
2. **R6 In-Play-Train vs 0-Play-Eval Covariate Shift (`phase6g.py:345, 956, 970`):**
   - `setrank_tr_v2_r6_4000_k500.npz` builds Top-500 training candidates from `~held_r6` (**8,198 SEEN tracks** whose `cf_s` embeddings were trained on the 40k graph; Top-500 = top 6.1% of pool).
   - At R6 evaluation (`phase6g.py:970`), Top-500 is drawn from `held_r6` (**2,049 0-PLAY tracks** whose `cf_s` is inductive/2x weaker; Top-500 = top 24.4% of pool!).
   - **Measured Result:** `setrank_v2b_art_r6` peaks at **Epoch 1** and immediately overfits; its transformer delta has **`corr(total, transformer_delta) = -0.6738`** (literally fighting the linear skip!), and BOTH `MLP500` (`0.2629`) and `SetRankV2` (`0.2684`) regress vs old `p6f` (`0.2850`).
3. **Stage-1 Train/Serve Feature Definition Skew (`phase6g.py:130-140` vs `315-321`):**
   - `_build_setrank_dataset_chunked` computes training `base_sc` and Top-500 pools using **100% Ridge only** (silently dropping all 12% CSLS views and `mu_m`!), whereas eval-time Stage-1 (`make_p6g_stage1_specs`) includes `12% CSLS` across 7 views + `mu_m`.
4. **Diversity-Blind Training + Disabled `same_art_bias` + Global-BCE Activity Distortion (`setrank_v2.py:607, 703`):**
   - `self.use_artist_bias = bool(use_artist_bias) and (self.n_inducing <= 0)` silently disables same-artist cross-candidate attention whenever ISAB (`n_inducing=16`) is enabled!
   - `94.5%` (`1,418/1,500`) of training users have `> 2` tracks of one artist in Stage-1 Top-20, and **`38.2%` (`1,263/3,307`)** of Top-20 positives sit at within-artist rank `>= 3`: unconstrained `ListNet + LambdaRank` wastes ~38% of its Top-20 gradient ordering 3rd/4th/5th tracks of one artist that `cap=2` immediately discards!
   - The `bce_weight = 0.20` pointwise BCE term forces the model to predict user-level base rates (which vary 16x between light and super-heavy users), making user-constant scalars `u_log_len` (`d = +1.3358`), `u_entropy` (`d = +1.0176`), and `gate_len_cf` (**#1 gradient saliency `0.0697`**) dominate capacity without helping within-user ranking!

#### 2. 2026 Frontier Remedies
- **Anti-Modality-Collapse Regularization: `VLM2Rec` (Kim et al., Mar 2026, `arXiv:2603.17450`) & `MAMEX` (CIKM 2025, `arXiv:2508.08042`):**
  - Apply **Cold-Start Modality Dropout** during Stage-2 training: on 30-40% of training users (or via **Out-of-Fold Artist-Held-Out `cf_s` embeddings**!), replace memorized `cf_s` with inductive 5-fold-OOF `cf_s` (or mask `cf_s` features), forcing Stage-2 to learn positive weights for `MuLan`/`CLAP2-L`/`MERT` and completely eliminating the R6 in-play-vs-0-play covariate shift!
  - Adopt `VLM2Rec`'s **Weak-Modality Penalized Contrastive / Auxiliary Head** + **Cross-Modal Relational Topology Regularization** and `MAMEX`'s **Cold-Aware Adaptive MoE Gating** (gating `cf_s` vs pure-audio experts by an item's out-of-distribution / CF-density uncertainty!).
- **Differentiable Cap-Aware & Diversity-Aware Listwise Optimization: `DFTopK` (Zhu et al., `arXiv:2510.11472`) + `SAGE` (Xie et al., Jan 2026, `arXiv:2601.21452`) + `PR-entmax` (2026):**
  - Replace unconstrained `ListNet + LambdaRank + global BCE` with (a) **within-user-only** ranking loss (drop unnormalized global BCE, or condition BCE offset on `u_log_len` separately), (b) **artist-cap-feasible LambdaRank** (computing `delta-NDCG` on the `cap=2` feasible slate so 3rd+ tracks of an artist receive zero positive Top-20 gradient!), and (c) **`DFTopK`'s $O(n)$ closed-form differentiable Top-K** coupled with **`SAGE`'s entropy-aware diversity penalty and asymmetric cold-start boost**.
  - Re-enable explicit same-artist cross-candidate interaction via **sparse banded/block same-artist attention** (`O(K * avg_art_count)` instead of `O(K^2)`, preserving ISAB speed while restoring artist competition!) and apply **KDD 2026 Transformer Popularity-Bias Scaling Regularization** + **`DebiasFirst` (`arXiv:2604.03642`) / `InvariRank` (`arXiv:2604.27599`)** position-invariant listwise calibration (removing redundant `stage1_rank_pct` positional anchoring!).
  - Fix the Stage-1 train/serve skew by generating Stage-2 training pools with the **exact** serving Stage-1 scorer (including CSLS + `mu_m`).

---

### FM-4: Entity Resolution, Collaboration Fragmentation, Duplicate Remasters & Known-Artist Leakage

#### 1. Empirical Evidence & Root Cause
This is the **single highest-visibility user-facing defect** in personal serving AND a silent **11.1% contamination trap** in offline benchmarks:

- **Personal Production Ear-Test Contamination (`data/p6f_ear_test.json`, `data/library.db`):**
  - **`12 / 30` (`40.0%`)** of the flagship "strictly unseen-artist" recommendations: and **`6 / 8` (`75.0%`)** of the Top-8!: are **already-known favorite artists** leaking past `HeardIndex`:
    - `#1 Discography of usao - b b k k b k k usao remix game edition` (`source_seed: mb-bandcamp:usao`, `usao.bandcamp.com`)
    - `#2 SUPERNOVA - SONIC BOOM` (`mb-bandcamp:usao`: album title *SUPERNOVA* misparsed as artist!)
    - `#4 SURV!VOR - LAMIA (Long Version)` & `#6 SURV!VOR - 蒼鷺之火` (`blackysbeatfloor.bandcamp.com`: BlackY's album misparsed as artist!)
    - `#5 SUPERNOVA - Onslaught` (`usao.bandcamp.com`: **EXACT duplicate of `USAO - Onslaught` already in library**, matching seed cos `0.92`!)
    - `#7 MNFK025 - Revoluntion BeatZ(Album Sample)` (`soundcloud.com/massive-new-krew`: album crossfade sample of known artist Massive New Krew!)
    - `#8 Discography of usao - liberate` (**EXACT duplicate of `USAO - Liberate` already in library!**)
    - `#13 Discography of yoohsic-roomz - epistula noctis` & `#24 holy knight` (`mb-bandcamp:yooh`)
    - `#18 REIMEI My WORLD - Forsaken Tale (ver.RMW)` & `#22 Paranoid Arc` (`tpazolite.bandcamp.com`: t+pazolite!)
    - `#30 MEGAREX (Tracks) - MRX-039 VK2 XFD` (`soundcloud.com/megarex-2`: crossfade digest!)
  - Across `library.db` candidates: `68` dirty `"Discography of / | Bandcamp"` artist strings and `11` explicit `XFD / Crossfade / Album Sample` digests remain unfiltered (even after Signal Audit #14 patched future ingestion, existing DB rows and Bandcamp album-as-artist pages still leak).
- **`bench_p6` Collaboration Fragmentation & Exact-Audio Unseen-Artist Leakage:**
  - `norm_artist()` strips punctuation/commas without splitting multi-artist credits, turning `Kendrick Lamar, SZA` into a distinct artist string `'kendrick lamar sza'`. **94 solo artists** are split across **140 collab track instances** (`Kendrick Lamar` alone fragments into **12 distinct artist IDs**; `Tyler, The Creator` into **6**; `Bring Me The Horizon` into **6**).
  - **`130` identical `deezer_track_id`s** are shared by **`270` `catalog_tracks` rows** (`89` same-artist, **`41` different-artist!**); `161` track pairs have `CLAP2 cos > 0.999` (`44` diff-artist!).
  - **Impact on 1,000-User Unseen-Artist Eval:** **`111 / 1,000` (`11.1%`)** users have shared-collab-artist leaks (`855 / 31,051 = 2.75%` test tracks), and **`17 / 1,000` (`1.7%`)** have **exact identical audio** in BOTH train and "unseen-artist" test! Concrete examples:
    - `eval_uid=351`: `TRAIN: Ke$ha - Tik Tok` vs `TEST(unseen): Kesha - TiK ToK`
    - `eval_uid=734`: `TRAIN: Kanye West, Pusha T - Runaway` vs `TEST(unseen): Kanye West - Runaway`
    - `eval_uid=840`: `TRAIN: Kendrick Lamar, SZA - All The Stars` vs `TEST(unseen): Kendrick Lamar - All the Stars (with SZA)`
- **Remaster Slot-Wasting & Catalog Spam (`bench_p6`):**
  - **45 same-artist remaster/edition clusters** (`90` tracks, median `cf_s cos = 0.9999`, `95.6% > 0.80`) systematically consume **both `cap=2` artist slots** for the identical song! Observed directly in **3 of 5** random user autopsies:
    - `eval_uid=874`: `#1 New Order - Bizarre Love Triangle` + `#4 New Order - Bizarre Love Triangle - 2024 Digital Master`
    - `eval_uid=944`: `#3 David Bowie - Starman` + `#4 David Bowie - Starman - 2012 Remaster`
    - `eval_uid=1`: `#2 Fleetwood Mac - Little Lies` + `#3 Fleetwood Mac - Little Lies - 2017 Remaster`
  - **23 scrobble-artifact / AI-bootleg spam tracks** pollute `bench_p6` (e.g. fake `"[From GTAVI: Original Score]"` / `"(from GTAVI: The Album)"` tracks under `Justice`, `Dua Lipa`, `Travis Scott`, `Morgan Wallen`, plus Polish YouTube `"Obejrzano:"` prefixes!).

#### 2. 2026 Frontier Remedies
- **Unified Audio Track & Version Deduplication: `Unified Music Identification for Tracks and Versions` (Araz et al., ISMIR 2026, `arXiv:2608.19919`, MTG-UPF & Sony AI):** Directly from the same MTG-UPF lab as `OMAR-RQ` (`R. Oguz Araz`). Uses segment-level audio cross-matching cliques (`CLEWS` / ResNet50-IBN) so one single model subsumes BOTH exact master fingerprinting AND remaster / remix / game-edit / extended-mix version identification! Running clique clustering over the catalog & library immediately catches `USAO - Onslaught` vs `SUPERNOVA - Onslaught`, `Dreams` vs `Dreams - 2004 Remaster`, and `Ke$ha` vs `Kesha` regardless of broken metadata!
- **Atomic Multi-Artist Entity Resolution & Hard Pre-Serving Filters:**
  1. Parse artist credits into **sets of atomic artist tokens/MBIDs** (splitting on `,`, `&`, `feat.`, `ft.`, `with`, `vs.`, `x`, `/`, `;` while whitelisting known unit names like `Belle and Sebastian`, `Simon & Garfunkel`, `Tyler, The Creator` via MusicBrainz `artist-credit` / `LinkedMusic` RDF graph): enforcing `seen_atomic_artists.isdisjoint(cand_atomic_artists)` in both evaluation holdouts and `HeardIndex`.
  2. In `HeardIndex` / `recommend.py`: block any candidate whose **Bandcamp subdomain, SoundCloud channel slug, or `source_seed` artist** matches any known library/history artist, reject `XFD / Crossfade / Album Sample / Digest / Megamix / GTAVI` patterns, and enforce an **acoustic duplicate gate** (reject candidate if `max_cos(cand, library) > 0.96` in `MuLan`/`CLAP2`, and suppress within-slate near-duplicates with pairwise `cos > 0.92` or matching stripped base title!).

---

### FM-5: Audio Representation & Chunking Pathologies (Preview-vs-Full Shift, Hubness/Antihubs, Instrumental/Electronic/Jazz Bottleneck)

#### 1. Empirical Evidence & Root Cause
1. **Full-Track vs 30s-Preview Chunking Domain Shift (`chunks.py:105-110`, `data/embeddings_v2/`):**
   - For full tracks (`local_full`, `ytdlp_full`), `chunks.py` cuts 3 disjoint 15s windows (`12%`, `peak`, `75%`). For 30s previews (`preview_30s`, `97.9%` of personal candidates!), `chunks.py` cuts 3 **50%-overlapping** 15s windows (`0s`, `7.5s`, `15s`).
   - **Measured Signature in `data/embeddings_v2` (`n = 26,330` items):**
     - `local_full` (`n=3,643`): `inter_chunk_dyn_std = 0.0476`, `MuLan c01 = 0.8650`, `c02 = 0.8695`.
     - `ytdlp_full` (`n=460`, only `2.0%` of candidates!): `inter_chunk_dyn_std = 0.0503`, `MuLan c01 = 0.8339`, `c02 = 0.8277`: yet takes **13/30 (`43.3%`, 22x over-represented!)** of `p6f_ear_test` Top-30!
     - `preview_30s` (`n=22,188`): `inter_chunk_dyn_std = 0.0294` (**-38.2% lower!**), `MuLan c01 = 0.9375` (`36.5%` > 0.95!).
     - A simple logistic regression on **`MuLan` inter-chunk std ALONE** separates `local_full` from `preview_30s` with **`0.7680` ROC-AUC** (`0.9090` on `MuLan` mean)!
     - Even in `bench_underground_1k`, SoundCloud (`n=130`, `77.7%` ultra-underground) exhibits `dyn_std = 0.0207` vs Deezer `0.0121` (**+71%**) and iTunes `0.0098` (**+111%**).
   - Because `build_temporal_stats_embedding` concatenates `[mean, std, mean|diff|, max|diff|]` across chunks, full-track-trained user models systematically score 30s previews out-of-distribution!
2. **Severe Hubness & Antihub Invisibility in `stems_w` and `omar_w` (`bench_p6`):**
   - `stems_w` (`256-d`): **`k10_skew = 13.08`, `max_hub = 341`** (one single track appears in Top-10 neighbors of 3.3% of the entire catalog!).
   - `omar_w` (`256-d`): **`k10_skew = 4.10`, `antihubs = 1,013` (`9.9%` of the catalog is NEVER a Top-10 neighbor of ANY track!)**, `max_hub = 186`.
3. **Instrumental / Non-Vocal Genre Collapse (`electronic` in `bench_p6`, `jazz_ambient_exp` in `bench_underground_1k`):**
   - In `bench_p6`, `electronic` has **`37.3%` vocal-inactive chunks** (`vocal_active = 0.627` vs `pop = 0.952`, `hiphop_rnb = 0.942`) and lowest drum activity (`0.737`), yielding our worst Pure Audio (`0.0222`), worst Stage-1 `R@200` (`0.2902` vs `pop = 0.4399`), and worst Flagship NDCG (`0.1259`).
   - In `bench_underground_1k`, `jazz_ambient_exp` scores **`0.1098` Flagship NDCG@20**: **3.0x worse** than `metal_punk_hardcore` (`0.3285`): with median LB users = `28.0` (lowest of all 6 genres) and `EASE^R` (`0.0606`) collapsing *below* Pure Audio (`0.0780`)! Text-aligned encoders (`MuQ-MuLan`, `CLAP2-L`) lean heavily on vocal timbre/lyric cues and compress instrumental harmonic/textural nuance into coarse genre blobs.

#### 2. 2026 Frontier Remedies
- **Duration- & Source-Conditioned Full-Track Fusion: `SongFormer` (`arXiv:2510.02797`, Oct 2025/2026):** Combines short-window and long-window SSL representations with a **learned source/duration-regime embedding** explicitly designed to train cleanly across heterogeneous, schema-mismatched corpora. Adding a binary/continuous `chunk_span_s` domain normalization (matching preview-span crops when scoring local-full-vs-preview, or normalizing `[std, diff]` *within* audio_kind groups!) directly removes the 0.768 AUC preview-vs-full shortcut!
- **Principled Layer Selection for Instrumental/Jazz/Electronic: `What Makes a Good Layer?` (Kanatas, Kong, Alonso-Jiménez, Serra, Bogdanov, ISMIR 2026, `arXiv:2608.14819`):** From the `OMAR-RQ` authors themselves! Proves via intrinsic pitch-transposition equivariance & harmonic probing across 12 music foundation models that heuristic mean-pooling across depth groups destroys fine harmonic/chord/groove geometry critical for jazz, ambient, and instrumental electronic music. Combining mid-depth harmonic/rhythmic layers of `OMAR-RQ` & `MERT-v1-330M` (selected by `arXiv:2608.14819` equivariance criteria) with **selective equivariance (`LOEV`)** and **M2D-CLAP / Spatial-CLAP** (2025/2026 timbre-sensitive audio-language encoders) directly targets non-vocal instrumental separation.
- **Beyond CSLS for Hubness & Antihubs: `DBSN` (Pan et al., ACM MM 2025, `arXiv:2508.02538`), `THOT` (Forde, Nov 2026, `arXiv:2611.27951`), `arXiv:2605.26575` (May 2026), & `UMMEC` (`arXiv:2503.22193`):**
  - `arXiv:2605.26575` proves hubness is statistically dissociable from anisotropy and is a **similarity-metric pathology** (explaining why `stems_w` and `omar_w` still have `k10_skew = 13.08 / 4.10` and `9.9%` antihubs *after* PCA whitening!).
  - Replace raw cosine / 1-sided CSLS on `stems_w` and `omar_w` with **Dual Bank Sinkhorn Normalization (`DBSN`)** (fast 5-iteration Sinkhorn-Knopp doubly-stochastic scaling over paired query/target banks, eliminating BOTH `max_hub=341` hubs AND `9.9%` antihubs simultaneously!) or **`THOT`** hub-and-spoke optimal transport (`O(N)` scaling) + **`UMMEC`** double-centered covariance during training.

---

### FM-6: Multi-Interest Minority Drowning, Cross-Genre CF Bridge Gaps & Temporal Taste Drift

#### 1. Empirical Evidence & Root Cause
1. **Minority-Cluster Drowning (`568` missed test tracks = `1.83%`, e.g., `eval_uid=874`):**
   - `eval_uid=874` (`heavy_201p`, `L=2,173` train tracks across `Boards of Canada`, `Kanye West`, `Charli xcx`, `Kendrick Lamar`, `Radiohead`, `Lana Del Rey`): single-vector linear Ridge concentrates on hip-hop/synthpop (`New Order`, `JAY-Z`, `J. Cole`), drowning **`16` held-out `Aphex Twin` / `Deftones` / `Sophie` tracks** that Local Top-3 MaxSim easily ranks `< 200`!
   - Why did our quick counterfactual `Dual-Subspace Residual Ridge (Max)` stay flat (`0.1382` vs `0.1389`)? Because naive `np.maximum(s1_z, 0.85 * s2_z)` boosts noisy residual outliers on mono-genre users equally with genuinely multi-modal users! Multi-interest separation must be **entropy/residual-gated** (only activating secondary subspaces when residual tracks form a coherent tight cluster!).
2. **Acoustically Disconnected Cross-Genre CF Bridge Gap (`1,443` missed tracks = `4.65%`, `494` sticky = `4.28%`):**
   - `eval_uid=867` (`Deftones`, `The Beatles`, `Radiohead`, `Kendrick Lamar`, `Tool`, `Metallica`): held-out artists include hyperpop/pop (`Slayyyter` 16, `Rebecca Black` 12, `Chappell Roan` 10, `Magdalena Bay` 9). `p6g` recommends purely alt-metal/classic rock (`Team Sleep`, `The Doors`, `Slowdive`), missing **`26` tracks** that 40k warm `EASE^R` ranks `< 200`! Pure 1-hop audio similarity cannot bridge distinct sonic scenes (`train_test_audio_cos ~ 0.01`) without either wider multi-hop CF distillation or semantic/cultural scene graphs.
3. **Non-Stationary Taste Drift & Personal `chrono/new` Sub-Random AUC (`0.435`):**
   - On `data/library.db`, pre-cutoff plays (`n=1,183`) are dominated by J-core/rhythm-game artists (`USAO` 171, `lapix` 77, `Kobaryo` 54, `DJ Noriken` 49, `RoughSketch` 49). Post-cutoff `test_NEW` (`n=322`) shifts abruptly into industrial electronic rock & dubstep (`Blue Stahli` 57, `Skrillex` 23!), whose mean `MuLan` cosine to the pre-cutoff centroid (`0.7272`) is **lower** than the unplayed local J-core negative pool (`0.7394`, where `73.9%` = `1,580/2,138` are unplayed discography tracks of `RoughSketch`, `USAO`, `t+pazolite`, `Sakuzyo`, `lapix`!).
4. **Session-Next Discovery Degradation (`-30.3%` in `results_p6g.json`):**
   - On `session_next_258`, `p6g_flagship_cap2_discovery` drops from `0.1722` (`p6g_1track_setrank`) to **`0.1200` (`-30.3%`)** because adding `+0.55` LOO artist coherence + `art_log_depth` overrides the immediate track-to-track sonic trajectory!

#### 2. 2026 Frontier Remedies
- **Nonlinear Selective-Forgetting Ridge: `Kernel Ridge Attention (KRA)` (Chen et al., Nov 2026, `arXiv:2611.23896`):** Directly generalizes our closed-form EB-Ridge into a **recursive ridge regression with content-dependent Ornstein-Uhlenbeck selective forgetting**! Tracks played in an old era decay dynamically *only along subspaces superseded by newer listens*, handling the `J-core -> Blue Stahli/Skrillex` taste drift and short-term session transitions naturally without forgetting enduring favorites!
- **Collapse-Free Multi-Interest Extraction: `GemiRec` (late 2025/2026) & `Diffusion Latent-Factor Distillation` (SIGIR 2026):** Rather than hard-splitting sparse histories with K-means (which failed in P6f), `GemiRec` quantizes user tracks against a **catalog-level Interest Dictionary** (so even a 25-track user activates clean orthogonal scene prototypes without small-N estimation variance!) and predicts evolving posterior intents; SIGIR '26's diffusion latent-factor distillation pulls apart entangled multi-interest capsules to prevent over-smoothing.
- **Temporal Spectral & Test-Time Adaptation: `TimeMM` (Yang et al., Apr 2026, `arXiv:2604.26247`) & `Retrieval-Augmented TTA` / `TTA-GREC` (2026):** Reweight user-item similarity with parametric temporal kernels (`TimeMM`) and adapt user profiles on-the-fly from the latest 5-15 session tracks (`Retrieval-Augmented TTA`): and **strictly decouple session-next (`beta_loo = 0.0`, track-level local transition)** from long-term artist discovery!

---

### FM-7: Severe Inverted Score Calibration Across History Lengths

#### 1. Empirical Evidence & Root Cause
Evaluating `S_s1` Top-1 and Top-20 `zscore_rows` against empirical `P@1`, `P@20`, and `Hit@20` across all 1,000 `bench_p6` users reveals **complete cross-user calibration inversion**:

| History Length Bucket (`n=1,000`) | Avg Held-Out Targets | Mean Top-1 `z`-Score | Mean Top-20 `z`-Score | Empirical `P@1` | Empirical `P@20` | Empirical `Hit@20` |
|---|---:|---:|---:|---:|---:|---:|
| **`light_25_40`** (`n=334`) | 6.3 | **`+6.57`** (highest!) | **`+4.96`** | **7.5%** (lowest!) | **3.2%** | 39.5% |
| **`med_41_90`** (`n=333`) | 12.0 | `+5.93` | `+4.51` | 14.7% | 6.2% | 59.8% |
| **`heavy_91_200`** (`n=167`) | 26.4 | `+5.42` | `+4.11` | 16.8% | 10.7% | 75.4% |
| **`heavy_201p`** (`n=166`) | 123.6 | **`+4.31`** (lowest!) | **`+3.28`** | **57.2%** (**7.6x higher!**) | **35.6%** | 94.0% |

- **Why:** Row-wise `zscore_rows` forces every user's 10,247 scores to `mean=0, std=1`. A light user's Ridge vector aligns narrowly with 20 seeds, creating heavy-tailed outlier z-scores (`+6.57`), while a heavy user's broader vector distributes energy across many directions (`+4.31`).
- **Crucial Proof It Is Calibratable:** *Within* `light_25_40` alone, **`Spearman(top1_zscore, Hit@20) = +0.3365 (p = 2.76e-10)`**! The signal is real; only the cross-user scale is uncalibrated.

#### 2. 2026 Frontier Remedies
- **Closed-Form Predictive Bayesian Uncertainty + History-Conditioned Calibration:**
  1. Compute exact Ridge posterior predictive variance $\sigma_u(x) = \sqrt{x^\top A_u^{-1} x}$ directly from the already-factorized Cholesky factor `L_u` (`O(N * D)` via one triangular solve `L_u^{-1} X^T`!). Light users automatically get larger $\sigma_u(x)$, normalizing the posterior t-statistic $t_u(x) = \hat{w}_u^\top x / \sqrt{\sigma_0^2 + x^\top A_u^{-1} x}$!
  2. Apply **Split / Multi-Variable Conformal Prediction (MCP)** and **Soft-Elo calibrated probabilities** (NeurIPS 2025/2026) via a 4-parameter logistic/isotonic head $P(\text{hit} \mid z, \sigma_u, \log L, H_u)$ evaluated with **Accuracy-Controlled Calibration Evaluation (`ACE`, ACL 2026)** so UI confidence bars, staging thresholds, and bandit priors reflect true hit probabilities!

---

### FM-8: Serving Bandit & Online Feedback Pathologies (`bandit.py`, `recommend.py`)

#### 1. Empirical Evidence & Root Cause
Auditing `src/eigenrhythm/model/bandit.py` (`L32-98`) and `src/eigenrhythm/model/recommend.py` (`L105-140`):
1. **Zero Cross-Item Generalization:** `posterior()` updates independent scalar `(alpha, beta)` per `candidate:id`. Skipping 5 hyper-distorted tracks in a crate teaches the bandit **nothing** about the other 200 acoustically identical candidates until a full offline retrain.
2. **Unbounded Positive Drift:** `post_mu = mu + alpha - beta` has no saturation or Bayesian mean shrinkage; repeated completions/plays drift `alpha -> +inf`, permanently pinning already-discovered items at the top of discovery crates.
3. **Dead Impression Fatigue Tracking:** `mark_shown()` writes `n_shown` and `last_shown` into `bandit_arms` (`bandit.py:92-98`), **yet `candidate_rows()` and `rank_bucket()` (`recommend.py:97-139`) NEVER SELECT OR USE `n_shown` OR `last_shown`!** Unclicked items repeat day after day without fatigue backoff.
4. **Missing Uncertainty Prior Under Phase 6g:** Legacy `Perceiver` used 5-member ensemble `std` for `thompson()`, whereas Phase 6g's closed-form EB-Ridge + `MLP500` produces a single deterministic point estimate: leaving `bandit.py` without epistemic `sigma`!

#### 2. 2026 Frontier Remedies
- **Exact Closed-Form EB-Ridge Linear Thompson Sampling (`LinTS`) + Rank-1 Sherman-Morrison Online Updates:** Because Stage-1 already forms the SPD precision matrix $A_u = X_p^\top W_p X_p + \alpha X_n^\top W_n X_n + \text{bg} L G + \lambda P_{\text{reg}}$ with Cholesky factor $L_u$:
  - Sample a full user taste vector $\tilde{w}_u \sim \mathcal{N}(\hat{w}_u, \nu^2 A_u^{-1})$ in **< 0.5 ms** (`L_u^{-T} z`) -> gives coherent slate-wide Thompson exploration with zero 5-member ensemble cost!
  - Every live skip/like updates $(A_u, b_u)$ in **$O(D^2)$ (~0.2 ms)** via closed-form rank-1 Sherman-Morrison-Woodbury updates (leveraging `unified_v3.py`'s already-verified closed-form skip-subspace math, `+0.0334` AUC on `library.db`!), instantly propagating a single skip across the entire acoustically similar neighborhood!
- **Variance-Aware Feel-Good TS (`FGTS-VA`) & Multi-Objective Linear TS (`MOL-TS`, late 2025/2026):** Adds optimism bonus preventing high-dimensional under-exploration (`FGTS-VA`) and tracks Pareto fronts across relevance + novelty (`MOL-TS`, $\tilde{O}(d^{3/2}\sqrt{T})$ regret).
- **Exposure-Aware Linear Cascading Bandits (2025/2026) & Spotify KL-Calibrated Slate Bandits:** Wire `n_shown` and `last_shown` directly into `rank_bucket()` via an exponential cool-down fatigue penalty $-\gamma_{\text{fat}} \sum_{t \in \text{shown}} \exp(-(t_{\text{now}} - t)/\tau_{\text{cool}})$ combined with KL-calibrated genre/vibe slate pacing!

---

### FM-9: Post-Processing & Greedy `cap=2` Slate Suboptimality

#### 1. Empirical Evidence & Root Cause
- Greedy hard `cap=2` truncation (`fast_eval.py:100-141`, `recommend.py:125-139`) evicts **`>= 1` true hit from Top-20 for `317 / 1,000` (`31.7%`) users** (`1,138` total hits, `629` sticky hits!).
- Hard `cap=2` applies zero penalty to a 2nd track from the same artist (causing identical remasters or same-album clones to consume pairs of slots!) and an infinite cliff on the 3rd track, while ignoring **acoustic redundancy across different artists** (zero ILD/DPP term in `recommend.py:rank_bucket`!).
- **Empirical Counterfactual on 1,000 SetRankV2 Lists (`audit_7`):** Adding a simple submodular soft artist-repeat decay (`pen = 0.35 * count` + `cap=2`) increases `unique_artists@20` by **`+2.62` (`15.08 -> 17.70`)** at a cost of only **`-0.0042` NDCG@20 (`0.1766 -> 0.1724`)**, versus `-0.0204` for hard `cap=1` (`15.62`).

#### 2. 2026 Frontier Remedies
- **Distributionally Robust Optimization for Recommendation Selection (`arXiv:2603.22090`, Mar 2026):** Formulates Top-K slate construction under moment-based ambiguity sets with cardinality/diversity constraints, hedging against estimation error on light/uncertain users rather than greedily trusting noisy Top-20 point scores.
- **Fast Greedy MAP Determinantal Point Process (DPP) + Soft Artist Decay + Acoustic Near-Dup Blocking:** Replace raw `argsort` + hard `cap=2` with `O(K^2 D)` greedy Cholesky MAP-DPP over the Top-200 candidates combining calibrated relevance $r_i$, soft artist diminishing returns $-\gamma c_{\text{artist}}$, and acoustic kernel $L_{ij} = \exp(r_i + r_j) \langle e_i, e_j \rangle$ (with hard rejection for pairwise `cos > 0.92` or identical stripped base title!).

---

### FM-10: Phase 7 `encoder_v1` Pre-Flight Distillation Flaws (Zero GPU Burned Yet!)

Auditing `src/eigenrhythm/encoder_v1/distill.py` before launching Phase 7 GPU training caught **three high-impact math flaws** that would silently degrade `encoder_v1`:

1. **`Stage2SigLIPTasteLoss.siglip_loss` (`distill.py:476-478`) `B`x Positive-Bias Distortion:**
   `loss_pos = (bce * (0.5 + y))[pos_m].mean()` + `loss_neg = bce[neg_m].mean()` averages `B` positives and `B(B-1)` negatives separately and sums them 50/50! This implicitly upsamples positives by `B`x (`384x`), shifting the Bayes-optimal logit bias by **`+log(B) = +5.95`** (fighting `init_bias = -2.0`!) while giving all `B(B-1)` easy random negatives uniform weight and zero supervision from negative `RDLAE` edges (`B_ij < 0`).
2. **Shared `(logit_scale, logit_bias)` Across Matryoshka Prefixes (`distill.py:491-508`):**
   `mrl_siglip_loss` applies the *same* `self.logit_scale` and `self.logit_bias` to `d=64`, `d=128`, and `d=256`. Because random unit-vector cosine variance on $S^{d-1}$ scales as $1/d$, `d=64` has **4x larger cosine variance** than `d=256`, causing miscalibrated temperatures across MRL prefixes!
3. **Preview-vs-Full Shift & Un-Weighted Single-Chunk Stage 1 (`distill.py:277-396`):**
   Stage 1 trains on single 15s crops without duration/source conditioning or multi-chunk temporal consistency, risking baking the `0.768` AUC full-vs-preview domain shift into `stream_compact` and `cf_emb`.

#### 2026 Frontier Remedies
- Replace 50/50 split-mean BCE with standard **properly normalized SigLIP 2 (`arXiv:2502.14786`)** (`sum / B`, calibrated `init_bias = -log(B)`) **OR `SEMCo` $\alpha$-entmax sparse contrastive loss (`arXiv:2604.12990`)** + explicit `B_ij < 0` hard-negative weighting!
- Give each Matryoshka prefix its own learnable `(logit_scale_d, logit_bias_d)` **OR replace dense MRL prefixes with `CSRv2` (`arXiv:2602.05735`, ICLR 2026)** progressive-$k$-annealing ultra-sparse codes (which beat MRL on both accuracy and memory!).
- Adopt **C-RADIOv4 / RADIOv2.5 (`arXiv:2412.07679`)** per-teacher variance normalization + **`SongFormer` (`arXiv:2510.02797`)** learned crop-span/source token + **preview-overlap crop augmentation** (randomly training on overlapping 30s-preview spans vs full-track spans so `encoder_v1` is strictly invariant to preview vs full audio!).

---

### FM-11: Evaluation Traps, Silent Metric Bugs & CPU Runtime Pitfalls

Our audit uncovered **six evaluation/infrastructure traps** that can mislead optimization if left uncorrected:

1. **Super-Heavy User Metric Dominance (`bench_p6` 1k):** `201+` users are only **`16.6%`** of users (`166/1,000`), yet their `0.4254` NDCG@20 drives **`43.8%`** of the headline `0.1614` mean (`25-40` light users are `33.4%` of users yet drive only `19.1%`!). Hyperparameters tuned on unweighted mean NDCG@20 over-optimize `201+` users by **2.6x per user**!
   - *Fix:* Report **macro-bucket-equalized NDCG@20** (25% weight per activity quartile) alongside the raw mean, and tune Stage-1/Stage-2 on macro-equalized objective.
2. **Unconstrained `IDCG@20` Penalizing `cap=2` (`eval_suite.py:196`):** `rank_metrics_from_top` divides `cap=2` DCG by `min(20, len(targets))` even when `targets` sit in 1-5 artists! Concrete proof: `eval_uid=827` (`L=108`, `68` held-out `Boards of Canada` tracks) achieves **`AUC = 0.989` and `NDCG_unc = 1.000` (perfect!)**, yet scores only **`0.232`** under `cap=2` because 18 of 20 perfect slots are legally impossible under `cap=2`!
   - *Fix:* Always report **cap-feasible `NDCG@20`** (`IDCG` capped at `sum_a min(cap, n_targets_a)`) alongside raw `NDCG@20`.
3. **Strict R6 "0-Play" Artist-Overlap Trap:** `68.9%` (`1,411/2,049`) of `held_r6_indices` STILL belong to artists with other tracks in training; only `31.1%` (`638`) are truly 0-play artists. This masked FM-1's 2.7x inductive collapse until the 5-fold 0-play-artist audit ran!
   - *Fix:* Split R6 reporting into `R6_seen_artist (semi-cold)` vs `R6_unseen_artist (strict cold)` and make **5-fold 0-play-artist + `bench_underground_1k`** mandatory promotion gates!
4. **Personal Library Eval Traps (`p6f_ear_test.json`):**
   - `artist/sticky` (`0.9020` AUC) has `n=20` with **only `3` negatives** (`95% CI [0.72, 1.00]`): statistically underpowered.
   - `chrono/new` (`0.435` AUC) treats `1,580` unplayed tracks of the user's favorite J-core artists as hard negatives (`73.9%` of negative pool!) while scoring a post-cutoff taste shift (`Blue Stahli`, `Skrillex`): classic PU-label inversion!
   - *Fix:* Evaluate personal `chrono/new` strictly against **confirmed skips / non-library candidates** (PU-clean negatives) and report confidence intervals + `n_neg` prominently.
5. **Silent Metric Bug in `phase6g.py:517-518`:** `vm_all.get("top20_skip_rate", 0.0)` queries a nonexistent key (`veto_metrics()` returns `"skip_supp@20"`), silently logging `0.0` in `results_p6g.json` for all three skip-subspace rows!
6. **Batched `torch.linalg.solve` MKL `SLASWP` Bug on AMD Zen 5:** Calling batched `torch.linalg.solve` with 16 threads triggers `Intel oneMKL ERROR: Parameter 6 was incorrect on entry to SLASWP` / pivot `RuntimeError`, and unbatched loops suffer severe OpenMP barrier contention. Replacing `torch.linalg.solve(A, b)` with SPD **`torch.cholesky_solve(b, torch.linalg.cholesky(A))`** is exact, avoids `SLASWP` entirely, and is ~3x faster on CPU!

---

## Section 3: Concrete Individual User Autopsies (`bench_p6`, `n=1,000`)

| Failure Archetype | `eval_uid` & Profile | Train Artists (Top) | Held-Out Test Artists (Top) | Top-5 `p6g` Stage-1 Recs (`cap=2`) | Exact Diagnosis |
|---|---|---|---|---|---|
| **Minority-Cluster Drowning + Remaster Waste + Scrobble Junk** | `uid=874` (`201+`, `L=2173`, `n_te=453`, `AUC=0.754`, `loc_resc=16`, `ea_resc=42`) | Boards of Canada (78), Kanye West (70), Charli xcx (65), Kendrick Lamar (62), Radiohead (54) | Aphex Twin (37), Deftones (36), Mac Miller (16), Magdalena Bay (15), Sophie (13) | 1. New Order - Bizarre Love Triangle; 2. JAY-Z - *Obejrzano:* No Church In The Wild; 3. JAY-Z - 99 Problems; 4. **New Order - Bizarre Love Triangle - 2024 Digital Master**; 5. J. Cole - Fire Squad | Global Ridge locks onto hip-hop/synthpop, drowning 16 IDM/alt-metal hits; remaster eats both New Order slots; Polish YouTube prefix leaks into title! |
| **Acoustically Disconnected CF Bridge Gap** | `uid=867` (`201+`, `L=1907`, `n_te=247`, `AUC=0.707`, `ea_resc=26`) | Deftones (99), The Beatles (61), Radiohead (53), Kendrick Lamar (46), Tool (45), Metallica (38) | Slayyyter (16), Rebecca Black (12), Death (11), Chappell Roan (10), The Doors (10), Magdalena Bay (9) | 1. Team Sleep - Blvd. Nights; 2. The Doors - Break On Through; 3. Slowdive - Machine Gun; 4. The Doors - Light My Fire; 5. Mamas & Papas - California Dreamin' | Audio locks onto Deftones/Beatles rock; 26 hyperpop/pop hits (`Slayyyter`, `Chappell Roan`, `Magdalena Bay`) have ~0 audio cosine but are rescued `<200` by 40k warm `EASE^R`. |
| **Greedy `cap=2` + Unconstrained `IDCG` Trap** | `uid=827` (`91-200`, `L=108`, `n_te=74`, **`AUC=0.989`, `NDCG_unc=1.000 -> cap2=0.232`**) | Aphex Twin (36), Radiohead (14), Bjork (10), Autechre (10), Biosphere (9) | **Boards of Canada (68)**, Nine Inch Nails (3), Sigur Ros (1), Meat Beat Manifesto (1) | 1. Boards of Canada - Telephasic Workshop; 2. Boards of Canada - 84 Pontiac Dream; 3. DJ Shadow - Organ Donor; 4. DJ Shadow - Building Steam; 5. Portishead - Mysterons | Model achieves **1.000 perfect unconstrained NDCG**, yet `cap=2` evicts 18 Boards of Canada hits and unconstrained `IDCG@20` scores it `0.232`! |
| **Pure-Audio Suppressed + Remaster Waste** | `uid=944` (`201+`, `L=1822`, `n_te=548`, `AUC=0.914`, `pa_resc=12`) | The Beatles (75), Arctic Monkeys (55), Lana Del Rey (48), Kendrick Lamar (47), Tame Impala (38) | Radiohead (90), The Strokes (57), Gorillaz (26), Led Zeppelin (25), QOTSA (19) | 1. Oasis - Wonderwall; 2. The Strokes - 12:51; 3. David Bowie - Starman; 4. **David Bowie - Starman - 2012 Remaster**; 5. Queen - Under Pressure | 12 pure-audio hits buried below Top-500 by CF projector; Bowie `Starman` + `2012 Remaster` waste both artist slots. |
| **Light Zero-Hit + Remaster Waste + Fake GTAVI Spam** | `uid=1` (`25-40`, `L=20`, `n_te=13`, `AUC=0.835`, **`NDCG=0.000`**) | Ghost (4), Dire Straits (3), Laufey (2), Tame Impala (1), Playboi Carti (1), Kavinsky (1) | **Muse (10)**, Gorillaz (1), Arca (1), Journey (1) | 1. Toto - Hold the Line; 2. Fleetwood Mac - Little Lies; 3. **Fleetwood Mac - Little Lies - 2017 Remaster**; 4. Justice - Starting From Zero; 5. **Justice - Flower In A Hurricane [From GTAVI: Original Score]** | Light user with `top1_z ~ +6.5` hits `0.000`: 2 slots wasted on identical Fleetwood Mac remasters, 1 slot wasted on fake AI/bootleg GTAVI track! |

---

## Section 4: Prioritized Implementation Roadmap (Highest ROI First)

### Tier 0: Immediate Zero-GPU / Local CPU Fixes (Est. 1-2 Days, Massive Real-World & Inductive Gain)
1. **Entity Resolution, Deduplication & Clean Serving (`FM-4`):**
   - Implement atomic multi-artist credit splitting + Bandcamp subdomain / SoundCloud slug / `source_seed` blocking in `HeardIndex` & `recommend.py` + `XFD`/spam regex filter + acoustic duplicate gate (`cos > 0.96` vs library, `cos > 0.92` or base-title dedup inside Top-20 slates): **immediately eliminates the 40% ear-test leakage and remaster slot-wasting**.
   - Clean `bench_p6` evaluation splits (atomic artist holdouts + `deezer_track_id`/audio-clique dedup) and fix `phase6g.py:517` (`skip_supp@20`) + macro-bucket-equalized & cap-feasible `IDCG@20` reporting (`FM-11`).
2. **Cure Stage-2 Modality Collapse & R6 Covariate Shift (`FM-3` + `FM-2`):**
   - Generate Stage-2 training pools using the **exact** serving Stage-1 scorer (with CSLS + `mu_m`) AND **5-fold artist-held-out `cf_s` embeddings + 35% CF-modality dropout** (`VLM2Rec` / `MAMEX` principle).
   - Remove `art_log_depth` / raw `art_topk_freq` shortcuts, enforce variance-preserving LOO (`scale_preserve=True` with exact `sqrt(1 + beta^2 + 2*beta*r)` normalization), drop unnormalized global BCE, and train with **cap-feasible LambdaRank + `DFTopK` / `SAGE` entropy-diversity regularization + sparse same-artist attention**.
3. **Popularity-Debiased Stage-1 & Hubness-Free `stems_w`/`omar_w` (`FM-2` + `FM-5`):**
   - Replace raw `P_eb` (`cond=98.5`) with **IPS/cluster-balanced, eigenvalue-damped `P_eb`** (`cond <= 10`, or `PopSteer`/`S&P Top-K` popularity orthogonalization) + **exposure-weighted `G_pop`**.
   - Replace raw cosine/CSLS on `stems_w` (`k10_skew=13.08`) and `omar_w` (`9.9%` antihubs) with **5-step Dual Bank Sinkhorn Normalization (`DBSN`)**.
   - Switch all Ridge solves to batched SPD `torch.cholesky_solve` (`FM-11`).
4. **Upgrade Serving Bandit, Calibration & DPP Slate Selection (`FM-7` + `FM-8` + `FM-9`):**
   - Replace independent scalar arms in `bandit.py` with **closed-form EB-Ridge `LinTS`** (`w ~ N(w_hat, nu^2 A^{-1})`) + **rank-1 Sherman-Morrison skip/like updates** + **wired `n_shown`/`last_shown` exponential impression fatigue** + **length/variance-conditioned calibrated hit probabilities (`t = w^T x / sqrt(sigma_0^2 + x^T A^{-1} x)`)** + **greedy MAP-DPP + soft artist decay**.

### Tier 1: Pre-Phase 7 `encoder_v1` & Inductive CF-Projector Overhaul (Before Burning Any Colab GPU Hours!)
1. **Fix `encoder_v1/distill.py` (`FM-10`):**
   - Replace 50/50 split-mean `siglip_loss` with properly normalized **SigLIP 2** (`sum / B`, `init_bias = -log(B)`) + **`SEMCo` $\alpha$-entmax sparse contrastive loss** (`arXiv:2604.12990`) + **signed negative `RDLAE`/`DEQL` edges (`B_ij < 0`)**!
   - Replace shared-scale MRL with per-prefix `(scale_d, bias_d)` or **`CSRv2`** (`arXiv:2602.05735`) progressive-$k$-annealing ultra-sparse codes.
   - Add **`SongFormer`-style crop-span/source conditioning** + preview-overlap crop augmentation (`FM-5`), plus **MTG-UPF ISMIR '26 (`arXiv:2608.14819`)** harmonic/equvariant layer selection for instrumental `electronic` and `jazz_ambient_exp`.
2. **Inductive Low-Rank / Sparse CF Projector (`FM-1`):**
   - Replace overparameterized 2.5M-param `AttentiveStatsCFProjector` + flat 99.8% whitening with an **anchored sparse / low-rank inductive projector** (`SEMCo`/`arXiv:2607.17184` + `AnchorRec` `arXiv:2603.12726` + `DEQL` `arXiv:2603.07402` + `GSPRec`/`ASPIRE` multi-hop bandpass targets + `DIF` `arXiv:2606.19658` confidence weighting), early-stopped strictly on **held-out 0-play-artist** validation!

### Tier 2: Next-Gen User Modeling (`FM-6`)
- Prototype **`Kernel Ridge Attention (KRA)` (`arXiv:2611.23896`)** recursive ridge with content-dependent Ornstein-Uhlenbeck forgetting for temporal taste drift & session-next, plus **dictionary-quantized multi-interest routing (`GemiRec`)** gated by user residual coherence to rescue drowned minority taste clusters without hurting mono-genre precision.

---

## Section 5: Verified 2025-2026 Frontier Reference Index

1. **Meehan, G. & Pauwels, J. (2026).** *Sparse Contrastive Learning for Content-Based Cold Item Recommendation (SEMCo).* SIGIR 2026. `arXiv:2604.12990`.
2. **Meehan, G. & Pauwels, J. (2026).** *Learning Sparse Representations of Multimodal Content for Enhanced Cold Item Recommendation.* RecSys 2026. `arXiv:2607.17184`.
3. **Tamm, Y.-M., Meehan, G., Nekl, V., Vančura, V., Alves, R., Pauwels, J., & Aljanaki, A. (2026).** *Leveraging Artist Catalogs for Cold-Start Music Recommendation (ACARec).* UMAP 2026. `arXiv:2604.07090`.
4. **Guo et al. (2026).** *Generalizing Linear Autoencoder Recommenders with Decoupled Expected Quadratic Loss (DEQL).* ICLR 2026. `arXiv:2603.07402`.
5. **Onishi, Hayashi, & Kamigaito (2025).** *Accurate and Diverse Recommendations via Propensity-Weighted Linear Autoencoders.* SIGIR-AP 2025. `arXiv:2512.20896`.
6. **Yang, G. (2026).** *DualSpectralCF: Training-Free Sign-Aware Spectral Collaborative Filtering.* `arXiv:2608.10247`.
7. **Bin Rabiah, A. & McAuley, J. (2025).** *GSPRec: Graph Signal Processing for Collaborative Filtering.* `arXiv:2505.11552`.
8. **He, Y., Xu, C., Zhu, Z., Yin, H., & Zhang, W. (2026).** *ASPIRE: Adaptive Spectral Graph Collaborative Filtering.* KDD / `arXiv:2604.22549`.
9. **Kim, J., Kim, W., Lim, J., Kim, D., & Yu, H. (2026).** *VLM2Rec: Resolving Modality Collapse in Vision-Language Model Embedders for Multimodal Sequential Recommendation.* `arXiv:2603.17450`.
10. **AnchorRec Authors (2026).** *Anchored Alignment: Preventing Positional Collapse in Multimodal Recommender Systems.* `arXiv:2603.12726`.
11. **Chen, G. et al. (Kuaishou, 2026).** *Denoising Implicit Feedback for Cold-start Recommendation (DIF).* `arXiv:2606.19658`.
12. **Nguyen, V.-K. et al. (2025).** *Multi-modal Adaptive Mixture of Experts for Cold-start Recommendation (MAMEX).* CIKM 2025. `arXiv:2508.08042`.
13. **Wen et al. (2025/2026).** *Beyond Matryoshka: Revisiting Sparse Coding for Adaptive Representation (CSR)* (ICML 2025, `arXiv:2503.01776`) & **CSRv2** (ICLR 2026, `arXiv:2602.05735`).
14. **Ahmadov, P. & Mansoury, M. (2025/2026).** *Opening the Black Box: Interpretable Remedies for Popularity Bias* (RecSys 2025, `arXiv:2508.17297`) & **PopSteer: From Insight to Intervention** (WWW 2026).
15. **Bărbălau, A., Păduraru, C. D., Poncu, T., Țifrea, A., & Burceanu, E. (2026).** *Rethinking Sparse Autoencoders: Select-and-Project for Fairness and Control from Encoder Features Alone (S&P Top-K).* NeurIPS 2026. `arXiv:2509.10809`.
16. **Yang et al. (2026).** *Neural Nonlinear Shrinkage of Covariance Matrices for Minimum Variance Portfolio Optimization.* `arXiv:2601.15597`.
17. **Yi, Z., Lin, X., Shan, M., Chen, Z., Zhao, Y., Xu, C., & Wang, W. (2026).** *HERO: Diverse-Teacher On-Policy Distillation for Generative Recommendation.* `arXiv:2611.03272`.
18. **Zhu, Y. et al. (2025).** *Differentiable Fast Top-K Selection for Large-Scale Recommendation (DFTopK).* `arXiv:2510.11472`.
19. **Xie, Ren, Qi, & Yao (2026).** *SAGE: Sequence-level Adaptive Gradient Evolution for Generative Recommendation.* `arXiv:2601.21452`.
20. **Qiao, J. et al. (2026).** *DebiasFirst: LLM-based Listwise Reranking under the Effect of Positional Bias.* `arXiv:2604.03642` & **Bito, E., Ren, Y., & He, E. (2026).** *InvariRank: Position-Invariant Listwise Reranking.* `arXiv:2604.27599`.
21. **Araz, R. O. et al. (MTG-UPF & Sony AI, 2026).** *Unified Music Identification for Tracks and Versions.* ISMIR 2026. `arXiv:2608.19919`.
22. **Kanatas, A.-N., Kong, Y., Alonso-Jiménez, P., Serra, X., & Bogdanov, D. (2026).** *What Makes a Good Layer? Assessing the Layer-Wise Intrinsic Properties of Music Foundation Models.* ISMIR 2026. `arXiv:2608.14819`.
23. **SongFormer Authors (2025/2026).** *SongFormer: Scaling Music Structure Analysis with Heterogeneous Supervision.* `arXiv:2510.02797`.
24. **Pan, Z., Wang, H., Wu, F., Zhang, P., & Bu, J. (2025).** *Hubness Reduction with Dual Bank Sinkhorn Normalization for Cross-Modal Retrieval (DBSN).* ACM MM 2025. `arXiv:2508.02538`.
25. **Forde, D. (2026).** *Topology Hub Optimal Transport: Eliminating Long Context Dilution at Flash Speed (THOT).* `arXiv:2611.27951` & *Hubness, Not Anisotropy, Drives Cross-Lingual Retrieval Asymmetry* (`arXiv:2605.26575`).
26. **Chen, H., Wang, Y., Xu, C. et al. (2026).** *Kernel Ridge Attention: Nonlinear Memory with Selective Forgetting (KRA).* `arXiv:2611.23896`.
27. **Yang, W. et al. (2026).** *TimeMM: Time-Conditioned Multimodal Spectral Collaborative Filtering.* `arXiv:2604.26247`.
28. **DRO Selection Authors (2026).** *Distributionally Robust Optimization for Recommendation Selection.* `arXiv:2603.22090`.
29. **Tschannen, M. et al. (2025).** *SigLIP 2: Multilingual Vision-Language Encoders.* `arXiv:2502.14786` & **Heinrich et al. (NVIDIA, 2025/2026).** *RADIOv2.5 / C-RADIOv4.* `arXiv:2412.07679`.
