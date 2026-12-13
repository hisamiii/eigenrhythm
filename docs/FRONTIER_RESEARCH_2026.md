# 2026 Frontier ML Research Scrape for `eigenrhythm`

**Date:** 2026-12-13  
**Branch:** `research/frontier-2026-scout`  
**Scope:** Exhaustive, multi-hop (2-3 hops deep across arXiv 2026, ICLR/ICML/SIGIR/ICTIR/Interspeech/ISMIR/RecSys/NeurIPS 2026, Hugging Face checkpoints, and frontier lab releases) December 2026 cross-domain ML research scrape mapped directly to `eigenrhythm`'s exact architecture, hardware envelope, and verified failure modes.  
**Constraint Verification:** Strictly read-only on all existing `data/` and code files; zero GPU/Colab runs.

---

## 0. Grounding: `eigenrhythm`'s Exact December 2026 Baseline & Open Bottlenecks

Every proposal below is anchored against `eigenrhythm`'s verified state in [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/ENCODER_V1.md`](ENCODER_V1.md), [`docs/PHASE7_V1_1_PREP.md`](PHASE7_V1_1_PREP.md), [`docs/BENCHMARK_1K_FAILURE_AUDIT.md`](BENCHMARK_1K_FAILURE_AUDIT.md), and [`docs/BENCHMARK_P6G.md`](BENCHMARK_P6G.md):

- **Audio Encoder (`encoder_v1` v1.1):** Two-tier standalone RoPE Macaron Conformer (`nano` 17.97M / `base` 114.93M serving params) with fused single `n_fft=2048` stereo STFT frontend, `QK-Norm`, `PerHeadLayerWeighting`, 5-stream disentangled temporal heads (`mix`, `drums`, `bass`, `other`, `vocals`, `(5, K=6, 256)`), `stem_active`, `mulan_emb` (512-d), Matryoshka `cf_emb` (`[64, 128, 256]`), `dynamics_16`, and `trajectory_6`. Stage-1 teacher stack: `OMAR-RQ` (`mtg-upf/omar-rq-multifeature-25hz-fsq`, 3 fixed layer groups `0-7/8-15/16-23`, mix + 4 `HTDemucs` stems) + `MuQ-MuLan` (512-d whitened) + `CLAP2-L` (`laion/clap2-large-audioxl-s1B`, 512-d whitened `drop_pc1=True, power=0.50`) + `MERT-v1-330M` (3 fixed layer groups). Stage 2: `ListenBrainz` `SigLIP`. Runs ONNX opset-18 INT8 on consumer CPU (`flowz13`, 8 threads) at `134.4x` chunk / `126.0x` track RTF (`base`, `119.74 MB`) and `160.1x` / `175.0x` (`nano`, `22.37 MB`). Index footprint: `8,580 B/track` (`818 MiB` / 100k tracks) or `66 B/track` for MRL-64 coarse CF (`~63 MiB` / 1M tracks).
- **Retrieval & Ranking (`p6g` 1,000-user zero-leakage ruler, 100% audio-only at inference, zero test-time CF lookup):**
  - Stage 1: Length-adaptive `EB-Ridge` (88%) + CSLS (12%) + Depth-Shrunk LOO -> `Recall@200 = 0.4009` (`89.6%` Hit@200), `Recall@500 = 0.5703` (`96.0%` Hit@500).
  - Stage 2: Top-500 `MLP500` (~6K params, 47 listwise features) -> `0.1614` Flagship (`cap=2`) / `0.1837` Peak (`cap=None`), beating warm 40k-user `EASE^R` (`0.1552`) and commercial APIs (`Tidal v2` `0.1145`, `YTM Radio` `0.1060`).
- **Previously Audited & Excluded (Not Rehashed Here):** Per `docs/PHASE7_V1_1_PREP.md`, earlier audits already excluded `LAST` looping, 2024 encoder-side `TTT`, `LoopCD-Hidden`, `Delta-MHAR`, `mHC`, `Gated Attention`, `Register Tokens`, `Zipformer`, `AudioRWKV`, `PHI-S`, `LeJEPA/SIGReg`, `SF-NorMuon`, `SignRot`, `CLAP-music`, and `Meta Audiobox Aesthetics`. Every entry below is genuinely net-new 2026 frontier work (or a fundamentally distinct 2026 paradigm that supersedes earlier v1 variants).

### The Five Unsolved Structural Bottlenecks (Where 10x Leaps Live)

| Bottleneck | Measured Reality (`p6g` / `encoder_v1` v1.1) | Root Cause of Current Ceiling |
|---|---|---|
| **B1: Stage-2 Oracle Chasm** | `0.1614` vs `0.6573` Oracle@500 (`cap=2`); `0.1837` vs `0.7328` Oracle@500 (`Peak`). Stage-2 captures only **24.6%-25.1%** of candidates Stage-1 already retrieved! | Shared 6K-param `MLP500` (or shallow `SetRankV2` on 47 scalars) cannot inspect raw cross-stream interactions between individual history plays/skips and Top-500 candidates, nor adapt its non-linear decision boundary per user. |
| **B2: Acoustic-Disconnect Bridge** | Worst-100 ROC-AUC = `0.6062` where `train_test_audio_cos = 0.0109` (Spearman `rho = +0.7076, p = 1e-152`). `Tidal v2` rescues 61% of these users. | Deterministic point regression (`audio -> single cf_emb`) collapses multi-scene cultural bridges into a blurry conditional mean `E[z_cf | audio]`. |
| **B3: Weak Skip / Veto Signal** | Closed-form negative-subspace Ridge reaches only `0.5935` `veto/skip-vs-play` AUC (`0.5821` within liked artists). | Within-artist skips stem from micro-structure (irritating intro/vocal timbre, flat energy arc, mix fatigue, session shift), erased by coarse chunk mean-pooling. |
| **B4: Electronic, Underground (`Q1`), Light-User & Strict R6 Ceilings** | `electronic` is #1 worst genre (`0.1259` NDCG, `0.0222` Pure Audio); obscure `Q1` lags `Q4` by `-0.056` AUC & `-28%` R@200; light users (`25-40`) trail `201+` by `-0.041` AUC; `p6g` Strict R6 (`0.2629`) trails `YTM Radio` (`0.3278`). | `3x15s` crops + 4-stem `HTDemucs` blur instrumental synth/electronic mechanics; flat 1-hop RDLAE is sparse on obscure tracks (`139` median users in `electronic`); linear Gaussian Ridge under-models low-data multi-modal posteriors. |
| **B5: Teacher Bottlenecks, 3x15s Blindness & 10M-Track Edge Scale** | v1.1 uses 2023 `MERT-v1-330M`, static 3-group mean-pooling of `OMAR-RQ`, 2024 `AM-RADIO` v1 loss, `3x15s` crops, `818 MiB / 100k` (`8.2 GiB / 1M`) index, and `119.7 MB` `base` ONNX. | Severe pooling bottleneck in frozen masked teachers (`+14%..+37%` mAP stranded in frame/patch tokens), angular dispersion imbalance across teachers, high-Hz fixed framing, and scalar INT8 storage overhead. |

---

## 1. Delusional-Ambition Moonshots: 10x-100x Quality OR 10x-100x Compute/Memory Paradigm Shifts

This section targets order-of-magnitude leaps: **what 2026 frontier paradigm shifts could capture 2x-3x more of the `0.73` Top-500 Oracle, crack the acoustic-disconnect wall, OR slash compute/memory/storage by 10x-100x?**

---

### Moonshot M1: History-to-LoRA Hypernetwork (`Taste2LoRA` - User-to-Weights in One Forward Pass)

- **2026 Citations & Sources:**
  - **Doc-to-LoRA (D2L):** R. Charakorn, E. Cetin, S. Uesaka, R. T. Lange (Sakana AI), *"Doc-to-LoRA: Learning to Instantly Internalize Contexts"*, Feb 2026, ICML 2026 - [arXiv:2602.15902](https://arxiv.org/abs/2602.15902)
  - **SHINE:** Y. Liu et al., *"SHINE: A Scalable In-Context Hypernetwork for Mapping Context to LoRA in a Single Pass"*, Feb 2026 - [arXiv:2602.06358](https://arxiv.org/abs/2602.06358)
  - **On-Device Hyper-Personalization:** S. Augenstein, L. Ding, J. Lee, K. Rush, A. Zhmoginov (Google), *"LoRA-Generating Hypernetworks for On-Device Generative Personalization"*, Sep 2026 - [arXiv:2609.24979](https://arxiv.org/abs/2609.24979)
  - **Late-2026 Diagnostics:** *"Doc2LoRA Provides Decodable Representations..."* (Sep 2026, [arXiv:2609.38374](https://arxiv.org/abs/2609.38374)); *"Doc-to-LoRA Analysis: Query Conditioning, Wrong Facts, and Distractor Interference"* (Nov 2026, [arXiv:2611.30825](https://arxiv.org/abs/2611.30825))
- **What Changed vs 2024-2025:** 2024-2025 hypernetworks (`Text-to-LoRA`) conditioned only on short task descriptions and broke on long, variable-length contexts. In 2026, `Doc-to-LoRA` (ICML 2026), `SHINE`, and Google's on-device LoRA hypernetwork solved **single-pass variable-length context-to-weight distillation** using Perceiver-style cross-attention hyper-encoders emitting multi-layer rank-`r` LoRA weights `(A_l, B_l)` with zero test-time SGD, plus verified linear arithmetic composability in weight space (`LoRA_A + LoRA_B`).
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  - Replace the frozen shared Stage-2 `MLP500` (and augment `EB-Ridge`) with a **User-History-to-LoRA Hypernetwork (`Taste2LoRA`)**:
    1. Input: User's variable-length history `{(e_i, stem_i, dyn_i, actr_i, skip_i)}_{i=1..L}` (`L = 10..500`).
    2. A compact Perceiver-Resampler hypernetwork (~4M params) runs ONE forward pass (`~3-8 ms` on CPU) and emits personalized low-rank LoRA matrices `Delta_W_user = B_u A_u` (`rank=8`, ~16K-32K personalized weights) injected into a shared 3-layer Stage-2 candidate-scoring MLP / cross-stream scorer.
    3. Every user gets a **bespoke non-linear cross-stem + skip-veto decision boundary** (e.g., "loves fast breakbeats ONLY when vocal harshness is low"), evaluated at `O(1)` per candidate with zero SGD.
    4. **Instant Mood/Session Weight Arithmetic (`arXiv:2609.38374`):** Compose `Delta_W_longterm + alpha * Delta_W_last_30min - beta * Delta_W_skips` instantaneously at serving time!
- **Expected Upside (10x Axis - Quality & Personalization Expressivity):** Directly attacks **B1** (Stage-2 Oracle Gap `0.1614 -> 0.6573`) and **B3** (Skip/Veto `0.5935`). Realistic target: `+0.03 to +0.08` Cold NDCG@20 and `+0.08 to +0.15` on `veto/skip-vs-play` AUC.
- **Open Risks & Unknowns:** `arXiv:2611.30825` (Nov 2026) warns of **distractor interference** when compressing noisy multi-topic contexts into a single low-rank adapter; hyper-eclectic `Q4` users may require multi-slot LoRA routing or entropy-scaled rank. Meta-training requires 50k-200k diverse users with strict item-ID invariance to protect Strict `R6`.

---

### Moonshot M2: `TastePFN` - In-Context Amortized Bayesian Foundation Ranker

- **2026 Citations & Sources:**
  - **PFNs for Low-Data Ranking:** D. Vos, S. Bhargav, M. de Rijke, H. Oosterhuis, *"Prior-Data Fitted Networks as Tabular Foundation Models for Ranking in Low-Data Settings"*, ICTIR 2026 - [doi:10.1145/3805713.3820419](https://doi.org/10.1145/3805713.3820419)
  - **TabPFN-3:** Prior Labs, *"TabPFN-3: Technical Report"*, May 2026 - [arXiv:2605.13986](https://arxiv.org/abs/2605.13986) (scales to 1M rows, native relational multi-table inference, test-time "Thinking" compute)
  - **TabPFN-MT:** *"TabPFN-MT: A Natively Multitask In-Context Learner for Tabular Data"*, May 2026
- **What Changed vs 2024-2025:** `TabPFN v2` was limited to ~10k tabular classification/regression rows with no listwise ranking or multi-target relational inference. In 2026, ICTIR 2026 formally extended PFNs to **Learning-to-Rank (LTR) in low-data regimes** (beating tuned GBDTs/MLPs with zero per-user fitting), while `TabPFN-3` & `TabPFN-MT` unlocked relational multi-table and simultaneous multi-target Bayesian posterior inference in one pass.
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  - `eigenrhythm`'s `EB-Ridge` is a hand-derived closed-form **Gaussian linear Bayesian posterior** over `L` labeled tracks. A **Prior-Data Fitted Network (`TastePFN`)** learns the exact **non-linear, multi-modal, heavy-tailed Bayesian posterior predictive distribution** directly from 200k+ real ListenBrainz users **plus** millions of synthetic users generated from rich Structural Causal Priors (eclectic clusters, vocal-haters, BPM-locked electronic DJs, acoustically-disconnected scene-jumpers, sparse `L=15` light users).
  - Inference (1 CPU pass, `20-45 ms` for `L=200` history + `M=500` candidates):
    - Context tokens = user's historical tracks `(cf_emb, mulan_emb, stream_summary, dyn_16, actr, skip_flag, session_id)`.
    - Query tokens = Top-500 candidates `(cf_emb, mulan_emb, stream_summary, dyn_16, artist_group_id)` cross-attending directly to EVERY historical track AND competing candidates!
    - Multi-task posterior (`TabPFN-MT`): emits `[P(play), P(sticky >= 3), P(skip/veto), epistemic_std]` simultaneously for all 500 candidates!
- **Expected Upside (10x Axis - Quality on Light Users + Stage-2 Oracle):** Attacks **B1** (sees raw history-to-candidate multi-stream pairs unlike 47-scalar `SetRankV2`), **B3** (explicit skip-token contrast), and **B4** (automatically subsumes `lam(L)`/`eb_mix(L)` shrinkage for `25-40` light users).
- **Open Risks & Unknowns:** Quadratic `O((L+M)^2)` scaling above `L=500` requires factorized cross-attention (`M` attends to `L` + ISAB over `M`). Must aggressively apply embedding rotation/dropout + synthetic priors during pretraining so it never memorizes warm catalog coordinates and holds Strict `R6`.

---

### Moonshot M3: Acoustic-Engram Conditional Memory (`O(1)` Spectral Motif Tables for 10x Lower Encoder FLOPs)

- **2026 Citation & Source:** DeepSeek-AI, *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*, Jan 2026 - [arXiv:2601.07372](https://arxiv.org/abs/2601.07372)
- **What Changed vs 2024-2025:** Prior sparsity meant MoE (still running heavy dense FFN matmuls). In Jan 2026, DeepSeek proved a **U-shaped scaling law** separating *conditional computation* from *conditional memory* (**Engram**): `O(1)` multi-head hashed N-gram tables prefetched deterministically from cheap host RAM/NVMe (zero FLOPs!) that bypass early-layer static pattern reconstruction and massively boost effective network depth.
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  - Early Conformer layers in `encoder_v1` (`base` 115M) spend huge matmul FLOPs memorizing static local timbres, drum transients, acid 303 sweeps, and chord voicings.
  - Add an **Acoustic-Engram Module** to a tiny **5M-10M compute-parameter `nano-engram` encoder**:
    1. Quantize each 16 Hz frame's pitch/loudness-normalized front-end features via parameter-free **FSQ / SimHash** into discrete micro-IDs `z_t`.
    2. Hash local temporal bigrams/trigrams `(z_{t-1}, z_t)` and delta-CQT harmonic N-grams into `H=4` deterministic `O(1)` lookup tables (`50M-150M` int8 params sitting in mmap RAM/SSD, **zero FLOPs**!) fused via context-gated residuals into layers 1 and 3!
- **Expected Upside (10x Axis - 5x-15x Lower Compute at Equal/Higher Capacity):** Delivers `base` (115M) or `large` (330M) acoustic fidelity at **`nano` (5M-10M) CPU FLOPs** (`>1,000x` realtime on `flowz13` CPU -> index 100k tracks in ~1.5 hours locally with zero Colab!).
- **Open Risks & Unknowns:** Continuous audio is sensitive to quantization boundary jitter under codec/loudness changes (requires multi-head LSH/SimFSQ + heavy `augs.py` jitter during distillation). The ~100 MB mmap table fits desktops/laptops effortlessly but exceeds a 20 MB phone binary.

---

### Moonshot M4: 1-Step MeanFlow / Diffusion Cold-Start Manifold Transport (`DiffCold` + `SourceFlow` + `FdAudio`)

- **2026 Citations & Sources:**
  - **DiffCold:** *"DiffCold: A Diffusion-based Generative Model for Cold-Start Item Recommendation"*, Jun 2026 - [arXiv:2606.12245](https://arxiv.org/abs/2606.12245)
  - **SourceFlow:** *"SourceFlow: Collaborative Source Coupling for Flow-Based Recommendation"*, Nov 2026 - [arXiv:2611.04576](https://arxiv.org/abs/2611.04576)
  - **FdAudio (1-Step MeanFlow + Fréchet-Distance Anchor):** *"FdAudio: MeanFlow-Anchored Fréchet-Distance Post-Training for One-Step Text-to-Audio Generation"*, Jul 2026 - [arXiv:2607.10421](https://arxiv.org/abs/2607.10421)
- **What Changed vs 2024-2025:** 2024-2025 cold-start projectors (`SigLIP`, `AttentiveStatsCFProjector`) used deterministic point mappings `f(audio) -> z_cf`, outputting the conditional mean `E[z_cf | audio]` which collapses multi-scene bridges into dead space between clusters. In 2026:
  - **DiffCold** (Jun 2026) resolved the cold-vs-warm "seesaw dilemma" via conditional diffusion + retrieval-enhanced aggregation.
  - **SourceFlow** (Nov 2026) introduced **collaboratively coupled flow matching** transporting user preference distributions along explicit collaborative velocity fields.
  - **FdAudio** (Jul 2026) proved **MeanFlow** (interval-averaged velocity) + **Fréchet-Distance (FD) distributional post-training** collapses multi-step ODE transport into **ONE SINGLE STEP** while preserving the exact target manifold covariance!
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  1. **1-Step Multi-Hypothesis Cold-Start Transport (`DiffCold` + `MeanFlow` + `FD`):** Train a tiny 2M-param 1-step MeanFlow MLP anchored by a Fréchet-Distance loss matching the exact mean & covariance of the warm 100k-user ListenBrainz RDLAE manifold. Given any unseen 0-play track's audio embedding + `M=4` orthogonal latent seeds, emit `M=4` plausible CF-scene hypotheses `{z_cf^(1)..z_cf^(4)}` in **`0.05 ms` on CPU** and score via `LogSumExp_m`!
  2. **User-Side Bridge Flow (`SourceFlow`):** Transport a user's historical audio embedding distribution along a learned collaborative velocity field `v_theta(x_t, t)` to jump across acoustically disconnected scenes (`train_test_audio_cos = 0.0109`)!
- **Expected Upside (10x Axis - Cracking the Acoustic-Disconnect Barrier):** Directly attacks **B2** (worst-100 AUC `0.6062 -> 0.72+`) and **B4** (closes Strict `R6` gap vs `YTM Radio`: `0.2629 -> 0.34+`).
- **Open Risks & Unknowns:** Multi-hypothesis sampling (`M=4`) multiplies index vectors by `4x` (offset completely by Moonshot M5). Must apply popularity-debiased (`IPS`) coupling + `DiffCold` retrieval anchoring so obscure `Q1` tracks do not hallucinate toward mainstream pop attractors.

---

### Moonshot M5: `TurboQuant` + `LEMUR` + `RaBitQ-SSD` + `SymphonyQG` (25x-50x Compression & `<2 ms` 10M-Track Multi-Stream Retrieval)

- **2026 Citations & Sources:**
  - **TurboQuant:** Google Research, *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*, ICLR 2026 - [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
  - **LEMUR:** E. Jääsaari et al. (Univ. of Helsinki), *"LEMUR: Learned Multi-Vector Retrieval"*, Jan 2026, ICML 2026 - [arXiv:2601.21853](https://arxiv.org/abs/2601.21853)
  - **RaBitQ-SSD:** *"RaBitQ-SSD: Split Codes and Pipelined I/O for SSD-Resident Vector Search"*, Oct 2026 - [arXiv:2610.02652](https://arxiv.org/abs/2610.02652) (plus `Ascend-RaBitQ` May 2026, `RaBitQCache` ICML 2026, `Extended RaBitQ`)
  - **SymphonyQG / FastPlaid / WARP:** `SymphonyQG` ([arXiv:2411.12229](https://arxiv.org/abs/2411.12229), SIMD FastScan quantized graph ANN); `FastPlaid` & `WARP` open-source multi-vector engines.
- **What Changed vs 2024-2025:** `PQ`/`SQ8` needed slow codebook training or broke below 4 bits; `MUVERA` random hashing lost recall on dense multi-vector sets; `PLAID` required heavy custom inverted indexes. In 2026:
  - **TurboQuant (ICLR 2026)** combines random orthogonal rotation (`PolarQuant`) + 1-bit **Quantized Johnson-Lindenstrauss (QJL)** residual error correction for **zero-training, data-oblivious, unbiased inner products at 2.5 to 3.5 bits/dim**!
  - **LEMUR (ICML 2026)** reduces multi-vector MaxSim (`5 streams x 6 temporal tokens = 30 vectors/track`!) via a single-hidden-layer neural map into a **single-vector MIPS search**, delivering an **order-of-magnitude speedup** over `MUVERA`/`PLAID`!
  - **RaBitQ-SSD (Oct 2026)** scales 1-bit split codes directly off NVMe SSD with provable error bounds!
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  1. **LEMUR Stage-1 Multi-Stream Index:** Search `encoder_v1`'s full 30-token `(5x6, 256)` multi-stream tensors in **ONE single-vector dot product**, bringing `--drums-like`, `--vocals-like`, and multi-stream MaxSim into Stage-1 over 1M-10M tracks in `<2 ms`!
  2. **TurboQuant 3-Bit Storage:** Compress `track_compact` from `8,580 B/track` INT8 -> **`~2,900 B/track`** (`280 MiB / 100k`), and coarse `cf_emb` to **`16-80 B/track`** (10M tracks in `160-800 MB` RAM!).
  3. **RaBitQ-SSD + SymphonyQG:** Search a full 10M+ ListenBrainz/MusicBrainz local catalog off laptop NVMe in `<500 MB` RAM using Zen 5 AVX-512 SIMD!
- **Expected Upside (10x-50x Axis - Memory, Storage, Latency + Multi-Stream Stage-1):** Unlocks 10M-track local discovery AND brings full 5-stream acoustic precision directly into Stage-1 retrieval (**B4** `electronic` & **B3** vocal-veto).
- **Open Risks & Unknowns:** `LEMUR`'s supervised reduction can lose recall on out-of-distribution custom `--drums-like` + `--no-vocals` queries unless followed by a `TurboQuant` exact 30-token rescore on Top-1,000 candidates. Needs a small Rust/C++ AVX2/AVX-512 kernel for 3-bit unpacking + QJL popcount.

---

### Moonshot M6: Full-Song Dynamic `3 Hz` Encoding + `BITCOS` `1.485-Bit` Ternary / `nGPT` Native 4-Bit CPU Weights

- **2026 Citations & Sources:**
  - **Breaking the 6.25 Hz Quality Cliff:** *"Probing Low Frame Rate Degradation in Neural Audio Codecs"*, Jun 2026, Interspeech 2026 - [arXiv:2606.16969](https://arxiv.org/abs/2606.16969) (proves the 6.25 Hz cliff was a fixed-clip-duration artifact; smooth quality holds down to `3.1 Hz` and `1.6 Hz`!)
  - **FlexiCodec:** *"FlexiCodec: A Dynamic Neural Audio Codec for Low Frame Rates"*, ICLR 2026 - [arXiv:2510.00981](https://arxiv.org/abs/2510.00981) (dynamic `3 Hz` via adaptive frame merging)
  - **H-Net Dynamic Chunking:** S. Hwang, B. Wang, A. Gu (CMU), *"Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"*, Jul 2025 / 2026 `H-Net++` - [arXiv:2507.07955](https://arxiv.org/abs/2507.07955)
  - **BITCOS:** *"Breaking the 1.58-bit Barrier for Ternary LLMs"*, Sep 2026 - [arXiv:2609.16338](https://arxiv.org/abs/2609.16338) (`1.485 bits/weight` via dense presence bitmap + compacted sign vector exploiting ~51.5% ternary zero sparsity; faster CPU decode!)
  - **nGPT Native 4-Bit:** Fishman et al., *"Normalized Architectures are Natively 4-Bit"*, May 2026, NeurIPS 2026 - [arXiv:2605.06067](https://arxiv.org/abs/2605.06067) (unit-hypersphere weights/activations eliminate outliers -> native 4-bit with zero Hadamard/scaling hacks + ~2x faster convergence!)
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  1. **Full-Song Dynamic `3 Hz` Encoder (`encoder_v2`):** Replace rigid `3 x 15s` chunking (`720` tokens at `16 Hz` covering only 45s) with **H-Net / FlexiCodec differentiable dynamic chunking** merging steady-state bars down to `~3 Hz` (**720 tokens covers an ENTIRE 4-minute song!**). Now `encoder_v2` hears the exact first 10 seconds (skip trigger!), full intro-to-drop tension curve (`electronic`!), and outro at the **same sequence length**.
  2. **Native 4-Bit `nGPT` OR `BITCOS` `1.485-Bit` Distillation:** Constraining `encoder_v1` blocks to `nGPT` unit-hypersphere geometry (`arXiv:2605.06067`) cuts `base` ONNX from `119.7 MB` INT8 -> **`~60 MB` native INT4** (`nano` -> `~11 MB`) with ~2x fewer Stage-1 GPU steps; going all the way to `BITCOS` `1.485-bit` ternary distillation shrinks `base` to **`~21.3 MB`** (`nano` -> **`~3.4 MB`**) with zero-skipping integer-add CPU kernels!
- **Expected Upside (10x Axis - 5.6x-20x Smaller Model + Full-Song Context):** Solves 3x15s blindness (**B3**, **B4**) while shrinking `base` to fit inside a mobile APK.
- **Open Risks & Unknowns:** **Preview vs Full-File Mismatch:** External candidates often resolve only 30s previews; a full-song dynamic encoder MUST train with heavy random-duration cropping (`15s-240s`) or preview-vs-lossless domain leakage returns! `BITCOS` requires custom x86/ARM SIMD kernels (whereas `nGPT` native INT4 works in standard `onnxruntime` INT4 MatMulNBits!).

---

### Moonshot M7: Elastic In-Place Large-Chunk Test-Time Training (`In-Place TTT` + `ETTT` + `ATLAS`) for Stage-2 User Personalization

- **2026 Citations & Sources:**
  - **In-Place TTT (ICLR 2026 Oral!):** Feng et al. (ByteDance Seed & Peking Univ.), *"In-Place Test-Time Training"*, Apr 2026, ICLR 2026 Oral - [arXiv:2604.06169](https://arxiv.org/abs/2604.06169)
  - **Elastic TTT (`ETTT` / `FSM`):** Z. Ma et al., *"Fast Spatial Memory with Elastic Test-Time Training"*, Apr 2026, ECCV 2026 - [arXiv:2604.07350](https://arxiv.org/abs/2604.07350) (Fisher-weighted EWC elastic prior stopping `LaCT` fast-weight catastrophic forgetting)
  - **TTT-E2E:** Tandon et al. (Stanford / UCSD / MIT), *"End-to-End Test-Time Training for Long Context"*, Dec 2025/2026 - [arXiv:2512.23675](https://arxiv.org/abs/2512.23675)
  - **LaCT:** Zhang et al. (MIT & Adobe), *"Test-Time Training Done Right"*, [arXiv:2505.23884](https://arxiv.org/abs/2505.23884); **ATLAS:** Behrouz et al., ICML 2026 - [arXiv:2505.23735](https://arxiv.org/abs/2505.23735)
- **Why This Differs Completely from Rejected 2024 Encoder-Side `TTT`:** Earlier audits killed per-frame `TTT` inside the *audio encoder*. **In-Place TTT (ICLR 2026 Oral)** + **Elastic TTT (`arXiv:2604.07350`)** applies fast weights to the **Stage-2 user reranker (`MLP500`)**:
  - Treat ONLY the final projection matrix `W_out` of `MLP500` (or a 2-layer residual MLP block) as a **Large-Chunk (`LaCT`) fast weight**!
  - At inference time for user `u`, run **ONE single batched chunk update** over user `u`'s entire play/skip history `{(x_i, y_i)}_{i=1..L}` anchored to the global meta-trained initialization `W_0` by **ETTT's diagonal Fisher-weighted elastic prior** `F_0 ||W - W_0||^2` (preventing outlier plays from destroying global calibration!).
  - Notice the mathematical beauty: `EB-Ridge` is literally the **1-layer linear special case** of Elastic In-Place TTT; upgrading to **Elastic In-Place TTT** generalizes `EB-Ridge` to a **multi-layer non-linear meta-learned neural reranker** with `<2 ms` CPU adaptation per user!
- **Expected Upside (10x Axis - Quality on Stage-2 + Skips + Light Users):** Combines the rock-solid Bayesian shrinkage of `EB-Ridge` (via `ETTT`'s Fisher prior) with full non-linear per-user adaptation (**B1**, **B3**, **B4** light users) with almost zero architectural bloat!
- **Open Risks & Unknowns:** Requires second-order meta-learning (`TTT-E2E` bi-level optimization) during offline training over 40k users to learn `W_0` and step-size/Fisher schedules cleanly without instability.

---

## 2. Dedicated Deep-Dive: 2025-2026 Frontier Music & Audio Teacher Models (Beyond `MuQ-MuLan` / `MERT-v1` / `OMAR-RQ` / `CLAP2-L`)

A critical finding of this December 2026 audit is that **`encoder_v1` v1.1's Stage-1 teacher stack (`MERT-v1-330M` from 2023, `MuQ-MuLan` Jan 2025, `OMAR-RQ` Jul 2025, `CLAP2-L` Nov 2026) already has major 2026 upgrades and complementary frontier teachers** - including a **direct `MERT-v2-FullSong` drop-in replacement** and an **Apache-2.0 open music foundation suite (`HeartMuLa`/`HeartCLAP`/`HeartCodec`)**!

### Complete 2025-2026 Audio & Music Teacher Landscape

| ID | Model / Suite | Date & Citation | Hugging Face / Repo | Scale & Frame Rate | License | What Is New vs v1.1 Stack | Priority & Role for `eigenrhythm` |
|---|---|---|---|---|---|---|---|
| **T1** | **`MERT-v2-FullSong` & `MERT-v2-30s`** | 2026 (`YuE2` ecosystem, [arXiv:2609.33757](https://arxiv.org/abs/2609.33757)) | `m-a-p/MERT-v2-FullSong`, `m-a-p/MERT-v2-30s` | **632M**, 24L, 1024-d, **25 Hz** on 24 kHz mono, **30s-360s full-song context!** | `CC BY-NC 4.0` | **Directly supersedes 2023 `MERT-v1-330M`!** Leads **13-14/15 MARBLE tasks** (`90.69%` GTZAN); native full-song context captures long-range structure, key, chords, & instrumentation. | **#1 IMMEDIATE PROBE:** Drop-in Stage-1 teacher replacing `MERT-v1-330M`! Probe on `bench_p6` before launching `#530`. |
| **T2** | **`HeartMuLa` Suite (`HeartCLAP`, `HeartCodec`, `HeartTranscriptor`)** | Jan 2026 ([arXiv:2601.10547](https://arxiv.org/abs/2601.10547)) | `HeartMuLa/HeartCodec-oss`, `HeartTranscriptor-oss`, `HeartMuLa-RL-oss-3B`, `heartlib` | `HeartCodec`: **12.5 Hz** on 48 kHz (fuses MuEncoder + WavLM + Whisper); `HeartCLAP` audio-text | **Apache 2.0!** | **First frontier Apache-2.0 music suite** (unblocks commercial/permissive licensing vs `CC BY-NC` on OMAR-RQ/MuQ/MERT-v2!). `HeartCodec` fuses acoustic + vocal/phonetic + semantic cues at 12.5 Hz; `HeartTranscriptor` extracts lyrics! | **#2 HIGH-ROI PROBE:** Probe `HeartCLAP` & `HeartCodec` continuous encoder latents on `bench_p6` + test permissive Apache-2.0 teacher path! |
| **T3** | **`CLAP2` Full Family (`LAION-Audio-XL`)** | Nov 2026 ([arXiv:2611.11592](https://arxiv.org/abs/2611.11592)) | `laion/clap2-{large,medium,small,xs,xxs}-audioxl-s1B` | `27.3M` (`XXS`) to `340.1M` (`L`) on **366M pairs**, **`NaFlex` ViT audio encoder!** | Open research | Already promoted in `#542` (`+19.7%` Cold / `+26.0%` Sticky!), **BUT** v1.1 only extracts its final pooled vector! Its `NaFlex` ViT natively handles variable-length audio & exposes **dense 2D spectrogram patch tokens**! | **UNLOCK HIDDEN SIGNAL:** Extract `CLAP2-L` `NaFlex` patch tokens + multi-layer features (Section 3) & benchmark `CLAP2-XXS` (27M) vs `encoder_v1 nano`! |
| **T4** | **`AudioFM` (Google Research / DeepMind)** | Oct 2026 ([arXiv:2610.34183](https://arxiv.org/abs/2610.34183)) | Paper + OpenReview (weights check pending) | Scaled ViT/Conformer audio FM | TBD | Unifies **recording-level contrast + patch-wise masked latent discrimination + temporal neighbor consistency** in one model; 2026 SOTA across global scenes & fine events. | **PROBE / ADOPT OBJECTIVE:** Even before weights land, add `AudioFM`'s 3-term SSL loss directly to Stage-1 `encoder_v1` training! |
| **T5** | **`Music Flamingo` (`2601`) & `MusicTwins`** | Nov 2025 / Jan & Oct 2026 ([arXiv:2511.10289](https://arxiv.org/abs/2511.10289), [arXiv:2610.32495](https://arxiv.org/abs/2610.32495)) | `nvidia/music-flamingo-2601-hf` | **8B** (`AF-Whisper` + `Qwen2.5-7B`), trained on `MF-Skills`/`MF-Think` with GRPO | Research / NVIDIA Open | Deepest 2026 open reasoning over harmony, structure, timbre, lyrics, cultural scene, and (`MusicTwins`) **persona-specific emotional/preference reactions**! | **OFFLINE CRITIC TEACHER:** Generate structured skip-reason & subgenre critique labels (`critique_16`) offline on hard in-album play-vs-skip pairs (**B3**)! |
| **T6** | **`ACE-Step 1.5` & `FullDiT` & `DiffRhythm 2`** | Oct 2025 - Aug 2026 ([arXiv:2602.00744](https://arxiv.org/abs/2602.00744), [arXiv:2608.08787](https://arxiv.org/abs/2608.08787), [arXiv:2510.22950](https://arxiv.org/abs/2510.22950)) | `ACE-Step/Ace-Step1.5`, `DiffRhythm` | `ACE-Step 1.5`: 1D waveform VAE + dedicated **timbre/reference encoder** + DiT; `FullDiT`: 8B 48 kHz stereo | Open (`ACE-Step` Apache 2.0!) | **Generative-to-discriminative transfer:** Trained to synthesize full stereo mixes, so their timbre encoders & `t=0.15` mid-DiT blocks encode mix punch, stereo depth, synth texture, & arrangement invisible to taggers! | **PROBE ON `electronic`:** Run 1-step `t=0.15` mid-block DiT & `ACE-Step 1.5` timbre-encoder probe on `bench_p6` (`electronic` & `Pure Audio`)! |
| **T7** | **`SongFormer` & `AllMusicCaps`** | Oct 2025 / Aug 2026 ([arXiv:2510.02797](https://arxiv.org/abs/2510.02797), [arXiv:2608.25244](https://arxiv.org/abs/2608.25244)) | `SongFormBench` / MTG-UPF `AllMusicCaps` | Multi-window SSL (`30s + 420s`) + MTG-UPF scaled music captioning | Open research | `SongFormer` proves fusing **short (30s) + long (420s)** SSL windows unlocks structural boundaries (verse/chorus/drop). `AllMusicCaps` (from `OMAR-RQ`'s own lab!) massively upgrades music-text supervision. | **STRUCTURE & VIBE UPGRADE:** Use `SongFormer` boundary/function targets for `trajectory_6` & `AllMusicCaps` for `--vibe` alignment! |
| **T8** | **`UniAE-MoE`, `OpenBEATs`, `Dasheng 1.2B`, `Qwen3.5-Omni`** | Jul 2025 - Sep 2026 ([arXiv:2609.39199](https://arxiv.org/abs/2609.39199), [arXiv:2507.14129](https://arxiv.org/abs/2507.14129), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)) | `UniAE-MoE`, `OpenBEATs`, `Qwen3-Omni-Captioner` | `Dasheng`: up to `1.2B` MAE + spatial; `UniAE-MoE`: MoE audio encoder; `Qwen3.5-Omni`: Hybrid MoE | Mostly Apache 2.0 / MIT | `OpenBEATs` (WASPAA/Jul 2026) is fully open-source; `MiDashengLM-Spatial` adds stereo/spatial perception; `UniAE-MoE` routes speech/vocal vs instrumental experts cleanly. | **SPATIAL / VOCAL AUXILIARY:** Probe `MiDashengLM-Spatial` / `Qwen3-Omni-Captioner` for stereo production & dense track captioning. |
| **T9** | **`OMAR-RQ` Checkpoint Family** | Jul 2025 ([arXiv:2507.03482](https://arxiv.org/abs/2507.03482)) | `mtg-upf/omar-rq-{multifeature-25hz-fsq,multicodebook,base}` | Up to 580M architecture (24L Conformer, 25 Hz, 330k+ hrs) | `CC BY-NC-SA 4.0` | Still the #1 fine-grained pitch/chord/beat SSL teacher alongside `MERT-v2`, **especially** `multicodebook` vs `multifeature-25hz-fsq` when un-pooled (Section 3)! | **KEEP + SQUEEZE 3x HARDER:** Stop time-mean-pooling its 24 layers! Apply Section 3 (`C-RADIOv4` + `ALF` + `EP`). |

---

## 3. Dedicated Deep-Dive: Frontier 2025-2026 Techniques for Squeezing 2x-10x More Signal Out of Existing Frozen Audio Teachers

Even WITHOUT adding a single new teacher checkpoint, **2025-2026 research proves `eigenrhythm` is currently leaving a massive fraction of `OMAR-RQ`, `MERT-v1/v2`, `MuQ-MuLan`, and `CLAP2-L`'s signal on the table** due to (a) naive global/chunk time-mean-pooling, (b) static 3-group layer averaging, (c) unnormalized multi-teacher angular dispersion in `AM-RADIO` v1, and (d) discarding the pre-L2 whitened norm!

### S1. `C-RADIOv4` (`arXiv:2601.17237`, Jan 2026): Three Drop-In Fixes for `AMRadioMultiTeacherLoss`
- **2026 Citation:** NVIDIA Research, *"C-RADIOv4 Technical Report"*, Jan 2026 - [arXiv:2601.17237](https://arxiv.org/abs/2601.17237) (building on `RADIOv2.5` CVPR 2025)
- **Delta vs 2024 `AM-RADIO` (currently implemented in `encoder_v1/distill.py`):**
  1. **Balanced Summary Loss (Angular Dispersion Normalization):** `C-RADIOv4` discovered that contrastive language-aligned teachers occupy narrow hyperspherical cones (e.g., `SigLIP2` angular dispersion `Theta = 0.694`) while masked/SSL geometry teachers occupy wide cones (`DINOv3` `Theta = 2.186` - **3.15x wider**!). Without dividing each teacher's cosine alignment loss by its running measured angular dispersion `sigma^(k)`, SSL teachers (`OMAR-RQ`, `MERT`) **drown out** contrastive teachers (`CLAP2-L`, `MuQ-MuLan`) during Stage-1 distillation - even with homoscedastic log-var weighting! **Fix:** Normalize every teacher's summary cosine loss by running `sigma^(k)` (5 lines of code in `distill.py`!).
  2. **Shift-Equivariant Temporal Distillation + Shift-Equivariant MESA:** Regressing student features directly onto fixed `0..15s` teacher crops forces the student to memorize teacher window-edge boundary glitches. `C-RADIOv4` feeds **independently time-shifted overlapping crops** to student vs each teacher, maps frame indices exactly (`F_{S->T}` without interpolation blur), and computes frame-level distillation ONLY over the exact overlapping valid region `Omega`, paired with a Shift-Equivariant EMA student consistency anchor (`MESA`)!
  3. **Stochastic Multi-Duration Partition Training:** Eliminates **"resolution mode switching"** (where `encoder_v1` sees `15s` while `MuQ-MuLan`/`CLAP2` see `10s` and `MERT-v2-FullSong` sees `30-360s`) by sampling stochastic clip durations `{5s, 10s, 15s, 30s}` simultaneously against all teachers!
- **Expected Upside:** Cleaner multi-teacher Pareto frontier in `nano` (18M) and `base` (115M) with **zero inference cost**; prevents `OMAR-RQ` from diluting `CLAP2-L` (`+19.7%` Cold / `+26.0%` Sticky gain!).
- **Open Risks:** Shift-equivariant overlap crops slightly reduce effective frames per batch (`~80%` overlap); verify `MERT-v2`/`OMAR-RQ` exact hop stride alignment (`25 Hz` vs student `16 Hz` via exact timestamp indexing or `12.5 Hz` / `25 Hz` matching).

### S2. Breaking the Frozen-Encoder Pooling Bottleneck (`ProtoBin`, `EfficientProbing`, `ALF`, `Multi-Layer Attentive Probing`)
- **2026 Citations:**
  - **Unmute the Patch Tokens (`ProtoBin`):** Rauch et al., *"Unmute the Patch Tokens: Rethinking Probing in Multi-Label Audio Classification"*, [arXiv:2509.24901](https://arxiv.org/abs/2509.24901) (May 2026 update)
  - **Efficient Probing (`EP`):** Psomas et al., *"Attention, Please! Revisiting Attentive Probing Through the Lens of Efficiency"*, ICLR 2026 - [arXiv:2506.10178](https://arxiv.org/abs/2506.10178)
  - **Multi-Layer Attentive Probing for Audio:** Miron et al., *"Multi-layer attentive probing improves transfer of audio representations for bioacoustics"*, May 2026 - [arXiv:2605.10494](https://arxiv.org/abs/2605.10494)
  - **Attentive Multilayer Fusion (`ALF`):** Ciernik et al., *"Attentive multilayer fusion for vision transformers"*, Jan 2026 - [arXiv:2601.09322](https://arxiv.org/abs/2601.09322)
- **Measured 2026 Proof (Why `eigenrhythm`'s Current Extraction Bleeds Signal):**
  - `ProtoBin` (`2509.24901`) beats linear/mean-pooling on frozen audio encoders by **`+14.41%` mAP** on general audio and **up to `+37%` mAP** on masked audio encoders (`Bird-MAE`)!
  - `Efficient Probing (EP)` (ICLR 2026, `2506.10178`) beats mean/linear pooling by **up to `+24.3%` top-1 accuracy** specifically on **masked-modeling encoders** (like `OMAR-RQ`, `MERT-v1/v2`, `MuQ`, `Dasheng`) because masked pretraining stores localized discriminative cues inside individual time/patch tokens rather than global averages!
- **Concrete Transfer to `eigenrhythm` (Zero New Teachers Needed!):**
  1. **Unmute `OMAR-RQ`, `MERT-v2`, & `CLAP2-L` (`NaFlex`) Tokens during Stage-1 Distillation:** Stop collapsing `OMAR-RQ` (`25 Hz`, `375` frames per 15s) into coarse means before distillation! Distill directly at **frame level** (or `K=15` 1s attentive summary tokens) using `EP`'s parameter-free multi-query cross-attention (which drops redundant `W_Q, W_K` projections!).
  2. **Replace Static 3-Group Averaging (`0-7, 8-15, 16-23`) with Dynamic `ALF` (`2601.09322`)**: A transient snare hit or synth pluck lives in layers 2-5, a chord change in layers 9-14, and genre/mood in layers 18-23. Applying lightweight **per-frame Attentive Multilayer Fusion (`ALF`)** across all 24 frozen layers of `OMAR-RQ` / `MERT-v2` before distilling into `encoder_v1` extracts content-dependent depth signatures (and immediately upgrades `bench_p6`'s `AttentiveStatsCFProjector` on existing cached multi-layer features!).
  3. **Unmute `CLAP2-L`'s `NaFlex` 2D Spectrogram Patch Tokens:** Extract `CLAP2-L`'s pre-pool patch tokens (both frequency-band pooled = sub/bass/mid/air AND time-pooled = `K=6` windows!) so `encoder_v1` distills **time-and-frequency-localized `CLAP2` semantics** instead of one smeared 15s vector!
- **Expected Upside:** Massive lift in `Pure Audio` NDCG (`0.0492 -> 0.08+`), `electronic` subgenre separation, and within-artist skip discrimination (**B3**, **B4**) from the exact same frozen teachers!
- **Open Risks:** Caching raw 24-layer x 375-frame tensors to disk is huge; solution is either on-the-fly Colab H100/A100 teacher forward passes during Stage-1 distillation (`ShardedTarDistillDataset`) or caching `ALF`-compressed `(K=6..15)` tokens.

### S3. `Whitening Inverts the Hierarchy` (`arXiv:2609.23117`) + `IsoLM` ZCA (`arXiv:2612.17062`) + `FCCA` (`arXiv:2609.00762`)
- **2026 Citations:**
  - **Whitening Norm Inversion:** M. Ahnouch & L. Elaachak, *"Whitening Inverts the Hierarchy: What the Norm of a Whitened Embedding Measures"*, Sep 2026 - [arXiv:2609.23117](https://arxiv.org/abs/2609.23117)
  - **IsoLM (Float32 ZCA Isotropization):** *"From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models"*, Dec 2026 - [arXiv:2612.17062](https://arxiv.org/abs/2612.17062)
  - **FCCA:** *"Frozen Cores Need Task Signal: Fisher-Whitened Cross-Covariance for Low-Resource Adaptation"*, Sep 2026 - [arXiv:2609.00762](https://arxiv.org/abs/2609.00762)
- **What Changed vs 2024-2025 (Shocking Insight Directly Relevant to `eigenrhythm`!):**
  - `eigenrhythm` already discovered empirically in `#542` that whitening `CLAP2-L` & `MuQ-MuLan` (`drop_pc1=True, power=0.50`, then L2-normalizing) yields massive Cold/Sticky lifts.
  - **`arXiv:2609.23117` (Sep 2026) proves mathematically what whitening actually does:** Post-hoc whitening inverts the spectral hierarchy so that **the squared norm `||z_white||^2` BEFORE L2-normalization is an exact Mahalanobis measure of semantic atypicality**!
- **Concrete Transfer to `eigenrhythm` (Immediate Zero-GPU Win!):**
  1. **Stop Throwing Away `||z_white||^2`!** When `eigenrhythm` L2-normalizes whitened `CLAP2-L` and `MuQ-MuLan` embeddings, it discards a **100% audio-only, zero-CF undergroundness / acoustic atypicality / avant-garde novelty score**! Expose `log(||z_white_clap2||)` and `log(||z_white_mulan||)` as explicit Stage-2 features (and `encoder_v1` scalars) to help Stage-2 distinguish obscure `Q1` underground tracks (`B4`) and high-novelty skips (`B3`)!
  2. **Eigenvalue-Floored Float32 ZCA (`IsoLM` Dec 2026) + `FCCA` (`2609.00762`):** Replace ad-hoc `drop_pc1=True` with Ledoit-Wolf shrinkage float32 ZCA whitening (eliminating narrow contrastive cones without blowing up near-zero noise eigenvalues), and test `FCCA` (signed input-error Fisher-whitened cross-covariance via QR) to fit low-rank task-aligned projectors over frozen `CLAP2-L` + `OMAR-RQ` + `MERT-v2` features on low-data splits!
- **Expected Upside:** Immediate local CPU win on `bench_p6` (`Q1` obscure calibration, `IPS Cold`, `Novelty@20`, and cleaner multi-teacher covariance before Stage-1 distillation).
- **Open Risks:** Out-of-domain tracks with bad mastering/clipping can spike `||z_white||^2` for artifact reasons rather than musical novelty; decouple codec/loudness artifacts via `augs.py` norm consistency.

### S4. Label-Free Optimal Layer & Geometry Selection (`What Makes a Good Layer?` + NeurIPS 2026 Best Paper + `iREPA`)
- **2026 Citations:**
  - **Layer-Wise Music FM Analysis:** *"What Makes a Good Layer? Assessing the Layer-Wise Intrinsic Properties of Music Foundation Models"*, Aug 2026 - [arXiv:2608.14819](https://arxiv.org/abs/2608.14819)
  - **NeurIPS 2026 Best Paper (Main Track):** N. A. Cayco-Gajic & A. Pellegrino, *"Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds"*, Mar 2026 / NeurIPS 2026 Best Paper - [arXiv:2603.28764](https://arxiv.org/abs/2603.28764)
  - **iREPA:** *"What matters for Representation Alignment: Global Information or Spatial Structure?"*, ICLR 2026 - [arXiv:2512.10794](https://arxiv.org/abs/2512.10794)
- **Concrete Transfer to `eigenrhythm`:**
  1. **Pitch-Transposition Equivariance Layer Selection (`2608.14819`):** Proves standard intrinsic-dimension/curvature metrics track genre/mood/beat layers across `MERT`/`MuQ`/`OMAR-RQ`/`CLAP` but **fail completely on tonal tasks (key/chords)**; measuring **pitch-transposition equivariance** (consistency of latent rotation under `+/- k` semitone pitch shifts) pinpoints the exact optimal tonal layers label-free! Use this to select exact teacher layers for `encoder_v1`'s harmony (`other`/`bass`) vs timbre (`mix`/`drums`) vs semantic (`mulan`/`cf`) heads *and* as a 30-second Phase 7 checkpoint health gate!
  2. **Riemannian Manifold Alignment (`NeurIPS 2026 Best Paper`, `2603.28764`) + `iREPA` (`2512.10794`):** Instead of only matching flat ambient cosines in `AMRadioMultiTeacherLoss`, match **pairwise token/track geodesic & structural affinity matrices** (`iREPA` 2D time-stream Gram matching + local neighborhood metric similarity on the statistical manifold), preserving the exact curved geometry of each teacher!
- **Expected Upside:** Eliminates guesswork in multi-layer extraction across 24-layer teachers (`OMAR-RQ`, `MERT-v2`) and strengthens intra-track structural contrast (`verse vs drop`).
- **Open Risks:** Computing exact Riemannian geodesics per batch is expensive; approximate cleanly via k-NN diffusion distance / local Gram-matrix affinity matching inside each mini-batch (`B=128..256`).

### S5. Cross-Teacher Optimal Transport (`FlashSinkhorn` / `AMRD` / `Token-to-Frame KD`) & `L^3AE` Audio-Regularized CF Teacher Targets
- **2026 Citations:**
  - **FlashSinkhorn:** *"FlashSinkhorn: IO-Aware Entropic Optimal Transport on GPU"*, Feb 2026 - [arXiv:2602.03067](https://arxiv.org/abs/2602.03067)
  - **AMRD:** *"Adaptive Multi-Teacher Relational Distillation"*, Jul 2026 - [arXiv:2607.25289](https://arxiv.org/abs/2607.25289)
  - **Token-to-Frame KD:** *"CTC-Based Token-to-Frame Knowledge Distillation"*, Dec 2026 - [arXiv:2612.14442](https://arxiv.org/abs/2612.14442)
  - **`L^3AE` Closed-Form Semantic Linear Autoencoder:** Moon et al., *"LLM-Enhanced Linear Autoencoders for Recommendation"*, [arXiv:2508.13500](https://arxiv.org/abs/2508.13500) (plus `FEASE` [arXiv:2504.02288](https://arxiv.org/abs/2504.02288))
- **Concrete Transfer to `eigenrhythm`:**
  1. **FlashSinkhorn Asynchronous Teacher Alignment (`2602.03067`):** Align heterogeneous teacher frame rates (`25 Hz` `OMAR-RQ`/`MERT-v2` vs `12.5 Hz` `HeartCodec` vs `NaFlex` `CLAP2-L` patches) to `encoder_v1`'s `16 Hz` frames via GPU-fused entropic optimal transport soft couplings!
  2. **AMRD Dynamic Batch Relational Weighting (`2607.25289`):** Adaptively weight each teacher *per audio clip* based on inter-sample relational confidence (e.g., trust `CLAP2-L` + `MERT-v2` more on instrumental electronic tracks; trust `MuQ-MuLan` + `HeartCodec` more on vocal pop/hip-hop!).
  3. **`L^3AE` Closed-Form Audio-Regularized RDLAE for Stage-2 CF Teacher Construction (`2508.13500`):** Currently `bench_p6` fits `RDLAE` purely on sparse 40k ListenBrainz co-listening (`electronic` has only `139` median users/track, causing noisy CF targets for `encoder_v1` Stage-2!). Using `L^3AE`'s **exact closed-form two-phase regularization** (Phase 1: dense frozen `CLAP2-L + MERT-v2 + OMAR-RQ` item-to-item correlation matrix; Phase 2: closed-form `RDLAE` regularized toward the audio correlation matrix!) denoises sparse underground `Q1` and `electronic` CF targets **before** Stage-2 distillation!
- **Expected Upside:** Directly fixes the sparse-graph ceiling in `electronic` and `Q1` obscure users (**B4**) at zero extra inference cost.
- **Open Risks:** Over-regularizing `RDLAE` toward audio correlation could weaken non-acoustic cultural bridges (**B2**); tune the `L^3AE` shrinkage strength strictly on disjoint internal val users (`600`) monitoring Worst-100 AUC and `Q1` Recall@200!

---

## 4. 2026 LLM & Transformer Frontier Transfers

Casting wide across 2026 core Transformer, SSM, optimization, post-training RL, and representation geometry research:

### L1. Kimi Attention Residuals (`AttnRes` / `Block AttnRes`)
- **2026 Citation:** Kimi Team (Moonshot AI), *"Attention Residuals"*, Mar 2026 - [arXiv:2603.15031](https://arxiv.org/abs/2603.15031)
- **Delta vs 2024-2025:** `encoder_v1` v1.1 added static `PerHeadLayerWeighting` only at the model *exit*. `Block AttnRes` replaces uniform PreNorm residual summation *inside the backbone* with lightweight **input-dependent softmax attention over earlier layer blocks** (e.g., 4 blocks of 3 layers, ~3 KB extra params, 100% ONNX opset-18 friendly).
- **Transfer to `eigenrhythm`:** Deep Conformer layers analyzing drops/vocals dynamically query crisp early timbre/transient features from Block 1 on a per-frame basis, lifting multi-head fidelity across all 5 serving heads at `<1%` latency overhead.
- **Open Risks:** Slight training activation memory bump; verify dynamic INT8 quantization parity on depth-attention softmax weights.

### L2. `Mamba-3` (Complex-Valued MIMO State-Space Models) for Rhythmic & Harmonic Periodicity
- **2026 Citation:** *"Mamba-3: Improved Sequence Modeling using State Space Principles"*, Mar 2026 - [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- **Delta vs 2024-2025:** Supersedes real-valued SSMs (`Mamba-1/2`, rejected `AudioRWKV`) that failed at phase/state tracking. **Mamba-3** introduces **complex-valued state updates** (native oscillators!) + improved discretization + **MIMO** formulation at zero extra decode latency.
- **Transfer to `eigenrhythm`:** Music is coupled oscillators (BPM, 4/4/7/8 meter, 16-bar synth filter sweeps). Replacing `ConvModule` (`k=15`, ~0.9s window) in half of `encoder_v1`'s blocks with real-2x2-rotation-lowered Complex-MIMO Mamba-3 (or using Mamba-3 over user listening timelines) tracks long-range groove & tempo in `O(T)` time (**B4 `electronic`**).
- **Open Risks:** Lowering complex scans to pure ONNX CPU ops must be benchmarked against `ConvModule` to ensure zero latency regression.

### L3. `DIFF V2` Noise-Cancelling Attention & Disentangled Routing/Filtering Attention
- **2026 Citations:**
  - **Differential Transformer V2 (`DIFF V2`):** T. Ye, L. Dong, Y. Sun, F. Wei (Microsoft Research, 2026) - removes per-head RMSNorm instability, drops custom kernels (native FlashAttention speed), and adds token-specific head-wise `lambda`!
  - **Routing & Filtering Structure of Attention:** *"The Routing and Filtering Structure of Attention"*, May 2026 - [arXiv:2605.18826](https://arxiv.org/abs/2605.18826) (canonical decomposition of `QK^T` into low-rank skew-symmetric directional routing + symmetric similarity filtering)
- **Transfer to `eigenrhythm`:**
  - In `encoder_v1`: `DIFF V2`'s noise-cancelling attention subtracts background mix clutter (reverb/drums) to isolate vocal/bass/melody stems inside a single forward pass AND cuts activation outliers (boosting INT8/INT4 parity!), while `2605.18826`'s symmetric (`Q=K`) / low-rank skew-symmetric head split cuts attention FLOPs 15-30%.
  - In Stage-2 Reranking: symmetric heads model candidate redundancy/diversity (`cap=2`), skew-symmetric heads model pairwise ranking dominance ("A beats B")!
- **Open Risks:** Apply `Q=K` symmetric tying only to self-attention, never cross-attention; verify `DIFF V2`'s extra `Q_2` projection parameter overhead on `nano` (18M).

### L4. `Manifold Muon` (`Different Layers, Different Manifolds`) & `DiSC` / `FlattenGPT`
- **2026 Citations:**
  - **Manifold Muon:** *"Different Layers, Different Manifolds: Module-Wise Weight-Space Geometry in Transformer Optimization"*, Jun 2026 - [arXiv:2606.13276](https://arxiv.org/abs/2606.13276)
  - **DiSC & FlattenGPT:** ICML 2026 Spotlights (*Distillation via Split Contexts*; *FlattenGPT* depth compression)
- **Delta vs Rejected `SF-NorMuon`:** Earlier audit rejected uniform `SF-NorMuon` because uniform spectral normalization hurt MLP/head convergence. `arXiv:2606.13276` (Jun 2026) proved **module-wise asymmetry**: **Stiefel manifold** on attention matrices + **DGram manifold** on MLPs prevents singular-value explosion and softmax saturation! Meanwhile, `FlattenGPT` (ICML 2026) enables post-training depth flattening (`12L -> 8L` on `base`) for 1.5x faster CPU serving with minimal parity loss.
- **Open Risks:** Optimizer complexity vs rock-solid `AdamW + WSD + ModelEMA`; only promote if Colab Phase 7 ablations show clear >=1.5x sample-efficiency win.

### L5. Titans / `MIRAS` (`Yaad` Huber Memory) for Continual Listening Streams
- **2026 Citation:** A. Behrouz, P. Zhong, V. Mirrokni (Google Research), *"Titans"*, *"MIRAS"*, & *"Nested Learning"* (2025-2026: `Moneta`, `Yaad`, `Memora`, `Hope`).
- **Transfer to `eigenrhythm`:** Replace static scalar ACT-R decay (`sum (t-t_k)^-d`) with a tiny 32K-param **MIRAS-`Yaad` Neural Taste Memory** updated sequentially across the user's play/skip stream using a **Huber/L1 robust attentional bias** (so party/outlier plays don't corrupt taste, surprise repeat listens trigger momentum updates, and skips apply signed repulsive updates) in `<1 ms` per scrobble!
- **Open Risks:** Biggest gains appear on real timestamped chronological/live streams (`overall_chrono`, `library.db`) rather than timestamp-sparse ListenBrainz snapshots.

### L6. `Listwise Policy Optimization (LPO)` + `Range-GRPO` + `GPRL` for Implicit Feedback & Bandit RL
- **2026 Citations:**
  - **LPO:** *"Listwise Policy Optimization: Group-based RLVR as Target-Projection on the LLM Response Simplex"*, May 2026 - [arXiv:2605.06139](https://arxiv.org/abs/2605.06139)
  - **Range-GRPO:** *"Range-GRPO: Policy Optimization via Pairwise Relations among Reward Intervals"*, Oct 2026 - [arXiv:2610.00392](https://arxiv.org/abs/2610.00392)
  - **GPRL / Ranking Reward Models:** Jan-Oct 2026 (multi-dimensional preference subspaces preventing single-axis reward hacking & diversity collapse)
- **Transfer to `eigenrhythm`:** In implicit listening logs, an unplayed track is NOT a confirmed negative (`reward in [0.0, 0.4]`), a skip is `[-1.0, -0.6]`, 1 play is `[0.4, 0.7]`, sticky `>=3` is `[0.85, 1.0]`. Training Stage-2 with **`Range-GRPO` interval pairwise advantages** stops the reranker from burying unexposed underground gems (`Q1`), while **`LPO` simplex target-projection + `GPRL` multi-axis rewards** natively co-optimize relevance, `ua@20` diversity, and `IPS` novelty without greedy `cap=2` truncation!
- **Open Risks:** Interval bounds require careful calibration on internal val (`600` users) to avoid overly flat gradients.

### L7. Platonic JEPA Rotation + `Spherical Steering` + `dRAE` Hyper-Spherical Codes
- **2026 Citations:**
  - **Platonic JEPA Theorem:** R. Balestriero & Y. LeCun, *"Proving and Improving the Platonic Representation Hypothesis with JEPAs"*, Oct 2026 - [arXiv:2610.39302](https://arxiv.org/abs/2610.39302)
  - **Spherical Steering:** You et al., *"Spherical Steering: Geometry-Aware Activation Rotation for Language Models"*, Feb 2026, ICML 2026 - [arXiv:2602.08169](https://arxiv.org/abs/2602.08169)
  - **dRAE:** *"dRAE: Representation Autoencoder with Hyper-Spherical Codes"*, Jul 2026 - [arXiv:2607.22148](https://arxiv.org/abs/2607.22148)
- **Transfer to `eigenrhythm`:**
  1. **Orthogonal Procrustes Pre-Alignment (`2610.39302`):** Align shared subspaces across Stage-1 teachers (`OMAR-RQ`, `MERT-v2`, `CLAP2-L`, `MuQ-MuLan`) up to an orthogonal rotation before distillation so teachers cooperate instead of fighting over basis orientation.
  2. **Geodesic Spherical Steering (`2602.08169`):** Replace additive vector subtraction/blending in `user_neg_items` (skip avoidance), `--vibe`, and `/api/radio/{id}` with **confidence-gated hyperspherical geodesic rotation**, avoiding off-manifold norm collapse (**B3** immediate CPU experiment!).
- **Open Risks:** Only align mutual-information subspaces; keep modality-unique dimensions orthogonal.

### L8. `CRAM` (Classical Energy-Based Associative Memory) for Joint 20-Track Crate Optimization
- **2026 Citation:** Prefrontal, *"Classical Energies Learn to Reason 1,000x Faster than Looped Models"*, Nov 2026 - [arXiv:2611.17309](https://arxiv.org/abs/2611.17309)
- **Transfer to `eigenrhythm`:** Replace greedy post-hoc `cap=2` truncation (which costs `-0.0223` NDCG@20: `0.1837 -> 0.1614`!) with a `<1 ms` **CRAM continuous energy relaxation solver** over the Top-500 candidate graph jointly optimizing relevance, `cap=2` artist dispersion, `ILD@20`, `Genre KL@20`, BPM/energy arc, and bandit epistemic exploration!
- **Open Risks:** Re-orders Stage-2 outputs only; ensure constraint weights don't dilute Top-1 `MRR`.

---

## 5. 2026 Audio-Generation, Codecs & World-Model Frontier Transfers

### A1. `Music-JEPA` Predictive World-Model Objective & Musical Surprise Curve
- **2026 Citation:** Z. Wang, K. Fang, Y. LeCun (NYU / MBZUAI / McGill / AMI Labs), *"Music-JEPA: Learning a World Model of Sound from Action"*, Jul 2026 - [arXiv:2607.22000](https://arxiv.org/abs/2607.22000)
- **Delta vs 2024-2025:** Masked token prediction wastes capacity reconstructing stochastic cymbal/reverb texture; `Music-JEPA` predicts *future latent musical states* conditioned on transitions, capturing beat, tension/release, and harmonic motion cleanly.
- **Transfer to `eigenrhythm`:** Add a **training-only Next-Window Latent Predictor (`early -> peak` & `k -> k+1`)** to `encoder_v1` Stage 1, AND export a 4-scalar **`jepa_surprise` serving head** (predictability vs surprise curve across bars!). Directly quantifies monotonous loop vs evolving drop (**B4 `electronic`**) and formulaic vs jarring intros (**B3 skips**)!
- **Open Risks:** Needs clean EMA predictor schedule (already stabilized by Stage-1 multi-teacher anchors).

### A2. `MuS3D` Iterative Stem Discovery (Beyond Fixed 4-Stem `HTDemucs`)
- **2026 Citation:** V. Kallinen, E. Moliner, L. Juvela, V. Välimäki, *"Music Source Separation via Stem Discovery (MuS3D)"*, Sep 2026 - [arXiv:2609.30912](https://arxiv.org/abs/2609.30912)
- **Delta vs 2024-2025:** `HTDemucs` forces EVERY song into rigid 4 stems (`drums, bass, vocals, other`). In **electronic, ambient, orchestral, and hyperpop**, 80% of the track (lead supersaws, pads, arps, acid bass, FX) gets dumped into one undifferentiated `"other"` bin - a primary cause of `electronic` failing worst (**B4**)! **MuS3D (Sep 2026)** automatically discovers active audio queries directly from the mixture and separates arbitrary stems without rigid text/4-class assumptions!
- **Transfer to `eigenrhythm`:** During offline Phase 7 teacher generation on electronic/instrumental subsets, run `MuS3D` to split `"other"` into distinct active synth/lead/pad/percussion sources (or train a `polyphony_complexity` / `active_source_count` + `synth_lead` auxiliary head inside `encoder_v1`, zero inference separation cost!).
- **Open Risks:** Iterative discovery adds offline preprocessing compute on Colab; restrict to an offline electronic/instrumental enrichment shard first.

### A3. Separation-Free Semantic Music Codecs (`MuSeC`, `OmniCodec`, `DuoTok`)
- **2026 Citations:**
  - **MuSeC:** *"Rethinking Music Tokenization: A Semantic Codec toward High-Fidelity LLM Music Generation"*, Sep 2026 - [arXiv:2609.21240](https://arxiv.org/abs/2609.21240) (factorizes semantic vs acoustic content directly from mixed audio **without source separation**!)
  - **OmniCodec:** *"OmniCodec: Low Frame Rate Universal Audio Codec with Semantic-Acoustic Disentanglement"*, Mar 2026 - [arXiv:2603.20638](https://arxiv.org/abs/2603.20638) (universal music/speech/sound self-guided decoupling)
  - **DuoTok:** *"DuoTok: Source-Aware Dual-Track Music Tokenization for Vocal-Accompaniment Generation"*, 2026 (staged vocal/accompaniment disentanglement)
- **Transfer to `eigenrhythm`:** Adopt `MuSeC`/`OmniCodec`'s **explicit orthogonal semantic-vs-acoustic disentanglement regularizer** in `encoder_v1` so Stage-2 CF fine-tuning (`cf_emb`, `mulan_emb`) NEVER contaminates pure acoustic timbre/stem heads (`stream_compact`, `--drums-like`, `--no-vocals`)!
- **Open Risks:** Over-constraining orthogonality can starve `cf_emb` of timbre cues that genuinely predict taste; use soft HSIC / cross-covariance penalty rather than hard gradient blocking.

### A4. Stereo Phase-Aware Ultra-Compressed Autoencoders (`SAME`, `AudioCodex`, `BandTok`)
- **2026 Citations:**
  - **SAME:** *"SAME: A Semantically-Aligned Music Autoencoder"*, May 2026 - [arXiv:2605.18613](https://arxiv.org/abs/2605.18613) (`4096x` stereo compression with phase-aware reconstruction + semantic alignment!)
  - **AudioCodex:** *"AudioCodex: Streaming Autoencoders for Live Audio"*, Nov 2026 - [arXiv:2611.12375](https://arxiv.org/abs/2611.12375) (`~10 Hz` causal streaming stereo autoencoder using MeanFlow magnitude + **latent hypersphere projection**!)
  - **BandTok:** *"Modeling Music as a Time-Frequency Image: A 2D Tokenizer for Music Generation"*, May 2026 (2D RoPE over Mel frequency-band tokens!)
- **Transfer to `eigenrhythm`:**
  1. `encoder_v1` v1.1 currently discards STFT phase (`|STFT|` only) and applies 1D temporal RoPE only. Adopting **`BandTok`'s 2D Time-Frequency RoPE** (preserving exact harmonic interval equivariance across log-frequency CQT/Mel bands!) + **`SAME`'s phase-coherence / stereo-decorrelation descriptors** sharpens pitch, chord, and spatial mastering perception!
  2. `AudioCodex`'s **~10 Hz hyperspherical stereo latent** is a turnkey blueprint for full-song `encoder_v2` (Moonshot M6).
- **Open Risks:** 2D attention over `(T x F)` increases FLOPs unless factorized via axial (time then frequency) attention.

### A5. Off-Manifold Synthesizer Inversion Flow Latents (`arXiv:2609.20677`, ISMIR 2026)
- **2026 Citation:** B. Hayes (Sony CSL Paris), *"Off-Manifold Robustness in Synthesizer Inversion with Joint Distribution Flow Matching"*, Sep 2026, ISMIR 2026 - [arXiv:2609.20677](https://arxiv.org/abs/2609.20677)
- **Delta vs 2024-2025:** Prior synth-inversion models failed catastrophically on real mixed tracks ("off-manifold collapse"). Hayes solved off-manifold robustness via joint-distribution continuous normalizing flows mapping messy real-world recordings to physical sound-design parameters (oscillators, filter cutoff/resonance, ADSR envelopes, FM/LFO modulation, saturation).
- **Transfer to `eigenrhythm`:** Surgical strike on **B4 (`electronic`, `0.0222` Pure Audio)**! Distill a compact `sound_design_32` auxiliary head via synthetic Surge XT / Dexed patches + joint-distribution flow matching onto real `FMA`/`Jamendo` electronic tracks, separating supersaw trance, FM neurofunk, acid 303 techno, and warm analog ambient by **physical synthesis axes**!
- **Open Risks:** High ROI on synth/electronic (~20% of music), low relevance on acoustic jazz/folk -> keep as a compact dedicated auxiliary head.

---

## 6. 2026 Retrieval, Ranking, Cold-Start & Bandit Frontier Transfers

### R1. `Rabtriever`: JEPA On-Policy Distillation from Heavy Rerankers into Fast Retrievers
- **2026 Citation:** *"Efficient Rationale-based Retrieval: On-policy Distillation from Generative Rerankers based on JEPA"*, Apr 2026 - [arXiv:2604.23336](https://arxiv.org/abs/2604.23336) (plus 2026 *Trust Region On-Policy Distillation*)
- **Delta vs 2024-2025:** Offline negative mining suffers severe train-vs-inference distribution shift because the fast retriever never learns from its own live Top-200 mistakes. **Rabtriever (Apr 2026)** runs **On-Policy Distillation (OPD)** on live student-retrieved Top-K errors with a **JEPA latent target alignment loss** from a heavy cross-attention/reasoning teacher!
- **Transfer to `eigenrhythm`:** During Stage-2 `encoder_v1` (`cf_emb`) alignment, periodically retrieve each training user's **live Top-200 false positives** using current `EB-Ridge`, score them with the heavy warm teacher (`L^3AE-RDLAE` + 2-hop graph + `TastePFN`), and backprop Trust-Region JEPA/KL alignment directly into `cf_emb`!
- **Expected Upside:** Lifts Stage-1 `Recall@200` (`0.4009 -> 0.48+`) and purges `electronic` / `Q1` false positives at **zero serving FLOPs**!
- **Open Risks:** Periodic FAISS/GPU index refresh during training; apply Trust-Region clamping so warm negatives don't overfit catalog IDs and hurt Strict `R6`.

### R2. Next-Gen Adaptive, Differentiable, Modality-Fused Semantic IDs (`FusID` + `DIGER` + `AST` + `CCE`)
- **2026 Citations:**
  - **FusID:** H. Kim, Y. Hou, J. McAuley (UCSD), *"FusID: Modality-Fused Semantic IDs for Generative Music Recommendation"*, Jan 2026, ISMIR 2026 - [arXiv:2601.08764](https://arxiv.org/abs/2601.08764)
  - **DIGER:** *"DIGER: Differentiable Semantic Indexing for Generative Recommendation"*, Jan 2026, SIGIR 2026 - [arXiv:2601.19711](https://arxiv.org/abs/2601.19711)
  - **Adaptive Silhouette Tree (AST):** *"Adaptive Silhouette Tree: Adaptive Semantic ID Construction for Generative Recommendation"*, Nov 2026, RecSys 2026 - [arXiv:2611.11549](https://arxiv.org/abs/2611.11549)
  - **Cold-Start Audit & Collision-Corrected Evaluation (`CCE`):** *"Cold-Starts in Generative Recommendation: A Reproducibility Study"* (Mar 2026, [arXiv:2603.29845](https://arxiv.org/abs/2603.29845)) + *CCE* (2026)
- **Delta vs 2024-2025:** Old fixed RQ-VAE (`TIGER`) mismatched recommendation losses and shattered sparse underground genres with fixed branching factors. **FusID** eliminates cross-modal redundancy in music SIDs; **DIGER** makes SIDs end-to-end differentiable via Gumbel exploration + uncertainty decay; **AST** adapts tree branching via silhouette maximization (fine splits in dense pop, tight clusters in sparse underground/electronic!).
- **Transfer to `eigenrhythm`:** Add an audio-only 4-level **Adaptive Semantic ID (`AST`+`DIGER`+`FusID`)** head on `encoder_v1` (**4 bytes/track!**). Enables hierarchical scene-level backoff for sparse `Q1` obscure & light users (`25-40`) AND a `<1 ms` CPU trie-constrained sequential retriever alongside `EB-Ridge`!
- **Open Risks:** `arXiv:2603.29845` proves standalone SID retrieval underperforms dense retrieval on strict item cold-start; always fuse via `LHF` (R4) and evaluate strictly with **Collision-Corrected Evaluation (`CCE`)**.

### R3. `GloP` (Dec 2026) + `InvariRank` (SIGIR 2026) + `Re^3Rank` (Nov 2026) for Stage-2 Reranking
- **2026 Citations:**
  - **GloP:** L. Huang et al., *"Beyond Pointwise: Learning Global Ranking Preferences for Efficient Reranking"*, Dec 2026 - [arXiv:2612.02056](https://arxiv.org/abs/2612.02056)
  - **InvariRank:** E. Bito et al., *"One Pass, Any Order: Position-Invariant Listwise Reranking"*, Apr 2026, SIGIR 2026 - [arXiv:2604.27599](https://arxiv.org/abs/2604.27599) (also order-sensitivity vulnerability audit [arXiv:2607.24869](https://arxiv.org/abs/2607.24869))
  - **Re^3Rank:** R. Yan et al., *"Re^3Rank: Listwise Reranking with Reasoning-Conditioned Retrieval Heads"*, Nov 2026 - [arXiv:2611.02550](https://arxiv.org/abs/2611.02550)
- **Concrete Transfer to `eigenrhythm`:**
  - **GloP (`2612.02056`, Dec 2026!)** directly resolves `p6g`'s `MLP500` vs `SetRankV2` tradeoff! Train `MLP500` with **global group-comparison RankNet + calibrated cross-entropy** (and soft distillation from a slow permutation-invariant `InvariRank`/`TastePFN` teacher!), keeping `MLP500`'s **15x faster pointwise `O(N)` CPU inference** while capturing `SetRankV2`'s superior Peak (`0.1846`), Sticky (`0.1822`), IPS (`0.0998`), and Strict `R6` (`0.3081`)!
  - If deploying a set/listwise reranker (`SetRankV2` / `TastePFN`), enforce **`InvariRank`'s exact permutation-invariant masking** (`2604.27599`) so candidate ordering never biases scores!
- **Open Risks:** Pointwise inference cannot directly model set-level artist `cap=2` interactions at test time -> pair `GloP`-trained `MLP500` with **L8 (`CRAM` Energy Crate Solver)** for joint Top-20 selection!

### R4. `Mini-WHALE` (`Wukong + HSTU`) + `OneReason` + `Learned Hybrid Fusion (LHF)`
- **2026 Citations:**
  - **WHALE / INDWHALE:** RecSys 2026 (Wukong high-order feature crosses querying HSTU ultra-long behavioral sequences)
  - **OneReason:** Kuaishou (`OneRec` family), *"OneReason"*, Jun 2026 - [arXiv:2606.06260](https://arxiv.org/abs/2606.06260) (3-level coarse-to-fine item perception cascade)
  - **Learned Hybrid Fusion (`LHF`):** *"Diagnosing and Mitigating Retrieval Bottlenecks in Cold-Start Recommendation"*, Jun 2026 - [arXiv:2606.29947](https://arxiv.org/abs/2606.29947)
- **Concrete Transfer to `eigenrhythm`:**
  1. **LHF Per-User Stage-1 Router (`2606.29947`):** Replace `p6g`'s fixed `88/12` static Stage-1 weight with a 1K-param gating MLP conditioned on `[log(L), genre_entropy, audio_dispersion, mean_log_pop, top_artist_share, mean_whitened_atypicality]` dynamically routing across `EB-Ridge`, `LEMUR` multi-stream, `DiffCold/SourceFlow`, and `AST` Semantic IDs!
  2. **`Mini-WHALE` Stage-2 (`50K` params, `<10 ms` CPU):** Wukong cross-feature block over the 47 listwise + `dynamics_16` + `stem_active` features actively querying the user's top-64 ACT-R history + skips via **HSTU SiLU pointwise-aggregated cross-attention** (preserving preference *magnitude*, unlike softmax!) with `OneReason` coarse-to-fine auxiliary supervision!
- **Open Risks:** Needs 15k-40k training users + heavy history dropout so it beats `MLP500` on BOTH `cap=2` and Strict `R6`.

### R5. `Impatient Bandits` for Delayed Long-Term Sticky Retention (`bandit.py`)
- **2026 Citation:** Zhang et al., *"Impatient Bandits: Optimizing Recommendations for the Long-Term Without Delay"*, updated 2025/2026 - [arXiv:2501.07761](https://arxiv.org/abs/2501.07761) (plus Spotify 2026 contextual multi-format bandit calibration)
- **Transfer to `eigenrhythm`:** `bandit.py` currently applies fixed immediate scalar updates (`+1` star, `-0.5` skip) without predicting long-term **sticky retention (`>=3 plays` over 30 days)**. `Impatient Bandits` trains a lightweight surrogate model mapping **immediate first-listen proxies** (listen completion %, immediate replay within 10 min, time-to-skip, acoustic atypicality `||z_white||`, session energy fit) -> expected long-term sticky reward, slashing bandit exploration regret by 2x-4x!
- **Open Risks:** Surrogate drift if user listening habits change; periodically recalibrate surrogate on `library.db` 30-day realized sticky outcomes.

---

## 7. Master Frontier Synthesis Matrix (Hand-Off to Adversarial Auditor)

| ID | Frontier Idea | Exact 2026 Citation / Source | Target Bottleneck | 10x Axis (Quality vs Cost) | Est. Upside (Grounded) | CPU / Edge Fit | Top Adversarial Risk |
|---|---|---|---|---|---|---|---|
| **M1** | **History-to-LoRA (`Taste2LoRA`)** | `Doc-to-LoRA` ([2602.15902](https://arxiv.org/abs/2602.15902)), `SHINE` ([2602.06358](https://arxiv.org/abs/2602.06358)), On-Device LoRA ([2609.24979](https://arxiv.org/abs/2609.24979)) | **B1, B3** | **Quality (10x per-user expressivity)** | `+0.03..+0.08` NDCG@20; `+0.08..+0.15` Veto AUC | `<8 ms` CPU/user | Distractor interference on `Q4` ([2611.30825](https://arxiv.org/abs/2611.30825)) |
| **M2** | **`TastePFN` Bayesian Ranker** | `PFN-LTR` (ICTIR 2026), `TabPFN-3` ([2605.13986](https://arxiv.org/abs/2605.13986)), `TabPFN-MT` | **B1, B3, B4** | **Quality (Exact non-linear Bayes)** | `+0.03..+0.07` NDCG@20; closes light-user cliff | `20-45 ms` CPU | `O((L+M)^2)` scaling; warm-catalog overfitting on `R6` |
| **M3** | **Acoustic-Engram `O(1)` Memory** | `DeepSeek Engram` ([2601.07372](https://arxiv.org/abs/2601.07372)) | **B5, B4** | **Compute (5x-15x fewer FLOPs)** | `base` quality at `nano` speed (`>1000x` RTF) | Laptop/Desktop RAM mmap | Continuous-audio hash boundary jitter |
| **M4** | **1-Step MeanFlow Cold Transport** | `DiffCold` ([2606.12245](https://arxiv.org/abs/2606.12245)), `SourceFlow` ([2611.04576](https://arxiv.org/abs/2611.04576)), `FdAudio` ([2607.10421](https://arxiv.org/abs/2607.10421)) | **B2, B4 (`R6`)** | **Quality (Multi-modal bridge)** | Worst-100 AUC `0.606 -> 0.72+`; `R6` `0.26 -> 0.34+` | `0.05 ms` CPU (1 step!) | Hallucinating pop attractors on obscure `Q1` |
| **M5** | **`TurboQuant` + `LEMUR` + `RaBitQ-SSD`** | `TurboQuant` ([2504.19874](https://arxiv.org/abs/2504.19874)), `LEMUR` ([2601.21853](https://arxiv.org/abs/2601.21853)), `RaBitQ-SSD` ([2610.02652](https://arxiv.org/abs/2610.02652)) | **B5, B1, B4** | **Memory & Latency (10x-50x)** | `25x-50x` smaller index; `<2 ms` 10M MaxSim | Superb (needs tiny AVX-512 kernel) | `LEMUR` OOD stem-query recall drop |
| **M6** | **Full-Song `3 Hz` + `BITCOS` / `nGPT-4bit`** | `Low-Hz` ([2606.16969](https://arxiv.org/abs/2606.16969)), `FlexiCodec` ([2510.00981](https://arxiv.org/abs/2510.00981)), `H-Net` ([2507.07955](https://arxiv.org/abs/2507.07955)), `BITCOS` ([2609.16338](https://arxiv.org/abs/2609.16338)), `nGPT-4b` ([2605.06067](https://arxiv.org/abs/2605.06067)) | **B5, B3, B4** | **Memory (5.6x-20x) + Full-Song** | `base` `120 MB -> 21-60 MB`; full 4-min arc | Superb (`nGPT-4b` standard ONNX!) | 30s preview vs 240s file domain leakage! |
| **M7** | **Elastic In-Place `LaCT` TTT** | `In-Place TTT` ([2604.06169](https://arxiv.org/abs/2604.06169) ICLR Oral), `ETTT` ([2604.07350](https://arxiv.org/abs/2604.07350)), `TTT-E2E` ([2512.23675](https://arxiv.org/abs/2512.23675)) | **B1, B3, B4** | **Quality (Non-linear `EB-Ridge`)** | `+0.02..+0.05` Stage-2 NDCG + skips | `<2 ms` CPU/user | Bi-level meta-training stability |
| **T1** | **`m-a-p/MERT-v2-FullSong` (632M)** | `YuE2` ecosystem ([2609.33757](https://arxiv.org/abs/2609.33757)), `m-a-p/MERT-v2-FullSong` | **B5, B4** | **Quality (Direct teacher upgrade)** | Beats 2023 `MERT-v1` on 13-14/15 MARBLE | Zero serving cost (Stage-1 only) | `CC BY-NC 4.0` license; 632M offline extraction cost |
| **T2** | **`HeartMuLa` (`HeartCLAP`/`HeartCodec`)** | `HeartMuLa` ([2601.10547](https://arxiv.org/abs/2601.10547)) | **B5 (License + Lyrics/Vocals)** | **Licensing (Apache 2.0) + Quality** | Permissive teacher stack + 12.5 Hz vocal/semantic | Zero serving cost | Needs `bench_p6` cold-start probe vs `CLAP2-L` |
| **T4-T6** | **`AudioFM` / `Music Flamingo` / `ACE-Step 1.5` DiT** | `AudioFM` ([2610.34183](https://arxiv.org/abs/2610.34183)), `Music Flamingo` ([2511.10289](https://arxiv.org/abs/2511.10289)), `MusicTwins` ([2610.32495](https://arxiv.org/abs/2610.32495)), `ACE-Step 1.5` ([2602.00744](https://arxiv.org/abs/2602.00744)) | **B3, B4 (`electronic`)** | **Quality (Gen + Critic teachers)** | Mix/arrangement + skip-rationale `critique_16` | Zero serving cost (offline) | Extraction cost; LALM hallucination on timing |
| **S1** | **`C-RADIOv4` 3-Part Distillation Fix** | `C-RADIOv4` ([2601.17237](https://arxiv.org/abs/2601.17237)) | **B5 (Stage-1 Distillation)** | **Quality (Fixes `AM-RADIO` v1 bugs)** | Stops `OMAR-RQ` drowning `CLAP2-L`; kills edge noise | Zero serving cost (5-line loss fix!) | ~20% crop overlap compute overhead in train |
| **S2** | **Unmute Tokens (`ProtoBin`+`EP`+`ALF`)** | `ProtoBin` ([2509.24901](https://arxiv.org/abs/2509.24901)), `EP` ([2506.10178](https://arxiv.org/abs/2506.10178)), `MAP` ([2605.10494](https://arxiv.org/abs/2605.10494)), `ALF` ([2601.09322](https://arxiv.org/abs/2601.09322)) | **B5, B3, B4** | **Quality (`+14%..+37%` teacher extraction)** | Unlocks `OMAR-RQ`/`MERT-v2`/`CLAP2 NaFlex` tokens | Zero serving cost (Stage-1/probe) | Higher teacher feature cache/on-the-fly cost |
| **S3** | **Whitening Norm Atypicality + `IsoLM`/`FCCA`** | `Whitening Inversion` ([2609.23117](https://arxiv.org/abs/2609.23117)), `IsoLM` ([2612.17062](https://arxiv.org/abs/2612.17062)), `FCCA` ([2609.00762](https://arxiv.org/abs/2609.00762)) | **B4 (`Q1`), B3** | **Quality (Free OOD/underground signal)** | Free audio-only atypicality feature + cleaner ZCA | Zero cost (1 scalar!) | Clipping/bad-mastering false positives |
| **S4-S5** | **`What Makes a Good Layer` + Riemannian + `iREPA` + `L^3AE`** | `Good Layer` ([2608.14819](https://arxiv.org/abs/2608.14819)), NeurIPS Best Paper ([2603.28764](https://arxiv.org/abs/2603.28764)), `iREPA` ([2512.10794](https://arxiv.org/abs/2512.10794)), `L^3AE` ([2508.13500](https://arxiv.org/abs/2508.13500)) | **B4 (`electronic`/`Q1`), B5** | **Quality (Denoised CF & layer targets)** | Denser closed-form `L^3AE` CF targets + optimal tonal layers | Zero serving cost | Over-smoothing non-acoustic bridges in `L^3AE` |
| **L1-L4** | **`Block AttnRes` + `Mamba-3` + `DIFF V2` + `Manifold Muon`** | `AttnRes` ([2603.15031](https://arxiv.org/abs/2603.15031)), `Mamba-3` ([2603.15569](https://arxiv.org/abs/2603.15569)), `Routing/Filtering` ([2605.18826](https://arxiv.org/abs/2605.18826)), `Muon` ([2606.13276](https://arxiv.org/abs/2606.13276)) | **B4 (`electronic`), B5** | **Quality + 15-30% faster attn** | Better 5-head parity + native rhythm oscillators | `AttnRes`/`DIFF V2` drop-in ONNX | `Mamba-3` CPU scan speed vs ConvModule |
| **L5-L8** | **`MIRAS-Yaad` + `Range-GRPO`/`LPO` + `Spherical Steering` + `CRAM`** | `LPO` ([2605.06139](https://arxiv.org/abs/2605.06139)), `Range-GRPO` ([2610.00392](https://arxiv.org/abs/2610.00392)), `Spherical` ([2602.08169](https://arxiv.org/abs/2602.08169)), `CRAM` ([2611.17309](https://arxiv.org/abs/2611.17309)) | **B1, B3, `cap=2`** | **Quality + `1000x` crate solver** | `+0.01..+0.025` Flagship NDCG + instant skip steering | `<1 ms` CPU | Interval/constraint weight tuning |
| **A1-A5** | **`Music-JEPA` + `MuS3D` + `MuSeC` + `SAME`/`AudioCodex` + `Synth Inversion`** | `Music-JEPA` ([2607.22000](https://arxiv.org/abs/2607.22000)), `MuS3D` ([2609.30912](https://arxiv.org/abs/2609.30912)), `MuSeC` ([2609.21240](https://arxiv.org/abs/2609.21240)), `SAME` ([2605.18613](https://arxiv.org/abs/2605.18613)), `AudioCodex` ([2611.12375](https://arxiv.org/abs/2611.12375)), `SynthFlow` ([2609.20677](https://arxiv.org/abs/2609.20677)) | **B4 (`electronic`), B3** | **Quality (World-model & synth physics)** | `+0.02..+0.05` on `electronic`; `jepa_surprise` skip head | Tiny aux heads (`0` sep at inference) | Offline teacher prep effort |
| **R1-R5** | **`Rabtriever` OPD + `FusID`/`DIGER`/`AST` + `GloP`/`InvariRank` + `Mini-WHALE`/`LHF` + `Impatient Bandits`** | `Rabtriever` ([2604.23336](https://arxiv.org/abs/2604.23336)), `FusID` ([2601.08764](https://arxiv.org/abs/2601.08764)), `DIGER` ([2601.19711](https://arxiv.org/abs/2601.19711)), `AST` ([2611.11549](https://arxiv.org/abs/2611.11549)), `GloP` ([2612.02056](https://arxiv.org/abs/2612.02056)), `InvariRank` ([2604.27599](https://arxiv.org/abs/2604.27599)), `LHF` ([2606.29947](https://arxiv.org/abs/2606.29947)), `Impatient` ([2501.07761](https://arxiv.org/abs/2501.07761)) | **B1, B2, B4, `R6`** | **Quality + `4 B/track` SIDs** | `R@200` `0.40 -> 0.48+`; fixes `R6` & keeps 15x `MLP500` speed | `<10 ms` CPU | Cold-start SID fragility ([2603.29845](https://arxiv.org/abs/2603.29845)); use `CCE` |

---

## 8. Three-Wave Synergy Blueprint & Priority Red-Team Experiments

```mermaid
flowchart TD
  subgraph Wave0["Wave 0: Immediate Local CPU Experiments on Existing bench_p6 Cache (Zero GPU)"]
    W0A["M1 Taste2LoRA vs M2 TastePFN vs M7 Elastic In-Place TTT (attacks 0.50+ Stage-2 Oracle Gap)"]
    W0B["S3 Whitening Norm Atypicality + L6 Spherical Skip Steering + L8 CRAM Energy Crate Solver + R3 GloP"]
    W0C["M4 1-Step MeanFlow/DiffCold Bridge + S5 L3AE Closed-Form Audio-RDLAE (attacks B2 & Q1/electronic)"]
    W0D["M5 TurboQuant 3-bit + LEMUR Multi-Stream Index (25x-50x index shrink + Stage-1 MaxSim)"]
  end

  subgraph Wave1["Wave 1: Pre-#530 Phase 7 Teacher Probes & Zero-Serving-Cost encoder_v1.2 Upgrades"]
    W1A["T1 Probe m-a-p/MERT-v2-FullSong & T2 Apache-2.0 HeartCLAP/HeartCodec & T6 ACE-Step 1.5 on bench_p6"]
    W1B["S1 C-RADIOv4 Angular Dispersion + Shift-Equivariant Loss + S2 Unmute OMAR-RQ/MERT-v2/CLAP2 NaFlex Tokens"]
    W1C["L1 Block AttnRes + A1 Music-JEPA Surprise Head + S4 iREPA Pairwise Affinity + Pitch-Equivariance Gate"]
    W1D["R1 Rabtriever JEPA On-Policy Hard-Negative Distillation + R2 4-Byte AST/DIGER Semantic ID Head"]
  end

  subgraph Wave2["Wave 2: Phase 8+ Order-of-Magnitude Paradigm Shifts"]
    W2A["M3 Acoustic-Engram O(1) Spectral Memory Table (5M-10M compute -> base quality at >1000x RTF)"]
    W2B["M6 Full-Song Dynamic 3 Hz Encoder (H-Net/FlexiCodec) + nGPT Native 4-Bit / BITCOS 1.485-Bit Weights"]
    W2C["A2 MuS3D Electronic Stem Discovery + A5 Synth-Inversion Flow + T5 MusicTwins Skip-Critique Distillation"]
  end

  Wave0 --> Wave1 --> Wave2
```

### Top-6 Immediate High-Leverage Experiments to Stress-Test First

1. **Before running `#530` Phase 7 GPU extraction, probe `m-a-p/MERT-v2-FullSong` (T1) and `HeartCLAP` / `HeartCodec` (T2) on `bench_p6`:** Replacing 2023 `MERT-v1-330M` with 2026 `MERT-v2-FullSong` (`13-14/15` MARBLE SOTA) AND fixing `AMRadioMultiTeacherLoss` with **`C-RADIOv4` Angular Dispersion Normalization + Shift-Equivariant Overlap (S1)** + **unmuting `OMAR-RQ`/`MERT-v2`/`CLAP2-L NaFlex` patch tokens (S2)** are the single highest-ROI, lowest-risk Phase 7 upgrades discovered in this entire scrape!
2. **Test `M1 (Taste2LoRA)` vs `M7 (Elastic In-Place TTT)` vs `M2 (TastePFN)` on `bench_p6` Stage-2 (100% local CPU, zero encoder retraining):** Stage-2 leaves `+0.496` to `+0.549` of Top-500 Oracle NDCG on the table. Even capturing +10% of that gap adds `+0.05` Cold NDCG@20.
3. **Test `S3` (keep pre-L2 `log(||z_white||)` atypicality!) + `L7` (Geodesic `Spherical Steering` for skips) + `L8` (`CRAM` Energy Crate Solver) + `R3` (`GloP` Dec 2026 training for `MLP500`):** Four zero-or-micro-cost CPU experiments targeting `veto/skip-vs-play` (`0.5935`), `cap=2` penalty (`-0.022`), `Q1` obscure calibration, and `R6` recovery (`0.2629 -> 0.30+`).
4. **Test `M4` (1-Step `MeanFlow` + `DiffCold` multi-hypothesis CF bridge) + `S5` (`L^3AE` closed-form audio-regularized RDLAE) on Worst-100 & Strict `R6`:** Directly attacks the #1 worst failure mode (`train_test_audio_cos = 0.0109`) and `electronic` CF sparsity.
5. **Run `S4` (`arXiv:2608.14819` pitch-transposition equivariance probe) across all 24 layers of `OMAR-RQ` & `MERT-v2`:** Replaces arbitrary `0-7 / 8-15 / 16-23` fixed group slicing with mathematically optimal tonal/timbral/semantic layer routing.
6. **Benchmark `M5` (`TurboQuant` 3-bit + `LEMUR` single-vector MaxSim) locally on `100k` vectors:** Validates 25x-50x index shrink and sub-millisecond multi-stream Stage-1 retrieval on `flowz13`.
