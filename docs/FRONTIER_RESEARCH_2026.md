# 2026 Frontier ML Research Scrape for `eigenrhythm`

**Date:** 2026-12-13  
**Branch:** `research/frontier-2026-scout`  
**Scope:** Open-ended December 2026 cross-domain ML frontier survey (LLMs/Transformers, Audio & Generative Music, Retrieval/Ranking/Cold-Start, plus Order-of-Magnitude Moonshots) mapped directly to `eigenrhythm`'s architecture, hardware envelope, and verified failure modes.  
**Constraint Verification:** Strictly read-only on all existing `data/` and code files; zero GPU/Colab runs.

---

## 0. Grounding: `eigenrhythm`'s Exact December 2026 Baseline & Open Bottlenecks

Before casting the net, every candidate idea in this report is anchored against `eigenrhythm`'s measured state across [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/ENCODER_V1.md`](ENCODER_V1.md), [`docs/PHASE7_V1_1_PREP.md`](PHASE7_V1_1_PREP.md), [`docs/BENCHMARK_1K_FAILURE_AUDIT.md`](BENCHMARK_1K_FAILURE_AUDIT.md), and [`docs/BENCHMARK_P6G.md`](BENCHMARK_P6G.md):

- **Audio Encoder (`encoder_v1` v1.1):** Two-tier standalone RoPE Macaron Conformer (`nano` 17.97M / `base` 114.93M serving params) with fused single `n_fft=2048` stereo STFT frontend, `QK-Norm`, `PerHeadLayerWeighting`, 5-stream disentangled heads (`mix`, `drums`, `bass`, `other`, `vocals`, `(5, K=6, 256)`), `stem_active`, `mulan_emb` (512-d), Matryoshka `cf_emb` (`[64, 128, 256]`), `dynamics_16`, and `trajectory_6`. Distilled in Stage 1 from `OMAR-RQ` (mix + 4 `HTDemucs` stems) + `MuQ-MuLan` + `CLAP2-L` + `MERT-v1-330M`, then Stage 2 `ListenBrainz` `SigLIP`. Runs INT8 ONNX on consumer CPU (`flowz13`, 8 threads) at `134.4x` chunk / `126.0x` track RTF (`base`, `119.74 MB`) and `160.1x` / `175.0x` (`nano`, `22.37 MB`). Compact index: `8,580 B/track` (`818 MiB` / 100k tracks) or `66 B/track` for MRL-64 coarse CF (`~63 MiB` / 1M tracks).
- **Retrieval & Ranking (`p6g` 1,000-user zero-leakage ruler, 100% audio-only at inference, zero test-time CF lookup):**
  - Stage 1: Length-adaptive `EB-Ridge` (88%) + CSLS (12%) + Depth-Shrunk LOO -> `Recall@200 = 0.4009` (`89.6%` Hit@200), `Recall@500 = 0.5703` (`96.0%` Hit@500).
  - Stage 2: Top-500 `MLP500` (~6K params, 47 listwise features) -> `0.1614` Flagship (`cap=2`) / `0.1837` Peak (`cap=None`), beating warm 40k-user `EASE^R` (`0.1552`) and commercial APIs (`Tidal v2` `0.1145`, `YTM Radio` `0.1060`).
- **Already Audited & Rejected (Intentionally Excluded Here):** Per `docs/PHASE7_V1_1_PREP.md`, prior audits permanently excluded `LAST` looping, encoder-side `TTT`, `LoopCD-Hidden`, `Delta-MHAR`, `mHC`, `Gated Attention`, `Register Tokens`, `Zipformer`, `AudioRWKV`, `PHI-S`, `LeJEPA/SIGReg`, `SF-NorMuon`, `SignRot`, `CLAP-music`, and `Meta Audiobox Aesthetics`. None are rehashed below; every proposal below is genuinely new 2026 frontier territory.

### The Five Unsolved Structural Bottlenecks (Where 10x Leaps Live)

| Bottleneck ID | Measured Reality (`p6g` / `encoder_v1`) | Why Current Methods Plateau |
|---|---|---|
| **B1: Stage-2 Reranking Oracle Chasm** | `0.1614` vs `0.6573` Oracle@500 (`cap=2`); `0.1837` vs `0.7328` Oracle@500 (`Peak`). Stage-2 captures only **24.6% to 25.1%** of the candidates Stage-1 ALREADY found! | A single frozen 6K-param shared `MLP500` (or shallow `SetRankV2` on 47 scalar features) cannot see raw multi-stream cross-interactions between a user's specific play/skip history and the Top-500 candidates, nor adapt its non-linear decision boundary per user. |
| **B2: Acoustic-Disconnect Bridge** | Worst-100 ROC-AUC = `0.6062` where `train_test_audio_cos = 0.0109` (Spearman `rho = +0.7076`, `p = 1e-152`). `Tidal v2` rescues 61% of these users. | Deterministic point regression (`audio -> single cf_emb`) suffers regression-to-the-mean collapse when one sound lives in multiple culturally bridged listener scenes. |
| **B3: Weak Skip / Veto Signal** | Closed-form negative-subspace Ridge reaches only `0.5935` `veto/skip-vs-play` AUC (`0.5821` within liked artists). | Skips within a liked artist are driven by micro-structure (irritating intro/vocal timbre, energy arc mismatch, production fatigue, session-state shift), not global track centroids. |
| **B4: Electronic, Underground (`Q1`), Light-User & Strict R6 Ceilings** | `electronic` is #1 worst genre (`0.1259` NDCG, `0.0222` Pure Audio); obscure `Q1` lags `Q4` by `-0.056` AUC and `-28%` R@200; light users (`25-40`) trail `201+` by `-0.041` AUC; `p6g` Strict R6 (`0.2629`) trails `YTM Radio` (`0.3278`). | 3x15s chunks blur instrumental electronic synthesis mechanics; flat 1-hop CF collapses in sparse underground neighborhoods; Gaussian linear Ridge under-expresses low-data multi-modal posteriors. |
| **B5: 3x15s Chunk Blindness & 10M-Track Edge Scaling** | `3x15s` chunks miss intros, drops, and full-song dynamics; full 5-stream INT8 storage is `818 MiB / 100k` (`8.2 GiB / 1M`), and `base` ONNX is `119.7 MB`. | Fixed high-frame-rate frontends (`96 Hz -> 16 Hz`) cannot ingest 4-minute tracks on CPU, and scalar INT8 quantization leaves 4x to 25x compression headroom untouched. |

---

## 1. Delusional-Ambition Moonshots: 10x-100x Quality OR 10x-100x Compute/Memory Paradigm Shifts

This section asks the highest-leverage question: **which 2026 frontier paradigm shifts could move `eigenrhythm` by an order of magnitude (capturing 2x-3x more of the `0.73` Top-500 Oracle, OR cutting model/index/compute cost by 10x-100x)?**

---

### Moonshot M1: History-to-LoRA Hypernetwork (`User-to-Weights` Personalization in One Forward Pass)

- **2026 Citations & Sources:**
  - **Doc-to-LoRA (D2L):** R. Charakorn, E. Cetin, S. Uesaka, R. T. Lange (Sakana AI), *"Doc-to-LoRA: Learning to Instantly Internalize Contexts"*, Feb 2026, ICML 2026 - [arXiv:2602.15902](https://arxiv.org/abs/2602.15902)
  - **SHINE:** Y. Liu et al., *"SHINE: A Scalable In-Context Hypernetwork for Mapping Context to LoRA in a Single Pass"*, Feb 2026 - [arXiv:2602.06358](https://arxiv.org/abs/2602.06358)
  - **On-Device Hyper-Personalization:** S. Augenstein, L. Ding, J. Lee, K. Rush, A. Zhmoginov (Google), *"LoRA-Generating Hypernetworks for On-Device Generative Personalization"*, Sep 2026 - [arXiv:2609.24979](https://arxiv.org/abs/2609.24979)
  - **Late-2026 Follow-ups:** *"Doc2LoRA Provides Decodable Representations..."* (Sep 2026, [arXiv:2609.38374](https://arxiv.org/abs/2609.38374)); *"Doc-to-LoRA Analysis: Query Conditioning, Wrong Facts, and Distractor Interference"* (Nov 2026, [arXiv:2611.30825](https://arxiv.org/abs/2611.30825))
- **What Changed vs 2024-2025:** Early hypernetworks (HyperNetworks, Text-to-LoRA 2025) only conditioned on tiny task strings or fixed-size vectors and collapsed on variable-length long contexts. In 2026, `Doc-to-LoRA` (ICML 2026), `SHINE`, and Google's on-device LoRA-hypernetwork solved **single-pass variable-length context-to-weight distillation** using Perceiver-style cross-attention hyper-encoders that chunk arbitrary-length contexts and emit full multi-layer rank-`r` LoRA weights `(A_l, B_l)` with zero test-time SGD, plus verified arithmetic composability in weight space (`LoRA_A + LoRA_B`).
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  - Replace the frozen shared Stage-2 `MLP500` (and augment linear `EB-Ridge`) with a **User-History-to-LoRA Hypernetwork (`Taste2LoRA`)**:
    1. Input: User's variable-length history sequence `{(e_i, stem_i, dyn_i, play_actr_i, skip_flag_i)}_{i=1..L}` (`L = 10..500`).
    2. A compact Perceiver-Resampler hypernetwork (~4M params) runs ONE forward pass (~3-8 ms on CPU) and outputs personalized low-rank LoRA matrices `Delta_W_user = B_u A_u` (e.g., rank `r=8`, ~16K-32K personalized weights!) injected into a shared 3-layer Stage-2 candidate-scoring MLP / cross-stream scorer.
    3. Crucially, the generated `Delta_W_user` encodes **user-specific non-linear stem interactions AND user-specific skip-veto hyperplanes** (e.g., User A loves harsh vocals + fast kick; User B loves fast kick ONLY when `vocal_active < 0.2`), which no single linear vector (`EB-Ridge`) and no user-agnostic shared `MLP500` can represent.
    4. Bonus: **Weight-space mood/session composability** (`arXiv:2609.38374`): compose `Delta_W_longterm + alpha * Delta_W_last_30min_session - beta * Delta_W_skips` instantaneously without retraining!
- **Expected Upside (10x Axis - Quality & Personalization Depth):**
  - Directly attacks **B1** (Stage-2 Oracle Gap, `0.1614 -> 0.6573` ceiling) and **B3** (Skip/Veto AUC `0.5935`): gives every single user a bespoke non-linear neural reranker with **zero test-time training** and **O(1) scoring cost per candidate** (unlike cross-attention over 500 history items x 500 candidates!). Realistic upside: `+0.03 to +0.08` Cold NDCG@20 on Stage-2 and `+0.08 to +0.15` on `veto/skip-vs-play` AUC.
- **Open Risks & Unknowns (For Adversarial Auditor):**
  - `arXiv:2611.30825` (Nov 2026) documents **distractor interference** when hypernetworks compress noisy multi-topic contexts into a single low-rank adapter: hyper-eclectic `Q4` users or noisy playlists might suffer rank interference unless `r` scales with user entropy or uses multi-slot LoRA routing.
  - Meta-training stability: requires 50k-200k diverse external ListenBrainz users (with synthetic skip/session corruptions) so the hypernetwork does not memorize catalog IDs and stays strictly zero-leakage on unseen tracks (`R6`).

---

### Moonshot M2: `TastePFN` - In-Context Amortized Bayesian Foundation Ranker

- **2026 Citations & Sources:**
  - **PFNs for Low-Data Ranking:** D. Vos, S. Bhargav, M. de Rijke, H. Oosterhuis, *"Prior-Data Fitted Networks as Tabular Foundation Models for Ranking in Low-Data Settings"*, ICTIR 2026 - [doi:10.1145/3805713.3820419](https://doi.org/10.1145/3805713.3820419)
  - **TabPFN-3:** Prior Labs, *"TabPFN-3: Technical Report"*, May 2026 - [arXiv:2605.13986](https://arxiv.org/abs/2605.13986) (scales to 1M rows, relational tables, test-time "Thinking" compute)
  - **TabPFN-MT:** *"TabPFN-MT: A Natively Multitask In-Context Learner for Tabular Data"*, May 2026 (simultaneous multi-target posterior prediction in one pass)
- **What Changed vs 2024-2025:** `TabPFN v2` (2024/2025) was limited to ~10k tabular classification/regression rows with scalar features and had no listwise ranking or multi-target relational formulation. In 2026, ICTIR 2026 formally extended PFNs to **Learning-to-Rank (LTR) in low-data regimes** (beating tuned GBDTs/MLPs with zero per-query fitting), while `TabPFN-3` (May 2026) introduced relational multi-table in-context inference and test-time compute scaling.
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  - Realize what `eigenrhythm`'s `EB-Ridge` actually is: a hand-derived closed-form **Empirical Bayes Gaussian linear posterior** given a user's `L` labeled tracks. Why restrict the prior to Gaussian linear when a **Prior-Data Fitted Network (`TastePFN`)** can learn the exact **non-linear, multi-modal, heavy-tailed Bayesian posterior predictive distribution** directly from data + synthetic user priors?!
  - Architecture: A compact 8M-15M parameter bi-directional Set/Axial Transformer (`TastePFN`) pre-trained offline over 200k+ real ListenBrainz users **plus** millions of synthetic users sampled from a rich Structural Causal Prior (multi-cluster eclectic listeners, strict vocal-haters, BPM/key-sensitive electronic DJs, acoustically-disconnected scene-jumpers, light `L=15` sparse listeners with high artist concentration).
  - Inference (1 forward pass on CPU, `<30 ms` for `L=200` history + `M=500` candidates):
    - Context tokens = user's historical tracks `(cf_emb, mulan_emb, stream_summary, dyn_16, play_actr, skip_flag, session_id)` (labeled support set).
    - Query tokens = Top-500 Stage-1 candidates `(cf_emb, mulan_emb, stream_summary, dyn_16, artist_group_id)` (unlabeled query set, with cross-candidate self-attention AND query-to-history cross-attention!).
    - Outputs: simultaneous multi-task posterior predictive distribution (a la `TabPFN-MT`) for `[P(play), P(sticky >= 3), P(skip/veto), epistemic_uncertainty]` for all 500 candidates in one shot!
- **Expected Upside (10x Axis - Quality on Light Users + Stage-2 Oracle):**
  - Unlike `SetRankV2` (which saw only 47 scalar features and could not compare candidate stems directly against individual history tracks), `TastePFN` attends directly to **every track in the user's raw history AND every competing candidate simultaneously**.
  - Directly attacks **B1** (Stage-2 Oracle Gap), **B3** (Skip/Veto via explicit contrast against skipped history tokens), and **B4** (Light users `25-40`, where exact Bayesian posterior shrinkage matters most, automatically subsuming `lam(L)` and `eb_mix(L)`!).
- **Open Risks & Unknowns:**
  - Attention complexity `O((L + M)^2)`: for `L=500, M=500`, `N=1000` tokens in a 6-layer `d=256` Transformer is ~50 ms on CPU, acceptable for daily batch reranking but requires linear/cross-only attention (`L` attends to `L`, `M` cross-attends to `L` + induced set attention over `M`) if scaled to `L=2000`.
  - Cold-start generalization risk: if pre-trained only on ListenBrainz tracks without aggressive embedding dropout/rotation/synthetic priors, `TastePFN` could overfit warm-catalog geometry and regress on Strict `R6`.

---

### Moonshot M3: Acoustic-Engram Conditional Memory (`O(1)` Spectral Motif Tables for 10x Lower Encoder FLOPs)

- **2026 Citations & Sources:**
  - **DeepSeek Engram:** DeepSeek-AI, *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*, Jan 2026 - [arXiv:2601.07372](https://arxiv.org/abs/2601.07372)
- **What Changed vs 2024-2025:** Prior sparsity in Transformers meant Mixture-of-Experts (MoE), which still executes heavy dynamic FFN matmuls per token. In Jan 2026, DeepSeek proved a **U-shaped scaling law** separating *conditional computation* (attention/MoE) from *conditional memory* (**Engram**): modernizing classic N-gram hash tables into `O(1)` multi-head deterministic lookups stored in cheap host RAM/NVMe (zero GPU/CPU FLOPs!) that bypass early-layer static pattern reconstruction and dramatically increase effective depth.
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  - Why does `encoder_v1 base` need `114.93M` active Conformer FLOPs (vs `nano` `17.97M`) to distinguish nuanced timbres, drum kits, 303 acid squelches, and subgenre textures? Because early Conformer layers waste huge matrix-multiply compute reconstructing static local spectro-temporal motifs!
  - Build an **Acoustic-Engram Module** inside a tiny **5M-10M compute-parameter `nano-engram` encoder**:
    1. Quantize each 16 Hz frame's low-level front-end features (Mid-Mel + CQT + Crest) via a parameter-free frozen **Finite Scalar Quantization (FSQ)** or tiny K-means codebook into discrete acoustic micro-IDs `z_t`.
    2. Form local temporal N-grams `(z_{t-1}, z_t)` and `(z_{t-2}, z_{t-1}, z_t)` (and harmonic pitch-invariant delta-CQT N-grams!).
    3. Hash each N-gram into `H=4` deterministic `O(1)` lookup tables (`50M-150M` fp16/int8 memory params sitting in mmap RAM/SSD, costing **zero FLOPs**!) and fuse via DeepSeek's context-aware gated residual (`alpha * RMSNorm(e_engram)`) into layers 1 and 3 of the Conformer!
- **Expected Upside (10x Axis - 10x Less Compute/Latency at Equal or Higher Capacity):**
  - Achieves `base` (115M) or `large` (330M) acoustic-timbre fidelity at **`nano` (5M-15M) CPU FLOPs** -> **5x-15x faster local catalog indexing** (e.g., `>1,000x` realtime on `flowz13` CPU, indexing 100k tracks in ~1.5 hours locally with zero Colab!) while freeing every Conformer layer for high-level structure, harmony, and stem disentanglement.
- **Open Risks & Unknowns:**
  - Audio is continuous, unlike discrete text tokens: hashing continuous audio via FSQ risks boundary jitter (small loudness/codec shifts flipping hash buckets). Requires pitch/loudness-normalized front-end codes + multi-head LSH/random-projection hashing (`SimHash`/SimFSQ) + heavy codec augmentation (`augs.py`) during Stage-1 distillation.
  - Disk/RAM footprint: a 100M-param int8 Engram table adds ~100 MB on disk (trivial on desktop/laptop, unacceptable for a 20 MB phone binary, so best suited for desktop/server `base-speed` tier).

---

### Moonshot M4: Generative Flow-Matching & Diffusion Manifold Transport for Acoustic-Disconnect Cold Start (`SourceFlow` + `DiffCold`)

- **2026 Citations & Sources:**
  - **DiffCold:** *"DiffCold: A Diffusion-based Generative Model for Cold-Start Item Recommendation"*, Jun 2026 - [arXiv:2606.12245](https://arxiv.org/abs/2606.12245)
  - **SourceFlow:** *"SourceFlow: Collaborative Source Coupling for Flow-Based Recommendation"*, Nov 2026 - [arXiv:2611.04576](https://arxiv.org/abs/2611.04576)
- **What Changed vs 2024-2025:** 2024-2025 audio-to-CF models (`CLAP`, `SigLIP` projectors, `AttentiveStatsCFProjector`) used **deterministic point mappings** `f(audio) -> z_cf`, which mathematically output the conditional expectation `E[z_cf | audio]`. When a track sits at the intersection of acoustically disjoint listener communities (e.g., anime/J-core + UK happy hardcore, or ambient electronic + post-rock), `E[z_cf | audio]` lands in empty dead space between modes! In mid-to-late 2026, `DiffCold` and `SourceFlow` proved that **conditional diffusion and rectified flow matching** with collaborative source coupling transport content representations onto the *true multi-modal collaborative manifold* without corrupting warm geometry (resolving the cold-vs-warm "seesaw dilemma").
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  - Directly targets **B2** (`train_test_audio_cos = 0.0109` worst-100 failures) and **B4** (Strict 0-play `R6` ceiling):
    1. **Item-Side Multi-Hypothesis CF Transport (`DiffCold`-style):** Train a tiny 2M-param conditional Rectified Flow / Consistency MLP (`2-4 ODE steps`, `<0.2 ms` per track on CPU) mapping `(audio_emb, noise_eps) -> z_cf_sample` supervised by the warm 100k-user ListenBrainz RDLAE/SVD manifold. For every unseen cold-start track, sample `M=4` diverse scene hypotheses `{z_cf^(1), ..., z_cf^(4)}` (representing the 4 distinct listener communities that could adopt this sound!) and score a user via `LogSumExp_m` or `MaxSim_m`!
    2. **User-Side Preference Flow (`SourceFlow`-style):** Instead of assuming a user's future unseen-artist listens lie in the same linear hyperplane as their past listens (`EB-Ridge`), train a **collaboratively coupled velocity field** `v_theta(x_t, t | user_context)` that transports a user's historical audio distribution `P_past` along human co-listening bridges to their predicted future listening distribution `P_future` (jumping across acoustically disconnected taste islands that `EASE^R`/`Tidal` see via 2-hop human co-listening!).
- **Expected Upside (10x Axis - Breaking the Acoustic-Disconnect Ceiling):**
  - Breaks the fundamental theoretical ceiling of deterministic `audio -> CF` projectors! Directly attacks the worst-100 AUC (`0.6062 -> 0.72+`) and closes the remaining Strict `R6` gap vs `YTM Radio` (`0.2629 -> 0.34+`).
- **Open Risks & Unknowns:**
  - Multi-hypothesis sampling (`M=4` per track) multiplies Stage-1 retrieval index size by `4x` unless combined with `LEMUR` or `TurboQuant` (Moonshot M5).
  - Generative hallucination risk: on ultra-obscure `Q1` tracks far outside the ListenBrainz training manifold, an unconstrained flow model could drift toward popular mainstream attractors (hurting `Long-Tail` and `IPS Cold`); needs strong `DiffCold`-style retrieval-enhanced anchoring and popularity-debiased (`IPS`) flow coupling.

---

### Moonshot M5: `TurboQuant` + `RaBitQ-SSD` + `LEMUR` (25x-50x Index Compression & <2 ms Multi-Stream Retrieval over 10M Tracks)

- **2026 Citations & Sources:**
  - **TurboQuant:** Google Research, *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*, ICLR 2026 - [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
  - **LEMUR:** E. Jääsaari et al. (Univ. of Helsinki), *"LEMUR: Learned Multi-Vector Retrieval"*, Jan 2026, ICML 2026 - [arXiv:2601.21853](https://arxiv.org/abs/2601.21853)
  - **RaBitQ-SSD:** *"RaBitQ-SSD: Split Codes and Pipelined I/O for SSD-Resident Vector Search"*, Oct 2026 - [arXiv:2610.02652](https://arxiv.org/abs/2610.02652) (plus `Ascend-RaBitQ` May 2026 & `RaBitQCache` ICML 2026)
- **What Changed vs 2024-2025:** Standard 2024-2025 vector quantization (`PQ`, `SQ8`, `MUVERA` random hashing) either required slow offline codebook training, suffered severe inner-product distortion below 4 bits, or needed massive multi-vector inverted indexes (`PLAID`) for ColBERT-style MaxSim. In 2026:
  - **TurboQuant (ICLR 2026)** combined random orthogonal rotation (`PolarQuant`) + 1-bit **Quantized Johnson-Lindenstrauss (QJL)** residual error correction to achieve **data-oblivious, zero-training, near-information-theoretic compression at 2.5 to 3.5 bits/dim** with unbiased inner-product estimation!
  - **LEMUR (ICML 2026)** proved that multi-vector late-interaction MaxSim (like `eigenrhythm`'s `5 streams x 6 temporal tokens = 30 vectors/track`!) can be reduced via a **single-hidden-layer learned neural map** to a **single-vector MIPS search**, delivering an **order-of-magnitude speedup** over `MUVERA` and `PLAID`!
  - **RaBitQ-SSD (Oct 2026)** enables billion-scale 1-bit-split vector search directly off consumer NVMe SSD with provable error bounds and minimal RAM!
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  - Currently `encoder_v1` `track_compact` stores `30 x 256-d` INT8 stream vectors (`8,580 B/track` -> `8.2 GiB / 1M tracks`, `82 GiB / 10M tracks`), forcing `eigenrhythm` to rely on a single global `cf_emb` vector in Stage-1 and limiting rich multi-stream `SignedMaxSim` to tiny candidate sets.
  - Combine all three 2026 primitives:
    1. **LEMUR Stage-1 Multi-Stream Index:** Train LEMUR's lightweight 1-hidden-layer reduction over `encoder_v1`'s 30-token `(5x6, 256)` multi-stream tensors so Stage-1 retrieval searches **full multi-stream MaxSim similarity in ONE single-vector dot product**! (Unlocks instant `--drums-like`, `--vocals-like`, and multi-stream user-taste retrieval over 1M-10M tracks in `<2 ms` on CPU!)
    2. **TurboQuant 3-bit (`PolarQuant + QJL`) Storage:** Compress `stream_compact`, `mulan_emb`, and `cf_emb` from `8 bits/dim` INT8 down to **`2.5-3.0 bits/dim`** with zero training and unbiased cosine/IP estimation:
       - `track_compact` drops from `8,580 B/track` -> **`~2,900 B/track`** (`280 MiB / 100k`, `2.7 GiB / 1M`).
       - Coarse `cf_emb` (`256-d` at 2.5-bit or `64-d` at 2-bit QJL) drops to **`16-80 B/track`** -> **10M tracks fit in ~160-800 MB RAM**!
    3. **RaBitQ-SSD** for 10M+ full ListenBrainz/MusicBrainz local catalog search directly from laptop NVMe with `<500 MB` RAM!
- **Expected Upside (10x-50x Axis - Memory, Storage, and Retrieval Latency + Quality Unlock):**
  - **3x-30x smaller disk/RAM footprint** and **10x-50x faster multi-stream retrieval**, enabling `eigenrhythm` to scale from 10k-100k catalogs to **10M+ global tracks locally on a laptop/phone** AND bring rich 5-stream MaxSim directly into Stage-1 (unlocking `electronic` subgenre & vocal-veto retrieval at scale!).
- **Open Risks & Unknowns:**
  - `LEMUR` is a supervised reduction trained on a query distribution; out-of-distribution vibe queries or unusual `--drums-like` + `--no-vocals` combinations could lose recall compared to exact 30-token MaxSim unless backed by a `TurboQuant` exact rescoring pass on the Top-1,000 candidates.
  - Pure-Python / NumPy SIMD support: `TurboQuant` 3-bit unpacking + QJL sign-bit popcount needs a tiny C++/Rust/AVX2/AVX-512 extension (trivial on `flowz13` Zen 5, which has native AVX-512!).

---

### Moonshot M6: Full-Song Ultra-Low-Hz Encoding (`2-5 Hz` Dynamic Tokens) + `BITCOS` `1.485-Bit` Ternary CPU Weights

- **2026 Citations & Sources:**
  - **Breaking the 6.25 Hz Quality Cliff:** *"Probing Low Frame Rate Degradation in Neural Audio Codecs"*, Jun 2026, Interspeech 2026 - [arXiv:2606.16969](https://arxiv.org/abs/2606.16969) (proves smooth quality down to `3.1 Hz` and `1.6 Hz` by fixing token count per training clip!)
  - **FlexiCodec:** *"FlexiCodec: A Dynamic Neural Audio Codec for Low Frame Rates"*, ICLR 2026 - [arXiv:2510.00981](https://arxiv.org/abs/2510.00981) (dynamic `3 Hz` via adaptive frame merging in steady regions)
  - **DiffRhythm 2:** *"DiffRhythm 2: End-to-End Controllable Song Generation"*, Oct 2025 / 2026 - [arXiv:2510.22950](https://arxiv.org/abs/2510.22950) (`5 Hz` full-song music VAE covering 210+ seconds)
  - **BITCOS:** *"Breaking the 1.58-bit Barrier for Ternary LLMs"*, Sep 2026 - [arXiv:2609.16338](https://arxiv.org/abs/2609.16338) (distribution-adaptive bitmap+sign layout achieving `1.485 bits/weight` and faster CPU decode!)
  - **ScaleQ-1.58 (AYOT):** *"Attend to Your Own Thoughts: Breaking the Barrier for Post-Training Quantization of Reasoning LLMs through the Lens of 1.58-Bit Quantization"*, Aug 2026
- **What Changed vs 2024-2025:** In 2024-2025, audio encoders assumed 25-50 Hz frame rates were mandatory (limiting tracks to 15-30s crops), and 1.58-bit ternary models required expensive QAT from scratch with clumsy 5-trit packing. In 2026:
  - Interspeech 2026 (`arXiv:2606.16969`) proved the famous 6.25 Hz degradation cliff was a **training artifact**, unlocking `1.6-3.1 Hz` audio representations, while `FlexiCodec` (ICLR 2026) showed **dynamic variable-rate token merging** (`3 Hz` average: dense tokens on drum fills/drops/transitions, sparse tokens on steady loops!).
  - `BITCOS` (Sep 2026) exploited the fact that ~50% of ternary weights are zeros to pack ternary models down to **`1.485 bits/weight`** with direct SIMD acceleration on x86 CPUs!
- **Concrete Transfer Mechanism to `eigenrhythm`:**
  - **Full-Track Dynamic `2-5 Hz` Encoder (`encoder_v2`):** Replace the `3 x 15s` chunk heuristic (720 tokens at 16 Hz covering only 45s) with a **single-pass full-song frontend** that computes lightweight frame-level novelty/flux and dynamically merges steady-state bars (`FlexiCodec`-style) down to **`~3-4 Hz` (~720-960 tokens for an ENTIRE 4-minute song!)**. Now the encoder sees the *exact first 10 seconds* (crucial for skip prediction!), the full intro-to-drop tension curve (crucial for `electronic` music!), and the outro without increasing sequence length!
  - **BITCOS `1.485-bit` Ternary Distillation:** Because `encoder_v1` is *already trained via multi-teacher distillation* (Stage 1), applying ternary QAT / `ScaleQ-1.58` during Stage-1 distillation + `BITCOS` packing shrinks `base` (115M) from `119.74 MB` INT8 -> **`~21.3 MB`** (5.6x smaller than INT8, 20x smaller than FP32!) and `nano` (18M) -> **`~3.4 MB`**, while replacing CPU `INT8` multiplications with zero-skipping integer additions!
- **Expected Upside (10x Axis - 5x-20x Smaller Model + Full-Song Context):**
  - Eliminates 3x15s blind spots (**B3** skip/veto + **B4** `electronic` long-form progression) at the **exact same token budget**, while shrinking `base` to fit inside a mobile APK (`21 MB`) and cutting CPU memory bandwidth by `~5.4x`.
- **Open Risks & Unknowns:**
  - Preview mismatch: `eigenrhythm`'s external candidate pipeline often only resolves **30s previews** (Deezer/iTunes) rather than full 4-minute files! A full-song encoder MUST stay invariant to 30s vs 240s inputs (trainable via random-crop length augmentation + chunk-level supervision) or it will reintroduce preview-vs-lossless domain leakage!
  - `BITCOS` requires custom CPU kernels (not stock `onnxruntime` dynamic QUInt8) and ternary encoders can degrade fine continuous regression heads (`dynamics_16`, `cf_emb`) unless the frontend and final output heads stay FP16/INT8.

---

## 2. 2026 LLM & Transformer Frontier Transfers

Casting outside RecSys into core 2026 Transformer, sequence-modeling, post-training RL, and representation-geometry breakthroughs yields seven high-upside cross-domain transfers:

### L1. Kimi Attention Residuals (`AttnRes` / `Block AttnRes`)
- **2026 Citation:** Kimi Team (Moonshot AI), *"Attention Residuals"*, Mar 2026 - [arXiv:2603.15031](https://arxiv.org/abs/2603.15031)
- **Delta vs 2024-2025:** Standard PreNorm residual streams sum every layer uniformly (`h_l = h_{l-1} + f_l`), causing hidden-state norm explosion and drowning out crisp early acoustic features by layer 12. While `eigenrhythm` v1.1 added `PerHeadLayerWeighting` at the *output exit* (`WavLM`-style static scalar weights), **AttnRes** replaces fixed residual addition *inside the backbone* with lightweight **input-dependent softmax attention over earlier layer blocks** (`Block AttnRes`, e.g., 4 blocks of 3 layers).
- **Transfer to `eigenrhythm`:** In `encoder_v1` (12-layer Conformer), deep layers currently only read the blurred output of layer 11. With `Block AttnRes` (4 blocks, ~3 KB extra params on `base`, 100% pure-PyTorch ONNX-compatible!), a deep structural layer analyzing a vocal entrance or electronic drop can **dynamically attend directly back to raw timbre/transient features from Block 1** based on the current frame's content!
- **Expected Upside:** Higher multi-task representation fidelity across all 5 heterogeneous serving heads (`stream_compact`, `stem_active`, `mulan_emb`, `cf_emb`, `dynamics_16`) with `<1%` latency overhead; directly helps `electronic` and vocal-vs-instrumental gating.
- **Open Risks:** Slight activation memory increase during training (`4` cached block summaries); must verify INT8 dynamic quantization parity doesn't degrade softmax depth-routing weights.

### L2. `Mamba-3` (Complex-Valued MIMO State-Space Models) for Rhythmic & Harmonic Periodicity
- **2026 Citation:** *"Mamba-3: Improved Sequence Modeling using State Space Principles"*, Mar 2026 - [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- **Delta vs 2024-2025:** Prior SSMs (`Mamba-1/2`, rejected `AudioRWKV`) used real-valued diagonal state updates that notoriously failed at state tracking, counting, and oscillatory phase tracking. **Mamba-3 (Mar 2026)** introduces (1) **complex-valued state dynamics** (natively modeling damped/sustained oscillations!), (2) advanced SSM discretization, and (3) a **Multi-Input Multi-Output (MIMO)** formulation boosting expressivity at zero extra decode latency.
- **Transfer to `eigenrhythm`:** Music is literally coupled complex oscillators (tempo/BPM, bar-level 4/4/7/8 periodicity, harmonic modulation, synth LFO sweeps)! Replacing the local depthwise `ConvModule` (`kernel_size=15`, ~0.9s receptive field) inside half of `encoder_v1`'s Conformer blocks with a **hybrid Complex-MIMO Mamba-3 layer** (or using Mamba-3 as the sequential user-session encoder over listening timelines) gives native multi-bar phase/tempo tracking in `O(T)` time without quadratic attention!
- **Expected Upside:** Major unlock for **B4 (`electronic` genre)** where micro-groove, 16-bar filter sweeps, and tempo/meter phrasing define subgenres (house vs techno vs breakcore vs DnB) that 15-frame convolutions miss.
- **Open Risks:** Complex-valued ops must be lowered to real 2x2 rotation matrices (`[cos, -sin; sin, cos]`, same trick `encoder_v1` uses for RoPE) to preserve clean ONNX opset-18 CPU/INT8 export; custom scan kernels can be slower than fused GEMM on CPU unless chunk-parallelized.

### L3. Disentangled Routing & Filtering Attention (`Skew-Symmetric + Symmetric QK^T`)
- **2026 Citation:** *"The Routing and Filtering Structure of Attention"*, May 2026 - [arXiv:2605.18826](https://arxiv.org/abs/2605.18826); also *Keyless Attention* (Jul 2026, Value-Only Cache)
- **Delta vs 2024-2025:** Standard multi-head attention treats `Q K^T` monolithically across every head and layer. `arXiv:2605.18826` (May 2026) proves that `Q K^T` canonically decomposes into a **low-rank skew-symmetric routing component** (directional temporal flow: "beat A leads to drop B") and a **symmetric filtering component** (similarity pooling: "group all hi-hat frames together"), showing that routing operates at very low rank and can be heavily compressed/linearized without accuracy loss.
- **Transfer to `eigenrhythm`:** Apply explicit **Symmetric/Skew-Symmetric Head Decomposition** in both `encoder_v1`'s Conformer AND `SetRankV2`/user-history attention:
  - In `encoder_v1`: half the heads use low-rank skew-symmetric attention (directional rhythmic/structural transitions, `d_head / 4` rank -> faster CPU matmuls), half use symmetric attention (`Q = K`, cutting Key projection params & compute in half!).
  - In Stage-2 Reranking: symmetric attention models candidate-to-candidate redundancy/diversity (`cap=2` / artist similarity), while skew-symmetric attention models relative pairwise dominance ("Candidate A beats Candidate B")!
- **Expected Upside:** 15-30% faster attention FLOPs on CPU + cleaner inductive bias for listwise ranking dominance vs diversity clustering.
- **Open Risks:** Restricting `Q=K` on symmetric heads could slightly reduce capacity on asymmetric cross-modal queries (only apply to self-attention, never cross-attention).

### L4. Titans / `MIRAS` / Nested Learning for Online Sequential User-Taste Memory
- **2026 Citation:** A. Behrouz, P. Zhong, V. Mirrokni (Google Research), *"Titans: Learning to Memorize at Test Time"* (2025/2026), *"MIRAS: It's All Connected"* (2025/2026), and *"Nested Learning"* (2025/2026, introducing `Moneta`, `Yaad`, `Memora`, and `Hope`).
- **Delta vs 2024-2025:** Note why this is completely distinct from the rejected encoder-side `TTT`: instead of updating audio encoder weights per track, **MIRAS** unifies associative memory with **non-Euclidean `l_p` attentional bias objectives (Huber/L1 robust memory in `Yaad`!) + surprise-gated momentum + adaptive forgetting** over long temporal event streams.
- **Transfer to `eigenrhythm`:** `eigenrhythm` currently collapses a user's entire multi-year play/skip timeline into a **static scalar ACT-R decay weight** (`sum (t - t_k)^-d`), throwing away session order, taste drift, phase transitions ("my 2024 shoegaze era vs my 2026 breakcore era"), and **surprise signals** (when a user unexpectedly loops an outside-scene track 5 times!).
  - Model each user's listening history as a tiny **MIRAS-`Yaad` Neural Taste Memory** (a 2-layer MLP `M_u` of ~32K weights updated sequentially across the user's play/skip stream using a **Huber/L1 robust loss** so one-off outlier/party plays don't corrupt taste, while high-surprise repeat plays trigger large momentum updates, and skips apply signed repulsive updates!).
  - Pairs short-term session context (last 30 minutes) with persistent long-term neural memory `M_u` (Titans `MAG` / `MAC` pattern), updating incrementally in `<1 ms` per new scrobble or feedback event!
- **Expected Upside:** Directly solves **continual online personalization**, **B3 (skips & taste drift)**, and **hyper-eclectic multi-era users** without full daily retraining.
- **Open Risks:** Needs careful evaluation on static `bench_p6` (which lacks fine-grained timestamps for all 40k ListenBrainz users, so benefits show most strongly on chronological `overall_chrono` and real live `library.db` streams).

### L5. `Listwise Policy Optimization (LPO)` + `Range-GRPO` + `GPRL` for Stage-2 & Online Bandit Alignment
- **2026 Citations:**
  - **LPO:** *"Listwise Policy Optimization: Group-based RLVR as Target-Projection on the LLM Response Simplex"*, May 2026 - [arXiv:2605.06139](https://arxiv.org/abs/2605.06139)
  - **Range-GRPO:** *"Range-GRPO: Policy Optimization via Pairwise Relations among Reward Intervals"*, Oct 2026 - [arXiv:2610.00392](https://arxiv.org/abs/2610.00392)
  - **GPRL / Ranking Reward Models:** *"From Absolute to Relative: Rethinking Reward Shaping in Group-Based RL"* (Jan 2026) & *General Preference RL (GPRL)* (2026, embedding preferences in multi-dimensional subspaces to stop single-axis collapse)
- **Delta vs 2024-2025:** 2024-2025 rankers used pointwise BCE, pairwise Bradley-Terry, or naive `ListNet` cross-entropy treating noisy implicit plays (1 play vs 0 plays) as exact scalar ground truth. In 2026, **LPO** formulated group-relative optimization as **exact target-projection on the candidate simplex** with monotonic improvement guarantees, **Range-GRPO** replaced noisy scalar pseudo-rewards with **conformally calibrated reward intervals** (so uncertain items don't get over-penalized against unplayed items!), and **GPRL** proved that multi-dimensional preference spaces prevent diversity/popularity collapse.
- **Transfer to `eigenrhythm`:**
  1. **Range-GRPO Objective for Implicit Feedback (`B1`, `B3`, `B4`):** In implicit music logs, an unplayed track is NOT a confirmed negative (`reward in [0.0, 0.4]` uncertainty interval), a skip is a sharp negative (`[-1.0, -0.6]`), 1 play is moderate (`[0.4, 0.7]`), and sticky `>=3` plays is strong (`[0.85, 1.0]`). Training Stage-2 (`MLP500` / `SetRankV2` / `TastePFN`) with **interval-calibrated pairwise/listwise advantages (`Range-GRPO`)** stops the reranker from aggressively pushing down unheard long-tail gems (`Q1` obscure tracks) that merely lacked exposure!
  2. **LPO Simplex Projection + GPRL Multi-Axis Rewards:** Simultaneously optimize relevance + diversity (`ua@20`, `ILD@20`) + novelty (`IPS`) as a multi-dimensional preference subspace directly inside Stage-2 and `bandit.py`, eliminating post-hoc greedy `cap=2` hacking (which currently costs `-0.022` NDCG@20!).
- **Expected Upside:** Cleaner Stage-2 optimization (`+0.008 to +0.020` Flagship NDCG@20), higher `IPS Cold` & `Long-Tail`, and dramatically safer online bandit updates from sparse user feedback.
- **Open Risks:** Interval calibration hyperparameters must be tuned on disjoint internal val (`600` users) or intervals become too wide (weakening gradient signal).

### L6. Platonic JEPA Alignment Theorem + `Spherical Steering` + `dRAE` Hyper-Spherical Codes
- **2026 Citations:**
  - **Platonic JEPA Theorem:** R. Balestriero & Y. LeCun, *"Proving and Improving the Platonic Representation Hypothesis with JEPAs"*, Oct 2026 - [arXiv:2610.39302](https://arxiv.org/abs/2610.39302)
  - **Spherical Steering:** You et al., *"Spherical Steering: Geometry-Aware Activation Rotation for Language Models"*, Feb 2026, ICML 2026 - [arXiv:2602.08169](https://arxiv.org/abs/2602.08169)
  - **dRAE:** *"dRAE: Representation Autoencoder with Hyper-Spherical Codes"*, Jul 2026 - [arXiv:2607.22148](https://arxiv.org/abs/2607.22148)
- **Delta vs 2024-2025:** Prior multi-teacher distillation (`AM-RADIO`) mapped a shared student latent to each teacher via unconstrained unconstrained MLPs, risking teacher interference and anisotropy, while user taste steering (`vibe + taste` or `taste - skip`) used naive **additive vector arithmetic** (`u + alpha * v`), which distorts norms and causes representation collapse on the hypersphere. In 2026, Balestriero & LeCun proved that distinct modalities/views converge to the **exact same representation up to an orthogonal rotation**, and ICML 2026's **Spherical Steering** replaced additive vector shifts with **training-free geodesic rotation on the hypersphere** with confidence gating!
- **Transfer to `eigenrhythm`:**
  1. **Orthogonal Procrustes Multi-Teacher Alignment (Stage 1):** Before Phase 7 multi-teacher distillation (`OMAR-RQ`, `MERT-v1-330M`, `CLAP2-L`, `MuQ-MuLan`), align the whitened teacher subspaces via orthogonal Procrustes / Platonic rotation (`arXiv:2610.39302`) so all 4 teachers pull the Conformer backbone in **geometrically coherent directions** rather than fighting over conflicting basis orientations!
  2. **Geodesic Spherical Steering for `--vibe`, `--no-vocals`, & Skip Avoidance:** Replace additive score/vector blending in `find.py`, `/api/radio/{id}`, and negative-subspace skip avoidance (`user_neg_items`) with **confidence-gated hyperspherical geodesic rotation** (`Spherical Steering`)! Rotating a user's taste vector *away* from their skip centroid along the hypersphere preserves unit-norm geometry and prevents the off-manifold distortion that limits linear subtraction (`0.5935` veto AUC).
- **Expected Upside:** Faster, cleaner Stage-1 convergence (higher multi-teacher parity in `nano` 18M!) + instant, zero-retraining improvements in vibe search, radio steering, and skip vetoing.
- **Open Risks:** Orthogonal alignment only holds for shared mutual-information subspaces; teacher-specific orthogonal components (e.g., `CLAP2-L` text-aligned semantics vs `MERT` pitch/chords) still need dedicated subspace slices or `dRAE` hyper-spherical decoupling.

### L7. `CRAM` (Classical Energy-Based Associative Memory) for Global Crate & Playlist Optimization
- **2026 Citation:** Prefrontal, *"Classical Energies Learn to Reason 1,000x Faster than Looped Models"*, Nov 2026 - [arXiv:2611.17309](https://arxiv.org/abs/2611.17309)
- **Delta vs 2024-2025:** Looped/reasoning Transformers take dozens of expensive autoregressive steps to satisfy global combinatorial constraints; `CRAM` (Nov 2026) proves that compact classical energy minimization (Hopfield/Ising-style continuous relaxation over coupled constraints) solves hard combinatorial constraint-satisfaction **1,000x faster** than looped Transformers.
- **Transfer to `eigenrhythm`:** Generating a 20-track `daily` / `deep-cuts` / `outside` crate from Top-500 candidates is a **combinatorial optimization problem** balancing relevance, `cap=2` artist diversity, `ILD@20` sonic spread, genre calibration (`KL@20`), BPM/energy sequencing arc, and epistemic exploration! Replace greedy top-down `cap=2` truncation with a `<1 ms` **CRAM energy solver** over the Top-500 candidate graph (`E(x) = -sum s_i x_i + lambda_art * x^T A_art x + lambda_sim * x^T S_audio x + lambda_cal * KL(G x || p_user)`), optimizing the entire 20-track set jointly!
- **Expected Upside:** Recovers a huge chunk of the `-0.022` NDCG@20 penalty currently lost between `Peak (cap=None)` (`0.1837`) and `Flagship (cap=2)` (`0.1614`) while simultaneously improving `Genre KL@20`, `ILD@20`, and `Coverage@20`!
- **Open Risks:** Pure quadratic/energy re-ranking only rearranges Stage-2 scores (cannot fix bad underlying relevance scores); must avoid over-smoothing top-1 precision (`MRR`).

---

## 3. 2026 Audio & Audio-Generation Frontier Transfers

Hunting across 2026 audio SSL, generative music DiT/flow-matching, audio world models, synthesizer inversion, and audio-language models reveals six non-obvious transfers directly targeting `encoder_v1`'s acoustic blind spots:

### A1. `AudioFM` (Google Research / DeepMind) as Next-Gen Stage-1 Teacher
- **2026 Citation:** Y.-M. Li, R.-D. Zhang, A. Wang et al. (Google Research / DeepMind), *"AudioFM: Towards General Purpose Audio Representation Learning"*, Oct 2026 - [arXiv:2610.34183](https://arxiv.org/abs/2610.34183)
- **Delta vs 2024-2025:** Prior audio SSL models forced a split: contrastive clip models (`CLAP`, `MuQ-MuLan`) captured global vibe but blurred fine transients, while masked frame models (`MERT`, `OMAR-RQ`) captured local notes/chords but lacked global scene coherence. **AudioFM (Oct 2026)** unifies **recording-level contrast + patch-wise masked latent discrimination + temporal neighbor consistency** in one foundation architecture, establishing new 2026 SOTA across global scene understanding and fine-grained acoustic events.
- **Transfer to `eigenrhythm`:** Evaluate `AudioFM` (once weights are accessible / on `bench_p6` linear probe first, just like the `#542` `CLAP2-L` probe!) as either an additional Stage-1 teacher or a direct replacement for redundant teacher overlap. Even without external weights, its **hybrid training recipe** (recording-level contrast + masked patch latent prediction + temporal neighbor consistency) can be added natively as a **self-supervised auxiliary loss** directly on `encoder_v1` during Stage 1 over FMA-large + MTG-Jamendo!
- **Expected Upside:** Stronger zero-shot acoustic discrimination (`Pure Audio` lift above `0.0492`) and sharper generalization to non-Western, field-recording, and experimental electronic music absent from supervised tags.
- **Open Risks:** Open-weights availability & license check needed for Google DeepMind checkpoints; the *training objective* itself is 100% open and immediately implementable.

### A2. `Music-JEPA` Self-Supervised Latent World-Model Objective (Predicting Musical Transitions)
- **2026 Citation:** Z. Wang, K. Fang, Y. LeCun (NYU / MBZUAI / McGill / AMI Labs), *"Music-JEPA: Learning a World Model of Sound from Action"*, Jul 2026 - [arXiv:2607.22000](https://arxiv.org/abs/2607.22000) (plus `Audio-JEPA` 2025-2026 extensions)
- **Delta vs 2024-2025:** Masked reconstruction models (`MAE`, `OMAR-RQ` masked token prediction) waste capacity predicting stochastic acoustic textures (cymbal noise, reverb tails) rather than *causal musical structure*. `Music-JEPA` (Jul 2026) trains an action/transition-conditioned **latent world model** predicting future musical states in an abstract embedding space, learning deep representations of rhythm, tension/release, beat structure, and harmonic motion without waveform reconstruction bias.
- **Transfer to `eigenrhythm`:** Add a **Next-Window Latent Predictor Head (`JEPA-Transition`)** to `encoder_v1` during Stage-1 training (zero serving cost, dropped at ONNX export!):
  - Given temporal windows `k = 1..4` (first 10s of a 15s chunk, or `early -> peak` across track sections!), predict the EMA-teacher latent representation of window `k+1` (or `peak` from `early`) conditioned on `trajectory_6` dynamics delta!
  - Bonus downstream signal: the **JEPA prediction error (musical surprise / predictability profile)** of a track! Listeners strongly prefer or veto tracks based on *predictability vs surprise* (e.g., formulaic pop vs jagged IDM/breakcore, or flat monotonous loops vs evolving drops!). Exposing `jepa_surprise_curve` (4 scalars!) as an output head gives Stage-2 and Skip-Veto a completely new orthogonal signal!
- **Expected Upside:** Directly attacks **B3 (Skip/Veto AUC `0.5935`)** and **B4 (`electronic` music)** by encoding rhythmic/structural *expectation and drop-payoff* rather than static timbre averages.
- **Open Risks:** JEPA predictors require careful EMA target scheduling and collapse prevention (though Stage-1 multi-teacher supervision already anchors the encoder strongly against representation collapse!).

### A3. Generative-to-Discriminative Flow/DiT Feature Transfer & `iREPA` Structural Alignment
- **2026 Citations:**
  - **iREPA:** *"What matters for Representation Alignment: Global Information or Spatial Structure?"*, Dec 2025 / ICLR 2026 - [arXiv:2512.10794](https://arxiv.org/abs/2512.10794)
  - **ACE-Step & DiffRhythm 2:** Open-source generative music DiT / Flow-Matching foundation models (`ACE-Step`, `DiffRhythm 2` [arXiv:2510.22950](https://arxiv.org/abs/2510.22950))
  - **Multi-Layer Attentive Probing for Audio (2026):** Demonstrating intermediate generative/SSL layers carry dramatically richer musical structure than final-layer global pools.
- **Delta vs 2024-2025:** 2024-2025 MIR encoders exclusively distilled from *discriminative* or *SSL* teachers (`MERT`, `OMAR-RQ`, `CLAP`). Meanwhile, 2025-2026 **generative music flow-matching DiTs** (`ACE-Step`, `DiffRhythm 2`) trained on millions of full-length songs had to learn *exact arrangement, stereo production, bassline-to-kick lock, vocal phrasing, and genre-authentic mixing* in order to synthesize realistic audio! Furthermore, **iREPA (ICLR 2026)** proved that what transfers structural richness between encoders and generative DiTs is **pairwise token spatial/temporal affinity structure** (not global pooled cosine!).
- **Transfer to `eigenrhythm`:**
  1. **Probe a Frozen Generative Music DiT Teacher (Offline Stage-1):** Run a single-step intermediate denoising pass (`t = 0.15`, low noise) through an open-weights music flow-matching DiT (`ACE-Step` or `DiffRhythm 2` mid-blocks) on our `bench_p6` probe set (`10k` tracks) to test whether **generative mid-layer features** beat discriminative `OMAR-RQ`/`MERT` on `electronic` and `Pure Audio` NDCG! If it passes the `#542` probe bar, add it as a **training-only Stage-1 teacher** (zero inference cost!).
  2. **`iREPA` Pairwise Token-Affinity Distillation Loss:** Upgrade `encoder_v1`'s `AMRadioMultiTeacherLoss` by adding `iREPA`-style **2D time-stream pairwise Gram-matrix matching** (`CosSim(h_i, h_j)` across the `6` temporal windows and `5` streams) with convolutional spatial-normalized projectors! This preserves fine-grained intra-track structural contrast (`verse vs drop`) that global cosine averaging erases.
- **Expected Upside:** Unlocks production-quality, mix-engineering, and arrangement taste signals invisible to discriminative taggers; directly lifts **B4 (`electronic` / `rock_indie`)** and **B3 (within-artist skip discrimination)**.
- **Open Risks:** Generative DiTs are heavy (`1B-3B` params) for offline feature extraction on 150k tracks (needs fast `bf16` single-step extraction on Colab H100/A100); must verify license compatibility and check whether generative DiTs over-index on loudness/mastering rather than melody.

### A4. Off-Manifold Synthesizer Inversion Flow Latents for Electronic & Sound-Design Discrimination
- **2026 Citation:** B. Hayes (Sony CSL Paris), *"Off-Manifold Robustness in Synthesizer Inversion with Joint Distribution Flow Matching"*, Sep 2026, ISMIR 2026 - [arXiv:2609.20677](https://arxiv.org/abs/2609.20677)
- **Delta vs 2024-2025:** Prior timbre/synth-inversion models broke completely on real mixed audio ("off-manifold collapse"). Hayes (ISMIR 2026) solved **off-manifold robustness** via joint distribution continuous normalizing flows, mapping messy real-world recordings back into interpretable, continuous **sound-design / synthesizer control latents** (oscillator waveform, filter cutoff/resonance, ADSR envelope, FM/LFO modulation depth, saturation).
- **Transfer to `eigenrhythm`:** `electronic` is `eigenrhythm`'s #1 weakest genre (`0.0222` Pure Audio NDCG, `0.1259` Flagship vs `0.1753` Pop) because standard Mel/CQT/MERT embeddings blur instrumental synth subgenres. Adding an auxiliary **Sound-Design / Synth-Physics Teacher or Synthetic-Synth Pretraining Task** (training a compact `sound_design_32` head on synthetic Surge XT / Dexed patches + joint-distribution off-manifold flow matching to real `FMA`/`Jamendo` electronic tracks!) teaches `encoder_v1` to separate supersaw trance, FM neurofunk, acid 303 techno, warm analog ambient, and chiptune by **physical synthesis axes**!
- **Expected Upside:** Surgical strike on **B4 (`electronic` Pure Audio & Cold NDCG)** and zero-shot `--vibe` queries like `"fast euphoric supersaw hardcore"` or `"squelchy acid bassline"`.
- **Open Risks:** Synth-physics latents are maximally informative on electronic/synth-heavy genres (~15-25% of catalogs) and less relevant to acoustic folk/classical, so they must live in a compact auxiliary subspace rather than crowding out vocal/harmonic capacity.

### A5. `OmniCodec` & `AllMusicCaps` (MTG-UPF 2026) for Disentangled Semantic-Acoustic & Vibe Alignment
- **2026 Citations:**
  - **OmniCodec:** *"OmniCodec: Low Frame Rate Universal Audio Codec with Semantic-Acoustic Disentanglement"*, Mar 2026 - [arXiv:2603.20638](https://arxiv.org/abs/2603.20638)
  - **AllMusicCaps (MTG-UPF):** MTG-UPF (same lab as `OMAR-RQ`!), Aug 2026 - [arXiv:2608.25244](https://arxiv.org/abs/2608.25244)
  - **BandTok:** *"Modeling Music as a Time-Frequency Image: A 2D Tokenizer for Music Generation"*, 2026
- **Delta vs 2024-2025:** 2025 music-text alignment (`MuQ-MuLan`) relied on narrow or noisy caption datasets and coupled semantic tags with acoustic fidelity. In 2026, MTG-UPF (the creators of `OMAR-RQ`!) released **AllMusicCaps** (`arXiv:2608.25244`), scaling richly structured music captioning/CLAP data, while **OmniCodec** (`arXiv:2603.20638`) introduced **self-guided semantic-acoustic disentanglement** across music, speech, and general sound at low frame rates.
- **Transfer to `eigenrhythm`:**
  - Use `OmniCodec`'s **explicit orthogonal semantic-vs-acoustic disentanglement loss** inside `encoder_v1` to cleanly separate `mulan_emb` / `cf_emb` (cultural/semantic/vibe) from `stream_compact` (pure acoustic timbre/groove) so Stage-2 CF fine-tuning NEVER blurs acoustic similarity (`--drums-like` / `--radio`).
  - Leverage `AllMusicCaps` captions (or an `AllMusicCaps`-trained text-audio teacher) to upgrade `eigenrhythm find --vibe` and bridge **B2 (acoustic disconnect)** via rich textual scene/era/mood descriptors!
- **Open Risks:** Caption-trained models can inherit English/Western musicology biases; must keep genre-agnostic acoustic teachers (`OMAR-RQ` / `MERT` / `AudioFM`) balanced via `e-means` cluster curation.

### A6. `MusicTwins` & `Audio Flamingo Next`: Offline Persona & Skip-Rationale Distillation
- **2026 Citations:**
  - **MusicTwins:** *"MusicTwins: Training Audio-Language Models to Listen like Their Persona"*, Oct 2026 - [arXiv:2610.32495](https://arxiv.org/abs/2610.32495) (built on NVIDIA's **Audio Flamingo Next** / **Audio Flamingo 3**, 2025-2026)
- **Delta vs 2024-2025:** Large Audio-Language Models (LALMs) previously answered generic objective questions ("what instrument is playing?"). `MusicTwins` (Oct 2026) trains an LALM via SFT + RL to simulate **individual human listener personas** reacting to music (why *this* specific listener loves or hates *this* specific track!).
- **Transfer to `eigenrhythm`:** Obviously a 7B+ LALM cannot run locally per candidate on CPU. Instead, use it **strictly offline as a training-data synthesizer / teacher**! Feed 5,000 hard in-album positive-vs-skip pairs (`track A played 15x vs track B skipped on same album`) + persona summaries into `Audio Flamingo Next` / `MusicTwins` offline to generate **explicit structured audio-critique labels** (e.g., `intro_lag`, `vocal_harshness`, `tempo_drop`, `repetitive_hook`, `mix_muddy`, `emotional_payoff`), and distill those fine-grained **preference-critique axes** into a 16-d serving head (`critique_16`) inside `encoder_v1`!
- **Expected Upside:** Gives a 17M-115M local CPU encoder access to **human-level music-critic reasoning** about *why* two acoustically similar tracks by the same artist produce opposite play/skip outcomes (**B3** `veto/skip-vs-play` breakthrough!).
- **Open Risks:** Synthetic LALM critiques can hallucinate musical details (especially timing/BPM); must validate via strict held-out `veto/within-liked-artists` AUC probe before scaling offline generation.

---

## 4. 2026 Retrieval, Ranking, Metric Learning & Cold-Start Frontier

Tracing 2026 breakthroughs at SIGIR, KDD, ICML, ISMIR, and RecSys 2026 surfaces five high-impact mechanisms directly upgrading `eigenrhythm`'s retrieval, semantic indexing, and Stage-1/Stage-2 coupling:

### R1. `Rabtriever`: JEPA On-Policy Distillation from Heavy Rerankers into Fast Retrievers
- **2026 Citation:** *"Efficient Rationale-based Retrieval: On-policy Distillation from Generative Rerankers based on JEPA"*, Apr 2026 - [arXiv:2604.23336](https://arxiv.org/abs/2604.23336) (plus 2026 *Trust Region On-Policy Distillation*)
- **Delta vs 2024-2025:** Classic cross-encoder-to-bi-encoder distillation trained on static offline negatives, suffering severe distribution shift (the fast retriever never saw its own top-200 hard false positives!). **Rabtriever (Apr 2026)** combines **On-Policy Distillation (OPD)** (sampling the student retriever's actual live top-K errors!) with a **JEPA latent alignment loss** that distills a massive, slow, reasoning/cross-attention teacher reranker directly into an ultra-fast dual-encoder representation!
- **Transfer to `eigenrhythm`:** Look at `bench_p6`'s exact numbers: Stage-1 `Recall@200` is `0.4009`, while a slow heavy teacher (combining full 40k/200k warm `RDLAE` + `EASE^R` + multi-hop artist graph + `TastePFN` cross-attention!) achieves far higher recall and ranking quality on the training users.
  - Run **On-Policy Distillation (OPD)** during Stage-2 `encoder_v1` / `cf_emb` training: at each training epoch, actually retrieve the student's **live Top-200 false positives** across the training catalog using the student's current `EB-Ridge` / `cf_emb`, score those exact hard negatives with the full warm teacher (`RDLAE + 2-hop graph + SetRank/TastePFN`), and backprop JEPA/KL target alignment into `cf_emb`!
- **Expected Upside:** Directly lifts Stage-1 `Recall@200` (`0.4009 -> 0.48+`) and pushes **underground `Q1` & `electronic` false positives** out of the Top-200 without adding a single FLOP at inference!
- **Open Risks:** On-policy top-K mining over 100k tracks during training requires periodic index refreshes (every ~500 steps using fast GPU/FAISS matmul) and careful `Trust Region` clamping so noisy warm-CF labels don't collapse strict `R6` cold-start generalization.

### R2. Next-Gen Adaptive, Differentiable, Modality-Fused Semantic IDs (`FusID` + `DIGER` + `AST`)
- **2026 Citations:**
  - **FusID:** H. Kim, Y. Hou, J. McAuley (UCSD), *"FusID: Modality-Fused Semantic IDs for Generative Music Recommendation"*, Jan 2026, ISMIR 2026 - [arXiv:2601.08764](https://arxiv.org/abs/2601.08764)
  - **DIGER:** *"DIGER: Differentiable Semantic Indexing for Generative Recommendation"*, Jan 2026, SIGIR 2026 - [arXiv:2601.19711](https://arxiv.org/abs/2601.19711)
  - **Adaptive Silhouette Tree (AST):** *"Adaptive Silhouette Tree: Adaptive Semantic ID Construction for Generative Recommendation"*, Nov 2026, RecSys 2026 - [arXiv:2611.11549](https://arxiv.org/abs/2611.11549)
  - **Evaluation Integrity (`CCE`):** *Collision-Corrected Evaluation* (2026, proving naive SID collision handling inflates benchmarks)
- **Delta vs 2024-2025:** 2024-2025 Semantic IDs (`TIGER`, fixed RQ-VAE) suffered three fatal flaws for music: (1) static reconstruction-only codebooks mismatched recommendation gradients, (2) fixed branching factors (`256 x 256 x 256`) shattered sparse underground genres while overcrowding mainstream pop, and (3) independent audio/text tokenization caused redundancy. In 2026:
  - **FusID (ISMIR 2026)** introduced zero-conflict **modality-fused music SIDs** controlling cross-modal redundancy across audio + metadata/text.
  - **DIGER (SIGIR 2026)** made SID indexing **end-to-end differentiable** via Gumbel-exploration with uncertainty decay so collaborative ranking gradients reshape the discrete hierarchy!
  - **AST (RecSys 2026)** replaced rigid fixed-width RQ-VAE with **dynamic silhouette-maximizing branching trees** - fine splits in dense mainstream pop, tight coherent clusters in sparse underground/electronic!
- **Transfer to `eigenrhythm`:**
  - Add a tiny **4-level Audio-Only Adaptive Semantic ID (`AST` + `DIGER` + `FusID`)** head on top of `encoder_v1`'s `(cf_emb, mulan_emb, stream_compact)`!
  - Even for a **brand-new 0-play `R6` track**, `encoder_v1` assigns a deterministic hierarchical Semantic ID `(c_1, c_2, c_3, c_4)` purely from audio (32 bits total = **4 bytes per track**!).
  - Enables two killer upgrades:
    1. **Hierarchical Underground Smoothing (`B4` `Q1` Obscure & Light Users):** When a light user has only 25 plays or obscure underground tracks, hierarchical prefix matching `(c_1, c_2)` gives clean, non-linear scene-level backoff without drowning in popularity bias!
    2. **Ultra-Compact Generative Trie Retrieval (CPU-native):** A tiny 3M-param autoregressive sequence model predicts the user's next Semantic ID prefixes `(c_1 -> c_2 -> c_3)` directly from their session history (beam-searched against the local catalog trie in `<1 ms`!), acting as a **true non-linear sequential Stage-1 retriever** alongside `EB-Ridge`!
- **Expected Upside:** Major boost on **B4 (`Q1` underground `-28%` R@200 gap, `electronic`, light users)** and **session-aware playlist continuation**, at **4 bytes/track** index cost.
- **Open Risks:** Cold-start reproducibility audit (`arXiv:2603.29845`, Mar 2026) warns that naive generative SID models underperform dense retrieval on strict item cold-start unless explicitly aligned (`STAR` / `DIGER`) and evaluated with **Collision-Corrected Evaluation (`CCE`)**. Always fuse SID retrieval with dense `EB-Ridge` rather than replacing dense retrieval blindly.

### R3. `Learned Hybrid Fusion (LHF)` & Context-Conditioned Retrieval Routing
- **2026 Citation:** *"Diagnosing and Mitigating Retrieval Bottlenecks in LLM-Based Cold-Start Recommendation"*, Jun 2026 - [arXiv:2606.29947](https://arxiv.org/abs/2606.29947)
- **Delta vs 2024-2025:** `p6g` replaced `48%` noisy `w_local + w_csls` with a **single global static ratio** (`88% EB-Ridge / 12% CSLS`), winning `+0.0201` NDCG@20. `arXiv:2606.29947` (Jun 2026) diagnoses why static retrieval fusion still misses massive oracle coverage across heterogeneous users (narrow vs eclectic, obscure vs mainstream, acoustically connected vs disconnected) and introduces a tiny **Learned Hybrid Fusion (LHF)** router that dynamically weights heterogeneous retrievers per user/query to maximize Stage-1 oracle coverage!
- **Transfer to `eigenrhythm`:** Combine **4 genuinely orthogonal zero-CF Stage-1 retrievers** - (1) Adaptive `EB-Ridge` on `cf_emb`, (2) `LEMUR` multi-stream acoustic MaxSim, (3) `DiffCold`/`SourceFlow` multi-hypothesis bridge retriever, and (4) `AST/FusID` hierarchical Semantic ID trie - using a tiny 1K-param **LHF per-user gating network** conditioned on `[log(L), genre_entropy, audio_dispersion, mean_popularity, top_artist_share]`.
  - Example: For a hyper-eclectic `Q4` or obscure `Q1` user, LHF automatically shifts budget toward `AST` + `SourceFlow` + `LEMUR` multi-stream; for a mainstream `Q1`-mono-genre heavy user, it concentrates on `EB-Ridge`!
- **Expected Upside:** Pushes Stage-1 `Recall@500` from `0.5703 -> 0.65+` (`Hit@500` `96% -> 98.5%`) and directly lifts **B2 (worst-100)** and **B4 (obscure/electronic)** at near-zero CPU cost.
- **Open Risks:** Must train LHF strictly on disjoint internal val users (`600+`) using oracle-coverage / Recall@500 surrogate objectives to prevent overfitting to mainstream user ratios.

### R4. `WHALE` (HSTU + Wukong Cross-Sequence Fusion) & `OneReason` Coarse-to-Fine Cognition for Stage-2
- **2026 Citations:**
  - **WHALE / INDWHALE:** RecSys 2026 (fusing `Wukong` high-order feature-interaction layers with `HSTU` ultra-long sequential user history so dense candidate features dynamically query raw sequence behaviors)
  - **OneReason:** Kuaishou (`OneRec` family), *"OneReason: Think-Before-Answer in Generative Recommendation"*, Jun 2026 - [arXiv:2606.06260](https://arxiv.org/abs/2606.06260) (3-level coarse-to-fine item perception + cognition-enhanced reasoning)
- **Delta vs 2024-2025:** `p6g`'s `SetRankV2` failed to beat `MLP500` on `cap=2` (`0.1596` vs `0.1614`) because it only ran self-attention over 47 pre-summarized candidate scalars without querying the user's raw sequential history or capturing high-order feature crosses (`artist_coherence x dynamics_delta x popularity x vocal_activity`). **WHALE (RecSys 2026)** showed that the magic happens when **Wukong-style Factorization-Machine / high-order cross-feature embeddings actively query the user's HSTU sequence history**!
- **Transfer to `eigenrhythm`:** Upgrade `SetRankV2` into a tiny **50K-param `Mini-WHALE` Stage-2 Reranker** (CPU `<10 ms` for Top-500):
  1. **Wukong Cross-Block** over the 47 listwise features + `dynamics_16` + `trajectory_6` + `stem_active` (capturing non-linear 2nd/3rd-order interactions like `low_pop * high_artist_coherence * low_vocal_mismatch`).
  2. **HSTU Pointwise-Aggregated Cross-Attention** (using SiLU gating instead of softmax, preserving preference *intensity* rather than normalizing weights to sum to 1!) from each Top-500 candidate directly into the user's top-`K=64` highest-ACT-R plays + recent skips!
  3. **OneReason Coarse-to-Fine Auxiliary Supervision:** Jointly predict coarse macro-scene match -> mid artist/vibe match -> fine track stickiness/skip in a 3-head cascade so the reranker builds hierarchical calibration before final scoring!
- **Expected Upside:** Solves why `SetRankV2` stalled in `p6g`, unlocking `+0.015 to +0.035` Cold NDCG@20 on Top-500 (`B1`) and fixing the Strict `R6` regression (`0.2629 -> 0.31+`).
- **Open Risks:** Higher parameter count than `MLP500` (50K vs 6K) requires training on 15k-40k external ListenBrainz users with strong feature/history dropout so it beats `MLP500` on strict `cap=2` AND `R6` without overfitting.

### R5. Label-Free 2026 Encoder Diagnostics: Pitch-Transposition Equivariance & Multi-Layer Attentive Probing
- **2026 Citations:**
  - *"Systematic Layer-Wise Analysis of Music Foundation Models"* (2026, introducing **pitch-transposition equivariance** as a label-free indicator of tonal/harmonic quality across 12 music foundation models)
  - Multi-layer attentive probing for audio transfer (2026 arXiv)
- **Delta vs 2024-2025:** Linear probing only the final pooled layer hid tonal/harmonic collapse and required expensive downstream RecSys sweeps to diagnose encoder bugs. 2026 MIR diagnostics proved that **pitch-transposition equivariance** (measuring whether shifting audio by `+/- k` semitones produces a consistent, predictable latent rotation) + **label-free spectral rank / anisotropy probes** predict downstream musical quality *before* Stage-2 training!
- **Transfer to `eigenrhythm`:** Add a 30-second local CPU **Phase 7 Checkpoint Health Gate** checking: (a) pitch-transposition equivariance on `stream_compact` (harmony/other/bass heads), (b) codec/loudness invariance cosine (`>0.98`), (c) effective rank (`eRank`) per MRL prefix (`d64/d128/d256`), and (d) multi-layer attentive probing across all 12 Conformer layers.
- **Expected Upside:** Prevents wasted Colab H100/A100 GPU hours by catching tonal collapse, teacher interference, or MRL dimensional collapse early in Stage 1.
- **Open Risks:** Purely diagnostic (zero direct inference lift on its own, though it directly improves iteration velocity and teacher selection).

---

## 5. Master Frontier Synthesis Matrix (Hand-Off to Adversarial Auditor)

| ID | Frontier Idea | 2026 Source / Citation | Target Bottleneck | 10x Axis (Quality vs Cost) | Est. Upside (Grounded) | CPU / Edge Fit | Primary Adversarial Risk |
|---|---|---|---|---|---|---|---|
| **M1** | **History-to-LoRA Hypernetwork (`Taste2LoRA`)** | `Doc-to-LoRA` ([2602.15902](https://arxiv.org/abs/2602.15902)), `SHINE` ([2602.06358](https://arxiv.org/abs/2602.06358)), On-Device LoRA ([2609.24979](https://arxiv.org/abs/2609.24979)) | **B1** (Stage-2 Oracle), **B3** (Skips) | **Quality (10x user expressivity)** | `+0.03..+0.08` NDCG@20; `+0.08..+0.15` Veto AUC | Excellent (`<8 ms` CPU/user) | Distractor interference on eclectic `Q4` ([2611.30825](https://arxiv.org/abs/2611.30825)); meta-train data hunger |
| **M2** | **`TastePFN` In-Context Bayesian Ranker** | `PFN-LTR` (ICTIR 2026), `TabPFN-3` ([2605.13986](https://arxiv.org/abs/2605.13986)), `TabPFN-MT` | **B1** (Stage-2), **B4** (Light Users), **B3** | **Quality (Exact non-linear Bayes)** | `+0.03..+0.07` NDCG@20; closes light-user cliff | Good (`20-50 ms` CPU batch) | `O((L+M)^2)` scaling; warm-catalog memorization hurting `R6` |
| **M3** | **Acoustic-Engram Conditional Memory** | `DeepSeek Engram` ([2601.07372](https://arxiv.org/abs/2601.07372)) | **B5** (Encoder FLOPs), **B4** (`electronic`) | **Compute (5x-15x less FLOPs)** | `base` quality at `nano` speed (`>1000x` RTF) | Desktop/Laptop great (RAM mmap); too big for tiny phone APK | Continuous-audio hash jitter under codec/pitch shifts |
| **M4** | **Flow-Matching Cold-Start Transport (`DiffCold`+`SourceFlow`)** | `DiffCold` ([2606.12245](https://arxiv.org/abs/2606.12245)), `SourceFlow` ([2611.04576](https://arxiv.org/abs/2611.04576)) | **B2** (Acoustic Disconnect), **B4** (`R6`) | **Quality (Multi-modal bridge)** | Worst-100 AUC `0.606 -> 0.72+`; `R6` `0.26 -> 0.34+` | Excellent (`2-4` ODE steps `<0.5 ms`) | Hallucinating mainstream attractors on obscure `Q1` tracks |
| **M5** | **`TurboQuant` + `LEMUR` + `RaBitQ-SSD`** | `TurboQuant` ([2504.19874](https://arxiv.org/abs/2504.19874)), `LEMUR` ([2601.21853](https://arxiv.org/abs/2601.21853)), `RaBitQ-SSD` ([2610.02652](https://arxiv.org/abs/2610.02652)) | **B5** (10M Scale), **B1/B4** (Multi-stream Stage-1) | **Memory & Latency (10x-50x)** | `25x-50x` smaller index; `<2 ms` 10M MaxSim | Superb (needs tiny AVX2/512 kernel) | `LEMUR` recall drop on OOD vibe/stem queries |
| **M6** | **Full-Song `3 Hz` Dynamic Encoder + `BITCOS` `1.485-bit`** | `Low-Hz` ([2606.16969](https://arxiv.org/abs/2606.16969)), `FlexiCodec` ([2510.00981](https://arxiv.org/abs/2510.00981)), `BITCOS` ([2609.16338](https://arxiv.org/abs/2609.16338)) | **B5** (3x15s Blindness, Model Size), **B3**, **B4** | **Memory (5.5x-20x) + Full-Song Context** | `base` `120 MB -> 21 MB`; full 4-min song arc | Superb on CPU/phone (custom BITCOS kernel) | 30s preview vs 240s full-file domain leakage! |
| **L1** | **Kimi `Block AttnRes`** | `AttnRes` ([2603.15031](https://arxiv.org/abs/2603.15031)) | Encoder multi-head fidelity | Quality (zero-cost depth routing) | Higher 5-head parity in `nano`/`base` | Drop-in ONNX opset 18 | Minor train VRAM; INT8 softmax parity check |
| **L2** | **`Mamba-3` Complex MIMO Hybrid** | `Mamba-3` ([2603.15569](https://arxiv.org/abs/2603.15569)) | **B4** (`electronic` groove/tempo) | Quality + `O(T)` long context | `+0.015..+0.03` on `electronic` | Needs real-2x2 lowering for ONNX | CPU scan efficiency vs ConvModule |
| **L3** | **Skew/Symmetric Disentangled Attention** | `Routing & Filtering` ([2605.18826](https://arxiv.org/abs/2605.18826)) | Encoder speed + Stage-2 pairwise dominance | Compute (`15-30%` faster attn) | Cleaner ranking vs diversity separation | Drop-in ONNX | Restricting `Q=K` hurts asymmetric cross-attn |
| **L4** | **MIRAS-`Yaad` Surprise-Driven User Memory** | `Titans` / `MIRAS` / `Nested Learning` (Google 2026) | **B3** (Skips/Drift), Online Bandit | Quality (Continual taste memory) | Better chrono/live session adaptation | `<1 ms` per scrobble on CPU | Static `bench_p6` lacks fine timestamps to measure full gain |
| **L5** | **`Range-GRPO` + `LPO` + `GPRL` Alignment** | `LPO` ([2605.06139](https://arxiv.org/abs/2605.06139)), `Range-GRPO` ([2610.00392](https://arxiv.org/abs/2610.00392)) | **B1** (Stage-2), **B3**, `IPS`/`Long-Tail` | Quality (Noise-robust RL/LTR) | `+0.01..+0.02` NDCG + better `IPS`/bandit | Zero inference overhead | Interval width tuning sensitivity |
| **L6** | **Platonic JEPA Rotation + `Spherical Steering`** | `Platonic JEPA` ([2610.39302](https://arxiv.org/abs/2610.39302)), `Spherical Steering` ([2602.08169](https://arxiv.org/abs/2602.08169)) | Stage-1 distillation + `--vibe`/Skip Steering | Quality (Zero-train geometry fix) | Cleaner teacher fusion + instant veto/vibe lift | Zero overhead (closed-form rotation) | Non-shared teacher subspaces need unrotated slices |
| **L7** | **`CRAM` Energy-Based Crate Solver** | `CRAM` ([2611.17309](https://arxiv.org/abs/2611.17309)) | `cap=2` penalty (`0.1837 -> 0.1614`) | Compute (`1000x` vs looped) + Quality | Recovers `0.005..0.015` under `cap=2` + better `KL@20` | `<1 ms` CPU matrix solver | Cannot improve underlying Stage-2 relevance |
| **A1** | **`AudioFM` Hybrid Teacher / SSL Loss** | `AudioFM` ([2610.34183](https://arxiv.org/abs/2610.34183)) | **B4** (Pure Audio / Obscure) | Quality (Global + Fine SSL) | Stronger acoustic foundation | Zero serving cost (Stage-1 only) | Checkpoints/license TBD (loss itself is open) |
| **A2** | **`Music-JEPA` Predictive World-Model Head** | `Music-JEPA` ([2607.22000](https://arxiv.org/abs/2607.22000)) | **B3** (Skips), **B4** (`electronic`) | Quality (Predictability/surprise signal) | New `jepa_surprise` axis for skip/electronic | Zero backbone cost (4-scalar head) | EMA tuning; collapse checks |
| **A3** | **Generative DiT Teacher + `iREPA` Affinity** | `iREPA` ([2512.10794](https://arxiv.org/abs/2512.10794)), `DiffRhythm 2` ([2510.22950](https://arxiv.org/abs/2510.22950)) | **B4** (`electronic`), **B3** (Mix/Arrangement) | Quality (Gen-to-Disc transfer) | Production/arrangement fidelity | Zero serving cost (Stage-1 only) | Heavy offline teacher extraction; loudness bias |
| **A4** | **Off-Manifold Synth-Inversion Latents** | `Synth Inversion Flow` ([2609.20677](https://arxiv.org/abs/2609.20677)) | **B4** (`electronic` #1 worst genre!) | Quality (Sound-design physics) | `+0.02..+0.05` on `electronic` Pure Audio | Tiny `32-d` auxiliary head | Niche to synth/electronic genres |
| **A5** | **`OmniCodec` Disentanglement + `AllMusicCaps`** | `OmniCodec` ([2603.20638](https://arxiv.org/abs/2603.20638)), `AllMusicCaps` ([2608.25244](https://arxiv.org/abs/2608.25244)) | **B2** (Vibe Bridge), Stem vs CF purity | Quality (Clean factorization) | Protects acoustic heads during CF fine-tuning | Zero inference cost | Western/English caption bias |
| **A6** | **`MusicTwins` Offline Skip-Rationale Distillation** | `MusicTwins` ([2610.32495](https://arxiv.org/abs/2610.32495)) | **B3** (Within-artist skips `0.5821`) | Quality (Critic-level skip reasons) | `+0.05..+0.12` on `veto/within-liked-artists` | Tiny `16-d` serving head | LALM hallucination on fine timing/BPM |
| **R1** | **`Rabtriever` JEPA On-Policy Distillation** | `Rabtriever` ([2604.23336](https://arxiv.org/abs/2604.23336)) | **B1/B4** (Stage-1 `R@200` `0.4009`) | Quality (Distills heavy reranker -> Stage-1) | `R@200` `0.40 -> 0.48+`, zero serving cost | Zero inference overhead | Overfitting warm CF negatives -> watch `R6` |
| **R2** | **`FusID` + `DIGER` + `AST` Semantic IDs** | `FusID` ([2601.08764](https://arxiv.org/abs/2601.08764)), `DIGER` ([2601.19711](https://arxiv.org/abs/2601.19711)), `AST` ([2611.11549](https://arxiv.org/abs/2611.11549)) | **B4** (`Q1` Obscure, Light Users) | **Memory (4 B/track) + Quality** | Underground recall + generative trie retrieval | `<1 ms` CPU trie search | Cold-start SID fragility ([2603.29845](https://arxiv.org/abs/2603.29845)); use `CCE` |
| **R3** | **`Learned Hybrid Fusion (LHF)` Router** | `Cold-Start Retrieval Bottlenecks` ([2606.29947](https://arxiv.org/abs/2606.29947)) | **B2**, **B4** (Heterogeneous users) | Quality (Oracle coverage lift) | `R@500` `0.57 -> 0.65+` | `<0.1 ms` 1K-param router | Val-set overfitting if too many knobs |
| **R4** | **`Mini-WHALE` (Wukong + HSTU) + `OneReason`** | `WHALE` (RecSys 2026), `OneReason` ([2606.06260](https://arxiv.org/abs/2606.06260)) | **B1** (Stage-2), **B4** (`R6` fix) | Quality (Candidate-to-history fusion) | `+0.015..+0.035` NDCG@20; fixes `R6` | `<10 ms` CPU (50K params) | Needs 15k-40k train users + dropout |
| **R5** | **Pitch-Equivariance & Multi-Layer Probes** | 2026 Music FM Layer Analysis | Phase 7 Training Safety | Compute (Prevents bad GPU runs) | Fast fail-fast gate on Stage 1 | 30s local CPU check | Diagnostic only |

---

## 6. Cross-Domain Synergy Blueprint: How These Compose Into a Cohesive Next-Gen Stack

Rather than bolting 20 disconnected tricks onto `eigenrhythm`, notice how the highest-upside 2026 discoveries snap together into **three clean, orthogonal architectural waves** (each independently falsifiable on `bench_p6`'s 1,000-user zero-leakage ruler):

```mermaid
flowchart TD
  subgraph Wave0["Wave 0: Local CPU-Only Experiments on Existing bench_p6 Cache (Zero GPU)"]
    W0A["M1 Taste2LoRA Hypernetwork OR M2 TastePFN (attacks 0.50+ Stage-2 Oracle Gap)"]
    W0B["L5 Range-GRPO Interval Loss + L7 CRAM Energy Crate Solver + L6 Spherical Skip Steering"]
    W0C["M4 DiffCold / SourceFlow 4-Step Bridge MLP (attacks worst-100 acoustic disconnect)"]
    W0D["M5 TurboQuant 3-bit + LEMUR Multi-Stream Index (25x smaller, Stage-1 MaxSim)"]
  end

  subgraph Wave1["Wave 1: Phase 7 encoder_v1.2 Pre-Launch Upgrades (Single GPU Run)"]
    W1A["L1 Block AttnRes + L6 Platonic Orthogonal Teacher Alignment + A3 iREPA Pairwise Affinity"]
    W1B["A2 Music-JEPA Next-Window Predictor + Surprise Head + A5 OmniCodec Disentanglement"]
    W1C["R1 Rabtriever JEPA On-Policy Hard-Negative Mining during Stage-2 CF Alignment"]
    W1D["R2 AST/DIGER 4-Byte Hierarchical Semantic ID Head + R5 Pitch-Equivariance Gate"]
  end

  subgraph Wave2["Wave 2: Phase 8+ Order-of-Magnitude Paradigm Shifts"]
    W2A["M3 Acoustic-Engram O(1) Spectral Memory Table (5M-10M compute -> base quality)"]
    W2B["M6 Full-Song Dynamic 3 Hz Encoder + BITCOS 1.485-bit Ternary CPU Weights (21 MB base)"]
    W2C["A3/A4/A6 Offline Generative DiT + Synth-Inversion + MusicTwins Skip-Rationale Teachers"]
  end

  Wave0 --> Wave1 --> Wave2
```

### Highest-Leverage Immediate Experiments to Hand to the Adversarial Auditor

1. **Test M1 (`Taste2LoRA`) vs M2 (`TastePFN`) vs R4 (`Mini-WHALE`) on the existing `bench_p6` 40k train / 1k zero-leakage test split (100% CPU/local, zero encoder retraining!):** Stage-2 has `+0.496` to `+0.549` of uncaptured Top-500 Oracle headroom (`0.1614 / 0.6573` cap=2; `0.1837 / 0.7328` Peak). Every +10% capture of that oracle is `+0.05` Cold NDCG@20 - larger than the entire `p6e -> p6g` progression combined!
2. **Test M4 (`DiffCold` multi-hypothesis flow projector) on `bench_p6` Worst-100 & Strict `R6` (local CPU/small GPU, zero audio re-extraction!):** Directly tests whether replacing deterministic `audio -> cf_emb` regression with a `M=4` conditional flow bridge cracks the `train_test_audio_cos = 0.0109` barrier!
3. **Test L5 (`Range-GRPO` interval loss) + L6 (`Spherical Steering` for skips) + L7 (`CRAM` energy crate solver) on `bench_p6` + `data/library.db` OOF:** Ultra-low complexity, zero inference cost, directly attacks `veto/skip-vs-play` (`0.5935`), `cap=2` NDCG loss (`-0.022`), and `IPS Cold` / `Long-Tail`.
4. **Before launching `#530` Phase 7 GPU distillation, audit the 4 zero-serving-cost Stage-1/Stage-2 training upgrades:** `L1 Block AttnRes`, `A3 iREPA pairwise token-affinity loss`, `A2 Music-JEPA transition predictor`, and `R1 Rabtriever on-policy hard-negative distillation`.
5. **Benchmark M5 (`TurboQuant` 3-bit + `LEMUR`) locally on `100k` synthetic vectors:** Proves whether `eigenrhythm` can shrink its `818 MiB` 100k index down to `<250 MiB` while bringing full 5-stream MaxSim into sub-millisecond Stage-1 retrieval.
