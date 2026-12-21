# Adversarial Red-Team Audit of `DEEP_ARCH_RESEARCH_2026.md`

**Target audited:** [`docs/DEEP_ARCH_RESEARCH_2026.md`](file:///home/q/Development/Projects/music-discovery/docs/DEEP_ARCH_RESEARCH_2026.md)  
**Grounded against:** [`docs/ENCODER_V1.md`](file:///home/q/Development/Projects/music-discovery/docs/ENCODER_V1.md), [`docs/BENCHMARK_P6C.md`](file:///home/q/Development/Projects/music-discovery/docs/BENCHMARK_P6C.md), [`docs/SIGNAL_AUDIT_P6D.md`](file:///home/q/Development/Projects/music-discovery/docs/SIGNAL_AUDIT_P6D.md), and live Phase 6e reality (`45k` external ListenBrainz users + `CLAP-music` + `MERT-330M` + leave-one-out artist audio coherence hitting **`0.0747` Cold NDCG@20 / `0.8419` Cold AUC / `0.3583` strict 0-play Regime 6** before adding extra teachers).  
**Audit date:** December 12, 2026.

---

## 0. The Core Premise Failure (Why Most of `DEEP_ARCH_RESEARCH_2026.md` Is Already Obsolete)

`DEEP_ARCH_RESEARCH_2026.md` diagnoses a "High-AUC (`0.8041`) / Low-NDCG@20 (`0.0489`) Paradox" against `tidal_v2_api` (`0.0920`) and prescribes a bloated Rube Goldberg stack of ~35 frontier 2026 papers (looped audio transformers, contrastive latent decoding, multi-head delta residuals, hyperbolic cones, synthetic clickstream simulators, Bures-Wasserstein Gaussians, score-matching denoisers, 4-bit Hadamard sign rotations, and schedule-free spectral optimizers).

**Phase 6e already refuted that diagnosis empirically:**
- Simply scaling external collaborative data from **200 users -> 45,000 ListenBrainz users**, adding **two actually-available music teachers (`CLAP-music` + `MERT-330M`)**, and adding **leave-one-out artist audio coherence** jumped `eigenrhythm` from `0.0489 -> 0.0747` Cold NDCG@20 (**+52.8%**), `0.8041 -> 0.8419` Cold ROC-AUC (**+7.92 pp over `tidal_v2_api`**), and `0.2756 -> 0.3583` strict 0-play Regime 6.
- We ALREADY crush `ytm_radio_api` (`0.0601`, +24.3%) and `deezer_radio_api` (`0.0476`, +56.9%) on Cold NDCG@20 and closed **60% of the gap to `tidal_v2_api`** with **zero exotic architectures**.
- The remaining gap to `tidal_v2_api` (`0.0747 -> 0.0920+`) is driven by **training-data scale, clean multi-teacher diversity, artist/neighborhood calibration, and cross-user ranking trained on 45k real users**, NOT by turning an already-fast `132x`-realtime ONNX Conformer into an unverified LLM-inspired science project.

Additionally, primary-source verification uncovered **four outright disqualifying blunders** in `DEEP_ARCH_RESEARCH_2026.md`:
1. **`HyBIRD` (`arXiv:2606.28336`) acronym hallucination:** The monograph cites `59.034 mAP on MIR` as if `MIR` meant *Music Information Retrieval*. Paper `2606.28336` is *"HyBIRD: Hyperbolic Bridge Retrieval and Diagnosis for **Methodology Inspiration Retrieval**"* (scientific paper retrieval). It has zero connection to music.
2. **`Yambda-5B` (`arXiv:2505.22238`) physical impossibility:** Proposed for `encoder_v1` Stage 2 `SigLIP` audio training and `MusicPFN` fine-tuning, yet `yandex/yambda` contains **NO raw audio and only anonymized item IDs + Yandex's proprietary CLMR CNN embeddings**. It cannot be fed to a raw-audio encoder or aligned to `MuQ-MuLan`/`CLAP`/`MERT`.
3. **`RelFx` (`arXiv:2608.10573`) structural impossibility + missing weights:** No public pretrained checkpoint exists (demo page `relative-fx.github.io` only), and `RelFx` is a **pairwise dual-branch Siamese encoder** that takes *two related tracks* `(x_A, x_B)` to encode the FX *difference* between them, not a standalone single-track feature extractor.
4. **Two mathematical/category blunders:** `Bures-Wasserstein` Gaussian scoring equates a user's *across-track* genre variance with a track's *within-track* 15s variance (strictly backwards for multi-genre listeners), and `ActFound` uniform pairwise-difference Ridge is algebraically identical to ordinary Ridge with an intercept (mean-centering `y` per user).

---

## 1. Executive Kill / Keep / Replace Table (100% Coverage)

Every single technique proposed in `DEEP_ARCH_RESEARCH_2026.md` receives a hard binary disposition. Zero "maybe worth a look" cop-outs.

| # | Technique from `DEEP_ARCH_RESEARCH_2026.md` | Category | Verdict | Ruthless Reason / Exact Replacement |
|---|---|---|---|---|
| 1 | **`LAST` Query-Only Looping (`2610.01926`) in `encoder_v1`** | Encoder Arch | **KILL** | Beat a weak scratch 12L AST (`0.3379 -> 0.3450` vs `0.47-0.50` AudioSet SOTA); monograph silently mutated it into a 36-query Perceiver decoder over a shallower 8L prelude, starving frame-level stem separation for no gain on continuous teacher regression. Keep clean 12L unshared RoPE Conformer. |
| 2 | **`LAST` Looping in `Head C`** | Scoring | **KILL** | Unnecessary complexity; Phase 6c `Head C` failed because it trained on 200 users, not because it lacked latent loops. |
| 3 | **`LoopCD-Hidden` (`2610.02185`)** | Encoder / Scoring | **KILL** | Validated only on discrete autoregressive next-token LLMs. Under supervised teacher regression (`h_1, h_R -> t`), `h_R + w(h_R - h_1)` amplifies estimation variance `w^2 E[||e_1||^2]` rather than subtracting real catalog hubs. Deterministic CSLS/centering removes real hubs directly. |
| 4 | **`Ouro` Variational Exit / `Huginn` Halting / `LARM` FiLM (`2510.25741`, `2502.05171`, `2606.04678`)** | Encoder Arch | **KILL** | Dead once looping is killed; dynamic per-chunk halting also destroys static ONNX CPU batching. |
| 5 | **`MoR` (`2507.10524`) & `MELT` (`2605.07721`)** | Encoder Arch | **KILL** | Dynamic scatter/gather kills ONNX SIMD; autoregressive KV-cache compression is irrelevant to fixed 240-token encoders. |
| 6 | **`Delta Block` (`2605.18855`) + `MHAR` (`2607.27230`)** | Encoder Arch | **REPLACE -> Per-Head Learned Layer-Weighting (`WavLM`/`MERT` style)** | Routing collapse only broke `AttnRes` at `L=28..36` causal LMs; `MHAR` requires custom Triton kernels absent on ONNX CPU. A learned scalar softmax weight per head over all `L` Conformer layer outputs gives timbre-vs-semantic depth specialization at ~0% FLOPs and zero ONNX ops bloat. |
| 7 | **`mHC` (`2512.24880`)** | Encoder Arch | **KILL** | 4x residual memory bandwidth without custom TileLang kernels; hostile to CPU ONNX serving. |
| 8 | **`Gated Attention` (`2505.06708`)** | Encoder Arch | **KILL** | Solves causal token-0 attention sinks in LLMs; bidirectional Conformers do not suffer causal token-0 sinks, and existing ONNX dynamic INT8 already hits `0.999664` cosine parity. Adds ~6% params/latency for unproven distillation gain. |
| 9 | **`QK-Norm`** | Encoder Arch | **KEEP (CORE PHASE 7)** | 2 lines of code, negligible params/FLOPs, proven BF16 attention-logit stability on A100 training. |
| 10 | **4 Register Tokens** | Encoder Arch | **KILL** | Breaks the clean `6 x 40 = 240` temporal grid and pollutes local `Conv15` + `RoPE` adjacency unless specially masked; high bug risk for zero proven audio distillation benefit. |
| 11 | **Fused Single `n_fft=2048` STFT Frontend** | Encoder Arch | **KEEP (CORE PHASE 7)** | Real measured systems bottleneck in `ENCODER_V1.md` (~70 ms fixed STFT overhead per 15s chunk). Cutting duplicate STFT passes yields a genuine free CPU speedup with zero modeling risk. |
| 12 | **MRL-Nested `cf_emb` (`[64, 128, 256]`)** | Encoder Arch | **KEEP (CORE PHASE 7)** | 5 lines of loss code in Stage 2, zero serving cost, cuts 1M-track coarse RAM footprint 4x (`64 MB` INT8) when needed. |
| 13 | **`Zipformer` U-Net Pyramid (for `nano`)** | Encoder Arch | **KILL** | `nano` already runs at `147x` realtime (`306 ms`/3x15s) and `21.26 MB` INT8. Maintaining two divergent backbone codebases (`base` Conformer vs `nano` Zipformer) doubles export/parity bugs for negligible gain. |
| 14 | **`AudioRWKV` (`2509.02167`) / `Gated DeltaNet-2` / `Mamba-3` Song Aggregator** | Encoder / Seq | **REPLACE -> 2-Layer Standard Self-Attention or Attentive Stats Pooling** | Monograph misdated `AudioRWKV` ("Jun 2026", actually `2509.02167`, trained only on 10s AudioSet at mediocre `0.409` mAP). Using a linear-time SSM to avoid quadratic attention over **12 to 20** 15s chunks (`20^2 = 400`!) is absurd; standard attention over 20 tokens takes `<0.2 ms` on CPU. |
| 15 | **`PHI-S` (`2410.01680`)** | Training | **REPLACE -> Offline Shrunk Fractional PCA Pre-Whitening (`drop_pc1=True` on OMAR)** | Catch-22: eigenvalue-inverting Hadamard whitening (`HCA`) blows up tail noise on low-rank teachers (`MuQ-MuLan`), while eigenvalue-preserving `PHI-S` smears `OMAR-RQ`'s 84.5% loudness PC1 uniformly across every channel. Phase 6d's offline `drop_pc1` + shrunk pre-whitening + calibrated `AMRadioMultiTeacherLoss` already solves this cleanly. |
| 16 | **`LeJEPA / SIGReg` (`2511.08544`)** | Training | **KILL** | Solves SSL collapse (irrelevant when distilling fixed frozen teachers), conflicts directly with `mulan_emb` text-space alignment, and breaks statistical power at Colab A100 batch sizes `B=32..64` (paper relies on `B >= 256..1024`). If Stage 2 `cf_emb` ever shows cone collapse, add a 2-line KoLeo/uniformity term on `cf_emb` only. |
| 17 | **`SF-NorMuon` (`2605.23061`) + `Polar Express` (`2505.16932`)** | Training | **REPLACE -> `AdamW` + `WSD` (Warmup-Stable-Decay) + EMA** | Validated on 1x-8x Chinchilla LM pretraining, not smooth 100k-track distillation. Dual-optimizer partitioning, rectangular LR scaling, and fast-iterate-Z weight decay are silent failure traps. `AdamW + WSD + EMA` gives identical Colab anytime checkpoints with zero risk. |
| 18 | **`SignRot` (`2611.16502`) & `nGPT` / `NVFP4` (`2410.01131`, `2605.06067`)** | Quantization | **KILL** | `ENCODER_V1.md` already achieves `0.9997` cosine parity with stock ONNX dynamic INT8 (faster than FP32 on VNNI). `SignRot` targets 70B LLM W4A4 outliers; online Hadamard ops would slow down CPU ONNX to chase `0.0003` cosine. `nGPT` adds 30-40% CPU norm overhead. |
| 19 | **`CLAP2-L` (`2611.11592`, `laion/clap2-large-audioxl-s1B`)** | Teachers | **KEEP (CHEAP CPU/COLAB PROBE)** | Weights actually exist on HF (`open_clip_torch>=4.2.1`). Because it is general-audio (not music-only), run a 15-min probe on `bench_p6` 10k clips on top of Phase 6e (`CLAP-music` + `MERT-330M` + `MuQ-MuLan`). Promote to Stage 1 teacher ONLY if lift `>= +0.0020` Cold NDCG@20. |
| 20 | **`M2D-CLAP` (`2503.22104`) & `CLaMP 3` (`2502.10362`)** | Teachers | **KILL** | `M2D-CLAP` is 16 kHz (8 kHz Nyquist ceiling kills hi-hats/air/electronic production); `CLaMP 3` targets symbolic MIDI/sheet-music alignment. Superseded by `CLAP-music`, `MERT-330M`, `MuQ-MuLan`, and `CLAP2-L`. |
| 21 | **`Meta Audiobox Aesthetics` (`2502.05139`)** | Teachers | **KEEP (CHEAP CPU/COLAB PROBE)** | Open weights exist (`facebook/audiobox-aesthetics`), but high risk of mainstream studio-polish / genre bias and tiny 4-scalar signal over 2,300+ dims of `MuLan+CLAP+MERT+OMAR`. Probe on `fast_pack.npz` on top of Phase 6e; KILL unless residual lift `>= +0.0015` on `IPS Cold` and `Sticky` NDCG@20 with `|r(score, log_pop)| < 0.25`. |
| 22 | **`RelFx` (`2608.10573`)** | Teachers | **KILL** | No public pretrained weights, and architecturally a pairwise two-track relative-FX difference model that cannot embed single catalog tracks. |
| 23 | **`LIVI` Zero-ASR Lyrics (`2601.11262`)** | Teachers | **KILL** | Trained for verbatim *cover-song version identification* (same song), not unseen-artist mood similarity. Useless/noisy on 30-50% of underground catalogs (instrumental, ambient, electronic, harsh-vocal metal, non-English) while adding a massive offline Whisper+text distillation pipeline. |
| 24 | **`Yambda-5B` (`2505.22238`)** | Data | **KILL** | Zero raw audio and anonymized IDs with proprietary Yandex CLMR vectors; physically unusable for `encoder_v1` Stage 2 or aligned `Head C`. Replace with scaling our real ListenBrainz scrobble harvest (already 45k users -> scale to 100k-200k). |
| 25 | **`e-means` (`2611.09501`) Cluster-Balanced Data Curation & Hard-Neg Mining** | Data / Curation | **KEEP (CORE PHASE 7)** | The real ROI is **DINO-style cluster-balanced sampling + deduplication + cluster-local hard negatives** on skewed `FMA` + `Jamendo`. Using `faiss.contrib.e_means` (`faiss 1.16` on PyPI) as a drop-in over standard FAISS k-means is fine, though speed is irrelevant at `160k` tracks (~10s either way). |
| 26 | **`e-means` Oja Principal-Axis Donor Splitting in `Head B`** | Scoring | **REPLACE -> `k-means++` + 3-Line Empty-Cluster Re-Seed** | Streaming EMA + Oja eigenvector tracking over `N=50..150` user tracks and `K=4..8` prototypes is absurd over-engineering. Exact `k-means++` runs in `0.1 ms`. |
| 27 | **`e-means-balanced` IVF Index** | Serving / ANN | **KILL (for 10k-50k) / DEFER (to >= 100k public index)** | Flat brute-force search over `10k-50k` INT8/FP32 vectors already takes `<2 ms` on CPU. Only pull `e-means-balanced` IVF off the shelf once the public index crosses `>= 100k` tracks. |
| 28 | **`EB-Ridge` (Global Anisotropic Empirical Bayes Ridge)** | Scoring | **KEEP (CHEAP CPU TEST)** | Under-determined if fit on 206 `fast_pack` users, BUT well-conditioned if fit on Phase 6e's **45,000 external LB users** (strictly stripping held-out fold artists). 15 lines of NumPy, 2s CPU test on top of Phase 6e; kill if `< +0.0020` Cold NDCG@20. |
| 29 | **`MoG-EB` (Mixture-of-Gaussians EB-Ridge)** | Scoring | **KILL** | Estimating `C=8..16` full `384x384` covariance matrices + per-cluster marginal-likelihood inversions per user is fragile, slow, and redundant with `Head B` multi-prototype modeling. |
| 30 | **Fractional PCA Whitening Sweep ($\alpha \in [0.20..0.50]$ per `2605.26575`)** | Scoring | **KEEP (CHEAP CPU TEST)** | 3 lines of NumPy, 10s test against existing two-scale shrunk whitening (`mu_sharp`/`mu_smooth`) on Phase 6e embeddings. |
| 31 | **`DBSN` (`2508.02538`)** | Scoring | **KEEP (CHEAP CPU TEST)** | Built for cross-modal Text->Audio; high risk of column-sum outlier inflation on in-modal recommendation. Test in 30s vs CSLS on `fast_pack` (kill for Head A if it doesn't cleanly beat CSLS; keep for cross-modal `find --vibe`). |
| 32 | **Top-200 `k-Reciprocal` + `SuperGlobal` / `AnchorQE` + Audio PPR** | Reranking | **REPLACE -> Supervised Top-200 Reranker (45k LB users) + LOO Artist Coherence** | Re-ID single-identity fallacy: pulling Top-20 into one dense mutual-kNN clique crushes `ILD@20` / `unique_artists@20` and starves sparse underground artists (`|R(j,k)| < 3`). A tiny supervised GBDT/MLP reranker trained on 45k real LB users over multi-head + artist-coherence features improves Top-20 precision without destroying diversity. |
| 33 | **`RecPFN` / `MusicPFN` (`2608.19735`) & `TabICLv2` (`2602.11139`)** | Scoring | **REPLACE -> Lean Non-Looped `Head C` Trained on 45k Real LB Users** | `RecPFN` has NO public checkpoints and only beat weak zero-shot text-ID baselines; building a fake synthetic music simulator when we ALREADY have 45,000 real ListenBrainz users is backwards. `TabICLv2` cannot score `10k x 384` dense matrices on CPU. |
| 34 | **`MUVERA` (`2405.19504`)** | Serving / ANN | **KILL** | Solves 100M+ document ANN at the cost of `10,240-d` FDE bloat and PQ approximation error. At `10k-1M` tracks, coarse `cf_emb + mulan_emb` retrieval -> exact `Signed MaxSim` over Top-500/1000 runs in `<2 ms` with zero approximation error. |
| 35 | **`Mixture-of-Logits (MoL)` (`2407.15462`)** | Scoring | **REPLACE -> 5-Weight Per-User View Gating (LOO Stacking or `Head C` Gate)** | Context-dependent view weighting IS valid (electronic vs hip-hop need different views), but full `MoL` pruning trees are massive overkill for 5 views. |
| 36 | **`HyBIRD` (`2606.28336`) & `HypRAG`** | Geometry | **KILL** | Citation blunder (`MIR` = *Methodology Inspiration Retrieval*, NOT music!), and music genres form a cross-cutting mesh (jazz-rap, blackgaze), not a hyperbolic tree. |
| 37 | **`Propensity-Weighted RDLAE` + `FEASE` (`2512.20896`, `2305.12922`, `2504.02288`)** | Scoring / CF | **KEEP (CHEAP CPU TEST, LOW-RANK WOODBURY)** | Genuine closed-form upgrade to `hybrid_audio_easer` and 45k LB external CF fusion, directly targeting `IPS Cold`, `long_tail`, and `Regime 6`. Must use Woodbury / truncated-SVD form for catalogs `M > 15k` to avoid `O(M^3)` blowup. |
| 38 | **Wildcard 1: `ActFound` Pairwise Margin Ridge** | Scoring | **REPLACE -> Within-User Rank-Normalized Play Targets + Graded `(sticky >= 3 > 1-play > hard-neg)` Margin Weighting** | Uniform pairwise difference Ridge is mathematically identical to ordinary Ridge with an intercept. Strip the drug-discovery cosplay and keep only the real 5-line test: explicit within-user grading between `plays >= 3` and `plays == 1`. |
| 39 | **Wildcard 2: `Bures-Wasserstein` Gaussian Densities (ICML 2026)** | Scoring | **KILL** | Category error: equates user across-track genre breadth (`sigma_u`) with single-song 15s internal variance (`sigma_i`), actively penalizing focused tracks for eclectic listeners, while estimating 384-d variance from 6 correlated frames (5 dof). |
| 40 | **Wildcard 4a: Neural Score-Matching Energy Field** | Scoring | **KILL** | Slow multi-probe inference and high training complexity, strictly dominated by direct discriminative cross-user ranking on 45k real LB users. |
| 41 | **Wildcard 4b: Closed-Form Non-Parametric `KDE-Ratio`** | Scoring | **KEEP (CHEAP CPU TEST)** | 4 lines of NumPy (`LogSumExp` over user history minus `LogSumExp` over catalog = exact Bayesian log-density ratio unifying smooth MaxSim and smooth hubness debiasing). 5-second test on `fast_pack.npz`; kill if it doesn't beat Head A/B on `IPS Cold NDCG@20`. |
| 42 | **Wildcard 5: Multi-View VIB / `HSIC` Orthogonalization** | Training | **KILL** | `O(B^2)` kernel penalty with fragile bandwidth tuning that destroys legitimate musical correlations (e.g., jazz harmony with acoustic studio mixing). Standard Ridge / rerankers handle correlated multi-view features natively without distorting the encoder. |

**Scorecard:** Out of 42 distinct proposals/sub-proposals in `DEEP_ARCH_RESEARCH_2026.md`:
- **23 HARD KILLS**
- **7 REPLACEMENTS** (simpler, stronger, non-bloated engineering equivalents)
- **7 CHEAP CPU/PROBE TESTS** (strict kill gates on top of Phase 6e `0.0747`)
- **5 CORE PHASE 7 KEEPS** (`QK-Norm`, Fused Single STFT, MRL-nested `cf_emb`, Cluster-Balanced Data Curation, and `Propensity RDLAE/FEASE` if CPU test passes)

---

## 2. Citation, Baseline, & Checkpoint Reality Check

Primary verification across arXiv, GitHub, Hugging Face, and PyPI (`Dec 2026`):

| Paper & arXiv ID | Real Paper? | Public Weights Today? | Major Red Flags Found |
|---|---|---|---|
| **`HyBIRD`** (`2606.28336`) | Yes | N/A | **CRITICAL ACRONYM HALLUCINATION.** Title is *"HyBIRD: Hyperbolic Bridge Retrieval and Diagnosis for **Methodology Inspiration Retrieval**"*. The monograph misread `MIR` (`59.034 mAP`) as *Music Information Retrieval*. Zero music relevance. |
| **`Yambda-5B`** (`2505.22238`) | Yes | Dataset on HF (`yandex/yambda`) | **CRITICAL DATA MISREPRESENTATION.** Contains **NO raw audio** and only anonymized IDs + Yandex's proprietary CLMR CNN embeddings. Physically unusable for `encoder_v1` Stage 2 audio training or `MuLan/CLAP/MERT`-aligned `Head C`. |
| **`RelFx`** (`2608.10573`) | Yes (Tencent Music) | **NO** (`relative-fx.github.io` demos only) | **MISSING WEIGHTS + TASK MISMATCH.** Dual-branch Siamese encoder requiring *paired* `(track_A, track_B)` inputs to encode relative FX delta; cannot produce standalone catalog embeddings. |
| **`RecPFN`** (`2608.19735`) | Yes (SAP) | **NO** (`SAP-samples/tabular-ai-recpfn` code only; no HF weights) | **MISSING WEIGHTS + WEAK BASELINES.** Table 2 only beat zero-shot text-ID models (`RecFormer`, `UniSRec`, `VQ-Rec`, `EmbKNN`), never dense Ridge/EASE; paper itself notes simple `EmbKNN` was surprisingly close. Obsolete given our 45k real LB users. |
| **`LAST`** (`2610.01926`) | Yes | Code/paper | **WEAK BASELINE + ARCHITECTURE BAIT-AND-SWITCH.** Beat a scratch 12L AST (`0.3379 -> 0.3450` mAP) when real AudioSet SOTA is `0.47-0.50` mAP. Real `LAST` loops a single CLS token through shared blocks; monograph quietly turned it into a 36-query decoder on an 8L prelude. |
| **`LoopCD`** (`2610.02185`) | Yes (Apple) | Training-free method | **MODALITY OVER-EXTRAPOLATION.** Only proven on discrete autoregressive next-token LLM decoding (`Ouro`, `Huginn`, `Parcae`). Mathematically breaks when both `h_1` and `h_R` regress onto the same fixed continuous teacher target. |
| **`AudioRWKV`** (`2509.02167`) | Yes | Yes (GitHub `A-RWKV-T/S/B`) | **WRONG DATE + WEAK AUDIOSET + WRONG REGIME.** Monograph called it "Jun 2026" without arXiv ID (actual: Sep 2025, v2 Jun 2026). Pretrained on 10s AudioSet (`0.409` mAP, far below SOTA), NOT 5-min music. Linear SSM is absurd for `L=12..20` chunk sequences. |
| **`LIVI`** (`2601.11262`) | Yes (Deezer/EPFL) | Repo only (`deezer/LIVI-Lyrics-Informed-Version-Identification`); check README | **TASK MISMATCH.** Designed for *cover-song version identification* (matching identical verbatim lyrics of the same song), NOT semantic lyric taste across unseen artists; fails on 30-50% instrumental/harsh-vocal/non-English tracks. |
| **`CLAP2-L`** (`2611.11592`) | Yes (LAION) | **YES** (`laion/clap2-large-audioxl-s1B`, `open_clip_torch>=4.2.1`) | Actually downloadable and legitimately strong (`53.6%` MAEB-30, `81.9` HEAR-17), BUT trained on general audio (speech+SFX+music), not music-specialized. Must prove orthogonal lift over Phase 6e's `CLAP-music + MERT-330M + MuQ-MuLan` before inclusion. |
| **`Audiobox Aesthetics`** (`2502.05139`) | Yes (Meta) | **YES** (`facebook/audiobox-aesthetics`) | Actually downloadable; Meta loudness-normalized training audio, but independent audits confirm genre/studio-gloss/familiarity shortcut biases. Probe only; do not bake into `encoder_v1` blindly. |
| **`Delta AttnRes`** (`2605.18855`) & **`MHAR`** (`2607.27230`) | Yes | GitHub code | **MODALITY/DEPTH OVER-EXTRAPOLATION.** Both tested exclusively on causal LLM pretraining; routing collapse only degraded `AttnRes` at `L=28..36` (at `L=12`, plain `AttnRes` still beat PreNorm), and `MHAR` needs fused Triton kernels absent on ONNX CPU. |
| **`SignRot`** (`2611.16502`) | Yes | Paper/method | **NONEXISTENT PROBLEM.** Fixes 70B LLM W4A4 Hadamard bimodal outliers; our stock ONNX dynamic INT8 already hits `0.999664` cosine parity and runs faster than FP32 on VNNI. |
| **`SF-NorMuon`** (`2605.23061`) | Yes | Paper/code | **REGIME MISMATCH.** Tested on 1x-8x Chinchilla LM pretraining (`125M-772M`), not smooth 100k-track distillation; sensitive to fast-iterate-Z weight decay and Conformer param partitioning. |
| **`LeJEPA / SIGReg`** (`2511.08544`) | Yes (Meta) | GitHub code | **REGIME + BATCH-SIZE MISMATCH.** SSL anti-collapse objective requiring `B >= 256..1024`; clashes with fixed teacher regression & `mulan_emb` text alignment and has high variance at A100 `B=32..64`. |
| **`e-means`** (`2611.09501`) | Yes (Meta FAIR) | **YES** (`faiss-cpu>=1.16.0`, `faiss.contrib.e_means`) | Real and shipped, BUT `13x-102x` speedups are for `1M-10B` vectors (`k=16k..1M`). At `160k` tracks, standard FAISS k-means already takes ~10 seconds. |
| **`DBSN`** (`2508.02538`) & **Hubness** (`2605.26575`) | Yes | Code/method | Both real, but both study **cross-modal / cross-lingual** retrieval; `2605.26575` actually recommends **CSLS** (which `eigenrhythm` already uses!). |
| **MV Expressivity** (`2606.23475`) & **`MUVERA`** (`2405.19504`) | Yes (Google) | Real theorem / algorithm | Theorem justifies our existing `Head B`, NOT `MUVERA`'s `10,240-d` FDE index at `10k-1M` track scale. |

---

## 3. Detailed Adversarial Takedowns & Stronger Alternatives

### 3.1 Audio Encoder Architecture & Training (`encoder_v1`)

#### A. Why `LAST` (`2610.01926`) + `LoopCD-Hidden` (`2610.02185`) Must Be Killed
1. **The Scratch-AST Trap:** `LAST`'s headline (`0.3450` vs `0.3379` mAP on AudioSet-2M) compares against a 12-layer AST trained from scratch without SSL pretraining, sitting **13 to 15 mAP points below modern AudioSet SOTA (`0.47-0.50`)**. Weight tying acts as crude regularization on an under-regularized scratch classifier; it proves nothing about continuous multi-teacher distillation.
2. **Starving Frame-Level Stem Separation:** `encoder_v1`'s hardest job is single-pass **zero-HTDemucs 4-stem disentanglement** (`mix, drums, bass, other, vocals`) across `240` time frames at `16 Hz`. Cutting the full-frame Conformer from `12L -> 8L` to spend compute looping 36 pooled query tokens over *frozen* 8L frame K/Vs removes 33% of the depth where RoPE + `Conv15` actually separate overlapping transients, basslines, and vocal formants. Once frame representations conflate snare and guitar distortion at layer 8, looping a query vector 4x cannot un-mix them.
3. **`LoopCD-Hidden` Fails Mathematically on Regression Distillation:** `LoopCD` works in discrete autoregressive LLMs because pass 1 emits a generic syntax/prior distribution while pass `R` resolves multi-step reasoning, so contrasting logits pushes away from generic tokens. In `encoder_v1` Stage 1, pass 1 (weight `0.2`) and pass `R` (weight `0.8`) regress onto the **same fixed teacher target `t`**. Writing `h_1 = t + e_1` and `h_R = t + e_R` (`||e_R|| < ||e_1||`):
   $$h' = h_R + \omega(h_R - h_1) = t + (1+\omega)e_R - \omega e_1$$
   When `e_1` is optimization residual rather than a true catalog hub vector, extrapolation **increases expected squared error against `t`** by roughly `w^2 E[||e_1||^2]` and breaks alignment with `MuQ-MuLan`'s frozen text tower!
4. **Already Fast Enough on CPU:** Per [`ENCODER_V1.md`](file:///home/q/Development/Projects/music-discovery/docs/ENCODER_V1.md#L78-L90), stock 12L `base` INT8 ALREADY runs at **`340.21 ms` per 3x15s track (`132.3x` realtime)**, and `~70 ms/chunk` is fixed STFT frontend overhead.
   - **Stronger Alternative:** Keep the clean **12L unshared RoPE Conformer** and **fuse the duplicate `n_fft=1024` + `n_fft=2048` STFTs into a single STFT** in `StereoMultiResFrontend`. That recovers real CPU speed (`~35-45%` frontend reduction) with zero risk to stem separation or distillation fidelity.

#### B. Why `Delta-MHAR` (`2605.18855` + `2607.27230`) + `Gated Attention` + `Register Tokens` Should Be Replaced
- `Delta AttnRes` and `MHAR` were designed for `L=28..36` causal LLMs with fused GPU Triton kernels. In our `L=12` Macaron Conformer exported to CPU ONNX (`36` sublayers), maintaining block-delta caches and executing un-fused multi-head depth-softmax ops adds graph clutter and memory-bandwidth tax on CPU.
- **Stronger Alternative (Battle-Tested Across Every Audio SSL Model):** **Per-Head Learned Layer-Weighting (`WavLM`/`MERT` style).** Cache the `L=12` block outputs `{h_1, ..., h_12}` and give each serving head (`stream_compact`, `stem_active`, `mulan_emb`, `cf_emb`, `dynamics`) its own `nn.Parameter(torch.zeros(L))` softmax weights (`z_head = sum_l softmax(w_head)_l * h_l`). Early layers (`l=2..5`) naturally feed `stem_active` / drum transients / timbre while deep layers (`l=9..12`) feed `mulan_emb` / `cf_emb`, at **12 floats per head, zero backbone modification, and zero ONNX slowdown**.
- Keep **`QK-Norm`** (2 lines, free BF16 stability); **KILL `Gated Attention`** (bidirectional Conformers lack causal token-0 attention sinks) and **KILL `4 Register Tokens`** (corrupts `6 x 40 = 240` temporal grid and `Conv15` locality).

#### C. Why `PHI-S` + `LeJEPA/SIGReg` + `SF-NorMuon` + `SignRot` Are Contradictory or Redundant
1. **`PHI-S` Catch-22:** Traditional Hadamard Whitening (`HCA`) scales by `Lambda^{-1/2}` and explodes tail noise on low-rank teachers (`MuQ-MuLan` puts 99.4% variance in top-64 PCs), contradicting `2605.26575`. Eigenvalue-preserving `PHI-S` (`2410.01680`) avoids eigenvalue inversion, which means it **fails to remove `OMAR-RQ`'s 84.5% loudness PC1**, instead smearing loudness across all 1024 channels via Hadamard rotation!
   - **Stronger Alternative:** Already implemented in [`SIGNAL_AUDIT_P6D.md`](file:///home/q/Development/Projects/music-discovery/docs/SIGNAL_AUDIT_P6D.md#L64-L73) Fix #6 & #15: **offline `drop_pc1=True` on `OMAR-RQ` + shrunk fractional PCA whitening (`alpha ~ 0.30`) on semantic teachers + calibrated `AMRadioMultiTeacherLoss`**.
2. **`LeJEPA/SIGReg` Breaks Distillation & Small Batches:** `SIGReg` prevents SSL collapse when no fixed teacher exists. Here, teachers are fixed and frozen. Worse, forcing `mulan_emb` toward `N(0, I_d)` actively **destroys zero-shot alignment with `MuQ-MuLan`'s text encoder** (breaking `eigenrhythm find --vibe`), and Epps-Pulley 1D Gaussianity testing degrades sharply below `B=256` (a 115M Conformer on 3x15s audio runs at `B=32..64` on a single Colab A100).
   - **Stronger Alternative:** Pre-whitened offline targets for Stage 1; if Stage 2 `cf_emb` ever drifts into a cone, add a 2-line **KoLeo / uniformity regularizer strictly on `cf_emb`**.
3. **`SF-NorMuon` Over-Engineering:** Smooth multi-teacher distillation over ~100k tracks does not suffer from 8x-Chinchilla LM pretraining instability. `SF-NorMuon` introduces fragile parameter-splitting rules (pointwise vs depthwise Conv15, frontend, heads), rectangular LR scaling, and mandatory fast-iterate-`Z` weight decay.
   - **Stronger Alternative:** **`AdamW` + `WSD` (Warmup-Stable-Decay) + EMA weights.** Gives exact anytime interruptible Colab checkpoints with 100% Conformer reliability.
4. **`SignRot` (`2611.16502`) Solves a Nonexistent Problem:** Stock ONNX dynamic INT8 ALREADY achieves **`0.999721` (`nano`) and `0.999664` (`base`)** cosine parity and **beats FP32 latency (`340 ms` vs `372 ms`)**. `SignRot` fixes 70B LLM W4A4 outliers; inserting online Hadamard transforms into CPU ONNX graphs slows inference to recover `0.0003` cosine. **KILL.**

---

### 3.2 Perceptual Teachers & Data Curation

#### A. Audit of Proposed Teachers Against Phase 6e Reality
Phase 6e ALREADY runs with **`MuQ-MuLan` + `OMAR-RQ` + `CLAP-music` + `MERT-330M`**, hitting `0.0747` Cold NDCG / `0.8419` AUC. Any additional Stage 1 teacher increases Colab extraction/storage cost and dilutes `encoder_v1`'s 115M capacity, so the bar for adding a 5th teacher MUST be strict empirical orthogonality on top of Phase 6e:

1. **`RelFx` (`2608.10573`) -> HARD KILL:** No released weights; pairwise Siamese FX-delta architecture cannot embed standalone tracks. Production texture and spectral balance are already captured by `MERT-330M`, `CLAP-music`, `StereoMultiResFrontend`, and `dynamics_16`.
2. **`LIVI` (`2601.11262`) -> HARD KILL:** Trained to match *verbatim lyrics of the same song across covers*, not thematic/mood similarity between different unseen artists. In underground music (`electronic`, `jazz_classical_world`, extreme `metal_punk`, non-English catalogs), 30-50%+ of tracks have no intelligible English vocals, turning an expensive offline Whisper+text distillation pipeline into mostly empty masks and phonetic hallucinations.
3. **`M2D-CLAP` (`2503.22104`) & `CLaMP 3` (`2502.10362`) -> HARD KILL:** `M2D-CLAP`'s 16 kHz input discards all frequencies above 8 kHz (crippling timbre, cymbal air, and electronic sound design); `CLaMP 3` targets symbolic sheet music / MIDI.
4. **`CLAP2-L` (`laion/clap2-large-audioxl-s1B`) -> CHEAP 15-MIN PROBE:** Legitimately downloadable and trained at massive scale (`365M` pairs, NaFlex variable-length ViT). Worth a 15-minute Colab feature extraction on `bench_p6` 10k clips to check whether it beats or complements music-specialized `CLAP-music` + `MuQ-MuLan` + `MERT-330M`. Promote ONLY if `>= +0.0020` Cold NDCG@20 on top of Phase 6e (or if it cleanly replaces `CLAP-music` with better general+music quality).
5. **`Meta Audiobox Aesthetics` (`facebook/audiobox-aesthetics`) -> CHEAP 5-MIN PROBE WITH CONFOUND AUDIT:** Legitimately downloadable, but watch closely for **Bug #1 replay**: even with `ffmpeg-normalize` loudness normalization during Meta's training, `PQ` and `CE` can encode mainstream studio polish / genre bias (penalizing raw black metal, lo-fi house, bedroom punk). On `bench_p6`, `fixed_dyn` (`13-d`) moved Cold NDCG by `< +0.0004`. Probe `aesthetics_4` strictly on top of Phase 6e and **KILL** unless it delivers `>= +0.0015` on **both** `IPS Cold NDCG@20` and `Sticky (>=3) NDCG@20` with `|r(score, log_pop)| < 0.25`.

#### B. Data Curation (`e-means`) & External Interaction Data (`Yambda-5B`)
- **`Yambda-5B` -> HARD KILL:** Has no raw audio and anonymized Yandex IDs + proprietary CLMR embeddings. Physically incompatible with `encoder_v1` Stage 2 `SigLIP` and with `Head C` on our audio space. **Stronger Alternative:** Scale our real **ListenBrainz public dump harvest** (45k users already proved massive `+52.8%` lift; scaling to 100k-200k real ListenBrainz users with MusicBrainz->preview/FMA/Jamendo alignment stays 100% in-domain!).
- **`e-means` (`2611.09501`) -> KEEP CURATION, KILL HYPE:** At `160k` tracks (`FMA-large` + `MTG-Jamendo`), standard FAISS GPU k-means already takes ~10 seconds; `e-means`'s 100x speedup only matters at `10M-10B` scale. What ACTUALLY matters is **DINO-style inverse-power cluster-balanced minibatch sampling (`p(c) ~ |c|^beta`, `beta in [0, 0.25]`) + near-duplicate deduplication + cluster-local hard-negative mining**. Using `faiss.contrib.e_means` (`faiss 1.16` on PyPI) as a 3-line drop-in to build those `k=2048..4096` clusters is clean and free, while **Oja donor-splitting inside `Head B` (`N=50..150` user tracks)** is killed in favor of exact `k-means++` (`0.1 ms`).

---

### 3.3 1-User Cold-Start Discovery, Geometry & Reranking

#### A. `EB-Ridge` vs `MoG-EB` in the Post-Phase-6e World
- Fitting a `384 x 384` cross-user covariance prior (`73,920` parameters) on `206` `fast_pack.npz` training users is statistically under-determined (`D > N_users`), and `MoG-EB` (`C=8..16` clusters -> ~15-25 users/cluster) is catastrophic variance blowup + expensive per-cluster matrix inversions. **KILL `MoG-EB`.**
- **HOWEVER**, Phase 6e gives us **45,000 external ListenBrainz users** (`N_users >> D`!). Fitting a **single global shrunk covariance prior `Sigma_taste` (Ledoit-Wolf) on the 45k external LB users** (strictly stripping held-out artists) is mathematically well-conditioned and genuinely complementary to `WhitenedCFProjector` (preserves full linear multi-view audio geometry while down-weighting non-taste acoustic axes). **KEEP `EB-Ridge` as a 2-second CPU test on top of Phase 6e; kill below `+0.0020` Cold NDCG@20.**

#### B. Killing `k-Reciprocal` + `SuperGlobal` + `HyBIRD` + `MUVERA` + `RecPFN`
1. **Why `k-Reciprocal` + `SuperGlobal` Backfires on Music Discovery:** Visual place recognition / person Re-ID has a **single ground-truth identity**, so collapsing ranks `1..20` into one ultra-tight mutual-kNN clique maximizes mAP. Music discovery requires multi-mode coverage (`ILD@20`, `unique_artists@20`, `Calibration KL`) AND serves sparse underground artists who often have `<3` mutual neighbors in a 10k-50k catalog. Transductive clique smoothing crushes diversity and systematically penalizes long-tail underground tracks.
   - **Stronger Alternative:** **Supervised Top-200 Reranker (tiny LightGBM / 2-layer MLP)** trained on the **45k real ListenBrainz users** (strict unseen-artist masking) over ~12-15 fast scalar features (`Head A` score, `Head B` score, external CF projection score, **LOO artist-mean audio score**, **artist coherence**, MaxSim to top-3 sticky plays, `KDE-Ratio` score, CSLS hubness, user entropy) + artist-cap/MMR diversity. Zero diversity collapse, zero sparse-underground starvation!
2. **Why `RecPFN` / `MusicPFN` Is Backwards When We Own 45k Real Users:** `RecPFN` has no public weights and requires engineering a speculative synthetic music causal prior (guessing fake modes, fake Wundt curves, fake skips -> huge sim-to-real gap). Phase 6c `Head C` only overfit because it trained on **200 users**.
   - **Stronger Alternative:** Train a **lean, non-looped `Head C` (2-layer Set-to-Query Cross-Attention, ~200K-500K params)** directly on the **45,000 real ListenBrainz users** (with strict unseen-artist masking, cluster-local hard negatives, and explicit play-count weighting). Real human taste beats fake synthetic clickstreams every time.
3. **Why `MUVERA` (`2405.19504`) Is Premature Bloat:** `MUVERA` trades index RAM (`10,240-d` FDEs -> `1,280 B/track` after 32x PQ) and recall approximation error to avoid touching >100M documents. At `10k-1M` tracks, coarse retrieval on `cf_emb (256-d) + mulan_emb (512-d)` (where Cold AUC is ALREADY `0.8419`!) fetches Top-500/1000 in `<2 ms`, and **exact `Signed MaxSim` reranking** over Top-500 takes `<1 ms` with zero approximation error. **KILL.**
4. **Why `HyBIRD` (`2606.28336`) Is Dead on Arrival:** It is a scientific methodology retrieval paper misread as Music Information Retrieval, and real music genres form a polyhierarchical mesh, not a hyperbolic tree. **KILL.**

#### C. Wildcards Post-Mortem (3 Killed, 1 Stripped of Cosplay, 1 Kept as 5s CPU Test)
- **Wildcard 1 (`ActFound`):** Uniform pairwise-difference Ridge is algebraically identical to ordinary Ridge with an intercept:
  $$\frac{1}{2N}\sum_{i,j}\bigl(w^\top(e_i - e_j) - (y_i - y_j)\bigr)^2 = \sum_i \bigl(w^\top(e_i - \bar{e}) - (y_i - \bar{y})\bigr)^2$$
  **Replacement:** Drop the bioactivity framing; run a 5-line CPU test of **within-user rank-normalized play targets** and explicit **graded `(sticky >= 3 > 1-play > hard-neg)` pair weighting** inside Head B / the Top-200 reranker.
- **Wildcard 2 (`Bures-Wasserstein`):** Mathematically backwards for music (matches user *across-track* genre variance `sigma_u` to a song's *within-track* 15s variance `sigma_i`, penalizing pure genre tracks for eclectic users!) and statistically hopeless (`384-d` variance from 6 correlated frames = 5 dof). **HARD KILL.**
- **Wildcard 4 (`Score-Matching` vs `KDE-Ratio`):** Kill the neural conditional denoiser (slow, noisy, dominated by supervised ranking on 45k users). **KEEP the 4-line closed-form `KDE-Ratio`** (`logsumexp(u_hist / tau) - logsumexp(catalog / tau)`) as a 5-second CPU test on `fast_pack.npz`; it cleanly unifies multi-modal smooth MaxSim with exact Bayesian catalog-density debiasing.
- **Wildcard 5 (`Multi-View VIB / HSIC`):** Destroys real music correlations and adds brittle `O(B^2)` kernel penalties during distillation. **HARD KILL.**

#### D. What Actually Survives in Closed-Form Scoring
1. **`Propensity-Weighted RDLAE` + `FEASE` (`2512.20896`, `2305.12922`, `2504.02288`)** (in **low-rank Woodbury / truncated-SVD form** for catalogs `M > 15k`): Direct, zero-GPU mathematical upgrade to our external 45k-user LB CF + audio fusion (`hybrid_audio_easer`), specifically targeting `IPS Cold`, `long_tail`, and `Regime 6`.
2. **Cheap 10s-30s CPU Sweeps on Phase 6e (`0.0747`):**
   - `EB-Ridge` (using 45k external LB users' `Sigma_taste`)
   - Fractional whitening power sweep (`alpha in [0.20, 0.30, 0.40, 0.50]`)
   - `KDE-Ratio` closed-form Bayesian density ratio
   - Within-user graded `sticky >= 3` vs `1-play` target weighting
   - `DBSN` vs `CSLS` (and `DBSN` specifically for cross-modal `find --vibe`)
   - Lightweight 5-view per-user LOO stacking (replacing full `MoL`)

---

## 4. The Lean, Battle-Hardened Minimalist Stack (Zero Bloat, Maximum ROI)

Do NOT burn a single Colab GPU hour on speculative architecture swaps before running this exact 3-stage minimalist pipeline on top of Phase 6e (`0.0747` Cold NDCG / `0.8419` AUC / `0.3583` R6):

### Stage 1: Zero-GPU CPU Experiments on Top of Phase 6e (< 1 Day Total)
Every candidate must clear a strict promote gate over Phase 6e (`0.0747` Cold NDCG / `0.8419` AUC) with zero diversity (`ILD@20`) or `IPS Cold` regression:
1. **`Propensity-Weighted RDLAE` + `FEASE` (Woodbury form)** on the 45k LB + audio matrix -> target: lift `IPS Cold`, `long_tail`, and `Regime 6` (`> 0.365`).
2. **Global Shrunk `EB-Ridge`** fitted on the 45k external LB users (strict fold artist stripping) + **fractional whitening sweep** (`alpha in [0.20..0.50]`).
3. **Closed-Form `KDE-Ratio`** (`4` lines of NumPy) + **within-user graded `sticky >= 3 > 1-play`** target weighting -> target: lift `Sticky (>=3) NDCG@20` and `IPS Cold NDCG@20`.
4. **Supervised Top-200 Reranker (tiny LightGBM or 2-layer MLP) + Lean Non-Looped `Head C`** trained directly on the **45,000 real ListenBrainz users** (strict unseen-artist masking, combining `Head A`, `Head B`, `KDE-Ratio`, external CF, and Phase 6e's LOO artist audio coherence + lightweight 5-view per-user gating).
5. **`DBSN` (`2508.02538`)** tested in 30s vs CSLS on Head A (promote only if clean win; adopt separately for cross-modal `find --vibe`).

### Stage 2: Two Cheap Teacher Probes Before Locking Phase 7 Stage 1 (< 30 Min Colab Total)
Extract strictly on the 10k `bench_p6` clips and test orthogonal lift **on top of Phase 6e (`MuQ-MuLan + OMAR-RQ + CLAP-music + MERT-330M`)**:
1. **`CLAP2-L` (`laion/clap2-large-audioxl-s1B`)**: Promote as Stage 1 teacher (or replacement for `CLAP-music`) ONLY if `>= +0.0020` Cold NDCG@20 lift.
2. **`Meta Audiobox Aesthetics` (`facebook/audiobox-aesthetics`, 4-d)**: Promote ONLY if `>= +0.0015` lift on BOTH `IPS Cold` and `Sticky` NDCG@20 AND `|r(score, log_pop)| < 0.25`. Otherwise KILL permanently.

### Stage 3: Clean, Boring, Rock-Solid Phase 7 `eigenrhythm-encoder-v1` (Zero Speculative Risk)
- **Frontend:** Fused single stereo `n_fft=2048` STFT feeding `-20 dBFS` loudness-invariant 240-ch Mid/Side Mel + CQT + energy descriptors (cuts ~35-45% frontend CPU latency cleanly).
- **Backbone (`base` 12L / `nano` 10L):** Existing proven **unshared RoPE Macaron Conformer** + **`QK-Norm`** (2 lines) + **Per-Head Learned Layer-Weighting (`WavLM`/`MERT`-style)** (12 floats/head). No `LAST` looping, no `LoopCD`, no `Delta-MHAR`, no `Gated Attention`, no `Register Tokens`, no `Zipformer` fork, no `AudioRWKV`.
- **Serving Heads:** Proven 6 heads (`stream_compact`, `stem_active`, `mulan_emb`, MRL-nested `[64,128,256]` `cf_emb`, `dynamics_16`, `trajectory_6`) + ONLY teachers that survived Stage 2 probes. No `RelFx`, no `LIVI`, no `HyBIRD` Lorentz cone.
- **Data & Training Recipe:**
  - **DINO-style cluster-balanced curation + deduplication + cluster-local hard negatives** over `FMA-large` + `MTG-Jamendo` (via `faiss.contrib.e_means` or standard FAISS k-means).
  - **Offline `drop_pc1=True` + shrunk fractional PCA pre-whitened teachers** + Phase 6d's calibrated `AMRadioMultiTeacherLoss` (no `PHI-S`, no `SIGReg`, no `HSIC`).
  - **`AdamW` + `WSD` (Warmup-Stable-Decay) + EMA weights** (no `SF-NorMuon`).
  - **Stage 2 `SigLIP`:** Scale real **ListenBrainz** scrobble pairs (`45k -> 100k+` users, zero `Yambda-5B`) with frozen Stage 1 acoustic anchor.
- **Quantization & Retrieval:**
  - Stock **ONNX opset 18 dynamic INT8** (`0.9997` cosine parity, `132x` realtime, no `SignRot`, no `nGPT`).
  - Coarse `cf_emb + mulan_emb` retrieval -> **exact `Signed MaxSim` + Stage 1 Supervised Top-200 Reranker** (no `MUVERA`, no `k-Reciprocal`/`SuperGlobal`). Defer `e-means-balanced` IVF strictly until the public index crosses `>= 100k` tracks.
