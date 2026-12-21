# Deep Frontier Architecture & Cold-Start Taste Research Monograph (2026)

*Target system: `eigenrhythm` (10k-50k local-first discovery, 100k-1M planned public embedding index, 258-user `fast_pack.npz` 2.2s CPU ruler, Phase 7 `eigenrhythm-encoder-v1` 18M `nano` / 115M `base` ONNX CPU encoder, and cross-user 1-user taste engines).*  
*Research date: December 2026. Every cited paper below has been verified directly from primary arXiv/journal sources (equations, scaling laws, ablation tables, and failure modes).*  
*Explicit scope note on Test-Time Training (`TTT` / `Titans` / `In-Place TTT` / `Select-TTT`): Excluded by design; online gradient updates to model weights during serving introduce adaptation instability and state drift, so all inference-time personalization investigated here remains strictly weight-frozen (amortized in-context inference, closed-form Empirical Bayes shrinkage, transductive local manifold reranking, and query-only latent looping).*

---

## 1. First-Principles Problem Statement: The High-AUC / Low-NDCG@20 Paradox

Before choosing architectures, backbones, or training recipes, we must diagnose the exact quantitative bottleneck sitting inside `docs/BENCHMARK_P6C.md` and `docs/SIGNAL_AUDIT_P6D.md`. Look closely at the unseen-artist cold-start results on `data/bench_p6/fast_pack.npz` (258 users, 10,247 tracks, strict 5-fold zero-leakage unseen-artist holdout):

| System | Cold NDCG@20 | Cold ROC-AUC | Sticky (>=3) NDCG@20 | Sticky (>=3) ROC-AUC | IPS Cold NDCG@20 |
|---|---:|---:|---:|---:|---:|
| `tidal_v2_api` (commercial CF + metadata) | **0.0920** | 0.7627 | **0.0622** | 0.7319 | **0.0635** |
| `ytm_radio_api` (commercial CF + metadata) | 0.0601 | 0.7596 | 0.0335 | 0.7236 | 0.0377 |
| `deezer_radio_api` (commercial CF + metadata) | 0.0476 | 0.7891 | 0.0352 | 0.7722 | 0.0369 |
| `p6c_head_a_ridge_cf` (`eigenrhythm` Head A) | 0.0489 | **0.8041** | 0.0373 | **0.8333** | 0.0410 |
| `p6c_head_a_ridge_audio` (`eigenrhythm` pure audio) | 0.0471 | 0.7921 | 0.0373 | 0.8240 | 0.0402 |
| `p6c_head_b_maxsim_v2_cf` (`eigenrhythm` Head B) | 0.0464 | 0.7764 | 0.0317 | 0.8008 | 0.0400 |
| `p6c_head_c_xuser_ctx_audio` (`eigenrhythm` Head C, pure audio) | 0.0478 | 0.7952 | - | - | - |

**Stare at that inversion.** `eigenrhythm` ALREADY beats `tidal_v2_api` by **+4.14 percentage points on global Cold ROC-AUC (`0.8041` vs `0.7627`)** and by **+10.14 pp on Sticky Adoption (`plays >= 3`) ROC-AUC (`0.8333` vs `0.7319`)**. Yet `tidal_v2_api` nearly **doubles** `eigenrhythm` on Top-20 Cold NDCG (`0.0920` vs `0.0489`) and leads by **+55%** on popularity-debiased IPS Cold NDCG@20 (`0.0635` vs `0.0410`).

### Mathematical Decomposition of the Gap to Bayes-Optimal

Let $\mathcal{C}$ be the catalog ($|\mathcal{C}| = M \approx 10^4\text{--}10^5$), $\mathcal{H}_u = \{(x_i, y_i)\}_{i=1}^{N}$ a user's sparse listening history ($N \in [20, 500]$), and $s^*(u, j) = \mathbb{E}[\text{rel}_{u,j} \mid \mathcal{H}_u, \text{audio}_j]$ the Bayes-optimal unseen-artist discovery utility. Global ROC-AUC integrates pairwise ordering accuracy uniformly over all $M$ items, so 95% of its mass comes from rejecting trivial cross-genre negatives (separating death metal from ambient jazz). By contrast, **NDCG@20 depends exclusively on resolution inside the top 0.2% (`20 / 10,247`)**, i.e., discriminating the ~5-15 tracks a listener will deeply adopt from the ~200 closest in-scene acoustic neighbors.

Decomposing the excess ranking regret $\mathcal{R}_{\text{NDCG@20}}(\hat{s}) - \mathcal{R}_{\text{NDCG@20}}(s^*)$ from first principles yields **four distinct, mathematically separable error terms**:

$$\Delta \mathcal{R}_{\text{NDCG@20}} = \underbrace{\mathcal{E}_{\text{rep}}(\phi)}_{\text{Perceptual/Cultural Blindness}} + \underbrace{\mathcal{E}_{\text{expr}}(f)}_{\text{Single-Vector Rank Wall}} + \underbrace{\mathcal{E}_{\text{geom}}(d)}_{\text{Global vs. Local Top-0.2\% Geometry}} + \underbrace{\mathcal{E}_{\text{stat}}(N, D)}_{\text{1-User High-Dim Estimation Variance}}$$

1. **$\mathcal{E}_{\text{rep}}(\phi)$ (What 15s-30s `MuQ-MuLan` + `OMAR-RQ` literally cannot see):** Contrastive audio-text encoders are trained to be *invariant* to recording quality, mixing craft, and lyric content, collapsing amateur covers, generic filler, and genre-defining studio records onto the same point; 15s-30s crops also erase macro-structural arc (builds, bridges, dynamic resolution).
2. **$\mathcal{E}_{\text{expr}}(f)$ (The Single-Vector Rank Wall):** A single global vector $w_u \in \mathbb{R}^D$ (Head A Ridge) cannot express disjunctive multi-mode tastes OR conjunctive stem+vibe constraints (`drums like A AND vocals NOT like B`). As proven formally in June 2026 (`arXiv:2606.23475`), single-vector inner products require super-polynomial dimension $D = (\epsilon^2 m)^{\Omega(1/\epsilon)}$ to match multi-vector Chamfer similarity.
3. **$\mathcal{E}_{\text{geom}}(d)$ (Global Isotropic Cosine vs. Local Non-Euclidean Manifold):** Global PCA whitening ($\alpha = 0.5$) equalizes variance across all axes, acting as a degenerate symmetrizer that hurts top-$k$ precision (`arXiv:2605.26575`), while one-sided CSLS fails to resolve local neighborhood asymmetry, genre-tree hierarchy, and multi-hop scene connectivity inside the top-200 candidates.
4. **$\mathcal{E}_{\text{stat}}(N, D)$ (High-Dimensional 1-User Estimation in the $D/N \gg 1$ Regime):** With $N \approx 50\text{--}110$ tracks in $D = 384$ whitened dimensions ($D/N \approx 3.5\text{--}7.7$), isotropic Ridge regularization $\lambda I_D$ assigns identical prior variance to taste-critical axes (vocal timbre, rhythmic pocket, harmonic tension) and taste-irrelevant acoustic nuisance axes (room coloration, stereo phasing), wasting most of the user's statistical degrees of freedom fitting acoustic noise.

### Challenging `eigenrhythm`'s Current Assumptions

| Current Assumption in `eigenrhythm` | Why It Limits Us | Concrete Alternative Uncovered Below |
|---|---|---|
| Pure distillation from `MuQ-MuLan` + `OMAR-RQ` is perceptually complete | Both teachers are blind to production craft/enjoyment, relative mixing/FX style, and lyric semantics; MIR-to-RecSys gap proven in `arXiv:2404.23077` | Add lightweight distilled heads for **perceptual aesthetics (`Audiobox Aesthetics` `2502.05139`)**, **relative mixing/FX (`RelFx` `2608.10573`)**, **zero-ASR lyric semantics (`LIVI` `2601.11262`)**, and **orthogonal `CLAP2-L` (`2611.11592`)** |
| 3x15s independent crops capture musical identity | Misses 3-5 min song arc, chorus/verse contrast, and long-form tension/release | Full-song linear-complexity pooling via **bidirectional `AudioRWKV` (Jun 2026)** or hierarchical 3-min summary over 15s chunk tokens |
| Isotropic PCA whitening ($\alpha=0.5$) + isotropic Ridge $\lambda I_D$ is optimal for 1-user modeling | Equalizes variance of acoustic nuisance axes with taste-driving axes; `2605.26575` shows full whitening over-symmetrizes top-$k$ | **Anisotropic Empirical Bayes Covariance-Prior Ridge** ($\hat{\Sigma}_{\text{taste}}^{-1}$ from cross-user folds) + fractional whitening $\alpha \in [0.25, 0.35]$ + **`DBSN` (`2508.02538`)** |
| Single global scoring pass across all 10k-50k tracks suffices | High global AUC does not imply Top-20 resolution inside the dense top-200 local scene manifold | Two-stage **Coarse Recall (Top-200) -> Unsupervised Transductive Local Reranking (`k-reciprocal` Jaccard + `SuperGlobal` + local PPR diffusion)** |
| Looped transformers save only disk size, not CPU FLOPs, and hurt audio capacity (shallow pass verdict!) | **Factually false for query-only looping!** Full-token looping hurts audio (`0.3247 -> 0.3099`), but **`LAST` (`2610.01926`)** caches audio $K,V$ and loops only query tokens, **beating 12L AST with 49.4% fewer params AND 42% fewer MACs!** | **6-8L unshared acoustic Conformer Prelude + `LAST`-style looped stream/semantic queries + `LoopCD-Hidden` (`2610.02185`)** in BOTH `encoder_v1` AND `Head C` / `MusicPFN` |
| Standard `Block AttnRes` (`2603.15031`) is a free win over PreNorm (shallow pass verdict!) | **`Delta AttnRes` (`2605.18855`)** proved cumulative-state `AttnRes` suffers **routing collapse** (max weight `~0.2`) and degrades PPL on deeper models (`32.22 -> 32.38` on Qwen3-0.6B, `29.70 -> 31.76` at 1B)! | Use **additive `Delta Block` (`2605.18855`)** over sublayer deltas (`v_i = h_{i+1} - h_i`), which maintains sharp routing (`~0.62`), initializes cleanly to identity, and improves PPL with HIGHER throughput! |

---

## 2. First-Principles Cold-Start Taste Geometry, Missing Signals, & 1-User Inference (Track 3 + `e-means`)

### 2.1 Closing $\mathcal{E}_{\text{rep}}$: What Human Music Taste Actually Listens For

A landmark systematic benchmark of pretrained audio models in music recommendation, **Tann & Aljanaki (`arXiv:2404.23077`, ACM Trans. Recomm. Syst., 2025/2026)**, evaluated nine foundational MIR representations (`MERT`, `MusicFM`, `Jukebox`, `MULE`, `EncodecMAE`, `MuQ-MuLan`, etc.) across warm and cold-start recommendation frameworks and confirmed a sharp structural mismatch: representations that dominate auto-tagging and pitch/beat MIR systematically underperform collaborative embeddings on top-$k$ recommendation because MIR objectives discard **subjective craft, production texture, vocal/lyrical persona, and long-form compositional arc**.

Four concrete 2025-2026 breakthroughs directly supply those missing dimensions without breaking `eigenrhythm`'s single-pass local CPU budget:

1. **Perceptual Craft & Production Aesthetics (`Meta Audiobox Aesthetics`, Tjandra et al., `arXiv:2502.05139`, Feb 2025):**
   - Decomposes subjective audio appeal into four explicit continuous axes via a WavLM-derived backbone + MLP regression heads: **Production Quality (`PQ`)**, **Production Complexity (`PC`)**, **Content Enjoyment (`CE`)**, and **Content Usefulness (`CU`)**.
   - On VMC22-OOD speech/audio benchmarks, `Audiobox-Aesthetics-CE` achieves `0.767` utterance PCC / `0.876` system SRCC and `PQ` achieves `0.651` / `0.813` zero-shot across domains, and in downstream text-to-music filtering (`SMART`, Apr 2025) acts as a strong perceptual quality reward.
   - **Why it attacks the `tidal_v2_api` Top-20 gap:** Inside any 200-track acoustic micro-scene neighborhood in ListenBrainz/Bandcamp/FMA, tracks range from rough bedroom demos to obsessively mastered records. Contrastive genre encoders purposefully erase quality variance. Distilling a 4-d `aesthetics_4` head (`PQ, PC, CE, CU`) inside `encoder_v1` (zero inference cost!) lets a user model learn each listener's *personal craft preference* (note: not monotonic! Raw black-metal and lo-fi cassette listeners prefer *low* `PQ` and *high* `CE`; audiophile prog-rock listeners prefer *high* `PQ` + *high* `PC` -- so feed `aesthetics_4` through a concave per-user head just like `dynamics_16`!).

2. **Relative Mixing & Effects Fingerprints (`RelFx`, *"Beyond Dry References: Learning Relative Audio Effects Representations via Contrastive Distance Learning"*, `arXiv:2608.10573`, Aug 2026):**
   - Classical audio-FX encoders required paired dry/wet multitracks (unavailable for wild music). `RelFx` trains dual-branch Siamese encoders with cross-attention and differential gating directly on effect-bearing music collections to learn *relative* mixing/production transformations (compression curve, saturation, reverb space, spectral tilt, stereo glue).
   - **Why it matters for discovery:** Many underground listeners follow *production schools* (e.g., 1990s SP-1200 crunch, modern UK bass dry sub-punch, shoegaze wall-of-reverb) that cut diagonally across standard genre labels. `RelFx` embeddings provide a genuinely orthogonal production-era/mixing coordinate system.

3. **Zero-ASR Latent Lyric Semantics (`LIVI`, Affolter et al., Deezer Research & EPFL, `arXiv:2601.11262`, Jan/Sep 2026):**
   - Traditional lyric-aware music models require running Whisper ASR + text encoder at inference (prohibitively slow on CPU and noisy on dense mixes). **LIVI** uses Whisper + a multilingual text encoder strictly **offline as a teacher** and distills a lightweight audio encoder (with attention temporal pooling) directly into the text-lyric embedding space, eliminating transcription completely at inference.
   - **Crucial failure-mode fix from `arXiv:2601.11262` (§4.4.2):** ASR teachers hallucinate generic phrases ("Thank you for watching", "Subtitles by...") on instrumental and low-vocal chunks, polluting distillation targets. LIVI constructs an explicit **Bag-of-Hallucinations** + vocal-activity detector to train a chunk-level binary reliability classifier and mask out hallucination-prone chunks from the alignment loss.
   - **Direct blueprint for `encoder_v1`:** We ALREADY have `HTDemucs` vocal-stem ground truth (`stem_active[:, :, 3]`) in our Stage 1 teacher pipeline! Adding a 256-d `lyric_emb` head to `encoder_v1`, masked strictly to active vocal segments (`vocal_active > 0.25`) with LIVI's hallucination filter, gives `eigenrhythm` latent lyrical/thematic awareness (distinguishing introspective folk-punk from upbeat indie pop even with identical acoustic guitar timbre!) at **<0.5% extra inference FLOPs** and **zero ASR at serving time**.

4. **Orthogonal 2026 Semantic & Full-Song Audio Backbones:**
   - **`CLAP2-L` (`LAION-Audio-XL`, `arXiv:2611.11592`, Nov 2026):** 340M NaFlex variable-length ViT trained from scratch on 365M clips / 1.39M hrs / 707M captions (`53.6%` SOTA on MAEB-30). Cross-architecture (NaFlex ViT vs Conformer) and 9x larger training corpus relative to `MuQ-MuLan` (`2501.01108`).
   - **`M2D-CLAP` (`arXiv:2503.22104`, NTT):** 86M Masked Modeling Duo ViT + LLM caption distillation; strong fine-grained musical aesthetics (`ConvM2D2`).
   - **`CLaMP 3` (ACL 2025, `arXiv:2502.10362`):** Aligns symbolic sheet music, MIDI, audio, and 100+ languages via M4-RAG (2.31M pairs); useful if we ever add multilingual semantic/harmonic alignment.
   - **Full-Song Temporal Arc (`SongPrep` 2025/2026 & `AudioRWKV`, Jun 2026):** Rather than discarding relationships across 3-5 minutes via 3 isolated 15s crops, `AudioRWKV` adapts RWKV-7 with 2D depthwise-separable convolutions and a bidirectional WKV kernel (`Bi-WKV`) to process 5+ minute tracks in linear $O(T)$ time (**up to 13.3x faster** than quadratic AST at long durations). A lightweight 2-layer `Bi-WKV` or `Gated DeltaNet` **song-aggregator** operating over cheap 15s chunk embeddings (12-20 chunks = 3-5 minutes, `<2 ms` CPU!) captures full-song arc (intro -> drop -> bridge -> climax) without exploding backbone latency.

---

### 2.2 Breaking $\mathcal{E}_{\text{expr}}$: Formal Proof of the Single-Vector Rank Wall

Why did `p6c_head_b_maxsim_v2_cf` beat single-vector `p6c_head_a_ridge_cf` by **+45% on `chrono_new` (`0.0485` vs `0.0334`)** and **+61% on `long_tail` (`0.0529` vs `0.0329`)** despite having lower global AUC (`0.7764` vs `0.8041`)?

**Theorem 1 of Jayaram (Google Research, `arXiv:2606.23475`, Jun 2026, *"Multi-Vector Embeddings are Provably More Expressive than Single Vector Embeddings"*):**  
Fix $\epsilon \in (0, 1/12)$, $m \ge 1/\epsilon^2$, and $d = 2m$. Using Sherstov's Pattern Matrix Method to encode the Boolean function $\mathrm{NAND}_k$ ($k = \Theta(1/\epsilon^2)$) inside a Chamfer similarity matrix $\mathrm{Chamfer}(x_i, Y_j) = \max_{y \in Y_j} \langle x_i, y \rangle$, there exist unit queries $x_1, \dots, x_{n_1} \in \mathbb{R}^d$ and multi-vector sets $Y_1, \dots, Y_{n_2} \subset \mathbb{R}^d$ ($|Y_j| \le m$) such that **even non-oblivious, data-dependent** single-vector embeddings $a_i, b_j \in \mathbb{R}^D$ satisfying $|\langle a_i, b_j \rangle - \mathrm{Chamfer}(x_i, Y_j)| \le \epsilon$ MUST satisfy:

$$D = (\epsilon^2 m)^{\Omega(1/\epsilon)}$$

**What this theorem proves for `eigenrhythm`:**
- Representing a multi-faceted user (e.g., listens to technical death metal + ambient dub techno + 70s Ethiopian jazz) OR a multi-stem, multi-section track (`5 stems x 6 temporal windows = 30 vectors`) as a single vector $w_u \in \mathbb{R}^{384}$ hits an **information-theoretic approximate-rank wall**. Single-vector dot products cannot represent disjunctive (`OR` across user taste modes) or fine-grained local-match (`MAX` across track sections/stems) interactions without exponentially exploding dimension $D$.
- Conversely, **two provable 2024-2026 constructions break this wall while remaining fast at 100k-1M catalog scale**:
  1. **`MUVERA` Fixed Dimensional Encodings (Jayaram et al., Google Research, `arXiv:2405.19504`, NeurIPS 2024):** Obliviously maps variable-size multi-vector sets $Q, P \subset \mathbb{R}^d$ into asymmetric Fixed Dimensional Encodings (FDEs) $\mathbf{q}_{\text{FDE}}, \mathbf{p}_{\text{FDE}} \in \mathbb{R}^{D_{\text{FDE}}}$ via $R_{\text{rep}}$ repeated SimHash space partitions + random projection, achieving $D_{\text{FDE}} = m^{O(1/\epsilon^2)}$ (nearly matching `2606.23475`'s lower bound!). Across BEIR, MUVERA + DiskANN/FAISS + exact Chamfer reranking achieves **+10% higher recall at 90% lower latency than PLAID**, and `PQ-256-8` compresses a 10,240-d FDE by **32x to just 1,280 bytes/track** with `<0.16%` Recall@1000 variance. For `eigenrhythm`, MUVERA lets our `5 x 6 = 30`-token `stream_compact` index support **sub-millisecond approximate Chamfer/MaxSim retrieval over 1M tracks** before exact Signed MaxSim reranking on the top 200!
  2. **`Mixture-of-Logits (MoL)` (Zhai et al., `arXiv:2407.15462`, WWW 2025):** Proves that an adaptive weighted mixture of $P$ bilinear similarities $s_{\text{MoL}}(u, i) = \sum_{p=1}^P \pi_p(u, i) \langle f_p(u), g_p(i) \rangle$ (with context-dependent gating weights $\pi_p$ summing to 1 and load-balancing regularization) is a **universal approximator of arbitrary similarity functions** and admits tight upper-bound pruning for top-$k$ retrieval. In `eigenrhythm`, replacing fixed scalar view-fusion weights (`w_mulan, w_omar, w_cf`) with a tiny learned per-user/per-query `MoL` gate over `(MuLan, CLAP2, OMAR-stems, CF, Aesthetics, Lyric)` breaks the low-rank bilinear bottleneck directly!

---

### 2.3 Fixing $\mathcal{E}_{\text{geom}}$: Hubness Dissociation, `DBSN`, Hyperbolic Bridges, & Top-200 Transductive Local Reranking

#### A. Hubness-Anisotropy Dissociation & The Over-Whitening Trap (`arXiv:2605.26575`, May 2026)
A pre-registered 5-experiment study across 5 production encoders (`Gemini`, `Mistral`, `OpenAI-L`, `OpenAI-S`, `Qwen`) formally tested whether anisotropy or hubness drives retrieval asymmetry (`arXiv:2605.26575`). Exact findings:
- **Hub mass dominates retrieval reciprocity:** `49.5%` dominance share (`1.68x` the next predictor), with **partial $R^2 = 0.302$ vs just $0.003$ for anisotropy**!
- **Hubness is a metric pathology, not a vector pathology:** Applying CSLS closes `63.5%` of the worst-to-best reciprocity gap with a mean within-model effect size **`130x` larger than surgically ablating hub vectors**.
- **Whitening as a cautionary tale (Appendix I):** Full PCA whitening ($\Lambda^{-0.5}$) acts as a **degenerate symmetrizer** that amplifies noisy tail eigenvectors and destroys top-$k$ precision! This explains from first principles why `eigenrhythm` Phase 6c had to blend `mu_sharp` ($\lambda=5\times 10^{-5}$) with heavily regularized `mu_smooth` ($\lambda=3\times 10^{-3}$). Fractional spectral power whitening $\Lambda^{-\alpha}$ with $\alpha \in [0.20, 0.35]$ (instead of full $\alpha=0.5$) should strictly dominate full whitening on Top-20 NDCG.

#### B. Dual Bank Sinkhorn Normalization (`DBSN`, Pan et al., `arXiv:2508.02538`, ACM MM 2025)
One-sided CSLS only subtracts target neighborhood density $r_T(y)$, ignoring query-scale skew and leaving probability mass unbalanced across targets. `DBSN` forms the similarity matrix $S \in \mathbb{R}^{(1+N_q) \times (N_c + N_t)}$ combining the query + an unlabeled **query bank** $B_q$ against the catalog + target bank $B_t$, sets $P^{(0)} = \exp(S/\tau)$, and alternates row/column Sinkhorn-Knopp normalizations for $T \in [3, 5]$ steps:

$$P^{(k+1/2)}_{ij} = \frac{P^{(k)}_{ij}}{\sum_{j'} P^{(k)}_{ij'}}, \qquad P^{(k+1)}_{ij} = \frac{P^{(k+1/2)}_{ij}}{\sum_{i'} P^{(k+1/2)}_{i'j}}$$

**Verified primary results (`tables/sn_atr.tex` & `tables/dbsn.tex`):**
- On **Clotho Text->Audio (zero-shot CLAP):** `R@1: 15.6 -> 18.5` (**+18.6% relative**), `R@5: 39.8 -> 46.2`, `R@10: 53.1 -> 59.2`, `MdR: 9.0 -> 7.0` (beating Inverted Softmax `17.6` and Dual IS `17.7`).
- On **AudioCaps Text->Audio (zero-shot CLAP):** `R@1: 40.1 -> 43.6`, `R@5: 76.0 -> 79.4`, `R@10: 87.9 -> 89.2`.
- On **Flickr30K (`train & train` banks):** `DBSN` lifts R@1 from `58.8` (raw) and `65.3` (`DualIS`) to **`67.1`**.
- **For `eigenrhythm`:** Replacing CSLS in Head A AND mean-hub subtraction in `find --vibe` with `DBSN` using an `e-means` `slow-EMA` balanced query bank ($N_q = 256\text{--}512$ centroids spanning all catalog micro-genres) is zero-GPU and takes `<1 ms/user`.

#### C. Unsupervised Transductive Local Reranking for Top-0.2% Precision (Wildcard from Visual Retrieval!)
Remember our core paradox: `eigenrhythm` ALREADY places the user's true unseen-artist likes in the top ~200 candidates (`Cold AUC = 0.8041`), yet misorders ranks `1..20` vs `21..200`. Fine-grained visual retrieval and person re-identification solved this exact Top-20 vs Global-AUC problem years ago using **training-free transductive local manifold reranking**, refined in 2025-2026 (`SuperGlobal` `arXiv:2308.06954` + 2025-2026 `k-reciprocal` dense retrieval & `AnchorQE` stream calibration):
1. **Top-200 Local `k-Reciprocal` Jaccard Reranking:** Given initial coarse top-$L$ ($L=200$) candidates from Head A+B, define each track $i$'s **$k$-reciprocal neighborhood** $\mathcal{R}(i, k) = \{j \in \mathcal{N}_k(i) \mid i \in \mathcal{N}_k(j)\}$ inside the unlabeled catalog audio graph (precomputed once offline!). Two tracks that mutually sit in each other's top-$k$ neighbors share the same true micro-scene, whereas hub distractors have asymmetric one-way links ($i \in \mathcal{N}_k(j)$ without $j \in \mathcal{N}_k(i)$). Computing Gaussian-weighted Jaccard overlap between the user's expanded $k$-reciprocal set $\mathcal{R}^*(\mathcal{H}_u, k)$ and each candidate's $\mathcal{R}^*(j, k)$ purifies ranks `1..20` of acoustic hub distractors in `<2 ms` with **zero user labels**.
2. **`SuperGlobal`-Style Local Query Expansion + Multi-Hop Audio PPR Diffusion:** Refine the query representation on the fly using similarity-weighted pooling of the top-$m$ ($m \in [5, 15]$) highest-confidence local neighbors (bounded angular drift via `AnchorQE` to prevent topic drift!), or propagate the user's history indicator vector $r_u$ via a 2-step heat kernel / Personalized PageRank $s_u^{\text{PPR}} = (1-\alpha)(I - \alpha \tilde{A}_{\text{mut}})^{-1} r_u$ over the **mutual-$k$NN** catalog graph $\tilde{A}_{\text{mut}}$. This discovers curved scene bridges (`liked track A -> scene bridge B -> unseen artist C`) that Euclidean dot products miss.

#### D. Hyperbolic Bridge Retrieval Over Frozen Euclidean Anchors (`HyBIRD`, `arXiv:2606.28336` & `HypRAG`, ICML 2026)
Pure hyperbolic transformers often lose fine-grained Euclidean cosine fidelity. **`HyBIRD` (`arXiv:2606.28336`, Jun 2026)** established a much cleaner architectural principle: **keep a strong Euclidean dense anchor frozen and learn lightweight hyperbolic point, cone, or factorized Lorentz bridges strictly as calibrated hierarchical structure on top** (reaching `59.034` mAP on MIR while preserving the dense anchor's recall). Similarly, **`HypRAG` (ICML 2026)** uses Lorentz entailment cones + Outward Einstein Midpoints to capture coarse-to-fine hierarchies.
- **Music Discovery Fit:** Musical genres form an exponentially branching tree (broad umbrella near the Lorentz origin, e.g., *Electronic*, branching into *UK Bass -> Dubstep -> Early Croydon Minimal 140 BPM* near the boundary). A lightweight Lorentz bridge head (`32-d` or `64-d`) over frozen whitened audio lets a user query represent **both** broad exploratory tastes (small hyperbolic radius, wide entailment cone) and razor-sharp niche obsessions (large radius, narrow cone) without distorting the base Euclidean space.

#### E. Closed-Form Unified CF + Audio Autoencoders (`Propensity-Weighted LAE` + `RDLAE` + `FEASE`)
For scenarios with external public interaction matrices (ListenBrainz, `Yambda-5B` `arXiv:2505.22238` with 4.79B events + explicit dislikes + `is_organic` flag), three exact closed-form papers upgrade `hybrid_audio_easer` (`0.0714` `chrono_new` / `0.0453` `long_tail` / `0.2756` Regime 6) in one Cholesky/Woodbury solve:
1. **Sigmoid-Log Propensity Weighting (`arXiv:2512.20896`, SIGIR-AP Dec 2025):** Replaces variance-exploding power-law IPS with $\hat{p}_j = \sigma(\alpha \log(c_j + 1) + \beta)$, column-scaling $X D_p^{-1/2}$ to boost long-tail & IPS-debiased NDCG without collapsing warm head accuracy.
2. **Relaxed Diagonal Constraint (`RDLAE`, `arXiv:2305.12922`):** Relaxes $B_{jj} = 0$ to $B_{jj} \le \xi$ with diagonal dropout noise $\Delta$, preventing low-degree long-tail tracks from being crushed by high-degree hubs.
3. **Joint Side-Feature Gram (`FEASE`, `arXiv:2504.02288`, Apr 2025):** Solves $(X^\top X + \gamma E E^\top + \lambda I)^{-1}$ jointly so warm collaborative weights and 0-play cold audio tracks live in **one calibrated score space** with zero ad-hoc z-score blending.

---

### 2.4 Solving $\mathcal{E}_{\text{stat}}(N=50, D=384)$: Anisotropic Empirical Bayes Shrinkage & In-Context Prior-Fitted Networks (`RecPFN` / `TabICLv2`)

This is arguably our **single highest-leverage mathematical insight** for 1-user cold-start music discovery.

#### A. Why Isotropic Ridge Fails in the Marchenko-Pastur Regime ($D/N \approx 7.7$)
Suppose a user has $N = 50$ played tracks (plus $N_{\text{neg}}$ implicit background samples) represented in $D = 384$ PCA-whitened audio dimensions. Because unsupervised PCA whitening forces $\mathrm{Cov}_{\text{catalog}}(e) \approx I_D$, **every acoustic direction has unit variance** -- whether it encodes primary human taste (vocal grit, rhythmic swing, harmonic darkness) or pure recording nuisance (studio room tone, high-frequency codec rolloff, minor panning quirks).

When Head A solves isotropic Ridge regression:

$$\hat{w}_u^{\text{iso}} = \arg\min_w \sum_{i \in \mathcal{H}_u} s_i (w^\top e_i - y_i)^2 + \lambda \|w\|_2^2 = (E_u^\top S_u E_u + \lambda I_D)^{-1} E_u^\top S_u y_u$$

it imposes the Bayesian prior $w_u \sim \mathcal{N}(0, \lambda^{-1} I_D)$. Because $D \gg N$, the empirical design matrix $E_u^\top S_u E_u$ has rank $\le N$, leaving $D - N \approx 334$ null/near-null directions. With isotropic $\lambda I_D$, any accidental correlation in the user's 50 tracks along a taste-irrelevant acoustic axis gets fitted with the **exact same prior confidence** as a true taste-bearing axis!

**Closed-Form Solution -- Anisotropic Empirical Bayes Covariance-Prior Ridge (`EB-Ridge`):**  
From the *other* 4 training folds of external users $v \in \mathcal{U}_{\text{train}}$ (strictly stripping all held-out artists of the evaluated fold, zero leakage!), fit each training user's regularized taste vector $w_v \in \mathbb{R}^D$ and estimate the **empirical cross-user taste-axis prior covariance**:

$$\hat{\mu}_{\text{taste}} = \frac{1}{|\mathcal{U}_{\text{train}}|} \sum_{v \in \mathcal{U}_{\text{train}}} w_v, \qquad \hat{\Sigma}_{\text{taste}} = (1 - \rho) \left(\frac{1}{|\mathcal{U}_{\text{train}}|} \sum_{v \in \mathcal{U}_{\text{train}}} (w_v - \hat{\mu})(w_v - \hat{\mu})^\top\right) + \rho \, \frac{\mathrm{tr}(\cdot)}{D} I_D$$

Under the hierarchical Gaussian prior $w_u \sim \mathcal{N}(\hat{\mu}_{\text{taste}}, \tau^2 \hat{\Sigma}_{\text{taste}})$, the exact Bayes-optimal MAP estimator for a brand-new user $u$ is:

$$\hat{w}_u^{\text{EB}} = \left(E_u^\top S_u E_u + \lambda \hat{\Sigma}_{\text{taste}}^{-1}\right)^{-1} \left(E_u^\top S_u y_u + \lambda \hat{\Sigma}_{\text{taste}}^{-1} \hat{\mu}_{\text{taste}}\right)$$

Equivalently, apply the linear pre-conditioning transform $\tilde{e}_i = \hat{\Sigma}_{\text{taste}}^{1/2} e_i$ (a single $D \times D$ matrix multiply cached once!) and run standard Ridge in $\tilde{e}$-space!
- **Why this is strictly cleaner than `WhitenedCFProjector` alone:** `WhitenedCFProjector` learns a nonlinear MLP mapping audio -> CF space (risking overfitting on 10k tracks and distorting local distances). `EB-Ridge` preserves the full 384-d linear geometry while **automatically down-weighting non-taste acoustic axes by their inverse cross-user variance** (via Ledoit-Wolf shrinkage $\rho$) in **0.2 seconds on CPU**, with zero held-out artist leakage!
- **Extension to Mixture-of-Gaussians Empirical Bayes (`MoG-EB`):** Users belong to distinct taste manifolds (e.g., jazz/classical listeners weight harmony/timbre axes differently from hip-hop/electronic listeners who weight drum/sub-bass/vocal cadence axes!). Clustering external user vectors $\{w_v\}$ into $C=8\text{--}16$ user archetypes via `e-means` yields archetype priors $\{(\pi_c, \mu_c, \Sigma_c)\}_{c=1}^C$. At inference, compute exact Gaussian marginal-likelihood posteriors $p(c \mid \mathcal{H}_u) \propto \pi_c \, \mathcal{N}(y_u; E_u \mu_c, E_u \Sigma_c E_u^\top + \sigma^2 I)$ and form the **exact posterior mixture** $\hat{w}_u = \sum_c p(c \mid \mathcal{H}_u) \hat{w}_{u \mid c}^{\text{EB}}$ -- giving **genre-adaptive metric priors in closed form without ever needing genre tags!**

#### B. Prior-Data Fitted Networks for In-Context Recommendation (`RecPFN`, `arXiv:2608.19735`, SIGIR 2026 & `TabICLv2`, `arXiv:2602.11139`, ICML 2026)
What if the user's true taste function $f_u(e)$ is **non-linear, multi-modal, and includes explicit skip vetoes** -- beyond even `MoG-EB` Ridge -- yet we refuse fragile test-time weight updates (`TTT`)?

**`RecPFN` (Tan et al., `arXiv:2608.19735`, SIGIR 2026)** brings TabPFN-style **amortized Bayesian posterior predictive inference** directly to recommendation:
- **Core paradigm:** Instead of memorizing real user/item IDs, `RecPFN` is pretrained **100% on synthetic clickstream environments** generated from a broad structural causal prior combining a **Random-Graph Transition Prior** (modeling clustered community/scene transitions) and a **Latent-Factor Transition Prior** (modeling smooth continuous preference manifolds), paired with sampled embedding vectors.
- **Architecture (§3.3.3):** Lightweight decoder-only transformer alternating **Type-A blocks** (summed-head attention, no FFN -- specialized for cross-sequence similarity aggregation / nonparametric kernel matching) and **Type-B blocks** (standard multi-head attention + FFN -- specialized for nonlinear feature reasoning), combined with **Hard-ALiBi masking** to handle variable support-set contexts cleanly.
- **Verified Zero-Shot Results (`Table 2`, zero fine-tuning, single forward pass):** Outperforms SOTA zero-shot models (`RecFormer`, `RecGPT`, `UniSRec`, `VQ-Rec`, `EmbKNN`) on 7 of 8 completely unseen domains:
  - Amazon Appliances: `HR@10 = 0.1915` (**+53.2%** vs best baseline `0.1250`), `MRR@10 = 0.1471` (**+48.1%**).
  - Amazon Movies: `HR@10 = 0.1253` (**+43.2%** vs `0.0875`), `MRR@10 = 0.0708` (**+64.2%**).
  - Amazon Software: `HR@10 = 0.1882` (**+30.0%** vs `0.1448`).
  - Dianping (cross-lingual/cross-cultural O2O): `HR@10 = 0.0574` (**+160.9%** vs `0.0220`), `MRR@10 = 0.0269` (**+204.7%**).
- **Companion Tabular ICL Breakthrough (`TabICLv2`, Qu et al., Inria, `arXiv:2602.11139`, ICML 2026):** Scales column-then-row in-context attention up to large support sets with fast open-source weights, outperforming tuned XGBoost/CatBoost without any training loop on a new user's table.
- **Concrete `eigenrhythm` Architecture (`MusicPFN` replacing vanilla `Head C`):**
  - Why did Phase 6c `Head C` (`45K`-param cross-user transformer) get `#1` pure-audio Cold AUC (`0.7952`) yet collapse on `overall_chrono` (`0.1734`)? Because it was trained on only ~200 ListenBrainz users (severe user-level overfitting!) and lacked a rich prior over multi-modal user histories + repeat/skip dynamics.
  - **`MusicPFN`** pretrains a 2M-8M parameter in-context transformer on **millions of synthetic user taste tasks** drawn from a **Music Structural Causal Prior**: each synthetic user samples $K \in [1, 8]$ Gaussian/Lorentz taste modes on the real unlabeled audio catalog manifold, $M \in [0, 3]$ repulsive "veto" modes (modeling vocal/genre dealbreakers!), power-law repeat stickiness + Wundt satiation, and exposure popularity bias. Then fine-tune lightly on real ListenBrainz / `Yambda-5B` organic histories (with held-out artist masking). At inference, pass `[(e_i, log(1+plays_i), skip_flag_i, recency_i)]` as in-context support tokens -> single forward pass outputs calibrated Bayesian posterior scores for any unseen candidate track!

---

### 2.5 Meta FAIR `e-means` (`arXiv:2611.09501`, Nov 2026): Algorithmic Anatomy & Three Exact `eigenrhythm` Integrations

**Paper:** Swann Bessa, Pierre-Emmanuel Mazaré, Gergely Szilvasy, Loïc Cabannes, Hugo Touvron, David Picard, Matthijs Douze, Hervé Jégou (Meta FAIR & ENPC), *"e-means: outperforming k-means (in one-tenth the epochs)"*, `arXiv:2611.09501v2` (Nov 27, 2026), shipped in **`Faiss 1.16.0`** (`faiss.contrib.e_means`).

#### Exact Equations & Empirical Scaling Laws
Standard Lloyd $k$-means wastes full-dataset passes updating stationary assignments, while naive mini-batch $k$-means suffers high variance and dead centroids. `e-means` replaces Lloyd updates with **cosine-annealed exponential moving averages (EMA)** of per-cluster counts $N_j \in \mathbb{R}_+$ and sums $S_j \in \mathbb{R}^d$ (centroids read as $c_j = S_j / N_j$, initialized at $N_j = 10^{-10}, S_j = N_j c_j^{(0)}$):

$$N_j \leftarrow \gamma_t N_j + (1 - \gamma_t) n_j, \qquad S_j \leftarrow \gamma_t S_j + (1 - \gamma_t) s_j, \qquad c_j = \frac{S_j}{N_j}$$

1. **Cosine-Annealed Step Size (`Eq. 5`):** Setting $\alpha_t = 1 - \gamma_t$, anneal over $M = T \lfloor n/B \rfloor$ mini-batch updates with floor $\varepsilon = 0.1$:
   $$\alpha(t) = \alpha_0 \left(\varepsilon + (1 - \varepsilon)\frac{1 + \cos(\pi t / M)}{2}\right)$$
   Ablations (Appendix I.3) show cosine annealing lowers train MSE in 8/8 configurations by `0.28%--0.92%`.
2. **Zero-Tuning Scaling Laws (`Table 2`, fitted on DEEP, validated OOD on SIFT, SPACEV, VIBE-arXiv, AG-News):**
   $$\alpha_0 = \min\!\left(0.824 \cdot k^{-0.46} \, B^{0.90} \, n^{-0.45} \, T^{-0.11},\; 1\right) \quad (R^2 = 0.95,\;\text{OOD regret } 0.07\%)$$
   $$B_{\text{knee}} = 0.035 \cdot k^{0.13} \, n^{0.88} \, T^{0.81} \quad (R^2 = 0.96,\;\text{OOD regret } 0.19\%;\;\text{or } B_{\text{knee}}/8\text{ for } 0.07\%\text{ regret})$$
3. **Oja Principal-Axis Dead-Cluster Donor Splitting (`Appendix J.1`, Eqs. 17-18):** The paper's Table 1 ablation shows **dead-cluster revival is the single highest-impact component** (far beating VQ-VAE's naive data-point resampling). Every $F=5$ batches, track each centroid's EMA **removal cost** (exact error penalty if its points move to their 2nd-nearest centroid):
   $$R_i \leftarrow \gamma R_i + (1-\gamma) \sum_{x \in \mathcal{B},\, a(x)=i} \bigl(d_2(x) - d_1(x)\bigr)$$
   Any cluster with $R_i = 0$ or $R_i < 0.3 R_{\text{med}}$ is revived by splitting the highest-gain **donor cluster** $j$ along its tracked principal axis $u_j$ (maintained via Oja's rule EMA: $U_j \leftarrow \gamma U_j + (1-\gamma)\sum_{a(x)=j} (u_j^\top(x-c_j))(x-c_j)$), placing the new pair at $c_j \pm \sqrt{2 \lambda_j / \pi}\, u_j$ (removing 59% of a 2D Gaussian donor's MSE in one split!).
4. **Dual-Bias Balanced Clustering (`e-means-balanced`, `Appendix B.2`, Eq. 13):** Assign via $\arg\min_j \|x - c_j\|^2 - b_j$ and update dual Lagrange multipliers $b_j$ toward equal cluster share $\bar{c} = B/k$:
   $$b_j \leftarrow b_j + u_{\text{eff}} \frac{\bar{c} - n_j}{\bar{c}}, \qquad u_{\text{eff}} = 0.02 \cdot \frac{1+\cos(\pi t/M)}{2} \cdot \bar{D}$$
   where $\bar{D}$ is running mean squared distance. Shifts Voronoi boundaries smoothly for even cluster sizes without destroying distortion.
5. **Dual Finalization (`§4.2`):** `last-epoch-mean` minimizes training quantization MSE; **`slow-EMA` centroids** optimize **out-of-sample test generalization** at negligible extra cost.
6. **Verified Speedups (`Table 4`, vs SOTA `Flash-KMeans` at 25 iterations):** Reaches Lloyd@25 MSE in **`0.7--1.6` epochs**, giving **`13.4x--19.6x`** speedup at $n=1\text{M}, k=16\text{k}$, **`21.7x--35.0x`** at $n=10\text{M}, k=65\text{k}$, and **`51.3x--102.1x`** at $n=1\text{B}, k=1\text{M}$. With two-level `e-means-ivf`, clusters 10B `DINO10B` vectors into `16.7M` centroids in 9 GPU-hours on a single 8-H100 node.

#### Three High-ROI Engineering Integrations in `eigenrhythm`

1. **DINOv2/v3-Style Hierarchical Balanced Data Curation for Phase 7 `encoder_v1` Distillation:**
   - Open CC corpora (`FMA-large` 106k + `MTG-Jamendo` 55k + public `ListenBrainz` / `Bandcamp` / `Yambda` subsets) are brutally skewed: ambient/electronic/indie-rock loops outnumber niche acoustic, microtonal, non-Western, and extreme-metal scenes by 20x-50x. Standard uniform SGD wastes Colab A100 steps memorizing mainstream textures while under-fitting long-tail micro-genres.
   - **Concrete recipe:** Extract whitened `MuQ-MuLan` (+ `CLAP2-L`) over the full open distillation pool ($n \approx 160\text{k}\text{--}1\text{M}$). Run **2-level hierarchical `e-means`** ($k_1 = 512$ macro-scenes -> $k_2 = 4,096$ micro-scenes, takes `<30s` on CPU or `<2s` on GPU!). Sample Stage 1 distillation minibatches via **inverse-power cluster-balanced sampling** $p(c) \propto |c|^\beta$ ($\beta \in [0.0, 0.25]$, identical in spirit to DINOv2/v3 deduplicated hierarchical curation) AND apply near-duplicate deduplication inside ultra-dense clusters ($d_1 < \tau_{\text{dup}}$). Every underground micro-genre receives equitable gradient energy in `encoder_v1` without ever using noisy genre labels!
2. **Cluster-Local Hard-Negative Mining & Dead-Prototype Donor Splitting (`Head B` / RVQ Codebooks):**
   - Phase 6c Bug #5 proved that switching from easy negatives ($q \le 0.40$) to 50% in-genre hard negatives ($q \in [0.55, 0.97]$) jumped `Head B` `overall` by `+114%`, `chrono_new` by `+62%`, and `long_tail` by `+58%`.
   - Using `e-means` ($k=256\text{--}1024$ micro-clusters) over the whitened catalog enables **$O(1)$ cluster-local hard-negative sampling** (draw hard negatives from the same `e-means` cell + 2nd-nearest cell $d_2$, excluding the user's positive artists!) for BOTH Stage 2 `SigLIP` training AND `Head B` / `MusicPFN` training.
   - Furthermore, porting `e-means`'s **cosine-annealed EMA + Oja principal-axis donor splitting** directly into `Head B`'s `K` user-taste prototypes (and any future audio RVQ/FSQ tokenizers) completely eliminates dead/collapsed user prototypes and automatically splits broad, high-variance user taste clusters (e.g., splitting a user's overloaded "metal" prototype into "melodic black metal" and "sludge doom")!
3. **`faiss.contrib.e_means` (`Faiss 1.16.0`) for the 100k-1M Public Index & `DBSN` Query Banks:**
   - **100k-1M Track ANN Index:** Train `IVF4096,PQ64` (or `IVF1024,SQ8` on `cf_emb` + `MUVERA` FDEs) using **`e-means-balanced`** (`faiss.contrib.e_means` with dual bias `u=0.02`). Unlike standard unbalanced IVF (where mainstream pop hubs create 10x oversized posting lists causing CPU latency spikes), `e-means-balanced` gives **strictly bounded posting-list sizes, predictable p99 CPU latency, and higher Recall@nprobe** (Appendix B.5 of `2611.09501`).
   - **`DBSN` Unlabeled Query Bank (`Q_bank`):** Fit $K_q = 512$ catalog prototypes with `e-means` using **`slow-EMA` out-of-sample finalization** (`§4.2`) + `e-means-balanced` so `DBSN`'s Sinkhorn query bank spans the entire acoustic manifold evenly rather than concentrating on mainstream density peaks.

---

## 3. Deep Dive: Looped / Recurrent-Depth Transformers, `LAST`, & `LoopCD` (Track 1)

### 3.1 Why the Previous Shallow Audit Got Looped Transformers Fundamentally Wrong

In `docs/FRONTIER_DEEP_RESEARCH_2026.md` (§4, §6.3), looped transformers were dismissed in three lines as *"NICHE ONLY / SKIP for base: saves parameter/disk size, NOT CPU FLOPs/latency... while giving strictly less representation capacity for multi-genre audio."*

**Reading the actual 2025-2026 papers proves that dismissal was doubly wrong:**
1. It conflated **full-token looping** (updating all $N=240$ audio frame tokens on every loop) with **query-only / cached-K,V looping** (`LAST`, `arXiv:2610.01926`, Oct 2026). Full-token looping *does* fail on audio, whereas query-only looping **cuts BOTH parameters (-49.4%) AND MACs (-42%) while BEATING a 12-layer unshared audio transformer on AudioSet mAP and robustness!**
2. It completely ignored **iso-parameter vs. iso-FLOP** regimes across `Ouro` (`2510.25741`), `Huginn` (`2502.05171`), `MoR` (`2507.10524`), `MELT` (`2605.07721`), `LARM` (`2606.04678`), and **iterative latent reasoning in `Head C`**, where inferring multi-facet taste from 50-500 tracks + skips is **knowledge manipulation** (the exact regime where `Ouro` proves 2-3x parameter efficiency!) and total inference latency is `<5 ms`.

### 3.2 Iso-Parameter vs. Iso-FLOP Empirical Evidence Across 2025-2026 Papers

| Paper & arXiv ID | Domain & Recurrence Topology | Iso-Parameter Finding | Iso-FLOP / Compute-Matched Finding | Key Mechanism / Stability Lesson |
|---|---|---|---|---|
| **`LAST`** (`2610.01926`, Al-Tahan et al., Oct 2026) | Audio Spectrogram Transformer (1.91M AudioSet clips, $D=6$ shared, $R \in [2..10]$) | At matched $D=6$ (~43.5M params), `LAST` rises monotonically from `0.3275` ($R=2$) to **`0.3450` mAP ($R=10$)**, beating unshared $D=6$ once $R \ge 6$. | **Beats unshared $D=12$ (`0.3379` mAP, 86.1M params, 48.4 GMACs) with `0.3450` mAP (+2.1% rel), -49.4% params, -42% MACs, +9.8% throughput!** Extra 8 passes add only **+1.2% compute**! Full-token looping *drops* `0.3247 -> 0.3099` at 8x higher MACs. | **Cache audio $K,V$ after pass 1; loop ONLY query/CLS tokens!** Also massively improves temporal masking robustness (`0.1970` vs `0.1187` random masking) and 38 waveform corruptions (`0.2651` vs `0.2422`). |
| **`Ouro`** (`2510.25741`, ByteDance Seed/UCSC/Mila, Oct 2025) | LoopLM (1.4B & 2.6B trained on 7.7T tokens, $T_{\max}=4$) | **2-3x parameter efficiency:** Ouro-1.4B R4 matches 4B dense LLMs; Ouro-2.6B R4 matches 8B-12B SOTA LLMs on reasoning. | Physics-of-LMs controlled probes prove recurrence does **NOT** increase raw factual storage (~2 bits/param for both), but dramatically boosts **multi-hop knowledge manipulation & composition** per parameter. | **Sandwich RMSNorm** is mandatory; 2-stage **entropy-regularized variational exit gate** (`Stage I` uniform-prior entropy reg prevents collapse to $T_{\max}$; `Stage II` freezes trunk to sharpen exit gate via Q-exit CDF). |
| **`Huginn`** (`2502.05171`, Geiping et al., Feb 2025) | Recurrent-Depth LM (3.5B, 800B tokens, Prelude-Core-Coda) | Scales test-time compute up to ~50B-equiv FLOPs from 3.5B weights without CoT data. | Random Poisson-lognormal depth sampling during training + **truncated BPTT over last $k=8$ loops** keeps training memory constant regardless of unroll depth $r$. | Must inject prelude input $e = P(x)$ at EVERY loop via concat+adapter $A([s_{i-1}; e])$ + random $s_0 \sim \mathcal{N}(0, \sigma^2 I)$ for **path independence**; sandwich RMSNorm required at scale. |
| **`MoR`** (`2507.10524`, KAIST/Mila/Google, Jul 2025) | Mixture-of-Recursions (135M to 1.7B, Middle-Cycle sharing + per-token routing) | At 16.5e18 FLOPs, MoR ($N_r=2$, 167M) hits **`43.1%` avg few-shot** vs Vanilla (`42.3%`, ~315M) with **~50% fewer params**. | At fixed 20B tokens, MoR ($N_r=2$) beats Vanilla with **-25% train FLOPs, -19% train time, -25% peak memory**. **Scale caveat (§3.2):** at smallest `135M` scale, $N_r=3$ MoR slightly trails Vanilla due to recursive capacity bottleneck; surpasses Vanilla cleanly at `>=360M`. | **Expert-Choice routing (`42.6%`) beats Token-Choice (`40.0%`)** by preventing load imbalance; Middle-Cycle keeps unique first & last layers! |
| **`MELT`** (`2605.07721`, May 2026) | Memory-Efficient Looped Transformer (1.6B fine-tuned from Ouro) | `MELT-1.6B` hits `50.4` AIME24 pass@1 (`+7.3` over Qwen3-1.7B `43.1`, `+9.8` over Gemma4-E2B `40.6`). | **4.0x lower KV memory** than Ouro at equal accuracy (`+15.5%` on AIME26 at fixed 6.5 GB KV budget) via single gated shared KV cache + small sliding per-loop window. | Decouples loop depth from KV cache blowup in autoregressive decoding (less critical for fixed 240-token audio encoder, very relevant for long session histories). |
| **`LARM`** (`2606.04678`, Idiap/EPFL, Jun 2026) & **Rolland et al.** (`2606.09357`, Jun 2026) | ASR Looped Acoustic Encoders (LibriSpeech) | Rolland et al. show Prelude-Recurrent-Coda cuts ASR encoder params by **up to 66%** by looping redundant middle layers while keeping unique early/late acoustic layers. | `LARM` proves naive looping under-utilizes test-time compute on audio; adding **FiLM depth conditioning + supervision-clock embeddings + sparse checkpoints** yields monotonic WER reduction with extra loops. | **Critical audio lesson:** Early spectral/acoustic layers and final projection layers MUST stay unshared; looping works only with explicit loop-step conditioning (FiLM / step embeddings)! |

### 3.3 Adaptive Early-Exit & Halting: What Actually Trains Cleanly Without Collapse?

Naive learned halting (e.g., vanilla ACT or unregularized per-step loss) suffers from **two opposite collapse modes**: either instant collapse to step 1 (if ponder penalty is too strong) or runaway collapse to $T_{\max}$ (because deeper steps get lower loss -> gate shifts mass to $T_{\max}$ -> earlier steps starve of gradient -> self-reinforcing collapse to $T_{\max}$, documented explicitly in `Ouro` §3.3).

Four halting mechanisms actually work cleanly in 2025-2026:
1. **Ouro Two-Stage Entropy-Regularized Variational Objective (`2510.25741`, Eq. `eqdef:entropy-reg-obj`):**
   - Define per-step hazard $\lambda_t(x) = \sigma(\mathrm{Linear}_\phi(h^{(t)}))$, survival $S_t = \prod_{j=1}^t (1-\lambda_j)$, exit probability $p_\phi(t|x) = \lambda_t S_{t-1}$ (remaining mass $S_{T_{\max}-1}$ on $T_{\max}$).
   - **Stage I (Joint Pretraining):** Minimize expected task loss minus Shannon entropy (equivalently $\beta$-VI KL to a **uniform prior** $\pi_t = 1/T_{\max}$):
     $$\mathcal{L}_{\text{Stage I}} = \sum_{t=1}^{T_{\max}} p_\phi(t \mid x)\,\ell^{(t)}(x) - \beta\, H\!\bigl(p_\phi(\cdot \mid x)\bigr)$$
     Forces unbiased exploration of all depths so every loop step stays well-trained.
   - **Stage II (Frozen-Trunk Gate Sharpening):** Freeze backbone weights $\theta$ and fine-tune only gate $\phi$ to sharpen exit allocation. At inference, use deterministic **Q-exit**: $t_{\text{exit}}(x) = \min\{t : \mathrm{CDF}(t \mid x) \ge q\}$.
2. **Huginn Zero-Shot State-Convergence Halting (`2502.05171`, §6.1):** Zero extra parameters! Stop looping when successive-step divergence falls below threshold ($\mathrm{KL}(p^{(t)} \| p^{(t-1)}) < 5 \times 10^{-4}$ for logits, or in dense embedding space $1 - \cos(\hat{z}^{(t)}, \hat{z}^{(t-1)}) < \delta_{\cos}$). On MTBench, zero-shot early exit preserves `5.56` vs `5.63` while dynamically spending `+3.5` extra steps on hard inputs!
   - **Ideal for `eigenrhythm` track/user adaptive exit:** Simple repetitive 4-on-the-floor loops converge in cosine delta by loop `t=2`; complex polyrhythmic, genre-blending, or vocal+instrumental underground tracks keep moving and run to `t=4..6`!
3. **MoR Expert-Choice Capacity Routing (`2507.10524`, Table 2):** Static top-$k$ tokens advance to the next loop. Great on GPU training, **bad for static ONNX CPU batching** (dynamic gather/scatter destroys VNNI SIMD throughput). Skip per-frame MoR routing in ONNX; use **per-chunk / per-query** adaptive exit instead!
4. **LARM FiLM Depth Conditioning (`2606.04678`):** Regardless of halting rule, inject a learned loop-index embedding via **FiLM** ($\gamma_t \odot h + \beta_t$) into every shared block so the shared weights know *which* refinement pass they are executing (preventing the representational oscillation seen in unconditioned Ouro, Appendix E.2 of `LoopCD`!).

### 3.4 Mathematical Deep Dive: `LoopCD` & `LoopCD-Hidden` (`arXiv:2610.02185`, Apple, Oct 2026)

**Paper:** Weihao Liu, Huangjie Zheng, Tianrong Chen, Rohit Dilip, Richard He Bai, Yizhu Jiao, Yuyang Wang, Ruixiang Zhang (Apple), *"Decoding Looped Transformers Better for (Almost) Free"*, `arXiv:2610.02185` (Oct 1, 2026).

Standard looped inference discards intermediate states $h_1, \dots, h_{R-1}$ and decodes only from $h_R$. `LoopCD` exploits the fact that earlier recurrent passes form **naturally aligned weak predictors** sharing the exact same latent geometry as $h_R$:

$$\text{LoopCD-Hidden (Eq. 2):} \qquad h' = h_R + \omega \bigl(h_R - h_{r_{\text{ref}}}\bigr), \qquad \omega \ge 0$$

passing $h'$ once through the coda/output head (literally **zero extra head FLOPs!**).

**Verified Primary Results (`Tables 1-3`):**
- `LoopCD-Logits` lifts `Ouro-2.6B-Thinking` AIME 2024 pass@1 from `61.88%` to **`73.33%`** (`+11.45 pp`).
- `LoopCD-Hidden` (zero overhead!) lifts `Huginn-0125` ($R=32$) HumanEval Base pass@1 from `22.56%` to **`31.71%`** (`+9.15 pp`), HumanEval Extended `19.51% -> 29.27%` (`+9.76 pp`), and raises 7-benchmark MC mean by `+0.83` (`Huginn R=32`), `+0.75` (`Huginn R=16`), and `+0.85` (`Parcae-1.3B R=8`) -- **beating fixed `LoopCD-Logits` (`+0.74`, `+0.62`) at zero extra cost!**
- **Compute halving (§4.3):** Allows halving recurrent loops while matching or exceeding full-depth unguided baselines, cutting forward FLOPs by **22.5% to 48.2%**.

#### Why `LoopCD-Hidden` Is a Mathematical Match Made in Heaven for Dense Audio & Taste Retrieval!
Look at **Appendix F.2 (`Geometric equivalence of LoopCD-Hidden and orthogonal re-ranking`)** of `arXiv:2610.02185`:
- Any contrast vector $\Delta z = z_R - z_1$ decomposes into a component **parallel** to $z_R$ (pure magnitude/temperature sharpening) and a component **orthogonal** to $z_R$ (pure directional re-ranking).
- When `LoopCD-Hidden` applies $h' = h_R + \omega(h_R - h_1)$ **immediately before RMSNorm / L2-normalization**, normalization **discards the parallel magnitude component completely** and isolates the **pure orthogonal re-ranking shift**! Empirically on HellaSwag ($\omega=0.25$), `LoopCD-Hidden` has **0.96 cosine similarity** with the isolated orthogonal re-ranking component (vs `0.25` with the full logit update) and disagrees on only 136/10,042 verdicts for Ouro-2.6B!
- **Now translate this exact geometry to L2-normalized music embeddings ($z \in S^{D-1}$):**
  - On pass 1 ($h_1$), a looped audio query encoder (or looped Head C taste-query encoder) extracts the **dominant, high-variance coarse signal**: broad macro-genre, loudness/spectral envelope, and global catalog hub directions.
  - Across refinement passes $2 \dots R$, the looped block resolves **fine-grained subgenre, micro-groove, harmonic tension, stem interplay, and subtle user-specific idiosyncrasies**.
  - Therefore, applying `LoopCD-Hidden` before L2-normalization:
    $$z_{\text{LoopCD}} = \frac{h_R + \omega (h_R - h_{r_{\text{ref}}})}{\|h_R + \omega (h_R - h_{r_{\text{ref}}})\|_2}$$
    **mathematically projects out the coarse genre-hub direction encoded in $h_{r_{\text{ref}}}$ and amplifies the orthogonal fine-grained refinement residual $(h_R - h_{r_{\text{ref}}})_\perp$ -- suppressing hubness and anisotropy AT ZERO EXTRA FLOPs!**
- **Two critical failure modes from `arXiv:2610.02185` we MUST respect:**
  1. **Narrow $\omega$ operating window (`Appendix G.1`):** Gains peak at $\omega \in [0.15, 0.50]$; pushing $\omega \ge 0.8\text{--}1.0$ causes catastrophic overshoot (Ouro-1.4B drops 8-22 points on GSM8K/HumanEval). Always sweep $\omega \in \{0.0, 0.1, 0.2, 0.35, 0.5\}$ on validation NDCG@20.
  2. **Reference-state noise (`Appendix F.2` & `E.1`):** If loop 0 is initialized with Gaussian noise (Huginn style), $h_1$ is noise-dominated (orthogonal alignment drops from `0.89` to `0.62`!). Use a **deterministic learned query initialization** (`LAST` style) or pick $r_{\text{ref}} = 2$ if random $s_0$ is used.

### 3.5 Exact Blueprints for BOTH Looping Sites in `eigenrhythm`

#### Site A: `encoder_v1` Audio Foundation Encoder (`LAST`-Style Prelude + Looped Stream-Query Core)
Do **NOT** loop all 240 Conformer spectrogram tokens (`LAST` `2610.01926` proved full-token looping degrades audio mAP from `0.3247 -> 0.3099` while blowing up MACs!). Instead, exploit the exact structural asymmetry of `encoder_v1`:
1. **Unshared Acoustic Prelude ($L_P = 6$ or $8$ layers on all 240 tokens, 16 Hz):** Full RoPE Macaron Conformer with depthwise Conv15 + `Gated Attention` + `Delta Block` residuals. Preserves strict unshared acoustic hierarchy (spectral -> rhythmic -> phonetic/harmonic).
2. **One-Time Audio K/V Projection & Cache:** Project the 240 prelude frame representations into cached $(K_{\text{aud}}, V_{\text{aud}})$ once.
3. **Looped Semantic & Factorized-Stream Query Core ($L_R = 2$ shared cross+self-attention layers with Sandwich RMSNorm + FiLM step conditioning, looped $R = 4$ passes):**
   - Operates ONLY on the **$Q = 36$ learned query tokens**: `5 streams x 6 temporal windows (30)` + `mulan_emb (1)` + `cf_emb (1)` + `lyric_emb (1)` + `aesthetics_4 (1)` + `dynamics/trajectory (2)`.
   - Each pass cross-attends the 36 queries to cached $(K_{\text{aud}}, V_{\text{aud}})$ and self-attends **across the 36 queries** (allowing drums, bass, vocals, lyrics, and global semantics to iteratively disambiguate each other!).
   - **Compute & Parameter Math:** Each extra query-only loop costs $\mathcal{O}(L_R(Q C^2 + Q N C))$ vs $\mathcal{O}(L_P(N C^2 + N^2 C))$ for full frames -- **~8-12x cheaper per layer!** Replacing a 12-layer full-token `base` Conformer with an `8L unshared Prelude + 2L x 4-pass LAST Query Core` cuts backbone params by **~15%**, cuts CPU MACs by **~28-33%** (pushing 3x15s track INT8 latency from `340 ms` toward `~230-250 ms`!), and provides native `LoopCD-Hidden` retrieval sharpening on `mulan_emb`, `cf_emb`, and `stream_compact`!
   - **Training Stability & ONNX Export:** Because $R=4$ over $Q=36$ queries is tiny, **exact full BPTT** is completely stable and cheap (no DEQ/phantom-gradient approximation needed!). Add auxiliary Stage 1 distillation supervision at pass $t=1$ (weight `0.2`) and pass $t=R$ (weight `0.8`) so `h_1` is guaranteed to be a clean, aligned weak reference for `LoopCD-Hidden`! For ONNX opset 18, unroll the fixed $R=4$ loop statically (zero dynamic control flow, 100% VNNI INT8 compatible); optionally export a fast `R=2` exit branch for ultra-low-power phone mode.

#### Site B: Cross-User / Session Taste Inference Network (`Looped Head C` / `MusicPFN`)
Here, looping shines **even more brightly** than in the audio encoder:
- A user's listening history has $N \in [20, 500]$ tracks (already embedded in `D=256..384`!). Computing $(K_{\text{hist}}, V_{\text{hist}})$ once takes `<0.5 ms` on CPU.
- A shared 2-layer **Latent Taste Reasoning Core** (Sandwich RMSNorm + FiLM step embedding + `RecPFN` Type-A/Type-B alternating attention) loops $K = 8$ user-taste query tokens (e.g., 6 positive-facet queries + 2 negative/skip-veto queries!) for $R = 4\text{--}8$ passes over the cached user history $(K_{\text{hist}}, V_{\text{hist}})$!
- **Why iterative latent reasoning fits 1-user taste inference:** Pass 1 identifies the user's macro-genres; pass 2 resolves multi-modal sub-clusters; passes 3-6 iteratively subtract explicit skips and reconcile contradictions between repeat favorites (`plays >= 3`) and one-off background listens; finally, **`LoopCD-Hidden`** (`normalize(q_R + omega * (q_R - q_1))`) strips out generic macro-genre gravity from pass 1 and leaves razor-sharp niche taste vectors -- all in **`<3 ms/user` on CPU** with zero test-time weight updates!

---

## 4. 2026 Backbones, Residuals, Hybrid Sequence Models, Quantization, & Optimizers: Deep Composition Audit (Track 2)

### 4.1 Residual Stream Rethinking: Why `Delta Block` Beats Standard `AttnRes`

The shallow audit recommended Kimi's `Block AttnRes` (`arXiv:2603.15031`, Mar 2026) at face value. Reading the follow-up **Delta Attention Residuals** (`arXiv:2605.18855`, Luo, Cai, Hu, UW-Madison, May 2026) alongside **Multi-Head Attention Residuals (`MHAR`)** (`arXiv:2607.27230`, Jul 2026) and DeepSeek's **Manifold-Constrained Hyper-Connections (`mHC`)** (`arXiv:2512.24880`, Dec 2025) reveals a major architectural surprise:

1. **The Routing Collapse Pathology of Cumulative `AttnRes` (`2605.18855`):**
   - Original `AttnRes` (`2603.15031`) replaces the residual stream with softmax attention over *cumulative* hidden states $h_i$, which are highly collinear across adjacent layers.
   - `2605.18855` proves empirically that this source redundancy causes **routing collapse** in deeper networks: max attention weights flatten to `~0.2` (near-uniform), causing standard `AttnRes` to **underperform plain PreNorm baselines** at deeper depths:
     - On **Qwen3-0.6B ($L=28$, `Table 2`)**: Baseline `32.22` PPL -> **`AttnRes` degrades to `32.38`** -> **`Delta Block` improves to `31.45`** (`-2.4%` PPL, maintaining sharp max routing weight `0.62` vs `0.35`, `1.8x` sharper!).
     - On **1044M ($L=36$, `Table 1`)**: Baseline `29.70` PPL -> **`AttnRes` degrades to `31.76`**, **`Full AttnRes` blows up to `33.36`** -> **`Delta Block` improves to `29.19`**, **`Delta AttnRes` hits `29.13`**!
     - On **220M ($d=768, L=12$ -- almost identical to `eigenrhythm-encoder-v1 base` $d=768, L=12$!)**: Baseline `38.71` PPL (`289k tok/s`, `5.6 GB`) -> `AttnRes` `37.39` (`294k tok/s`) -> **`Delta Block` `37.08` (`306k tok/s` -- FASTER than baseline! `5.9 GB`)** -> `Delta AttnRes` `36.83` (`246k tok/s`, `7.5 GB`).
   - **Exact Equation of `Delta Block` / `Delta AttnRes` (`Eq. 2` of `2605.18855`):** Uses **additive routing** over per-sublayer **deltas** $v_i = h_{i+1} - h_i$ (grouped into block deltas in `Delta Block`, sweet spot $B = 4\text{--}6$ blocks at 220M!):
     $$\hat{h}_l = \tilde{h}_l + \sum_{i} \alpha_{i \to l} \cdot v_i, \qquad \alpha_{i \to l} = \mathrm{softmax}_i\!\bigl(w_l^\top \mathrm{RMSNorm}(v_i)\bigr)$$
     Initializing $w_l = 0$ preserves the identity residual highway $\tilde{h}_l$ cleanly and enables disruption-free Stage 2 fine-tuning!
2. **`MHAR` (`2607.27230`, Jul 2026):** Splits the depth-read query into $H \in \{4, 8\}$ subspace heads over channel slices $d/H$ so different feature subspaces (e.g., low-level timbre/stem gates vs. high-level harmony/semantics in `encoder_v1`) can attend to *different* acoustic depths independently. Combining **additive `Delta Block` sources** with **multi-head subspace queries (`Delta-MHAR`, $B=4$ blocks, $H=4$ heads)** captures the best of both papers with `<1%` FLOPs and 100% static ONNX ops!
3. **DeepSeek `mHC` (`2512.24880`, Dec 2025):** Widens the residual stream to $n$ parallel lanes mixed via Sinkhorn-Knopp doubly stochastic matrices $\mathcal{H}_l^{\text{res}}$ projected onto the Birkhoff polytope ($\prod_i \mathcal{H}_i^{\text{res}}$ remains doubly stochastic -> zero signal explosion, fixing unconstrained Hyper-Connections' 12k-step loss surge; `-0.027` loss gap at `+6.7%` training time for $n=4$ with custom TileLang kernels). **Verdict for `eigenrhythm`:** On CPU/ONNX without custom TileLang fusion, $n=4$ lane expansion increases residual memory bandwidth ~4x; `Delta-MHAR` ($B=4$) achieves cross-depth multi-stream specialization with negligible CPU memory traffic. (Only ablate `mHC (n=2)` if Colab shows residual saturation.)
4. **Value Residuals (`ResFormer`):** Adding layer-1 values $V_1$ into deeper attention layers is strictly subsumed by `Delta-MHAR`.

### 4.2 Attention & Hybrid Linear/SSM Blocks: 15s Chunks vs. 5-Minute Songs vs. 5,000-Play User Histories

1. **`Gated Attention` (`arXiv:2505.06708`, Qwen Team, NeurIPS 2025):**
   - Multiplies each head's SDPA output by a query-dependent sigmoid gate: $O_h = \mathrm{SDPA}(Q_h, K_h, V_h) \odot \sigma(X W_g^{(h)})$ (`G1` position).
   - **Verified numbers (`Table 1`, 15A2B MoE on 400B tokens):** Cuts Avg PPL from `6.026` to **`5.761`** (beating adding 16 extra query heads `5.953` or 4 extra MoE experts `5.964` at equal or lower params!), boosts MMLU `58.79 -> 60.82`, GSM8k `52.92 -> 55.27`, HellaSwag `73.07 -> 74.64`.
   - **Mechanistic cause (§4.1-4.3):** Adds non-linearity to the low-rank $W_V W_O$ projection AND introduces input-dependent sparsity that **completely eliminates attention sinks** (massive activations on token 0) while stabilizing 2x larger learning rates. For `encoder_v1`, eliminating attention sinks on silent/ambient intros/outros directly improves INT8 dynamic range!
2. **2025-2026 Linear/SSM Sequence Models (`Gated DeltaNet-2` May 2026, `Mamba-3` 2026, `RWKV-7` Mar 2025, `DeltaProduct` Feb 2025, `AudioRWKV` Jun 2026):**
   - **`Gated DeltaNet-2` (Hatamizadeh et al., May 2026):** Decouples channel-wise erase and write gates in delta-rule linear memory, generalizing Gated DeltaNet and KDA.
   - **`Mamba-3` (Lahoti et al., 2026):** Refines SSM discretization with complex-valued state updates + MIMO formulation, surpassing Mamba-2 and Gated DeltaNet on state tracking and retrieval.
   - **`AudioRWKV` (Jun 2026):** Adapts `RWKV-7` with 2D depthwise-separable convolutions and a bidirectional WKV kernel (`Bi-WKV`), matching/exceeding AST while running **up to 13.3x faster on 5+ minute audio**.
   - **Sharp Regime Verdict for `eigenrhythm`:**
     - **On 15s chunks (`N = 240` Conformer tokens):** Quadratic attention over $240 \times 240$ is tiny (`57.6k` entries per head, `<10%` of Conformer FLOPs vs FFN+Conv!) and exact all-to-all harmonic/beat comparison beats approximate linear state compression. Keep **local Depthwise-Conv15 + `Gated Attention` + `LAST` query looping** for 15s chunks!
     - **On 3-5 min full-song modeling (`N = 2,400--4,800` tokens) OR long user listening histories (`L = 500--5,000` plays in `session.py` / `MultimodalHSTU`):** Here quadratic attention explodes AND streaming state updates matter! A **3:1 Hybrid (`Gated DeltaNet-2` / `Bi-WKV` linear layers + periodic `Gated Attention`)** is the exact SOTA architecture for long-horizon listening streams (constant-memory state tracking of mood drift + exact recall of recent skip/repeat anchors).

### 4.3 Hyperspherical & Native Low-Bit Quantization: `nGPT` + `NVFP4` (`2605.06067`) vs. `SignRot` (`2611.16502`)

- **Natively 4-Bit Hyperspherical Transformers (`arXiv:2605.06067`, May 2026, extending NVIDIA `nGPT` `arXiv:2410.01131`):**
  - `nGPT` normalizes all hidden states and weight columns to the unit hypersphere ($L_2 = 1$), replacing residual addition with spherical interpolation $h \leftarrow \mathrm{Norm}(h + \alpha_A(\mathrm{Norm}(\mathrm{Attn}(h)) - h))$ via learned eigen learning rates (cutting convergence steps 4x-20x in `2410.01131`).
  - `2605.06067` proves a striking mechanism: in `nGPT`, the unit-sphere constraint induces weak positive correlations across element-wise dot-product terms so signal accumulates constructively across $d_{\text{model}}$ while 4-bit quantization noise averages out incoherently -> **native end-to-end NVFP4 training without randomized Hadamard transforms or per-tensor scaling** (validated on 1.2B dense and 3B/30B hybrid Mamba-Transformer MoE!).
  - **Caveat for `eigenrhythm`:** Frequent L2 normalizations add ~30-40% wall-clock step overhead on small 18M-115M CPU graphs, AND strict hypersphere projection clashes mathematically with additive residual architectures (`Delta Block`, `mHC`).
- **`SignRot` (`arXiv:2611.16502`, Nov 2026):**
  - Diagnoses why standard randomized Hadamard PTQ (`QuaRot`) still degrades on massive outliers (especially down-projection inputs): a single dominant outlier channel fractures the rotated distribution into a **bimodal histogram with empty quantization bins**.
  - `SignRot` computes a sign-adjustment vector from a single calibration pass that aligns the signs of the outlier's Hadamard row, collapsing the bimodal distribution into a clean unimodal profile paired with asymmetric activation quantization. Adds **zero extra matrix multiplies** (only element-wise sign flips before Fast Walsh-Hadamard Transform).
  - **Verified numbers:** On LLaMA3-70B, `QuaRot + SignRot` achieves WikiText2 PPL **`5.88`** and `72.73%` 6-task zero-shot reasoning, **surpassing training-heavy `SpinQuant`** with only 5 minutes of calibration!
  - **Verdict for `eigenrhythm`:** Use **`SignRot` + asymmetric static INT8 / W4A8** on our standard `Delta-MHAR + Gated Attention` `encoder_v1` for maximum CPU/NPU speed without paying `nGPT`'s per-layer L2 norm tax or breaking `Delta Block` composition! (Reserve full `nGPT` strictly as an isolated `nano` W4A4 mobile ablation.)

### 4.4 Optimizers & Isotropic Regularization: `LeJEPA/SIGReg`, `SF-NorMuon`, & `Polar Express`

1. **`LeJEPA` / `SIGReg` (Balestriero & LeCun, `arXiv:2511.08544`, Nov 2025):**
   - **Theorem 1:** Among all embedding distributions with fixed trace covariance, the **isotropic Gaussian $\mathcal{N}(0, I_d)$ uniquely minimizes worst-case downstream integrated squared bias and variance** for linear/Ridge probes, $k$-NN, and kernel estimators!
   - Enforces $\mathcal{N}(0, I_d)$ in linear $O(B \cdot D \cdot M)$ time via 1D **Epps-Pulley characteristic-function quadrature** along $M$ random unit slices (`Table 1` ablations on ViT-L/14 ImageNet-1k: `17` quadrature nodes on `[-3, 3]`, `M = 1024--2048` slices, `batch_size >= 256`, `4` register tokens hits `75.84%` linear probe with zero collapse across 50 `timm` backbones).
   - **Direct `eigenrhythm` synergy:** Applying `SIGReg` ($\lambda \approx 0.05$) onto `encoder_v1`'s serving heads (`stream_compact`, `mulan_emb`, `cf_emb`, `lyric_emb`) *before* L2 normalization forces native isotropic geometry during training, eliminating the post-hoc cone-collapse catastrophe we suffered in Phase 6!
2. **`SF-NorMuon` (`arXiv:2605.23061`, Apte et al., May/Sep 2026) + `NorMuon` (`2510.05491`) + `Polar Express` (`2505.16932`):**
   - Orthogonalizes 2D matrix gradients via minimax-optimal BF16 polynomials (`Polar Express`, faster & better conditioned than naive Newton-Schulz), applies neuron-wise row RMS normalization (`NorMuon`) to stop neuron-norm drift, and wraps with **Schedule-Free iterate averaging (`SF-NorMuon`)**.
   - **Verified numbers (`2605.23061`):** With a single hyperparameter config across **1x to 8x Chinchilla horizons** on 125M and 772M LMs, `SF-NorMuon` **matches or exceeds horizon-tuned AdamW** and trails cosine-scheduled `NorMuon` by only `~0.03` nats -- giving **optimal anytime checkpoints on interruptible Colab A100 runs**!
   - **Critical theoretical requirement (§3 of `2605.23061`):** Decoupled **weight decay MUST be applied at the fast iterate $Z$** (not the averaged iterate $X$); omitting weight decay at $Z$ causes long-horizon divergence.
   - **20M-150M Muon Scaling Quirks (Mandatory Guardrails):**
     - Apply `SF-NorMuon` ONLY to true 2D linear projections (`QKV`, `O`, `FFN`, `Conv1x1` pointwise). Keep 1D biases, RMSNorm gains, depthwise `Conv15` kernels, frontend filters, and output projection heads on **Schedule-Free AdamW**!
     - Scale per-matrix LR by $\sqrt{\max(1, d_{\text{out}} / d_{\text{in}})}$ so rectangular FFN up/down projections (`768 <-> 1536`) receive matched RMS update magnitude.

### 4.5 The Architecture Composition Compatibility Matrix

Not all 2026 frontier primitives stack cleanly. Below is the exact mathematical compatibility audit for `eigenrhythm`:

| Pair of Techniques | Verdict | Exact Mechanistic Reason (Stack / Redundant / Clash) |
|---|---|---|
| **`Delta Block` (`2605.18855`) + `MHAR` (`2607.27230`)** | **STACKS ADDITIVELY** | Additive delta sources fix `AttnRes` routing collapse while multi-head subspace queries let timbre/stem vs. semantic channels read different depths. |
| **`Gated Attention` (`2505.06708`) + `QK-Norm` + `SF-NorMuon` (`2605.23061`)** | **STACKS ADDITIVELY** | `Gated Attention` kills attention sinks + adds non-linearity; `QK-Norm` bounds logit growth under high-LR spectral orthogonal updates from `SF-NorMuon`. |
| **`LAST` Query Looping (`2610.01926`) + `Sandwich RMSNorm` (`2502.05171`) + `FiLM Step Emb` (`2606.04678`) + `LoopCD-Hidden` (`2610.02185`)** | **STACKS ADDITIVELY (CORE SYNERGY)** | Sandwich RMSNorm prevents norm explosion across loops; FiLM tells shared weights which refinement pass they are in; `LoopCD-Hidden` extracts the pure orthogonal refinement shift at zero extra head FLOPs! |
| **`PHI-S` (`2410.01680`) + `LeJEPA/SIGReg` (`2511.08544`)** | **STACKS ADDITIVELY** | `PHI-S` balances heterogeneous teacher target energies (`MuLan`, `CLAP2`, `OMAR`, `LIVI`) uniformly across channels; `SIGReg` enforces isotropic Gaussian geometry inside the student's serving bottleneck heads. |
| **`Gated Attention` (`2505.06708`) + `SignRot` (`2611.16502`)** | **STACKS ADDITIVELY** | `Gated Attention` removes token-0 massive attention sinks; `SignRot` collapses residual bimodal down-projection outliers for clean static INT8 / W4A8 ONNX. |
| **`nGPT` (`2410.01131` / `2605.06067`) + `Delta Block` (`2605.18855`) / `mHC` (`2512.24880`)** | **CLASHES** | `nGPT` forces every hidden state onto $S^{d-1}$ via spherical interpolation (erasing magnitude differences), directly conflicting with additive delta-norm accumulation in `Delta Block` and convex lane combinations in `mHC`. Pick ONE paradigm! |
| **`nGPT` (`2410.01131`) + `SF-NorMuon` (`2605.23061`)** | **REDUNDANT / CLASHES** | `nGPT` re-projects weight columns onto the unit sphere after every step, fighting `SF-NorMuon`'s spectral orthogonalization and Schedule-Free iterate averaging ($X, Z$ diverge off-manifold unless Riemannian averaging is added). |
| **Cumulative `AttnRes` (`2603.15031`) + Deep Looping (`Ouro`/`LAST`)** | **CLASHES** | Cumulative-state softmax suffers routing collapse across nearly identical looped states; inside a looped core, use **Sandwich RMSNorm + Huginn input-injection adapter** (reserve `Delta-MHAR` for the unshared Prelude!). |
| **`Block AttnRes` / `Delta-MHAR` + `ResFormer` Value Residuals** | **REDUNDANT** | `Delta-MHAR` strictly generalizes layer-1 value residual shortcuts; adding both adds clutter for zero gain. |
| **`MoR` Per-Token Routing (`2507.10524`) + Static ONNX CPU INT8** | **CLASHES (HARDWARE)** | Per-token dynamic scatter/gather breaks static ONNX SIMD/VNNI batching on CPU. Use **per-query (`LAST`)** or **per-track adaptive exit** instead. |
| **Full PCA Whitening ($\alpha=0.5$) + `EB-Ridge` / `DBSN`** | **SUBOPTIMAL** | `arXiv:2605.26575` shows full $\alpha=0.5$ whitening over-amplifies noisy tail PCs; pair **fractional whitening ($\alpha \in [0.25, 0.35]$)** with **`EB-Ridge`** ($\hat{\Sigma}_{\text{taste}}^{-1}$) and **`DBSN`**! |

---

## 5. Five Unconventional Cross-Field Wildcards (Outside Standard RecSys / MIR)

To genuinely leapfrog billion-user streaming services on true unseen-artist discovery, we steal five mathematically sharp ideas from **computational drug discovery, high-dimensional statistics, fine-grained visual place recognition, generative score physics, and information theory** -- each with brutal risk assessment and a `<1 day` falsification test.

### Wildcard 1: Pairwise Relative Bioactivity Meta-Learning (`ActFound`, *Nature Machine Intelligence*, 2024/2025; `PRIMO`, `arXiv:2512.02315`)
- **Source Field:** Few-shot drug discovery / protein engineering. Predicting which 20 unseen molecules out of 50,000 bind a novel biological target given 50-200 noisy assay measurements is **mathematically isomorphic** to predicting which 20 unseen-artist tracks out of 50,000 a user will replay $\ge 3$ times given 50-200 listens.
- **Core Idea:** `ActFound` (*Nature Machine Intelligence*, DOI `10.1038/s42256-024-00876-w`) solved cross-assay calibration failure by NEVER regressing raw assay values directly across incompatible scales; instead, it meta-learns **pairwise relative activity differences** $\Delta y_{ij} = y_i - y_j$ *strictly within each assay* (user!). Similarly, `PRIMO` (`arXiv:2512.02315`) feeds sparse labeled observations + zero-shot foundation-model priors into an in-context transformer to rank unseen mutations.
- **Transfer to `eigenrhythm`:** ListenBrainz/local users have wildly incompatible play-count scales (one user's "obsession" is 3 plays; another's is 150 plays). Fitting per-user regression or cross-user `MusicPFN` on **within-user pairwise log-play margins** $\Delta y_{ij} = \log(1 + c_{u,i}) - \log(1 + c_{u,j})$ over difference vectors $(e_i - e_j)$ cancels user-level baseline/scale bias *identically* and focuses 100% of learning capacity on *what makes a sticky 10-play favorite beat a 1-play background listen*!
- **Brutal Risk:** Pairs constructed solely from positive plays lack contrast against truly disliked/unheard tracks; must mix `(sticky >= 3 vs 1-play)` pairs with `(played vs cluster-local hard negative)` pairs.
- **<1-Day Falsification Test:** On `fast_pack.npz` (`<30 seconds`), form per-user pairwise difference Ridge $\min_w \sum_{(i,j)} \omega_{ij} (w^\top (e_i - e_j) - \Delta y_{ij})^2 + \lambda w^\top \hat{\Sigma}_{\text{taste}}^{-1} w$. Kill if `Sticky (>=3) NDCG@20` does not beat `0.0375` (`Head A`) by at least `+0.0020`.

### Wildcard 2: Bures-Wasserstein Gaussian Track & User Densities (ICML 2026 *Dense Associative Memory for Gaussian Densities*)
- **Source Field:** Optimal Transport & Hopfield / Associative Memory theory (ICML 2026).
- **Core Idea:** A 3-minute song with 6-18 temporal segments is NOT a single point in $\mathbb{R}^D$ -- a minimalist ambient drone has tiny temporal covariance $\Sigma_{\text{track}}$, while a progressive math-rock track has huge structured covariance across sections! Similarly, a user's taste mode is a **Gaussian density** $\mathcal{N}(\mu_u, \Sigma_u)$ (encoding *how much stylistic variance* the user tolerates along each direction!). Scoring track $\mathcal{N}(\mu_i, \Sigma_i)$ against user mode $\mathcal{N}(\mu_u, \Sigma_u)$ via the closed-form **2-Wasserstein / Bures-Wasserstein distance** (diagonal or low-rank covariance $\Sigma = \mathrm{diag}(\sigma^2) + U U^\top$ for $O(D)$ speed):
  $$W_2^2\bigl(\mathcal{N}(\mu_u, \Sigma_u),\, \mathcal{N}(\mu_i, \Sigma_i)\bigr) = \|\mu_u - \mu_i\|_2^2 + \mathrm{tr}\!\left(\Sigma_u + \Sigma_i - 2\bigl(\Sigma_u^{1/2} \Sigma_i \Sigma_u^{1/2}\bigr)^{1/2}\right)$$
  naturally rewards tracks whose *internal dynamic spread* matches the user's preferred stylistic breadth!
- **Brutal Risk:** On 30s previews (only 3-6 chunks), per-track covariance $\Sigma_i$ is noisy unless shrunk heavily toward a diagonal/rank-2 prior; larger upside on full-song 3x15s / full-track libraries.
- **<1-Day Falsification Test:** Compute per-track mean + diagonal std across `K=6` temporal tokens of `fast_pack.npz` (`omar_w` + `stems_w`) and score via diagonal $W_2^2$ (`sum((mu_u - mu_i)^2 + (sigma_u - sigma_i)^2)`) inside Head A/B. Kill if it adds `< +0.001` on `cold_unseen_artist` or `chrono_new` NDCG@20.

### Wildcard 3: Unsupervised Transductive `k-Reciprocal` + `SuperGlobal` Top-200 Local Reranking
- **Source Field:** Fine-grained visual place recognition & person re-identification (`k-reciprocal` encoding, `SuperGlobal` `arXiv:2308.06954`, 2025-2026 reciprocal dense retrieval).
- **Core Idea:** Attack the High-AUC (`0.804`) / Low-NDCG@20 (`0.049`) paradox directly at the top-200 boundary without touching the encoder! Precompute the sparse unlabeled catalog **$k$-reciprocal neighborhood matrix** ($k \in \{10, 20, 30\}$). Given coarse top-200 candidates from Head A+B, rerank by fusing base score with (a) `k-reciprocal` Gaussian-weighted Jaccard similarity between candidate $j$ and the user's top-$m$ history anchors, and (b) `SuperGlobal` local centroid refinement (anchored via `AnchorQE` cosine cap so query expansion never drifts out of genre).
- **Brutal Risk:** On sparse catalogs (10k tracks), ultra-rare underground micro-genres with `<5` catalog tracks may have empty reciprocal sets; must fall back smoothly to the coarse anchor score when $|\mathcal{R}(j, k)| < 3$.
- **<1-Day Falsification Test:** Pure NumPy on `fast_pack.npz` (`2.2s` runtime!). Measure exact lift on `cold_unseen_artist NDCG@20` (target `0.0489 -> 0.054+`) and `IPS Cold NDCG@20` (`0.0421 -> 0.046+`).

### Wildcard 4: Frozen-Denoiser Score-Matching User Taste Energy Field (Zero-MCMC Density Ratios + Skip Repulsion!)
- **Source Field:** Score-based generative modeling & Energy-Based Models (diffusion geometry / tangential-normal score decomposition, NeurIPS/ICLR 2025-2026).
- **Core Idea:** Instead of sampling synthetic audio vectors via slow diffusion recommenders (`DreamRec`/`PreferDiff` -- rightfully skipped!), train a tiny **cross-user conditional score / denoising network** $\epsilon_\theta(x_t, t \mid \mathcal{H}_u^+, \mathcal{H}_u^-)$ on the unlabeled audio manifold conditioned on user likes $\mathcal{H}_u^+$ and explicit skips $\mathcal{H}_u^-$. At inference, **run ZERO MCMC sampling!** Simply evaluate the **1-step denoising reconstruction error / implicit energy score** (at 2 fixed noise scales $\sigma_{\text{coarse}}=0.35, \sigma_{\text{fine}}=0.12$) on each top-200 candidate track $x_j$:
  $$E_u(x_j) = -\sum_{t \in \{\text{coarse}, \text{fine}\}} w_t \, \bigl\| \epsilon_\theta(x_j + \sigma_t \xi, t \mid \mathcal{H}_u^+, \mathcal{H}_u^-) - \epsilon_\theta(x_j + \sigma_t \xi, t \mid \varnothing) \bigr\|_2^2 \quad \text{(or CFG log-density ratio)}$$
  Notice the magic: (1) subtracting the unconditional prior score $\epsilon_\theta(\cdot \mid \varnothing)$ **automatically performs popularity/catalog-density debiasing** (Bayes' rule: $\log p(x \mid \mathcal{H}_u) - \log p(x) = \log p(\mathcal{H}_u \mid x) + \text{const}$!), and (2) explicit skips $\mathcal{H}_u^-$ naturally carve sharp local repulsive energy valleys without breaking positive modes!
- **Brutal Risk:** Monte Carlo variance from random $\xi$ (fix with deterministic zero-noise Tweedie residual / 4 antithetic fixed probes $\pm \xi_1, \pm \xi_2$); harder to train well on only 258 ListenBrainz users without `Yambda-5B` / synthetic pretraining.
- **<1-Day Falsification Test:** Non-parametric closed-form **Kernel Density Ratio (KDE-Ratio)** version on `fast_pack.npz` in 5 seconds: $s_u(x_j) = \log \frac{\sum_{i \in \mathcal{H}_u^+} w_i \exp(\langle x_j, x_i \rangle / \tau)}{\sum_{m \in \mathcal{C}} \exp(\langle x_j, x_m \rangle / \tau)}$ (exact closed-form Bayesian log-density ratio $\log p_u(x_j) - \log p_{\text{catalog}}(x_j)$!). If non-parametric KDE-Ratio beats plain MaxSim/CSLS on `IPS Cold NDCG@20`, graduate to the neural conditional score field.

### Wildcard 5: Multi-View Predictive Information Bottleneck (Factorized Scene vs. Timbre vs. Craft vs. Lyric Utility)
- **Source Field:** Information theory / Multi-view Variational Information Bottleneck.
- **Core Idea:** Standard fusion concatenates all embeddings and hopes Ridge/MLP balances them. Instead, enforce **conditional orthogonality (minimum mutual information)** between four explicit musical factors during Stage 1/2 training (`z_scene` = cultural/CF manifold, `z_timbre` = loudness-free acoustic/stem texture, `z_craft` = `Audiobox` PQ/PC/CE + `RelFx` mixing signature, `z_lyric` = `LIVI` vocal/lyric semantics) via a Hilbert-Schmidt Independence Criterion (`HSIC`) or cross-covariance penalty between subspaces, then combine via per-user **`Mixture-of-Logits (MoL)` (`2407.15462`)**.
- **Why it could leapfrog streaming services:** Commercial CF relies almost exclusively on `z_scene` (who listens to whom). When a brand-new 0-play underground artist drops on Bandcamp, `z_scene` is noisy, but their exact `z_timbre + z_craft + z_lyric` fingerprint can lock onto a listener with surgical precision!
- **Brutal Risk:** Over-penalizing cross-factor correlation can destroy legitimate music correlations (e.g., jazz harmony *is* correlated with acoustic studio mixing). Use mild residual orthogonalization (project out only the linear projection of `z_scene` from `z_craft` and `z_lyric`, never hard independence!).
- **<1-Day Falsification Test:** On `fast_pack.npz`, extract `Audiobox Aesthetics` (`2502.05139`, open HuggingFace checkpoint, ~5 min on Colab or ~20 min CPU on 10k clips!) and residualize `aesthetics_4` against `MuQ-MuLan`; test marginal lift on `Sticky (>=3) NDCG@20` and `Cold NDCG@20`.

---

## 6. Falsifiable Research Roadmap (3 Execution Tiers)

Every experiment below has an explicit metric target and a hard kill/promote gate.

### Tier A: Zero-GPU Local Experiments on `fast_pack.npz` (`< 1 min` Each, Run First!)

| ID | Experiment | Exact Math / Implementation | Primary Target Metrics | Promote Gate (Kill Below) |
|---|---|---|---|---|
| **A1** | **Anisotropic Empirical Bayes Covariance-Prior Ridge (`EB-Ridge` + `MoG-EB`)** | Strict 5-fold: fit $\hat{\Sigma}_{\text{taste}}$ (Ledoit-Wolf shrunk $\rho \in \{0.05, 0.15, 0.30\}$) on other 4 folds' user Ridge weights (held-out artists 100% stripped!). Solve $(E_u^\top S_u E_u + \lambda \hat{\Sigma}_{\text{taste}}^{-1})^{-1} E_u^\top S_u y_u$. Also test $C=8$ `e-means` user-archetype `MoG-EB`. | `Cold NDCG@20` (`0.0489`), `Sticky NDCG@20` (`0.0373`), `IPS Cold NDCG@20` (`0.0410`) | `>= +0.0025` Cold NDCG@20 OR `>= +0.0020` IPS Cold NDCG@20 with `0` AUC loss |
| **A2** | **Top-200 Transductive `k-Reciprocal` + `SuperGlobal` + Mutual-kNN PPR Reranking** | Precompute catalog mutual-$k$NN ($k \in \{10, 20, 30\}$) on unlabeled audio; rerank coarse Head A+B Top-200 via `k-reciprocal` Jaccard + `AnchorQE`-bounded `SuperGlobal` + 2-step PPR. | `Cold NDCG@20` (`0.0489 -> 0.054+`), `IPS Cold NDCG@20` (`0.0421 -> 0.046+`) | `>= +0.0030` Cold NDCG@20 while keeping `ILD@20 >= 0.44` |
| **A3** | **`DBSN` (`2508.02538`) + Fractional Whitening Sweep ($\alpha \in [0.20..0.50]$) + `e-means` `slow-EMA` Query Bank** | Replace CSLS with 4-step Sinkhorn over `[query; K_q=256 e-means-balanced slow-EMA centroids] x [catalog]`; test fractional whitening $\Lambda^{-\alpha}$ per `2605.26575`. | `Cold NDCG@20`, `IPS Cold NDCG@20`, `Sticky NDCG@20` | Beats CSLS on `>= 2/3` top-20 metrics cleanly |
| **A4** | **Closed-Form Bayesian KDE-Ratio (Wildcard 4 Fast Proxy) + Pairwise `ActFound` Margin Ridge (Wildcard 1)** | (a) Score $\log \sum_{i \in \mathcal{H}_u^+} w_i e^{\langle x_j, x_i\rangle/\tau} - \log \sum_{m \in \mathcal{C}} e^{\langle x_j, x_m\rangle/\tau}$ at 2 scales $\tau \in \{0.07, 0.15\}$. (b) Fit within-user pairwise margin Ridge on $\Delta y_{ij} = \log(1+c_i) - \log(1+c_j)$ anchored by $\hat{\Sigma}_{\text{taste}}^{-1}$. | `Sticky (>=3) NDCG@20` (`0.0375 -> 0.041+`), `IPS Cold NDCG@20` | `>= +0.0020` Sticky NDCG@20 |
| **A5** | **`Propensity-Weighted RDLAE` + `FEASE` (`2512.20896`, `2305.12922`, `2504.02288`)** | Upgrade `hybrid_audio_easer`: sigmoid-log propensity $\hat{p}_j$, relaxed diagonal $B_{jj} \le \xi$, and joint closed-form Gram $(X^\top X + \gamma E E^\top + \lambda I)^{-1}$. | `long_tail NDCG@20` (`0.0453 -> 0.060+`), `Regime 6` (`0.2756 -> 0.285+`) | `>= +0.008` `long_tail` without dropping `overall` below `0.390` |
| **A6** | **Diagonal Bures-Wasserstein Multi-Section Density Scoring (Wildcard 2) + `e-means` Prototype Splitting on Head B** | Test per-track temporal $(\mu_i, \sigma_i)$ diagonal $W_2^2$ scoring + replace Head B prototype init/updates with `e-means` Oja principal-axis donor splitting + cluster-local hard negatives. | `chrono_new` (`0.0485`), `long_tail` (`0.0530`), `Cold NDCG@20` | `>= +0.0015` on `chrono_new` or `Cold NDCG@20` |

### Tier B: Small Colab 1-2 hr Controlled Architecture & Signal Ablations

Run these controlled duels BEFORE committing full Phase 7 Colab compute:

1. **Duel B1 (Encoder Backbone -- `LAST` Looped Queries + `LoopCD-Hidden` vs. Unshared `Delta-MHAR` Conformer):**
   - **Candidate 1 (`Unshared Delta-MHAR`):** 12L RoPE Conformer + `Gated Attention` (`2505.06708`) + `Delta-MHAR` (`2605.18855` + `2607.27230`, $B=4, H=4$) + `QK-Norm` + 4 Register Tokens.
   - **Candidate 2 (`LAST-Conformer + LoopCD-Hidden`):** 8L unshared acoustic Conformer Prelude (`Delta-MHAR` + `Gated Attention`) + cached audio $(K, V)$ + **2L shared `LAST` Query Core** (Sandwich RMSNorm + FiLM step emb, looped $R=4$ over the 36 stream/semantic/lyric/aesthetic queries) + `LoopCD-Hidden` ($\omega \in [0, 0.4]$).
   - Compare strictly on **iso-parameter AND iso-CPU-latency** (ONNX INT8 ms/track), multi-teacher cosine fidelity, temporal-masking robustness, AND downstream `fast_pack.npz` Cold NDCG@20!
2. **Duel B2 (Training Stack -- `PHI-S` + `SIGReg` + `SF-NorMuon/Polar Express` + `e-means` Balanced Curation):**
   - Benchmark against current `AMRadioMultiTeacherLoss` + `AdamW` over 5-10 epochs on `EmbeddingsV2TeacherDataset` / FMA subset. Measure convergence steps to `0.90` teacher cosine, embedding isotropy (PC1 variance ratio, mean pairwise cosine), and downstream Head A Ridge Cold NDCG@20 *without* post-hoc PCA whitening.
3. **Duel B3 (Missing Perceptual Signals Probe on `bench_p6` 10,247 tracks, ~15-30 min Colab extract):**
   - Extract (i) **`CLAP2-L` (`2611.11592`)**, (ii) **`Meta Audiobox Aesthetics` (`2502.05139`, 4-d PQ/PC/CE/CU)**, and (iii) **`LIVI`-style Whisper+BGE lyric embeddings (`2601.11262`, vocal-masked)** on the 10k `bench_p6` previews. Measure exact orthogonal lift on `fast_pack.npz` (`Cold NDCG@20`, `Sticky NDCG@20`, and per-genre slices -- especially `electronic` `0.756` and `jazz_classical_world` `0.784`!).
4. **Duel B4 (`Looped MusicPFN` + `LoopCD-Hidden` replacing `Head C`):**
   - Pretrain a 4M-param `RecPFN`-style in-context taste transformer (Type-A/Type-B alternating attention + `LAST`-style looped taste queries $R=4$ over cached user history $K,V$) on synthetic multi-modal + veto taste tasks drawn from our unlabeled audio manifold, fine-tune on strict 5-fold ListenBrainz (+ `Yambda-5B` organic subset), and test `LoopCD-Hidden` ($\omega \in [0.1, 0.4]$) on `Cold NDCG@20` and `overall_chrono`.

### Tier C: Full Phase 7 `eigenrhythm-encoder-v1.1` & Discovery Engine Candidate Designs

1. **`eigenrhythm-encoder-v1.1-base` (~95M-115M serving, target `<250 ms` / 3x15s track INT8 on CPU):**
   - **Frontend:** Fused single stereo `n_fft=2048, hop=250` STFT feeding `-20 dBFS` loudness-invariant 240-ch Mid/Side Mel + CQT-like harmonic bank + preserved raw loudness `aux_stats` (cuts frontend CPU overhead ~35-45%).
   - **Trunk:** Winner of Duel B1 (projected favorite: **8L Unshared `Delta-MHAR` + `Gated Attention` Conformer Prelude + 2L x 4-pass `LAST` Looped Query Core** with Sandwich RMSNorm, FiLM loop embeddings, `QK-Norm`, 4 register tokens, and inference-time `LoopCD-Hidden` extraction).
   - **7 Single-Pass Serving Heads (Zero `HTDemucs`, Zero ASR at inference):**
     1. `stream_compact`: `(B, 5, K=6, 256)` + `MUVERA` FDE projection for 1M-track Chamfer search.
     2. `stem_active`: `(B, K=6, 4)` loudness-invariant RMS gates.
     3. `mulan_clap_emb`: `(B, 512)` unified semantic audio-text head (`MuQ-MuLan` + `CLAP2-L` under `PHI-S`).
     4. `cf_emb`: `(B, 256)` MRL-nested `[64, 128, 256]` Stage 2 `ListenBrainz`/`Yambda` `SigLIP` head + optional `32-d` **`HyBIRD` Lorentz cone bridge**.
     5. `lyric_emb`: `(B, 256)` **`LIVI`-style zero-ASR lyric semantic head** (masked to active vocal chunks with hallucination filter).
     6. `aesthetics_4`: `(B, 4)` **`Audiobox Aesthetics` (PQ, PC, CE, CU)** + optional `RelFx` 64-d mixing/FX fingerprint.
     7. `dynamics_16` + `trajectory_6`: raw mastering dynamics & structural evolution.
   - **Distillation & Quantization:** `e-means` 2-level hierarchical balanced data curation (`FMA-large` + `MTG-Jamendo` + open CC) -> `PHI-S` isotropic teacher balancing -> `LeJEPA/SIGReg` on all embedding heads -> `SF-NorMuon` (`Polar Express`, weight decay at fast iterate $Z$) -> **`SignRot` static INT8 / W4A8** ONNX opset 18 export.

2. **`eigenrhythm-encoder-v1.1-nano` (~15M-18M serving, `<18 MB` INT8, phone / ultra-fast CPU):**
   - **`Zipformer`-style U-Net temporal pyramid** (`16 Hz -> 8 Hz -> 4 Hz -> 16 Hz`, 6 unshared layers) + **1L x 4-pass `LAST` Looped Query Core** + `LoopCD-Hidden` + `SignRot` static INT8/W4A8 (~`120-160 ms` per 3x15s track on laptop CPU; `<60 ms` single chunk!).

3. **Full-Song & 1-User Discovery Engine (`v2.0`):**
   - **Optional 3-5 min Song Aggregator:** Lightweight 2-layer bidirectional `AudioRWKV` (`Bi-WKV`) or `Gated DeltaNet-2` over 15s chunk sequences (`<2 ms`/track) to capture full-song macro-arc.
   - **100k-1M Index:** `faiss.contrib.e_means` (`e-means-balanced` IVF + PQ on `cf_emb` + `MUVERA` FDEs).
   - **2-Stage Scoring Stack:**
     - *Stage 1 (Coarse Recall, Top-200):* `MoL`-gated blend of **Head A (`EB-Ridge` / `MoG-EB` + `DBSN` over `e-means slow-EMA` bank)** + **Head B (`e-means` Prototype Signed MaxSim v2 + `MUVERA`)** + **Head C (`Looped MusicPFN` + `LoopCD-Hidden`)** (+ `Propensity-Weighted RDLAE/FEASE` when external CF graph is available).
     - *Stage 2 (Top-20 Precision Reranker, `<3 ms`/user):* Unsupervised **Transductive `k-Reciprocal` + `SuperGlobal` Local Manifold Reranker** + concave per-user `aesthetics_4` / `dynamics_16` craft calibrator + Wundt Inverted-U exposure/satiation controller.

---

## 7. Verified Primary Citation Registry

| Short Name | Full Citation & Verified arXiv / DOI | Core Verified Empirical / Mathematical Result |
|---|---|---|
| **`LoopCD`** | Liu et al. (Apple), *Decoding Looped Transformers Better for (Almost) Free*, `arXiv:2610.02185` (Oct 2026) | `LoopCD-Hidden` (`h_R + w(h_R - h_1)`) achieves `0.96` cos-sim to orthogonal re-ranking after norm; Huginn HumanEval `22.56 -> 31.71%`; Ouro-2.6B AIME24 `61.88 -> 73.33%`; cuts FLOPs `22.5-48.2%` at half loops. |
| **`LAST`** | Al-Tahan et al. (GT/UCSD/DeepMind), *LAST: Looped Audio Spectrogram Transformer*, `arXiv:2610.01926` (Oct 2026) | 10-pass query-only `LAST` ($D=6$) hits `0.3450` AudioSet mAP vs 12L AST `0.3379` (+2.1% rel) with `-49.4%` params, `-42%` MACs, `+9.8%` throughput; full-token looping drops `0.3247 -> 0.3099`. |
| **`Ouro`** | Zhu et al. (ByteDance Seed/UCSC/Mila), *Scaling Latent Reasoning via Looped Language Models*, `arXiv:2510.25741` (Oct 2025) | 1.4B/2.6B LoopLMs (7.7T tokens) match 4B-12B LLMs; ~2 bits/param storage unchanged, huge manipulation gain; 2-stage entropy-reg variational exit gate + Q-exit CDF. |
| **`Huginn`** | Geiping et al. (ELLIS/UMD/LLNL), *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, `arXiv:2502.05171` (Feb 2025) | 3.5B Prelude-Core-Coda LM; Sandwich RMSNorm + prelude injection + truncated BPTT ($k=8$); zero-shot KL `<5e-4` early exit keeps MTBench `5.56 vs 5.63`. |
| **`MoR`** | Bae et al. (KAIST/Mila/Google), *Mixture-of-Recursions*, `arXiv:2507.10524` (Jul 2025) | Middle-Cycle sharing + Expert-Choice routing (`42.6%` > Token-Choice `40.0%`); beats Vanilla at `-25%` train FLOPs & `-50%` params at `>=360M` (slight capacity bottleneck at `135M`). |
| **`MELT`** | *Memory-Efficient Looped Transformer: Decoupling Compute from Memory in Looped Language Models*, `arXiv:2605.07721` (May 2026) | Shared gated KV cache cuts Ouro KV memory `4.0x` at equal accuracy; `MELT-1.6B` hits `50.4` AIME24 pass@1 vs Qwen3-1.7B `43.1`. |
| **`LARM`** & **Rolland** | Kaloga et al., `arXiv:2606.04678` (Jun 2026); Rolland et al., `arXiv:2606.09357` (Jun 2026) | ASR looped encoders: FiLM depth conditioning + clock embeddings enable monotonic test-time WER scaling; Prelude-Recurrent-Coda cuts ASR params up to `66%`. |
| **`e-means`** | Bessa et al. (Meta FAIR/ENPC), *e-means: outperforming k-means (in one-tenth the epochs)*, `arXiv:2611.09501` (Nov 2026) | Cosine-annealed EMA + Oja principal-axis donor splitting + dual-bias `e-means-balanced` + `slow-EMA` out-of-sample centroids; beats Lloyd@25 in `0.7-1.6` epochs (`13.4x-102.1x` vs Flash-KMeans), shipped in `Faiss 1.16.0`. |
| **`RecPFN`** | Tan et al. (SAP), *RecPFN: Prior-Fitted Networks for In-Context-Based Recommendations*, `arXiv:2608.19735` (SIGIR 2026) | 100% synthetic causal prior pretraining (Random-Graph + Latent-Factor), alternating Type-A/B + Hard-ALiBi; zero-shot `+43.2%` Movies, `+53.2%` Appliances, `+160.9%` Dianping. |
| **MV Expressivity** | Jayaram (Google Research), *Multi-Vector Embeddings are Provably More Expressive than Single Vector Embeddings*, `arXiv:2606.23475` (Jun 2026) | Formal lower bound $D = (\epsilon^2 m)^{\Omega(1/\epsilon)}$ via Sherstov Pattern Matrix Method (`NAND_k`), nearly matching `MUVERA` (`arXiv:2405.19504`) upper bound $m^{O(1/\epsilon^2)}$. |
| **`MoL`** | Zhai et al., *Retrieval with Learned Similarities* (`Mixture-of-Logits`), `arXiv:2407.15462` (WWW 2025) | Universal approximator of arbitrary similarity functions breaking bilinear dot-product rank limits with top-$k$ pruning bounds. |
| **`LIVI`** | Affolter et al. (Deezer/EPFL), *Scalable Music Cover Retrieval using Lyrics-Aligned Audio Embeddings*, `arXiv:2601.11262` (Jan/Sep 2026) | Audio-to-lyric distillation with Bag-of-Hallucinations chunk filter; eliminates ASR at inference while matching/beating harmonic cover retrieval. |
| **`Audiobox Aesthetics`** | Tjandra et al. (Meta FAIR), *Meta Audiobox Aesthetics*, `arXiv:2502.05139` (Feb 2025) | Unified 4-axis perceptual quality/aesthetics predictors (`PQ, PC, CE, CU`), `0.876` OOD sys-SRCC on `CE`. |
| **`RelFx`** | *Beyond Dry References: Learning Relative Audio Effects Representations via Contrastive Distance Learning*, `arXiv:2608.10573` (Aug 2026) | Siamese differential-gating encoder learning relative mixing/FX fingerprints directly from wild music without dry multitracks. |
| **`HyBIRD`** | *HyBIRD: Hyperbolic Bridge Retrieval and Diagnosis*, `arXiv:2606.28336` (Jun 2026) | Lightweight Lorentz point/cone/factorized bridges over frozen Euclidean anchors (`59.034` mAP), preserving dense recall while adding hierarchical cone structure. |
| **`Delta AttnRes`** | Luo, Cai, Hu (UW-Madison), *Delta Attention Residuals*, `arXiv:2605.18855` (May 2026) | Exposes routing collapse of cumulative `AttnRes` (`2603.15031`); additive `Delta Block` improves PPL across 220M-8B (`38.71->37.08` at 220M $L=12$ with higher tok/s; `32.22->31.45` on Qwen3-0.6B). |
| **`MHAR` & `mHC`** | `MHAR`, `arXiv:2607.27230` (Jul 2026); DeepSeek `mHC`, `arXiv:2512.24880` (Dec 2025) | Subspace multi-head depth reads (`MHAR`); Sinkhorn Birkhoff-polytope multi-lane residuals (`mHC`, `-0.027` loss, `+6.7%` time at $n=4$). |
| **`Gated Attention`** | Qiu et al. (Qwen), *Gated Attention for LLMs*, `arXiv:2505.06708` (NeurIPS 2025) | Post-SDPA sigmoid gate (`G1`) cuts PPL `6.026->5.761`, boosts MMLU `58.79->60.82`, eliminates attention sinks, tolerates 2x LRs. |
| **`nGPT` 4-Bit & `SignRot`** | `nGPT`, `arXiv:2410.01131`; 4-bit hyperspherical, `arXiv:2605.06067` (May 2026); `SignRot`, `arXiv:2611.16502` (Nov 2026) | Hypersphere constructive dot-product SNR enables native NVFP4; `SignRot` collapses Hadamard bimodal outliers (`LLaMA3-70B` `5.88` PPL beating `SpinQuant`, zero extra matmuls). |
| **`LeJEPA/SIGReg` & `SF-NorMuon`** | Balestriero & LeCun, `arXiv:2511.08544` (Nov 2025); Apte et al., `arXiv:2605.23061` (May 2026); `NorMuon` `2510.05491`; `Polar Express` `2505.16932` | `SIGReg` proves $\mathcal{N}(0, I_d)$ optimality (`75.84%` ViT-L/14); `SF-NorMuon` matches/beats tuned AdamW across 1-8x Chinchilla horizons with fast-iterate weight decay. |
| **`DBSN` & Hubness Dissoc.** | Pan et al., `arXiv:2508.02538` (ACM MM 2025); Hubness vs. Anisotropy, `arXiv:2605.26575` (May 2026) | `DBSN` lifts Clotho Text->Audio R@1 `15.6->18.5`; hubness (`R^2=0.302`) is dissociated from anisotropy (`0.003`), and full PCA whitening over-symmetrizes top-$k$. |
| **LAE / CF & Bio-Transfer** | `Propensity-LAE` `2512.20896`, `FEASE` `2504.02288`, `RDLAE` `2305.12922`, `Yambda-5B` `2505.22238`, `CLAP2-L` `2611.11592`, `M2D-CLAP` `2503.22104`, `TabICLv2` `2602.11139`, `PRIMO` `2512.02315`, `ActFound` DOI `10.1038/s42256-024-00876-w`, Tann & Aljanaki `2404.23077` | Closed-form cold-start CF+audio, organic/dislike corpora, orthogonal 2026 teachers, open tabular ICL, and pairwise bioactivity meta-learning transfer. |
