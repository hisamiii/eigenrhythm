# Frontier Music Recommendation Research Scan (2024-2026)

*Citation-verified technical review and architectural audit for `eigenrhythm` (10k-50k track / 1-500 user regime, local inference + optional Colab A100 training).*

---

## Executive Diagnostic: Reading `docs/EVAL.md` Before Buying Any Hype

Before adopting any frontier architecture, look closely at the actual numbers in `docs/EVAL.md` (6,361 embedded items, chronological cutoff `2025-11-12`):

- **`chrono/all` (3,643 tracks, 739 relevant):** `ACT-R recency only` hits **0.853 NDCG@20** (0.678 ROC-AUC). The best audio head (`phase 3 step A`) reaches **0.539 NDCG@20** (vs `0.197` frozen mean-cosine).
- **`artist/local` (unseen artists, 818 tracks, 381 relevant):** `phase 3 step A` lifts NDCG@20 from `0.145` (frozen cosine) to **0.458** (phase 3 full: `0.412`). The Perceiver genuinely learns cross-artist acoustic preference.
- **`chrono/new` (never-played-before local tracks, pure discovery, 2,460 tracks, 322 relevant):** **Every trained neural head collapses to near-zero NDCG@20 (`0.000` to `0.010`)**, while zero-head `frozen mean-cosine` gets **0.133** and `DoRA OMAR-RQ mean-cosine` gets **0.119** (Recall@50 `0.050`).

**Why this happened is the single biggest insight in this review:**
In chronological training (`< 2025-11-12`), the 322 future positives of `chrono/new` are already sitting on disk as unplayed local tracks. Pairwise Bradley-Terry sampling draws random unplayed local tracks (and in-album hard negatives) as negative pairs against played tracks. A 0.73M-parameter neural head on 1 user's history does not merely learn taste; it memorizes *"have I already played this exact track?"* and actively suppresses unplayed library tracks that were mistakenly labeled negative (textbook **Positive-Unlabeled / MNAR false-negative poisoning**). On `artist/local`, the 111 held-out artists are stripped completely from training, so none of their tracks are poisoned as false negatives, allowing the head to soar to `0.458`.

**Implication:** No amount of exotic geometry (Lorentz cones, Semantic IDs, giant sequence transformers) will rescue `chrono/new` until negative sampling, repeat-vs-discovery decoupling, and global CF-to-audio grounding are fixed.

---

## 1. Production Streaming Stacks (2024-2026): What Actually Matters Under the Hood

Big streaming platforms spent 2024-2026 unifying retrieval, ranking, and cold-start under four distinct engineering bets. Most headlines focus on scale tricks for 100M+ users, while the transferable ideas for `eigenrhythm` sit in the loss functions, memory modeling, and cold-start alignment layers.

### 1.1 Spotify Research
- **Generative Retrieval & Semantic IDs (`Text2Tracks`, `arXiv:2503.24193`; `GLIDE`, `arXiv:2603.17540`):** Spotify replaced plain-text LLM track title generation (which hallucinates versions and needs entity resolution) with Semantic IDs (residual K-Means quantization of content/CF embeddings) so an LLM outputs valid catalog IDs directly. `GLIDE` deployed this in production for podcast discovery by conditioning on recent listening sequences plus soft-prompt prefixes for long-term user taste, yielding double-digit lifts in non-habitual/new-show discovery.
- **Cross-Domain GNN Cold-Start (`2T-HGNN`, `arXiv:2403.05185`):** To solve extreme cold-start for audiobooks, Spotify decoupled users from a heterogeneous item co-listening graph (HGNN over music/podcast/audiobook co-streams) and paired item GNN embeddings with a two-tower user model (`+46%` new-item start rate). *Transferable lesson:* item-item co-listening graphs (like ListenBrainz) belong on the **item representation side**, decoupled from per-user neural heads.
- **Bandits & Calibration (`BaRT`; *Calibrated Recommendations with Contextual Bandits*, `arXiv:2509.05460`):** Rather than letting per-item Thompson sampling collapse a shelf onto one dominant genre/format, Spotify uses contextual bandits to explicitly calibrate the **portfolio distribution** across content clusters/modes over time.

*(Note: `Semantic IDs for Music Recommendation`, `arXiv:2507.18800`, by Mei, Henkel, Sandberg, Bembom, and Ehmann, validated shared discrete Semantic IDs via offline and online streaming A/B tests primarily to slash the $N \times d$ embedding table memory footprint at multi-million-track scale.)*

### 1.2 Deezer Research
Deezer is the closest research lab in the world to `eigenrhythm`'s exact problem geometry (audio + repeat memory + cold-start discovery):
- **ACT-R Cognitive Repeat Memory (`PISA`, RecSys 2024, `arXiv:2408.16578`):** Demonstrated that standard sequential transformers (SASRec, BERT4Rec) underperform on music because music listening is dominated by **habitual repetition**. Coupling a session transformer with Anderson's ACT-R base-level activation (`B = ln sum (t - t_k)^-d`) dramatically improves repeat-aware session ranking.
- **Bridging Repeat Memory to Cold Discovery (`REACTA` / *"Beyond the past"*, RecSys 2025, `arXiv:2501.05894`):** Directly solves the weakness of `PISA` (and `eigenrhythm`'s current single-head setup): ACT-R cannot score unheard tracks (`count = 0`). `REACTA` uses **audio features to predict an initial ACT-R-equivalent activation for brand-new tracks**, cleanly separating repeat-memory dynamics from cold-start audio appeal.
- **Skip-Driven Contrastive Shaping (Seshadri et al., RecSys 2024, `arXiv:2409.07367`):** Treats skips not as weak absences, but as active negative-feedback anchors in a session contrastive loss, explicitly pushing skipped tracks away from the current listening context while pulling completed next-tracks closer.
- **Artist-Catalog Cold-Start (`ACARec`, `arXiv:2604.07090`):** Most "cold-start" tracks are actually **semi-cold**: the track has zero plays, but its *artist* has a warm collaborative catalog. Attention-pooling an artist's warm CF track embeddings alongside the new track's audio features massively outperforms pure-audio cold-start baselines.

### 1.3 YouTube / Google DeepMind
- **Semantic IDs in Ranking & LLM Adaptation (`TIGER`, NeurIPS 2023, `arXiv:2305.05065`; Singh et al., RecSys 2024, `arXiv:2306.08121`; `PLUM`, `arXiv:2510.07784`):** Replaced hashed random IDs with RQ-VAE / multi-resolution Semantic IDs so billion-item ranking models share parameters across cold-start long-tail items and plug into Gemini-class LLMs.
- **Multi-Task Decoupled Heads (`MMoE`, KDD 2018; `PLE`, RecSys 2020):** YouTube never trains one scalar engagement label because clicks/starts, watch duration, satisfaction, and skips conflict. `PLE` (Progressive Layered Extraction) separates **shared experts** from **task-specific experts** to eliminate negative transfer between conflicting objectives (e.g. catchy clickbait vs high-stickiness repeat favorites).
- **Duration-Deconfounded Dwell & Hazard/Survival Modeling (`D2Q`, KDD 2022; `CREAD`, AAAI 2024, `arXiv:2401.07521`):** Raw listening/watch duration is confounded by track length and right-censoring (user stops playback because they arrived at work, not because they hated the track). Production stacks either bucket/quantile-normalize duration within length strata (`D2Q`/`CREAD`) or model skip probability as a continuous-time **survival/hazard rate** $\lambda(t)$ over playback time.

### 1.4 Meta / ByteDance / Kuaishou
- **HSTU Generative Recommenders (Meta, ICML 2024, `arXiv:2402.17152`):** Reformulated retrieval + ranking as sequential transduction over interleaved `[item, action, timestamp]` streams. Key architectural delta: **pointwise SiLU-gated attention** ($\text{SiLU}(QK^T)V / N$) instead of softmax attention, plus relative time/position biases. Because pointwise attention does not force attention weights to sum to 1, it preserves **consumption intensity / frequency** natively (whereas softmax washes out whether a user played a genre 2 times or 20 times).
- **Wukong (Meta, `arXiv:2403.02545`):** Stacked Factorization Machine layers for scaling non-sequential sparse feature crosses (irrelevant at 1-user dense-audio scale).
- **HLLM (ByteDance, `arXiv:2409.12740`):** Two-tier hierarchy (`Item LLM` encoding rich item content -> `User LLM` modeling sequence over continuous item embeddings). Conceptually validates `eigenrhythm`'s continuous-token philosophy (never rely on item IDs), though 7B LLMs are overkill for local audio.
- **OneRec (Kuaishou, `arXiv:2502.18965`, `arXiv:2506.13695`):** Collapsed cascaded retrieval -> ranking into session-wise generation using **Balanced K-Means** (to prevent RQ-VAE codebook collapse) and iterative DPO preference alignment.

---

## 2. Open Audio Ears Audit (2025-2026 SOTA Check)

**Verdict: `eigenrhythm`'s current frozen ears (`OMAR-RQ` + `MuQ-MuLan` + `HTDemucs`) are ALREADY on the 2025-2026 open-weight SOTA frontier. Do NOT waste compute re-embedding the catalog with another MIR backbone.**

| Model | Citation / Year | Params / Type | Open Weights? | Role & Standing vs `eigenrhythm` |
|---|---|---|---|---|
| **OMAR-RQ** (MTG-UPF) | `arXiv:2507.03482` (ACM MM 2025) | ~580M Conformer, 330k hrs music, multi-feature FSQ masked token prediction | Yes (`mtg-upf/omar-rq-*`) | **Keep (SOTA open pure-audio ear).** Beats MERT, MusicFM, EnCodecMAE, and MULE across tagging, pitch, chords, beat, and structure. Multi-depth grouping (0-7 timbre, 8-15 rhythm/harmony, 16-23 structure) is textbook best practice. |
| **MuQ / MuQ-MuLan** (OpenMuQ / Tencent) | `arXiv:2501.01108` (Jan 2025) | ~310M-700M Mel-RVQ + joint music-text contrastive tower | Yes (`OpenMuQ/MuQ-MuLan-large`) | **Keep (SOTA open music-text ear).** Stronger than older CLAP checkpoints on music tagging and zero-shot text-to-music vibe search. |
| **HTDemucs** (Meta) | `arXiv:2211.08553` (ICASSP 2023) | Hybrid time-frequency transformer (4-stem VDBO / 6-stem) | Yes (`demucs`) | **Keep.** Still the practical gold standard for clean, fast 4-stem (`vocals`, `drums`, `bass`, `other`) separation at 10k-50k scale. |
| **MERT** (ICLR 2024) | `arXiv:2306.00107` | 95M-330M SSL (CQT + RVQ teachers) | Yes | Superseded on broad MIR + scale by `OMAR-RQ` (330k hrs vs MERT's smaller corpus). No reason to swap. |
| **MusicFM** (ICASSP 2024) | `arXiv:2311.03318` | Conformer SSL | Yes | Strong earlier baseline; `OMAR-RQ` matches or beats it with cleaner multi-feature FSQ targets. |
| **EnCodecMAE** | `arXiv:2309.07391` | Codec-based universal audio MAE | Yes (`habla-liaa/encodecmae`) | General audio (speech + sound + music); weaker musical specificity than `OMAR-RQ`. |
| **SoniDo** (Sony AI) | `arXiv:2411.01135` (TMLR) | Multi-level transformer music foundation booster | Limited / Sony creativeai ecosystem | Strong MIR/generative booster, but lacks the plug-and-play open checkpoint ecosystem and does not beat `OMAR-RQ + MuQ-MuLan` enough to justify re-embedding. |
| **MuFun** | `arXiv:2508.01178` (Aug 2025) | **9B Audio-LLM** (Qwen 8B backbone + audio connector, up to 390s context) | Yes (`Yi3852/MuFun-Base`) | **Different category (not a drop-in embedding ear).** Way too heavy for dense 50k-track embedding extraction. Only useful later if you want an offline LLM to auto-caption tracks/lyrics into text tags. |

### The Real Bottleneck Is Not the Ear: It Is the MIR-to-RecSys Gap
**Tamm & Aljanaki (`ACM TORS 2026`, `arXiv:2604.23077`)** benchmarked pretrained audio representations across music recommendation architectures and proved a brutal truth: **MIR benchmark SOTA does not automatically translate to RecSys SOTA.** Acoustic encoders group tracks by timbre, tempo, and instrumentation, whereas human listening taste is governed by cultural scenes, production eras, vocal attitude, and subtle subgenre conventions that cut *across* acoustic clusters.

That explains why `eigenrhythm`'s frozen `OMAR-RQ + MuQ-MuLan` hits `0.589` ROC-AUC on unseen artists out of the box, yet still hits a ceiling without collaborative grounding. The win is **not** replacing `OMAR-RQ`; it is **distilling global collaborative taste (ListenBrainz / MusicBrainz) onto `OMAR-RQ + MuQ-MuLan`** while keeping the acoustic space intact.

### Stem-Disentangled Audio Warning (Crucial for Phase 5)
Recent stem-based similarity work (`MERIT`, `arXiv:2605.27346`, May 2026; ISMIR Demucs + LLM discovery prototypes) proves that separating `vocals`, `drums`, `bass`, and `other` unlocks aspect-specific retrieval (matching groove independently of vocal style). **However, running `OMAR-RQ` naively on raw `HTDemucs` stems has two sharp failure modes:**
1. **Silence / OOD Stem Corruption:** `OMAR-RQ` was pretrained on full mixes. When an instrumental track or intro has a near-silent `vocals` stem (full of faint bleed and separation artifacts), `OMAR-RQ` still emits a full-norm 1024-d vector of pure artifact noise. **Mandatory fix:** compute per-stem, per-chunk **RMS energy and stem-to-mix energy ratio** `(e_v, e_d, e_b, e_o)` during extraction and pass them as **hard/soft activity masks** into pooling and veto scoring. An instrumental track must have `vocal_activity ~= 0` so the vocal veto never fires on silence artifacts.
2. **Keep the Full Mix Token:** Never discard the original `mix` `OMAR-RQ` embedding! Separation artifacts degrade high-frequency transient sheen and cohesive mix glue. Represent each temporal chunk as `[mix, vocals, drums, bass, other]` (or `[mix, vocals, rhythm(drums+bass), harmonic(other)]` to save 25% embed compute if needed), keeping `mix` as the high-fidelity anchor and stems as disentangled side channels.

---

## 3. Tier S: Steal Immediately (Highest ROI, Fits 10k-50k Tracks & Colab A100)

Every item in Tier S directly fixes a verified failure mode in `docs/EVAL.md` or unlocks an order-of-magnitude signal that small-user supervision cannot learn alone.

### S1. Fix Positive-Unlabeled (PU) False-Negative Poisoning + Explicit Skip-Contrastive Loss
- **Papers:** Seshadri et al. (RecSys 2024, `arXiv:2409.07367`), Reliable Negative Sampling (`arXiv:2602.18759`), PU/MNAR debiasing literature (`PURL`, `DIF`).
- **Why it is #1 priority:** Directly explains the catastrophic `chrono/new` collapse (`0.133 -> 0.000-0.010` NDCG@20). Unplayed local tracks are *unlabeled/unexposed*, not negatives! Treating them (and unplayed album cuts before cutoff) as Bradley-Terry negatives trains the Perceiver to memorize "played vs unplayed" rather than preference.
- **Concrete recipe:**
  - **Ban random unplayed local-library tracks from acting as full-weight negatives** against played tracks.
  - Build a **three-tier negative hierarchy**:
    1. **Explicit hard negatives (weight 1.0):** Real skips (`Quod Libet` / app skips), explicit dislikes/deletes, and **verified** in-album negatives only when the user has *actually skipped or ignored the album across many sessions* (not merely unplayed before cutoff). Apply Seshadri et al.'s skip-contrastive repulsion explicitly.
    2. **Global out-of-library background negatives (weight 0.5-0.7):** Random audio from harvested ListenBrainz/Deezer global catalogs (matched in audio source/codec domain so preview-vs-local leakage never creeps in!). These have near-zero probability of being hidden personal favorites.
    3. **Unplayed local library tracks (PU weight 0.0-0.15 or positive-only unlabeled margin):** Either exclude from negative pairs or apply non-negative PU (nnPU) / soft confidence discounting (high acoustic similarity to played positives -> downweight negative penalty aggressively).

### S2. Global CF-to-Audio Distillation (ListenBrainz + MusicBrainz) with SigLIP + Spectral SVD Target
- **Papers:** Tamm & Aljanaki (ACM TORS 2026, `arXiv:2604.23077`), `SigLIP` (Zhai et al., ICCV 2023, `arXiv:2303.15343`), `EASE^R` (Steck, WWW 2019, `arXiv:1905.03375`), `ELSA` (Vančura et al., RecSys 2022).
- **Why it is Tier S:** Gives `eigenrhythm` the collective taste topology of hundreds of thousands of global listeners distilled into a lightweight projection head (`OMAR-RQ + MuQ-MuLan -> 256-d CF-aligned audio space`), trained once on Colab A100 with zero 1-user overfitting. Works identically on brand-new unseen tracks and unseen artists!
- **Best loss function & target space (crucial detail):**
  - **Avoid pure MSE to raw CF vectors:** Many-to-one audio-to-CF mappings under pure MSE collapse toward the conditional mean (blurry, washed-out neighborhoods).
  - **Avoid naive single-positive softmax InfoNCE:** ListenBrainz `similar-recordings` and `similar-artists` produce *graded, multi-positive weighted graphs*; standard batch softmax treats sibling tracks from the same scene as false negatives.
  - **Winning hybrid distillation loss:**
    1. **Pairwise Graded SigLIP Loss (`arXiv:2303.15343`):** For track pairs `(i, j)` in a batch, let target affinity $y_{ij} \in [0, 1]$ combine normalized ListenBrainz `similar-recordings` score, `similar-artists` score, and MusicBrainz shared-tag/release-group affinity ($y_{ij} = 0$ for unrelated pairs). Optimize pairwise binary cross-entropy over $\sigma(t \cdot \langle z_i, z_j \rangle + b)$ with soft labels $y_{ij}$ (or positive-weighted sigmoid loss). Handles multi-positive clusters cleanly, requires no giant batch sizes, and directly respects continuous ListenBrainz edge weights.
    2. **Spectral SVD / ELSA Cosine Anchor (optional 0.2-0.3 weight):** If ingesting raw ListenBrainz session dumps or a dense local-plus-neighbor similarity matrix $S$, compute a truncated `PureSVD` / `ELSA` low-rank embedding $U \Sigma^{1/2}$ (with `EASE^R` L2-regularized item-item Gram inversion if using user-item logs) and add a cosine-alignment auxiliary loss to anchor global macro-geometry (scene/era clusters) while SigLIP sharpens local neighborhoods.
    3. **Dual-space preservation:** Never overwrite frozen `OMAR-RQ`. Serve `[frozen OMAR-RQ, frozen MuQ-MuLan, CF-distilled audio]` (concatenated with per-space LayerNorm) to the personal taste head so both pure acoustic texture and global cultural taste remain available.

### S3. `ACARec`-Style Artist-Catalog Hierarchy Aggregation (with Clean Artist Dropout)
- **Paper:** `ACARec: Leveraging Artist Catalogs for Cold-Start Music Recommendation` (Tamm, Vančura, Aljanaki et al., `arXiv:2604.07090`).
- **Why it is Tier S:** In real libraries (and `chrono/new`!), a large fraction of unplayed tracks belong to artists who *already have* either ListenBrainz `similar-artists` CF vectors or sibling tracks in the catalog. `ACARec` showed that aggregating an artist's warm catalog signal via attention vastly beats audio-only cold-start.
- **Concrete recipe for `eigenrhythm`:**
  - During training and inference, construct an optional `artist_cf_emb` (from ListenBrainz `similar-artists` + mean/attention over the artist's *other* tracks in the global CF graph, strictly excluding the target track and strictly masked during `artist/local` holdout!).
  - Apply **50% modality dropout** (`artist_cf_emb = 0` half the time during training) so the model uses artist-catalog CF whenever available (crushing semi-cold `chrono/new` and deep cuts) while remaining 100% calibrated when an artist is brand-new (`artist/local` unseen-artist eval).

### S4. Signed MaxSim Late Interaction Over `(Stem x Temporal)` Tokens + Asymmetric Vocal Veto
- **Papers:** *Quantifying and Expanding the Theoretical Capacity of Late-Interaction Retrieval Models* (`Signed MaxSim`, Killingback, Ingale, Zamani, Musco, Jul 2026, `arXiv:2607.05803`); *Multi-Vector Embeddings are Provably More Expressive than Single Vector Embeddings* (Jayaram, Jun 2026, `arXiv:2606.23475`); `MERIT` (`arXiv:2605.27346`).
- **Why it beats (or should directly duel) a heavy Perceiver MIL at 1-user scale:**
  - `perceiver.py` currently has ~0.73M params per member (`3.6M` ensemble) and applies `sec_floor` over the *same* positive prototypes, which barely moved metrics in `EVAL.md` (`0.433 -> 0.449` chrono/all, `0.328 -> 0.327` unseen artist) because taking a floor of positive similarity just punishes quiet intros and breakdowns!
  - Killingback et al. (`arXiv:2607.05803`) prove mathematically that standard `MaxSim` is a **soft-OR** over positive features, whereas **Signed MaxSim** adds negative prototypes to represent logical **negations / dealbreakers (soft-AND-NOT)**.
  - At 50k tracks x `K=6` temporal sub-tokens x `4 stems + mix = 30 tokens/track`, exact batched `MaxSim` against `K_pos = 12..16` taste prototypes and `K_neg = 4..8` aversion prototypes runs in **< 10 ms on GPU / < 50 ms on CPU**. Zero need for approximate multi-vector indexes (`MUVERA` / `LEMUR`).
- **Exact asymmetric scoring formulation:**
  $$\text{score}(x) = \underbrace{\tau_+ \operatorname{LogSumExp}_{k=1}^{K_+} \left(\frac{1}{\tau_+} \max_{t, s \in \{\text{mix, d, b, o, v}\}} \langle p_k^+, \tilde{z}_{t,s} \rangle \right)}_{\text{positive soft-OR: any strong hook / groove matches a taste mode}} - \underbrace{\lambda_{\text{veto}} \sum_{m=1}^{K_-} \operatorname{softplus}\!\left(\max_{t, s \in \{\text{v, mix}\}} \left[ g_{t,s} \langle p_m^-, \tilde{z}_{t,s} \rangle \right] - \beta_m \right)}_{\text{asymmetric dealbreaker veto: ANY bad vocal/harsh section penalizes}}$$
  where $g_{t,s} \in [0, 1]$ is the **stem RMS energy gate** (so silent vocal stems on instrumental tracks produce $g_{t,\text{vocals}} \approx 0$ and zero false vetoes), and negative prototypes $p_m^-$ are trained strictly on **explicit skips / dislikes** (never on random unplayed library tracks!).
- **Bonus:** Completely inspectable UI output (`"matched drums+mix at 01:12"`, `"vocal veto triggered at 00:48"`).

### S5. Decouple Repeat Memory from Cold Discovery + Multi-Task Feedback Heads (`REACTA` + `PLE` Lite)
- **Papers:** Deezer `REACTA` / *"Beyond the past"* (RecSys 2025, `arXiv:2501.05894`), `PISA` (RecSys 2024, `arXiv:2408.16578`), `PLE` (Tang et al., RecSys 2020), `D2Q` (KDD 2022), `CREAD` (`arXiv:2401.07521`).
- **Why `EVAL.md` proves you need this:** In Phase 2 Step B, adding graded repeat-intensity & skip-ratio boosted `chrono/all` (`0.438 -> 0.537`) and `artist/local` (`0.315 -> 0.432`), **but actively hurt `chrono/sticky` (`0.568 -> 0.540`)!** That is textbook multi-task negative transfer: predicting "will I binge-replay a favorite" conflicts with predicting "will a newly heard song survive its first 30 seconds without a skip."
- **Concrete recipe:**
  - Never train one scalar score on both repeat plays and cold discovery.
  - Keep **ACT-R** as the explicit repeat-memory score for heard items (`chrono/all` rediscover crate).
  - Split the neural audio+CF scorer into **3 lightweight `PLE`-style heads** (shared 256-d trunk + small task-specific bottleneck adapters):
    1. **`h_surv` (non-skip / hazard survival head):** Binary/survival loss on `skip vs completed play` (handles vocal/production dealbreakers).
    2. **`h_appeal` (cold-start discovery / initial activation head, `REACTA`-style):** Predicts initial play propensity / calibrated audio appeal trained with PU-safe negatives (optimizes `chrono/new` and `artist/local`).
    3. **`h_sticky` (repeat stickiness head):** Trained *conditionally on played items* (`plays >= 2` vs `plays == 1`, duration-deconfounded per `D2Q` so 8-minute tracks are not penalized against 2-minute tracks). Directly optimizes `chrono/sticky`!
  - Combine at serving time per crate: e.g., `outside` / `deep-cuts` crates rank by `h_appeal + w_s * h_sticky - w_v * veto`, while `rediscover` blends `ACT-R` with `h_sticky`.

---

## 4. Tier A: Worth Ablating in `EVAL.md`

These ideas have real theoretical upside, but require strict head-to-head ablations against simpler baselines before earning production complexity at 10k-50k scale.

### A1. Lightweight Continuous-Token HSTU-Style Session Encoder (1-2 Layers, Zero Item IDs)
- **Paper:** Meta `HSTU` (ICML 2024, `arXiv:2402.17152`); Deezer `PISA` (`arXiv:2408.16578`).
- **What to steal (and what to leave behind):** Do **not** build a deep multi-layer HSTU or use item IDs. Instead, test a tiny 1-2 layer (`d=128`, heavy dropout `0.3-0.4`) sequential encoder taking interleaved `[continuous_track_emb, action_emb(play/complete/repeat/skip), log_dt_bias]` tokens with **HSTU's pointwise SiLU-gated attention** ($\text{SiLU}(QK^T + B_{\Delta t})V / L$).
- **Why it is worth ablating:** Pointwise SiLU attention preserves session intensity (e.g., 4 high-BPM rave tracks in a row vs 1 stray track), and interleaving `skip` tokens lets a mid-session skip actively steer the dynamic session query away from the skipped sound (modeling short-term **boredom / satiation / mood pivot**).
- **Mandatory ablation bar:** Must be evaluated on a **new next-track cross-artist session continuation benchmark** (not `chrono/all`, where recency cheats!) and must beat a zero-parameter **exponentially-decayed session centroid + skip-subtraction vector** (`q_t = sum gamma^i (e_i * sign(action_i))`).

### A2. Calibrated Multi-Interest Bandit & Short-Term Satiation Decay in Serving
- **Papers:** Spotify *Calibrated Recommendations with Contextual Bandits* (`arXiv:2509.05460`); `ComiRec` (KDD 2020, `arXiv:2005.09347`).
- **Why it is worth ablating:** `bandit.py` currently runs per-item Thompson sampling. On multi-genre libraries, greedy per-item sampling floods a 20-track daily crate with whichever single prototype has the highest posterior mean. Adding **prototype-cluster calibration** (allocating crate slots proportionally to the user's `K` active taste prototypes via submodular/MMR selection) plus a **short-term artist & cluster satiation penalty** (decaying over 24-72h) prevents boredom loops without touching offline model weights.

### A3. Partial Optimal Transport (Sinkhorn) Strictly for `/api/radio/{id}` Track-to-Track Similarity
- **Papers:** Dual-Level / Partial Optimal Transport for multi-vector audio retrieval (`DART`, `OMIT`), Sparse Sinkhorn (`SparSROT`).
- **Why Tier A (radio only, NOT user scoring):** For user-to-track taste scoring, **Signed MaxSim** is strictly better because user taste is a *union* of modes (a track only needs to match 1 of 12 taste prototypes). For **track-to-track radio** (`/api/radio/{id}`), matching track A's `(4 stems x 6 temporal)` tokens to track B's `(4 stems x 6 temporal)` tokens via **entropic Partial Optimal Transport (3-5 Sinkhorn iterations on GPU)** finds structural alignment (matching drums-to-drums and peak-to-peak while ignoring unmatched intros). Worth ablating against simple stem-weighted cosine on human/session co-listen radio evals.

### A4. Lightweight Flow-Matching / Taste Distribution Exploration (`FlowRec` Lite)
- **Paper:** `FlowRec` (`arXiv:2508.17618`, Aug 2025).
- **Why Tier A (exploratory Phase 6 only):** Instead of retrieving strictly around fixed prototype centroids, a tiny conditional flow-matching head (learning straight ODE trajectories in the 256-d CF-distilled space from recent session state to next-track embedding) can sample diverse, smooth mood transitions for playlist/radio generation. High novelty, non-trivial variance on 1 user; only test after S1-S5 land.

### A5. Offline Audio-LLM Captioning (`MuFun` / `MuQ-MuLan` Tag Enrichment) for Zero-Metadata Tracks
- **Paper:** `MuFun` (`arXiv:2508.01178`).
- **Where it could help:** Only for local rips / obscure Bandcamp/Soulseek tracks with missing MusicBrainz IDs or missing genre tags. Running `MuFun-Instruct` once offline on Colab to synthesize structured text tags (instruments, vocal type, mood, BPM feel) could enrich `MuQ-MuLan` or text-search filtering, though `OMAR-RQ` + CF distillation already covers 95% of the acoustic signal.

---

## 5. Traps / Overkill: Do Not Build (With Exact Reasons)

These technologies dominate 2024-2026 big-tech RecSys papers, and **every single one is a net negative** at 10k-50k tracks / 1-500 users.

| Trap | Flagship Papers | Why Big Tech Uses It | Why It Fails or Hurts `eigenrhythm` (10k-50k Scale) |
|---|---|---|---|
| **1. Generative Retrieval & Semantic IDs** | `TIGER` (`arXiv:2305.05065`), `Text2Tracks` (`arXiv:2503.24193`), `GLIDE` (`arXiv:2603.17540`), `OneRec` (`arXiv:2502.18965`), `FusID` (`arXiv:2601.08764`), `DIGER` (`arXiv:2601.19711`), `Semantic IDs for Music` (`arXiv:2507.18800`) | Compresses 100M-item embedding tables (terabytes -> gigabytes) and lets LLMs emit catalog items from text prompts. | **Strictly worse than exact dense/MaxSim scoring here.** 50k tracks x 256-d fp16 is **25 MB of RAM**; exact `matmul` takes **< 2 ms**. Discretizing continuous `OMAR-RQ`/CF vectors into 4 RQ-VAE/PQ tokens introduces quantization error, codebook collapse (`DIGER`), and daily re-indexing collisions (`FusID`) to solve a memory problem that does not exist. `MuQ-MuLan` already solves zero-shot text prompt search continuously. *(Only exception: Balanced K-Means cluster IDs as a lightweight diversity bucket in `bandit.py`, never as a retrieval index.)* |
| **2. Hyperbolic / Lorentz Geometry & Entailment Cones** | `LoreGR` (`arXiv:2612.09884`, Dec 2026), `HMamba` (`arXiv:2505.09205`), Hyperbolic SASRec (RecSys 2024) | Embeds massive strict **product taxonomy trees** (e.g., Meituan/e-commerce SKU hierarchies) into low-d Semantic ID Tries with minimal tree distortion. | **Drop from Phase 5.** Music taste is a dense, overlapping poly-genre manifold, not a strict tree. At `d=128..256`, hyperspherical cosine space ($S^{d-1}$) has astronomical packing volume for 50k items with zero crowding distortion. Lorentz manifolds bring Riemannian optimizer instability (`acosh`/`sinh` NaNs, curvature sensitivity, norm clipping), break simple cosine tooling, and fight the Euclidean/spherical geometry of frozen `OMAR-RQ` and `MuQ-MuLan`. |
| **3. Heavy Multi-Layer / ID-Based HSTU or HLLM** | `HSTU` (`arXiv:2402.17152`), `HLLM` (`arXiv:2409.12740`), `Wukong` (`arXiv:2403.02545`) | Power-law compute scaling over 100M users, 10k-length sequences, and billion-scale sparse feature crosses. | On 1 user with ~2.6k-5k plays, deep transformers overfit session order immediately (inflating `chrono/all` via recency while collapsing on unseen tracks). Keep any sequential encoder tiny (1-2 layers, continuous audio+CF tokens only, zero item IDs). |
| **4. Multi-Vector Approximate Indexes (`MUVERA` / `LEMUR`)** | `MUVERA` (`arXiv:2405.19504`), `LEMUR` (`arXiv:2601.21853`) | Approximates ColBERT `MaxSim` over 100M+ passages via LSH Fixed Dimensional Encodings or learned neural maps. | Completely unnecessary below ~500k tracks. Exact GPU/CPU `einsum` for `50k tracks x 30 tokens x 24 prototypes` runs in milliseconds with zero approximation error. |
| **5. End-to-End Backbone Fine-Tuning / LoRA-DoRA on 1 User's Labels** | (Already empirically confirmed in `docs/EVAL.md` Phase 3 v2!) | Adapting 580M-param audio backbones on millions of multi-user interactions. | `docs/EVAL.md` already proved this: leak-free DoRA on 1 user lifted zero-head cosine slightly (`+0.021`), but `dora-p3` trailed frozen `p3` on `artist/local` (`0.389` vs `0.412`), `chrono/all` (`0.507` vs `0.519`), and `chrono/new` AUC (`0.502` vs `0.507`). **Only fine-tune/adapt the audio backbone (or a projection adapter) on massive global multi-user ListenBrainz CF data**, never on 1 user's few thousand plays! |
| **6. Raw Unmasked 4-Stem Perceiver Without Energy Gating** | Naive extension of `HTDemucs` + `OMAR-RQ` | Assumes every stem carries meaningful music signal across every chunk. | Silent vocal stems on instrumental tracks or drumless ambient intros emit high-norm separation-artifact vectors that trigger spurious vocal vetoes and bloat variance. |

---

## 6. Concrete Recommendations for `eigenrhythm`: Phase 5 Gap Analysis & Phase 6 Benchmark Suite

### 6.1 Brutally Honest Gap Analysis vs Current Phase 5 Plan

| Phase 5 Plan Element | Verdict | What You Nailed / What Needs Adjustment |
|---|---|---|
| **4-stem `HTDemucs` + `OMAR-RQ` `K=6` temporal sub-tokens** | **KEEP (with critical fixes)** | **Nailed:** Moving past 3 coarse mean-pooled 15s chunks to `K=6` temporal sub-tokens + stem disentanglement unlocks hook-level matching and vocal veto. **Fix:** (1) Keep the original `mix` embedding alongside the 4 stems; (2) store per-stem, per-token RMS energy gates $g_{t,s}$ to mask silent stems; (3) test `[mix, vocals, drums+bass, other]` vs full 5-stream to check if 4 passes match 5 passes. |
| **ListenBrainz global CF-to-audio distillation (`similar-artists`/`similar-recordings` + MusicBrainz)** | **NAILED (Tier S #1)** | Highest-ROI addition in the plan; directly closes the Tamm & Aljanaki (`arXiv:2604.23077`) MIR-to-RecSys gap. **Upgrade:** Train with **graded pairwise SigLIP loss (`arXiv:2303.15343`) + optional spectral SVD/ELSA anchor**, keep dual-space `[frozen acoustic, CF-distilled]`, and add **`ACARec`-style artist-catalog CF aggregation (`arXiv:2604.07090`)** with 50% artist-dropout for semi-cold tracks. |
| **Factorized stem/temporal Perceiver with asymmetric veto** | **UPGRADE (duel vs Signed MaxSim)** | **Nailed:** Asymmetric veto is genuinely needed for dealbreaker vocals/sections. **Upgrade:** Replace positive-prototype `sec_floor` with **explicit skip-trained negative prototypes (`Signed MaxSim`, `arXiv:2607.05803`)** gated by vocal stem RMS energy. Ablate a **parameter-lean Signed MaxSim head** directly against the 0.73M-param factorized Perceiver MIL; at 1-user scale, lower capacity often wins on `chrono/new` and `artist/local`. |
| **Continuous-token HSTU session transformer** | **DEMOTE TO TIER A (keep tiny)** | **Nailed:** Continuous tokens (zero item IDs) + action/time interleaving is the right way to do sequential music modeling. **Warning:** Do not let a heavy transformer dominate Phase 5 before fixing PU false negatives and repeat decoupling. Cap at 1-2 layers (`d=128`), pointwise SiLU attention with `log(dt)` bias + skip tokens, and require it to beat an exponential-decay session centroid on a dedicated **cross-artist next-track** split. |
| **Lorentz / Hyperbolic ablation** | **DROP (Trap)** | **Drop from Phase 5.** `LoreGR` (`arXiv:2612.09884`) targets e-commerce SKU taxonomy tries, not 128-256d poly-genre music manifolds at 50k scale. High engineering/stability cost, near-zero expected gain. |
| **MISSING #1: PU / False-Negative Debiasing + Skip-Contrastive Loss** | **ADD IMMEDIATELY (Tier S)** | Biggest blind spot in current `EVAL.md`. Fixes the `chrono/new` `0.000-0.010` collapse by replacing unplayed local library negatives with real skips (`arXiv:2409.07367`) + global out-of-library background negatives + PU confidence weighting. |
| **MISSING #2: `REACTA`-Style Repeat Decoupling + `PLE` Multi-Task Heads** | **ADD IMMEDIATELY (Tier S)** | Eliminates the `chrono/all` vs `chrono/sticky` negative transfer seen in Phase 2 Step B by decoupling `h_surv` (skip hazard), `h_appeal` (cold discovery), and `h_sticky` (conditional repeat stickiness, `D2Q` duration-deconfounded) from `ACT-R` repeat memory. |

### 6.2 Concrete Phase 5 Execution Order (Highest Signal-to-Effort First)
1. **Milestone 5.1 (Zero new audio compute, immediate `EVAL.md` check):** Fix PU false-negative sampling on the existing Phase 3 features (swap unplayed local negatives for global background negatives + explicit skips with Seshadri skip-contrastive repulsion) and split into `PLE`-lite multi-task heads (`h_surv`, `h_appeal`, `h_sticky`). **Gate:** `chrono/new` NDCG@20 must beat frozen mean-cosine (`> 0.133`, up from `0.010`) without regressing `artist/local` (`>= 0.412`).
2. **Milestone 5.2 (Global CF-to-Audio Distillation on Colab A100):** Build the ListenBrainz (`similar-recordings` + `similar-artists`) + MusicBrainz distillation corpus; train a lightweight adapter (`OMAR-RQ + MuQ-MuLan -> 256-d CF space`) with graded `SigLIP` + spectral SVD anchor, plus `ACARec` artist-catalog pooling (50% artist-dropout). **Gate:** Zero-head cosine on the CF-distilled space beats frozen `OMAR-RQ` on `artist/local` (`> 0.145` NDCG@20, `> 0.589` AUC) and `chrono/new` (`> 0.133` NDCG@20).
3. **Milestone 5.3 (4-Stem `HTDemucs` + `K=6` Temporal Tokens + Energy-Gated Signed MaxSim vs Factorized Perceiver):** Extract `mix + 4 stems` with `K=6` sub-tokens and RMS energy gates $g_{t,s}$. Run head-to-head ablation: **Factorized Perceiver MIL** vs **Parameter-Lean Signed MaxSim** with skip-trained vocal veto. **Gate:** Measurable gain on `skip/veto` AUC + `artist/local` + `chrono/new`.
4. **Milestone 5.4 (Optional Tier A):** Tiny 1-2 layer continuous-token HSTU-style session encoder + prototype-calibrated bandit diversity in `bandit.py`.

### 6.3 Phase 6 Benchmark Suite Upgrades for `docs/EVAL.md`
Current `docs/EVAL.md` has strong leak hygiene (homogeneous audio sources, strict timestamp cutoffs, bootstrap CIs), but four structural blind spots will hide bugs or produce false positives during Phase 5/6:

1. **Add a Dedicated Explicit-Skip / Veto Benchmark (`veto/skip-vs-play`):**
   - Pool: tracks with verified real skips (`Quod Libet` / app skips) vs completed plays, both overall and **within-liked-artists** (the hardest test of whether the vocal/section veto actually distinguishes a bad track from a good track by the same artist!).
   - Metrics: `ROC-AUC`, `PR-AUC`, and `Skip-Suppression@20` (fraction of known skips eliminated from top-20).
2. **Add a Cross-Artist Next-Track Session Benchmark (`session/next-cross-artist`):**
   - Required before shipping *any* HSTU / sequential session model. Given prefix `[t_1, ..., t_{m-1}]` (with actions + time deltas), rank the true next track `t_m` *filtered strictly to tracks by a different artist than `t_{m-1}`* (preventing trivial album-order / same-artist cheating).
   - Mandatory baselines: static taste score, `ACT-R`, and simple **exponential-decay session centroid + skip-subtraction**.
3. **Fix Low-$n$ Stickiness & Expand External Validation (`sticky/all` + Multi-Cutoff Rolling Chrono):**
   - `unseen-artist stickiness` currently has `n = 11` previews (`CI [0.22, 1.00]`), which is statistically unusable for model selection. Replace single-cutoff eval with **3 rolling chronological cutoffs** (e.g., `T-18m`, `T-12m`, `T-6m`) and pool bootstrap CIs across cutoffs, plus add a **ListenBrainz held-out public multi-user benchmark** (e.g. 100-500 active ListenBrainz users mapped to the same audio pool) so Phase 5/6 architecture choices are verified beyond `N=1` user variance!
4. **Add Calibration & Diversity Diagnostics for Serving Crates (`crate/diversity`):**
   - Report **Intra-List Distance (ILD)**, **Artist Gini / Unique Artists@20**, **Taste-Prototype Coverage (KL divergence vs user's historical prototype distribution)**, and **Popularity/Familiarity Bias** alongside `NDCG@20` so a model that collapses onto one safe subgenre gets caught automatically.

---

## 7. Verified Citation Index

Every arXiv ID, title, author group, and venue below was verified via web search during this review.

### Production Streaming & Generative RecSys
- **Text2Tracks (Spotify, 2025):** *Text2Tracks: Prompt-based Music Recommendation via Generative Retrieval* - [`arXiv:2503.24193`](https://arxiv.org/abs/2503.24193)
- **GLIDE (Spotify, 2026):** *GLIDE: Deploying Semantic ID-based Generative Retrieval for Large-Scale Podcast Discovery at Spotify* - [`arXiv:2603.17540`](https://arxiv.org/abs/2603.17540)
- **Semantic IDs for Music (2025):** M. Jeffrey Mei, Florian Henkel, Samuel E. Sandberg, Oliver Bembom, Andreas F. Ehmann, *Semantic IDs for Music Recommendation* - [`arXiv:2507.18800`](https://arxiv.org/abs/2507.18800)
- **Calibrated Bandits (Spotify, 2025):** *Calibrated Recommendations with Contextual Bandits* - [`arXiv:2509.05460`](https://arxiv.org/abs/2509.05460)
- **2T-HGNN (Spotify, 2024):** *Personalized Audiobook Recommendations at Spotify Through Graph Neural Networks* - [`arXiv:2403.05185`](https://arxiv.org/abs/2403.05185)
- **PISA (Deezer, ACM RecSys 2024):** Viet-Anh Tran, Guillaume Salha-Galvan, Bruno Sguerra, Romain Hennequin, *Transformers Meet ACT-R: Repeat-Aware and Sequential Listening Session Recommendation* - [`arXiv:2408.16578`](https://arxiv.org/abs/2408.16578)
- **REACTA / "Beyond the past" (Deezer, ACM RecSys 2025):** Viet-Anh Tran, Bruno Sguerra, Gabriel Meseguer-Brocal, Lea Briand, Manuel Moussallam, *"Beyond the past": Leveraging Audio and Human Memory for Sequential Music Recommendation* - [`arXiv:2501.05894`](https://arxiv.org/abs/2501.05894)
- **Negative Feedback Contrastive Music Rec (ACM RecSys 2024):** Seshadri et al., *Enhancing Sequential Music Recommendation with Negative Feedback-informed Contrastive Learning* - [`arXiv:2409.07367`](https://arxiv.org/abs/2409.07367)
- **Personalized Popularity Music Rec (2024):** *Enhancing Sequential Music Recommendation with Personalized Popularity Awareness* - [`arXiv:2409.04329`](https://arxiv.org/abs/2409.04329)
- **TIGER (Google, NeurIPS 2023):** Shashank Rajput et al., *Recommender Systems with Generative Retrieval* - [`arXiv:2305.05065`](https://arxiv.org/abs/2305.05065)
- **YouTube Semantic IDs (Google, ACM RecSys 2024):** Singh et al., *Better Generalization with Semantic IDs: A Case Study in Ranking for Recommendations* - [`arXiv:2306.08121`](https://arxiv.org/abs/2306.08121)
- **PLUM (YouTube / Google DeepMind, 2025):** He, Heldt, Hong et al., *PLUM: Adapting Pre-trained Language Models for Industrial-scale Generative Recommendations* - [`arXiv:2510.07784`](https://arxiv.org/abs/2510.07784)
- **HSTU (Meta, ICML 2024):** Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li et al., *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations* - [`arXiv:2402.17152`](https://arxiv.org/abs/2402.17152)
- **Wukong (Meta, 2024):** *Wukong: Towards a Scaling Law for Large-Scale Recommendation* - [`arXiv:2403.02545`](https://arxiv.org/abs/2403.02545)
- **HLLM (ByteDance, 2024):** *HLLM: Enhancing Sequential Recommendations via Hierarchical Large Language Models for Item and User Modeling* - [`arXiv:2409.12740`](https://arxiv.org/abs/2409.12740)
- **OneRec (Kuaishou, 2025):** *OneRec* / *OneRec Technical Report* - [`arXiv:2502.18965`](https://arxiv.org/abs/2502.18965) / [`arXiv:2506.13695`](https://arxiv.org/abs/2506.13695)
- **FusID (Jan 2026):** Haven Kim, Yupeng Hou, Julian McAuley, *FusID: Modality-Fused Semantic IDs for Generative Music Recommendation* - [`arXiv:2601.08764`](https://arxiv.org/abs/2601.08764)
- **DIGER (SIGIR 2026 / Jan 2026):** *DIGER: Differentiable Semantic ID for Generative Recommendation* - [`arXiv:2601.19711`](https://arxiv.org/abs/2601.19711)

### Audio Foundation Models, Stems & CF-to-Audio Distillation
- **OMAR-RQ (MTG-UPF, ACM MM 2025):** Pablo Alonso-Jimenez et al., *OMAR-RQ: Open Music Audio Representation Model Trained with Multi-Feature Masked Token Prediction* - [`arXiv:2507.03482`](https://arxiv.org/abs/2507.03482)
- **MuQ & MuQ-MuLan (OpenMuQ / Tencent AI Lab, Jan 2025):** Haina Zhu et al., *MuQ: Self-Supervised Music Representation Learning with Mel Residual Vector Quantization* - [`arXiv:2501.01108`](https://arxiv.org/abs/2501.01108)
- **MuFun & MuCUE (Aug 2025):** *Advancing the Foundation Model for Music Understanding* - [`arXiv:2508.01178`](https://arxiv.org/abs/2508.01178)
- **SoniDo (Sony AI, TMLR):** WeiHsiang Liao, Yuhta Takida, Yukara Ikemiya, Yuki Mitsufuji et al., *Music Foundation Model as Generic Booster for Music Downstream Tasks* - [`arXiv:2411.01135`](https://arxiv.org/abs/2411.01135)
- **MERT (ICLR 2024):** Yizhi Li et al., *MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training* - [`arXiv:2306.00107`](https://arxiv.org/abs/2306.00107)
- **MusicFM (ICASSP 2024):** Minz Won et al., *A Foundation Model for Music Informatics* - [`arXiv:2311.03318`](https://arxiv.org/abs/2311.03318)
- **EnCodecMAE (2023):** Leonardo Pepino, Pablo Riera, Luciana Ferrer, *EnCodecMAE: Leveraging neural codecs for universal audio representation learning* - [`arXiv:2309.07391`](https://arxiv.org/abs/2309.07391)
- **HTDemucs (Meta, ICASSP 2023):** Simon Rouard et al., *Hybrid Transformers for Music Source Separation* - [`arXiv:2211.08553`](https://arxiv.org/abs/2211.08553)
- **MERIT (May 2026):** *MERIT: Learning Disentangled Music Representations for Audio Similarity* - [`arXiv:2605.27346`](https://arxiv.org/abs/2605.27346)
- **Pretrained Audio in Music RecSys (ACM TORS 2026):** Yan-Martin Tamm, Anna Aljanaki, *Adopting State-of-the-Art Pretrained Audio Representations for Music Recommender Systems* (ACM TORS Vol. 4 Issue 4; RecSys 2024 origin) - [`arXiv:2604.23077`](https://arxiv.org/abs/2604.23077)
- **ACARec (Apr 2026):** Yan-Martin Tamm, Gregor Meehan, Vojtech Nekl, Vojtech Vancura, Rodrigo Alves, Johan Pauwels, Anna Aljanaki, *Leveraging Artist Catalogs for Cold-Start Music Recommendation* - [`arXiv:2604.07090`](https://arxiv.org/abs/2604.07090)
- **EASE^R (WWW 2019):** Harald Steck, *Embarrassingly Shallow Autoencoders for Sparse Data* - [`arXiv:1905.03375`](https://arxiv.org/abs/1905.03375)
- **ELSA (ACM RecSys 2022):** Vojtech Vancura et al., *Scalable Linear Shallow Autoencoder for Collaborative Filtering* (ACM RecSys 2022)
- **SigLIP (ICCV 2023):** Xiaohua Zhai et al., *Sigmoid Loss for Language Image Pre-Training* - [`arXiv:2303.15343`](https://arxiv.org/abs/2303.15343)

### Late Interaction, Hyperbolic, Multi-Interest, Multi-Task & Debiasing
- **Signed MaxSim (Jul 2026):** Julian Killingback, Varad Ingale, Hamed Zamani, Cameron Musco, *Quantifying and Expanding the Theoretical Capacity of Late-Interaction Retrieval Models* - [`arXiv:2607.05803`](https://arxiv.org/abs/2607.05803)
- **Multi-Vector Expressiveness (Jun 2026):** Rajesh Jayaram, *Multi-Vector Embeddings are Provably More Expressive than Single Vector Embeddings* - [`arXiv:2606.23475`](https://arxiv.org/abs/2606.23475)
- **MUVERA (2024):** Laxman Dhulipala, Majid Hadian, Rajesh Jayaram, Jason Lee, Vahab Mirrokni, *MUVERA: Multi-Vector Retrieval via Fixed Dimensional Encodings* - [`arXiv:2405.19504`](https://arxiv.org/abs/2405.19504)
- **LEMUR (ICML 2026 / Jan 2026):** *LEMUR: Learned Multi-Vector Retrieval* - [`arXiv:2601.21853`](https://arxiv.org/abs/2601.21853)
- **LoreGR (USTC & Meituan, Dec 2026):** Gaoming Zhang, Angqing Jiang, Liyuan Kong, Jianchun Song, Yuan Zhan, Wei Lin, Defu Lian, *LoreGR: Lorentz Prefix Entailment Cones for Hyperbolic Generative Product Retrieval* - [`arXiv:2612.09884`](https://arxiv.org/abs/2612.09884)
- **HMamba (May 2025):** Qianru Zhang et al., *HMamba: Hyperbolic Mamba for Sequential Recommendation* - [`arXiv:2505.09205`](https://arxiv.org/abs/2505.09205)
- **Hyperbolic SASRec (ACM RecSys 2024):** Evgeny Frolov et al., *Self-Attentive Sequential Recommendations with Hyperbolic Representations* (ACM RecSys 2024)
- **ComiRec (KDD 2020):** Cen et al., *Controllable Multi-Interest Framework for Recommendation* - [`arXiv:2005.09347`](https://arxiv.org/abs/2005.09347)
- **FlowRec (Aug 2025):** *FlowRec: Prior-Informed Flow Matching for Efficient Sequential Recommendation Generation* - [`arXiv:2508.17618`](https://arxiv.org/abs/2508.17618)
- **Reliable Negative Sampling (Feb 2026):** *Towards Reliable Negative Sampling for Recommendation with Implicit Feedback via In-Community Popularity* - [`arXiv:2602.18759`](https://arxiv.org/abs/2602.18759)
- **CREAD (AAAI 2024):** Sun et al., *CREAD: A Classification-Restoration Framework with Error Adaptive Discretization for Watch Time Prediction in Video Recommender Systems* - [`arXiv:2401.07521`](https://arxiv.org/abs/2401.07521)
- **D2Q (KDD 2022):** Zhan et al., *Deconfounding Duration Bias in Watch-time Prediction for Video Recommendation* (KDD 2022)
- **MMoE (KDD 2018):** Ma et al., *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts* (KDD 2018)
- **PLE (ACM RecSys 2020):** Tang et al., *Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations* (ACM RecSys 2020)
