# EigenRhythm: Architecture, Scientific Basis, Benchmarks & Roadmap

*Self-contained technical overview of `eigenrhythm`, an open-source, audio-first, stem-disentangled personal music discovery engine. Designed to be readable directly or dropped into an LLM for deep Q&A.*

---

## 1. Core Thesis: Why Build This When Spotify & YouTube Music Exist?

Commercial streaming algorithms (Spotify, YouTube Music, Apple Music) are extraordinarily strong at one thing and structurally misaligned on another:

- **What Big Streaming Optimizes (Retention):**
  - 90%+ of Spotify/YTM's predictive power comes from **ID-based behavioral collaborative filtering (CF)** over 500M-600M users' playlists, streams, and skips (two-tower models, GNNs like `2T-HGNN`, contextual bandits like `BaRT`).
  - Their production objective is **minimize short-term skip rate and maximize passive session length** (plus commercial/editorial incentives like Discovery Mode).
  - Under a retention loss, playing a safe 6.5/10 track you have heard 40 times (~5% skip risk) beats taking a swing on a bold, unheard underground track (~40% skip risk, ~20% 9.5/10 obsession payoff). That is why Autoplay and Supermix decay into repetitive comfort loops.
  - Their audio models are lightweight cold-start fallbacks. Running heavy 4-stem source separation (`HTDemucs`) + 580M-parameter temporal transformers (`OMAR-RQ`) + per-user multi-vector token indexes across 100M+ tracks for 600M users costs tens of millions of dollars for marginal retention lift when playlist CF already carries mainstream hits.

- **What `eigenrhythm` Optimizes (Unheard Discovery + Dealbreaker Selectivity):**
  - **Honest scope boundary:** On warm mainstream hits with millions of listeners, Spotify's 600M-user playlist graph wins. `eigenrhythm` is built to beat commercial CF and academic baselines on **cold-start, long-tail, unseen-artist, and non-streaming underground tracks** (Bandcamp, SoundCloud, doujin/indie CDs, Soulseek, zero-play uploads where platform CF is thin or empty) and **within-artist vocal/arrangement selectivity**.
  - Instead of minimizing passive skips via repeats, `eigenrhythm` optimizes **unheard repeat-obsession (`stickiness`) minus explicit dealbreakers** (e.g., rejecting a track with a 10/10 beat and 2/10 grating vocals), while keeping repeat memory (`ACT-R`) strictly decoupled from cold discovery.
  - **Genre-agnostic by design:** Zero hardcoded genre tags or taxonomies. Works purely on continuous acoustic, stem, temporal, and global co-listening geometry shaped by each user's own history.

---

## 2. How It Works: The 4-Layer Frontier Architecture

From raw audio file to final ranked track, `eigenrhythm` separates **universal music perception** (heavy, shared across all users) from **personal taste** (tiny ~200k-parameter model trained locally in ~5 seconds on CPU):

### Layer 1: Frozen Pretrained Ears (Multi-Section + 4-Stem + Temporal Sub-Tokens)
Rather than squashing a single 30-second preview into one flat vector (which misses drops, late vocal entries, and blurs bad vocals with good drums), `eigenrhythm` extracts rich structural audio tokens:

1. **3x15s Structural Chunking (`early`, `peak`, `late`):** Resolves full audio via local library or pluggable cascade (`deezer -> itunes -> yt-dlp -> slskd`) and extracts three 15-second structural windows.
2. **4-Stem Source Separation via `HTDemucs` (`arXiv:2211.08553`):** Splits each chunk into `vocals`, `drums`, `bass`, and `other` (melody/harmony/synths) while **preserving the original clean `mix`** (5 streams total).
   - **Critical RMS Energy Gate ($g_{t,s} \in [0, 1]$):** Audio encoders pretrained on full mixes emit high-norm separation-artifact noise when fed a near-silent `vocals` stem from an instrumental track. We compute per-stem, per-chunk RMS energy and stem-to-mix energy ratio gates $g_{t,s}$ so silent stems are masked to `~0` and never trigger false vocal vetoes.
3. **Hierarchical Temporal Acoustics via `OMAR-RQ` (`arXiv:2507.03482`, ACM MM 2025):** A ~580M-param open-weight Conformer pretrained on 330,000+ hours of music via multi-feature FSQ masked token prediction (beats MERT, MusicFM, and EnCodecMAE across MIR benchmarks).
   - Extracts **3 depth hierarchies**: shallow layers `0..7` (timbre/mix texture), mid layers `8..15` (rhythm/harmony/chords), and deep layers `16..23` (high-level structure/semantics).
   - Preserves **`K=6` uniform temporal sub-tokens per 15s chunk** (up to 18 temporal slices per track) instead of mean-pooling 375 frames into 1 flat vector, plus active per-stem embeddings.
4. **Music-Text Semantic Alignment via `MuQ-MuLan` (`arXiv:2501.01108`, Jan 2025):** Joint audio-text model pretrained on 160,000+ hours of music, enabling continuous zero-shot vibe/text search without discrete tag taxonomies.

*(Note: Why not train raw waveform encoders from scratch? Pretraining on 330k hours costs $100k+ in GPU compute. In Phase 7, we distill this entire 3-model teacher stack into ONE fast ~100-150M single-pass encoder so end users never run `HTDemucs` or 3 models.)*

### Layer 2: Universal Global Taste Bridge (Closing the MIR-to-RecSys Disparity)
- **The Scientific Problem:** Tamm & Aljanaki (`ACM TORS 2026`, `arXiv:2604.23077`) proved that MIR SOTA audio embeddings do not translate linearly to RecSys SOTA. Raw audio models group tracks by timbre and tempo, whereas human listening taste follows cultural scenes, eras, production aesthetics, and vocal attitude that cut across acoustic clusters. Meanwhile, a single user's ~1,500 plays is too small to reshape a 2,304-d foundation space without overfitting (empirically confirmed in our Phase 3 DoRA ablation, where single-user backbone adaptation lost to frozen features on unseen artists: `0.389` vs `0.412` NDCG@20).
- **Our Solution (Global Multi-User CF-to-Audio Distillation):**
  - Pull real multi-user session collaborative-filtering edges from **ListenBrainz Labs** (`labs.api.listenbrainz.org/similar-recordings` and `/similar-artists`, free/public/no-auth, computed from millions of real listening sessions) plus **MusicBrainz** compilation/label/release-group co-occurrence.
  - Train a **universal taste projector** mapping `(mix + 4-stem + dynamics) -> 256-d global taste space` using **graded pairwise `SigLIP` loss** (`arXiv:2303.15343`) plus an optional spectral SVD/`ELSA` anchor. Unlike MSE (which blurs to conditional means) or single-positive softmax InfoNCE (which treats scene-siblings as false negatives), graded pairwise SigLIP respects continuous multi-positive co-listening weights natively.
  - **Dual-space preservation:** Concatenate `[frozen OMAR-RQ, frozen MuQ-MuLan, CF-distilled taste]` so both fine acoustic texture and global human taste geometry remain available. Even a zero-play SoundCloud/Bandcamp upload lands in human co-listening space purely from its sound.
  - **`ACARec` Artist-Catalog Pooling (`arXiv:2604.07090`, Apr 2026):** Many "cold-start" tracks are actually semi-cold (zero track plays, but the artist has warm CF neighbors). Attention-pooling warm artist-level CF embeddings with **50% modality dropout** during training boosts semi-cold tracks while keeping brand-new unseen artists 100% calibrated.

### Layer 3: Personal Taste Brain (~200k Params, Zero-Drift 5-Second CPU Retraining)
Every user's personal model is small, interpretable, and retrained cleanly from scratch nightly (or after N new plays/skips) with **recency-decay sample weights** (e.g., 6-12 month half-life with a ~0.15-0.20 floor), avoiding continual-learning weight drift while smoothly adapting as taste evolves:

1. **Positive-Unlabeled (PU) False-Negative Debiasing + Skip-Contrastive Loss (`arXiv:2409.07367`, `arXiv:2602.18759`):**
   - Standard pairwise sampling treats random unplayed library tracks as negatives, poisoning pure discovery (`chrono/new`) because unplayed library tracks contain future positives.
   - We enforce a 3-tier negative hierarchy: (a) **explicit real skips** (weight `1.0` + skip-contrastive repulsion), (b) **out-of-library global background negatives** (weight `0.5-0.7`, domain-matched), and (c) unplayed local library tracks excluded or aggressively PU-discounted (`0.0-0.15`).
2. **Energy-Gated `Signed MaxSim` (`arXiv:2607.05803`, Jul 2026) vs Factorized Perceiver MIL:**
   - Standard `MaxSim` is a **soft-OR** over positive features; `Signed MaxSim` adds explicit skip-trained negative prototypes to express logical **negations / dealbreakers (soft-AND-NOT)**:
     $$\text{score}(x) = \tau_+ \operatorname{LogSumExp}_{k=1}^{K_+} \left(\frac{1}{\tau_+} \max_{t, s} \langle p_k^+, \tilde{z}_{t,s} \rangle \right) - \lambda_{\text{veto}} \sum_{m=1}^{K_-} \operatorname{softplus}\!\left(\max_{t, s \in \{\text{v, mix}\}} \left[ g_{t,s} \langle p_m^-, \tilde{z}_{t,s} \rangle \right] - \beta_m \right)$$
   - `K_pos = 12..16` taste prototypes catch multi-genre tastes and weird genre mashups (e.g., breakcore drums matching prototype A + jazz melody matching prototype B).
   - `K_neg = 4..8` aversion prototypes (tiny capacity, high margin $\beta_m$, RMS-gated by $g_{t,s}$) prevent overfitting on small skip counts while actively vetoing grating vocals or harsh sections.
   - Exact scoring across 50k tracks x 30 tokens runs in **<10 ms on GPU / <50 ms on CPU** (zero approximate index needed), and directly supports **zero-shot stem arithmetic** (`drums like Track A + melody like Track B + clean/no vocals`).
3. **Repeat-Memory Decoupling & Multi-Task `PLE`-Lite Heads (`REACTA`, RecSys 2025, `arXiv:2501.05894`; `PLE`; `D2Q`):**
   - Predicting "will I skip this in 30s" vs "will I obsessively replay this 20 times" causes multi-task negative transfer in a single scalar head.
   - We separate **ACT-R** cognitive repeat-decay memory (for heard-track `Rediscover`) from 3 lightweight `PLE`-style heads sharing a compact bottleneck trunk:
     - **`h_surv`:** non-skip survival hazard (`skip` vs `completed play`)
     - **`h_appeal`:** cold-start discovery propensity (optimizes unseen tracks & unseen artists)
     - **`h_sticky`:** conditional repeat obsession (`plays >= 2` vs `plays == 1`, duration-deconfounded per `D2Q` so 8-minute tracks are not penalized against 2-minute tracks)

### Layer 4: Live Session Mood (`HSTU`-Lite) & Calibrated Serving
- **Tiny Continuous-Token `HSTU` Session Encoder (`arXiv:2402.17152`, Tier A, strictly gated):** 1-2 layer (`d=128`) causal transformer over the user's last `8-15` continuous track embeddings interleaved with action tokens (`play`/`complete`/`repeat`/`skip`) and `log(dt)` time gaps using **pointwise SiLU-gated attention** (which preserves session intensity unlike softmax). Strictly gated on beating a zero-parameter exponential-decay session centroid + skip-subtraction baseline on cross-artist next-track eval.
- **Calibrated Multi-Interest Bandit (`bandit.py`, inspired by Spotify `arXiv:2509.05460`):** Allocates recommendations across active taste clusters with short-term artist/cluster satiation decay so discovery feeds stay diverse and probe high-upside frontier tracks instead of collapsing onto one safe subgenre.

---

## 3. How Discovery Is Objectively Measured & How We Prove SOTA

"Better recommendations" cannot be claimed from vibes or from a single user's comfort-loop metrics. Our evaluation framework follows modern 2025-2026 ACM RecSys / ACM TORS standards:

### 3.1 Separating Retention Metrics from Real Discovery Metrics
- **Why standard `chrono/all` NDCG is misleading:** On all tracks, plain **ACT-R recency** alone already scores **`0.853` NDCG@20** simply by replaying tracks the user listened to last week. That measures *habit/retention*, not discovery.
- **The 5 metrics that actually measure discovery & quality:**
  1. **`chrono/new` NDCG@20 & Recall@50:** Strictly never-played-before tracks after a global timestamp cutoff (comfort loops score `0.000`).
  2. **Pure Cold-Start Unseen-Artist NDCG@20 (`artist/local`):** Held-out artists removed completely from *both* personal history AND global CF projector training pairs, scored **purely from audio + stems (zero CF edges at test time)**.
  3. **Conditional `sticky` AUC (`plays >= 2` vs `plays == 1`):** Measures whether recommended unheard tracks become genuine multi-play obsessions rather than passive non-skip background wallpaper.
  4. **Within-Liked-Artist Skip Veto (`veto/skip-vs-play`):** Separates tracks the user *skipped* from tracks the user *loved* **by the exact same artist**. Beating full-mix embeddings here proves the 4-stem model genuinely hears vocals/arrangement quality rather than merely recognizing artist timbre.
  5. **Cross-Artist Next-Track Session Hit@20 (`session/next-cross-artist`) + Beyond-Accuracy Metrics:** Ranks the true next track filtered strictly to a *different artist* (preventing album-order cheating), alongside **Catalog Coverage**, **Popularity-Debiased Novelty**, and **Intra-List Diversity (ILD)**.

### 3.2 Benchmark Protocol, Datasets & Baselines
- **Strict leak hygiene:** Global temporal cutoffs (no leave-one-out popularity leakage), full-catalog / large candidate pool ranking (no tiny 100-item sampled eval distortion per Krichene & Rendle), homogeneous audio-source checks (no preview-vs-FLAC codec shortcuts), and bootstrap confidence intervals.
- **Multi-user scale (Phase 6):** Evaluate on **200-500 stratified multi-genre public ListenBrainz users** (CC0 open data with full timestamps and MusicBrainz MBIDs, spanning metal, hip-hop, jazz, electronic, indie, rock, classical) over a `15k-30k` audio catalog, with optional compatibility for **Music4All-Onion** (`109k` tracks / `119k` users, the academic gold standard used by Tamm & Aljanaki ACM TORS 2026 and `ACARec`) for direct paper-table comparison.
- **Head-to-head competitors on the exact same users & splits:**
  1. **Classic & Modern RecSys CF / Sequential Kings:** `EASE^R`, ID-only `SASRec` / `HSTU`
  2. **Academic Audio-RecSys SOTA:** Frozen `OMAR-RQ` kNN, frozen `MuQ-MuLan` kNN, multimodal SASRec (Tamm & Aljanaki baselines), Deezer `REACTA`
  3. **Actual Live Production Service APIs:** **ListenBrainz official session CF** (`labs.api.listenbrainz.org`) and **Deezer live production Radio / Related API** (`api.deezer.com/artist/{id}/radio` and `/related`, public and zero-auth)
  4. **Double-Blind Human Ear-Test Arena (LMSYS style):** Unlabeled shuffled A/B/C/D tracks against Spotify Discover Weekly / YouTube Music Radio on real listeners, scoring `>=8/10` hit rate and vocal-disaster rate.

### 3.3 Scientific Honesty: What We Already Tested & Rejected
A credible SOTA claim requires killing fancy ideas that lose in ablations:
- **Single-user `OMAR-RQ` DoRA (Tested & Rejected in Phase 3):** Leak-free DoRA lifted zero-head cosine slightly (`+0.021`), but frozen `OMAR-RQ + MuQ-MuLan + p3` still beat `dora-p3` on unseen artists (`0.412` vs `0.389`) and `chrono/all` (`0.519` vs `0.507`). Kept frozen ears for single-user training.
- **Hyperbolic / Lorentz Cones (`LoreGR`, `arXiv:2612.09884`), Dropped:** Built for strict e-commerce SKU taxonomy trees, not 128-256d poly-genre music manifolds at 50k scale; Riemannian instability for near-zero expected gain.
- **Generative Retrieval / Semantic IDs (`TIGER`, `GLIDE`, `FusID`, `DIGER`), Dropped:** Solves a 100M-item embedding-table memory problem that does not exist at 50k tracks (`50k x 256 fp16 = 25 MB`, `<2 ms` exact matmul) while adding quantization error and codebook collapse.
- **Open-source landscape check (51 verified repos/HF models):** Zero public projects combine 2025-2026 music SSL ears + 4-stem energy-gated skip vetoes + ListenBrainz CF-to-audio distillation + PU-debiased personal taste modeling (`soundalike` is stateless seed search; `AudioMuse-AI` is local-library only with MusiCNN/DCLAP; `MelodyBrain` is pure CF with zero audio).

---

## 4. Implementation Plan & Roadmap

- **Phases 1-4 (Completed):** Standalone genre-agnostic `eigenrhythm` Python package (44/44 tests), `OMAR-RQ` + `MuQ-MuLan` + `p3` Perceiver baseline, multi-source importers (local library, Quod Libet, Last.fm, Spotify Extended History, ListenBrainz, RYM/Discogs CSVs), `deezer -> itunes -> yt-dlp (3x15s) -> slskd` audio cascade + FFT fake-FLAC spectral transcode rejection, OpenSubsonic `/rest/*` server + Poweramp HTTP sync.
- **Phase 5 (Currently Running: Frontier Teacher Stack):**
  - Expanded underground catalog to **`10,229` tracks** + harvested ListenBrainz Labs global CF edges.
  - Resumable Colab A100/H100 pass extracting `HTDemucs` 4-stems + RMS energy gates + `OMAR-RQ` `K=6` temporal sub-tokens + `MuQ-MuLan`.
  - Strict staged ablation ladder in `docs/EVAL.md`: (1) PU-safe negatives + `REACTA`/`PLE` decoupling -> (2) ListenBrainz graded `SigLIP` CF-to-audio distillation + `ACARec` -> (3) energy-gated 4-stem `Signed MaxSim` vs Factorized Perceiver MIL -> (4) tiny continuous-token `HSTU` -> blind ear-test top-15.
- **Phase 6 (Queued: Publishable Multi-User Benchmark Suite):**
  - 200-500 multi-genre ListenBrainz users benchmarked across overall chrono, `chrono/new`, pure unseen-artist cold-start, cross-artist next-track, and novelty/coverage against `EASE^R`, `SASRec`, raw `OMAR-RQ`/`MuQ-MuLan`, ListenBrainz CF, and Deezer Live Radio.
- **Phase 7 (Queued, Gated on Phases 5 & 6: Open-Weight Unified Foundation Encoder `eigenrhythm-encoder-v1`):**
  - End users should **never** touch Colab, run `HTDemucs`, or need a GPU.
  - **Stage 1 (Multi-Teacher Distillation, `AM-RADIO` style):** Distill `HTDemucs` 4-stems + `OMAR-RQ` temporal tokens + `MuQ-MuLan` into ONE compact **~100-150M** student backbone on a genre-stratified Creative Commons corpus (**FMA-large** 106k tracks across 161 genres + **MTG-Jamendo** 55k full tracks across 195 tags), with MP3/AAC/loudness augmentation for codec invariance.
  - **Stage 2 (End-to-End Global Taste Fine-Tuning to Surpass the Teachers):** Unfreeze the student and fine-tune end-to-end on 50k-100k+ global multi-user ListenBrainz co-listening pairs (graded `SigLIP` + teacher-feature anchor) with a native **stereo + CQT harmonic front-end** (recovering stereo width and mix clarity mono 16kHz teachers drop).
  - Export PyTorch + **ONNX** (runs locally on plain laptop CPU or NPU in minutes, zero source separation at inference time).
- **Ecosystem & Future Original Research (Post-Validation):**
  - Zero-CLI daily life: set up once, then live invisibly inside existing music players via OpenSubsonic (`Symfonium`, `Feishin`, `Supersonic`), Poweramp auto-sync, or thin 1-track-at-a-time queue-hijack client extensions (**Spicetify**, **Pear Desktop / YouTube Music**) that also capture real millisecond skip timestamps.
  - Original follow-up research enabled by the 4-stem temporal cache: **timestamp-localized skip credit assignment** (mapping exact `t_skip` to the active stem/token in `[t_skip - 5s, t_skip]`), **temporal delta / drop-payoff tokens** ($\Delta z_t = z_{t+1} - z_t$), **stem-factorized Wundt-curve surprise** (familiar groove + novel melody), and **cross-stem bilinear mix chemistry**.
