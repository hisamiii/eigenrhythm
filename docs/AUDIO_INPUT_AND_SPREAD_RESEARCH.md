# Audio Input Design, Full-Track Coverage, and Frontend Signal Research (`eigenrhythm`)

**Date:** 2026-12-13  
**Branch:** `research/audio-input-and-spread`  
**Scope:** Strictly read-only local empirical diagnostics on `data/library.db`, `data/bench_p6/`, `data/embeddings_v2/`, `data/previews/`, `data/chunks/`, and `src/eigenrhythm/{audio,encoder_v1,harvest,bench}/`, synthesized with verified 2025-2026 frontier MIR, full-song audio encoder, and RecSys literature.  
**Constraints Respected:** Zero edits to existing `data/` or code files; zero Colab/GPU runs; all CPU diagnostics run locally with `OMP_NUM_THREADS=16`.

---

## Executive Summary & Headline Decisions

Our empirical audit of `eigenrhythm`'s current audio pipeline (`3x15s` mono `24 kHz` `32 kbps` Opus chunks fed into frozen teachers and `encoder_v1`'s single `n_fft=2048` frontend) uncovered **six concrete, high-impact signal bottlenecks** that directly bound Phase 7 (`#530`) ceiling quality:

1. **Massive Preview-vs-Full Domain Leakage (`0.91` ROC-AUC):** A simple linear classifier using *only 9 cross-chunk summary statistics* separates full-audio `3x15s` (`early/peak/late`) from 30s-preview `3x15s` (`0/7.5/15s`) at **5-fold ROC-AUC = `0.9092`** (library vs preview) and **`0.9126`** (`ytdlp` full candidates vs preview candidates inside the exact same candidate pool). Full tracks show `8.7x` larger `peak - early` loudness jumps (`+2.38..+2.87 dB` vs `+0.33 dB`) and `2.7x` higher vocal-activity flip rates (`42.9%` vs `15.6%`). Any downstream dynamicity feature or multi-chunk aggregator trained without explicit local-to-global alignment leaks audio source type.
2. **15s -> 30s Coverage Delivers `+15.7%` Cold NDCG / `+24.3%` Sticky NDCG, While 50% Overlap Wastes `+50%` Compute:** On `bench_p6` (`258` users, `10,247` tracks, Fused 4-Teacher Audio Ensemble), expanding from 1 chunk (`0-15s`) to 2 non-overlapping chunks (`0-15s + 15-30s`) jumps Cold NDCG@20 from `0.0427 -> 0.0494` (**`+15.7%`**), Cold AUC from `0.7706 -> 0.7975` (**`+2.69 pts`**), Sticky (`>=3` plays) NDCG@20 from `0.0317 -> 0.0394` (**`+24.3%`**), and Strict R6 NDCG@20 from `0.1865 -> 0.2094` (**`+12.3%`**). Adding the 50%-overlapping middle chunk (`7.5-22.5s`) yields **zero net NDCG lift (`0.0494 -> 0.0493`)** at **`+50%` compute and disk cost**.
3. **Current `3x15s` Leaves `81.4%` of Full Tracks Unseen, Misses 100% of Intros, and Scrambles Chronology:** Local library tracks have median duration `242.0s` (`p90 = 340.3s`, `50.9% > 4 min`); `bench_p6` tracks have median `226.0s` (`p90 = 356.0s`, `19.2% > 5 min`). Current `choose_sections` skips the first **`29.1s` median (`40.9s` p90)** (deleting the entire intro skip-trigger zone), misses the last **`45.7s` median (`70.1s` p90)**, and places `k=1` ("peak") chronologically *after* `k=2` ("late") on **`669 / 3,626` (`18.5%`)** of library tracks.
4. **Total Stereo Destruction Breaks Both `HTDemucs` and 20% of `encoder_v1`'s Frontend:** `100%` of local library tracks (`3,643 / 3,643`) and raw previews are stereo, with **25.0%-27.9% side-channel energy share** across mids/highs/air (`250 Hz - 16 kHz`), median inter-channel coherence `ICC = 0.477` (`0.523` on previews), and breathing temporal width (`1s` std `0.036-0.045`). Yet `chunks.py:decode_mono` (`-ac 1`) zeros 100% of stereo cues, blinding `HTDemucs` (which expects `44.1 kHz` stereo panning cues) and feeding **48 channels of dead zeros** into `encoder_v1/frontend.py`'s Side log-Mel bank!
5. **`32 kHz` (`16 kHz` Nyquist) Is the Exact Empirical Sweet Spot Over `24 kHz` and `44.1/48 kHz`:** Measured on real files, `98.0%` of library tracks (`-14.6 dB` vs 1-4 kHz) **and** `87.0%` of raw Deezer/iTunes 30s previews (`-17.0 dB`, median cutoff `16,656 Hz`) retain rich `12-16 kHz` hi-hat/cymbal/synth-air detail (only a `2.4 dB` gap!), and our #1 pure-audio teacher **`CLAP2-L` is natively `32 kHz`**. Above `16 kHz`, however, Deezer 128k MP3 drops off a **`15.6 dB` cliff** (`-35.7 dB` vs library `-20.1 dB`). Moving encoder input from `24 kHz -> 32 kHz` recovers the entire shared `12-16 kHz` band with **~0% extra Conformer latency** (same `96 Hz` frame rate -> `240` tokens) while avoiding the `16.6 kHz` MP3 domain-leakage shelf. For disk caches, **`48 kHz stereo Opus lvl=0.85` (`~88.5 kbps`, `162 KiB/15s`)** cuts `12-16 kHz` Mid LSD from **`71.89 dB -> 1.40 dB`** and `0-12 kHz` Side LSD from **`130.69 dB -> 2.35 dB`**, and is actually *smaller* than `24 kHz stereo lvl=0.80` (`208.8 KiB/15s`).
6. **Single `n_fft=2048` Frontend Creates a Double Time-Frequency Blind Spot:** At `24 kHz`, `n_fft=2048` (`df = 11.72 Hz`, `85.3 ms` window) fails to resolve adjacent semitones below **`197.1 Hz` (G3)** (mean `C1-C3` bass adjacent-semitone cosine = **`0.879`**, `24/83` semitones smeared `> 0.70`) while simultaneously smearing `5-15 ms` drum transients across an `85.3 ms` window. A **dual-resolution `32 kHz` STFT (`n_fft=512` `16 ms` transient + `n_fft=4096` `7.81 Hz` harmonic)** plus **band-wise ILD + ICC/IPD spatial channels** fixes both with minimal CPU overhead.

### Recommended Target Architecture ("One Model, Two Gears")

| Dimension | Current Pipeline (`v1.1` / `chunks.py`) | Recommended `v1.2` Pre-Phase-7 Upgrade | Phase 7.2 / `v2` Full-Song Extension |
|---|---|---|---|
| **Storage / Cache Format** | `24 kHz` mono `32 kbps` Opus (`58.6 KiB/15s`) | **`48 kHz` stereo `~88 kbps` Opus (`lvl=0.85`, `162 KiB/15s`)** | Same (or `lvl=0.75` `139 kbps` for teacher master shards) |
| **Encoder Sample Rate** | `24 kHz` (`12 kHz` Nyquist; blinds `CLAP2-L`) | **`32 kHz` (`16 kHz` Nyquist; matches `CLAP2-L` + MP3 shelf)** | `32 kHz` core + optional `16-22 kHz` HF energy scalar |
| **Frontend DSP** | Single `n_fft=2048` Mid/Side Mel + smeared CQT | **Dual-res STFT (`512` transient + `4096` CQT/harmonic) + band ILD/ICC/IPD + K-weighted LUFS/crest** | Optional lightweight differentiable HPSS branch |
| **30s Preview Slicing** | `3x15s` 50%-overlap (`0 / 7.5 / 15s`) | **`2x15s` non-overlapping (`0 / 15s`)** (saves 33% compute, `0.000` loss) or `3x10s` (`0 / 10 / 20s`) | Same (`S=2..3` windows into shared `AggNet`) |
| **Full-Track Coverage** | `3x15s` (`early/peak/late`, skips intro & outro, `18.5%` out-of-order) | **`5x12s` (`60s`) or `6x10s` (`60s`) chronological salience spread** (mandatory `0-10s` intro + salience peaks + outro, sorted by `t_start`) | **Hierarchical Chunk->Song `AggNet`** (`S=2..16` variable windows + `z_core` + coverage-gated `z_arc`), distilled from `MERT-v2-FullSong` / `SongFormer` |
| **Preview-vs-Full Parity** | Unaligned (`0.91` AUC domain shift!) | **DINO-A local-to-global preview->full self-distillation** + position dropout + `z_core` (domain-invariant) + gated `z_arc` | Full-song native trajectory + skip-trigger intro head |

---

## Part 1: Full-Audio vs Full-Spread vs Current `3x15s` / `30s` Setup

### 1.1 Empirical Coverage Audit: What Signal Is Lost Today?

We ran strictly read-only diagnostics across the personal library (`data/library.db`, `N = 3,643` local tracks and `23,550` candidates) and the multi-genre benchmark (`data/bench_p6/corpus.sqlite`, `N = 10,378` catalog tracks).

#### Track Duration & Coverage Distribution

| Corpus | `N` | Median Dur | Mean Dur | `p10 / p90 / p95` | `> 3 min` | `> 4 min` | `> 5 min` | `> 7 min` | `30s` Coverage (Med / p10) | `3x15s` (45s) Coverage (Med / p10) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **Local Library (`library.db`)** | 3,643 | **242.0s** | 235.7s | `122.3 / 340.3 / 374.0s` | 71.7% | **50.9%** | 21.7% | 1.8% | `12.4% / 8.8%` | **`18.6% / 13.2%`** |
| **Multi-Genre `bench_p6`** | 10,378 | **226.0s** | 246.1s | `145.0 / 356.0 / 432.1s` | 76.8% | **41.6%** | 19.2% | **5.6%** | `13.3% / 8.4%` | `19.9% / 12.6%` |

Even on a standard `4-minute` track, `3x15s` observes less than **one-fifth** of the recording (`18.6%`), and on the longest `10%` of tracks (`>5.7 min`, heavily over-represented in electronic, progressive metal, post-rock, jazz, and classical), `3x15s` observes **`<= 13.2%`** while a 30s preview sees **`<= 8.8%`**.

#### Structural Blind Spots in `src/eigenrhythm/audio/chunks.py:70-96`

Inspecting the actual chunk start timestamps stored in `data/library.db` (`N = 3,626` tracks `>= 45s`) reveals four structural failure modes baked into `choose_sections()`:

1. **100% Intro Blind Spot (`early = min(max(0.12 * dur, 8.0), last)`):**
   - Median `early` start is **`29.1s` (`12.0%`)**, `p90 = 40.9s`. The encoder **never hears a single second of any track's intro (`0..29s`)**.
   - **Why this matters for taste & skip prediction:** Large-scale Spotify streaming analysis by Montecchio, Roy, and Pachet (*"The skipping behavior of users of music streaming services and its relation to musical structure"*, *PLOS ONE*, 2020) and the Spotify Sequential Skip Prediction literature demonstrate that listener skip probability peaks sharply in the first `5-15s` around the **intro-to-first-verse/hook transition**. Ambient/slow-burn intros, jarring vocal cold-opens, DJ-friendly 32-bar beat-match intros, and signature guitar/synth intro riffs are strong personal taste and skip triggers that our current encoder is literally deaf to.
2. **Outro, Second Drop, and Late Solo Blind Spot (`late = min(0.75 * dur, last - 1.0)`):**
   - The unexamined tail after `late + 15s` has median length **`45.7s` (`18.8%` of track)** and `p90 = 70.1s`.
   - In electronic music (j-core, hardcore, trance, neurofunk, progressive house), metal/rock, and jazz/classical, the **final climax, key-change modulation, tempo switch-up, guitar solo, or stripped ambient outro** frequently lands in the final `15-20%` (`80-100%`).
3. **Chronological Ordering Inversion (`Peak > Late` in `18.5%` of Tracks!):**
   - `choose_sections()` places `k=0` (`early`), `k=1` (`peak`, searched across `[0.15*dur, 0.88*dur]`), and `k=2` (`late`, `0.75*dur`).
   - Empirically, on **`669 / 3,626` (`18.5%`)** of library tracks, `start(peak) > start(late)` (and on `1` track, `start(peak) < start(early)`). Thus downstream sequence or difference features (`chunk[2] - chunk[1]`, `chunk[1] - chunk[0]`) mix **forward time** on 81.5% of tracks with **backward time** on 18.5% of tracks!
4. **Energy-Biased Peak Selection Misses Quiet Bridges & Breakdowns:**
   - `peak` maximizes `z(rms_db) + 0.5 * z(log1p(flux))`. On loud, heavily compressed tracks (`crest < 8 dB`), this selects the loudest chorus/drop while skipping quiet **vocal breakdowns, acoustic bridges, half-time switches, and dynamic drop build-ups** where musical arrangement contrast actually lives.
5. **Missing Track Duration & Macro-Pacing:**
   - Because all tracks are compressed to identical `3x15s` tensors with zero duration conditioning, a `95s` hyperpop sprint and an `8-minute` progressive trance journey look structurally indistinguishable in length/pacing space.

---

### 1.2 Empirical 1-Chunk vs 2-Chunk vs 3-Chunk Retrieval Ablation (`bench_p6`, 258 Users)

Before speculating about full-song encoders, we directly measured how much **temporal coverage** matters on actual retrieval (`bench_p6`, `10,247` tracks, `258` ListenBrainz users, closed-form Ridge kernel with CSLS hubness correction matching `fast_eval.py`'s exact `cold_unseen_artist`, `cold_sticky_adoption >= 3 plays`, `cold_ips_debiased`, and `Regime 6` zero-play splits). Note that every `bench_p6` item is a `30s` Deezer preview sliced as `c0 = [0, 15s]`, `c1 = [7.5, 22.5s]`, `c2 = [15, 30s]`.

#### Intra-Preview Chunk Variance Decomposition (`10,247` Tracks x `3` Chunks)

| Teacher Encoder | Raw Cosine `(01 / 12 / 02)` | Whitened Cosine `(01 / 12 / 02)` | Within-Track / Total Variance | Key Interpretation |
|---|---|---|---|---|
| **`MuQ-MuLan`** (`512-d -> 384-d`) | `0.947 / 0.954 / 0.908` | `0.839 / 0.869 / 0.742` | **12.2%** | Globally smooth semantic vibe; moderate drift across 30s |
| **`MERT-v1-330M`** (`1024-d -> 512-d`) | `0.993 / 0.993 / 0.987` | `0.630 / 0.631 / 0.483` | **27.9%** | Strong sensitivity to local timbre, chords, instrumentation |
| **`CLAP2-L`** (`960-d -> 512-d`) | `0.920 / 0.925 / 0.891` | `0.538 / 0.557 / 0.403` | **33.4%** | Highest semantic-acoustic chunk contrast (`cos(0,2) = 0.403`!) |
| **`OMAR-RQ`** (calibrated `lam=0.05*eig[1]`) | `0.974 / 0.973 / 0.969` | `0.061 / 0.060 / 0.046` | **63.0%** | Dominated by local micro-timbre/phrase structure once PC1 is removed |

Even within a single `30s` preview, **`stem_active` flips** (stem active in one chunk, silent in another) occur on `8.2%` of tracks for vocals, `7.2%` for bass, `5.9%` for drums, and `5.3%` for other.

#### Retrieval Impact of Temporal Coverage & Chunk Aggregation (`n = 258` Users)

| Model & Chunk Setup | Unique Audio Seen | Cold NDCG@20 | Cold AUC | Sticky (`>=3`) NDCG@20 | Sticky AUC | IPS Cold NDCG@20 | Strict R6 NDCG@20 | Strict R6 AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MuQ-MuLan`** `1-chunk [c0: 0-15s]` | 15s | 0.0344 | 0.7664 | 0.0182 | 0.8015 | 0.0264 | 0.1398 | 0.8062 |
| `MuQ-MuLan` `1-chunk [c1: 7.5-22.5s]` | 15s | 0.0321 | 0.7825 | 0.0163 | 0.8124 | 0.0254 | 0.1553 | 0.8201 |
| `MuQ-MuLan` `1-chunk [c2: 15-30s]` | 15s | 0.0304 | 0.7824 | 0.0174 | 0.8080 | 0.0230 | 0.1599 | 0.8184 |
| `MuQ-MuLan` **`2-chunk [c0+c2: 0-30s]`** | **30s** | 0.0354 | **0.7929** | **0.0239** | 0.8231 | 0.0271 | **0.1687** | 0.8321 |
| `MuQ-MuLan` `3-chunk [c0+c1+c2 mean]` | 30s (+50% ovlp) | **0.0360** | **0.7936** | 0.0223 | **0.8237** | **0.0277** | 0.1648 | **0.8323** |
| `MuQ-MuLan` `3-chunk [concat]` | 30s | 0.0354 | 0.7875 | 0.0224 | 0.8188 | 0.0270 | 0.1650 | 0.8255 |
| `MuQ-MuLan` `3-chunk [MaxSim]` | 30s | 0.0342 | 0.7922 | 0.0200 | 0.8217 | 0.0267 | - | - |
| **`CLAP2-L`** `1-chunk [c0: 0-15s]` | 15s | 0.0379 | 0.7248 | 0.0323 | 0.7558 | 0.0312 | 0.1498 | 0.7780 |
| `CLAP2-L` `1-chunk [c1: 7.5-22.5s]` | 15s | 0.0400 | 0.7371 | 0.0319 | 0.7670 | 0.0325 | 0.1596 | 0.7872 |
| `CLAP2-L` `1-chunk [c2: 15-30s]` | 15s | 0.0350 | 0.7365 | 0.0268 | 0.7664 | 0.0277 | 0.1538 | 0.7865 |
| `CLAP2-L` **`2-chunk [c0+c2: 0-30s]`** | **30s** | 0.0443 | 0.7582 | 0.0382 | 0.7904 | 0.0368 | 0.1715 | 0.8141 |
| `CLAP2-L` `3-chunk [c0+c1+c2 mean]` | 30s (+50% ovlp) | 0.0453 | **0.7624** | 0.0367 | **0.7934** | 0.0379 | **0.1784** | **0.8161** |
| `CLAP2-L` **`3-chunk [concat]`** | 30s | **0.0480** | 0.7471 | **0.0397** | 0.7771 | **0.0401** | 0.1761 | 0.8034 |
| `CLAP2-L` `3-chunk [MaxSim]` | 30s | 0.0401 | 0.7541 | 0.0339 | 0.7850 | 0.0318 | - | - |
| **`MERT-330M`** `1-chunk [c0: 0-15s]` | 15s | 0.0283 | 0.6527 | 0.0230 | 0.6881 | 0.0244 | 0.1937 | 0.7413 |
| `MERT-330M` `1-chunk [c1: 7.5-22.5s]` | 15s | 0.0328 | 0.6661 | 0.0230 | 0.7029 | 0.0274 | 0.1924 | 0.7440 |
| `MERT-330M` `1-chunk [c2: 15-30s]` | 15s | 0.0331 | 0.6681 | 0.0247 | 0.6990 | 0.0263 | 0.1973 | 0.7530 |
| `MERT-330M` **`2-chunk [c0+c2: 0-30s]`** | **30s** | 0.0351 | 0.6883 | **0.0290** | 0.7301 | 0.0299 | **0.2291** | 0.7824 |
| `MERT-330M` `3-chunk [c0+c1+c2 mean]` | 30s (+50% ovlp) | **0.0379** | **0.6907** | 0.0281 | **0.7326** | **0.0315** | 0.2273 | **0.7830** |
| **`Fused 4-Teacher`** `1-chunk [c0: 0-15s]` | 15s | 0.0427 | 0.7706 | 0.0317 | 0.8088 | 0.0350 | 0.1865 | 0.8216 |
| `Fused 4-Teacher` `1-chunk [c1: 7.5-22.5s]` | 15s | 0.0423 | 0.7869 | 0.0307 | 0.8203 | 0.0345 | 0.1990 | 0.8309 |
| `Fused 4-Teacher` `1-chunk [c2: 15-30s]` | 15s | 0.0392 | 0.7858 | 0.0334 | 0.8171 | 0.0318 | 0.1987 | 0.8291 |
| **`Fused 4-Teacher` `2-chunk [c0+c2]`** | **30s (no ovlp)** | **0.0494** | 0.7975 | 0.0394 | 0.8318 | **0.0411** | **0.2094** | 0.8435 |
| `Fused 4-Teacher` `3-chunk [mean]` | 30s (+50% ovlp) | 0.0493 | **0.7994** | **0.0397** | **0.8336** | 0.0402 | 0.2072 | **0.8439** |
| `Fused 4-Teacher` `3-chunk [0.25/0.50/0.25]` | 30s (+50% ovlp) | 0.0485 | 0.7982 | 0.0385 | 0.8322 | 0.0395 | 0.2082 | 0.8421 |

*(Note: In standalone un-projected linear Ridge with calibrated `eig[1]` shrinkage, `OMAR-RQ` moves from `0.5367` (`c0`) to `0.5589` (`2-chunk`) to `0.5635` (`3-chunk`) Cold AUC and `0.5546 -> 0.5759 -> 0.5871` Strict R6 AUC; its primary value in `eigenrhythm` comes from temporal sub-token / 4-stem fusion and CF projection rather than global linear Ridge.)*

#### Four Crucial Empirical Takeaways From This Ablation

1. **Unique Temporal Coverage Drives Massive Retrieval Gains:** Going from `15s` (`6.6%` of track) to `30s` (`13.3%` of track) on the Fused 4-Teacher ensemble delivers **`+15.7%` Cold NDCG@20**, **`+2.69 pts` Cold AUC**, **`+24.3%` Sticky NDCG@20**, **`+17.4%` IPS Cold**, and **`+12.3%` Strict R6 NDCG@20**. Every single teacher (`MuQ-MuLan`, `CLAP2-L`, `MERT-330M`, `OMAR-RQ`) improves substantially when seeing `30s` instead of `15s`.
2. **50% Overlap on 30s Previews Is Compute Waste:** Adding `c1 (7.5-22.5s)` on top of `c0 (0-15s) + c2 (15-30s)` costs **`+50%` extraction GPU time, `+50%` ONNX CPU time, and `+50%` disk storage** for `-0.0001` Cold NDCG, `-0.0009` IPS Cold, and `-0.0022` R6 NDCG (and only `+0.0019` Cold AUC). **Unique audio coverage beats redundant overlap overwhelmingly.**
3. **Start-Cropping (`0-15s`) Underperforms Center-Cropping (`7.5-22.5s`) by `-1.63 pts` Cold AUC:** On every single teacher, `c0` has lower Cold AUC and R6 NDCG than `c1` (`Fused4`: `0.7706` vs `0.7869`, R6 `0.1865` vs `0.1990`) because many 30s previews begin with quiet fade-ins or sparse openings. When forced to encode a single 15s window (e.g., ultra-fast mobile scan), always center-crop!
4. **High-Variance Encoders Benefit From Retaining Multi-Chunk Order (`CLAP2-L concat`):** `CLAP2-L` (`33.4%` within-track variance) reaches `0.0480` Cold NDCG (`+26.6%` over 1-chunk) and `0.0397` Sticky NDCG when concatenating chunks rather than simple mean-pooling (`0.0453`), proving that **temporal contrast across windows carries orthogonal taste signal** beyond the mean vector.

---

### 1.3 Quantifying the Preview-vs-Full Domain Shift (`data/embeddings_v2/`, 26,330 Items)

In production (`data/library.db`), `eigenrhythm` operates on a **mixed catalog**: `3,643` full-audio local tracks (`early/peak/late`), `1,734` `ytdlp`/upgraded full-audio candidates (`early/peak/late`), and `19,147` 30s-preview candidates (`0/7.5/15s`). We measured exact cross-chunk divergence and domain separability on `data/embeddings_v2/` (`OMAR-RQ`, `dynamics`, `stem_active`) and `data/embeddings/` (`MuQ-MuLan`):

| Catalog Group | `N` | `MuQ-MuLan` Whitened Dist `(01 / 12 / 02)` | `mix_db` Std Across Chunks | `peak - early` Loudness Jump | 4-Stem Energy Share Std (`stem_var`) | Vocal Activity Flip Rate (`voc_flip`) |
|---|---:|---|---:|---:|---:|---:|
| **Local Library Full (`3x15s`)** | 3,643 | **`0.473 / 0.325 / 0.461`** | **1.23 dB** | **`+2.38 dB`** | **0.0823** | **42.9%** |
| **Candidate Full (`ytdlp 3x15s`)** | 1,734 | *(pooled w/ cands)* | **1.46 dB** | **`+2.87 dB`** | **0.0907** | **34.7%** |
| **Candidate 30s Preview (`0/7.5/15s`)** | 19,147 | `0.280 / 0.207 / 0.360` | 0.74 dB | `+0.33 dB` | 0.0474 | 15.6% |

**Domain Leakage Linear Probe (5-fold CV Ridge on ONLY 9 cross-chunk stats: `d01, d12, d02, db_std, db_pk_e, db_pk_l, flux_std, stem_std, stem_flips`):**
- **Library Full vs Candidate 30s Preview:** **`ROC-AUC = 0.9092`**
- **Candidate Full (`ytdlp`) vs Candidate 30s Preview:** **`ROC-AUC = 0.9126`**

This proves the domain shift is **not** a genre or library-vs-candidate artifact (it is even stronger at `0.9126` *within the candidate pool itself*!). Any model using `bench/dynamicity.py` features (`xchunk_div`, `stem_energy_var`, `loudness_flux_var`) or section-level attention trained on full library tracks will systematically mis-score 30s previews as "monotonous, low-dynamic, flat-arrangement" tracks.

---

### 1.4 2025-2026 Frontier Architectures & Cost/Quality Pareto Comparison

We surveyed 2025-2026 frontier full-song music encoders, low-Hz tokenizers, state-space models, and structural aggregators (all arXiv citations verified as of December 2026):

#### (a) True Full-Song Native Encoders (2025-2026 Frontier)

1. **`MERT-v2-FullSong` (Yuan et al., M-A-P / YuE2, `arXiv:2609.33757`, Sept 2026):**
   - **Architecture:** `632M`-parameter, 24-layer, `1024-d` bidirectional Transformer encoder over `24 kHz` mono audio at `25 Hz`, extended via continued pretraining from `MERT-v2-30s` to native **`30-360s` full-song context** (up to `9,000` tokens). Sets SOTA across MARBLE understanding benchmarks and powers `SheetSage2` (`arXiv:2610.05336`).
   - **Verdict for `eigenrhythm`:** Outstanding **offline Stage 1 Colab teacher** (extracting full-song structural supervision for `MTG-Jamendo` / local tracks), but **unsuitable for direct local CPU/phone serving** (`632M` params + $O(T^2)$ attention over `6,000-9,000` frames at `25 Hz` = `>15-30s/track` on CPU, `~1.3 GB` FP16 weights).
2. **`SongFormer` (Hao et al., `arXiv:2510.02797`, Oct 2025) & `Segment Transformer` (Kim & Go, `arXiv:2509.08283`, Sept 2025):**
   - `SongFormer` scales Music Structure Analysis across `SongFormDB` (`14k` songs) by fusing short-window and long-window SSL representations (`MusicFM` `arXiv:2311.03318`, `MuQ` `arXiv:2501.01108`) inside a 4-layer RoPE Transformer with **learned source embeddings** to handle heterogeneous/incomplete supervision safely.
   - `Segment Transformer` demonstrates that dividing full tracks into semantic segments and running a lightweight Transformer over segment embeddings captures macro-structure far more cheaply than frame-level full-song attention.
3. **Low-Frame-Rate (`1-12.5 Hz`) & Dynamic Chunking Encoders (`H-Net`, `Mamba-3`, `Music2Latent2`, `MOSS-Audio-Tokenizer`, `HeartMuLa`):**
   - **`H-Net` (Hwang, Wang, Gu, `arXiv:2507.07955`, July 2025):** End-to-end hierarchical dynamic chunking learns content-adaptive routing boundaries (compressing redundant steady bars into `1-2 Hz` macro-tokens while keeping high density at drops/transitions). Promising for Phase 8 (`v2`), but dynamic routing complicates static-shape ONNX INT8 export and `V6E1` TPU XLA compilation (`drop_last=True` fixed-shape requirement).
   - **`Mamba-3` (Lahoti et al., ICLR 2026, `arXiv:2603.15569`, March 2026) + `LongMamba` / `HMM`:** Complex-valued MIMO SSMs give strict $O(L)$ linear full-song scaling (`240s @ 16 Hz = 3,840` tokens in linear time!), solving vanilla Mamba's state-tracking limitations. However, ONNX CPU Runtime lacks fused Triton/CUDA selective-scan kernels, making pure Mamba-3 **slower than INT8 Conformer/Attention on local x86 CPU** unless exported via custom ops.
   - **`Music2Latent2` (`arXiv:2501.17578`, Jan 2025), `MOSS-Audio-Tokenizer` (`arXiv:2602.10934`, `12.5 Hz`, Feb 2026), `HeartMuLa / HeartCodec` (`arXiv:2601.10547`, `12.5 Hz`, Jan 2026), `FullDiT` (`arXiv:2608.08787`, Aug 2026):** Show that `~12.5 Hz` continuous/discrete latents retain high musical fidelity over multi-minute full songs, and `Music2Latent2` explicitly pairs local latents with **summary embeddings** for global coherence.
4. **Hierarchical Chunk-to-Song RoPE Aggregator (Recommended Sweet Spot):**
   - Run `EigenRhythmEncoderV1` (`base` `115M` or `nano` `18M`) on `S` windows (each `10-15s`), yielding `S x K` sub-tokens at `0.4-0.6 Hz` (e.g., `S=6, K=4 -> 24` song-level tokens, or `S=16, K=2 -> 32` tokens covering a full 4-min track!).
   - Feed those `<= 48` summary tokens into a **tiny 2-layer RoPE/Cross-Attention Song Aggregator (`AggNet`, `~2-4M` params, `< 2 ms` on CPU!)**.
   - **Why this wins the Pareto frontier:** 100% static-shape ONNX INT8 friendly, linear $O(S)$ scaling in chunk count, works identically on `S=2` (30s preview) and `S=6..16` (full track), reuses all `EncoderV1` Stage-1 teachers (`MuQ-MuLan`, `CLAP2-L`, `MERT-v1-330M`, `OMAR-RQ` 4-stems), and can additionally distill full-song targets from `MERT-v2-FullSong` (`arXiv:2609.33757`)!

#### (b) Full-Spread Multi-Window Parsing vs Uniform vs Salience-Guided

Comparing windowing policies for a `4-minute (240s)` track:

| Policy | Windows (`S x dur`) | Total Audio | Median Track Coverage | Captures Intro (`0-12s`)? | Captures Outro (`85-100%`)? | Chronological? | Local CPU Latency (`base` INT8 est.*) | Storage (`48k` st `88k` Opus) |
|---|---|---:|---:|---|---|---|---:|---:|
| **Current `3x15s` (`early/peak/late`)** | `3 x 15s` | 45s | 18.6% | No (skips `29s`) | No (misses `46s`) | No (`18.5%` inverted) | `340-357 ms` | `486 KiB` |
| **Preview-Optimal `2x15s`** | `2 x 15s` | 30s | 100% of preview | Yes (`0-15s`) | Yes (`15-30s`) | Yes | **`~235 ms`** (`-33%`) | **`324 KiB`** (`-33%`) |
| **Uniform `5x12s` Spread** | `5 x 12s` | 60s | 25.0% | Yes (`0-12s`) | Yes (`88-100%`) | Yes | `~440 ms` | `648 KiB` |
| **Salience-Guided `5x12s` Spread** *(Rec. Tier 1)* | `5 x 12s` | 60s | 25.0% (+peaks) | **Yes (`0-12s` locked)** | **Yes (`last 15%`)** | **Yes (sorted)** | `~440 ms` | `648 KiB` |
| **Salience-Guided `7x10s` Spread** *(Rec. Tier 2)* | `7 x 10s` | 70s | **29.2%** (+peaks) | **Yes (`0-10s` locked)** | **Yes (`last 12%`)** | **Yes (sorted)** | `~510 ms` | `756 KiB` |
| **Contiguous Full-Track Tiling (`16x15s`)** | `16 x 15s` | 240s | **100.0%** | Yes | Yes | Yes | `~1,800 ms` | `2.59 MiB` |
| **Dense `25 Hz` Full-Song (`MERT-v2` class)** | `1 x 240s` | 240s | **100.0%** | Yes | Yes | Yes | `> 15,000 ms` | `2.59 MiB` |

*\*Measured locally on `flowz13` (`OMP_NUM_THREADS=16`): PyTorch `StereoMultiResFrontend` latency for `32 kHz 5x12s` (`660.1 ms`) and `32 kHz 7x10s` (`744.8 ms`) is nearly identical to `24 kHz 3x15s` (`741.1 ms`); `base` INT8 ONNX scales roughly linearly in total Conformer tokens (`T_total`: `720` for `3x15s`, `960` for `5x12s` = `1.33x`, `1,120` for `7x10s` = `1.56x`, with slightly lower self-attention FLOPs per chunk because `12s` / `10s` attention is `(12/15)^2 = 0.64x` and `(10/15)^2 = 0.44x` cheaper per chunk!).*

**Exact Salience-Guided `5x12s` (or `7x10s`) Window Picker (Zero Extra Neural Cost):**
1. Compute fast 20 Hz frame curve on the full track (already decoded once during ingestion): `rms_db(t)`, `spectral_flux(t)`, and **Foote novelty curve** (checkerboard kernel over 1s-smoothed MFCC/chroma self-similarity diagonal, `< 15 ms` on CPU!).
2. Divide the track into `S` non-overlapping structural zones:
   - **Zone 0 (Intro / Skip Trigger):** locked at `[0s, 12s]` (or skip leading digital silence `< -55 dBFS`). Never skipped!
   - **Zone 1 (Early Development, `15%-38%`):** snap window start to highest novelty/vocal-onset anchor inside zone.
   - **Zone 2 (Primary Peak / Drop / Chorus, `32%-65%`):** argmax of energy + onset flux (guaranteed non-overlapping with Zone 1).
   - **Zone 3 (Bridge / Contrast / Breakdown, `55%-82%`):** pick the **maximum spectral-contrast window** (`max 1 - cos(mfcc(t), mfcc(Zone 2))`)! This deliberately captures the quiet breakdown, acoustic bridge, or tempo switch-up instead of picking a duplicate chorus!
   - **Zone 4 (Final Climax / Outro, `80%-100%`):** capture the final `12s` (skipping trailing silence `< -55 dBFS`) or the late climax peak inside `[78%, 96%]`.
3. **Strictly sort all `S` windows chronologically** (`t_0 < t_1 < ... < t_{S-1}`) and store `(start_s, end_s, dur_s, start_frac, zone_role)` in `chunks` metadata.

---

### 1.5 Unified Mixed-Catalog Training & Serving (Zero Preview-vs-Full Shift)

How do we train **ONE model** that excels on 30s previews (`Deezer`/`iTunes`) AND unlocks a genuine extra boost on full 3-8 min audio (`local library`, `Bandcamp`, `SoundCloud`, `YouTube`, `MTG-Jamendo`) with **zero preview-vs-full domain shift**?

Drawing on **`DINO-A`** (`arXiv:2608.10659`, local-to-global multi-crop self-distillation for audio), **`SLAP`** (`arXiv:2601.12594`, variable-duration language-audio pretraining), **`CLAP2-L`** (`arXiv:2611.11592`, NaFlex variable-length ViT), **`TASTE`** (`arXiv:2604.20847`, efficient multi-layer feature aggregation for RecSys), and **`SongFormer`** (`arXiv:2510.02797`, learned source conditioning):

#### Architecture: Factorized `z_core` + Coverage-Gated `z_arc`

```text
  [30s Preview: S=2 non-overlap chunks]    [Full Track: S=5..7 salience spread chunks]
                    \                                      /
                     v                                    v
              Shared Chunk Encoder (EigenRhythmEncoderV1 v1.2, 32 kHz stereo)
                    |                                      |
          (S=2, d_chunk) tokens                 (S=5..7, d_chunk) tokens
                    \                                      /
                     v                                    v
         Variable-Bag Track Aggregator (AggNet: 2-layer Attention + Optional Frac-Pos)
                    |                                      |
            +-------+-------+                      +-------+-------+
            |               |                      |               |
        z_core (256-d)   z_arc (0.0!)          z_core (256-d)   alpha(cov) * z_arc (64-d)
    [STRICTLY PREVIEW=FULL INVARIANT]        [CORE + ADDITIVE MACRO-STRUCTURE BOOST]
```

#### Four Mandatory Training Rules (Proven by Our `0.91` AUC Leakage Audit)

1. **DINO-A Local-to-Global Preview-to-Full Self-Distillation (During Stage 1 & Stage 2):**
   - For every full-length training track (`MTG-Jamendo` 55k full tracks, `FMA-full`, local/ytdlp full tracks), construct TWO views on the fly:
     - **Global View (`V_full`):** `S = 5..7` spread windows across the full song (clean lossless/high-bitrate), passed through the **EMA teacher** (`ModelEMA`, already built in `encoder_v1/distill.py`!) to produce `z_core_full = sg(EMA(V_full))`.
     - **Local Simulated-Preview View (`V_prev`):** Sample a contiguous `30s` excerpt (biased 50% toward `0-30s` and 50% toward high-energy chorus, mirroring real Deezer/iTunes preview policies!), apply `128k MP3` / `96k AAC` codec simulation (`augs.py`), split into `2x15s`, and pass through the student -> `z_core_prev`.
   - **Loss:** `L_l2g = 1 - cos(z_core_prev, z_core_full) + 0.5 * L_siglip_crossview(z_core_prev, z_core_full)`.
   - Result: On a 30s preview, `z_core` actively predicts the **expected full-song representation**, completely closing preview-vs-full cosine drift!
2. **Position-Invariant `z_core` + Coverage-Gated `z_arc`:**
   - `z_core` uses **pure attention-weighted bag pooling** (zero cross-chunk variance stats, zero raw `xchunk_div`, positional embeddings dropped with `p=0.5` during training). We enforce a hard CI health gate: **linear domain-leakage probe (`full` vs `preview_30s`) on `z_core` MUST satisfy `ROC-AUC <= 0.58`** (down from today's `0.9126`!).
   - `z_arc` (64-d macro-structure & dynamicity residual: intro-to-peak build, vocal-entry arc, bridge contrast, full-track pacing, duration embedding) is multiplied by a smooth coverage confidence gate `alpha(cov) = sigmoid((cov_span_s - 45.0) / 10.0)` where `cov_span_s = t_last_end - t_first_start` (`alpha ~= 0.0` for `<= 30s` previews; `alpha -> 1.0` for `>= 90s` full tracks).
   - At retrieval time: `score = score_core(z_core) + alpha(cov) * score_arc(z_arc)`. Previews are **never penalized** for lacking macro-arc (`0.0` neutral prior), while full-audio tracks receive an **additive boost** whenever the user has a strong structural/pacing preference!
3. **Calibrated Within-Domain Dynamicity Normalization (Immediate Zero-GPU Fix for `bench/dynamicity.py`):**
   - For the existing `v2` pipeline, compute rank-quantile normalization of `xchunk_div`, `stem_energy_var`, and `loudness_flux_var` **separately within `audio_kind='preview_30s'` vs `audio_kind='full_3x15s'`** (or drop cross-chunk stats whenever mixing domains and rely solely on *intra-chunk* `K=6` `step_mean` / `step_max` which are strictly identical between 30s previews and full tracks!).
4. **Mixed-Batch Balanced Sampling in Stage 2 (`Stage2SigLIPTasteLoss`):**
   - In every Stage 2 CF batch, randomly downgrade `50%` of full tracks to simulated `2x15s` previews so positive ListenBrainz pairs include `(full, full)`, `(full, preview)`, and `(preview, preview)` equally.

---

## Part 2: Squeezing Maximum Signal Out of `15s`/`30s` Audio & Frontend

### 2.1 Forensic Signal-Destruction Audit of Current Codebase

We audited `src/eigenrhythm/audio/chunks.py`, `src/eigenrhythm/audio/encoders_v2.py`, `src/eigenrhythm/encoder_v1/frontend.py`, `src/eigenrhythm/encoder_v1/augs.py`, and `src/eigenrhythm/harvest/previews.py` against direct signal measurements on `340` real audio files (`100` local library tracks, `100` raw `data/previews/` MP3/M4A files, `80` `bench_p6` packed `.opus` chunks, `60` library packed `.opus` chunks) and `25` paired lossless FLAC -> Opus transcodes.

#### Empirical Spectral Bandwidth & Stereo Imaging Measurements

| Signal Metric | Local Library Full (`n=100`, `44.1/48k` FLAC/Opus) | Raw 30s Previews (`n=100`, `44.1k` 95% MP3 / 5% AAC) | Packed `bench_p6` Chunks (`n=80`, `24k` mono `32k` Opus) | Packed Library Chunks (`n=60`, `24k` mono `32k` Opus) |
|---|---:|---:|---:|---:|
| **Spectral Cutoff (`-45 dB` vs 1-4k, med)** | **20,191 Hz** (`p10: 20,026`) | **16,656 Hz** (`p10: 16,326`) | **12,205 Hz** (brickwalled!) | **12,293 Hz** (brickwalled!) |
| **`8-12 kHz` PSD vs `1-4 kHz` (med)** | `-9.76 dB` | `-11.29 dB` | `-13.73 dB` | `-8.71 dB` |
| **`12-16 kHz` PSD vs `1-4 kHz` (med)** | **`-14.61 dB`** | **`-17.01 dB`** (`2.4 dB` gap!) | `-45.52 dB` (destroyed) | `-39.95 dB` (destroyed) |
| **`16-20 kHz` PSD vs `1-4 kHz` (med)** | **`-20.14 dB`** | **`-35.72 dB`** (**`15.6 dB` cliff!**) | `-111.44 dB` (destroyed) | `-109.26 dB` (destroyed) |
| **Tracks w/ Strong `12-16 kHz` (`> -25 dB`)** | **98.0%** | **87.0%** | **0.0%** | **0.0%** |
| **Tracks w/ Strong `16-20 kHz` (`> -30 dB`)** | **91.0%** | 32.0% | **0.0%** | **0.0%** |
| **Broadband Stereo Side Share `S/(M+S)`** | **0.130** (`p90: 0.272`) | **0.118** (`p90: 0.284`) | **0.000** (wiped!) | **0.000** (wiped!) |
| **Sub-Bass `<250 Hz` Side Share** | 0.021 (mono bass) | 0.029 (mono bass) | 0.000 | 0.000 |
| **Mid `250-2k Hz` Side Share** | **0.250** (`p90: 0.377`) | **0.230** (`p90: 0.448`) | **0.000** | **0.000** |
| **High `2-8k Hz` Side Share** | **0.279** (`p90: 0.442`) | **0.272** (`p90: 0.480`) | **0.000** | **0.000** |
| **Air `8-16k Hz` Side Share** | **0.244** (`p90: 0.434`) | **0.215** (`p90: 0.475`) | **0.000** | **0.000** |
| **1s Temporal Stereo-Width Std** | **0.036** (`p90: 0.087`) | **0.045** (`p90: 0.101`) | **0.000** | **0.000** |
| **Inter-Channel Coherence (`ICC`, med)** | **0.477** (`p10: 0.262`) | **0.523** (`p10: 0.261`) | **1.000** (mono) | **1.000** (mono) |
| **Mean `|ILD|` (`200-10k Hz`, med)** | **0.77 dB** (`p90: 1.26`) | **0.78 dB** (`p90: 1.43`) | **0.00 dB** | **0.00 dB** |
| **Phase Difference `|sin(IPD)|` (med)** | **0.173** (`p90: 0.459`) | **0.164** (`p90: 0.431`) | **0.000** | **0.000** |

#### Five Critical Insights From the Signal Audit

1. **Sample Rate (`24 kHz` vs `32 kHz` vs `44.1/48 kHz`) - Why `32 kHz` Wins Decisively:**
   - **`24 kHz` (`12 kHz` Nyquist) is strictly suboptimal:** `98.0%` of library tracks and `87.0%` of raw 30s previews carry substantial `12-16 kHz` energy (hi-hat sizzle, cymbal decay, hyperpop/electronic supersaw air, vocal breath/sibilance). Even worse, `CLAP2-L` (`arXiv:2611.11592`, our #1 pure-audio teacher on Cold `0.0604` and Sticky `0.0640`) is natively a **`32 kHz`** model that we have been feeding `12 kHz`-brickwalled chunks!
   - **`44.1/48 kHz` introduces a dangerous `15.6 dB` codec domain cliff above `16 kHz`:** While `91%` of library tracks have strong `16-20 kHz` content (`-20.1 dB`), Deezer `128k` MP3 previews brickwall around `16.6 kHz` (`-35.7 dB` in `16-20 kHz`). Without aggressive lowpass regularization, a `48 kHz` encoder can trivially distinguish local FLACs from Deezer previews via `16-20 kHz` energy alone.
   - **`32 kHz` (`16 kHz` Nyquist) hits the exact Pareto optimum:** It preserves the entire `12-16 kHz` band where library (`-14.6 dB`) and previews (`-17.0 dB`) match within `2.4 dB`, aligns natively `1:1` with `CLAP2-L`, keeps the exact same Conformer sequence length (`hop=333` -> `96.1 Hz` -> `240` tokens/15s, **0% extra Transformer FLOPs**), and eliminates the `16-20 kHz` MP3 cliff!

2. **Stereo Imaging (`Mid/Side` + `ILD` + `ICC/IPD`) Is Rich, Consistent Across Previews & Library, and Currently 100% Destroyed:**
   - Look how closely raw 30s previews match lossless library tracks on stereo metrics: broadband `S/(M+S)` `0.118` vs `0.130`, high-band `2-8 kHz` side share `0.272` vs `0.279`, `ICC` `0.523` vs `0.477`, `|ILD|` `0.78` vs `0.77 dB`, `|sin(IPD)|` `0.164` vs `0.173`! Unlike `16-20 kHz`, **stereo imaging has almost ZERO preview-vs-library domain shift!**
   - Modern music mixes carry unmistakable stylistic signatures in stereo space: mono sub-bass (`0.021` side share) + wide supersaws/reverb/double-tracked guitars/panned hi-hats (`0.25-0.28` side share) + dynamic chorus widening (`1s` std `0.036-0.045`).
   - Current `chunks.py:decode_mono` (`-ac 1`) wipes all of this out, starving BOTH `encoder_v1/frontend.py` (which allocates 48 Side Mel + 2 stereo energy channels = `20.8%` of its input channels to stereo!) AND `encoders_v2.py:StemSeparator` (`HTDemucs`), which relies on stereo panning cues (`vocals/bass` center vs `drums/guitars/synths` panned) to separate clean stems (cf. `arXiv:2507.00155`, *"Do Music Source Separation Models Preserve Spatial Information in Binaural Audio?"*, July 2025).
   - **Frontend upgrade (`Bovbjerg et al., WASPAA 2025, arXiv:2508.20914`):** `frontend.py` already computes Mid/Side magnitudes, but drops **frequency-resolved ILD** (left-vs-right panning per band) and **Inter-Channel Coherence (`ICC`) / Phase (`sin/cos IPD`)** (distinguishing decorrelated stereo reverb/chorus from hard-panned dry instruments!). Adding `16`-band `ILD` + `16`-band `Re(L*conj(R)) / sqrt(P_L P_R)` (`ICC_cos`) + `16`-band `Im(L*conj(R)) / sqrt(P_L P_R)` (`IPD_sin`) from the exact same `L/R` STFT costs `< 1 ms` and captures full stereo geometry.

3. **Paired Lossless FLAC -> Opus Storage Benchmark (`N = 25` Real FLACs, 15s Slices):**

| `libsndfile` Opus Config | Avg Size / 15s | Effective Bitrate | `3x15s` / `5x12s` / 100k Tracks (`5x12s`) | Mid LSD `0-8 / 8-12 / 12-16 / 16-20 kHz` (dB) | Side LSD `0-12 / 12-16 kHz` (dB) |
|---|---:|---:|---|---:|---:|
| **Current: `24k` mono `lvl=0.90`** | `58.6 KiB` | `32.0 kbps` | `176 KiB` / `234 KiB` / `22.4 GiB` | `0.94 / 2.32 / 71.89 / 90.91` | `130.69 / 120.66` |
| `24k` stereo `lvl=0.80` *(trap!)* | `208.8 KiB` | `114.0 kbps` | `626 KiB` / `835 KiB` / `79.6 GiB` | `0.12 / 2.58 / 73.87 / 93.15` | `1.56 / 74.70` |
| **`48k` stereo `lvl=0.85`** *(Rec. Default)* | **`162.1 KiB`** | **`88.5 kbps`** | `486 KiB` / `648 KiB` / **`61.8 GiB`** | **`0.22 / 0.75 / 1.40 / 4.20`** | **`2.35 / 6.66`** |
| **`48k` stereo `lvl=0.75`** *(Teacher Master)* | `254.5 KiB` | `139.0 kbps` | `764 KiB` / `1.02 MiB` / `97.1 GiB` | **`0.13 / 0.19 / 0.41 / 1.25`** | **`0.37 / 1.23`** |
| `48k` stereo `lvl=0.60` | `392.7 KiB` | `214.5 kbps` | `1.18 MiB` / `1.57 MiB` / `149.8 GiB` | `0.06 / 0.09 / 0.14 / 0.34` | `0.17 / 0.37` |

   **Surprise empirical catch:** Because Opus natively runs CELT at `48 kHz`, encoding **`48 kHz` stereo at `lvl=0.85` (`88.5 kbps`)** is **`22.4%` smaller on disk** than `24 kHz` stereo at `lvl=0.80` (`114.0 kbps`) while dropping `12-16 kHz` Mid LSD from **`73.87 dB -> 1.40 dB`** and `12-16 kHz` Side LSD from **`74.70 dB -> 6.66 dB`**! And at `61.8 GiB` per 100k tracks (`5x12s` full-spread), it fits comfortably on any local NVMe SSD (and note chunks are temporary/cacheable once embeddings are extracted).

4. **Single `n_fft=2048` Time-Frequency Uncertainty Trap (`encoder_v1/frontend.py`):**
   We audited the exact CQT semitone filterbank matrix (`build_cqt_logfreq_filterbank`) across sample rates and FFT sizes:

| Config | `df` (Hz/bin) | Window Length | Semitones Unresolved Below | Adj-Semitone `cos > 0.85` | Adj-Semitone `cos > 0.70` | Bass `C1-C3` Mean Adj-Cos | PyTorch `3x15s` CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Current `24k` `n_fft=2048`** | `11.72 Hz` | **`85.3 ms`** | **`197.1 Hz` (G3!)** | `15 / 83` | `24 / 83` | **`0.879`** (smeared!) | `741.1 ms` |
| `24k` `n_fft=4096` | `5.86 Hz` | `170.7 ms` | `98.5 Hz` (G2) | `3 / 83` | `12 / 83` | `0.614` | - |
| `32k` `n_fft=2048` | `15.62 Hz` | `64.0 ms` | **`262.8 Hz` (C4!)** | `20 / 83` | `29 / 83` | **`0.929`** (severe!) | `752.8 ms` |
| **`32k` `n_fft=4096`** | **`7.81 Hz`** | `128.0 ms` | **`131.4 Hz` (C3)** | **`8 / 83`** | **`17 / 83`** | **`0.747`** | **`690.5 ms`** |
| `48k` `n_fft=4096` | `11.72 Hz` | `85.3 ms` | `197.1 Hz` (G3) | `15 / 83` | `24 / 83` | `0.879` | `771.8 ms` |

   **The Dilemma & Exact Fix:** Moving to `32 kHz` with a single `n_fft=2048` would actually *worsen* bass CQT smearing (`unresolved < 262.8 Hz`, `C1-C3` cosine `0.929`), while using only `n_fft=4096` (`128 ms` window) would blur sharp `5-15 ms` kick/snare/hi-hat transients!
   **Solution: Dual-Resolution `32 kHz` Stereo STFT Frontend (`hop=333` -> `96.1 Hz`):**
   - **Short Transient Pass (`n_fft=512`, `16.0 ms` window, batched `[L, R]`):** computes **Mid log-Mel (`64` crisp transient bins)**, **high-resolution spectral flux onset strength**, and **per-band `ILD / ICC / IPD` spatial cues** (`32` ch). Crisp `16 ms` timing preserves hi-hat 32nd-notes, breakbeat chops, and drum punch.
   - **Long Harmonic Pass (`n_fft=4096`, `7.81 Hz` spacing, batched `[mid, side]`):** computes **Mid harmonic log-Mel (`64` bins)**, **Side log-Mel (`48` bins)**, and **CQT semitone bank (`84` bins, C1..B7, cleanly resolved down to `131 Hz` C3)** via ONE fused GEMM (`2049 x 196`).
   - Total CPU cost of adding a `n_fft=512` STFT on top of `n_fft=4096` is tiny (`< 12 ms` in ONNX) because `512`-point FFT is `~10x` cheaper than `4096`-point FFT!

5. **Additional High-ROI Frontend & Augmentation Upgrades:**
   - **Differentiable Lightweight HPSS (Harmonic-Percussive Contrast):** Traditional median-filter HPSS (`librosa.decompose.hpss`) is non-ONNX-friendly and slow on CPU, **but** a pure-PyTorch **separable time-vs-frequency `avg_pool2d` ratio** on `mid_mel` (`H = avg_pool_time(k=17)` capturing sustained harmonic chords vs `P = avg_pool_freq(k=9)` capturing vertical broadband drum hits, yielding soft Wiener mask `M_perc = P^2 / (H^2 + P^2 + eps)`) runs in **`< 2 ms`**, exports cleanly to ONNX opset 18, and directly aids drum/bass/other/vocal stem distillation without adding heavy conv layers!
   - **Perceptual K-Weighted Loudness (ITU-R BS.1770-4 Approximation) + Multi-Band Crest Factor:** Current `frontend.py` normalizes by flat unweighted RMS (`clip_rms`), where heavy sub-bass (`30-80 Hz`) dominates gain normalization even though human hearing is `-6 to -15 dB` less sensitive below `100 Hz`. Applying a fixed 10-float frequency-domain K-weighting curve (`+4 dB` high shelf above `1.5 kHz`, high-pass rolloff below `100 Hz`) to the STFT power spectrum yields **true LUFS-matched normalization**, **Short-Term Loudness Range (LRA = `p95 - p10` of 3s K-weighted loudness)**, and **sub/mid/high per-band crest factor** (distinguishing brickwall-limited mastering from punchy transient-rich mixes!).
   - **Fix `encoder_v1/augs.py:29-36` Codec Profiles for `32 kHz`:** Update `CODEC_PROFILES` to cover real preview and legacy-cache distributions: `32k Opus` (`12.0 kHz` + mono fold option), `64k` (`13.5 kHz`), `96k` (`15.0 kHz`), `128k MP3` (`16.0 kHz` shelf), and `192k+` (`full 16 kHz`), plus explicit **frequency-band side attenuation** matching joint-stereo MP3/AAC!
   - **Test-Time Multi-Crop Aggregation (TTA) for 30s Previews vs Full Tracks:**
     - On `30s` previews: **`2x15s` non-overlapping (`0-15s`, `15-30s`)** is strictly Pareto-optimal (`0.0494` Cold NDCG vs `0.0493` for `3x15s` at `-33%` compute). If 3 passes are budgeted, prefer **`3x10s` non-overlapping (`0-10s`, `10-20s`, `20-30s`)** (zero double-counting of the middle `15s` and cleaner intra-preview dynamicity!) or `2x15s` + `1x` loudness/width-clean pass rather than `50%` overlapping `3x15s`.
     - On full tracks (`>= 90s`): **`5x12s` chronological salience spread** (`60s` total) gives the best accuracy/compute ratio, scaling smoothly to `7x10s` (`70s`) for personal library indexing.

---

## Part 3: Verified 2025-2026 Frontier Literature Map

Every citation below was verified via web search as of December 2026:

| Paper / System | Authors / Venue | Verified ID | Core Relevance to `eigenrhythm` |
|---|---|---|---|
| **YuE2 / `MERT-v2-FullSong`** | Yuan et al. (M-A-P), Sept 2026 | `arXiv:2609.33757` | `632M` 24-layer Transformer pretrained on `30-360s` full songs (`25 Hz`); prime candidate offline full-song teacher for Phase 7.2 |
| **SheetSage2** | M-A-P, Oct 2026 | `arXiv:2610.05336` | Adapters over `MERT-v2-FullSong` for coherent full-song lead-sheet transcription |
| **CLAP2 / LAION-Audio-XL** | LAION, Nov 2026 | `arXiv:2611.11592` | `32 kHz` `960-d` NaFlex ViT trained on `365M` variable-length clips (`<= 30s`); already promoted as our #1 pure-audio teacher |
| **SongFormer** | Hao et al., Oct 2025 | `arXiv:2510.02797` | Multi-resolution SSL fusion + 4-layer RoPE Transformer + learned source embedding on `SongFormDB` (`14k` songs) for MSA |
| **TASTE (`MuQ-token`)** | Feb / Apr 2026 | `arXiv:2604.20847` | Efficient multi-layer feature aggregation from large music SSL encoders for cold-start RecSys recall & CTR |
| **DINO-A** | Aug 2026 | `arXiv:2608.10659` | Adapts DINO multi-crop local-to-global EMA self-distillation to audio spectrograms; directly inspires our `V_prev -> V_full` distillation |
| **SLAP (Variable-Duration)** | Jan 2026 | `arXiv:2601.12594` | Scalable language-audio pretraining (`109M` pairs) natively handling variable-duration audio without fixed cropping |
| **SLAP (Siamese Music)** | June 2025 | `arXiv:2506.17815` | BYOL-style negative-free music-language pretraining reducing batch-size & modality-gap constraints |
| **OMAR-RQ** | Alonso-Jimenez et al. (MTG-UPF), ACM MM 2025 | `arXiv:2507.03482` | `330k`-hour open multi-feature FSQ music encoder (`25 Hz`); our current fine-grained temporal + stem teacher |
| **MuQ & MuQ-MuLan** | Zhu et al. (Tencent AI Lab), Jan 2025 | `arXiv:2501.01108` | Mel-RVQ SSL + music-text contrastive model; our core semantic & vibe-search teacher |
| **CLaMP 3** | Wu et al., ACL 2025 | `arXiv:2502.10362` | Universal cross-modal/cross-lingual MIR across audio, MIDI, and sheet music (`M4-RAG` `2.31M` pairs) |
| **Mamba-3** | Lahoti et al., ICLR 2026 | `arXiv:2603.15569` | Complex-valued MIMO SSMs with $O(L)$ scaling; strong GPU long-sequence candidate, deferred on CPU due to ONNX kernel gaps |
| **H-Net** | Hwang, Wang, Gu (CMU / Cartesia), July 2025 | `arXiv:2507.07955` | End-to-end dynamic chunking for hierarchical sequence compression without fixed tokenization grids |
| **Segment Transformer** | Kim & Go (MIPPIA), Sept 2025 | `arXiv:2509.08283` | Segment-level SSL + inter-segment structural Transformer for full-song analysis |
| **MOSS-Audio-Tokenizer** | Feb 2026 | `arXiv:2602.10934` | `1.6B` causal Transformer tokenizer at `12.5 Hz` across speech, sound, and music |
| **HeartMuLa / HeartCodec** | Jan 2026 | `arXiv:2601.10547` | Open-source full-song music foundation suite with `12.5 Hz` `HeartCodec` |
| **Music2Latent2** | Jan 2025 | `arXiv:2501.17578` | Consistency autoencoder pairing compressed audio latents with global **summary embeddings** |
| **FullDiT** | Aug 2026 | `arXiv:2608.08787` | Full-context non-causal DiT proving `30s` windows fail multi-minute musical coherence |
| **SongEval** | May 2025 | `arXiv:2505.10793` | Full-length song aesthetics benchmark (coherence, memorability, musicality) |
| **Spatial Preservation in MSS** | July 2025 | `arXiv:2507.00155` | Demonstrates spatial cue loss in music source separation pipelines on stereo/binaural inputs |
| **Spatial Distillation (Binaural)** | Bovbjerg et al., WASPAA 2025 | `arXiv:2508.20914` | Feature distillation of interaural spatial cues (`ILD/IPD`) into audio encoders |
| **All-In-One** | Kim & Nam, WASPAA 2023 | `arXiv:2307.16425` | Joint metrical + functional structure analysis (`intro/verse/chorus/bridge/outro`) via neighborhood attention |
| **Streaming Skip & Structure** | Montecchio, Roy, Pachet, *PLOS ONE* 2020 | DOI `10.1371/journal.pone.0234474` | Direct empirical link between early streaming skip profiles (`0-15s`) and intro-to-verse structural boundaries |

---

## Part 4: Prioritized Experiment & Implementation Roadmap

Ordered strictly by **ROI-per-GPU-hour** and **Phase 7 (`#530`) dependency order** (what MUST be locked before spending Colab GPU hours vs what runs cleanly on local CPU or in Phase 7.2):

### Priority 0 (Pre-`#530` Gate: Local CPU + Data Pipeline, Zero GPU Cost)

1. **Experiment P0-1: Upgrade `chunks.py` to `48 kHz` Stereo `~88 kbps` Opus + Chronological `5x12s` Salience Spread (Full) / `2x15s` Non-Overlapping (30s Preview)**
   - **Code touchpoints (future PR):** `src/eigenrhythm/audio/chunks.py`, `src/eigenrhythm/harvest/resolvers.py`, `config.example.toml`.
   - **Why BEFORE `#530`:** Re-running Stage 1 teacher extraction (`HTDemucs` + `CLAP2-L` + `MuQ-MuLan` + `MERT-v1-330M` + `OMAR-RQ`) on `24 kHz` mono `32k` Opus would permanently bake `12 kHz` brickwalling and dead stereo channels into our Stage 1 teacher cache!
   - **Verification Gate:** On a `500`-track `bench_p6` raw-preview subset (from `data/previews/`), verify `CLAP2-L` extracted from `48k` stereo `88k` Opus vs legacy `24k` mono `32k` Opus improves standalone Cold NDCG@20 / Sticky NDCG@20, and verify `HTDemucs` stereo stem separation lowers cross-stem vocal bleed vs mono-duplicated input.
2. **Experiment P0-2: Fix Preview-vs-Full Domain Leakage in Current `v2` Dynamicity (`bench/dynamicity.py`)**
   - **Cost:** `< 5 min` local CPU.
   - **Change:** Restrict cross-domain ranking dynamicity features to intra-chunk `K=6` metrics (`step_mean`, `step_max`) OR apply within-`audio_kind` rank-quantile normalization so `xchunk_div` / `stem_energy_var` / `loudness_flux_var` no longer separate full tracks from 30s previews at `0.91` ROC-AUC.
   - **Promotion Gate:** Domain-leakage linear probe ROC-AUC drops from `0.9126 -> <= 0.55` with zero regression on `bench_p6` Cold NDCG@20 and personal ear-test.

### Priority 1 (Pre-`#530` Architecture Upgrade: `encoder_v1` v1.2 Frontend & Dual-View Training)

3. **Experiment P1-1: Upgrade `encoder_v1/frontend.py` to `32 kHz` Dual-Resolution Stereo STFT (`n_fft=512` + `n_fft=4096`) + `ILD/ICC/IPD` + Lightweight HPSS + K-Weighted LUFS**
   - **Cost:** Local CPU unit tests + ONNX opset 18 dynamic INT8 parity & latency benchmark (`< 1 hour`).
   - **Exact spec:**
     - Input: `32 kHz` stereo `(B, 2, T)`, `hop=333` (`~96.1 Hz`), `15s` (`480,000` samples -> `1,441 -> 240` Conformer tokens) or `12s` (`384,000` -> `1,153 -> 192` tokens).
     - Short `n_fft=512` (`16 ms`) batched `[L, R]` STFT: `64` transient Mid Mel + `16`-band `ILD` + `16`-band `ICC_cos` + `16`-band `IPD_sin` + crisp spectral flux.
     - Long `n_fft=4096` (`7.81 Hz`) batched `[Mid, Side]` STFT: `64` harmonic Mid Mel + `48` Side Mel + `84` CQT semitone bins (`C1..B7`, `C1-C3` cosine drops `0.929 -> 0.747`) + separable-pool `HPSS` percussive ratio (`16` bands) + K-weighted LUFS / LRA / 3-band crest descriptors.
     - Update `encoder_v1/augs.py` `CODEC_PROFILES` to `32 kHz` (`32k Opus / 64k / 96k / 128k MP3 16k shelf / 192k`) + keep mono-fold aug (`p=0.25`) so mono files stay exact.
   - **Promotion Gate:** ONNX opset 18 dynamic INT8 min cosine parity `>= 0.999` across all heads; `base` INT8 `3x15s` latency `<= 380 ms` (`>= 115x` RTF) on `flowz13`; exact mono & K-weighted loudness invariance verified by unit tests.
4. **Experiment P1-2: Add Variable-Bag `AggNet` + DINO-A Local-to-Global Preview->Full Self-Distillation (`encoder_v1/model.py`, `distill.py`)**
   - **Cost:** Included directly inside `#530` Stage 1 / Stage 2 Colab training (`~+5%` step overhead on A100/H100; `AggNet` is only `~2.5M` params, `< 2 ms` ONNX CPU).
   - **Exact spec:**
     - Train on full-length CC tracks (`MTG-Jamendo` 55k full + `FMA-large`) with paired global `S=5` spread views (`V_full` through EMA teacher) and local simulated 30s preview views (`V_prev`, `2x15s` + `128k MP3` aug).
     - Output factorized `z_core (256-d, MRL [64, 128, 256])` (domain-invariant) + coverage-gated `z_arc (64-d)` (zeroed when `span <= 35s`, active on full tracks).
   - **Promotion Gate:**
     - `z_core` preview-vs-full domain-leakage probe `ROC-AUC <= 0.58`.
     - Zero degradation on `bench_p6` 30s-preview retrieval (`2x15s` matches or beats legacy `3x15s`).
     - Measurable lift (`>= +0.005` NDCG@20 or `+0.01` AUC) on full-audio `5x12s` evaluation (measured on held-out local library + `ytdlp` full-audio benchmark split) over `2x15s` preview-cropped evaluation of the exact same tracks!

### Priority 2 (Phase 7.2 / Post-`#530`: Full-Song Teacher Distillation & Structural Intelligence)

5. **Experiment P2-1: Full-Song Teacher Probe (`MERT-v2-FullSong` `arXiv:2609.33757` + `SongFormer` `arXiv:2510.02797`)**
   - **Cost:** Small Colab A100 probe (`~2-4 CU`) on `2,000` full-length tracks (`MTG-Jamendo` + local library / `ytdlp` full-audio pairs).
   - **Goal:** Quantify exact marginal retrieval & skip-prediction lift of true full-song `MERT-v2-FullSong` embeddings and `SongFormer` structural boundaries over `5x12s` salience-spread `CLAP2-L + MuQ-MuLan + MERT-v1-330M`. Only promote `MERT-v2-FullSong` as an offline teacher for `AggNet`'s `z_arc` head if it clears `>= +0.004` Cold/Sticky lift on full tracks!
6. **Experiment P2-2: Dedicated Intro Skip-Trigger Head (`0-12s`)**
   - **Cost:** Local CPU experiment on `data/library.db` (`556` post-cutoff Quod Libet play-vs-skip tracks, extending Phase 6g's `+0.0334` AUC Skip-Subspace Ridge!).
   - **Goal:** Extract `0-12s` intro embeddings on the `556` Quod Libet tracks and measure whether pairing intro features with full-track features further boosts `veto/skip-vs-play` AUC beyond Phase 6g's `0.5935`.

---

## Appendix: Exact Reproducibility Summary of Local Read-Only Diagnostics

All local measurements in this report were executed strictly read-only on `flowz13` (`AMD Ryzen AI MAX+ 395`, `OMP_NUM_THREADS=16`) against `/home/q/Development/Projects/music-discovery/data/`:
- **Database & Audio Signal Audit:** `3,643` local tracks (`library.db`), `23,550` candidates, `10,378` `bench_p6` tracks (`corpus.sqlite`), `100` random local audio files, `100` raw `data/previews/` files, `80` `bench_p6` `.opus` chunks, `60` library `.opus` chunks, and `25` paired lossless FLAC -> `libsndfile` Opus transcodes.
- **Chunk Retrieval Ablation:** `10,247` tracks x `3` chunks across `258` ListenBrainz users using exact `fast_pack_p6f.npz` splits (`Cold`, `Sticky >= 3`, `IPS Cold`, `Strict R6`) on `MuQ-MuLan`, `CLAP2-L`, `MERT-v1-330M`, `OMAR-RQ`, and their 4-teacher fusion.
- **Preview-vs-Full Domain Leakage Probe:** `26,330` items in `data/embeddings_v2/` (`3,643` library full, `1,734` `ytdlp` full candidates, `19,147` `preview_30s` candidates) + `data/embeddings/{library,candidates}.npz`, evaluated via 5-fold CV linear Ridge classifier on 9 cross-chunk statistics (`0.9092` and `0.9126` ROC-AUC).
- **Frontend Math & CPU Scaling Audit:** Analytical semitone filterbank cosine overlap matrix on `build_cqt_logfreq_filterbank` + PyTorch `StereoMultiResFrontend` latency sweeps (`24/32/48 kHz`, `3x15s / 5x12s / 7x10s / 1x240s`).
