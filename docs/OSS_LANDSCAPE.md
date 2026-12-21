# Open-Source & Indie Audio-First Music Discovery Landscape (2023-2026)

*Link-verified audit of real-world public software, self-hosted engines, HuggingFace releases, indie web tools, and streaming client extensions comparable to `eigenrhythm` (complementing the academic paper scan in [FRONTIER_RESEARCH.md](FRONTIER_RESEARCH.md)).*

---

## Executive Verdict: Does Anything Match `eigenrhythm`'s Stack?

**No.** Across GitHub, HuggingFace, HackerNews, `r/selfhosted`, `r/musichoarder`, and the Spicetify/YouTube Music ecosystems, **zero public projects** combine:
1. 2025-2026 open-weight music SSL foundation ears (`OMAR-RQ` + `MuQ-MuLan`),
2. 4-stem energy-gated separation (`HTDemucs`) with asymmetric skip-veto scoring (`Signed MaxSim`),
3. Global collaborative-filtering-to-audio distillation (ListenBrainz/MusicBrainz `SigLIP` projected onto frozen audio representations),
4. A PU-debiased, repeat-decoupled personal taste model (`ACT-R` / `REACTA` / `PLE`) trained on real plays + skips, and
5. Out-of-library candidate harvesting + multi-source preview/audio resolution (`deezer -> itunes -> ytdlp -> slskd`) served over OpenSubsonic.

Instead, the real-world landscape is fractured into four disconnected silos, and **four specific projects come closest on individual axes**:
- **Closest audio-first catalog discovery engine:** [`yassinsolim/soundalike`](https://github.com/yassinsolim/soundalike) (1.1M-track preview index using CLAP PCA64 + EfficientNet in prod, benchmarking MERT/MuQ/MuQ-MuLan in `anysong`, with a Spicetify extension). Pure stateless seed-track similarity; no personal taste head, no skips, no stems, no CF distillation.
- **Closest self-hosted audio stack (adoption & polish):** [`NeptuneHub/AudioMuse-AI`](https://github.com/NeptuneHub/AudioMuse-AI) (MusiCNN + distilled 23MB ONNX `DCLAP`, Navidrome/Jellyfin plugins, skip-streak heuristic pivot). Local-library only; no foundation SSL ears, no learned taste head, no stems.
- **Closest local learned personal taste evaluator:** [`volotat/Anagnorisis`](https://github.com/volotat/Anagnorisis) (trains a local feed-forward evaluator on user ratings/plays/skips over `jina-embeddings-v5-omni-small`). General media organizer, local files only, generic omni-embeddings, no stems/ACT-R/PU debiasing/CF grounding.
- **Closest offline ListenBrainz model distribution on HuggingFace:** [`wa-th/melodybrain-models`](https://huggingface.co/datasets/wa-th/melodybrain-models) (pre-packaged 100k-5M track ListenBrainz/MusicBrainz `int8` USearch cosine bundles). Pure CF with **zero audio encoder** (blind to cold-start and Bandcamp/underground releases).

---

## Master Comparison Table

| Project | Category | Audio Encoder / Representation | Learned Personal Taste Head? | Skip / Negative Feedback? | Stem-Aware? | Discovers Unowned / External Tracks? | Link |
|---|---|---|---|---|---|---|---|
| **`eigenrhythm`** (target) | Local-first engine + OpenSubsonic | `OMAR-RQ` + `MuQ-MuLan` + ListenBrainz SigLIP CF distillation | Yes (PU-debiased, `ACT-R`/`REACTA`/`PLE`, ensemble) | Yes (energy-gated `Signed MaxSim` skip veto) | Yes (`HTDemucs` 4-stem + full mix) | Yes (`harvest`, Bandcamp/YT/Deezer/iTunes/`slskd`) | Local repo |
| **AudioMuse-AI** (+ `DCLAP`) | Self-hosted companion (Navidrome/Jellyfin/Plex) | `MusiCNN` (Essentia) + `LAION-CLAP` / distilled `DCLAP` (7M ONNX) | No (centroid / weighted top-plays "Sonic Fingerprint") | Heuristic only (client 3-skip cluster pivot) | No | No (local server library only) | [GitHub](https://github.com/NeptuneHub/AudioMuse-AI) |
| **Harmonie** | Self-hosted Jellyfin backend + plugin | `essentia-tensorflow` (`Discogs-EffNet`, 400 styles) | No (history/favorite weighted mixes) | No | No | No (local Jellyfin library only) | [GitHub](https://github.com/mxschll/harmonie) |
| **Music Assistant 2.9+** | Self-hosted multi-source server | Local ONNX + `CLAP` (~300MB) + scalar feel scores | No (seed similarity / radio) | No | No | Only within connected providers | [GitHub](https://github.com/music-assistant/server) |
| **Familiar** | Self-hosted music player | `LAION-CLAP` + BPM/key/mood + opt-in fingerprint cache | No (semantic search + mood grid + Claude chat) | No | No | No (local library only) | [GitHub](https://github.com/seethroughlab/familiar) |
| **Anagnorisis** | Local AI media organizer/rec | `jina-embeddings-v5-omni-small` (formerly `CLAP`) | **Yes** (local MLP trained on ratings/plays/skips) | Yes (training label input) | No | No (local library only) | [GitHub](https://github.com/volotat/Anagnorisis) |
| **Mycelium** | Plex AI search/playlist tool | **`MuQ` / `MuQ-MuLan`** or `LAION-CLAP` | No (text/audio query similarity) | No | No | No (local Plex library only) | [GitHub](https://github.com/marceljungle/mycelium) |
| **bliss-rs** / `blissify-rs` | Rust MIR library / MPD tool | 20 DSP floats (MFCC, chroma, tempo, loudness) | No (Euclidean/Mahalanobis kNN) | No | No | No (local files only) | [GitHub](https://github.com/Polochon-street/bliss-rs) |
| **Plex Sonic Analysis** | Proprietary media server (Plexamp) | Closed TFLite (~50-d vector, 16kHz mono, MusiCNN-like) | No (vector distance + graph pathing) | No | No | No (local Plex library only) | [plex.tv](https://www.plex.tv/) |
| **LMS** | Self-hosted C++ music server | `MSD_musicnn_embedding.onnx` (replaced AcousticBrainz) | No (track-to-track radio) | No | No | No (local files only) | [GitHub](https://github.com/epoupon/lms) |
| **beets-xtractor / beetmatch / vibenet** | CLI library manager plugins | Essentia SVMs + `Musly` (MFCC) / `vibenet` EfficientNet | No | No | No | No (local library only) | [xtractor](https://github.com/adamjakab/BeetsPluginXtractor), [vibenet](https://github.com/jaeheonshim/vibenet) |
| **Soundalike** | Indie audio search + Spicetify/Web/iOS | `CLAP` PCA64 + EfficientNet PCA64 (prod); benchmarks `MERT`/`MuQ`/`MAEST` | No (stateless seed-track & 10-20s part match) | No | No | **Yes** (~1.1M preview catalog) | [GitHub](https://github.com/yassinsolim/soundalike) |
| **MERIT** | Open research model (AMAAI Lab) | Frozen `m-a-p/MERT-v1-330M` + 3x 128-d heads | No | No | Partial (disentangled melody/rhythm/timbre, no stem separation) | N/A (embedding model only) | [GitHub](https://github.com/AMAAI-Lab/MERIT), [HF](https://huggingface.co/amaai-lab/merit) |
| **MelodyBrain** | Offline ListenBrainz HF bundles | **None** (pure ListenBrainz/MusicBrainz CF `int8` USearch) | No | No | No | Yes (100k-5M MBID catalog; zero cold-start) | [HF](https://huggingface.co/datasets/wa-th/melodybrain-models) |
| **ListenBrainz Troi / LB Radio** | Open CF platform | **None** (implicit ALS CF + tags/MBIDs; AcousticBrainz retired) | Global CF (not per-user audio head) | No | No | Yes (MBID/scrobble catalog) | [GitHub](https://github.com/metabrainz/troi-recommendation-playground) |
| **Maroofy** | Indie web discovery (Show HN 2023) | Proprietary neural audio model on 120M+ iTunes previews | No (seed-track vector search) | No | No | Yes (iTunes/Apple Music catalog) | [maroofy.com](https://maroofy.com/) |
| **Drift** (`drift-for-spotify`) | Spicetify autoplay replacement | **None** (Spotify internal/session metadata) | Session heuristic (recency-weighted likes/skips) | Yes (pushes session wave away) | No | Yes (Spotify catalog) | [GitHub](https://github.com/mayl0o/drift-for-spotify) |
| **Musical DNA** | Spicetify bandit recommender | **None** (local IndexedDB history + Spotify seeds) | **Yes** (multi-armed bandit over seed sources) | Yes ("anti-taste" + permanent dismiss) | No | Yes (Spotify catalog) | [GitHub](https://github.com/D4vRAM369/musical-dna_spicetify) |

---

## 1. Self-Hosted & Local Audio-Embedding Recommenders

The self-hosted music community (`r/selfhosted`, `r/musichoarder`, Navidrome, Jellyfin, Home Assistant) experienced a wave of "bring Plexamp Sonic Analysis to open-source servers" projects in 2024-2026. **Every single one shares two structural ceilings:** they only index tracks already owned on disk, and none have adopted 2025-2026 music SSL foundation models (`OMAR-RQ`, `MuQ`, `MuQ-MuLan`) or stem separation.

### 1.1 Active Deep-Embedding Self-Hosted Engines
- **AudioMuse-AI** ([`NeptuneHub/AudioMuse-AI`](https://github.com/NeptuneHub/AudioMuse-AI)): The dominant self-hosted sonic analysis stack for Navidrome ([`AudioMuse-AI-NV-plugin`](https://github.com/NeptuneHub/AudioMuse-AI-NV-plugin) via OpenSubsonic `sonicSimilarity` / `getSimilarSongs`), Jellyfin ([`audiomuse-ai-plugin`](https://github.com/NeptuneHub/audiomuse-ai-plugin) overriding `/Item/id/InstantMix`), Emby, Plex, and Lyrion/LMS.
  - *Encoders:* Uses `MusiCNN` / Essentia ONNX models for acoustic tagging/similarity, Whisper + GTE + Silero for lyrics, and **`DCLAP`** ([`NeptuneHub/AudioMuse-AI-DCLAP`](https://github.com/NeptuneHub/AudioMuse-AI-DCLAP)), a distilled student of the LAION-CLAP audio tower compressed from ~80M params (~295MB) down to **~7M params (~23MB ONNX)** so text-to-music search runs on a Raspberry Pi 5.
  - *Taste & Skips:* Computes a "My Sonic Fingerprint" profile from top-played tracks in Postgres via cosine similarity, and client integrations (e.g., Symfonium) support a behavioral skip-streak pivot (e.g., 3 consecutive skips shifts the active cluster). No trained personal neural head, no PU debiasing, no stems.
- **Harmonie** ([`mxschll/harmonie`](https://github.com/mxschll/harmonie) + [`mxschll/jellyfin-harmonie`](https://github.com/mxschll/jellyfin-harmonie)): Clean Jellyfin-native sonic engine built on `essentia-tensorflow` (**`Discogs-EffNet`**, 400 multi-label Discogs style probabilities + embeddings). Generates upgraded Instant Mix, tunable-variance Radio/Drift mixes, and playback-weighted Daily/Discovery/Forgotten Favorites playlists inside Jellyfin. No CLAP/SSL foundation model, no learned neural taste model, no skip veto.
- **Music Assistant 2.9+ Sonic Analysis** ([`music-assistant/server`](https://github.com/music-assistant/server), [docs](https://music-assistant.io/)): Native local audio analysis provider downloading ~300MB of local **ONNX + CLAP** models to compute compact track fingerprints plus scalar feel scores (danceability, valence, arousal, instrumentalness, acousticness, energy, brightness, harmonic complexity). Drives native Endless Mix / Sonic Similarity radio and natural-language search. No personal taste head or skip modeling.
- **Familiar** ([`seethroughlab/familiar`](https://github.com/seethroughlab/familiar)): Self-hosted music player (Docker backend + macOS/iOS/PWA + Subsonic API) running **`LAION-CLAP`** for natural-language vibe search ("sounds like rain on a window"), BPM/key/valence/energy extraction, a 2D mood grid, and Claude-powered AI chat playlisting.
  - *Notable engineering idea:* Ships an **opt-in community analysis cache** keyed by hashed audio fingerprints because local CLAP indexing peaks at ~4GB RAM and takes hours on NAS hardware (users on weak NAS boxes must set `DISABLE_CLAP_EMBEDDINGS=true`).
- **Anagnorisis** ([`volotat/Anagnorisis`](https://github.com/volotat/Anagnorisis)): The closest self-hosted project to training a local neural taste head. Originally used separate `CLAP` (audio), `SigLIP` (image), and `Qwen` (text) towers before migrating to **`jinaai/jina-embeddings-v5-omni-small`** for unified multimodal vectors. Trains a local feed-forward evaluator network over embeddings using manual ratings, play counts, skips, and recency. However, it is a general media organizer rather than a music-specialized MIR engine: no music SSL encoder, no stem separation, no ACT-R / PU debiasing, and no external catalog discovery.

### 1.2 Legacy DSP, Closed TFLite & CLI Self-Hosted Tools
- **Plex Sonic Analysis** ([plex.tv](https://www.plex.tv/)): The UX gold standard (Plexamp Track Radio, Sonically Similar Artists, Sonic Adventure path-finding). Decodes audio locally to 16kHz mono 16-bit PCM and runs a proprietary CPU-bound **TensorFlow Lite** model (architecturally analogous to MTG's `MusiCNN`/Essentia) outputting a ~50-dim latent vector ("Musical Universe") + mood/energy scalars. Closed weights, Plex Pass paywalled, local library only, no personal taste head.
- **bliss-rs / blissify-rs** ([`Polochon-street/bliss-rs`](https://github.com/Polochon-street/bliss-rs), [`blissify-rs`](https://github.com/Polochon-street/blissify-rs)): Fast Rust rewrite of C `bliss` with Python (`maturin`) and TypeScript bindings. Extracts **20 float32 DSP features** (MFCCs, chroma, tempo, loudness) and ranks nearest neighbors via Euclidean/Mahalanobis distance for MPD/custom playlists. Great speed, low semantic ceiling.
- **LMS (Lightweight Music Server)** ([`epoupon/lms`](https://github.com/epoupon/lms)): C++ self-hosted streaming server that replaced its legacy AcousticBrainz MBID + Self-Organizing Map engine with local **`MSD_musicnn_embedding.onnx`** inference.
- **beets ecosystem**: [`adamjakab/BeetsPluginXtractor`](https://github.com/adamjakab/BeetsPluginXtractor) (`beets-xtractor`, Essentia `streaming_extractor_music` + SVM mood/genre tags), `beets-beetmatch` (PyPI, uses `pymusly`/`libmusly`), and [`jaeheonshim/vibenet`](https://github.com/jaeheonshim/vibenet) (lightweight EfficientNet predicting Spotify-style valence/energy/danceability/acousticness scalars directly from raw audio).
- **Musly** ([`dominikschnitzer/musly`](https://github.com/dominikschnitzer/musly)) & **Moodbar** ([`exaile/moodbar`](https://github.com/exaile/moodbar)): Classic C/C++ DSP tools (Mandel-Ellis MFCC + Jensen-Shannon divergence + Mutual Proximity for Musly; RGB low/mid/high timeline strip visualization for Moodbar).
- **Funkwhale** ([funkwhale.audio](https://funkwhale.audio/)) & **Maloja**: Explicitly **anti-algorithmic** (Fediverse social sharing and private local scrobble charting, respectively).

---

## 2. Foundation-Model, Stem-Aware, HuggingFace & Indie Discovery Projects

### 2.1 Public GitHub Projects Using `MuQ`, `MERT`, `OMAR-RQ`, `CLAP`, or `HTDemucs`
Despite strong open weights ([`MTG/omar-rq`](https://github.com/MTG/omar-rq), [`tencent-ailab/MuQ`](https://github.com/tencent-ailab/MuQ), [`yizhilll/MERT`](https://github.com/yizhilll/MERT), [`LAION-AI/CLAP`](https://github.com/LAION-AI/CLAP)), **almost nobody has deployed `OMAR-RQ` or `MuQ-MuLan` in a public end-user recommender**:
- **Soundalike** ([`yassinsolim/soundalike`](https://github.com/yassinsolim/soundalike)): The most impressive open-source audio-first discovery project found in this scan. Indexes **~1.1M tracks** from 30s previews with a Spicetify extension, web UI, and iOS app.
  - *Encoders:* Production uses **CLAP PCA64 + EfficientNet PCA64** plus tempo/dynamics/bass features; its experimental `soundalike.anysong` module benchmarks **`MERT`, `MuQ`, `MuQ-MuLan`, and `MAEST`** adapters for melody/acoustic retrieval.
  - *Smart UX:* Supports *"Match a part"* (select a 10-20s window inside a preview) and explicit rate-limit/429 handling (`--preview-rate`).
  - *Gap vs `eigenrhythm`:* Purely stateless seed-track similarity. Zero personal taste model, zero listening history, zero skip veto, zero stem separation, and preview-window blind spots (misses hooks outside the 30s preview).
- **Mycelium** ([`marceljungle/mycelium`](https://github.com/marceljungle/mycelium)): One of the only public self-hosted tools integrating **`MuQ` / `MuQ-MuLan`** (alongside `LAION-CLAP`) with Plex for natural-language vibe search and sample-audio similarity collections. Local Plex library only; no taste learning, skips, or stems.
- **MERIT** ([`AMAAI-Lab/MERIT`](https://github.com/AMAAI-Lab/MERIT), [`amaai-lab/merit` on HF](https://huggingface.co/amaai-lab/merit)): Research weights over frozen `m-a-p/MERT-v1-330M` with 3x 128-d projection heads disentangling **melody ($S_{mel}$), rhythm ($S_{rhy}$), and timbre ($S_{tim}$)**. Useful reference for multi-aspect retrieval, but not an end-user recommender and does not isolate stems (cannot gate vocal dealbreakers on instrumental tracks).
- **Blueprint / Demo Repos**: [`Philippe-Guerrier/music_rec_system`](https://github.com/Philippe-Guerrier/music_rec_system) (Essentia + LAION-CLAP + FAISS + local LLM explanations) and [`GabinVr/music-CLAP`](https://github.com/GabinVr/music-CLAP) (frozen MERT + text encoder joint space).
- **Stem Separation Ecosystem**: [`facebookresearch/demucs`](https://github.com/facebookresearch/demucs) (`htdemucs`) now has fast non-PyTorch runtimes like [`nikhilunni/demucs-rs`](https://github.com/nikhilunni/demucs-rs) (Rust/WebGPU/WASM) and [`ssmall256/demucs-mlx`](https://github.com/ssmall256/demucs-mlx) (Apple MLX). **Yet zero verified public personal music recommenders combine 4-stem separation (`vocals`/`drums`/`bass`/`other`) with audio foundation models and asymmetric skip vetoes.**

### 2.2 HuggingFace ListenBrainz / Collaborative Distillation Audit
We specifically searched HuggingFace for anyone distilling ListenBrainz, Last.fm, or Spotify playlist graphs into a lightweight open-weight audio-taste encoder:
- **Nobody has shipped a CF-to-audio distilled open-weight music encoder on HuggingFace.**
- What *does* exist on HuggingFace is strictly **CF-only** or **text/dataset-only**:
  - [`wa-th/melodybrain-models`](https://huggingface.co/datasets/wa-th/melodybrain-models) (MelodyBrain / MelodyBridge): Offline-first ListenBrainz + MusicBrainz CF bundles (`mini`: 100k tracks/64d, `lite`: 1M/64d, `deep`: 5M/128d) packaged as SQLite FTS5 + `int8` USearch cosine indexes (CC BY-NC-SA 4.0) for Navidrome/Jellyfin. Great packaging format, **zero audio encoding** (100% blind to unindexed cold-start tracks).
  - [`Eddeee/out-of-the-bubble-data`](https://huggingface.co/datasets/Eddeee/out-of-the-bubble-data): Preprocessed ListenBrainz/MusicBrainz artist neighbor & popularity graph dataset. Pure metadata/CF.
  - [`talkpl-ai/talkplay-db-v1`](https://huggingface.co/datasets/talkpl-ai/talkplay-db-v1): Conversational multimodal LLM music recommendation dataset.
  - [`matthewfranglen/lastfm-1k`](https://huggingface.co/datasets/matthewfranglen/lastfm-1k): Classic Last.fm scrobble dump.
- **ListenBrainz Native Engine:** [`metabrainz/troi-recommendation-playground`](https://github.com/metabrainz/troi-recommendation-playground) (powers Weekly Exploration, Weekly Jams, and LB Radio via modular Patches + implicit ALS collaborative filtering over global scrobbles) paired with [`metabrainz/listenbrainz-content-resolver`](https://github.com/metabrainz/listenbrainz-content-resolver) (resolves JSPF MBID playlists to local files/Subsonic). Since AcousticBrainz shut down in 2022, ListenBrainz's live recommendation stack is pure CF + tags, with no neural audio ear.

### 2.3 Notable Indie Web Discovery Engines & Post-2024 Fallout
- **Maroofy** ([maroofy.com](https://maroofy.com/), Show HN Feb 2023): Custom neural audio model trained on 120M+ iTunes 30s previews -> vector similarity search. Closed-weight, Apple Music centric, strictly stateless seed-to-track lookup (no personal taste or skip model), and currently returning HTTP 402 on its web host (highlighting the ongoing vector-DB hosting cost burden for free indie audio engines).
- **Cyanite** ([cyanite.ai](https://cyanite.ai/)): Commercial B2B audio AI API (proprietary mood/genre/BPM/key/similarity directly on raw audio). Thrived after Spotify's Nov 2024 API restrictions precisely because it does not rely on Spotify metadata.
- **Every Noise at Once**: Glenn McDonald's Echo Nest / Spotify micro-genre scatter map. **Frozen in time** after Spotify layoffs (late 2023) and API cutoff.
- **Gnoosic & Music-Map**: Classic pure crowdsourced co-occurrence ("users who like Band A like Band B"); zero audio analysis.
- **Chosic, Spotalike, Discover Quickly**: Historically built on Spotify Web API (`/v1/audio-features`, `/v1/recommendations`, `/v1/artists/{id}/related-artists`). Severely disrupted by Spotify's Nov 27, 2024 API deprecation + Extended Quota wall (registered business + high MAU gate, often cited at ~250k MAU). Indie developers surviving this shift pivoted either to audio-first APIs (Cyanite) or community Spotify-ID audio-feature replacements like **ReccoBeats** ([reccobeats.com](https://reccobeats.com/)) and **SoundNet**.

---

## 3. Streaming Client Recommender Extensions

### 3.1 Spotify / Spicetify Extensions
Despite Spotify's restrictions, Spicetify (`spicetify-cli`) spawned a creative cluster of drop-in recommender extensions in 2024-2026:
- **Soundalike Spicetify Extension** ([`yassinsolim/soundalike`](https://github.com/yassinsolim/soundalike)): Queries Soundalike's 1.1M-track audio-embedding backend directly from the Spotify desktop client.
- **Drift** ([`mayl0o/drift-for-spotify`](https://github.com/mayl0o/drift-for-spotify)): Directly replaces Spotify's repetitive ~50-track autoplay loop. Adds a wave toggle next to Shuffle, injects tracks **one at a time** into the native queue (preserving Back/Like/manual queue), pulls toward session likes and pushes away from session skips with recency weighting, enforces artist spacing, and filters suspected AI-slop tracks. Purely client-side session heuristics; no audio model.
- **Musical DNA** ([`D4vRAM369/musical-dna_spicetify`](https://github.com/D4vRAM369/musical-dna_spicetify)): 100% local IndexedDB taste profiler (7d / 30d / all-time + "anti-taste" skip profile) running a **multi-armed bandit** over Spotify recommendation seed sources with an explainable "solar system" UI and permanent track dismissal. No audio model.
- **Anonymized Radios** ([`BitesizedLion/AnonymizedRadios`](https://github.com/BitesizedLion/AnonymizedRadios)): Right-click "Create anonymized radio" powered by [Spoqify](https://spoqify.com/) (fetches a cookie-free anonymous radio to break Spotify's echo chamber).
- **Queue / Scrobble / DJ utilities**: Built-in `shuffle+.js` (Fisher-Yates) and `trashbin.js` (artist/track skip blacklist), [`rtZenith/SpicetifyFM`](https://github.com/rtZenith/SpicetifyFM) (dual Last.fm + ListenBrainz scrobbling), and [`smixs/dj-mix`](https://github.com/smixs/dj-mix) (Camelot harmonic/BPM ordering).

**What Broke After Spotify's November 27, 2024 API Crackdown (and How Survivors Adapt):**
- Public Web API endpoints (`/v1/recommendations`, `/v1/audio-features`, `/v1/audio-analysis`, `/v1/artists/{id}/related-artists`) now return **`403 Forbidden`** for all new and development-mode apps with no indie waitlist.
- Inside Spicetify, legacy `hm://` Cosmos routes are retired, and internal `Spicetify.GraphQL.Definitions` query hashes break frequently on desktop client updates.
- **Survival patterns:** Extensions that still work either (1) offload audio similarity / recommendations to an **independent external or local backend** (`Soundalike`, `Spoqify`, `ReccoBeats`), or (2) use client-side playback telemetry + native queue injection (`Drift`, `Musical DNA`) via `Spicetify.Platform` / `Spicetify.CosmosAsync` session-token calls wrapped in defensive fallbacks.

### 3.2 YouTube Music Desktop (`th-ch/youtube-music` -> `pear-devs/pear-desktop`)
- [`pear-devs/pear-desktop`](https://github.com/pear-devs/pear-desktop) (the continuation/rebrand of `th-ch/youtube-music`) has a rich plugin ecosystem (`Disable Autoplay`, `Skip Disliked Song`, `SponsorBlock`, `Downloader`, `Synced Lyrics`, local API server), **but zero custom recommender or audio-embedding radio plugins**. Radio and mixes remain 100% delegated to YouTube's server-side algorithm.

### 3.3 Browser Extensions
- Chrome/Firefox extensions are mostly cross-platform link redirectors or mini-players ([`SynQApp/Extension`](https://github.com/SynQApp/Extension), [`Some1sm/TuneTransporter`](https://github.com/Some1sm/TuneTransporter)) or thin LLM-to-Spotify-API wrappers ([`jordaz14/music-chrome-extension`](https://github.com/jordaz14/music-chrome-extension), degraded by Spotify API limits). **No active browser extension replaces Spotify Web or YouTube Music autoplay with an audio-first neural recommender.**

---

## 4. Failure-Mode Lessons: Where Existing OSS & Indie Attempts Stall

1. **The Compute & RAM Wall (`Familiar`, `AudioMuse-AI`, `Music Assistant`):** Running heavy encoders locally on a NAS/laptop stalls adoption. `Familiar` peaks at ~4GB RAM for CLAP and had to add `DISABLE_CLAP_EMBEDDINGS=true` plus a community fingerprint cache; `AudioMuse-AI` had to distill LAION-CLAP (80M -> 7M params / 23MB ONNX) to run on Raspberry Pi 5; `Music Assistant` warns large libraries take multiple nights to scan.
2. **The Local-Library Echo Chamber (`Plex`, `AudioMuse-AI`, `Harmonie`, `bliss-rs`, `LMS`, `Anagnorisis`, `Mycelium`):** Every self-hosted engine only shuffles tracks you already own. Great for rediscovering forgotten FLACs, useless for discovering *unheard* outside-scene releases.
3. **The Platform API & Hosting Cost Trap (`Every Noise`, `Chosic`, `Spotalike`, `Maroofy`, legacy Spicetify extensions):** Building a discovery stack on Spotify's public API proved fatal on Nov 27, 2024, while hosting a 120M-track cloud vector index for free (`Maroofy`, currently returning HTTP 402) carries heavy ongoing infrastructure costs. The durable survivors either monetize B2B audio APIs (`Cyanite`), run local/self-hosted indexes (`Soundalike`, `AudioMuse-AI`), or operate purely client-side (`Drift`, `Musical DNA`).
4. **The 30-Second Preview Blind Spot (`Soundalike`, `Maroofy`):** Relying exclusively on a single 30s preview misses intros/outros, drop switches, or late-track vocal entries (an issue `Soundalike` explicitly documents, and one `eigenrhythm`'s 3-chunk `early/peak/late` extraction on full local/yt-dlp/slskd audio directly mitigates).
5. **The Pure-Acoustic vs Pure-CF Split:** Pure-audio engines (`Plex`, `AudioMuse`, `Soundalike`, `Maroofy`) suffer from the MIR-to-RecSys gap (matching timbre/tempo while missing cultural scene/era conventions). Pure-CF engines (`ListenBrainz Troi`, `MelodyBrain`, `Gnoosic`) suffer from total cold-start blindness on Bandcamp/underground/new tracks and fragile MBID metadata matching.
6. **No Real Negative/Skip Dealbreaker Modeling:** Almost all audio engines are symmetric cosine similarity ("sounds like X"). None distinguish *why* a user skipped a track (e.g., great drums/synths ruined by harsh vocals), and naive single-head personal models overfit or collapse on unplayed items due to PU false-negative poisoning.

---

## 5. Honest Differentiation vs `eigenrhythm` & What to Steal

### What Is Genuinely Novel / Unbuilt in `eigenrhythm`
1. **4-Stem Energy-Gated `Signed MaxSim` Skip Veto:** No public project separates `vocals`/`drums`/`bass`/`other` via `HTDemucs`, masks silent stems via per-chunk RMS energy gates (preventing OOD vocal artifact vetoes on instrumentals), and pairs positive soft-OR taste prototypes with explicit skip-trained asymmetric aversion prototypes.
2. **Global CF-to-Audio Distillation (ListenBrainz `SigLIP` -> Open Audio Backbone):** `MelodyBrain` and `Troi` have ListenBrainz CF without audio; `AudioMuse`, `Mycelium`, and `Soundalike` have audio without CF distillation. Projecting ListenBrainz/MusicBrainz co-listening structure onto frozen `OMAR-RQ + MuQ-MuLan` bridges cultural taste *and* zero-shot cold-start audio in one representation.
3. **Publishing a Distilled Single-Pass CF-Aligned Audio Encoder on HuggingFace:** There is currently **zero** lightweight open-weight model on HuggingFace that maps raw audio directly into a ListenBrainz-grounded taste + acoustic space. Shipping this (inspired by `AudioMuse-AI-DCLAP`'s 23MB ONNX discipline) would fill a real gap for the entire self-hosted community.
4. **PU-Debiased, Repeat-Decoupled Personal Taste Modeling (`ACT-R` + `REACTA`/`PLE`):** Self-hosted tools either skip learned taste models entirely or train naive evaluators (`Anagnorisis`) vulnerable to Positive-Unlabeled poisoning on unplayed library tracks.
5. **True Local-First *External* Discovery + Multi-Source Audio Cascade:** Combining underground graph harvesting with `deezer -> itunes -> ytdlp -> slskd` resolution and serving directly to OpenSubsonic/Poweramp avoids both the local-only ceiling and the Spotify API trap.

### Concrete Engineering Ideas Worth Stealing From the OSS Landscape
- **From `NeptuneHub/AudioMuse-AI-DCLAP`:** Distill the final multi-teacher (`OMAR-RQ` + `MuQ-MuLan` + ListenBrainz CF) space into a compact **< 30MB ONNX student** for CPU/NAS/Raspberry Pi deployment once Phase 5 converges.
- **From `seethroughlab/familiar`:** An optional **fingerprint-keyed embedding cache** (AcoustID / content hash) would let future users skip hours of redundant local encoding on popular tracks.
- **From `wa-th/melodybrain-models`:** Distributing optional global CF / artist-neighbor priors as compact **`int8` USearch + SQLite FTS5 bundles** on HuggingFace is an ideal zero-API delivery format for offline `ACARec`-style artist priors.
- **From `mayl0o/drift-for-spotify`:** If `eigenrhythm` ever ships a lightweight Spicetify companion extension (pointing at `localhost:8765/api/feed`), **1-track-at-a-time native queue injection** preserves native Spotify Back/Like/skip telemetry without fighting Spotify's deprecated recommendation endpoints.
- **From `yassinsolim/soundalike`:** Defensive preview-fetcher rate-limiting (`Retry-After` / 429 backoff) and sub-segment matching UX ("match this 15s section") map cleanly onto `eigenrhythm`'s `early/peak/late` chunk architecture.
