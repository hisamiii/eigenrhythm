# architecture

music-discovery is a single python package (`src/music_discovery`) plus one sqlite file and a
directory of cached tensors. nothing depends on any other service of the author's machine; every
path, model id and knob lives in `config.toml` (layered over `config.example.toml`).

```mermaid
flowchart LR
  subgraph ingest
    L["library.py: mutagen scan of music_dir"] --> DB[("data/library.db")]
    T["takeout.py: watch-history.html"] --> DB
    F["lastfm.py: REST / CSV"] --> DB
    DB --> M["matching.py: fuzzy match, ACT-R, sessions, hard negatives"] --> DB
  end
  subgraph audio
    DB --> C["chunks.py: 3 x 15 s opus sections per track"]
    H["harvest/previews.py + history.py: deezer / itunes 30 s previews"] --> C
    C --> E["encoders.py: OMAR-RQ 3 depth groups + MuQ-MuLan"]
    E --> S[("data/embeddings/*.npz fp16")]
  end
  subgraph model
    S --> P["perceiver.py: multi-depth perceiver MIL, 5-member ensemble"]
    DB --> P
    P --> SC[("scores table")]
    P --> EV["eval.py -> docs/EVAL.md"]
  end
  subgraph serve
    SC --> API["server/app.py FastAPI"]
    S --> API
    API --> B["bandit.py: thompson sampling, feedback"] --> DB
    API --> Q["staging queue -> slskd_client.py -> quality.py"]
  end
```

## data model (sqlite)

| table | what |
|---|---|
| `tracks` | one row per audio file: tags, stream info, blake2b content hash, normalised artist / title |
| `ytm_plays` | every takeout watch event; `is_music` 1 = youtube music, 2 = "- Topic" upload on youtube |
| `lastfm_scrobbles` | scrobbles from the api or csv |
| `play_matches` | play -> local track (exact normalised title + verified artist, else fuzzy) |
| `history_plays` | play -> 30 s preview of a song that is not on disk (training audio for the rest of the history) |
| `track_stats` | play count, first / last play, ACT-R activation, hard-negative flag |
| `listening_sessions`, `session_pairs` | sessions split at > 30 min gaps, co-listen pairs weighted 1 / distance |
| `candidates` | harvested previews; `bucket` is `history`, `deep_cut` or `outside` |
| `chunks` | the 3 sections cut per item (start, kind, path, energy) |
| `scores` | ensemble mean z-score, epistemic std, best-matching section |
| `feedback`, `bandit_arms` | explicit feedback events and per-item posterior state |

## listening signal

- **no playlists, no "downloaded = liked".** labels are plays only. takeout `playlists/` is never read.
- **ACT-R base-level activation** `B = ln sum_k (t - t_k)^-d` (d = 0.5) per item, the memory model
  used by deezer for repeat-consumption ("beyond the past"). time runs on an *active listening clock*
  where every gap is capped at 12 h, so a multi-month dropout in an export does not wipe memory.
- **sessions** split at gaps > 30 minutes (last.fm dropouts simply become session boundaries).
- **in-album hard negatives**: tracks with <= 1 play sharing an album folder with a track played >= 5
  times. same artist, same mastering, same era, available, and still not played: the most informative
  negatives there are.
- **history previews**: most youtube music plays are of songs that were never downloaded. each such
  song gets a 30 s deezer preview so the taste model learns from all real listening. they are training
  data only and never recommended.

## audio representation (computed once)

- `chunks.py` decodes each track once (ffmpeg, `nice -n 10`, 16 processes) to 24 kHz mono and cuts
  three 15 s sections: **early** (~12% in), **peak** (the 15 s window maximising loudness + spectral-flux
  onset density, i.e. the drop / chorus) and **late** (~75% in). encoded as 32 kbps ogg/opus via
  libsndfile (no libopus-enabled ffmpeg required). ~180 kB per track.
- `encoders.py` (one self-contained file, shipped as-is to colab and used locally):
  - **OMAR-RQ** `mtg-upf/omar-rq-multifeature-25hz-fsq` (24-layer conformer, 24 kHz input): each layer
    is time-mean-pooled, then layers are averaged inside three depth groups (0-7 timbre / transients,
    8-15 rhythm / harmony, 16-23 structure / vibe) -> `(3, 1024)` per section.
  - **MuQ-MuLan** `OpenMuQ/MuQ-MuLan-large`: audio latent in the joint music-text space, mean of the
    0-10 s and 5-15 s windows -> `(512,)` per section. keeps zero-shot text-to-music search.
  - cached as fp16 `(N, 3, 3, 1024)` + `(N, 3, 512)`; ~21 kB per item. backbones are never fine-tuned,
    so the catalogue never needs re-embedding.
- colab is optional and one-time: `mdisc colab-embed` packs shards, runs on a G4 and always calls
  `colab stop --all` in a `finally:`, then verifies `colab sessions` / `colab usage` show nothing active.
  `mdisc embed-local` runs the same code on rocm or cpu for daily additions (~3.5 s per item on cpu).

## taste model

per ensemble member (~0.73M params; 5 members ~3.6M):

1. per-group LayerNorm + SUPERB-style softmax fusion over the 3 OMAR-RQ depth groups
2. concat MuLan, residual bottleneck projection to 256-d, learned section-position embedding
3. **K = 12 learned taste prototypes** cross-attend over the 3 section tokens with gated MIL attention;
   each prototype scores its pooled vector by scaled cosine; the item score is `tau * LogSumExp_k(s_k / tau)`.
   a union of prototypes covers multi-genre taste instead of one averaged centroid, and the attention
   weights expose which 15 s section matched (`best_section` in the api).
4. heads: ACT-R regression (z-scored activation of played items) and an artist classifier behind a
   **gradient reversal layer** (DANN-style lambda ramp to 0.5).

losses: ACT-R-weighted bradley-terry pairwise ranking (30% of pairs are in-album hard-negative pairs;
pairs only within the same audio source so preview vs file is never a shortcut) + 0.3 x symmetric
InfoNCE over < 30 min session co-listen pairs + 0.3 x ACT-R regression + 0.1 x artist CE through the GRL.

members are trained in parallel processes with different seeds; each member's scores are z-normalised
on the training population. ensemble mean = taste score, member std = epistemic uncertainty.

## serving

`server/app.py` (FastAPI, `mdisc serve`, https when `server.tls_cert` / `tls_key` are set, optional
bearer token from `server.token_file`):

| endpoint | purpose |
|---|---|
| `GET /api/crates` | crate list |
| `GET /api/crates/{daily,deep-cuts,outside-jcore,rediscover}` | crate as json (stable per day: thompson seed = date) |
| `GET /api/crates/{name}.m3u8` | the same crate as an m3u8 of streamable urls (poweramp can open it directly) |
| `GET /api/sync/manifest` | everything a phone needs to pull: ids, sizes, hashes, urls, playlist urls |
| `GET /api/files/{id}` | the audio (`t123` local file, `c45` preview or staged full download) |
| `GET /api/search/vibe?q=` | MuQ-MuLan text tower -> cosine over all section embeddings |
| `GET /api/radio/{id}` | sonic neighbours (frozen OMAR-RQ + MuLan) nudged by taste score |
| `POST /api/feedback` | star / like / skip / dislike / promote / delete / play -> bandit + staging |
| `GET /api/staging` | promoted items queued for acquisition |

zero-syncthing pull: the phone fetches `/api/sync/manifest` (or just the m3u8) over http(s); no shared
folders. feedback goes back through `/api/feedback`.

**bandit (BaRT-style)**: prior = ensemble mean and std; stars / promotes add +1 z, skips -0.5, deletes
-1, and uncertainty shrinks as `sigma / sqrt(1 + n)`; crates rank by a thompson sample. the next
`mdisc train` also folds the same feedback into the ACT-R labels so the head itself learns locally.

## acquisition and quality

- `harvest/slskd_client.py` talks to a local slskd daemon's REST api (`/api/v0`): search, poll,
  rank (lossless, title relevance, free slot, queue, speed), enqueue. url and api key file come from
  config; it never reads slskd's or soulseek's own credentials.
- `audio/quality.py` averages the power spectrum over the loudest frames, finds where content ends and
  the steepest 1 khz cliff; lossless files whose content stops below 19 kHz with a cliff are flagged
  `likely_transcode` with a guessed source (e.g. 16 kHz shelf -> ~128 kbps mp3).
- bandcamp has no public preview api; scraping its embeds is intentionally not done in phase 1.

## daily upkeep (100% local)

`mdisc daily [--harvest]`: rescan library -> last.fm sync (if configured) -> re-match + ACT-R ->
chunk new tracks / previews -> embed only new items locally -> retrain the 5-member head (minutes on
cpu) -> rescore -> refresh demo recommendations.
