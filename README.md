# eigenrhythm

a local-first, standalone personal music discovery engine. point it at your music folder and/or
listening history (Spotify, Last.fm, ListenBrainz, YouTube Music Takeout, Quod Libet), and it
learns your taste directly from audio, finds unheard deep cuts and outside-scene tracks across
multiple audio sources, and serves them to Poweramp or any OpenSubsonic player.

- **listening, not hoarding**: labels come from plays and skips (never playlist hoarding). ACT-R
  memory activation (`sum (t - t_k)^-d` on an active-listening clock), repeat intensity, < 30 min
  sessions, and real skip negatives drive the taste model.
- **multi-depth frozen audio encoders, cached once**: 3 structural 15 s sections per track
  (`early`, `peak`, `late`) embedded with **OMAR-RQ** (timbre, rhythm/harmony, structure) and
  **MuQ-MuLan** (joint text-audio space for offline vibe search).
- **multi-source audio resolver cascade**: `deezer -> itunes -> ytdlp -> slskd` (configurable).
  handles non-streaming Bandcamp, SoundCloud, YouTube, and Soulseek-only releases by slicing 3
  structural 15 s chunks directly without keeping bloated temp files.
- **device = "auto"**: automatically uses NVIDIA CUDA, AMD ROCm HIP, Apple Silicon MPS, or CPU.
- **zero-Syncthing player integration**: built-in OpenSubsonic server (`/rest/*`) for Feishin,
  Symfonium, Supersonic, Finamp, Strawberry, plus plain HTTPS pull-sync (`/api/sync/manifest` +
  `scripts/sync_picks.sh` / `eigenrhythm sync-client`) for Poweramp on Android.

see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and [docs/EVAL.md](docs/EVAL.md) for
the chronological and unseen-artist benchmarks.

## install

requires Python 3.12-3.13 and `ffmpeg`/`ffprobe` on PATH (plus `yt-dlp` for Bandcamp/SoundCloud/YouTube
resolution).

```bash
uv sync --extra dev                   # core: ingest, training, api, tests (CPU PyTorch)
uv sync --extra dev --extra encoders  # + OMAR-RQ / MuQ-MuLan for local embedding & vibe search
```

### optional GPU acceleration (`device = "auto"`)

`[model] device = "auto"` picks CUDA / ROCm -> Apple MPS -> CPU automatically:

- **NVIDIA CUDA**: `uv pip install --index-url https://download.pytorch.org/whl/cu124 torch torchaudio torchvision`
- **AMD ROCm** (including Strix Halo `gfx1151`): `uv pip install --index-url https://download.pytorch.org/whl/rocm6.3 torch torchaudio torchvision`
- **Apple Silicon (MPS)**: standard macOS arm64 PyTorch enables MPS automatically.

## quickstart 1: local library + Poweramp / OpenSubsonic + `slskd`

```bash
eigenrhythm init                      # auto-detects ~/Music, GPU/CPU, exports, and slskd
eigenrhythm scan                      # index local library (tags, stream info, content hash)
eigenrhythm lastfm                    # or: eigenrhythm quodlibet / takeout / spotify / listenbrainz
eigenrhythm match                     # match plays, ACT-R memory, sessions, hard negatives
eigenrhythm harvest                   # genre-agnostic underground graph discovery
eigenrhythm chunks && eigenrhythm chunks-candidates
eigenrhythm embed-local               # embed locally (CUDA/ROCm/MPS/CPU)
eigenrhythm train                     # train 5-member taste ensemble and score everything
eigenrhythm picks                     # write ranked feeds to data/demo_recommendations.json
eigenrhythm fetch --limit 10          # auto-download lossless picks via slskd + FFT transcode check
eigenrhythm serve                     # start API + OpenSubsonic server on 127.0.0.1:8765
```

- **OpenSubsonic players** (Feishin, Symfonium, Supersonic, Finamp, Strawberry): point at
  `http://<host>:8765` (with your `server.token_file` password if set). Plays and completions
  scrobble straight back into the bandit.
- **Poweramp / Android (zero Syncthing, zero Tailscale)**:
  ```bash
  ./scripts/sync_picks.sh https://your-host ~/storage/music/Eigenrhythm ~/.config/eigenrhythm/token
  # or cross-platform Python client:
  eigenrhythm sync-client --url https://your-host --dest ~/Music/Eigenrhythm --token-file ~/.config/eigenrhythm/token
  ```

## quickstart 2: lightweight streaming friend (Spotify / Last.fm / ListenBrainz, no `slskd`)

```bash
eigenrhythm init --non-interactive --no-slskd --lastfm-user YOUR_USER
eigenrhythm spotify ~/Downloads/Spotify_Extended_History/   # Streaming_History_Audio_*.json
eigenrhythm listenbrainz --user YOUR_LB_USER                # public API, no key needed
eigenrhythm harvest --list my_rym_chart.csv                 # RYM / Discogs / generic CSV list
eigenrhythm match && eigenrhythm harvest-history
eigenrhythm chunks-candidates && eigenrhythm embed-local
eigenrhythm train && eigenrhythm serve
```

## targeted discovery (`find`) & API

```bash
eigenrhythm find --artist "RoughSketch" --limit 10
eigenrhythm find --label "Diverse System" --limit 10
eigenrhythm find --genre "makina" --limit 10
eigenrhythm find --vibe "fast euphoric supersaw hardcore" --limit 15
```

HTTP API (`eigenrhythm serve`):

```bash
curl localhost:8765/api/health
curl localhost:8765/api/feed
curl localhost:8765/api/feed/daily
curl localhost:8765/api/feed/deep-cuts.m3u8
curl "localhost:8765/api/find?vibe=fast+euphoric+supersaw+hardcore&limit=10"
curl localhost:8765/api/sync/manifest
curl "localhost:8765/rest/ping?f=json"
curl "localhost:8765/rest/getPlaylists?f=json"
curl -X POST localhost:8765/api/events -H 'content-type: application/json' \
     -d '{"id": "c45", "event": "completed", "listened_seconds": 180, "duration_seconds": 210}'
```

legacy `/api/crates*`, `/api/files/{id}`, and `mdisc` CLI aliases remain supported for backwards
compatibility.

## privacy & license

all personal data (`data/`, `config.toml`) is gitignored. secrets are only ever read from files
named by `*_file` config keys. code is MIT; runtime encoder weights keep their own licenses
(OMAR-RQ CC BY-NC-SA 4.0, MuQ-MuLan CC BY-NC 4.0).
