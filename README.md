# music-discovery

a local-first, standalone personal music discovery engine. it learns your taste from what you
actually listen to (youtube music takeout history, last.fm scrobbles) and the audio itself, then
serves daily crates of unheard music over a small https api your phone player can pull from.

- **listening, not hoarding**: labels come from plays only. owning a file is not a like; playlists are
  never used. ACT-R memory activation (`sum (t - t_k)^-d` on an active-listening clock), < 30 min
  sessions and in-album hard negatives turn raw history into training signal.
- **frozen frontier audio encoders, cached once**: 3 structural 15 s sections per track (early, peak,
  late) embedded with **OMAR-RQ** (3 depth groups: timbre, rhythm/harmony, structure) and **MuQ-MuLan**
  (joint music-text space, so text-to-music vibe search works zero-shot). fp16, ~21 kB per track.
- **small taste head**: a ~3.6M parameter 5-member ensemble of multi-depth perceiver MIL models with
  12 learned taste prototypes, LogSumExp scoring, an artist gradient-reversal layer and ACT-R / session
  objectives. trains in minutes on a cpu. ensemble disagreement drives a thompson-sampling bandit.
- **local-first**: daily upkeep (new previews, retraining, rescoring, bandit) runs on your machine
  (rocm or cpu). a colab gpu is an optional one-time accelerator for the initial bulk embedding.

see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and [docs/EVAL.md](docs/EVAL.md) for
the chronological and unseen-artist benchmarks.

## install

```bash
uv sync --extra dev                   # core: ingest, training, api, tests (cpu torch)
uv sync --extra dev --extra encoders  # + OMAR-RQ / MuQ-MuLan for local embedding and vibe search
cp config.example.toml config.toml    # then edit paths / last.fm user
```

requires python 3.12-3.13 and `ffmpeg`/`ffprobe` on PATH. no libopus-enabled ffmpeg is needed (opus
is written through libsndfile). the encoder weights are CC BY-NC(-SA): personal / research use.

## pipeline

```bash
mdisc scan                    # index music_dir (mutagen tags, stream info, content hash)
mdisc takeout                 # import watch-history.html (youtube music + "- Topic" plays)
mdisc lastfm [--csv file]     # scrobbles via api (lastfm.api_key_file) or a csv export
mdisc match                   # match plays to files, ACT-R, sessions, hard negatives
mdisc harvest-history         # 30 s previews for played songs that are not on disk (training audio)
mdisc harvest                 # unheard candidates: deep cuts of your artists + outside-j-core scenes
mdisc chunks && mdisc chunks-candidates   # 3 x 15 s opus sections per track / preview
mdisc colab-embed             # optional: one-time bulk embedding on a colab G4 (always stops the vm)
mdisc embed-local             # or / afterwards: embed whatever is new, locally
mdisc eval                    # chronological + unseen-artist ablation -> docs/EVAL.md
mdisc train                   # production 5-member ensemble on all history, rescores everything
mdisc recommend               # data/demo_recommendations.json (top deep cuts / outside j-core)
mdisc quality --library       # spectral transcode check of every lossless file
mdisc serve                   # crate api on server.host:server.port
mdisc daily [--harvest]       # all of the local upkeep in one go
```

## api

`mdisc serve`, then for example:

```bash
curl localhost:8765/api/crates/daily                 # json crate (stable for the day)
curl localhost:8765/api/crates/deep-cuts.m3u8         # open this url in poweramp
curl "localhost:8765/api/search/vibe?q=dark+neurofunk+with+reese+bass"
curl localhost:8765/api/radio/t123                    # sonic radio from a local track
curl localhost:8765/api/sync/manifest                 # everything a phone needs to pull
curl -X POST localhost:8765/api/feedback -H 'content-type: application/json' \
     -d '{"id": "c45", "action": "star"}'             # star / skip / promote / delete ...
```

set `server.tls_cert` / `server.tls_key` for https and `server.token_file` to require a bearer token
(the m3u8 urls carry it as `?token=` so players can stream).

## privacy

all personal data (database, embeddings, previews, takeout) lives under `data/`, which is gitignored,
as is `config.toml`. secrets are only ever read from files named by `*_file` config keys.

## license

code: MIT. model weights used at runtime keep their own licenses (OMAR-RQ CC BY-NC-SA 4.0, MuQ-MuLan
CC BY-NC 4.0).
