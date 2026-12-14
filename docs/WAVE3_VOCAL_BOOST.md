# Wave 3 Additive Vocal & Modern Commercial-Domain Audio Boost Pack

**Date:** 2026-12-14  
**Branch:** `feat/w3-vocal-boost`  
**Script:** `scripts/prepare_wave3_vocal_boost.py`  
**Tests:** `tests/test_wave3_vocal_boost.py`  
**HF Cache:** `hisamiii/eigenrhythm-cache/wave3_vocal_boost/` (`18` files: `13` `.tar` shards + `5` manifest/report JSON/JSONL files; `wave3_pack/` untouched)  
**Hardware & Policy:** 100% local CPU (`nice -n 19`, `OMP_NUM_THREADS=16`), 0 Colab CUs, 0 Radeon 8060S GPU usage. Strictly read-only (`mode=ro`) on `data/library.db`, `data/bench_p6/corpus.sqlite`, and `data/bench_underground_1k/corpus.sqlite`.

---

## 1. Pack Summary & Codec Verification

Additive `24 kHz` stereo `OGG/OPUS` (`48k_vbr`, `libsndfile` `compression_level=0.93`) pack compatible with `ShardedTarDistillDataset`, designed to reduce Creative Commons instrumental/indie domain skew in `wave3_pack/` prior to `encoder_v2` teacher extraction.

| Metric | Verified Value |
|---|---|
| Total clean verified tracks | **`9,935`** (stopped cleanly at time budget, exceeding `>= 8,000` gate) |
| Unique normalized artists | **`3,593`** (capped at `<= 6` tracks/artist) |
| Audio shards | **`13`** (`wave3_vocal_boost_000.tar` .. `wave3_vocal_boost_012.tar`) |
| Total tar shard size | **`1.685 GB`** |
| Realized Opus bitrate | **`48.16 kbps`** (`24,000 Hz`, stereo, `OGG/OPUS`) |
| Zero-leakage overlap hits | **`0`** across all 5 exclusion datasets + `wave3_pack` |
| Post-pack DSP + spectral-delta dup drops | **`0 / 9,935`** (`100.0%` clean inside uploaded `.tar` shards) |

---

## 2. Source Breakdown & Audit

### 2.1 Included Sources (Exact Verified Track Counts)

| Source | Clean Tracks | Share | Notes |
|---|---:|---:|---|
| `deezer_preview` | **7,683** | 77.33% | Official public 30s studio MP3 previews via Deezer API (playlists, genre artists, 1-hop related graph; streamed immediately over keepalive pool so signed `hdnea` URLs never expire) |
| `itunes_preview` | **1,398** | 14.07% | Official public 30s studio AAC previews via iTunes Search API across 13 international storefronts (`us`, `gb`, `kr`, `jp`, `fr`, `br`, `mx`, `de`, `in`, `es`, `tr`, `ng`, `za`, `tw`, `hk`, `it`, `ae`) |
| `listenbrainz_deezer_preview` | **729** | 7.34% | ListenBrainz fresh-release artists (`api.listenbrainz.org/1/explore/fresh-releases/`) filtered strictly by NFKD artist + all `artist_mbids`, resolved to official Deezer 30s previews |
| `gtsinger` | **125** | 1.26% | Open non-gated multilingual singing-voice dataset (`GTSinger/GTSinger`, CC-BY-NC-SA-4.0), 9 languages, 6 singing techniques (`Breathy`, `Glissando`, `Mixed_Voice_and_Falsetto`, `Pharyngeal`, `Vibrato`, `Control`); `Paired_Speech_Group` excluded |
| **Total** | **9,935** | **100.00%** | **3,593 unique normalized artists** |

### 2.2 Audited & Skipped Sources (Fast / Non-Gated Stop Gate)

- **`VocalSet` (`VocalSet11.zip`, Zenodo `1442513`, 2.08 GB):** Direct open download throttled to `2.5 MiB/s` (~13 min for 20 singers, mostly short monophonic exercises); skipped in favor of faster 9-language `GTSinger` + modern commercial vocal previews.
- **`MTG-Jamendo` unused shards (`raw_30s_audio-20.tar`, 5.0 GiB):** Freesound CDN throttled to `2.5 MiB/s` (~32 min for a single shard); skipped cleanly (`--jamendo-shards` remains supported as opt-in).
- **`MusDB18` / `MusDB18-HQ` (Zenodo `1117372` / `3338373`):** 4.68 GB / 22.66 GB for only 150 tracks (low track/GB yield); skipped.
- **`OpenSinger` / `CCMixter`:** HuggingFace mirrors for `OpenSinger` only expose quantized unit/synth artifacts (original behind gated/cloud drive); Zenodo has no direct clean bulk `CCMixter` audio archive; skipped.

---

## 3. Vocal, Modern Genre & Multilingual Coverage

| Genre / Vocal Bucket | Clean Tracks | Share |
|---|---:|---:|
| `hyperpop` | 1,714 | 17.25% |
| `french_rap` | 1,382 | 13.91% |
| `listenbrainz_modern` | 1,189 | 11.97% |
| `jpop` | 870 | 8.76% |
| `hip_hop_rap` | 863 | 8.69% |
| `pop` | 771 | 7.76% |
| `german_rap` | 752 | 7.57% |
| `mandopop` | 726 | 7.31% |
| `kpop` | 654 | 6.58% |
| `cantopop` | 374 | 3.76% |
| `afrobeats` | 153 | 1.54% |
| `latin` | 118 | 1.19% |
| `rock_metal` | 101 | 1.02% |
| `brazilian` | 67 | 0.67% |
| `french_chanson` | 40 | 0.40% |
| `rnb_soul` | 23 | 0.23% |
| `alt_rock` | 13 | 0.13% |
| `gtsinger` 9 languages (`french` 15, `english` 15, `chinese` 15, `japanese` 15, `korean` 14, `german` 14, `russian` 13, `spanish` 12, `italian` 12) | 125 | 1.26% |
| **Total** | **9,935** | **100.00%** |

---

## 4. Zero-Leakage & Hygiene Verification Proof

### 4.1 Unified Read-Only Exclusion Blocklist (`wave3_vocal_boost_blocklist_summary_v1`)

Hardened per `#530` gate audit: normalizes every excluded and candidate artist via **NFKD diacritic stripping** + Latin ligature/stroke folding (`Sisqó` <-> `Sisqo`, `Beyoncé` <-> `Beyonce`, `ø` -> `o`, `ł` -> `l`, `ß` -> `ss`), kana-to-romaji folding, atomic collaboration splitting (`split_artists` preserving protected bands), title featured-artist extraction (`feat.`/`ft.`/`with`), plus **MusicBrainz `artist_mbid` / `recording_mbid`** and **`deezer_artist_id`** exclusion.

| Exclusion Source | Blocked Artists (NFKD + Split) | Blocked `(Artist, Title)` | Read-Only Source |
|---|---:|---:|---|
| `bench_p6` (1k eval + R6 + full corpus) | 39,076 | 155,546 | `data/bench_p6/corpus.sqlite` (`mode=ro`) + `wave3_blocklist.json` |
| `bench_underground_1k` (`ug1k` 1k eval + R6) | 19,767 | 28,979 | `data/bench_underground_1k/corpus.sqlite` (`mode=ro`) |
| `MagnaTagATune` | 305 | 6,874 | `data/academic_suite/mtt/clip_info_final.csv` |
| `Spotify MPD` sealed eval | 39,076 | 155,546 | Verified 100% aligned to `bench_p6` (`10,247` tracks, `3,956` artists; manifest SHA-256 `7c4dcd1a...`) |
| Personal `library.db` | 34,941 | 102,117 | `data/library.db` (`mode=ro`: `tracks`, `quodlibet_tracks`, `ytm_plays`, `lastfm_scrobbles`, `spotify_plays`, `listenbrainz_listens`, `candidates`, `lb_similar_*`) |
| **Strict Union** | **84,889** | **288,862** | + **`110,606` recording MBIDs**, **`32,695` artist MBIDs**, **`17,182` Deezer artist IDs** |

Blocklist SHA-256 checksums (`data/wave3_vocal_boost/wave3_vocal_boost_blocklist_summary.json`):
- `union_blocked_artists`: `56d8cebecb3c148ea61e9b0b0db26cc56583610bbc8f6ff76a03b19c5e9976c6`
- `union_blocked_artist_titles`: `4249c11859d5fb8e4a4a82a47c3fc50fb6e5e46ece9eae7a5f2d1d992c830e8f`
- `union_blocked_recording_mbids`: `e747eb06e6a446129fa17e1d867528ae7bbe7557a0d2865b7f1fd47993b5d3f9`
- `union_blocked_artist_mbids`: `20d4f5b8d61f2faece9f1279cbaaae01026a3a062599616b2c8bd416476b312e`
- `union_blocked_deezer_artist_ids`: `01218cc99321504bd02259f863160a17d9ea40c194c98d2370d7bb0cac3ab29a`

### 4.2 Post-Pack Deterministic Audit (`wave3_vocal_boost_verification_report.json`)

- **Manifest leakage scan (`9,935 / 9,935` tracks):** `0` overlap against `bench_p6`, `ug1k`, `MagnaTagATune`, `Spotify MPD` eval, `library.db`, and `wave3_blocklist` (including multi-MBID, Deezer artist ID, and NFKD/split tokens). Cross-pack overlap against `data/wave3_dataprep/wave3_audio_manifest.jsonl` (`106,000` CC tracks): `0` `track_id` overlaps, `0` `(norm_artist, norm_title)` overlaps.
  *(Note: post-pack verification caught and purged 1 edge-case track `it_1677106532` whose featured token `x wise` split on `x` into blocked token `wise`; shard `002` and manifest were repacked cleanly before re-verification and upload.)*
- **Full post-pack DSP & 2D spectral-delta fingerprint audit (`scripts/clean_wave3_data.py` `scan_audio_shards_dsp` across all `13` `.tar` shards, `161.3s` at `62.1 tracks/s`):**
  - `n_total = 9,935`, `n_kept = 9,935`, `n_dropped = 0`, `errors = 0`.
  - Inline DSP + dedup gate during build rejected `49` clipped tracks, `10` spectral-delta duplicates (`Hamming <= 4`), `10` `< 15s` clips, and `2` white-noise clips prior to tar packing.
- **HF Upload (`wave3_vocal_boost_upload_report.json`):** `18` files (`13` shards + `5` manifests/reports) uploaded to `hisamiii/eigenrhythm-cache/wave3_vocal_boost/` in `147.5s`; `wave3_pack_untouched_verified = true`.

---

## 5. `encoder_v2` Integration

```bash
# Re-verify locally (read-only, CPU-only)
OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/prepare_wave3_vocal_boost.py verify --workers 16

# Stream tar shards additively alongside wave3_pack in ShardedTarDistillDataset:
# shards = sorted(Path("wave3_pack/audio_shards").glob("*.tar")) + sorted(Path("wave3_vocal_boost/audio_shards").glob("*.tar"))
```

not exercised: downstream `encoder_v2` Colab GPU teacher extraction on the uploaded `wave3_vocal_boost` shards, cross-pack audio-waveform fingerprint dedup against remote `wave3_pack` `.tar` shards (deduped against local `wave3_audio_manifest.jsonl` metadata only because raw `wave3_pack` `.tar` shards are not stored locally), optional `--jamendo-shards` bulk ingest (skipped due to 2.5 MiB/s freesound CDN throttling), and live MusicBrainz API lookup for Deezer/iTunes tracks lacking MBIDs.
