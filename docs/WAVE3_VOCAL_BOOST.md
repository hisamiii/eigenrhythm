# Wave 3 Additive Vocal & Modern Commercial-Domain Audio Boost Pack

**Date:** 2026-12-14  
**Branch:** `feat/w3-vocal-boost`  
**Script:** `scripts/prepare_wave3_vocal_boost.py`  
**Tests:** `tests/test_wave3_vocal_boost.py`  
**HF Cache:** `hisamiii/eigenrhythm-cache/wave3_vocal_boost/` (`15` files: `10` `.tar` shards + `5` manifest/report JSON/JSONL files; `wave3_pack/` untouched)  
**Hardware & Policy:** 100% local CPU (`nice -n 19`, `OMP_NUM_THREADS=16`), 0 Colab CUs, 0 Radeon 8060S GPU usage. Strictly read-only (`mode=ro`) on `data/library.db`, `data/bench_p6/corpus.sqlite`, and `data/bench_underground_1k/corpus.sqlite`.

---

## 1. Pack Summary & Codec Verification

Additive `24 kHz` stereo `OGG/OPUS` (`48k_vbr`, `libsndfile` `compression_level=0.93`) pack compatible with `ShardedTarDistillDataset`, designed to reduce Creative Commons instrumental/indie domain skew in `wave3_pack/` prior to `encoder_v2` teacher extraction.

| Metric | Verified Value |
|---|---|
| Total clean verified tracks | **`9,462`** (post-gate prune & repack, exceeding `>= 8,000` gate) |
| Unique normalized artists | **`3,506`** |
| Commercial artist cap | **`<= 6` tracks/artist** (`max_commercial_tracks_per_artist = 6` enforced in `verify`; `gtsinger` open singing clips are 12-15/singer across 9 languages) |
| Audio shards | **`10`** (`wave3_vocal_boost_000.tar` .. `wave3_vocal_boost_009.tar`) |
| Total tar shard size | **`1.605 GB`** |
| Realized Opus bitrate | **`48.16 kbps`** (`24,000 Hz`, stereo, `OGG/OPUS`) |
| Zero-leakage overlap hits | **`0`** across all 5 exclusion datasets + `wave3_pack` (NFKD + ligature + collapsed + credit-split + MBID + CJK aliases) |
| Post-pack DSP + spectral-delta dup drops | **`0 / 9,462`** (`100.0%` clean inside uploaded `.tar` shards) |

---

## 2. Source Breakdown & Audit

### 2.1 Included Sources (Exact Verified Track Counts)

| Source | Clean Tracks | Share | Notes |
|---|---:|---:|---|
| `deezer_preview` | **7,374** | 77.93% | Official public 30s studio MP3 previews via Deezer API (playlists, genre artists, 1-hop related graph; streamed immediately over keepalive pool so signed `hdnea` URLs never expire) |
| `itunes_preview` | **1,311** | 13.86% | Official public 30s studio AAC previews via iTunes Search API across `12` international storefronts present in manifest (`us`: 329, `gb`: 252, `tw`: 141, `jp`: 132, `za`: 114, `mx`: 83, `fr`: 69, `br`: 65, `ng`: 37, `es`: 35, `de`: 29, `hk`: 25) |
| `listenbrainz_deezer_preview` | **652** | 6.89% | ListenBrainz fresh-release artists (`api.listenbrainz.org/1/explore/fresh-releases/`) filtered strictly by NFKD/collapsed artist + all `artist_mbids`, resolved to official Deezer 30s previews |
| `gtsinger` | **125** | 1.32% | Open non-gated multilingual singing-voice dataset (`GTSinger/GTSinger`, CC-BY-NC-SA-4.0), 9 languages (12-15 technique clips per singer), 6 singing techniques (`Breathy`, `Glissando`, `Mixed_Voice_and_Falsetto`, `Pharyngeal`, `Vibrato`, `Control`); `Paired_Speech_Group` excluded |
| **Total** | **9,462** | **100.00%** | **3,506 unique normalized artists** |

### 2.2 Audited & Skipped Sources (Fast / Non-Gated Stop Gate)

- **`VocalSet` (`VocalSet11.zip`, Zenodo `1442513`, 2.08 GB):** Direct open download throttled to `2.5 MiB/s` (~13 min for 20 singers, mostly short monophonic exercises); skipped in favor of faster 9-language `GTSinger` + modern commercial vocal previews.
- **`MTG-Jamendo` unused shards (`raw_30s_audio-20.tar`, 5.0 GiB):** Freesound CDN throttled to `2.5 MiB/s` (~32 min for a single shard); skipped cleanly (`--jamendo-shards` remains supported as opt-in).
- **`MusDB18` / `MusDB18-HQ` (Zenodo `1117372` / `3338373`):** 4.68 GB / 22.66 GB for only 150 tracks (low track/GB yield); skipped.
- **`OpenSinger` / `CCMixter`:** HuggingFace mirrors for `OpenSinger` only expose quantized unit/synth artifacts (original behind gated/cloud drive); Zenodo has no direct clean bulk `CCMixter` audio archive; skipped.

---

## 3. Vocal, Modern Genre & Multilingual Coverage

| Genre / Vocal Bucket | Clean Tracks | Share |
|---|---:|---:|
| `hyperpop` | 1,599 | 16.90% |
| `french_rap` | 1,374 | 14.52% |
| `listenbrainz_modern` | 1,106 | 11.69% |
| `hip_hop_rap` | 848 | 8.96% |
| `pop` | 763 | 8.06% |
| `jpop` | 751 | 7.94% |
| `german_rap` | 748 | 7.91% |
| `mandopop` | 669 | 7.07% |
| `kpop` | 631 | 6.67% |
| `cantopop` | 344 | 3.64% |
| `afrobeats` | 151 | 1.60% |
| `latin` | 118 | 1.25% |
| `rock_metal` | 95 | 1.00% |
| `brazilian` | 65 | 0.69% |
| `french_chanson` | 40 | 0.42% |
| `rnb_soul` | 22 | 0.23% |
| `alt_rock` | 13 | 0.14% |
| `gtsinger` 9 languages (`french` 15, `english` 15, `chinese` 15, `japanese` 15, `korean` 14, `german` 14, `russian` 13, `spanish` 12, `italian` 12) | 125 | 1.32% |
| **Total** | **9,462** | **100.00%** |

---

## 4. Zero-Leakage & Hygiene Verification Proof

### 4.1 Unified Read-Only Exclusion Blocklist (`wave3_vocal_boost_blocklist_summary_v2`)

Hardened per `#530` and `#577` (`28c6e01a`) gate audits:
- **NFKD diacritic + ligature folding** (`Sisqó` <-> `Sisqo`, `Beyoncé` <-> `Beyonce`, `œ` -> `oe`, `æ` -> `ae`, `ß` -> `ss`, `ø` -> `o`, `ł` -> `l`) while preserving Japanese kana dakuten/handakuten (`ダ`/`ガ`).
- **Space/punctuation-collapsed artist matching** (`>= 4` ASCII chars or non-ASCII): blocks `JUSTB`/`just b`, `Mag.Lo`/`maglo`, `KAS:ST`/`kasst`, `Fat Nick`/`fatnick`, `A Pink`/`apink`, `HELLO VENUS`/`hellovenus`, `Wretch32`/`wretch 32`, `Mad Child`/`madchild`, and `国分友里恵`/`国分 友里恵`.
- **`and the` / `& the` / `x` / `×` credit splitting**: extracts lead artist before backing bands (`D'Angelo and The Vanguard` -> `d angelo`) and collaboration tokens (`kasst x ajfrmthe8` -> `kasst`) while keeping protected atomic bands intact.
- **Official MusicBrainz + ListenBrainz CJK alias & cross-profile ID resolution**: resolved all `483` CJK eval `artist_mbid`s via batch MusicBrainz `arid:(...)` + ListenBrainz `/1/metadata/artist/`, ingesting `2,813` official aliases (including sort-name flips like `Kokubu, Yurie` -> `yurie kokubu` for `国分友里恵`, plus `矢井田瞳` -> `Hitomi Yaida`, `落日飛車` -> `Sunset Rollercoaster`, etc.) plus linked Deezer and iTunes artist IDs; optional `pykakasi` + kana-romaji folding supported inline.

| Exclusion Source | Blocked Artists (NFKD + Split + CJK Aliases) | Blocked `(Artist, Title)` | Read-Only Source |
|---|---:|---:|---|
| `bench_p6` (1k eval + R6 + full corpus) | 41,047 | 156,381 | `data/bench_p6/corpus.sqlite` (`mode=ro`) + `wave3_blocklist.json` |
| `bench_underground_1k` (`ug1k` 1k eval + R6) | 21,503 | 29,142 | `data/bench_underground_1k/corpus.sqlite` (`mode=ro`) |
| `MagnaTagATune` | 307 | 6,972 | `data/academic_suite/mtt/clip_info_final.csv` |
| `Spotify MPD` sealed eval | 41,047 | 156,381 | Verified 100% aligned to `bench_p6` (`10,247` tracks, `3,956` artists; manifest SHA-256 `7c4dcd1a...`) |
| Personal `library.db` | 34,815 | 100,740 | `data/library.db` (`mode=ro`: `tracks`, `quodlibet_tracks`, `ytm_plays`, `lastfm_scrobbles`, `spotify_plays`, `listenbrainz_listens`, `candidates`, `lb_similar_*`) |
| **Strict Union** | **87,964** (`83,281` collapsed) | **288,568** | + **`110,606` recording MBIDs**, **`32,695` artist MBIDs**, **`17,200` Deezer IDs**, **`15` iTunes IDs** |

Blocklist SHA-256 checksums (`data/wave3_vocal_boost/wave3_vocal_boost_blocklist_summary.json`):
- `union_blocked_artists`: `e8839f2286d131e91472b7872752f2ce35d2e10687898249107defed38ff79ac`
- `union_blocked_artists_collapsed`: `ae6e5441cc262833e4a6c79af2f9459af4f9146e9ca0e5a94b6e9a9f9a04aabc`
- `union_blocked_artist_titles`: `1b13248eb1db91f534788906d39b52634342ff5b54ad539cd12310286b328531`
- `union_blocked_recording_mbids`: `e747eb06e6a446129fa17e1d867528ae7bbe7557a0d2865b7f1fd47993b5d3f9`
- `union_blocked_artist_mbids`: `20d4f5b8d61f2faece9f1279cbaaae01026a3a062599616b2c8bd416476b312e`
- `union_blocked_deezer_artist_ids`: `ee9f06473a84ffdf2417efc557c8fa3ff44912063337f14dc53deda2fb8a6588`
- `union_blocked_itunes_artist_ids`: `7552cb4813031c8aa8f5ad79a4e633e3123f0e270c97025ff8e638bfca29ca43`

### 4.2 Prune-Repack & Post-Pack Deterministic Audit (`wave3_vocal_boost_verification_report.json`)

- **Local zero-redownload prune & repack (`prune-repack`, `12.0s`):** pruned `473` tracks from `9,935 -> 9,462` (`238` `commercial_artist_cap_gt_6`, `173` `blocked_artist` incl. CJK MusicBrainz aliases & credit-split hits, `60` `blocked_artist_collapsed`, `2` `wave3_pack_artist_title_nfkd` for `infecticide|bagarre generale` and `infecticide|le monopole du coeur`), repacking cleanly into `10` compact `.tar` shards (`000..009`).
- **Manifest leakage & cap scan (`9,462 / 9,462` tracks):** `0` overlap against `bench_p6`, `ug1k`, `MagnaTagATune`, `Spotify MPD` eval, `library.db`, and `wave3_blocklist` (exact, NFKD, space-collapsed, `and the`/credit-split, MBID, CJK alias, Deezer/iTunes ID); `0` `wave3_pack` `track_id` or NFKD/ligature `(artist, title)` overlap; `max_commercial_tracks_per_artist = 6 <= 6`.
- **Full post-pack DSP & 2D spectral-delta fingerprint audit (`scripts/clean_wave3_data.py` `scan_audio_shards_dsp` across all `10` `.tar` shards, `217.5s` at `45.2 tracks/s`):**
  - `n_total = 9,462`, `n_kept = 9,462`, `n_dropped = 0`, `errors = 0`.
- **HF Resync (`wave3_vocal_boost_upload_report.json`):** `15` files (`10` repacked shards + `5` manifests/reports) synced to `hisamiii/eigenrhythm-cache/wave3_vocal_boost/` in `72.9s`; `3` obsolete shards (`010..012`) removed strictly under `wave3_vocal_boost/audio_shards/`; `wave3_pack_untouched_verified = true`.

---

## 5. `encoder_v2` Integration

```bash
# Re-verify locally (read-only, CPU-only)
OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/prepare_wave3_vocal_boost.py verify --workers 16 --max-commercial-per-artist 6

# Stream tar shards additively alongside wave3_pack in ShardedTarDistillDataset:
# shards = sorted(Path("wave3_pack/audio_shards").glob("*.tar")) + sorted(Path("wave3_vocal_boost/audio_shards").glob("*.tar"))
```

not exercised: downstream `encoder_v2` Colab GPU teacher extraction on the uploaded `wave3_vocal_boost` shards, cross-pack audio-waveform fingerprint dedup against remote `wave3_pack` `.tar` shards (deduped against local `wave3_audio_manifest.jsonl` NFKD+ligature metadata only because raw `wave3_pack` `.tar` shards are not stored locally), `pykakasi` runtime path (not installed in `.venv`; CJK alias coverage is provided via cached MusicBrainz + ListenBrainz official alias lookup for all 483 CJK eval MBIDs plus built-in `_kana_romaji`), and optional `--jamendo-shards` bulk ingest (skipped due to 2.5 MiB/s freesound CDN throttling).
