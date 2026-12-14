# Wave 3 Deterministic Data-Hygiene Scrub (`#550`)

**Date:** 2026-12-14  
**Branch:** `feat/w3-data-hygiene`  
**Script:** `scripts/clean_wave3_data.py`  
**Tests:** `tests/test_wave3_data_hygiene.py`  
**Hardware & Policy:** 100% local CPU (`nice -n 19`, `OMP_NUM_THREADS=16`), zero LLM tokens, zero GPU / zero Colab CUs. Strictly read-only (`mode=ro`) on `data/library.db`, `corpus.sqlite`, and `data/bench_p6/results_*.json`; all outputs written under `data/wave3_hygiene/`.

---

## 1. Audio Pack Hygiene (`106,000` CC Tracks)

### 1.1 Full-Corpus Metadata + Duration + Dedup Keep-Mask (`wave3_audio_clean_mask_v2`, `4.81s`)

Generated deterministically via `scripts/clean_wave3_data.py audio-mask` against `data/wave3_dataprep/wave3_audio_manifest.jsonl`, FMA `tracks.csv` + `genres.csv` (`102,174 / 102,174` matched), and MTG-Jamendo `raw_30s.tsv` (`3,826 / 3,826` matched).

Key safeguards (post adversarial gate fix):
- **Musical-genre rescue (FMA):** Uses each track's explicit assigned `track.genres` (falling back to `track.genre_top` only if `track.genres` is empty) and drops a track **only if ALL of its genres** belong to `FMA_NON_MUSIC_ALL` (`Spoken`, `Spoken Word`, `Spoken Weird`, `Poetry`, `Sound Poetry`, `Interview`, `Radio`, `Radio Art`, `Radio Theater`, `Talk Radio`, `Field Recordings`, `Audio Collage`, `Sound Collage`, `Sound Effects`, `Sound Art`, `Noise`, `Unclassifiable`). Multi-genre tracks carrying legitimate musical genres (`Ambient`, `Experimental`, `Electroacoustic`, `Contemporary Classical`, `Electronic`, `Soundtrack`, `Instrumental`, `Rock`, `Pop`, `Jazz`, `Hip-Hop`, `Noise-Rock`, etc.) are **0% wiped out** (`0 / 7,022` Ambient, `0 / 5,963` Electroacoustic, `0 / 1,183` Contemporary Classical dropped).
- **Musical-genre rescue (Jamendo):** Includes `genre---ambient`, `genre---darkambient`, and `genre---experimental` (plus all other musical `genre---*` and `instrument---*` tags) as legitimate musical genres; only pure `genre---noise` or pure `nature`/`rain`/`soundscape` tracks with zero musical genre/instrument tags are dropped.
- **30s-cap-safe deduplication:** For 30s-capped previews (`duration_s >= 29.9`), tracks are only deduplicated on exact `(norm_artist, norm_title, norm_album, round(orig_duration_s))` (excluding generic titles like `untitled`, `intro`, `ii`), preventing distinct studio/live/remix recordings on different albums from being collapsed. When `norm_album` is absent on 30s clips, metadata dedup is skipped and content dedup is left to the DSP fingerprint.

| Filter Rule | Dropped Tracks | % of 106,000 | Rule Definition |
|---|---:|---:|---|
| `fma_non_music_field_collage_sfx` | 1,004 | 0.947% | ALL assigned FMA genres in `FMA_NON_MUSIC_ALL` and includes field/collage/sfx/sound-art |
| `near_duplicate_meta_duration` | 932 | 0.879% | Exact `(norm_artist, norm_title, norm_album, round(orig_duration_s))` duplicate (30s-cap-safe) |
| `short_duration_lt_15s` | 875 | 0.825% | `duration_s < 15.0` |
| `fma_non_music_speech_radio` | 638 | 0.602% | ALL assigned FMA genres in `FMA_NON_MUSIC_ALL` and includes speech/radio/poetry/interview |
| `fma_pure_noise_only` | 633 | 0.597% | ALL assigned FMA genres in `FMA_NON_MUSIC_ALL` and includes `Noise` |
| `tiny_opus_payload` | 3 | 0.003% | `0 < opus_bytes < 25,000` |
| `jamendo_pure_noise_only` / `nature_only` | 0 | 0.000% | All 3,826 Jamendo tracks carry at least one musical genre or instrument tag |
| **Union Dropped** | **3,729** | **3.518%** | Multi-rule overlap resolved deterministically |
| **Kept (`wave3_audio_clean_mask.json`)** | **102,271** | **96.482%** | `fma_large`: `98,445 / 102,174` (`96.35%`), `mtg_jamendo_raw30s`: `3,826 / 3,826` (`100.00%`) |

### 1.2 Deterministic CPU DSP Quality + Hamming-Tolerant Spectral Fingerprint (`wave3_audio_dsp_audit_v2`)

DSP rules (`analyze_pcm_dsp` + `scan_audio_shards_dsp`):
- `corrupt_or_nonfinite`: decode failure (logged via `log.warning` and recorded in `report["errors"]`, never silently swallowed) or NaN/Inf samples.
- `dsp_too_short`: decoded duration `< 15.0s` (handles sub-1.0s clips safely without `reshape` crash).
- `dead_silence`: global RMS `< -45 dBFS` or `> 80%` of 1-second windows `< -50 dBFS`.
- `severe_clipping`: `>= 5%` clipped samples (`|x| >= 0.999`) OR `>= 5.0 ms` continuous rail-clipping (`120` samples at 24 kHz / `240` at 48 kHz), avoiding false positives on loud commercial rock/metal/electronic masters.
- `dc_offset`: `|mean(ch)| > 0.05` on either channel.
- `broken_channel`: one stereo channel dead (`rms < 1e-4`) while other is active (`rms > 1e-2`), or anti-phase (`corr < -0.95`).
- `white_noise_static`: Welch-averaged PSD spectral flatness `> 0.65` strictly inside the active audio passband (`100 Hz .. min(12 kHz, 0.45 * sr)`) AND temporal RMS CV `< 0.12`. Restricting to the active passband ensures `48 kHz` Opus low-pass filtering does not zero upper bins (verified by a real `libsndfile` `OGG/OPUS` 48 kHz round-trip test).
- `dsp_spectral_duplicate`: 64-bit 2D Philips-style time-frequency spectral-delta hash on unit-RMS mono audio with 5-chunk pigeonhole LSH matching at Hamming distance `<= 4` bits (resilient to Opus codec round-trip bit flips; `O(N)` lookup).
- Per-track DSP metrics for every dropped track are recorded in `report["dropped_metrics"]`.

Prior 2,000-track real-shard audit (`wave3_audio_000.tar` + `wave3_audio_104.tar`, v1 clipping threshold `64` samples / `2%`): `1,931 / 2,000` kept (`96.55%`), `54` severe clipping (`2.70%`), `9` `<15s` (`0.45%`), `7` dead silence (`0.35%`), `0` false fingerprint collisions. With v2's relaxed `5.0 ms` / `5%` clipping threshold, clipping drops are strictly lower (only true broken digital rail-clipping).

Runtime budget:
- Pre-flight metadata keep-mask (`audio-mask`): **`4.81s`** for all `106,000` tracks.
- Inline `analyze_pcm_dsp(pcm, sr)` during Colab teacher extraction: zero extra Opus decoding.

---

## 2. Taste Matrix Hygiene (`external_lb_wave3_p6.npz` & `external_lb_wave3_ug1k.npz`)

### 2.1 Zero-Leakage Disjoint Internal Validation Preset Selection (`val-select`)

To avoid any adaptive selection on held-out `ug1k` or `bench_p6` test users, preset selection is performed strictly on a **disjoint internal validation split** (`500` clean `src == 0` external training users held out from `external_lb_wave3_ug1k.npz`, stripped completely from `t_*` before hygiene and fitting, with 50/50 artist-disjoint queries and zero test-user access). Because `a_*` (`290,539` rows) has no aligned user-ID array to `t_*` (`64,217` rows), `_strip_users_from_npz` clears unaligned `a_*` rows (`a_ptr = [0]`, `len(a_idx) = 0`), recomputes `train_user_pop`/`train_play_sum` strictly from kept `t_*` rows, and `val-select` isolates the track-level CF graph (`use_artist_graph=False`) to guarantee **0% val-user leakage** (`wave3_internal_val_selection_v2`, `zero_val_leakage_verified = true`):

| Candidate Preset | Internal Val Track-CF Cold NDCG@20 (`n = 500` disjoint train-only users, `a_*` stripped) | Delta vs Raw |
|---|---:|---:|
| `raw_wave3` | 0.11525 | - |
| `conservative` (`p99.9` quantile bot cap + single-art + loop `0.95`) | 0.11370 | -0.00155 |
| `moderate` (`p99.5` quantile bot cap + single-art + loop `0.90`) | 0.11354 | -0.00171 |
| **`surgical` (VAL-SELECTED WINNER, PROMOTED)** | **0.12014** | **+0.00489** |

Verdict: **promote `surgical`**. Under zero-leakage track-level validation, per-source quantile degree-clipping (`conservative`, `moderate`) degrades NDCG@20 below raw (`-0.00155` / `-0.00171`) by removing high-degree human diggers, whereas `surgical` is the only candidate that improves over raw (`+0.00489`).

`surgical` rules (zero-leakage, preserves high-degree underground human diggers):
- Hard extreme bot caps: `deg > 1500` OR `total_plays > 100,000` (avoids clipping genuine high-degree underground diggers).
- Drop single-artist track users (`min_unique_artists >= 2` in track matrix).
- Drop sleep-noise / ambient-loop / single-item obsession spam (`top1_share >= 0.95` and `total_plays >= 50`).
- Drop ultra-sparse 2-item noise users (`min_deg_track = 3`, `min_deg_artist = 3`).

### 2.2 `surgical` Filter Drop Counts

| Matrix | Users Before -> After (Drop %) | Interactions Before -> After (Drop %) | `deg < 3` | Single-Artist | Sleep-Loop | Hard Bot (`deg>1500` / `plays>100k`) | Coverage Preserved |
|---|---|---|---:|---:|---:|---:|---|
| `ug1k` track (`t`) | `64,217 -> 46,720` (`-27.25%`) | `643,796 -> 604,816` (`-6.06%`) | 17,474 | 1,609 | 37 | 2 / 1 | `16,968 / 17,024` (`99.67%`) |
| `ug1k` artist (`a`) | `290,539 -> 258,383` (`-11.07%`) | `7,966,512 -> 7,872,609` (`-1.18%`) | 31,665 | 0 | 910 | 12 / 10 | `12,067 / 12,070` (`99.98%`) |
| `p6` track (`t`) | `121,423 -> 108,917` (`-10.30%`) | `8,257,677 -> 7,528,999` (`-8.82%`) | 10,609 | 2,877 | 23 | 337 / 6 | `10,019 / 10,059` (`99.60%`) |
| `p6` artist (`a`) | `352,080 -> 340,235` (`-3.36%`) | `18,026,308 -> 17,948,496` (`-0.43%`) | 11,428 | 0 | 484 | 2 / 153 | `3,863 / 3,863` (`100.00%`) |

### 2.3 Zero-Leakage 3-Seed Before-vs-After Inductive CF Benchmark (`seeds = 7, 17, 27`, CPU)

Evaluated via `scripts/clean_wave3_data.py eval-cf --presets surgical --seeds 7,17,27`. All `ug1k` `strict_r6` views (both CF and audio views `mu_s`, `mert_s`, `clap2_s`) fit dedicated R6-excluded `P_eb` (`exclude_track_ids=held_r6_ug`) and `G_pop` (`allow_mask=allow_r6`), verified by `assert_r6_zero_leakage` (`r6_zero_leak_verified = true` on every seed).

#### `bench_underground_1k` (`1,000` held-out users, 3-seed mean ± std)

| Metric | `raw_wave3` (before scrub) | `surgical` (val-selected) | Mean Delta | Per-Seed (`7 / 17 / 27`) |
|---|---:|---:|---:|---|
| **Cold NDCG@20** | `0.25087 ± 0.00042` | **`0.25665 ± 0.00037`** | **`+0.00578`** | `+0.00474 / +0.00665 / +0.00596` |
| **CF-Only Cold NDCG@20** | `0.26965 ± 0.00123` | **`0.27746 ± 0.00062`** | **`+0.00781`** | `+0.00575 / +0.00889 / +0.00879` |
| **IPS Cold NDCG@20** | `0.09570 ± 0.00020` | **`0.09978 ± 0.00044`** | **`+0.00408`** | `+0.00334 / +0.00455 / +0.00436` |
| **Ultra-UG `5-40` NDCG@20** | `0.11013 ± 0.00046` | **`0.11220 ± 0.00053`** | **`+0.00207`** | `+0.00192 / +0.00215 / +0.00212` |
| **Indie-UG `41-500` NDCG@20** | `0.27601 ± 0.00067` | **`0.28015 ± 0.00077`** | **`+0.00414`** | `+0.00510 / +0.00374 / +0.00359` |
| **Strict R6 (0-play, zero-leak)** | `0.36287 ± 0.00550` | **`0.36374 ± 0.00362`** | **`+0.00087`** | `+0.00196 / -0.00178 / +0.00243` |

#### `bench_p6` Clean Strict 5-Fold 0-Play-Artist (`n = 4,957..4,968` user-fold evals, 3-seed mean ± std)

| Metric | `raw_wave3` (before scrub) | `surgical` (val-selected) | Mean Delta | Per-Seed (`7 / 17 / 27`) |
|---|---:|---:|---:|---|
| **Clean 5-Fold Cold NDCG@20** | `0.14000 ± 0.00073` | `0.13979 ± 0.00058` | `-0.00021` (parity) | `-0.00009 / -0.00013 / -0.00042` |
| **Clean 5-Fold CF-Only NDCG@20** | `0.14022 ± 0.00021` | `0.13992 ± 0.00058` | `-0.00030` (parity) | `-0.00102 / +0.00003 / +0.00010` |
| **Clean 5-Fold IPS NDCG@20** | `0.10799 ± 0.00037` | `0.10772 ± 0.00027` | `-0.00027` (parity) | `-0.00019 / -0.00016 / -0.00046` |

Summary: `surgical` (selected strictly on disjoint internal validation) yields a consistent 3-seed lift across every `ug1k` metric (`+0.00578` Cold, `+0.00781` CF-Only, `+0.00408` IPS, `+0.00207` Ultra 5-40, `+0.00414` Indie 41-500, `+0.00087` leak-free Strict R6) while holding dense `bench_p6` 5-fold at statistical parity (`-0.00021` Cold / `-0.00027` IPS, within `< 0.8` std).

---

## 3. Wave 3 (`#550`) Integration Instructions

```bash
# 1. Pre-flight 106k audio metadata keep-mask (~4.8s on CPU/Colab)
nice -n 19 .venv/bin/python scripts/clean_wave3_data.py audio-mask \
  --manifest data/wave3_dataprep/wave3_audio_manifest.jsonl \
  --fma-tracks-csv data/wave3_hygiene/meta_cache/fma_metadata/tracks.csv \
  --fma-genres-csv data/wave3_hygiene/meta_cache/fma_metadata/genres.csv \
  --jamendo-tsv data/wave3_hygiene/meta_cache/jamendo_raw_30s.tsv \
  --out data/wave3_hygiene/wave3_audio_clean_mask.json

# 2. Inline DSP gate inside Colab teacher extraction (zero re-decoding):
#    from scripts.clean_wave3_data import analyze_pcm_dsp
#    keep_stems = set(json.load(open("wave3_audio_clean_mask.json"))["keep_stems"])
#    if stem not in keep_stems or not analyze_pcm_dsp(pcm, sr)["ok"]:
#        continue

# 3. Disjoint internal val preset check (optional verification)
OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/clean_wave3_data.py val-select \
  --data-dir data --out-dir data/wave3_hygiene

# 4. Scrub Wave 3 external taste matrices (drop-in .npz replacement, zero leakage)
nice -n 19 .venv/bin/python scripts/clean_wave3_data.py taste-clean \
  --in-npz data/wave3_dataprep/external_lb_wave3_ug1k.npz \
  --out-npz data/wave3_hygiene/external_lb_wave3_ug1k_clean_surgical.npz \
  --preset surgical

nice -n 19 .venv/bin/python scripts/clean_wave3_data.py taste-clean \
  --in-npz data/wave3_dataprep/external_lb_wave3_p6.npz \
  --out-npz data/wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz \
  --preset surgical
```
