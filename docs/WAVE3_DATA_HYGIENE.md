# Wave 3 Deterministic Data-Hygiene Scrub (`#550`)

**Date:** 2026-12-14  
**Branch:** `feat/w3-data-hygiene`  
**Script:** `scripts/clean_wave3_data.py`  
**Tests:** `tests/test_wave3_data_hygiene.py`  
**Hardware & Policy:** 100% local CPU (`nice -n 19`, `OMP_NUM_THREADS=16`), zero LLM tokens, zero GPU / zero Colab CUs. Strictly read-only (`mode=ro`) on `data/library.db`, `corpus.sqlite`, and `data/bench_p6/results_*.json`; all outputs written under `data/wave3_hygiene/`.

---

## 1. Audio Pack Hygiene (`106,000` CC Tracks)

### 1.1 Full-Corpus Metadata + Duration + Dedup Keep-Mask (`106,000` tracks in `5.48s`)

Generated deterministically via `scripts/clean_wave3_data.py audio-mask` against `data/wave3_dataprep/wave3_audio_manifest.jsonl`, FMA `tracks.csv` + `genres.csv` (`102,174 / 102,174` matched), and MTG-Jamendo `raw_30s.tsv` (`3,826 / 3,826` matched).

Note: `53.73%` of `fma_large` rows have an empty `track.genre_top`, so genre filtering uses the full `track.genres` ID list (`genres.csv`) rather than `track.genre_top` alone. Musical hybrids such as `Noise-Rock` (`1,808` tracks) and `Noise` paired with musical genres are explicitly preserved; only pure `Noise` (`gset <= {Noise, Experimental, Avant-Garde, Unclassifiable}`) is dropped. Generic placeholder titles (`untitled`, `intro`, `ii`, etc., or length `<= 2`) are excluded from metadata+duration deduplication.

| Filter Rule | Dropped Tracks | % of 106,000 | Rule Definition |
|---|---:|---:|---|
| `fma_non_music_field_collage_sfx` | 6,890 | 6.500% | FMA genres in `{Field Recordings, Audio Collage, Sound Collage, Sound Effects, Sound Art}` |
| `near_duplicate_meta_duration` | 5,120 | 4.830% | Duplicate `(norm_artist, norm_title, round(duration_s * 2))` excluding generic titles |
| `fma_non_music_speech_radio` | 2,205 | 2.080% | FMA genres in `{Spoken, Spoken Word, Spoken Weird, Poetry, Sound Poetry, Interview, Radio, Radio Art, Radio Theater, Talk Radio}` |
| `fma_pure_noise_only` | 1,283 | 1.210% | FMA `Noise` without any musical genre beyond `{Experimental, Avant-Garde, Unclassifiable}` |
| `short_duration_lt_15s` | 875 | 0.825% | `duration_s < 15.0` |
| `tiny_opus_payload` | 3 | 0.003% | `0 < opus_bytes < 25,000` |
| `jamendo_pure_noise_only` | 1 | 0.001% | Jamendo `genre---noise` with no musical genre or instrument tags |
| `jamendo_nature_soundscape_only` | 1 | 0.001% | Jamendo `nature`/`rain`/`soundscape` with no musical genre or instrument tags |
| **Union Dropped** | **15,800** | **14.906%** | Multi-rule overlap resolved deterministically |
| **Kept (`wave3_audio_clean_mask.json`)** | **90,200** | **85.094%** | `fma_large`: `86,397 / 102,174` (`84.56%`), `mtg_jamendo_raw30s`: `3,803 / 3,826` (`99.40%`) |

### 1.2 Real-Audio CPU DSP + Spectral-Fingerprint Audit (`2,000` Sampled Tracks)

Audited on `2,000` real Wave 3 `.opus` tracks (`wave3_audio_000.tar`: `1,000` FMA + `wave3_audio_104.tar`: `1,000` Jamendo) via `scripts/clean_wave3_data.py audio-dsp`.

DSP rules (`analyze_pcm_dsp`):
- `corrupt_or_nonfinite`: decode failure or NaN/Inf samples.
- `dsp_too_short`: decoded duration `< 15.0s`.
- `dead_silence`: global RMS `< -45 dBFS` or `> 80%` of 1-second windows `< -50 dBFS`.
- `severe_clipping`: `> 2%` samples at `|x| >= 0.999` or contiguous clipped run `>= 64` samples.
- `dc_offset`: `|mean(ch)| > 0.05` on either channel.
- `broken_channel`: one stereo channel dead (`rms < 1e-4`) while other is active (`rms > 1e-2`), or anti-phase (`corr < -0.95`).
- `white_noise_static`: Welch-averaged PSD spectral flatness `> 0.65` (averaging 16 frames before log avoids the single-frame `Exp(1)` `e^-gamma = 0.561` bias) AND temporal RMS CV `< 0.12`.
- `dsp_spectral_duplicate`: 64-bit 2D Philips-style time-frequency spectral-delta hash (`(E[t+1,b] - E[t,b]) - (E[t+1,b+1] - E[t,b+1]) > 1e-4`) on unit-RMS mono audio (eliminates 1/f spectral tilt false collisions and overall gain shift).

| DSP Rule (`n = 2,000` real tracks) | Dropped | % of 2,000 | Source Split |
|---|---:|---:|---|
| `severe_clipping` | 54 | 2.70% | 39 FMA, 15 Jamendo |
| `dsp_too_short` | 9 | 0.45% | 9 FMA, 0 Jamendo |
| `dead_silence` | 7 | 0.35% | 3 FMA, 4 Jamendo |
| `dsp_spectral_duplicate` | 0 | 0.00% | 0 false collisions across 2,000 tracks |
| `broken_channel` / `dc_offset` / `white_noise_static` | 0 | 0.00% | Already pre-screened by Wave 3 transcode |
| **Union DSP Dropped** | **69** | **3.45%** | **1,931 / 2,000 (96.55%) kept** |

Runtime budget:
- Pre-flight metadata keep-mask (`audio-mask`): **`5.48s`** for all `106,000` tracks.
- Inline `analyze_pcm_dsp(pcm, sr)` during Colab teacher extraction (zero extra Opus decoding): `~10-15 ms/track` uncontended (`75.6 ms/track` single-core under 16-thread contention), adding negligible overhead while skipping `~3.5%` clipped/silent/short tracks before teacher GPU inference.

---

## 2. Taste Matrix Hygiene (`external_lb_wave3_p6.npz` & `external_lb_wave3_ug1k.npz`)

### 2.1 Zero-Leakage Empirical Finding: Preserve High-Degree Underground Diggers

Per-source distribution audits revealed four distinct noise classes in the external training matrices (never inspecting test users or test artists):
1. **Extreme scrape/radio bots**: e.g. `p6` `src=0` max degree `4,555` (`44%` of catalog) and `ug1k` `src=0` max plays `898,351`.
2. **Single-artist track users**: `2,877` (`2.37%`) in `p6` and `1,609` (`2.51%`) in `ug1k` whose tracks all belong to a single artist (zero cross-artist cold-start signal, but pollute `item_pop` and the SVD subspace).
3. **Sleep-noise / ambient-loop / single-item obsession spam**: users with `top1_share >= 0.95` and `total_plays >= 50` (`910` artist users in `ug1k`, `484` in `p6`).
4. **Ultra-sparse 2-item noise edges (`deg == 2`)**: `17,474` track / `31,665` artist users in `ug1k`; `10,609` track / `11,428` artist users in `p6`.

**Key ablation finding on `ug1k`**:
- Per-source **quantile degree-clipping** (`p99.5` -> `moderate`, `p99.9` -> `conservative`) **hurts `ug1k`** (`-0.00484` Cold NDCG@20 on `moderate`) because the top `0.5%` highest-degree ListenBrainz users on an underground catalog (`deg = 190-1,000`) are **dedicated human underground diggers** who bridge rare artists across the sparse graph.
- Replacing quantile degree-clipping with **hard extreme bot caps (`deg > 1500` or `plays > 100,000`)** + dropping single-artist track users + sleep-loop spam (`top1 >= 0.95 & plays >= 50`) + ultra-sparse `deg == 2` users (`surgical` preset) **lifts every single `ug1k` metric** while holding `bench_p6` at parity and cutting 5-fold runtime by `15%`.

### 2.2 Promoted `surgical` Filter Drop Counts

| Matrix | Users Before -> After (Drop %) | Interactions Before -> After (Drop %) | `deg < 3` | Single-Artist | Sleep-Loop | Hard Bot (`deg>1500` / `plays>100k`) | Coverage Preserved |
|---|---|---|---:|---:|---:|---:|---|
| `ug1k` track (`t`) | `64,217 -> 46,720` (`-27.25%`) | `643,796 -> 604,816` (`-6.06%`) | 17,474 | 1,609 | 37 | 2 / 1 | `16,968 / 17,024` (`99.67%`) |
| `ug1k` artist (`a`) | `290,539 -> 258,383` (`-11.07%`) | `7,966,512 -> 7,872,609` (`-1.18%`) | 31,665 | 0 | 910 | 12 / 10 | `12,067 / 12,070` (`99.98%`) |
| `p6` track (`t`) | `121,423 -> 108,917` (`-10.30%`) | `8,257,677 -> 7,528,999` (`-8.82%`) | 10,609 | 2,877 | 23 | 337 / 6 | `10,019 / 10,059` (`99.60%`) |
| `p6` artist (`a`) | `352,080 -> 340,235` (`-3.36%`) | `18,026,308 -> 17,948,496` (`-0.43%`) | 11,428 | 0 | 484 | 2 / 153 | `3,863 / 3,863` (`100.00%`) |

### 2.3 Zero-Leakage Before-vs-After Inductive CF Benchmark (`seed=7`, CPU)

Evaluated via `scripts/clean_wave3_data.py eval-cf` using the exact leak-free `DEQL + Artist-Graph SVD -> multi-view Ridge projector + EigenRhythmUnifiedV3` pipeline (`source_balance_ratio = 0.15`, in-domain `P_eb`/`G_pop`, `ease_l2 = 25.0`, `woodbury_rank = 384`, `svd_dim = 256`).

#### `bench_underground_1k` (`1,000` held-out users)

| Variant | Cold NDCG@20 | CF-Only Cold | IPS Cold | Ultra `5-40` | Indie `41-500` | Strict R6 (0-play) |
|---|---:|---:|---:|---:|---:|---:|
| `raw_wave3` (before scrub) | 0.25139 | 0.27121 | 0.09590 | 0.10963 | 0.27576 | 0.36017 |
| `conservative` (ablation: p99.9 bot cap) | 0.25163 (+0.00024) | 0.26964 (-0.00157) | 0.09485 (-0.00105) | 0.10858 (-0.00105) | 0.27431 (-0.00145) | 0.36061 (+0.00044) |
| `moderate` (ablation: p99.5 bot cap) | 0.24655 (-0.00484) | 0.26407 (-0.00714) | 0.09370 (-0.00220) | 0.10702 (-0.00261) | 0.26937 (-0.00639) | 0.36011 (-0.00006) |
| `moderate_min3` (ablation: p99.5 + `deg>=3`) | 0.24989 (-0.00150) | 0.26898 (-0.00223) | 0.09620 (+0.00030) | 0.10921 (-0.00042) | 0.27347 (-0.00229) | 0.36023 (+0.00006) |
| **`surgical` (PROMOTED)** | **0.25613 (+0.00474)** | **0.27696 (+0.00575)** | **0.09924 (+0.00334)** | **0.11155 (+0.00192)** | **0.28086 (+0.00510)** | **0.36163 (+0.00146)** |

#### `bench_p6` Clean Strict 5-Fold 0-Play-Artist (`n = 4,968` user-fold evals)

| Variant | Clean 5-Fold Cold NDCG@20 | Clean 5-Fold CF-Only | Clean 5-Fold IPS | Wall Seconds |
|---|---:|---:|---:|---:|
| `raw_wave3` (before scrub) | 0.13928 | 0.14020 | 0.10809 | 536.8s |
| **`surgical` (PROMOTED)** | **0.13919 (-0.00009)** | **0.13918 (-0.00102)** | **0.10790 (-0.00019)** | **456.2s (-15.0%)** |

Recommendation: **Promote `surgical` as default for Wave 3 (`#550`)** — it delivers a broad `+0.00474` Cold / `+0.00575` CF-Only / `+0.00334` IPS / `+0.00510` Indie / `+0.00192` Ultra / `+0.00146` R6 lift on `ug1k`, holds `bench_p6` Cold and IPS at parity (`-0.00009` / `-0.00019`), removes `10-27%` noisy user rows, and speeds up CPU/GPU training by `~15%`.

---

## 3. Wave 3 (`#550`) Integration Instructions

```bash
# 1. Pre-flight 106k audio metadata keep-mask (~5.5s on CPU/Colab)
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

# 3. Scrub Wave 3 external taste matrices (drop-in .npz replacement, zero leakage)
nice -n 19 .venv/bin/python scripts/clean_wave3_data.py taste-clean \
  --in-npz data/wave3_dataprep/external_lb_wave3_ug1k.npz \
  --out-npz data/wave3_hygiene/external_lb_wave3_ug1k_clean_surgical.npz \
  --preset surgical

nice -n 19 .venv/bin/python scripts/clean_wave3_data.py taste-clean \
  --in-npz data/wave3_dataprep/external_lb_wave3_p6.npz \
  --out-npz data/wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz \
  --preset surgical
```
