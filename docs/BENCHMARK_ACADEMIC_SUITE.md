# EigenRhythm Tier-2 Sealed External Academic & Cold-Start Benchmark Suite (#546)

**Date:** 2026-12-14  
**Branch:** `feat/academic-bench-suite`  
**Hardware & Policy:** Local CPU (`nice -n 19`) and local Strix Halo Radeon 8060S ROCm GPU (`.venv-rocm`, PyTorch `2.11.0+rocm7.13`) ONLY. Zero Google Colab usage. Strictly read-only (`sqlite3` URI `mode=ro`) on `data/bench_p6/corpus.sqlite`, `data/library.db`, and existing `results_*.json`. All Tier-2 caches live under `data/academic_suite/` (gitignored, **3.0 GB total**, well below the 10 GB budget; all temporary raw download archives deleted immediately after extraction/parsing).

---

## 1. Purpose & Design

To prevent overfitting to our internal ListenBrainz benchmarks (`bench_p6`, `bench_underground_1k`), the Tier-2 benchmark suite (`src/eigenrhythm/bench/academic_suite.py`, CLI `scripts/run_academic_suite.py`) introduces two independent external evaluation axes wired directly into `src/eigenrhythm/bench/eval_harness.py` hard gates (`assert_zero_leakage`, `assert_depth_variance_flat`, `assert_beats_placebo_and_null`, `assert_neural_health`) and ready for drop-in `encoder_v1` (`#530`) and `encoder_v2` (`#550`) evaluation via `--encoder-onnx` and `--embeddings-npz`:

1. **Axis 1 (Audio Representation Linear Probes, Frozen Embeddings, Zero Finetuning):**
   - **Primary local benchmark:** Full official **MagnaTagATune (MTT)** Top-50 auto-tagging under the canonical 12/1/3 folder split (`0..b` train, `c` validation, `d..f` test), evaluating frozen embeddings with L2-regularized linear BCE probes (standard scaler and probe weights fitted strictly on train; regularization tuned strictly on val; evaluated once on sealed test).
   - **Secondary plug-in support:** Official **MTG-Jamendo Top-50 split-0** loader (`load_jamendo_split0`) with automatic exclusion of `phase7_v12` shards `00..11` and `wave3` shards `12..19` (`JAMENDO_TRAIN_USED_SHARDS`), plus strict artist-level and track-level disjointness assertions.
2. **Axis 2 (External Cold-Start User Discovery Ruler, Zero Overlap with `bench_p6`/`ug1k`):**
   - **Sealed held-out Spotify MPD cold-start user-continuation split** sourced strictly from the 100 Spotify MPD slices disjoint from Wave 3's training slices (`data/wave3_dataprep/external_lb_wave3_*.npz` and `wave3_blocklist.json`).
   - Within every held-out playlist, matched artists are deterministically partitioned into disjoint seed artists (~60%, min 5) vs target unseen artists (~40%, min 3). All ListenBrainz CF, Wave-3 CF, and `art_log_depth` features are strictly excluded. Both **Pure-Audio-Only** (`--no-train-pop`) and **Audio + External-Train-Only Popularity** Stage-2 regimes are benchmarked against random, label-shuffle null, `param=0` placebo, and external-train popularity controls.

---

## 2. Dataset Sizes, Split Hashes & Zero-Leakage Audit

### 2.1 Axis 1: MagnaTagATune (Official 12/1/3 Split, Top-50 Tags)

| Field | Value |
|---|---|
| Protocol | `magnatagatune_official_12_1_3_top50` |
| Raw clips / Kept annotated clips | `25,863` raw / **`21,108` kept** (`4,752` zero-top50-tag dropped; `3` canonical corrupt `<1 KiB` MP3s dropped) |
| Split sizes (Train / Val / Test) | **`15,247`** (`0..b`) / **`1,529`** (`c`) / **`4,332`** (`d..f`) |
| Tags | Top `50` by global positive count (alphabetical tie-break) |
| Train/Val/Test clip ID overlap | `0` / `0` / `0` (**PASS**) |
| Train/Val/Test folder overlap | `0` / `0` / `0` (**PASS**) |
| `wave3_blocklist.json` artist overlap | `4` Magnatune CC artists (logged for audit; 0 audio clip overlap with FMA/Jamendo/bench) |
| Local cache footprint (`data/academic_suite/mtt` + `embeddings`) | `2.9 GB` MP3s + `62 MB` fp16 embeddings |
| `train_clips_sha256` | `73c770f3a446b42b081ddb33d5cc0f93a06157bd271c4fa62f1675e619db3b7f` |
| `val_clips_sha256` | `55cd5fd2641dee6bd718f062a0f7b61b107452ed64e0f1f6d76a22299c83c6ae` |
| `test_clips_sha256` | `a55ad25f5791cc312e276ae93b7ac1ba45a9e0a46f5d4f403df47cef3e6db4b0` |
| `tags_sha256` | `097f01e49066db26d102bddceb85dcd1d418abe0f5cee0a93ed94761205f4442` |

### 2.2 Axis 2: Sealed Disjoint Spotify MPD Cold-Start Continuation Split

Wave 3 (`scripts/prepare_wave3_pack.py`) consumed the 100 lexicographically first slices of `jaxliu/Spotify_Million_Playlist_Dataset_Challenge` (`0..1999`, `10000..18999`, `100000..188999`). Axis 2 sources exclusively from the **100 strictly disjoint slices** in `shilpa-r/million-playlist-fixed` (`DISJOINT_MPD_SLICES_100`), verifying both slice filename and every playlist `pid` against `WAVE3_MPD_PID_RANGES` and deleting raw slice JSONs immediately after parsing.

| Field | Value |
|---|---|
| Schema / Source | `academic_spotify_mpd_sealed_v1` (`shilpa-r/million-playlist-fixed`) |
| Disjoint slices scanned | `23` slices (`23,000` playlists scanned; `7` exact trackset duplicates dropped; `6,051` qualifying) |
| Split sizes (Train / Val / Sealed Test) | **`1,500`** / **`500`** / **`1,000`** external Spotify playlists |
| Qualification criteria | `>= 8` unique matched catalog artists, `>= 10` matched catalog tracks; within-user `60%/40%` disjoint artist split (min 5 seed, min 3 target) |
| Catalog universe (read-only `bench_p6`) | `10,247` tracks / `3,956` artists (`3,146` artists have 0 appearances in external train playlists; `43` sealed test users have zero-train-artist targets) |
| Wave 3 MPD slice & PID overlap | **`0` slices / `0` PIDs** (**PASS**) |
| Train/Val/Test PID & trackset overlap | **`0` PIDs / `0` tracksets** (**PASS**) |
| Within-user seed/target artist overlap | **`0 / 3,000` users** (**PASS**) |
| ListenBrainz `bench_p6`/`ug1k` user overlap | **`0`** (100% platform-disjoint; `wave3_blocklist.json` SHA-256 recorded) |
| Sealed cache size (`sealed_mpd_split.npz`) | **`0.251 MB`** (built in `42.0s` on CPU) |
| `disjoint_slices_sha256` | `2c7624ebb0fb32877e8a2db4accd8a62e08a01b9e8d5e90f031a67cc17ca4828` |
| `train_pids_sha256` | `7fa0f918f1d824da59793b5cbf124f27ad05f1dd39d7274f2460040fd0ccb718` |
| `val_pids_sha256` | `10aa51a2e912f80f2117b7d174e217d72fc6e0e572e253355622bee0fdc0c03a` |
| `test_pids_sha256` | `92bdd622a31c34ae88b6b9be0ee22d0b158815b5770641b9ed923af68868b06f` |
| `wave3_blocklist_sha256` | `1056eb38f3178e9f6b3135e2a39caaa55ad89a02f82dccaf028263d5c9742b04` |

---

## 3. Verified Baseline Results

### 3.1 Axis 1: MagnaTagATune Top-50 Frozen Linear Probes (`n_test = 4,332`)

Frozen embeddings extracted on local Radeon 8060S GPU (`.venv-rocm`, bf16, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`); L2-regularized linear BCE probes (`L-BFGS`, `reg` tuned strictly on val `n = 1,529`) evaluated on local CPU (`nice -n 19`, `n_boot = 200`, `n_null = 3`):

| Model (Frozen, Zero Finetuning) | Dim | Extract Time (8060S) | Probe Time (CPU) | Best Reg | Val Macro ROC-AUC | **Test Macro ROC-AUC (95% CI)** | **Test Macro PR-AUC (95% CI)** | Test Micro ROC / PR | Gate 1 (`diff`) | Gate 3 (Placebo / Null) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Control: Param=0 Prior Placebo* | - | - | - | - | - | `0.50000` | - | - | - | control |
| *Control: Label-Shuffle Null (3x)* | - | - | - | - | - | `0.49756 .. 0.50856` | - | - | - | control |
| `MuQ-MuLan-large` (1x10s center) | 512 | `1,162.3s` (`18.2/s`) | `20.1s` | `1e-4` | `0.90739` | **`0.90710`** `[0.90432, 0.91059]` | **`0.44399`** `[0.43829, 0.45712]` | `0.93385 / 0.59033` | `0.0` PASS | `0.500 / 0.498` PASS |
| `CLAP2-L` (`audioxl-s1B`, 2x10s) | 960 | `1,452.4s` (`14.5/s`) | `22.6s` | `1e-3` | `0.91970` | **`0.92149`** `[0.91902, 0.92375]` | **`0.48639`** `[0.47935, 0.49937]` | `0.94630 / 0.62581` | `0.0` PASS | `0.500 / 0.509` PASS |
| **`CLAP2-L + MuQ-MuLan-large`** | 1472 | cached | `27.4s` | `3e-3` | `0.92049` | **`0.92419`** `[0.92217, 0.92661]` | **`0.49031`** `[0.48407, 0.50303]` | **`0.94768 / 0.63152`** | `0.0` PASS | `0.500 / 0.505` PASS |

**Key takeaway:** On an independent external academic auto-tagging benchmark with zero finetuning, `CLAP2-L` (`0.9215` ROC-AUC / `0.4864` PR-AUC) leads `MuQ-MuLan-large` (`0.9071` / `0.4440`) by `+0.0144` ROC-AUC / `+0.0424` PR-AUC, while concatenating both reaches **`0.9242` ROC-AUC / `0.4903` PR-AUC**. These frozen teacher numbers provide clear, leakage-free external targets for `encoder_v1` (`#530`) and `encoder_v2` (`#550`).

### 3.2 Axis 2: Sealed External Spotify MPD Cold-Start Discovery (`n_test = 1,000`, `cap = 2`)

Zero ListenBrainz CF, zero Wave-3 CF, zero `art_log_depth`. Stage-1 view weights (`0.40 CLAP2 + 0.40 MuLan + 0.20 MERT`) and Stage-2 ensemble weights (`0.35 STRM-Set-T2 + 0.35 Mini-WHALE + 0.30 DealRank-16x32`) were tuned strictly on the `500` external validation playlists; all neural rankers trained strictly on the `1,500` external train playlists (`24` epochs, local CPU `nice -n 19`, total suite wall time `162.7s` pure-audio / `207.3s` audio+ext-pop).

#### (A) Controls, Frozen Audio Baselines, and Pure-Audio-Only Stage-2 (`--no-train-pop`, Zero Popularity)

| Model (`spotify_mpd_sealed_coldstart`, `cap=2`) | **Cold NDCG@20 (95% CI)** | Hit@20 | Recall@20 | ROC-AUC | PR-AUC | Zero-Train-Art NDCG@20 | Cov@20 | CPU `ms/u` | Gate 2 `d16+/d0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Control: Random* | `0.00131` `[0.00067, 0.00185]` | `0.017` | `0.00182` | `0.49902` | `0.00177` | `0.00000` | `85.7%` | `0.00` | - |
| *Control: Label-Shuffle Null (3x)* | `0.00681` | - | - | - | - | - | - | - | - |
| *Control: External-Train Popularity* | `0.06011` `[0.05354, 0.06651]` | `0.416` | `0.08025` | `0.94683` | `0.04024` | `0.00000` | `0.3%` | `0.00` | - |
| `CLAP2-L` Raw Cosine | `0.02539` `[0.02124, 0.03002]` | `0.220` | `0.03228` | `0.83956` | `0.01713` | `0.02326` | `21.9%` | `0.00` | `0.9215` PASS |
| `MERT-330M` EB-Ridge + varLOO | `0.00901` `[0.00714, 0.01122]` | `0.090` | `0.01137` | `0.76297` | `0.00792` | `0.00000` | `26.3%` | `0.00` | `0.9911` PASS |
| `MuQ-MuLan` EB-Ridge + varLOO | `0.03106` `[0.02755, 0.03501]` | `0.263` | `0.03917` | `0.85545` | `0.02162` | **`0.08978`** | **`43.0%`** | `0.00` | `0.9681` PASS |
| `CLAP2-L` EB-Ridge + varLOO | `0.03401` `[0.02984, 0.03839]` | `0.286` | `0.04209` | `0.86237` | `0.02343` | `0.04065` | `35.5%` | `0.00` | `0.9966` PASS |
| **Stage-1 Multi-Audio (`0.4/0.4/0.2`)** (*Placebo*) | `0.03604` `[0.03176, 0.04036]` | `0.302` | `0.04747` | `0.86686` | `0.02480` | `0.05970` | `37.2%` | `0.00` | **`0.9996`** PASS |
| Pure-Audio `W1 GloP-MLP` | `0.04410` `[0.03930, 0.04942]` | `0.335` | `0.05408` | `0.86712` | `0.02887` | `0.06559` | `37.7%` | `0.042` | `1.0028` PASS |
| Pure-Audio `W2A Mini-WHALE` | `0.04165` `[0.03694, 0.04635]` | `0.322` | `0.05137` | `0.86708` | `0.02779` | `0.06208` | `38.4%` | `0.030` | `1.0027` PASS |
| Pure-Audio `W2A DealRank-16x32` | `0.04132` `[0.03698, 0.04611]` | `0.328` | `0.05120` | `0.86708` | `0.02738` | `0.06943` | `38.4%` | `0.160` | `1.0021` PASS |
| **Pure-Audio `W2A STRM-Set-T2`** | **`0.05168`** `[0.04590, 0.05731]` | **`0.376`** | **`0.06160`** | **`0.86748`** | **`0.03424`** | `0.07305` | `38.3%` | `0.324` | `1.0075` PASS |
| **Pure-Audio `W2A Unified` (`cap=2`)** | **`0.04868`** `[0.04347, 0.05444]` | `0.358` | `0.05811` | `0.86739` | `0.03194` | **`0.07526`** | `37.7%` | `0.715` | `1.0053` PASS |
| **Pure-Audio `W2A Unified Peak` (`cap=None`)** | **`0.05282`** `[0.04735, 0.05853]` | `0.360` | `0.06362` | `0.86739` | `0.03194` | `0.07482` | `37.9%` | `0.552` | `1.0053` PASS |

#### (B) Audio + External-Train-Only Popularity Stage-2 (Default Regime, Zero ListenBrainz CF)

| Model (`spotify_mpd_sealed_coldstart`) | **Cold NDCG@20 (95% CI)** | Hit@20 | Recall@20 | ROC-AUC | PR-AUC | Zero-Train-Art NDCG@20 | Cov@20 | CPU `ms/u` | Gate 2 `d16+/d0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Baseline: External-Train Popularity* | `0.06011` `[0.05354, 0.06651]` | `0.416` | `0.08025` | `0.94683` | `0.04024` | `0.00000` | `0.3%` | `0.00` | - |
| `W1 GloP-MLP` (`cap=2`) | `0.14850` `[0.13658, 0.15847]` | `0.691` | `0.17023` | `0.86917` | `0.08493` | `0.06869` | `12.5%` | `0.023` | `1.0066` PASS |
| `W2A STRM-Set-T2` (`cap=2`) | `0.14599` `[0.13394, 0.15651]` | `0.685` | `0.16705` | `0.86916` | `0.08450` | **`0.09513`** | **`13.3%`** | `0.402` | `1.0067` PASS |
| **`W2A Mini-WHALE` (`cap=2`)** | **`0.14869`** `[0.13651, 0.15865]` | `0.688` | **`0.17060`** | `0.86916` | `0.08446` | `0.05023` | `12.7%` | **`0.037`** | `1.0067` PASS |
| `W2A DealRank-16x32` (`cap=2`) | `0.14850` `[0.13640, 0.15883]` | `0.688` | `0.16935` | `0.86916` | **`0.08519`** | `0.05754` | `13.0%` | `0.206` | `1.0066` PASS |
| **`W2A Unified` (`cap=2`)** | **`0.14761`** `[0.13553, 0.15749]` | **`0.689`** | `0.16878` | **`0.86917`** | `0.08494` | `0.06613` | `12.7%` | `0.777` | `1.0068` PASS |
| **`W2A Unified Peak` (`cap=None`)** | **`0.15638`** `[0.14430, 0.16600]` | **`0.692`** | **`0.18336`** | `0.86917` | `0.08494` | `0.07586` | `12.8%` | `0.740` | `1.0068` PASS |

**Key findings on Axis 2:**
1. **Out-of-distribution generalization of Wave 2A (`STRM-Set-T2`):** In the pure-audio-only regime (zero popularity, zero CF), `STRM-Set-T2` lifts sealed external Spotify MPD Cold NDCG@20 from `0.03604` (Stage-1) and `0.04410` (Wave-1 `GloP`) to **`0.05168` (`+43.4%` vs Stage-1, `+17.2%` vs Wave-1 `GloP`)** at `0.324 ms/user` CPU while maintaining `38.3%` catalog coverage and `1.0075 <= 1.05` unseen depth variance.
2. **External-train popularity vs audio fusion:** Pure external-train popularity collapses to `0.3%` catalog coverage and `0.0000` on zero-train artists. Combining frozen audio features with external-train popularity inside Wave 2A Stage-2 rankers reaches **`0.14869` (`cap=2`) / `0.15638` (`Peak`)** (**2.47x to 2.60x** popularity alone), while `STRM-Set-T2` lifts zero-train-artist NDCG@20 to **`0.09513`**.
3. **All 4 `eval_harness.py` hard gates pass cleanly:**
   - Gate 1 (`assert_zero_leakage`): `max_abs_diff = 0.0 <= 1e-6`
   - Gate 2 (`assert_depth_variance_flat`): `ratio = 0.9996` (Stage-1), `1.0053` (Pure-Audio W2A), `1.0068` (Audio+Pop W2A), all `<= 1.05`
   - Gate 3 (`assert_beats_placebo_and_null`): Pure-Audio W2A `+0.01264` over `param=0` placebo (`0.03604`) and `+0.04187` over label-shuffle null (`0.00681`); Audio+Pop W2A `+0.11157` over placebo
   - Gate 4 (`assert_neural_health`): `0.0%` dead grads on `GloP`, `STRM-Set-T2`, `Mini-WHALE`; `0.087%` (`< 5%`) on `DealRank-16x32`

---

## 4. Plug-In Evaluation CLI (`encoder_v1` `#530` & `encoder_v2` `#550`)

Both `--encoder-onnx` (auto-detecting both raw stereo `(B, 2, 360000)` graphs and `StereoMultiResFrontend` `(feats, aux_stats)` serving graphs) and `--embeddings-npz` are verified end-to-end. Live smoke check on local `data/phase7_v12/onnx_v12_smoke/encoder_v1_nano_fp16.onnx` (`32` MTT clips, `concat` of `mulan_emb + clap2_emb + cf_emb + stream_compact` -> `1536-d`) ran cleanly at **`118.45 ms/clip` ONNX CPU** (`170.75 ms/clip` end-to-end including ffmpeg decode and frontend).

```bash
# 1. Evaluate an encoder_v1 / encoder_v2 ONNX export directly on official MagnaTagATune 12/1/3:
PYTHONPATH=src .venv/bin/python scripts/run_academic_suite.py probe-audio \
  --dataset magnatagatune \
  --encoder-onnx /path/to/encoder_v1_base_fp16.onnx \
  --onnx-output concat --model-name encoder_v1_base

# 2. Evaluate pre-extracted frozen embeddings (.npz) on MagnaTagATune or clean MTG-Jamendo split-0:
PYTHONPATH=src .venv/bin/python scripts/run_academic_suite.py probe-audio \
  --dataset magnatagatune \
  --embeddings-npz encoder_v2=/path/to/mtt_encoder_v2.npz --emb-key mulan_emb

# 3. Evaluate catalog embeddings on the sealed disjoint Spotify MPD cold-start ruler:
PYTHONPATH=src .venv/bin/python scripts/run_academic_suite.py eval-coldstart \
  --embeddings-npz /path/to/p6_encoder_v2.npz --emb-key concat --model-name encoder_v2 --no-train-pop
```
