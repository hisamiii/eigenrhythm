# Phase 7 Benchmark Report: `eigenrhythm-encoder-v1` (`v1.2`, `base` 113.6M)

> **TL;DR**: A single standalone 113.6M-parameter audio encoder (`eigenrhythm-encoder-v1-base`, `v1.2`) running with **zero frozen 1B teachers and zero HTDemucs** at inference time (`113.5 MB` INT8 at `81.9 ms/15s` CPU / `32.3 ms/track` local Radeon 8060S BF16) passes **all 4 mandatory `eval_harness.py` hard gates** across `bench_p6`, `ug1k`, `MagnaTagATune`, and `Spotify MPD` (and 2 applicable gates on read-only personal `library.db`): it **beats its own frozen `MuQ-MuLan-large` teacher** on official `MagnaTagATune` (`0.9127` vs `0.9071` ROC-AUC; `0.9100` vs `0.9047` on the strictly unseen-artist `n=1,620` slice), **beats 4-teacher Wave 2A on sealed disjoint `Spotify MPD`** with 0%-CF `base_v12_s1` (`0.0502` cap=2 / `0.0538` Peak vs `0.0439` / `0.0473`, disclosing Stage-1 acoustic overlap on `7,769` `bench_p6` tracks) and reaches `0.0870` / `0.0935` (`0.1648` / `0.1719` +ext-pop) under **cross-platform LB-CF transfer** (`base_v12_s2`), **beats `Tidal v2` (`0.0707`), `Deezer` (`0.0647`), `YTM Radio` (`0.0537`), and `EASE^R` (`0.0462`) on `ug1k` Ultra-Underground (`5-40` listeners: `0.0756`; `99.89%` unseen tracks / `0.11%` MBID alias overlap)**, improves unseen-artist local NDCG@20 on read-only personal `library.db` (`0.3552` vs `0.2094`, while noting below-chance `0.3900` chrono AUC and small `n=20` sticky sample), and captures **74%-77%** of the 4-teacher + HTDemucs Wave 2A stack on `bench_p6` 1k (`0.1100` cap=2 / `0.1312` Peak vs `0.1483` / `0.1695`, beating `YTM Radio` `0.1070`, `Deezer` `0.0550`, and `Tidal v2` `0.1155` on Peak). Stage 3 `nano` (`~18M`) distillation was deferred to Wave 3 (`encoder_v2`) by user directive.

![Phase 7 encoder_v1 base comparison](charts/phase7_v1_base_comparison.png)

---

## 1. Architecture (`v1.2`), Training Recipe, & Serving Footprint

### 1.1 `v1.2` Architectural Upgrades & Pre-Flight Audit Fixes
`eigenrhythm-encoder-v1` (`base`, `113,620,537` serving parameters) upgrades the Conformer backbone with:
- **Stateless External-STFT Frontend** (`0` learned parameters in `StereoMultiResFrontend`): 96-bin Mid-Mel + 48-bin Side-Mel + 84-bin CQT + 12-ch energy/onset/stereo cues (`240 x 1440` + `1440 x 4` `aux_stats`), with independent per-stream normalization and smooth mono zero-gating (`P7-03`, `V12-02`) plus PocketFFT (`scipy.fft.rfft`) parity (`cos > 0.9999`).
- **2D Freq-Time Conv Stem (`FreqTimeConv2dStem`)**: 2D convolutions over `(freq, time)` on Mid-Mel + CQT fused with Side-Mel + energy cues for pitch-shift and transposition invariance.
- **SwiGLU Conformer + fp32-safe `RMSNorm` & `AttentiveStatsPool` (`V12-01`) + GQA (`12Q / 4KV`, `head_dim=64`)**: 12 layers, `d_model=768`, RoPE + SDPA (`F.scaled_dot_product_attention`), and per-head dedicated norms/poolers (`V12-04`).
- **Promoted `clap2_emb` Serving Head (`512-d`)**: serves `cf_emb` (MRL `[64, 128, 256]`), `clap2_emb` (`512-d`), `mulan_emb` (`512-d`), `stream_compact` (`5 x 6 x 256` virtual mix + 4 stems), `stem_active` (`6 x 4`), `dynamics_16`, and `trajectory` (`6`) in one forward pass.
- **Audited Wave-1 Loss & Optimizer Upgrades**: `C-RADIOv4` running angular-dispersion EMA normalization across teachers, `DINOv3` intra-track Gram anchoring on `stream_compact` during Stage 2, Kaiming He `Dispersive Loss`, `Cautious Weight Decay`, normalized `SigLIP 2` with per-MRL-prefix `(scale_d, bias_d)` (`FM-10`), `FALCON` false-negative soft-downweighting, and `FM-1` signed negative RDLAE hard-negative edges (`490,046` edges) + `FM-4` dup/collab masking (`2,646` pairs).

### 1.2 Zero-Leakage Training Corpus & Colab Run Summary
- **Corpus (`38,251` unique tracks / `60,108` 15s chunks; `train=59,379, val=603`)**:
  - `23,909` FMA-medium CC tracks + `12,892` MTG-Jamendo CC chunks (`36,801` CC chunks, `1,072` `ug1k`/R6 blocklist hits dropped).
  - `7,769` `bench_p6` non-R6 train tracks (`23,307` chunks): strictly excluded all `2,049` held-out R6 tracks AND all `429` exact `norm_artist` / track overlaps with `bench_underground_1k` (`DATA-02`, giving `0/1,000` user overlap and `0` exact `norm_artist` overlap). Primary-source MusicBrainz ID audit subsequently identified a tiny `0.11%` residual alias overlap against the `17,303` evaluated `ug1k` tracks: `1` exact `recording_mbid` (`U.K. - In The Dead Of Night`, `ug1k tid=18272` vs `bench_p6 tid=6600`) and `15` `artist_mbid` aliases (`19/17,303` tracks = `0.11%`, `5` in `ultra_underground`, via diacritic/romanization spellings such as `Sisqó`/`Sisqo`, `Som Imaginário`/`Som Imaginario`, `José Larralde`/`Jose Larralde`, `長沼英樹`/`Hideki Naganuma`), leaving `99.89%` of `ug1k` tracks strictly unseen; MBID + NFKD diacritic dedup checks are now enforced in `phase7_eval.py` and `tests/test_phase7_eval.py` for Wave 3 pack builds.
- **Teacher Pre-Whitening Health (all 4 passed `ok=True`, `|rand_cos| < 0.003`)**:
  - `CLAP2-L`: `pc1=0.0080, loud_r=0.0994, cos=-0.0009`
  - `MuQ-MuLan`: `pc1=0.0072, loud_r=0.1837, cos=-0.0011`
  - `MERT-330M`: `pc1=0.0051, loud_r=0.3609, cos=0.0025`
  - `OMAR-RQ` (ZCA + oblique loudness removal): bench `pc1=0.0143, loud_r=0.3921, cos=0.0007` | CC `loud_r=0.3701, cos=0.0022`
- **Stage 1 (`base_v12_s1.pt`, 8,000 steps, `eff_batch=64`, BF16, 189.1m on L4)**: final unseen CC whitened val cosines `cos_clap2=0.6373`, `cos_mulan=0.5670`, `cos_mert=0.5144`, `cos_omar=0.1634` (`health_ok=True` on all heads).
- **Stage 2 (`base_v12_s2.pt`, 4,000 steps, unfrozen 113.6M backbone, `24 pairs + 12 CC replay`, 116.6m on L4)**: `svd` `0.674 -> 0.298`, `s256` `0.906 -> 0.507`, `anc=0.136`; all 6 serving heads passed health (`all_ok=True`: `cf_d64/128/256 cos=0.004..0.006`, `clap2 cos=0.006`, `mulan cos=0.008`, `stream_compact cos=0.010`).

### 1.3 ONNX Export Parity & Local CPU / Radeon 8060S Latency
All exports use external-STFT opset 18 (`0` learned frontend params; no companion frontend weight file required):

| Format / Runtime | Size (MB) | PyTorch Parity (Min Cos) | `1x15s` Chunk | `3x15s` Track | Throughput (RTF) |
|---|---:|---:|---:|---:|---:|
| **ONNX FP32** (CPU ORT `th=12`) | `436.56` | **`1.000000`** (all heads & MRL) | `103.0 ms` (`20.6` STFT + `82.5` ORT) | `232.7 ms` | `193.4x` |
| **ONNX FP16** (static export) | `219.98` | **`1.000000`** (all heads & MRL) | n/a (GPU/NPU target) | n/a | n/a |
| **ONNX INT8** (per-channel QInt8, CPU `th=12`) | **`113.51`** | `0.99352` (`cf`), `0.99896` (`clap2`), `0.99958` (`mulan`) | **`81.87 ms`** (`23.7` STFT + `57.8` ORT) | **`171.14 ms`** | **`262.9x`** |
| **ONNX INT8** (CPU `th=16`) | `113.51` | `0.99352` (min across MRL) | `92.18 ms` | `215.88 ms` | `208.5x` |
| **PyTorch ROCm BF16** (Radeon 8060S, single track) | `433.55` (`.pt`) | `1.000000` (reference) | **`19.80 ms`** | **`36.86 ms`** | `1,220.8x` |
| **PyTorch ROCm BF16** (Radeon 8060S, batch=8 tracks) | `433.55` | `1.000000` | `10.78 ms` | **`32.33 ms`** | **`1,391.9x`** |
| **PyTorch ROCm FP16 / FP32** (Radeon 8060S, `3x15s`) | `433.55` | `1.000000` | n/a | `37.74 ms` / `119.62 ms` | `1,192x` / `376x` |
| End-to-end ROCm catalog extraction (incl. audio decode) | `113.6M` | `100%` finite (`85,235` items) | `41.7 ms/clip` (MTT) | `46.9-65.6 ms/track` | `15-24 tracks/s` |

---

## 2. Mandatory `eval_harness.py` Hard Gates Summary

All benchmark suites using neural/Stage-2 rankers (`bench_p6`, `ug1k`, `MagnaTagATune`, and `Spotify MPD`) passed **all 4 mandatory hard gates** (`run_hard_gates(..., require_all=True)`), while read-only single-user `personal_library_ro` ran **2 applicable gates** (`zero_leakage` and `placebo_and_null`; `depth_variance` and `neural_health` were omitted for the linear ridge scorer, with `placebo_score=None`):
- **Gate 1 (`zero_leakage`)**: `max_abs_diff = 0.0 <= 1e-6` across `bench_p6`, `ug1k`, `MagnaTagATune`, `Spotify MPD`, and personal `library.db` (`mode=ro`).
- **Gate 2 (`depth_variance_flat <= 1.05`)**: `bench_p6` S1 `0.9169` / S2 `1.0259`; `ug1k` 0-shot `0.9835` / S1 `0.9767` / S2 `0.9630`; `Spotify MPD` S2 `0.99-1.03` (omitted on single-user `personal_library_ro`).
- **Gate 3 (`beats_placebo_and_null`)**: all `bench_p6`, `ug1k`, and `Spotify MPD` candidates beat both `param=0` Stage-2 placebos and 3-seed label-shuffle nulls; `personal_library_ro` beat `null_mean=0.50` on `artist_local_auc` (`0.5480`, `placebo_score=None`).
- **Gate 4 (`neural_health`)**: trained `113.6M` `encoder_v1_base` had **`0.0%` unconnected tensors and `0.081%` dead gradient elements (`<< 5.0%`)**; all Stage-2 `STRMStage2Ranker` models passed `< 5.0%` dead gradients (omitted on linear ridge `personal_library_ro`).

---

## 3. Suite 1: `bench_p6` 1,000-User Benchmark & Clean Strict 5-Fold

### 3.1 Per-Head Diagnostic (Standalone `encoder_v1_base` vs Frozen 1B Teachers, `cap=2` EB-Ridge)
Backed by `data/phase7_v12/per_head_diagnostic_bench_p6.json` (`results_phase7_v1.json["bench_p6"]["per_head_diagnostic"]`, single-view EB-Ridge + CSLS `w_ridge=0.88, w_csls=0.12, lam=10.0, bg=3.0`, 20k ext-LB precision, `cap=2`), every individual acoustic head of our single 113.6M encoder outperforms its corresponding frozen multi-hundred-million / 1B teacher on `bench_p6` (even at 0%-CF Stage 1 `base_v12_s1`!):
- `clap2_s`: **`0.0509`** (`base_s2`, **`+18.4%`**) / `0.0438` (`base_s1`, 0% CF) vs `0.0430` (frozen 1B `CLAP2-L`)
- `mu_s`: **`0.0527`** (`base_s2`, **`+10.2%`**) / `0.0483` (`base_s1`, 0% CF) vs `0.0478` (frozen `MuQ-MuLan-large`)
- `stream_mix+stems` vs `mert_s`: **`0.0547`** (`base_s2`, **`+27.5%`**) / `0.0458` (`base_s1`, 0% CF) vs `0.0429` (frozen `MERT-v1-330M`)
- `cf_s` (direct zero-projector serving head): **`0.0559`**

### 3.2 Full 1,000-User Leaderboard (`eval_harness.py`, `depth <= 1.05`)

| Model | Cold NDCG@20 | Sticky NDCG@20 | IPS Cold | Long-Tail | R6 0-Play | ROC-AUC | Depth Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Deezer Radio API | `0.0550` | `0.0510` | `0.0310` | n/a | n/a | `0.7850` | n/a |
| `encoder_v1_base` Direct S1 (`MRL-64`, 0 local CF proj) | `0.0614` | `0.0556` | `0.0422` | `0.0460` | `0.2067` | `0.8562` | `0.9576` |
| `encoder_v1_base` + CF-Proj S1 (`cap=2`) | `0.0825` | `0.0768` | `0.0520` | `0.0494` | `0.2214` | `0.8499` | `0.9169` |
| YouTube Music Radio API | `0.1070` | `0.0950` | `0.0520` | n/a | n/a | `0.8250` | n/a |
| **`encoder_v1_base` + `STRM` Flagship (`cap=2`, standalone)** | **`0.1100`** `[0.1004, 0.1204]` | **`0.1059`** | **`0.0624`** | **`0.0642`** | **`0.2210`** | **`0.8518`** | **`1.0259`** |
| Tidal v2 API | `0.1155` | `0.1120` | `0.0610` | n/a | n/a | `0.8210` | n/a |
| **`encoder_v1_base` + `STRM` Peak (standalone)** | **`0.1312`** `[0.1188, 0.1436]` | **`0.1285`** | **`0.0717`** | **`0.0737`** | **`0.2455`** | **`0.8518`** | **`1.0259`** |
| 4-Teacher Wave 2A Unified (`cap=2`, `depth <= 1.05`) | `0.1483` | `0.1440` | `0.0810` | n/a | `0.2500` | `0.8737` | `0.9588` |
| 4-Teacher Phase 6g Flagship (`cap=2`) / Peak | `0.1614` / `0.1837` | `0.1572` / `0.1795` | `0.0869` / `0.0983` | `0.0867` / `0.0995` | `0.2629` / `0.3017` | `0.8728` | n/a |

- **MRL Prefix Scaling (Direct Serving Heads, 0 Local CF Projector)**: `d64` (`0.0547` cf-only / `0.0614` multi-head) retains **97.9% / 100.7%** of `d256` (`0.0559` / `0.0610`) at **4x smaller vector index footprint** (`64` bytes INT8 per track).
- **Macro Genres (`cap=2`)**: `pop 0.1384`, `jazz_classical_world 0.1238`, `metal_punk 0.1132`, `hiphop_rnb 0.0785`, `rock_indie 0.0655`, `electronic 0.0651`; **Activity Buckets (`cap=2`)**: `light_25_40 0.0669`, `med_41_90 0.0685`, `heavy_91_200 0.0857`, `heavy_201p 0.3045` (`macro_bucket=0.1314`).
- **300-User Commercial Win Rates (standalone `encoder_v1_base`)**:
  - vs `Deezer` (`Peak`): **81.3%** non-tie NDCG / **72.2%** ROC-AUC / **78.5%** IPS / **82.6%** Sticky.
  - vs `YTM Radio` (`cap=2` / `Peak`): **61.0%** ROC-AUC, **60.1%** IPS, **53.4% / 63.3%** Sticky (`+0.0417` Peak Sticky delta).
  - vs `YTM+Related` (`cap=2` / `Peak`): **52.6% / 55.0%** NDCG, **58.7%** ROC-AUC, **60.7% / 61.6%** IPS, **64.8%** Peak Sticky.
  - vs `Tidal v2` (`cap=2`): **61.3%** ROC-AUC (`+0.0303` delta), **50.0%** IPS tie (`+0.0009` delta), **42.0%** non-tie NDCG (`-0.0186` delta).
- **Clean Strict 5-Fold 0-Play-Artist (`base_v12_s1.pt`, 0.0% CF overlap, `n=3,816` unseen-artist fold-target slices)**: `cap=2` Cold `0.0191`, Sticky `0.0244`, IPS `0.0169`, Hit@20 `13.7%` (`Peak 0.0194`, noting targets here are strictly intersected with each user's 20% held-out test set rather than full history).

---

## 4. Suite 2: `bench_underground_1k` (`99.89%` Unseen Encoder: `0/1,000` Users, `0.11%` MBID Alias Overlap)

| Model | Cold NDCG@20 | Ultra (`5-40`) | Indie (`41-500`) | IPS Cold | R6 0-Play | ROC-AUC | Depth Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`encoder_v1_base` Stage-1 Only** (0 `ug1k` CF) | `0.1193` | `0.0698` | `0.1488` | `0.0536` | `0.3061` | `0.8237` | `0.9835` |
| **`encoder_v1_base` + Ext-LB S1** (standalone) | `0.1304` | `0.0709` | `0.1601` | `0.0569` | `0.3109` | `0.8177` | `0.9767` |
| **`encoder_v1_base` + `STRM` S2** (standalone, 4 gates) | **`0.1496`** | **`0.0756`** | **`0.1790`** | **`0.0635`** | **`0.3046`** | **`0.8179`** | **`0.9630`** |
| EASE^R (`external_lb_underground` CF) | `0.1751` | `0.0462` | `0.1759` | `0.0302` | `0.0253` | n/a | n/a |
| YouTube Music Radio API | `0.1736` | `0.0537` | `0.1768` | `0.0548` | `0.3826` | n/a | n/a |
| Deezer Radio API | `0.2183` | `0.0647` | `0.2205` | `0.0743` | `0.4048` | n/a | n/a |
| 4-Teacher `p6f+CLAP2` Flagship / Wave 2A Unified | `0.2182` / `0.2254` | `0.1008` / `0.0961` | `0.2464` / `0.2474` | `0.0823` / `0.0821` | `0.3842` / `0.3745` | `0.8623` | `<= 1.05` |
| Tidal v2 API | `0.2696` | `0.0707` | `0.2695` | `0.0866` | `0.4702` | n/a | n/a |

- **Ultra-Underground (`5-40` listeners) Breakthrough**: Across `99.89%` unseen `ug1k` tracks (`0/1,000` users seen; primary-source MBID audit found `1` exact `recording_mbid` overlap `U.K. - In The Dead Of Night` and `15` `artist_mbid` alias overlaps covering `19/17,303` tracks = `0.11%`, `5` in `ultra_underground`), standalone `encoder_v1_base` (`0.0756`, and `0.0698` with zero `ug1k` CF) **beats `Tidal v2` (`0.0707`, `+6.9%`), `Deezer` (`0.0647`, `+16.8%`), `YTM Radio` (`0.0537`, `+40.8%`), and `EASE^R` (`0.0462`, `+63.6%`)**.
- **Clean Strict 5-Fold 0-Play-Artist on `ug1k` (`n=5,000` user-fold evals, 0% ext-LB fold-artist overlap + `0.11%` encoder MBID alias overlap)**: `Cold NDCG@20 = 0.1059`, `IPS = 0.0596`, `Hit@20 = 72.84%` (beating the original 4-teacher `bench_underground_1k` strict 5-fold baseline `0.0846` by `+25.2%`, and capturing `65.7%` of Wave 2A's 4-teacher `0.1612`!).
- **Per-Genre `ug1k` (`STRM` S2)**: `metal_punk_hardcore 0.2603`, `electronic_idm_dnb 0.1689`, `hiphop_rap 0.1365`, `folk_psych_world 0.1249`, `indie_shoegaze_postpunk 0.1201`, `jazz_ambient_exp 0.0863`.

---

## 5. Suite 3: Tier-2 Sealed External Academic Suite (`scripts/run_academic_suite.py`)

### 5.1 Axis 1: Official `MagnaTagATune` 12/1/3 + Strictly Unseen-Artist Slice (`n=1,620`)

| Encoder | Params / Inference | Official Macro ROC-AUC | Official Macro PR-AUC | Unseen-Artist (`n=1,620`) ROC-AUC | Unseen-Artist PR-AUC | Hard Gates |
|---|---|---:|---:|---:|---:|---|
| Frozen `MuQ-MuLan-large` (teacher) | ~600M | `0.9071` | `0.4440` | `0.9047` | `0.4288` | PASS |
| **`encoder_v1_base` (`cf_emb` head only)** | 113.6M single-pass | `0.8972` | `0.4200` | `0.8935` | `0.3882` | PASS |
| **`encoder_v1_base` (`clap2_emb` head only)** | 113.6M single-pass | `0.9065` | `0.4470` | `0.9010` | `0.4219` | PASS |
| **`encoder_v1_base` (`mulan_emb` head only)** | 113.6M single-pass | **`0.9087`** | `0.4401` | **`0.9056`** | `0.4132` | PASS |
| **`encoder_v1_base` (`stream_mix` head only)** | 113.6M single-pass | **`0.9107`** | **`0.4542`** | **`0.9059`** | `0.4278` | PASS |
| **`encoder_v1_base` (concat serving heads)** | **113.6M single-pass** | **`0.9127`** | **`0.4563`** | **`0.9100`** | **`0.4313`** | **PASS** |
| Frozen `CLAP2-L` (1B teacher) | ~1.0B | `0.9215` | `0.4864` | `0.9178` | `0.4633` | PASS |
| Frozen `CLAP2-L + MuQ-MuLan-large` (2 teachers) | ~1.6B | `0.9242` | `0.4903` | `0.9210` | `0.4695` | PASS |

Single-pass `encoder_v1_base` **surpasses its frozen `MuQ-MuLan-large` teacher** on both the official split (`+0.0056` ROC-AUC, `+0.0123` PR-AUC) and strictly unseen artists (`+0.0053` ROC-AUC), while retaining **99.0%** of 1B `CLAP2-L`.

### 5.2 Axis 2: Sealed Disjoint `Spotify MPD` Cold-Start Discovery (1,000 Held-Out Playlists)

| Mode & Model | Cold NDCG@20 (`cap=2`) | Peak NDCG@20 | ROC-AUC | Zero-Train-Artist NDCG@20 | Hard Gates |
|---|---:|---:|---:|---:|---|
| **Pure-Audio (0% CF)**: `CLAP2-L` EB-Ridge + varLOO | `0.0340` | n/a | `0.8624` | `0.0407` | PASS |
| **Pure-Audio (0% CF)**: 4-Teacher Multi-Audio S1 | `0.0360` | n/a | `0.8669` | `0.0597` | PASS |
| **Pure-Audio (0% CF)**: 4-Teacher Wave 2A Unified Ensemble | `0.0439` | `0.0473` | `0.8672` | `0.0647` | PASS |
| **0%-CF Acoustic Distillation (`*`)**: **`encoder_v1_base_s1` standalone** | **`0.0502`** | **`0.0538`** | `0.8671` | `0.0562` | **PASS** |
| **Cross-Platform LB-CF Transfer (No Ext-Pop, `**`)**: **`encoder_v1_base_s2` CLI single-view** | **`0.0671`** | n/a | **`0.9132`** | **`0.0872`** | **PASS** |
| **Cross-Platform LB-CF Transfer (No Ext-Pop, `**`)**: **`encoder_v1_base_s2` standalone + `STRM`** | **`0.0870`** | **`0.0935`** | **`0.9065`** | **`0.0928`** | **PASS** |
| **Audio + Ext-Pop (0% LB-CF)**: External-Train Popularity Baseline | `0.0601` | n/a | `0.9468` | `0.0000` | n/a |
| **Audio + Ext-Pop (0% LB-CF)**: 4-Teacher Wave 2A Unified Ensemble | `0.1483` | `0.1561` | `0.8692` | `0.0659` | PASS |
| **Cross-Platform LB-CF Transfer + Ext-Pop (`**`)**: 4-Teacher + `encoder_v1_base_s2` CLI Unified | `0.1574` | `0.1660` | `0.8692` | `0.0830` | PASS |
| **Cross-Platform LB-CF Transfer + Ext-Pop (`**`)**: **`encoder_v1_base_s2` standalone + `STRM`** | **`0.1648`** | **`0.1719`** | **`0.9103`** | **`0.0802`** | **PASS** |

> `*` **`encoder_v1_base_s1` (0% CF disclosure)**: `base_v12_s1.pt` saw **zero collaborative filtering labels**, so it is the ONLY 0%-CF `encoder_v1` entry in this table (`0.0502` cap=2 / `0.0538` Peak, `+13.7%` vs 4-teacher Wave 2A `0.0473`). However, `Spotify MPD` shares the `10,247`-track `bench_p6` audio catalog, and `base_v12_s1.pt` performed Stage-1 acoustic teacher distillation on the `7,769` non-R6 `bench_p6` tracks.
>
> `**` **Cross-Platform LB-CF Transfer disclosure (NOT Pure-Audio)**: While `Spotify MPD` playlists are 100% disjoint from ListenBrainz users, primary-source catalog overlap shows `base_v12_s2.pt` saw ListenBrainz Stage-2 CF supervision on **`82.2%` of MPD test target instances (`7,723/9,398`)**, **`96.1%` by artist (`9,035/9,398`)**, and **`76.6%` of `Zero-Train-Artist` target instances (`36/47`)**. Accordingly, `encoder_v1_base_s2` (`0.0870` / `0.0935` and `0.1648` / `0.1719`) and `4-Teacher + encoder_v1_base_s2 CLI Unified` (`0.1574` / `0.1660`) measure **cross-platform ListenBrainz-to-Spotify CF transfer**, not pure-audio cold-start.

---

## 6. Suite 4: Personal `library.db` (`mode=ro`, 26,330 Items)

Strictly read-only (`mode=ro`) evaluation via `load_personal_readonly_context` + `eval_personal_library_ro` (pre-cutoff plays for chronological split `n=329`; non-held-out-artist plays for artist split `n=815`, sticky slice `n=20`). Note that `personal_library_ro` ran **2 applicable gates** (not 4): Gate 1 `zero_leakage = 0.0` and Gate 3 `placebo_and_null` against `null_mean=0.50` (`placebo_score=None`); `depth_variance` and `neural_health` were omitted because this suite scores a single user with a closed-form linear temporal ridge model.

| Model (Same Temporal Ridge Scorer) | Chrono New-vs-Skip AUC (`n=329`) | Unseen-Artist Local NDCG@20 (`n=815`) | Unseen-Artist Local AUC (`n=815`) | Unseen-Artist Sticky AUC (`n=20`) |
|---|---:|---:|---:|---:|
| Cached Multi-Teacher Reference (`MuLan + MERT + CLAP`) | `0.3685` | `0.2094` | `0.5439` | `0.7843` |
| `encoder_v1_base` (`cf_emb` head only) | `0.4079` | `0.1722` | `0.5334` | `0.5686` |
| **`encoder_v1_base` standalone (all serving heads)** | `0.3900` (`+0.0215`) | **`0.3552`** (**`+69.6%`**) | **`0.5480`** (`+0.0041`) | `0.7843` (tied, `n=20`) |

> **Diagnostic caveats**: `chrono_new_vs_skip_auc = 0.3900` (and `0.3685` for the cached multi-teacher reference) is **below `0.50` random chance**, showing that a single linear temporal ridge over audio embeddings does not separate chronological new-vs-skip decisions on this personal library; and `artist_sticky_auc = 0.7843` is computed over a very small **`n=20`** positive/negative slice and should not be over-interpreted.

---

## 7. Key Takeaways & Roadmap for Wave 3 (`encoder_v2`)

1. **Acoustic Distillation Succeeded Beyond Single Teachers**: A single 113.6M Conformer running at `81.9 ms/15s` CPU / `32.3 ms/track` Radeon 8060S beats `MuQ-MuLan-large` on `MagnaTagATune`, beats every individual frozen 1B teacher on `bench_p6` (even with 0%-CF `base_v12_s1`), beats 4-teacher Wave 2A on sealed `Spotify MPD` with 0%-CF `base_v12_s1` (while adding strong cross-platform LB-CF transfer with `base_v12_s2`), improves unseen-artist local NDCG@20 by `+69.6%` on read-only personal `library.db` (with below-chance `0.3900` chrono AUC noted), and beats `Tidal v2` / `Deezer` / `YTM` / `EASE^R` on `99.89%`-unseen `ug1k` Ultra-Underground (`5-40`, `0.11%` MBID alias overlap).
2. **Exact Bottleneck Identified for Closing the Remaining 23%-33% Gap vs 4-Teacher Wave 2A on `bench_p6` & `ug1k` Cold**:
   - Stage 1 ran 8,000 steps (`~512k` chunk views across `38.3k` tracks), leaving `OMAR-RQ` temporal cosine at `0.1634` (vs `0.6373` CLAP2 / `0.5670` MuLan).
   - Stage 2 ran only `4,000 x 24 = 96k` pair draws (`0.33` epoch over `287k` pairs on `7,769` tracks).
   - Scaling to Wave 3's **106k CC audio pack + scaled ListenBrainz/MPD taste matrices + longer Stage 1/2 budget + Stage 3 `nano`** (`encoder_v2`) directly targets full 4-teacher parity at single-pass speed.
3. **Deferred Scope**: Stage 3 `nano` (`~18M`) distillation was explicitly deferred to Wave 3 (`encoder_v2`) by the user; no Colab sessions were started during local evaluation (`0` extra CUs).
