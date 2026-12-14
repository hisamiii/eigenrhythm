# EigenRhythm Phase 8 Wave 2B Colab GPU Probe Report (#573)

**Run ID:** `wave2b_post530_v2`  
**Branch:** `feat/p8-wave2b-run`  
**Hardware:** Single sniped `NVIDIA A100-SXM4-80GB` (`A100:HM`, `179.4 GB` system RAM, `12` vCPUs, session `-s eigenrhythm-wave2b`)  
**HF Cache Inputs:** `hisamiii/eigenrhythm-cache/wave2b_inputs/` (`1.04 GB`, 12 files) + `phase7_v12/local_pack/*` + `phase7_v12/checkpoints/whiteners_v12.npz`  
**HF Cache Results:** `hisamiii/eigenrhythm-cache/wave2b_probes/wave2b_post530_v2/` (all 6 `probe_*.json` + complete 6-probe `summary/wave2b_summary.json` with corrected `A43` `"kill"`, verified)  
**Frozen Evaluator:** `src/eigenrhythm/bench/eval_harness.py` (all 4 mandatory pre-leaderboard hard gates)

---

## 1. Executive Promote / Kill Decisions for Wave 3 (`#550` `encoder_v2`)

| Probe ID | Candidate / Component | Raw JSON Verdict | Wave 3 Decision | Primary Evidence (Held-Out, Zero Leakage) |
|---|---|---:|---:|---|
| `A07_mert_v2_clap2_ep_alf` | `m-a-p/MERT-v2-30s` + `EP`/`ALF` vs `MERT-v1-330M` (50/50 blend, `blend_weight=0.5`) | `promote` | **PROMOTE** | `p6` NDCG@20 `+0.02652` (`0.10634` blended vs `0.07983`; standalone plain `MERT-v2-30s` scored `0.11433`), `elec`/`jazz` AUC `+0.01215`, `MTT` top-50 ROC-AUC `+0.02027` (`0.86820` vs `0.84793`); all 4 hard gates PASS |
| `A07_mert_v2_clap2_ep_alf` | `m-a-p/MERT-v2-FullSong` + `EP`/`ALF` vs `MERT-v1-330M` (`blend_weight=0.5`) | `promote` | **PROMOTE (secondary)** | `p6` NDCG@20 `+0.01785`, `MTT` ROC-AUC `+0.01762`; beats `MERT-v1` cleanly but trails `MERT-v2-30s` on 30s clips (`+0.01785` vs `+0.02652`) |
| `A07_mert_v2_clap2_ep_alf` | `CLAP2-L` mid-layers `[7,8,9,10]` (of 12-layer NaFlexViT) + `EP`/`ALF` vs final pooled (`blend_weight=0.5`) | `promote` | **PROMOTE** | `p6` NDCG@20 `+0.01097` (`0.10189` vs `0.09093`), `p6` AUC `+0.02353`, `MTT` ROC-AUC `+0.01839` (`0.87987` vs `0.86148`), `ug1k` AUC `+0.00265` / NDCG@20 `-0.00076`; all gates PASS |
| `A07_mert_v2_clap2_ep_alf` | Isolated `EP`/`ALF` pooling vs plain mean-pooled `MERT-v2-30s` (`blend_weight=0.5`) | n/a (ablation) | **KEEP FOR MULTI-LAYER FUSION** | `p6` macro AUC `+0.00185` (`0.64255` vs `0.64070`), `p6` NDCG@20 `-0.00184` (`0.11249` vs `0.11433` standalone plain); plain `MERT-v2-30s` weights drive `68%` (`+0.01312/+0.01937`) of the `p6` AUC gain over `MERT-v1` while `EP`/`ALF` is essential for `CLAP2-L` mid-layer extraction |
| `A31_A46_sep_vocal_teachers` | **A46:** `Mel-Band-Roformer` (`ep_3005_sdr_11.4360`) vs `htdemucs_ft` | `kill` | **KILL (latency)** | Cut instrumental vocal bleed by `17.37 dB` (`-70.434 dB` vs `-53.066 dB` on 135 instrumental tracks), but `2.213x` slower (`2.775s` vs `1.254s/track`, violating `<= 1.50x` cap). Historical downstream AUC/NDCG deltas are non-comparable due to asymmetric track gating (see Section 3.2); kill rests on latency |
| `A31_A46_sep_vocal_teachers` | **A46:** `SCNet-XL` | `kill` | **KILL / SKIP** | `scnet_xl_ihf.ckpt` not present in `audio-separator` `0.49.1` supported checkpoints |
| `A31_A46_sep_vocal_teachers` | **A31:** Vocal-gated `WEALY` (`whisper-medium`) + `Qwen3-ASR-1.7B` + `Cohere Transcribe 2.0` | `kill` | **KILL** | Both `WEALY` (`-0.00545` AUC, `-0.01873` `ug1k 41-500` NDCG@20) and `Qwen3-ASR-1.7B` (`-0.00264` AUC, `-0.01179` `ug1k 41-500` NDCG@20, `hiphop_rap -0.00192`, `p6 hiphop_rnb +0.00384`) failed Gate 3; `Cohere Transcribe 2.0` gracefully skipped (`transformers 5.24.1` lacks `cohere_asr_v2`) |
| `A12_looped_conformer_loopcd` | Middle-Block Looped Conformer (`2+3x2+2`) + `LoopCD` vs 10L `nano` | `kill` | **KILL** | `val_cos +0.00195` (`< +0.005`; `mulan +0.00658`, `cf -0.00175`, `clap2 +0.00102`), `MTT -0.00272`, `p6 -0.01490`, `wall_ratio 1.014x`, `param_ratio 0.809x`; failed Gate 3 |
| `A15_attnres_diffv2_mamba3` | `DIFF V2` noise-cancelling RoPE attention | `promote` | **PROMOTE** | `val_cos +0.00869` (`0.49937` vs `0.49068`, >2x threshold; beats baseline on ALL 3 heads: `mulan +0.00139`, `cf +0.00257`, `clap2 +0.02211`), `p6` NDCG@20 `+0.00153`, `MTT` ROC-AUC `-0.00825`, `wall_ratio 1.226x <= 1.25x`, `param_ratio 1.093x`; all gates PASS |
| `A15_attnres_diffv2_mamba3` | `Block AttnRes` (5 blocks of 2L) | `kill` | **KILL** | `val_cos +0.00313` (below `+0.004` threshold; `clap2 +0.00707`), `MTT -0.00006`, `p6 -0.00208`, `wall_ratio 1.091x`; failed Gate 3 |
| `A15_attnres_diffv2_mamba3` | `Mamba-3` (`pytorch_chunk_parallel_fallback`) | `kill` | **KILL** | `val_cos -0.00664`, `MTT -0.00925`, `p6 -0.00599`, `wall_ratio 1.472x > 1.25x`; `mamba_ssm` CUDA kernel absent |
| `A43_32khz_dualres_stft` | `DualResStereo32kFrontend` (`32 kHz`) vs `24 kHz` `nano` on real `44.1 kHz` stereo | `kill` (`promote` raw)* | **KILL (Gate 3 fail)** | Mono-safety passed (`mono_mid_cos = 1.000000`, `mono_spatial_max = 0.0`) and `wall_ratio = 1.069x`, **but primary stereo `val_cos` dropped `-0.03053` (`0.75853` vs `0.78906`, failing Gate 3) and `MTT` dropped `-0.02941`**. Historical `p6` `+0.01440` triggered the pre-fix OR rule (and included untrained `cf_head` + 3 `p6` holdout artists in `a43_stereo44k` train; see Section 3.3). Corrected to `"kill"` in `wave2b_summary.json` and code. |
| `A47_5x12s_aggnet` | `5x12s` multi-crop + `AggNet` vs `1x30s` `nano` (real concatenated 30s audio) | `kill` | **KILL** | `val_cos +0.00161` (`< +0.004`; `cf +0.00682`, `mulan +0.00237`, `clap2 -0.00438`), `MTT +0.00194`, `p6 -0.00470`, `wall_ratio 1.658x <= 2.80x`; `z_core` preview-vs-full domain-leakage gate PASSED (`AUC = 0.51457 <= 0.58`, `n = 128`), but failed Gate 3 on lift |

**Locked Wave 3 (`#550` `encoder_v2`) Recipe from Wave 2B:**
1. **Teachers:** Promote **`m-a-p/MERT-v2-30s`** (replacing `MERT-v1-330M`, huge `+0.0265` p6 NDCG@20 and `+0.0203` MTT AUC lift) and **`CLAP2-L` mid-layers `[7, 8, 9, 10]` + `EP`/`ALF`** (replacing final-layer-only CLAP2 pooling, `+0.0110` p6 NDCG@20 and `+0.0184` MTT AUC lift). Keep `htdemucs_ft` as separator and drop ASR vocal/lyric teachers (`WEALY`, `Qwen3-ASR-1.7B`).
2. **Backbone & Frontend:** Promote **`DIFF V2` RoPE attention** (`+0.00869` val cosine across all 3 heads at `1.226x` wall-clock). Keep unshared 10-layer Conformer (`A12` killed), standard residual stream (`Block AttnRes` & `Mamba-3` killed), `24 kHz` `StereoMultiResFrontend` (`A43` killed on `-0.0305` val cosine regression), and single-window distillation (`A47` killed on insufficient lift despite clean `0.515` domain-leakage AUC).

---

## 2. Phase 1 Local CPU Pre-Flight & Schema Alignment Audit

Before allocating any Colab GPU, Phase 1 audited `hisamiii/eigenrhythm-cache` (`phase7_v12/`) and all upstream teacher checkpoints on local CPU (`nice -n 19`, strictly `mode=ro` on `corpus.sqlite` and `library.db`), catching and fixing six critical live-Colab mismatches before burning CUs:

1. **HF `phase7_v12/local_pack/` actual schema:** `bench_teachers_core.npz` has no `keys` array (row mapping lives in `bench_train_manifest.json`), stems file is `bench_omar_stems_w.npy` (not `bench_omar_stems.npy`), `stage2_cf_targets.npz` uses `svd_256`/`svd_64`/`track_artist_id` (not `cf`), `whiteners_v12.npz` lives under `phase7_v12/checkpoints/` with `clap2_comp` + `clap2_inv`, and audio lives inside `bench_audio_00..09.tar`.
2. **Upstream teacher architectures:** Verified `laion/clap2-large-audioxl-s1B` is a **12-layer** NaFlexViT (`audio.encoder.vit.blocks`, `nn.Sequential` of 12 `EvaBlock`s, not 24 layers), `m-a-p/MERT-v2` expects unstandardized float32 waveforms and returns 24 block states directly, `MERT-v1-330M` returns `hidden_states=None` on `transformers 5.24.1` (requiring forward hooks on `mdl.encoder.layers`), and `Qwen/Qwen3-ASR-1.7B` stores pretrained weights under `thinker.audio_tower.*` (397 tensors loaded cleanly into `Qwen3ASRForConditionalGeneration.model.audio_tower` with `missing=[]`).
3. **Zero-leakage probe input packs uploaded to `hisamiii/eigenrhythm-cache/wave2b_inputs/` (`1.04 GB`, built by `scripts/build_wave2b_inputs.py`):**
   - `a07_labels.npz` + audio tars: `bench_p6` (`1,000` tracks: `600` train from `p7` artists / `400` strictly artist-disjoint `p6_holdout` eval, `245` users, 30s concatenated chunks), `ug1k` (`960` tracks: `626` train / `334` artist-disjoint eval, `400` users), `MTT` (`1,500` clips strictly respecting official `12/1/3` folder split: `1,000` train `0..b` / `500` test `d..f`, all `50/50` tags active, 0 folder overlap).
   - `a31_a46_labels.npz` + `a31_a46_audio.tar`: `480` tracks (`300` `ug1k` `41-500` ultra-underground across 6 macro-genres + `180` `p6` across `hiphop_rnb`, `electronic`, `pop` with ground-truth `stem_active[:, 3]` vocals prior; `327` train / `153` artist-disjoint eval, `400` users, real `mulan || clap2_l` `1472-d` `base_emb`). Post-run code audit fixed `scripts/build_wave2b_inputs.py` to hash bare normalized artist names (removing `ug::`/`p6::` prefixes) so shared artists across `ug1k` and `p6` can never split across train/eval.
   - `a43_stereo44k/`: `1,200` genuine `44.1 kHz` stereo 30s previews (`997` train / `203` artist-disjoint val across `865` artists) paired with real `mulan`, `omar_temporal`, `omar_stems`, `stem_active`, `dynamics` teachers. Disclosure: the historical uploaded `a43_stereo44k` train split contained 3 artists overlapping `bench_p6` holdout eval (`dr peacock`, `kenshi yonezu`, `soulfly`); `scripts/build_wave2b_inputs.py` has since been fixed to exclude all `bench_p6` holdout artists from `a43_stereo44k`.
4. **RAM audio preload cache:** Pre-decoding audio once into compact `int16` RAM (`5.59 GB` for `phase7_v12` 15s, `11.19 GB` for `A47` 30s, `2.3 GB` for `a43_stereo44k`) lifted `A100:HM` throughput ~20x (`~195 ms/step`, ~6.5 min per 2,000-step `nano` run vs ~18 min CPU-bound resampling).

---

## 3. Detailed Per-Probe Metrics & All 4 Hard-Gate Results

### 3.1 `A07_mert_v2_clap2_ep_alf` (`PROMOTE`)

- **Gate 1 (`assert_zero_leakage`):** PASS (`max_abs_diff = 0.0 <= 1e-5` across all 8 sub-evaluations)
- **Gate 2 (`assert_depth_variance_flat`):** PASS (`ratio = 0.95164 <= 1.05`, `std_d0 = 0.06273`, `std_d_high = 0.05970`, `high_depth_min = 2` on held-out `p6` pool)
- **Gate 3 (`assert_beats_placebo_and_null`):** PASS for `MERT-v2-30s` (`+0.01938` AUC, `null = 0.49311`), `MERT-v2-FullSong` (`+0.01590` AUC, `null = 0.50095`), and `CLAP2-L` mid-layers (`+0.02353` AUC, `null = 0.51003`)
- **Gate 4 (`assert_neural_health`):** PASS (`EP` `dead = 0.0`, `ALF` `dead = 0.0`)
- **Evaluation blend disclosure:** All `A07` `MERT-v2` and `CLAP2-L` mid-layer candidate rows below were scored as 50/50 linear score blends (`blend_weight=0.5`, now an explicit parameter in `run_probe_a07`) with their respective baselines (`MERT-v1-330M` or final-layer `CLAP2-L`). In the isolated `EP/ALF` ablation, standalone plain mean-pooled `MERT-v2-30s` scored `0.11433` `p6` NDCG@20 (`0.64070` macro AUC, driving `68%` = `+0.01312/+0.01937` of the `MERT-v2` AUC lift over `MERT-v1`), compared to `0.10634` for `MERT-v2-30s + EP/ALF` blended 50/50 with `MERT-v1` and `0.11249` when blended 50/50 with plain `MERT-v2-30s`.

| Candidate vs Baseline | Benchmark | Baseline | Candidate | Delta | Threshold | Status |
|---|---|---:|---:|---:|---:|---|
| `MERT-v2-30s + EP/ALF` vs `MERT-v1-330M` | `bench_p6` Pure-Audio NDCG@20 | `0.07983` | `0.10634` | **`+0.02652`** | `>= +0.005` | **PASS** |
| `MERT-v2-30s + EP/ALF` vs `MERT-v1-330M` | `bench_p6` Macro AUC | `0.62758` | `0.64696` | **`+0.01937`** | (Gate 3) | **PASS** |
| `MERT-v2-30s + EP/ALF` vs `MERT-v1-330M` | `bench_p6` `electronic`/`jazz` AUC | - | - | **`+0.01215`** | `>= +0.010` | **PASS** |
| `MERT-v2-30s + EP/ALF` vs `MERT-v1-330M` | `MTT` Top-50 ROC-AUC | `0.84793` | `0.86820` | **`+0.02027`** | `>= +0.005` | **PASS** |
| `MERT-v2-FullSong + EP/ALF` vs `MERT-v1-330M` | `bench_p6` Pure-Audio NDCG@20 | `0.07983` | `0.09768` | **`+0.01785`** | `>= +0.005` | **PASS** |
| `MERT-v2-FullSong + EP/ALF` vs `MERT-v1-330M` | `MTT` Top-50 ROC-AUC | `0.84793` | `0.86555` | **`+0.01762`** | `>= +0.005` | **PASS** |
| `EP/ALF` vs plain mean `MERT-v2-30s` (isolated) | `bench_p6` Macro AUC / NDCG@20 | `0.64070` / `0.11433` | `0.64255` / `0.11249` | `+0.00185` / `-0.00184` | diagnostic | Mixed |
| `CLAP2-L` layers `[7,8,9,10]` + `EP/ALF` vs final | `bench_p6` Pure-Audio NDCG@20 | `0.09093` | `0.10189` | **`+0.01097`** | `>= +0.004` | **PASS** |
| `CLAP2-L` layers `[7,8,9,10]` + `EP/ALF` vs final | `bench_p6` Macro AUC | `0.58319` | `0.60672` | **`+0.02353`** | (Gate 3) | **PASS** |
| `CLAP2-L` layers `[7,8,9,10]` + `EP/ALF` vs final | `ug1k` Macro AUC / NDCG@20 | `0.83688` / `0.19680` | `0.83954` / `0.19604` | `+0.00265` / `-0.00076` | `>= +0.004` | Flat |
| `CLAP2-L` layers `[7,8,9,10]` + `EP/ALF` vs final | `MTT` Top-50 ROC-AUC | `0.86148` | `0.87987` | **`+0.01839`** | `>= +0.004` | **PASS** |

### 3.2 `A31_A46_sep_vocal_teachers` (`KILL`)

- **Gate 1 (`assert_zero_leakage`):** PASS (`max_abs_diff = 0.0` for both A46 and A31)
- **Gate 3 (`assert_beats_placebo_and_null`):** A46 (`Mel-Band-Roformer`) PASS (`+0.00519` AUC, `null = 0.50307`); A31 FAIL (`0.79782 <= 0.80046`, `null = 0.50477`)

**A46 Separator Benchmark (480 uniform 15.0s 44.1 kHz stereo WAVs; 135 instrumental tracks `< 0.10` vocal activity):**

> **Asymmetric gating disclosure:** In the historical Colab run, `htdemucs` downstream embeddings were extracted only on the `299/480` vocal-active tracks (`vocal > 0.30`, zeroing the other 181 rows) whereas `melroformer` was embedded on all `480/480` tracks. Consequently, the historical downstream AUC/NDCG deltas below are non-comparable across separators; the **KILL** verdict rests cleanly on throughput (`2.213x > 1.50x`), while the instrumental vocal-bleed improvement (`-70.434 dB` vs `-53.066 dB`, `17.37 dB` reduction) remains valid. `scripts/wave2b_remote_worker.py` has been fixed (`_build_separator_and_wealy_embeddings`) so both separators embed identical full-set track indices.

| Separator | Checkpoint | Vocal Bleed (dB) | Sec / Track | Ratio vs HTDemucs | Historical Downstream AUC Delta (non-comparable) | Historical `electronic` AUC Delta (non-comparable) | Historical `ug1k` NDCG@20 Delta (non-comparable) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `HTDemucs` (baseline) | `htdemucs_ft` | `-53.066` | `1.2537` | `1.000x` | `-0.00545` (`299/480`) | `-0.01944` (`299/480`) | `-0.01873` (`299/480`) | Baseline |
| `Mel-Band-Roformer` | `model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt` | **`-70.434`** | `2.7746` | **`2.213x`** (`>1.50x`) | `+0.00519` (`480/480`) | `+0.01237` (`480/480`) | `-0.01329` (`480/480`) | **KILL (throughput)** |
| `SCNet-XL` | `scnet_xl_ihf.ckpt` | n/a | n/a | n/a | n/a | n/a | n/a | **KILL / SKIP (unsupported)** |

**A31 Vocal-Gated (`vocal > 0.30`, `299/480` active tracks) ASR Teachers:**

> **Selection hygiene disclosure:** In the historical Colab run, `best_model = Qwen3_ASR_1_7B` was selected on held-out eval (`delta_auc + delta_ndcg20`); both `WEALY` and `Qwen3-ASR-1.7B` failed Gate 3 regardless, so the **KILL** verdict is unchanged. `scripts/wave2b_remote_worker.py` has been fixed to select `best_model` strictly on an internal train-only split (`_select_best_a31_model_train_only`) and renamed the `hiphop_rnb` AUC delta key from `a31_p6_hiphop_rnb_ndcg20` to `a31_p6_hiphop_rnb_auc`.

| Teacher | Overall AUC Delta | `ug1k 41-500` NDCG@20 | `hiphop_rap` | `indie` | `folk` | `metal` | `p6 hiphop_rnb` | `electronic` / `jazz` Guard | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `WEALY` (`openai/whisper-medium`) | `-0.00545` | `-0.01873` | `+0.00704` | `+0.00730` | `+0.00123` | `+0.02886` | `-0.01857` | `+0.02652` / `+0.00903` | **KILL (Gate 3)** |
| `Qwen3-ASR-1.7B` (`397` audio_tower tensors) | `-0.00264` | `-0.01179` | `-0.00192` | `-0.00319` | `+0.00206` | `+0.01407` | `+0.00384` | `0.00000` / `-0.00196` | **KILL (Gate 3)** |
| `Cohere Transcribe 2.0` | skipped | skipped | - | - | - | - | - | - | **SKIP (`transformers` lacks `cohere_asr_v2`)** |

### 3.3 2,000-Step `nano` Micro-Ablations (`A12`, `A15`, `A43`, `A47`)

All `A12`, `A15`, and `A47` runs trained on identical artist-disjoint `phase7_v12/local_pack` splits (`seed = 7`, `steps = 2000`, `bf16`, `0` ignored params, all 10 teacher targets active); `A43` trained on identical artist-disjoint `a43_stereo44k` splits (`44.1 kHz` genuine stereo, `20` optional absent-head params ignored for missing `cf`/`clap2`/`mert` targets).

> **`A43` historical eval disclosures:** (1) Historical `A43` downstream `p6`/`MTT` embeddings concatenated the untrained `256-d` `cf_head` alongside the trained `512-d` `mulan_emb` (fixed in `scripts/wave2b_remote_worker.py` via `_select_trained_serving_emb` to include only trained heads). (2) Historical `a43_stereo44k` train split contained 3 artists overlapping `bench_p6` holdout eval (`dr peacock`, `kenshi yonezu`, `soulfly`; fixed in `scripts/build_wave2b_inputs.py` to exclude all `p6` holdout artists). (3) Historical raw `probe_A43_32khz_dualres_stft.json` emitted `"promote"` via an OR rule on `p6` despite failing Gate 3 (`val_cos -0.03053`); `scripts/wave2b_remote_worker.py` now enforces strict Gate 3 precedence and rebuilt `wave2b_summary.json` records `A43` as `"kill"`.

| Probe / Variant | Params (Ratio) | Wall s (Ratio) | Val Cos (Delta) | By-Head (`mulan` / `cf` / `clap2`) | `MTT` AUC Delta | `p6` NDCG@20 Delta | Gate 1 / Gate 3 / Gate 4 | Extra Gate | Decision |
|---|---:|---:|---:|---|---:|---:|---|---|---|
| `base_15s` (`EigenRhythmEncoderV1`) | `22.39M` (`1.000x`) | `388.6s` (`1.000x`) | `0.49068` | `0.8307` / `0.3076` / `0.3337` | baseline | baseline | PASS / - / `0.011%` dead | - | Baseline |
| `A12` Looped Conformer + `LoopCD` | `18.13M` (`0.809x`) | `393.9s` (`1.014x`) | `0.49263` (`+0.00195`) | `0.8373` / `0.3059` / `0.3347` | `-0.00272` | `-0.01490` | PASS / FAIL / `0.017%` dead | - | **KILL** |
| `A15` `block_attnres` | `22.80M` (`1.018x`) | `424.0s` (`1.091x`) | `0.49381` (`+0.00313`) | `0.8330` / `0.3076` / `0.3408` | `-0.00006` | `-0.00208` | PASS / FAIL / `0.009%` dead | - | **KILL** |
| `A15` **`diff_v2`** | `24.46M` (`1.093x`) | `476.5s` (`1.226x`) | **`0.49937` (`+0.00869`)** | **`0.8321` / `0.3102` / `0.3558`** | `-0.00825` | **`+0.00153`** | **PASS / PASS / `0.008%` dead** | - | **PROMOTE** |
| `A15` `mamba3` (PyTorch fallback) | `24.42M` (`1.091x`) | `571.8s` (`1.472x`) | `0.48404` (`-0.00664`) | `0.8192` / `0.3028` / `0.3301` | `-0.00925` | `-0.00599` | PASS / FAIL / `0.010%` dead | no CUDA kernel | **KILL** |
| `A43` `base_24k` on `a43_stereo44k` | `22.39M` (`1.000x`) | `331.8s` (`1.000x`) | `0.78906` | `0.7891` / - / - | baseline | baseline | PASS / - / `0.008%` dead | `44.1 kHz` | Baseline |
| `A43` `32kHz DualResStereo` | `22.52M` (`1.006x`) | `354.7s` (`1.069x`) | `0.75853` (`-0.03053`) | `0.7585` / - / - | `-0.02941` | `+0.01440` | PASS / **FAIL** / `0.006%` dead | mono cos `1.000000`, leak `0.0` | **KILL (Gate 3)** |
| `A47` `base_1x30s` (real 30s) | `22.39M` (`1.000x`) | `430.1s` (`1.000x`) | `0.46184` | `0.8053` / `0.2962` / `0.2840` | baseline | baseline | PASS / - / `0.010%` dead | - | Baseline |
| `A47` `5x12s` + `AggNet` | `23.56M` (`1.052x`) | `713.2s` (`1.658x`) | `0.46345` (`+0.00161`) | `0.8077` / `0.3030` / `0.2796` | `+0.00194` | `-0.00470` | PASS / FAIL / `0.004%` dead | `z_core` leak AUC `0.5146 <= 0.58` (`n=128`) | **KILL** |

---

## 4. Exact Colab CU Accounting & VM Hygiene

| Event | Timestamp (Local) | `colab usage` Balance | Active Rate | Active Sessions |
|---|---|---:|---:|---|
| Pre-launch baseline (before snipe) | `2026-12-14 08:58:19` | `2254.78 CU` | `9.59 CU/hr` | `1` (`[?] A100` foreign session) |
| Sniped `A100:HM` (`gpu-a100-hm-ass1c0-246y38d5v8fpy`) | `2026-12-14 09:33:10` | `2249.17 CU` | `22.69 CU/hr` | `2` (`eigenrhythm-wave2b` + `[?] A100`) |
| Re-attach warm VM (`wave2b_post530_v2`, 5 remaining probes) | `2026-12-14 11:23:49` | `2208.68 CU` | `22.69 CU/hr` | `2` (`eigenrhythm-wave2b` + `[?] A100`) |
| Clean stop (`colab stop -s eigenrhythm-wave2b`) | `2026-12-14 12:47:20` | `2176.51 CU` | `9.59 CU/hr` | `1` (`[?] A100` untouched) |

- **Session `eigenrhythm-wave2b` active duration:** `3.236 hours` (`09:33:10` to `12:47:20`) on `A100:HM` at **`13.10 CU/hr`** (`22.69 - 9.59`).
- **Estimated `eigenrhythm-wave2b` CU spent:** **`42.39 CU`** (`3.236h * 13.10 CU/hr`).
- **Total shared-account CU delta (`08:58:19` to `12:47:20`, `3.82h`):** `78.27 CU` (`2254.78 -> 2176.51`), of which `~35.88 CU` remainder (`3.82h * 9.59 CU/hr = 36.60 CU` before billing-tick rounding) was consumed by the concurrent foreign `[?] A100` session.
- **VM hygiene:** Zero `L4`/`T4` sessions allocated, zero `colab stop --all` calls, `[?] A100` untouched throughout, and `eigenrhythm-wave2b` terminated cleanly immediately after verifying all 7 JSON files locally and on HuggingFace.
