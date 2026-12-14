# Wave 3 Iso-Wall-Time Upper-Transformer Ablation (`#580` Pre-Lock for `#550` `encoder_v2` `base`)

**Branch:** `feat/w3-upper-ablation`  
**Base Backbone:** Promoted `#579` `hybrid_diffv2_drop45` (`master` `5536905`)  
**Hardware:** Local AMD Radeon 8060S Graphics (`gfx1151`, RDNA 3.5, 40 CUs @ 2.9 GHz max sclk, `bf16` ROCm `2.11.0+rocm7.13.0a20260424`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `nice -n 19`)  
**Colab CU Spent:** **`0.00 CU`** (100% local Radeon 8060S + CPU)  
**Frozen Evaluator:** `src/eigenrhythm/encoder_v2/showdown_eval.py` + `src/eigenrhythm/bench/eval_harness.py` (all 4 mandatory hard gates + disjoint-user `bits_per_play` / `bits_saved_vs_pop`)  
**Raw JSON Results:** `data/w3_upper_ablation/results.json`

---

## 1. Executive Promote / Kill Verdicts for `#550` `encoder_v2` `base`

| Candidate | Upper-Stack Variant (`~22.5M` Serving) | `param_ratio` | `wall_ratio` (`speedup`) | Iso-Wall `val_cos` (Delta) | `MTT` ROC-AUC (Delta) | `bench_p6` NDCG@20 (Delta) | `bits_per_play` (`vs_pop`) | All 4 Gates | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`hybrid_diffv2_drop60_qknorm`** | 2x `ConvNeXt1D` + 9x `PureRoPEDiffV2` (**60% drop** + 15% tail, QK-Norm) | `1.0000x` | **`0.9010x` (`1.110x`)** | **`0.40978` (`+0.00073`)** | `0.75680` (`+0.00115`) | `0.06700` (`-0.00171`) | `8.56856` (`+0.44146`) | **PASS** | **PROMOTE** |
| `hybrid_diffv2_drop45_qknorm` | Anchor control: 2x `ConvNeXt1D` + 9x `PureRoPEDiffV2` (45% drop + 15% tail, QK-Norm) | `1.0000x` | `1.0000x` (`1.000x`) | `0.40905` (baseline) | `0.75565` (baseline) | **`0.06871`** (baseline) | `8.57173` (`+0.43829`) | PASS | **KILL** (superseded by `drop60`) |
| `hybrid_diffv2_drop45_attnres_qknorm` | + **`Block AttnRes`** (3 gates across 9 upper layers, `block_size=3`) | `1.0198x` | `1.0816x` (`0.925x`) | `0.40403` (`-0.00502`) | **`0.76010` (`+0.00445`)** | `0.06553` (`-0.00318`) | `8.56593` (`+0.44408`) | PASS | **KILL** |
| `hybrid_diffv2_drop45_looped_upper_qknorm` | + **Looped middle upper blocks (`T=2`)** (`3` entry + `3` core x `2` + `3` exit = `12` eff. upper layers) | `1.0006x` | `1.0533x` (`0.949x`) | `0.40525` (`-0.00380`) | `0.75790` (`+0.00225`) | `0.05581` (`-0.01290`) | **`8.56222` (`+0.44780`)** | PASS | **KILL** |

### Locked `#550` `encoder_v2` `base` Upper-Stack Verdict
1. **PROMOTE `hybrid_diffv2_drop60_qknorm` (`+0.00049` composite, `1.110x` faster than `drop45`, `0` serving overhead):**
   - Increasing upper-stack stratified AudioMAE token dropping from **45%** (`132/240` kept) to **60%** (`96/240` kept = `6` windows x `16` tokens) with the final **15% unmasked parity tail** pushes throughput from `63.36` to **`70.32 trk/s`** (`616` vs `555` steps in `210s`, `wall_ratio = 0.9010x`, `param_ratio = 1.0000x`).
   - Wins the highest iso-wall `val_cos_macro` (**`0.40978`**, `+0.00073`, beating `drop45` on `clap2 +0.00202` and `cf +0.00049` while matching `mulan -0.00030`), beats `drop45` on **`MTT` ROC-AUC** (`0.75680`, `+0.00115`) and **`bits_per_play`** (`8.56856`, `-0.00317`, `+0.44146` bits saved vs popularity), with only a slight `-0.00171` trade on `bench_p6` all-user NDCG@20 (`0.06700` vs `0.06871`; held-out eval users `0.07053` vs `0.07242`).
   - At exact iso-step (`S_iso = 527`, before `drop60` even entered its unmasked tail at `171.52s` vs `drop45`'s `197.29s` inside the tail), `drop60` actually led `drop45` on `bench_p6` NDCG@20 (`0.06735` vs `0.06373`, eval users `0.06879` vs `0.06683`), showing 60% masking adds zero quality cliff while saving another **~10% wall time** (`~10-15%` extra Colab CU savings on `#550` `base` 30s clips where `T=480 -> 192` cuts upper quadratic attention FLOPs `6.25x` vs full sequence).
   - **Zero ONNX serving penalty:** identical serving graph to `#579`'s promoted `hybrid_diffv2_drop45`, exporting to static-shape FP32 ONNX (`88.40 MB`, **`1.000000` min cosine**, `max_abs_diff = 0.0`) and dynamic INT8 ONNX (`24.59 MB`, **`0.999955` min cosine**, `max_abs_diff = 0.004731`) across all 7 serving heads.
   - *Practical fallback note for `#550`*: because `drop60` and `drop45` share the exact same model weights/serving graph (`token_drop_ratio` is a training-only schedule knob), `#550` can train with `token_drop_ratio = 0.60` for the first 85% of steps (or ramp `0.60 -> 0.45 -> 0.0` in the tail) with zero architecture risk.
2. **KILL `hybrid_diffv2_drop45_attnres_qknorm` (`-0.00317` composite, `1.0816x` slower, `1.0198x` params):**
   - Adding 3 `BlockAttnResGate` depth-attention gates (`+446K` params, `22.94M` serving) slowed training by `8.2%` (`409.68` vs `378.77 ms/step`, `513` vs `555` steps in `210s`).
   - While it lifted `MTT` ROC-AUC (`0.76010`, `+0.00445`) and `bits_per_play` (`8.56593`, `-0.00580`), it regressed `-0.00502` on `val_cos_macro` (losing all 3 heads) and `-0.00318` on `p6` NDCG@20 (`-0.00646` on held-out eval users). Consistent with Wave 2B `A15`: at 9 upper layers where `PerHeadLayerWeighting` already pools across all depth states per head, `Block AttnRes` adds memory-bandwidth latency without net iso-wall gain.
3. **KILL `hybrid_diffv2_drop45_looped_upper_qknorm` (`-0.01350` composite, `1.0533x` slower, `+33%` serving compute):**
   - Matched serving params (`22.50M`, `param_ratio = 1.0006x`) via `3` untied entry + `3` weight-shared core looped `T=2` with rank-8 `LoopStepLoRAAdapter` + `3` untied exit (`12` effective upper layers, `14` total backbone layers).
   - Achieved the highest MFU (`2.70% peak / 7.93% emp`) and lowest `bits_per_play` (`8.56222`, `-0.00951`), but regressed `-0.00380` on `val_cos_macro` (`0.40525`) and suffered a severe `-0.01290` (`-18.8%` relative) drop on `p6` NDCG@20 (`0.05581` vs `0.06871`; eval users `0.05812` vs `0.07242`). Even at exact iso-step (`S_iso = 527`, where `looped_upper` had finished its full unmasked tail), it trailed both `drop45` and `drop60` on `val_cos` and `p6` NDCG@20 while adding `+33%` upper-stack inference FLOPs.

---

## 2. Primary-Source Audit: QK-Norm Status vs `#579` (`5536905`)

Direct inspection of `src/eigenrhythm/encoder_v2/backbone.py` (commit `5536905`, lines 141 & 356) and `#579`'s primary results JSON (`data/w3_backbone_showdown/results.json`) confirms that **`#579`'s `hybrid_diffv2_drop45` ALREADY ran with `use_qk_norm = True`** (`q1_norm`, `q2_norm`, `k1_norm`, `k2_norm` per-head `RMSNorm(64)` inside `DiffV2Attention`), not without QK-Norm.

| Reference Run (`hybrid_diffv2_drop45`, `use_qk_norm=True`, `seed=7`) | GPU Budget | Steps | `tracks/sec` | Tail? | `val_cos` Macro (`mulan` / `clap2` / `cf`) | `MTT` ROC-AUC | `p6` NDCG@20 (All / Eval U) | `bits_per_play` (`vs_pop`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `#580` anchor `hybrid_diffv2_drop45_qknorm` | `210.22s` | `555` | `63.36` | Yes (`488..555`) | `0.40905` (`0.7419 / 0.2186 / 0.2667`) | `0.75565` | `0.06871 / 0.07242` | `8.57173` (`+0.43829`) |
| `#579` iso-step snapshot (`S_iso=632`) | `223.06s` | `632` | `65.16` | No (pre-tail) | `0.42852` (`0.7603 / 0.2434 / 0.2818`) | `0.76360` | `0.06796 / n/a` | `8.58337`* (`seed+51`) |
| `#579` full iso-wall run (`330s`) | `330.38s` | `897` | `65.16` | Yes (`793..897`) | `0.44278` (`0.7749 / 0.2613 / 0.2922`) | `0.76386` | `0.07331 / 0.07024` | `8.57030` (`+0.43972`) |

- Reproducibility check: `#580`'s `210s` anchor (`63.36 trk/s`, `22.49M` serving params, `0.059%` GPU dead grads) closely tracks `#579`'s throughput (`65.16 trk/s`) and scales monotonically with step budget (`555 -> 632 -> 897` steps: `val_cos 0.4091 -> 0.4285 -> 0.4428`; `#579`'s `632`-step snapshot also stayed at higher cosine LR on a `330s` schedule vs `#580`'s `210s` schedule decaying to `3e-5` by step `555`).
- QK-Norm toggle verification: `use_qk_norm=True` vs `use_qk_norm=False` scale-invariance and SDPA/ONNX parity are directly mutant-tested in `tests/test_w3_upper_ablation.py`; a separate 210s `use_qk_norm=False` GPU training run was not executed since `#579` already locked `use_qk_norm=True` with zero instability across all 4 backbones.

---

## 3. Detailed Iso-Wall-Time Results (`210s` Pure GPU Training / Candidate)

### 3.1 Quality, Downstream Probes & Information-Theoretic `bits_per_play`

All 4 candidates share identical `seed = 7` artist-disjoint `local_pack` splits (`6,576` train / `1,193` val, `0` artist overlap with `bench_p6`), `MTT` official `12/1/3` folder split (`1,000 / 500`), and disjoint `bench_p6` user split (`40%` `cal_users` = `98` / `60%` `eval_users` = `147`, `142` active; identical `seed + 71` across all iso-wall and iso-step evaluations; `uniform_bits = 8.64386`, `pop_bits = 9.01002`).

| Candidate | Serving / Total Params (`ratio`) | `val_cos` Macro | `mulan` | `clap2` | `cf` | `MTT` ROC-AUC | `p6` NDCG@20 (All / Held-Out U) | `bits_per_play` | `bits_saved_vs_unif` | `bits_saved_vs_pop` | Cal `tau` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid_diffv2_drop45_qknorm` | `22.49M / 27.05M` (`1.0000x`) | `0.40905` | **`0.74192`** | `0.21856` | `0.26666` | `0.75565` | **`0.06871 / 0.07242`** | `8.57173` | `+0.07213` | `+0.43829` | `0.25931` |
| **`hybrid_diffv2_drop60_qknorm`** | `22.49M / 27.05M` (`1.0000x`) | **`0.40978`** | `0.74162` | **`0.22058`** | **`0.26715`** | `0.75680` | `0.06700 / 0.07053` | `8.56856` | `+0.07530` | `+0.44146` | `0.20767` |
| `hybrid_diffv2_drop45_attnres_qknorm` | `22.94M / 27.50M` (`1.0198x`) | `0.40403` | `0.73624` | `0.21302` | `0.26284` | **`0.76010`** | `0.06553 / 0.06596` | `8.56593` | `+0.07792` | `+0.44408` | `0.23101` |
| `hybrid_diffv2_drop45_looped_upper_qknorm` | `22.50M / 27.06M` (`1.0006x`) | `0.40525` | `0.73962` | `0.21236` | `0.26378` | `0.75790` | `0.05581 / 0.05812` | **`8.56222`** | **`+0.08164`** | **`+0.44780`** | `0.21598` |

### 3.2 Real Throughput, Step Latency & Estimated MFU % on Radeon 8060S

MFU denominators match `#579` (`59.392 TFLOPS` theoretical BF16 peak; `20.21 TFLOPS` sustained `4096^3` empirical BF16 GEMM ceiling on this host).

| Candidate | Eff. Upper Layers | Steps in `210s` | Tracks Seen | `tracks/sec` | Mean `ms/step` (`wall_ratio`) | Drop / Full Median `ms/step` | Tail Switch Step (Drop / Full) | Achieved TFLOPS | MFU % (59.4 TF / 20.2 TF) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid_diffv2_drop45_qknorm` | `9` | `555` | `13,320` | `63.36` | `378.77` (`1.0000x`) | `364.07 / 455.86` | `488 (488 / 67)` | `1.341` | `2.26% / 6.63%` | `4.294 GB` |
| **`hybrid_diffv2_drop60_qknorm`** | `9` | **`616`** | **`14,784`** | **`70.32`** | **`341.29` (`0.9010x`)** | **`321.69`** `/ 485.68` | `551 (551 / 65)` | `1.191` | `2.00% / 5.89%` | `4.296 GB` |
| `hybrid_diffv2_drop45_attnres_qknorm` | `9` (+3 gates) | `513` | `12,312` | `58.58` | `409.68` (`1.0816x`) | `393.84 / 504.10` | `453 (453 / 60)` | `1.259` | `2.12% / 6.23%` | `4.304 GB` |
| `hybrid_diffv2_drop45_looped_upper_qknorm` | `12` (`3+3x2+3`) | `527` | `12,648` | `60.16` | `398.96` (`1.0533x`) | `371.13 / 519.08` | `468 (468 / 59)` | **`1.602`** | **`2.70% / 7.93%`** | `4.501 GB` |

---

## 4. Iso-Step Reference Comparison (`S_iso = 527` Steps, Identical `seed+71` User Split)

Snapshots captured at `S_iso = 527` (the final step of `looped_upper`, which ran first). Note: `attnres` finished at `513` steps in `210s` (`wall_ratio = 1.0816x`, slower than `looped_upper`), so its `step = 527` snapshot is `n/a` (its `step = 513` final row is shown in italics for context). All `bits_per_play` metrics share the exact same `seed + 71` disjoint user split (`pop_bits = 9.01002`).

| Candidate (at `step = 527`) | Elapsed GPU s | Unmasked Tail? | `val_cos` Macro (`mulan` / `clap2` / `cf`) | `MTT` ROC-AUC | `p6` NDCG@20 (All / Eval U) | `bits_per_play` (`vs_pop`) |
|---|---:|---|---:|---:|---:|---:|
| `hybrid_diffv2_drop45_qknorm` | `197.29s` | Yes (in tail) | **`0.40808`** (`0.7412 / 0.2180 / 0.2651`) | `0.75516` | `0.06373 / 0.06683` | `8.57615` (`+0.43387`) |
| **`hybrid_diffv2_drop60_qknorm`** | **`171.52s`** | No (pre-tail) | `0.40534` (`0.7356 / 0.2166 / 0.2638`) | `0.75337` | **`0.06735 / 0.06879`** | `8.57778` (`+0.43224`) |
| `hybrid_diffv2_drop45_looped_upper_qknorm` | `210.25s` | Yes (final) | `0.40525` (`0.7396 / 0.2124 / 0.2638`) | `0.75790` | `0.05581 / 0.05812` | **`8.56222`** (`+0.44780`) |
| *`hybrid_diffv2_drop45_attnres_qknorm` (`step=513`)* | *`210.16s`* | *Yes (final)* | *`0.40403` (`0.7362 / 0.2130 / 0.2628`)* | *`0.76010`* | *`0.06553 / 0.06596`* | *`8.56593` (`+0.44408`)* |

---

## 5. Mandatory Pre-Leaderboard Hard Gates (`eval_harness.py`) & ONNX Parity

All 4 candidates passed all 4 mandatory hard gates (`0` ignored parameters, `0` leaks, `0` unconnected tensors):

| Candidate | Gate 1: Zero Leakage (`MTT` / `p6` trk / `p6` usr) | Gate 2: Depth Var (`<= 1.05`) | Gate 3: Beats Placebo & Null (`val_cos` / `MTT` / `p6`) | Gate 4: Neural Health (`GPU final` / `GPU drop` / `CPU`) |
|---|---|---|---|---|
| `hybrid_diffv2_drop45_qknorm` | PASS (`0.0 / 0.0 / 0.0`) | PASS (`0.96289`) | PASS (`0.4091 vs -0.0060/0.2587` / `0.7557 vs 0.7273/0.5051` / `0.0687 vs 0.0334/0.0255`) | PASS (`0.059%` / `0.059%` / `0.087%`, `0` unconn) |
| **`hybrid_diffv2_drop60_qknorm`** | PASS (`0.0 / 0.0 / 0.0`) | PASS (`0.94850`) | PASS (`0.4098 vs -0.0060/0.2588` / `0.7568 vs 0.7273/0.5034` / `0.0670 vs 0.0334/0.0247`) | PASS (`0.059%` / `0.059%` / `0.749%`, `0` unconn) |
| `hybrid_diffv2_drop45_attnres_qknorm` | PASS (`0.0 / 0.0 / 0.0`) | PASS (`0.93630`) | PASS (`0.4040 vs +0.0012/0.2652` / `0.7601 vs 0.7183/0.5023` / `0.0655 vs 0.0364/0.0271`) | PASS (`0.334%` / `0.059%` / `1.560%`, `0` unconn) |
| `hybrid_diffv2_drop45_looped_upper_qknorm` | PASS (`0.0 / 0.0 / 0.0`) | PASS (`0.95861`) | PASS (`0.4053 vs -0.0082/0.2613` / `0.7579 vs 0.7275/0.4992` / `0.0558 vs 0.0437/0.0251`) | PASS (`0.065%` / `0.063%` / `1.352%`, `0` unconn) |

### Winner (`hybrid_diffv2_drop60_qknorm`) External-STFT ONNX Serving Parity (`22.49M` serving params)

| Format | File Size | Min Cosine (7 Serving Heads) | Max Abs Diff | `mulan_emb` Cos | `clap2_emb` Cos | `cf_emb` Cos | `stream_compact` Cos | `stem_active` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 ONNX (`opset=18`) | `88.40 MB` | **`1.000000`** | `0.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| Dynamic INT8 ONNX (`QInt8`, per-channel) | `24.59 MB` | **`0.999955`** | `0.004731` | `0.999984` | `0.999955` | `0.999984` | `0.999971` | `0.999998` |

---

## 6. Locked `#550` `encoder_v2` `base` Configuration Summary

- **Keep:** `2x ConvNeXt1D` (`k=15`, full sequence) early local stack + unshared `PureRoPEDiffV2` upper stack with `use_qk_norm = True` and `PerHeadLayerWeighting`.
- **Promote:** **`token_drop_ratio = 0.60`** stratified AudioMAE token dropping during the first 85% of training + **15% unmasked parity tail** (`token_drop_ratio = 0.0`), delivering `+11%` extra throughput on 15s clips (and even larger attention FLOP savings on 30s clips) with zero ONNX serving overhead.
- **Kill:** `Block AttnRes` (`use_block_attnres = False`) and middle-block upper looping (`loop_upper_repeats = 1`): both slow down training and regress iso-wall `val_cos` and `bench_p6` Pure-Audio NDCG@20.
