# Wave 3 Iso-Wall-Time Backbone Showdown (`#579` Pre-Lock for `#550` `encoder_v2` `base`)

**Branch:** `feat/w3-backbone-showdown`  
**Hardware:** Local AMD Radeon 8060S Graphics (`gfx1151`, RDNA 3.5, 40 CUs @ 2.9 GHz max sclk, `bf16` ROCm `2.11.0+rocm7.13.0a20260424`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `nice -n 19`)  
**Colab CU Spent:** **`0.00 CU`** (100% local Radeon 8060S + CPU)  
**Frozen Evaluator:** `src/eigenrhythm/bench/eval_harness.py` (all 4 mandatory hard gates + zero-leakage `bits_per_play` / `bits_saved_vs_pop`)  
**Raw JSON Results:** `data/w3_backbone_showdown/results.json`

---

## 1. Executive Promote / Kill Verdict for `#550` `encoder_v2` `base`

| Candidate | Architecture (`~22M` Serving / `~27M` Total) | Speedup vs Conformer | Iso-Wall `val_cos` (Delta) | `MTT` ROC-AUC (Delta) | `bench_p6` NDCG@20 (Delta) | `bits_per_play` (`vs_pop`) | All 4 Gates | Decision |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`hybrid_diffv2_drop45`** | 2x `ConvNeXt1D` (`k=15`, full seq) + 9x `PureRoPEDiffV2` (45% AudioMAE drop + 15% unmasked tail) | **`1.420x`** (`65.2 trk/s`) | **`0.44278` (`+0.02576`)** | **`0.76386` (`+0.00455`)** | **`0.07331` (`+0.00806`)** | `8.57030` (`+0.43972`) | **PASS** | **PROMOTE** |
| `pure_rope_diffv2_drop45` | 10x `PureRoPEDiffV2` (45% AudioMAE drop + 15% unmasked tail) | **`1.511x`** (`69.3 trk/s`) | `0.43893` (`+0.02191`) | `0.75602` (`-0.00329`) | `0.07170` (`+0.00645`) | **`8.55640` (`+0.45361`)** | PASS | **KILL** |
| `pure_rope_diffv2_full` | 10x `PureRoPEDiffV2` (full unmasked sequence, no per-layer 1D convs) | `1.075x` (`49.3 trk/s`) | `0.42098` (`+0.00396`) | `0.75960` (`+0.00029`) | `0.06600` (`+0.00075`) | `8.56817` (`+0.44185`) | PASS | **KILL** |
| `conformer_diffv2` | Wave 2B `A15` winner: 8x `RoPEConformerDiffV2` (full sequence) | `1.000x` (`45.9 trk/s`) | `0.41702` (baseline) | `0.75931` (baseline) | `0.06525` (baseline) | `8.59014` (`+0.41987`) | PASS | **KILL** |

### Locked `#550` `encoder_v2` `base` Backbone Recommendation: **PROMOTE `hybrid_diffv2_drop45`**
1. **Dominates iso-wall-time quality across all 3 primary held-out benchmarks**: beats Wave 2B's `conformer_diffv2` by **`+0.02576` macro `val_cos`** (winning every single head: `mulan +0.02076`, `clap2 +0.03187`, `cf +0.02464`), **`+0.00455` `MTT` Top-50 ROC-AUC**, **`+0.00806` (`+12.4%` relative) `bench_p6` Pure-Audio NDCG@20** (`0.07024` vs `0.06488` on strictly held-out 60% eval users), and **`-0.01984` `bits_per_play`** (`+0.43972` bits/play saved vs popularity).
2. **Proves why early local convs matter before AudioMAE token dropping**: `pure_rope_diffv2_drop45` (without early `ConvNeXt1D` blocks) was `6%` faster (`69.3` vs `65.2 trk/s`) and edged out `bits_per_play` (`8.5564` vs `8.5703`), **but regressed `-0.00329` on `MTT` ROC-AUC** (`0.75602` vs `0.75931`) and trailed on `val_cos` (`-0.00385`), `MTT` (`-0.00784`), and `bench_p6` NDCG@20 (`-0.00161` all users / `-0.00601` held-out eval users). Infusing local onset/timbral context via 2 fast `O(T)` `ConvNeXt1D` (`k=15`) blocks *before* dropping 45% of upper-stack tokens recovers and exceeds full-sequence tagging accuracy while keeping a **`1.42x` wall-clock speedup** (`~30%` Colab CU reduction on `#550` `base`).
3. **Also beats `conformer_diffv2` at exact iso-step (`S_iso = 632` steps) in 33% less wall time**: even before entering the final 15% unmasked parity tail (`elapsed = 223.1s` vs `330.6s`), `hybrid_diffv2_drop45` already led `conformer_diffv2` on `val_cos` (`0.42852` vs `0.41702`, `+0.01150`), `MTT` (`0.76360` vs `0.75931`), and `p6` NDCG@20 (`0.06796` vs `0.06525`), showing 45% token dropping acts as both an accelerator and a regularizer. (Iso-step `bits_per_play` `8.58337` vs `8.59014` used different user calibration seeds `seed+51` vs `seed+71`; see Section 4 disclosure.)
4. **Zero ONNX serving penalty**: at serving/eval (`token_drop_ratio = 0.0`), `hybrid_diffv2_drop45` exports cleanly to static-shape external-STFT ONNX with **exact `1.000000` FP32 cosine parity (`88.23 MB`, `max_abs_diff = 0.0`)** and **`0.999914` dynamic INT8 cosine parity (`24.42 MB`, `max_abs_diff = 0.003495`)** across all 7 serving tensors.

---

## 2. Experimental Protocol & Zero-Leakage Hygiene

- **Shared Inputs (zero data duplication)**:
  - Distillation dataset: cached `phase7_v12/local_pack/` (`7,769` tracks, `2,942` artists) + `bench_p6/chunks/` decoded once into `5.594 GB` compact `int16` RAM (`18.17s`), plus `whiteners_v12.npz` for `clap2_l` `960 -> 512` projection.
  - Strictly artist-disjoint split (`seed = 7`): `6,576` train tracks (`2,590` artists) / `1,193` val tracks (`352` artists), verified `0` artist overlap between train and val and `0` artist overlap with `bench_p6` holdout eval (`374` eval artists).
  - Downstream eval sets (`a07_labels.npz`, decoded once into `1.80 GB` RAM in `9.23s`):
    - `MTT`: `1,500` clips strictly respecting official `12/1/3` folder split (`1,000` train `0..b` / `500` test `d..f`, 50 tags, 0 folder overlap).
    - `bench_p6`: `1,000` tracks (`600` train / `400` strictly artist-disjoint `p6_holdout` eval, `245` users, 0 artist overlap with `local_pack`).
- **Matched Iso-Wall-Time Training**:
  - Budget: **`330.0s`** (`5.5 min`) of pure GPU training wall time per candidate (`22.0 min` total GPU training across 4 candidates, `31m 15s` wall time including audio decode, warmups, step-0 placebo, iso-step snapshots, and final extraction).
  - Warmup: 1 forward+backward MIOpen JIT kernel warmup before restoring exact untouched `seed = 7` initial weights (zero JIT compilation penalty inside `train_wall_s`).
  - Optimizer & schedule: `AdamW(lr_max=3e-4, lr_min=3e-5, weight_decay=0.05)`, cosine decay with 5% warmup over wall-time progress, `batch_size = 24`, `bf16` autocast, grad clip `1.0`, all 10 Stage-1+CF distillation targets active (0 untrained heads).
  - AudioMAE token dropping: stratified per-segment 45% random dropping (`K = 6` windows x `40 -> 22` tokens = `132/240` kept) preserving exact original RoPE time positions `pos_ids` for `0..85%` of wall time (`280.5s`), then `token_drop_ratio = 0.0` for the **final 15% unmasked parity tail** (`280.5..330.0s`).
  - Frozen serving embeddings: concatenates only trained serving heads (`L2(mulan_emb) || L2(cf_emb) || L2(clap2_emb)`, `1280-d`), always evaluated on full unmasked `T = 240` sequences.
  - Zero-leakage `bits_per_play` & `bits_saved_vs_pop`: deterministic disjoint user split (`40%` `cal_users` = `98` users / `60%` `eval_users` = `147` users, `142` active with `>=1` train and eval positive). Both scalar temperature `tau` (`calibrate_softmax_temperature`) and smoothed popularity prior `pop_prior` are fit strictly on `cal_users` and scored unchanged on `eval_users` via `compute_bits_per_play_metrics` (`uniform_bits = 8.64386`, `pop_bits = 9.01002`).

---

## 3. Detailed Iso-Wall-Time Results (`330s` Pure GPU Training / Candidate)

### 3.1 Quality, Downstream Probes & Information-Theoretic `bits_per_play`

| Candidate | Serving / Total Params | `val_cos` Macro | `mulan` | `clap2` | `cf` | `MTT` ROC-AUC | `p6` NDCG@20 (All / Held-Out Users) | `bits_per_play` | `bits_saved_vs_uniform` | `bits_saved_vs_pop` | Calibrated `tau` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conformer_diffv2` | `22.10M / 26.66M` | `0.41702` | `0.75409` | `0.22942` | `0.26756` | `0.75931` | `0.06525 / 0.06488` | `8.59014` | `+0.05371` | `+0.41987` | `0.25802` |
| `pure_rope_diffv2_full` | `22.33M / 26.89M` | `0.42098` | `0.75577` | `0.23288` | `0.27428` | `0.75960` | `0.06600 / 0.06856` | `8.56817` | `+0.07569` | `+0.44185` | `0.21057` |
| `pure_rope_diffv2_drop45` | `22.33M / 26.89M` | `0.43893` | `0.76810` | `0.25961` | `0.28907` | `0.75602` | `0.07170 / 0.06423` | **`8.55640`** | **`+0.08745`** | **`+0.45361`** | `0.19592` |
| **`hybrid_diffv2_drop45`** | `22.49M / 27.05M` | **`0.44278`** | **`0.77485`** | **`0.26129`** | **`0.29220`** | **`0.76386`** | **`0.07331 / 0.07024`** | `8.57030` | `+0.07356` | `+0.43972` | `0.17866` |

### 3.2 Real Throughput, Step Latency & Estimated MFU % on Radeon 8060S

MFU denominators (primary-source measured on this host):
- **Theoretical BF16 peak (`59.392 TFLOPS`)**: 40 RDNA 3.5 CUs (`20` WGPs) x 512 BF16 FLOPs/clk/CU x `2.900 GHz` max `pp_dpm_sclk`.
- **Empirical BF16 ceiling (`20.21 TFLOPS`)**: sustained `4096^3` dense BF16 GEMM on this laptop's TDP envelope (`6.80 ms/GEMM`).
- Note on MFU: end-to-end training steps include GPU STFT/Mel/CQT `StereoMultiResFrontend`, small-channel 2D conv stem (`B = 24`), and AdamW updates (`~4.29 GB` peak VRAM), so end-to-end MFU sits at `2.3%-2.9%` theoretical (`6.8%-8.4%` empirical ceiling) on `nano` (`d=384`) and will scale much higher at `encoder_v2 base` (`d=768`, larger GEMMs on A100/H100).

| Candidate | Steps in `330s` | Tracks Seen | `tracks/sec` | Mean `ms/step` | Drop / Full Median `ms/step` | Tail Switch Step (Drop / Full Steps) | Achieved TFLOPS | MFU % (59.4 TF Peak / 20.2 TF Emp) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conformer_diffv2` | `632` | `15,168` | `45.88` | `523.15` | `n/a / 498.86` | `n/a (0 / 632)` | `1.513` | `2.55% / 7.49%` | `4.280 GB` |
| `pure_rope_diffv2_full` | `678` | `16,272` | `49.30` | `486.86` | `n/a / 456.73` | `n/a (0 / 678)` | `1.696` | `2.86% / 8.39%` | `4.290 GB` |
| `pure_rope_diffv2_drop45` | `954` | `22,896` | **`69.32`** | **`346.20`** | `328.10 / 460.76` | `846 (846 / 108)` | `1.381` | `2.33% / 6.83%` | `4.293 GB` |
| **`hybrid_diffv2_drop45`** | `897` | `21,528` | `65.16` | `368.32` | `354.67 / 482.12` | `793 (793 / 104)` | `1.374` | `2.31% / 6.80%` | `4.288 GB` |

---

## 4. Iso-Step Reference Comparison (`S_iso = 632` Steps)

Snapshots captured at exact step `632` (`conformer_diffv2`'s final step) while pausing the training wall timer. Note: for the two `drop45` models, step `632` occurs *prior* to the final 15% unmasked parity tail (`in_unmasked_tail = False`) and uses `33%-36%` less GPU wall time (`210.2s` / `223.1s` vs `330.6s`).

> **Split-seed disclosure for iso-step `bits_per_play` & `bits_saved_vs_pop`:** During the live run, `conformer_diffv2`'s `step = 632` row is its final `seed+71` evaluation (`pop_bits = 9.010`, `bpp = 8.59014`), whereas the three faster models' iso-step snapshots (`pure_rope_diffv2_full`, `pure_rope_diffv2_drop45`, `hybrid_diffv2_drop45`) used `seed+51` (`pop_bits = 8.871`, `bpp = 8.59528 / 8.61590 / 8.58337`). Consequently, both iso-step `bits_per_play` and `bits_saved_vs_pop` are strictly apples-to-apples across those three faster models (`hybrid_diffv2_drop45` leads at `8.58337`), and not directly cross-comparable with `conformer_diffv2`'s `seed+71` `8.59014`; all 4 models share identical `seed+71` in the primary iso-wall-time table (Section 3.1). `scripts/w3_backbone_showdown.py` has since been updated to pass identical `seed+71` to both.

| Candidate (at `step = 632`) | Elapsed GPU s | Unmasked Tail? | `val_cos` Macro (`mulan` / `clap2` / `cf`) | `MTT` ROC-AUC | `p6` NDCG@20 | `bits_per_play` (user split seed) |
|---|---:|---|---|---:|---:|---:|
| `conformer_diffv2` | `330.63s` | Yes (always full) | `0.41702` (`0.7541 / 0.2294 / 0.2676`) | `0.75931` | `0.06525` | `8.59014` (`seed+71`) |
| `pure_rope_diffv2_full` | `308.69s` | Yes (always full) | `0.41941` (`0.7552 / 0.2298 / 0.2732`) | `0.76129` | `0.07066` | `8.59528` (`seed+51`) |
| `pure_rope_diffv2_drop45` | **`210.15s`** | No (pre-tail) | `0.42458` (`0.7561 / 0.2386 / 0.2791`) | **`0.76677`** | **`0.07273`** | `8.61590` (`seed+51`) |
| **`hybrid_diffv2_drop45`** | `223.06s` | No (pre-tail) | **`0.42852` (`0.7603 / 0.2434 / 0.2818`)** | `0.76360` | `0.06796` | `8.58337` (`seed+51`) |

---

## 5. Mandatory Pre-Leaderboard Hard Gates (`eval_harness.py`) & ONNX Parity

All 4 candidates passed all 4 mandatory hard gates (`0` ignored parameters, `0` leaks):

| Candidate | Gate 1: Zero Leakage (`MTT` / `p6` trk / `p6` usr) | Gate 2: Depth Var (`<= 1.05`) | Gate 3: Beats Placebo & Null (`val_cos` / `MTT` / `p6`) | Gate 4: Neural Health (`GPU final` / `GPU drop` / `CPU`) |
|---|---|---|---|---|
| `conformer_diffv2` | PASS (`0.0 / 0.0 / 0.0`) | PASS (`0.94672`) | PASS (`0.4170 vs -0.0018/0.2532` / `0.7593 vs 0.7211/0.5018` / `0.0653 vs 0.0347/0.0262`) | PASS (`0.062%` / `n/a` / `0.958%`, `0` unconn) |
| `pure_rope_diffv2_full` | PASS (`0.0 / 0.0 / 0.0`) | PASS (`0.93638`) | PASS (`0.4210 vs -0.0141/0.2514` / `0.7596 vs 0.7159/0.5041` / `0.0660 vs 0.0415/0.0306`) | PASS (`0.061%` / `n/a` / `1.029%`, `0` unconn) |
| `pure_rope_diffv2_drop45` | PASS (`0.0 / 0.0 / 0.0`) | PASS (`0.97064`) | PASS (`0.4389 vs -0.0141/0.2435` / `0.7560 vs 0.7159/0.5009` / `0.0717 vs 0.0415/0.0271`) | PASS (`0.060%` / `0.060%` / `2.025%`, `0` unconn) |
| **`hybrid_diffv2_drop45`** | PASS (`0.0 / 0.0 / 0.0`) | PASS (`0.97022`) | PASS (`0.4428 vs -0.0060/0.2446` / `0.7639 vs 0.7273/0.5062` / `0.0733 vs 0.0334/0.0270`) | PASS (`0.059%` / `0.059%` / `0.012%`, `0` unconn) |

> **Gate 3 `null_chance` note:** Uncentered `val_cos` uses `null_chance=None` (matching `wave2b_remote_worker.py`) because MuQ-MuLan embeddings lie on an anisotropic cone whose empirical random-permutation cosine mean is `~0.245`, while `MTT` ROC-AUC strictly enforces `null_chance = 0.50 +/- 0.08` (`0.5009..0.5062`).

### Winning Block (`hybrid_diffv2_drop45`) External-STFT ONNX Serving Parity (`22.49M` serving params)

| Format | File Size | Min Cosine (7 Serving Heads) | Max Abs Diff | `mulan_emb` Cos | `clap2_emb` Cos | `cf_emb` Cos | `stream_compact` Cos | `stem_active` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 ONNX (`opset=18`) | `88.23 MB` | **`1.000000`** | `0.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| Dynamic INT8 ONNX (`QInt8`, per-channel) | `24.42 MB` | **`0.999914`** | `0.003495` | `0.999947` | `0.999952` | `0.999914` | `0.999945` | `0.999999` |

---

## 6. Blueprint for `#550` `encoder_v2` `base`

Promote **`hybrid_diffv2_drop45`** into `#550` `encoder_v2 base`:
- **Frontend + Stem:** Keep `24 kHz` `StereoMultiResFrontend` + `FreqTimeConv2dStem` (`1440 -> 240` tokens for 15s, `2880 -> 480` tokens for 30s).
- **Early Local Stack (full sequence):** `2` x `ConvNeXt1DBlock` (`k=15`, `RMSNorm`, `SwiGLU`), `O(T)` fast, mixing local acoustic/transient structure into every token prior to masking.
- **Upper Attention Stack (45% stratified AudioMAE token drop during training + final 15% unmasked parity tail):** `PureRoPEDiffV2Block` stack with exact `pos_ids` RoPE preservation (`apply_rope_indexed`) and Flash/AOTriton SDPA `DiffV2Attention` (`o1 - sigmoid(lambda(x)) * o2`).
- **Expected `#550` `base` impact:** On `30s` clips (`T=480 -> 264` tokens), quadratic `DIFF V2` attention cuts FLOPs by `~3.3x` in the upper stack (`~1.5-1.7x` end-to-end training speedup on A100/H100), directly saving Colab CUs while improving downstream `val_cos`, `MTT` ROC-AUC, and `bench_p6` Pure-Audio NDCG@20.
