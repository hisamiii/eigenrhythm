# TPU v6e-1 (Trillium) MFU, HBM, XLA & Input-Pipeline Optimization Playbook (`#731`)

- **Date:** 2026-12-25
- **Scope:** Deep analytical roofline, MXU `256x256` alignment, HBM `32 GiB` footprint, PyTorch/XLA compile & graph-break audit, and host-to-TPU input-pipeline audit across `#731` Stages 1, 2, 3-Phase1, and 3-Phase2 on `master` (`40b862f`) in branch `research/v6e1-mfu`.
- **Execution Mode:** `$0 CU` CPU-only code + roofline + live CPU STFT/PCG microbenchmarks (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`), sealed `final_test` untouched, SQLite `?mode=ro` only, zero Colab commands.
- **Verification Status:** All analytical FLOPs/HBM/MXU counts are derived directly from instantiated `EncoderV3ChunkAggNet`, `AudioHSTUColBERT`, `Qwen3-ASR-1.7B` `audio_config`, and live source files (`scripts/train_731_v6e1.py`, `scripts/extract_731_v3_stores_v6e1.py`, `scripts/extract_aut_vocal_teachers.py`, `src/eigenrhythm/{encoder_v2,encoder_v3,audio_hstu}/`). Live `v6e-1` hardware MFU/HBM numbers are calibrated against historical `#731` v1/v2 `V6E1` telemetry (`STATUS-HISTORY.md`) and MUST be confirmed in the mandatory 1-batch live `V6E1` preflight (`launch_commands.sh`).

---

## 0. Executive Summary

| Stage / Phase | Active Model & Shape (`launch_commands.sh`) | Model FLOPs / step | HW Executed FLOPs / step | Arithmetic Intensity (`FLOPs/B`) | Peak HBM (Current -> Opt) | Current MFU % (Model / HW) | Optimized MFU % (Model / HW) | Predicted Wall Time (Current -> Opt) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage 1: AuT** (`extract_aut_vocal_teachers.py`) | `Qwen3-ASR-1.7B` `audio_tower` (`316.1M`), `B=16`, `60s` (`T=750`) | `12.33 T` / batch | `12.33 T` / batch | `1,224` (compute-bound) | `5.3 GiB` -> `2.7 GiB` (`B=64`: `4.6 GiB`) | `< 2.5%` (recompiles + 1T host) | `25% - 35%` (`B=64..128`, static pad, parallel host) | `6 - 13 h` -> `15 - 35 m` (700k lake) |
| **Stage 2: `stage1_encoder`** (2,000 steps) | `EncoderV3` (`262.5M` / `123.5M` trn), `U=1024`, `mb=16`, `S=6` (`S=8`) | `1,085.1 T` (`1,446.8 T`) | `2,572.1 T` (`3,429.5 T`) | `2,831` (compute-bound) | **OOM >31.3 GiB** (XLA CSE) -> `13.8 - 14.9 GiB` | `~0.9% - 1.3%` / `~2.1% - 3.0%` | `13% - 20%` / `26% - 39%` (`packed=48..96`, `mb=32`) | `53 - 75 h` -> `1.7 - 2.5 h` |
| **Stage 3 Phase 1: `hstu_only`** (5,000 steps) | `AudioHSTU` (`49.5M` / `49.0M` trn), `B=32`, `U=1536`, `Q=512` | `1.887 T` | `1.887 T` | **`80.7`** (**7.1x HBM-bound!**) | `6.0 GiB` -> `6.0 GiB` (`B=128`: `15.5 GiB`) | **`0.73%`** (observed `282 ms/step`) | `1.1% - 1.3%` (zero-math) / `3.3% - 4.6%` (`B=128` + bf16) | `23.5 m` -> `13 m` (zero-math) / `~4 - 5 m` (`B=128`) |
| **Stage 3 Phase 2: `joint_cotrain`** (150 steps) | `EncoderV3 + AudioHSTU` (`312.0M` / `172.5M` trn), `U=1024`, `mb=16`, `S=6` | `1,087.0 T` (v2 `S=2`: `363.6 T`) | `2,574.0 T` (v2 `S=2`: `859.3 T`) | `2,763` (compute-bound) | **OOM >31.3 GiB** (XLA CSE) -> `13.8 - 17.3 GiB` | **`0.85%` / `2.0%`** (v2 `46.8 s/step`) | `11% - 17%` / `21% - 33%` (`packed=48..96`, `mb=32`) | `4.5 - 6.5 h` -> `12 - 20 m` |

> **Critical OOM Warning for `v3` (`S=6` / `S=8`):** Historical `v2` (`S=2`) OOMed on `V6E1` (`32 GiB` physical / `~31.25 GiB` usable) at `micro_bs=32` (`B_win=64`) because `src/eigenrhythm/encoder_v2/model.py:51` uses `torch.utils.checkpoint.checkpoint` without XLA `optimization_barrier` (XLA CSE merges forward + recompute and defeats checkpointing!). `v3` `launch_commands.sh` sets `micro_bs=16` with `S=6` (`B_win=96`) or `DEFAULT_MAX_WINDOWS=8` (`B_win=128`) and `--packed-windows-per-mb 0` (disabled). **Without Fix #2 (`torch_xla` checkpointing) and Fix #5 (moving `ref_622b_encoder` out of Pass 3) or `--packed-windows-per-mb`, `v3` Stage-2 and Phase-2 will OOM immediately on step 1.**

---

## 1. Exact TPU `v6e-1` (Trillium) Hardware Roofline & Parameter Counts

### 1.1 Hardware Constants (Google Cloud TPU `v6e-1`)
- **Peak BF16 Dense MXU:** `918 TFLOPS` (`9.18e14 FLOP/s`)
- **HBM2e Capacity:** `32.0 GiB` physical (`~31.25 GiB` usable after runtime/driver reserve)
- **HBM2e Bandwidth:** `1.6 TB/s` (`1,600 GB/s`)
- **Roofline Crossover (Ridge Point):** `918e12 / 1.6e12 = 573.75 FLOPs/byte` (`~574 FLOPs/byte`)
  - Any kernel with `AI < 574 FLOPs/byte` is strictly **HBM-bandwidth-bound** on `v6e-1` (2.38x harder to saturate compute than `v5e-1`'s `240 FLOPs/byte`!).
- **Systolic Array Geometry:** **`256 x 256`** BF16 MXU (4x the area of `v5e`'s `128 x 128` MXU). Contracting dim `K` and output dim `N` pad to `256` for full MXU tile utilization (LHS `M` streams across 128-lane vector lanes). Note: `scripts/sim_tpu_cuda_roofline.py:86` currently sets `mxu_dim=128` for `"V6E1"`, underestimating `v6e` padding loss on narrow dims like `head_dim=96/128` and `d_side=320`.
- **Scoped VMEM:** `128 MiB` per TensorCore (typical dense-transformer flag `--xla_tpu_scoped_vmem_limit_kib=98304`).

### 1.2 Exact Instantiated Parameter Counts (`preset="base"`, `unfreeze_top_blocks=4`, `--freeze-w-item`)

| Module | Submodule | Total Params | Trainable Params | Share of Module |
|---|---|---:|---:|---:|
| **`EncoderV3ChunkAggNet`** | `stem` (`MXUPatchAudioStem`, frozen) | `12,989,552` | `0` | `4.95%` |
| (`from_622b_warmstart()`) | `layers[0..7]` (`8L PureRoPEDiffV2Block`, frozen) | `126,035,008` | `0` | `48.01%` |
| | `layers[8..11]` (`4L PureRoPEDiffV2Block`, unfrozen) | `63,017,504` | `63,017,504` | `24.00%` |
| | `readout_and_acoustic_heads` (`stream/gate xattn`, pools, heads) | `24,403,010` | `24,403,010` | `9.30%` |
| | `aspect_bank` (`8x _SingleAspectTapAdapter`) | `17,282,302` | `17,282,302` | `6.58%` |
| | `agg_net` (`SongStructureAggNet`, `2L` + arc + `final_aspect_proj`) | `9,136,537` | `9,136,537` | `3.48%` |
| | `cf_branch` (`Stage2GatedCFSideAdapter`, `4L d_side=320`) | `8,390,917` | `8,390,917` | `3.20%` |
| | `teacher_projs` (4 optional teacher projections) | `1,277,952` | `1,277,952` | `0.49%` |
| **EncoderV3 Subtotal** | | **`262,532,782`** | **`123,508,222`** | **`100.0%`** |
| **`AudioHSTUColBERT`** | `hstu_blocks` (`8L HSTUBlock`, `d=768, H=8, Dh=96`) | `23,607,808` | `23,607,808` | `47.69%` |
| (`AudioHSTUConfig.base()`) | `pos_readout_and_anchor` (`1L xattn + 1L self + anchor + gate`) | `10,302,536` | `10,302,536` | `20.81%` |
| | `slow_bank` (`2L d_slow=512`, `K_long=16`) | `6,705,411` | `6,705,411` | `13.54%` |
| | `skip_veto` (`AspectSkipVetoHead`, `1L d_neg=512`, `K_neg=6`) | `5,385,604` | `5,385,604` | `10.88%` |
| | `track_and_eng_tokenizer` (`3088 -> 768` + FiLM) | `2,974,874` | `2,974,874` | `6.01%` |
| | `item_aspect_proj` (`W_item_a`, `8x 256x256`, frozen `= I`) | `524,288` | `0` | `1.06%` |
| | `norms_and_scalars` (`raw_ridge_lam`, `ridge_aspect_metric_log`, etc.) | `4,499` | `4,499` | `0.01%` |
| **AudioHSTU Subtotal** | | **`49,505,020`** | **`48,980,732`** | **`100.0%`** |
| **Joint Total (Phase 2)** | `EncoderV3 + AudioHSTU` | **`312,037,802`** | **`172,488,954`** | `100.0%` |
| **Stage 1 AuT** | `Qwen/Qwen3-ASR-1.7B` `audio_tower` (`24L d=1024 ffn=4096`) | **`~316,098,560`** | `0` (inference) | (`output_dim=2048`!) |

> **Stage-1 Schema Caveat (verify in preflight):** `Qwen/Qwen3-ASR-1.7B` `config.json` specifies `audio_config.d_model = 1024`, `audio_config.output_dim = 2048`, while `scripts/extract_aut_vocal_teachers.py:39` defaults `--teacher-dim 1280` (matching `EncoderV3Config.teacher_vocal_lyric_dim = 1280`). Verify the actual `audio_tower` output dim on 1 real batch in preflight `0c`!

---

## 2. Exact FLOPs / Step & Roofline Decomposition

### 2.1 Stage 2 (`stage1_encoder`) & Stage 3 Phase 2 (`joint_cotrain`)

For `EncoderV3ChunkAggNet.forward_chunk` (`T_seq = 240`, `drop_ratio = 0.0` in `from_622b_warmstart()`, `diff_fused_math` with `3 * H * T^2 * Dh` attention MACs):
- **Per-window forward FLOPs (`1` 15s chunk):** `105.19 GFLOP` (`stem` `6.23G` + `8` frozen blocks `62.45G` = **`68.68G` frozen [65.3%]**; `4` unfrozen blocks `31.22G` + readout/CF/aspects `5.29G` = **`36.51G` trainable [34.7%]**).
- Note: `estimate_encoder_v2_base_step_flops` (`src/eigenrhythm/encoder_v2/model.py:2715`) uses `4 * H * T^2 * Dh` MACs for attention, overcounting `diff_fused_math` attention by 33% (since `(A1 - lam*A2) @ V` performs 2x `QK^T` and 1x `AV`).

| Config | `n_chunks` | `B_win / mb` | `B_win / step` | Model FLOPs (`1x fwd + trn bwd`) | Pass-1 Fwd | Pass-3 Fwd + Bwd | Pass-3 Ckpt Recomp | Ref-622b Fwd | **HW Executed FLOPs** | HW / Model Ratio | Active Window Efficiency | 100% Peak Time (Model / HW) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2` calib Phase-2 (`S=2, mb=16`) | `64` | `32` | `2,048` | `363.63 T` | `215.45 T` | `361.71 T` | `64.78 T` | `215.45 T` | **`859.30 T`** | `2.36x` | `100.0%` | `0.40s` / `0.94s` |
| `v3` Stage-2 (`S=6, mb=16`, unpacked) | `64` | `96` | `6,144` | `1,085.12 T` | `646.32 T` | `1,085.08 T` | `194.34 T` | `646.32 T` | **`2,572.11 T`** | `2.37x` | **`41.0%`** | `1.18s` / `2.80s` |
| `v3` Stage-2 (`S=8, mb=16`, unpacked) | `64` | `128` | `8,192` | `1,446.81 T` | `861.76 T` | `1,446.77 T` | `259.12 T` | `861.76 T` | **`3,429.45 T`** | `2.37x` | **`30.8%`** | `1.58s` / `3.74s` |
| `v3` Phase-2 (`S=6, mb=16`, unpacked) | `64` | `96` | `6,144` | `1,087.00 T` | `646.32 T` | `1,085.08 T` | `194.34 T` | `646.32 T` | **`2,573.99 T`** | `2.37x` | **`41.0%`** | `1.18s` / `2.80s` |
| **`v3` Opt (`S=6, packed=48/mb16` or `96/mb32`, shared prefix)** | `32` | `96` | `3,072` | **`544.60 T`** | `323.21 T` | `542.68 T` | `97.17 T` | **`104.40 T`** (-67.7%!) | **`1,069.34 T`** | **`1.96x`** | **`82.0%`** | `0.59s` / `1.16s` |

**Empirical reconciliation vs `v2` (`46.8 s/step` at `S=2, mb=16`; `37.0 s/step` at `S=2, mb=64`):**
- `363.63 TFLOP / 46.8 s = 7.77 TFLOPS` -> **`0.85%` Model MFU** (`859.30 TFLOP / 46.8 s = 18.36 TFLOPS` -> **`2.00%` Hardware MFU**).
- Why did `0.94 s` of ideal compute stretch to `46.8 s`?
  1. **`DiffV2Attention` `x.device.type != "tpu"` bug** (`encoder_v2/backbone.py:325`): fires `torch.cat` of 4 FP32 weights (`N=3592`) on PyTorch/XLA (`device.type == "xla"`), documented at **`3.27x` slowdown** on TPU.
  2. **`2 * n_chunks + 2 = 130` XLA `xla_sync()` barriers** + `128` blocking host->TPU micro-batch transfers (`-9.8 s/step` already observed in v1 when raising `micro_bs` `16 -> 64`!).
  3. **Synchronous host window fetch + `4.25 GB` transient FP32 copy** on main thread (v2 lacked `--async-prefetch`, and `v3`'s `on_the_fly` store is `10-20x` slower still!).
  4. **Unpacked zero-padded windows** (in `v3`: `59%` wasted at `S=6`, `69%` wasted at `S=8`!).
  5. **Full `3rd` forward of `ref_622b_encoder`** recomputing the identical frozen `stem + layers[0..7]` inside Pass 3.

### 2.2 Stage 3 Phase 1 (`hstu_only`, `B=32, U=1536, Q=512, L_fast=256, L_slow=256`)

| Kernel / Submodule | Fwd GFLOP | Bwd GFLOP | Total GFLOP | HBM Traffic (GB) | AI (`FLOPs/B`) | Forced FP32? | Notes |
|---|---:|---:|---:|---:|---:|---|---|
| `hstu_8L_linear_bf16` (`uvqk`, `out_proj`) | `386.5` | `773.1` | `1,159.6` | `1.95` | `593.6` | No | Compute-bound (>574)! |
| `hstu_8L_attn_qk + 8x rel_bias` | `51.5` | `103.1` | `154.6` | **`9.66`** | **`16.0`** | **YES** | **41.3% of all HBM bytes!** Recomputes `(B,L,L)` geom 8x + FP32 `q@k^T` (`Dh=96`, 37.5% MXU) |
| `in_context_ridge_pcg_64iter` | `19.4` | `19.4` | `38.8` | **`9.26`** | **`4.2`** | **YES** | **39.6% of all HBM bytes!** 128 unrolled FP32 matvecs `(256,256)@(256,1)` (`0.4%` MXU!) |
| `track_and_eng_tokenizer` | `48.6` | `97.2` | `145.7` | `0.20` | `715.3` | No | Well aligned |
| `slow_memory_bank` (`2L d=512`) | `40.2` | `80.3` | `120.5` | `0.31` | `390.6` | No | Moderate HBM bound |
| `skip_veto_head + FP32 score` | `39.4` | `78.9` | `118.3` | `0.21` | `552.9` | **YES** | `compute_veto` FP32 einsum |
| `pos_proto_readout + anchor` | `36.3` | `72.7` | `109.0` | `0.46` | `237.3` | No | Cross + self attn |
| `score_candidates_sim_pm` | `6.8` | `13.7` | `20.5` | `0.68` | `30.2` | **YES** | Materializes `50.3 MB` FP32 `sim_pm` + **dead `50.3 MB` `max_per_aspect`!** |
| `project_item_aspects` (3x NO-OP!) | `19.3` | `0.0` | `19.3` | `0.30` | `64.0` | **YES** | **100% dead work when `--freeze-w-item` (`W_item = I`)!** |
| `hstu_loss + batch_hubness + diag` | `0.1` | `0.3` | `0.4` | `0.33` | `1.2` | **YES** | `(B,B,C)` LOO `logsumexp` |
| **Phase-1 Total** | **`648.3`** | **`1,238.5`** | **`1,886.8`** | **`23.37 GB`** | **`80.7`** | **`18.7%` FLOPs / `81%+` HBM** | Compute floor `2.06 ms`, HBM floor **`14.61 ms`**, **Observed v2: `282 ms` (`0.73% MFU`)** |

**Key Phase-1 Insight:** Even at `B=256`, `AI` stays flat at `~80 FLOPs/byte` because `hstu_8L_attn` and `in_context_ridge_pcg` scale `O(B)` in HBM! Breaking the Phase-1 roofline requires eliminating the HBM killers (shared causal geom + `bf16` attention/scoring + reducing PCG unroll from `64` -> `24..32` [verified live on CPU: `lam=10` converges to `9.96e-7` in **12 iters**, worst-case `lam=1.0` floor converges to `9.95e-7` in **32 iters**!]) AND raising `B` from `32 -> 128` (`6.0 GiB -> ~15.5 GiB` HBM, 4x throughput!).

### 2.3 Stage 1 (`extract_aut_vocal_teachers.py`, `Qwen3-ASR-1.7B` `audio_tower`)
- `B=16`, `60s` (`T_enc=750`, `24L d=1024 ffn=4096 H=16 Dh=64`): `12.33 TFLOP/batch` (`770.6 GFLOP/track`), `AI = 1,224 FLOPs/byte`, compute floor `13.43 ms/batch` (`1,191 tracks/s`).
- `B=64`: `49.32 TFLOP/batch`, compute floor `53.7 ms/batch`, peak HBM **`4.6 GiB`** (after freeing 1.4B text decoder!).
- `B=128`: `98.63 TFLOP/batch`, compute floor `107.4 ms/batch`, peak HBM **`7.2 GiB`**.

---

## 3. Exact Peak HBM Footprint vs `32.0 GiB` Cap (`~31.25 GiB` Usable)

Why `estimate_v6e1_hbm_gib()` (`scripts/train_731_v6e1.py:340`) dramatically underestimated HBM (`9.53 GiB` vs observed `v2` OOM at `micro_bs=32, S=2`!):
1. Hardcoded `T = 128` instead of actual `T = 240` (`drop_ratio = 0.0` in `from_622b_warmstart()` -> `1.875x` larger activations!).
2. Assumed `torch.utils.checkpoint` actually frees blocks 8..11 on PyTorch/XLA (XLA CSE defeats it without `torch_xla.utils.checkpoint`, increasing block activations **`4x`**!).
3. Omitted `stacked_l` (`(12, B_win, 240, 1024)`), 5x FP32 `AttentiveStatsPool` (`diff_f`), 8x FP32 `AspectTapAdapterBank` (`diff_f = diff.float()`), concurrent `ref_622b_encoder` Pass-3 activations, and `fused_qkv` `0.49 GiB` weight duplication!

| Mode & Configuration | `B_win` | Persistent (W+G+Opt+Ref+Cache) | Pass-3 Peak Activations (With XLA Ckpt) | Pass-3 Peak (Broken XLA CSE Ckpt!) | XLA WS | **Total Peak (Fixed Ckpt)** | **Total Peak (Current Unfixed)** | Old Estimator |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hstu_only` (`B=32, U=1536, Q=512`) | `n/a` | `0.87 GiB` | `2.64 GiB` | `2.64 GiB` | `2.5 GiB` | **`6.01 GiB`** | **`6.01 GiB`** | `9.54 GiB` |
| `v2` `joint_cotrain` (`S=2, mb=16`) | `32` | `4.21 GiB` | `3.09 GiB` | `5.54 GiB` | `6.0 GiB` | `13.31 GiB` | `15.76 GiB` (fit!) | `9.53 GiB` |
| `v2` `joint_cotrain` (`S=2, mb=32`) | `64` | `4.21 GiB` | `5.70 GiB` | `10.60 GiB` + frag | `6.0 GiB` | `15.91 GiB` | **~22-32+ GiB (OOMed!)** | `10.34 GiB` |
| `v2` `joint_cotrain` (`S=2, mb=64`) | `128` | `4.21 GiB` | `10.90 GiB` | `20.70 GiB` | `6.0 GiB` | `21.11 GiB` | **>31.3 GiB (OOMed!)** | `11.97 GiB` |
| **`v3` `joint_cotrain` (`S=6, mb=16`, unpacked)** | `96` | `4.21 GiB` | `8.30 GiB` | `15.65 GiB` | `6.0 GiB` | `18.51 GiB` | **~26-33 GiB (OOM risk!)** | `9.53 GiB` |
| **`v3` `joint_cotrain` (`S=8, mb=16`, unpacked)** | `128` | `4.21 GiB` | `10.90 GiB` | `20.70 GiB` | `6.0 GiB` | `21.11 GiB` | **>31.3 GiB (OOM!)** | `9.53 GiB` |
| **`v3` Opt `joint_cotrain` (`S=6, mb=16, packed=48`)** | **`48`** | `4.21 GiB` | **`3.54 GiB`** | `n/a` | `6.0 GiB` | **`13.75 GiB`** (`18.3 GiB` free!) | `n/a` | `9.53 GiB` |
| **`v3` Opt `joint_cotrain` (`S=6, mb=32, packed=96`)** | **`96`** | `4.21 GiB` | **`7.07 GiB`** | `n/a` | `6.0 GiB` | **`17.28 GiB`** (`14.7 GiB` free!) | `n/a` | `10.34 GiB` |
| **`v3` Opt `stage1_encoder` (`S=6, mb=32, packed=96`)** | **`96`** | `3.37 GiB` | **`7.07 GiB`** | `n/a` | `4.5 GiB` | **`14.94 GiB`** (`17.1 GiB` free!) | `n/a` | `10.34 GiB` |

---

## 4. MXU `256 x 256` (`v6e`) vs `128 x 128` (`v5e`) Alignment Audit

Every major GEMM audited against Trillium's `256x256` MXU (`K, N` padded to `256`, `M` padded to `128`):

| GEMM Kernel | Stage | `M` | `K` | `N` | `v6e-256` Eff | `v5e-128` Eff | Diagnosis & Action |
|---|---|---:|---:|---:|---:|---:|---|
| `EncV3 DiffV2 fused_qkv` (**BUG**) | S2 / S3p2 | `23,040` | `1024` | **`3592`** | `93.5%` | `96.8%` | **Breaks XLA weight layout fusion (`3.27x` slower!) -> FIXED (`xla` excluded)** |
| `EncV3 DiffV2 q/k/v_proj` (unfused) | S2 / S3p2 | `23,040` | `1024` | `2048/1024/512` | **`100.0%`** | `100.0%` | Exact `256`-multiples! |
| `EncV3 FFN w12 / w3` | S2 / S3p2 | `23,040` | `1024/3584` | `7168/1024` | **`100.0%`** | `100.0%` | Exact `256`-multiples (`3584 = 14*256`, `7168 = 28*256`) |
| `EncV3 DiffV2 QK^T & AV` (`T=240, Dh=128`) | S2 / S3p2 | `240` | **`128`** | `240` | **`43.9%`** | `87.9%` | `Dh=128` uses half of `256` MXU (only `4.5%` of block FLOPs; safe to keep for `#622b` warm-start) |
| `EncV3 CF side` (`d_side=320, f=640`) | S2 / S3p2 | `5,760` | `320` | `640` | **`52.1%`** | `83.3%` | `320 -> 512`, `640 -> 768` on `v6e` (locked by `#622b` warm-start; v4 arch -> `256/512`) |
| `EncV3 Aspect & AggNet` (`mb=16, S=2` vs `S=6`) | S2 / S3p2 | `32 / 96` | `2048` | `512` | **`25.0% / 75.0%`** | `25.0% / 75.0%` | Raising `B_win` to `96..128` (`mb=32`) lifts to `75% - 100%` |
| `HSTU block uvqk` (`d=768`) | S3p1 / S3p2 | `8,192` | `768` | `3072` | **`100.0%`** | `100.0%` | Exact `256`-multiples (`768 = 3*256`) |
| `HSTU block QK^T & AV` (`Dh=96`) | S3p1 / S3p2 | `256` | **`96`** | `256` | **`37.5%`** | `75.0%` | `Dh=96` wastes `62.5%` of `256` MXU (v4 arch -> `n_heads=6, Dh=128` or `d=1024, H=8, Dh=128`) |
| `HSTU Ridge PCG matvec` (`256x256 @ 256x1`) | S3p1 / S3p2 | `256` | `256` | **`1`** | **`0.4%`** | `0.8%` | Pure memory-bound matvec (1/256 MXU cols!); reduce iter budget or use block/batched solve |
| `HSTU sim_pm` (`B*K_u=768, Da=256, C=2048`) | S3p1 / S3p2 | `768` | `256` | `2048` | **`100.0%`** | `100.0%` | Exact `256`-multiples! Bottlenecked only by forced FP32 |
| `Stage 1 AuT FFN` (`B=16, T=750`) | S1 | `12,000` | `1024` | `4096` | **`99.7%`** | `99.7%` | Well aligned once static-padded |
| `Stage 1 AuT Attn` (`T=750, Dh=64`) | S1 | `750` | **`64`** | `750` | **`23.8%`** | `47.7%` | Frozen pretrained model; use Pallas FlashAttention (`T=768`) if supported |

---

## 5. Host-to-TPU Input Pipeline & Storage Audit (`OnTheFlyTarWindowStore` vs `sharded_u8`)

### 5.1 Exact Host->TPU Transfer Bandwidth Requirements (`U_static = 1024`)
- `S=2`: `1,439 MB/step` BF16 (2x H2D Pass 1 + Pass 3 = `2,878 MB/step`; at `5 s/step` -> `576 MB/s` PCIe).
- `S=6`: `4,318 MB/step` BF16 (2x H2D = `8,635 MB/step`; at `5 s/step` -> **`1,727 MB/s` PCIe**).
- `S=8`: `5,757 MB/step` BF16 (2x H2D = `11,513 MB/step`; at `5 s/step` -> **`2,303 MB/s` PCIe**).
- **Pre-fix FP32 Host Allocation Bug (`scripts/extract_731_v3_stores_v6e1.py:552`):** `out_dt = np.float16 if window_dtype == torch.float16 else np.float32` allocated an **`8.64 GiB` (`S=6`) to `11.51 GiB` (`S=8`) FP32 NumPy buffer** on EVERY step when `window_dtype == torch.bfloat16`, then cast to `bf16` (`+4.3 to 5.8 GiB` -> **`13-17 GiB` per prefetch item x 2 queue slots = `26-34 GiB` host RAM**!). **FIXED** (allocates directly in `torch.bfloat16`).

### 5.2 Live Local CPU STFT Benchmark (`77% W=2 / 23% W=6` Realistic Lake Mix)

| Implementation (`32` tracks measured on CPU, projected to `U=1024`) | Measured `tracks/s` | Projected `U=1024` STFT Time / Step | Speedup |
|---|---:|---:|---:|
| **Baseline (`1T` PyTorch `StereoMultiResFrontend`, all 6 slots)** | **`11.1 trk/s`** | **`92.4 s/step`** | `1.00x` |
| Valid-only windows (`1T` PyTorch) | `28.7 trk/s` | `35.7 s/step` | `2.59x` |
| Valid-only windows (`8W` PyTorch, `threads=16`) | `47.8 trk/s` | `21.4 s/step` | `4.31x` |
| **Implemented Fix #4 (`8W` PocketFFT `extract_stft_features_numpy(fft_workers=1)`, valid-only, direct `bf16`)** | **`69.0 trk/s`** | **`14.8 s/step`** (`~3-6 s/step` on 32-44 vCPU Colab host) | **`6.22x`** |
| Alternative: `sharded_u8` pre-extracted store (Audit-4 measured `1T`) | `303.5 trk/s` (`406.8 MB/s`) | `3.4 s/step` (`< 0.5 s/step` w/ 8W!) | `27.3x` |

> **Hidden `decode_stereo_24k` Bottleneck (`extract_731_v3_stores_v6e1.py:634-685`):** For `.opus`/`.ogg`/`.mp3`/`.flac` tracks at `44.1/48 kHz` (`sr != 24000`), `soundfile` raises `ValueError("resample needed")` and falls back to spawning a fresh **`ffmpeg` subprocess per track**! With `8` threads (`Fix #4`), subprocess latency overlaps `8x`; for an additional `~3x` decode speedup (tiny DSP resampling filter diff, NOT strict zero-math), resample `soundfile`'s in-process decoded audio via `scipy.signal.resample_poly` instead of spawning `ffmpeg`.

---

## 6. XLA / `LIBTPU_INIT_ARGS` Flags & Persistent Compile Cache (`v6e-1`)

Export **before** importing `torch` / `torch_xla` across Preflight, Stage 1, Stage 2, and Stage 3 (single-chip `v6e-1`, so omit multi-chip ICI collective flags):

```bash
# Persistent XLA compile cache across preflight + Stages 1-3 + preemption resumes (saves 3-8 min/restart!)
export XLA_PERSISTENT_CACHE_PATH="${WORK}/xla_compile_cache"
export XLA_PERSISTENT_CACHE_READ_ONLY="0"

# Trillium v6e-1 dense-transformer VMEM scratchpad budget (128 MiB physical VMEM -> 96 MiB scoped limit;
# drop to 65536 if any op triggers VMEM OOM during 1-batch preflight)
export LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=98304"

# Ensure zero debug tracing overhead in steady-state runs
export PT_XLA_DEBUG="0"
export XLA_IR_DEBUG="0"
export XLA_HLO_DEBUG="0"
```

- `train_731_v6e1.py` now automatically calls `torch_xla.runtime.initialize_cache(...)` on startup when `XLA_PERSISTENT_CACHE_PATH` is set (zero-op on CPU/CUDA).
- **Attention kernels (`FlashAttention` / Pallas Splash Attention):**
  - **EncoderV3 (`T=240`, `DiffV2Attention`):** Keep `attn_impl="diff_fused_math"`! Because `T=240` is short and `DiffV2` algebraically factors `(A1 - lam*A2) @ V` (saving 33% attention FLOPs vs two FlashAttention calls), `diff_fused_math` is faster than Pallas `flash_attention` once `torch_xla.utils.checkpoint` is active (Fix #2).
  - **AudioHSTU (`L=256`, `HSTUBlock`):** Uses pointwise `F.softplus(scores + dense_rel_bias) / active_mass`, incompatible with standard softmax FlashAttention without a custom Pallas kernel; precomputing `rel_bias` geometry once (Fix #3a) and switching `q@k^T` to BF16 (Opt #10) recover most of the HBM loss.
  - **Stage 1 AuT (`T=750`, standard MHA):** Prime candidate for Pallas `flash_attention` (padded to `T=768 = 3*256`) if `transformers` + `torch_xla` expose it cleanly in preflight.
- **`MpDeviceLoader` / Device Prefetch:** Current `AsyncBatchPrefetcher(maxsize=2)` prefetches onto CPU RAM and calls `_move_step_inputs_to_device` / `_stage_mb_tensor` synchronously on the main thread. For `hstu_only` (`18.9 MB/step`) and `stage1_encoder`/`joint_cotrain`, wrapping micro-batch staging in `torch_xla.distributed.parallel_loader.MpDeviceLoader(..., device_prefetch_size=2)` overlaps PCIe H2D transfer with TPU execution (future follow-up; verify host RAM budget first!).

---

## 7. Ranked Optimization Playbook (Sorted by Predicted MFU Gain & CU Savings)

*(CU savings parameterized at `R_cu` CU/hr for Colab `V6E1`; exact live Colab `V6E1` CU/hr rate is unverified on this offline host and must be read from `colab status` on launch. Reference illustration uses `R_cu = 5.0 CU/hr` in parentheses.)*

| Rank | Optimization | Target Stages | Risk Class | Status on `research/v6e1-mfu` | Predicted MFU / Speedup Gain | Predicted Wall & CU Savings (Full S1-S3) |
|---:|---|---|---|---|---|---|
| **1** | **Fix `DiffV2Attention` & `MultiQueryStemCrossAttention` `x.device.type != "tpu"` bug** (`encoder_v2/backbone.py:325`, `model.py:305`) | S2, S3p2 | `zero-math-change` | **IMPLEMENTED + TESTED** | **`~2.5x - 3.3x`** compute speedup (`+6% to +12%` HW MFU), `4.5x` faster compile, `-0.49 GiB` HBM | Saves `~30 - 50 h` (`~150 - 250 CU` @ `5 CU/hr`) across S2+S3p2 |
| **2** | **Parallel valid-only PocketFFT + direct `bf16` alloc in `OnTheFlyTarWindowStore`** (`scripts/extract_731_v3_stores_v6e1.py:482-620`) | S2, S3p2 | `zero-math-change` | **IMPLEMENTED + TESTED** | **`6.2x`** CPU STFT speedup (`11.1 -> 69.0 trk/s` live CPU), kills **`8.6-11.5 GiB`** FP32 host RAM spike; unblocks TPU from `<5%` host starvation | Eliminates `~45 - 80 s/step` host stall (`~25 - 45 h` across S2+S3p2!) |
| **3** | **Use `torch_xla.utils.checkpoint.checkpoint` on XLA** (`encoder_v2/model.py:51`) | S2, S3p2 | `zero-math-change` | **IMPLEMENTED + TESTED** | **Unblocks `v3` `S=6/8` from step-1 OOM** (`-7.4 to -9.8 GiB` Pass-3 HBM!); enables `micro_bs=32` (`-50%` XLA barriers, `+3-5%` MFU) | Prevents OOM crash + enables `micro_bs=32` (`~20-25%` faster step) |
| **4** | **Enable `--packed-windows-per-mb 48` (`mb=16`) or `96` (`mb=32`)** (`launch_commands.sh`) | S2, S3p2 | `near-zero-math` (`<5%` tail clip on `W>3` batches; `0%` at `64/128`) | Ready (CLI flag already exists!) | **`2.0x`** (`S=6`) to **`2.67x`** (`S=8`) fewer trunk FLOPs & Pass-3 HBM (`-50%` waste on `W=2` previews!) | Cuts S2+S3p2 compute **in half** (`~2.0 -> 1.0x` CU!) |
| **5** | **Move `ref_622b_encoder` to Pass 1 & share frozen `stem + layers[:8]` prefix** (`encoder_v3/model.py`, `train_731_v6e1.py`) | S2, S3p2 | `zero-math-change` | **IMPLEMENTED + TESTED** | **`-67.7%` `ref_622b` FLOPs** (`-17%` total HW FLOPs = `+4% to +7%` Model MFU), removes `0.86-1.14 GiB` from Pass-3 HBM peak! | Saves `~17%` of all S2+S3p2 TPU compute time |
| **6** | **Stage-1 AuT static `padding="max_length"` + valid-frame mask + free 1.4B text decoder + `resolve_torch_device`** (`extract_aut_vocal_teachers.py:394`) | S1 | `zero-math-change` | **IMPLEMENTED + TESTED** | Eliminates per-batch XLA recompiles (`~10x+` TPU speedup!), frees `2.6 GiB` HBM, fixes `torch.device("tpu")` XLA crash | Saves `~5 - 12 h` (`~25 - 60 CU` @ `5 CU/hr`) on 700k lake |
| **7** | **`OnlineUG1kEvaluator.refresh_item_bank` BF16 autocast + static tail padding** (`train_731_v6e1.py:4515`) | S3p2 | `zero-math-change` (matches `_eval_val_loss` bf16) | **IMPLEMENTED + TESTED** | **`~3-4x`** faster bank refresh (runs 15x at `--eval-every 10` on 17,303 tracks!) + eliminates tail-chunk XLA recompile | Saves `~15 - 30 min` across Phase-2 (`15` refreshes) |
| **8** | **`AudioHSTU` shared causal geom (1x vs 8x) + frozen-identity `W_item_a` fast-path + skip dead `max_per_aspect`** (`audio_hstu/model.py`) | S3p1, S3p2 | `zero-math-change` | **IMPLEMENTED + TESTED** | Cuts `-7x` `(B,L,L)` FP32 geom ops, `-19.3 GFLOP` FP32 `W_item=I` matmuls, `-50.3 MB` dead `logsumexp` -> **`~1.5x - 1.9x`** Phase-1 speedup | Saves `~10 min` in Phase-1 (zero risk!) |
| **9** | **Persistent XLA compile cache (`XLA_PERSISTENT_CACHE_PATH`)** (`train_731_v6e1.py` + `launch_commands.sh`) | S1, S2, S3p1, S3p2 | `zero-math-change` | **IMPLEMENTED** | Eliminates `3 - 8 min` cold XLA compile on every stage/resume | Saves `15 - 40 min` across preflight + Stages 1-3 + resumes |
| **10** | **Phase-1 `B=128` + `bf16` attention/scoring matmuls + `pcg_max_iter=32`** (Playbook recommendation, not yet enabled) | S3p1 | `hyperparam-change` + `precision-change` | Documented (test parity first!) | Lifts Phase-1 `AI` `80.7 -> ~380 FLOPs/B`, **`~4x - 5x`** Phase-1 throughput (`0.73% -> 3.3-4.6% MFU`) | Cuts Phase-1 from `23.5 m` -> `~4 - 5 m` |
| **11** | **In-process `scipy.signal.resample_poly` inside `decode_stereo_24k` + `sharded_u8` store option** | S1, S2, S3p2 | `near-zero-math` (DSP filter) / storage swap | Documented | Eliminates per-track `ffmpeg` subprocess forks for 48 kHz `.opus` (`~3x` host decode speedup), or `sharded_u8` `< 0.5 s/step` host I/O | Ensures 0% TPU host starvation on `v6e-1` |
| **12** | **Stage-2/Phase-2 `micro_bs=32` + `--packed-windows-per-mb 96` + `grad_checkpoint` on `AspectTapAdapterBank`** | S2, S3p2 | `hyperparam-change` (`micro_bs` only; exact same `U_static=1024` grads!) | Documented (verify HBM in preflight!) | Cuts XLA barriers `130 -> 66` (`micro_bs=32`) or `34` (`micro_bs=64`), lifts Aspect/AggNet MXU-256 eff `75% -> 100%`, **`+5% to +8%` HW MFU** | Additional `~20 - 30%` step-time cut on top of #1-#5 |

---

## 8. Recommended Updated Launch Knobs (Ready After `#835` 1-Batch Preflight)

1. Export `XLA_PERSISTENT_CACHE_PATH="$WORK/xla_cache"` and `LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=98304"` before launching.
2. **Stage 1 (`extract_aut_vocal_teachers.py`):** raise `--batch-size 16` -> `--batch-size 64` (only `~4.6 GiB` HBM after decoder removal; verify `audio_tower` output dim `2048` vs `1280` in preflight `0c`!).
3. **Stage 2 (`stage1_encoder`) & Stage 3 Phase 2 (`joint_cotrain`):**
   - Pass `--packed-windows-per-mb 48` at `--micro-bs 16` (peak HBM `~13.8 GiB`) in preflight, then test `--micro-bs 32 --packed-windows-per-mb 96` (peak HBM `~17.3 GiB`, `2x` fewer XLA barriers!).
   - Profile `fetch_windows` wall time vs TPU compute in preflight `0d`/`0f`; if `on_the_fly` host decode still exceeds TPU step time (~4-6s) due to `ffmpeg` forks on 48 kHz `.opus`, either enable in-process `resample_poly` or materialize `sharded_u8` on local SSD.
4. **Stage 3 Phase 1 (`hstu_only`):** Keep `--batch-size 32` for exact locked-profile parity on first run (already ~1.6-1.9x faster with Fix #8 + `--async-prefetch`), then benchmark `--batch-size 128` + `bf16` attention/scoring in a follow-up ablation (`~6.0 -> ~15.5 GiB` HBM).
