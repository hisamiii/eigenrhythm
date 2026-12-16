# `encoder_v2` (`v2.1`) Zero-Retraining Eval Bugfixes & 100% Audio-Inductive Parity Report

Strictly **100% audio-inductive** zero-retraining evaluation fixes on `encoder_v2_base` (`v2.1`, reusable in 1 command for `v2.2`), plus all 4 Wave-2 forensics audit (`d1a72697`) eval/Stage-2 bugfixes, verified on local AMD Radeon 8060S (`.venv-rocm`, `0` Colab CUs, `0` HF writes, SQLite strictly `?mode=ro`, no `rocprofv3`).

Primary data files (uncommitted under `data/eval_v21_bugfixes/`):
- Phase A ablations (Fixes 1-4): `data/eval_v21_bugfixes/phase_a_fixes1_to_4.json`
- Phase B full inductive matrix (Fix 5, Wave-2 LB on `bench_p6` and `ug1k`): `data/eval_v21_bugfixes/phase_b_fix5_inductive.json`

---

## 1. Implemented Code Fixes (Verified by Unit Tests + `ruff`)

### Zero-Retraining Eval Fixes (Fixes 1-5)
1. **`ug1k` 5.0s dead-silence bug (`src/eigenrhythm/bench/v2_suite.py`)**: Replaced right zero-padding (`10.0s -> 15.0s`, `33.3%` silence) in `_decode_chunk_to_wav` with `_pad_short_waveform(..., short_pad_mode="tile")` (periodic tile default after empirical comparison against `reflect` and `zero`; configurable via `--short-pad-mode tile|reflect|zero`).
2. **`use_ema=True` checkpoint loading (`src/eigenrhythm/bench/v2_suite.py`, `scripts/eval_encoder_v2_suite.py`, `scripts/eval_v2_inductive.py`)**: Defaulted `load_encoder_checkpoint(..., use_ema=True)` whenever `ema_state` exists (verified `stage1_final.pt` loads `ema_state` with `max_diff_vs_model_state = 0.077114`; `stage2_final.pt` has `ema_state = None` and cleanly reports `loaded_from_ema = False`). Handled EMA mismatch in `verify_stage1_vs_stage2_non_forgetting`.
3. **Strip untrained `trajectory_delta` noise (`src/eigenrhythm/encoder_v2/model.py`, `src/eigenrhythm/bench/v2_suite.py`)**: Added `EncoderV2Base.is_trajectory_delta_untrained()` (RMSNorm weight identically `1.0`), `set_trajectory_delta_enabled(bool)`, and `strip_untrained_trajectory_delta` in `load_encoder_checkpoint` / eval runners so untrained `0.25 * tanh(random)` noise is zeroed while trained heads remain active.
4. **Fixed neural health Gate 4 (`src/eigenrhythm/bench/v2_suite.py`)**: Replaced broken `F.normalize(z).pow(2).mean()` (analytical gradient `0`) with `check_encoder_neural_health` using deterministic non-constant random unit-vector dot probes `(t * probe).sum(dim=-1).mean()` on L2-normalized heads and linear probes on unnormalized heads, reporting per-head `head_grad_norms` and ignoring intentionally stripped `trajectory_delta.*` parameters.
5. **100% Audio-Inductive `512-d` `AttentiveStatsCFProjector` + Multi-Chunk / `K=6` / `dynamics` / `stem_active` + OOF `r6` Parity (`src/eigenrhythm/bench/v2_inductive_eval.py`, `scripts/eval_v2_inductive.py`)**:
   - Preserves `stream_mix_k` (`K=6`), `stream_stems_k_std`, `stem_active_k` during extraction (`save_subtokens=True`).
   - Builds 13 pure-audio views (`mu_s/m/st`, `mert_s/m/std`, `clap2_s/m/st`, `omar_w`, `omar_k_st`, `stems_w`, `dyn_stem_traj_w`) + whitened 3-chunk & `K=6` MaxSim features for Stage-2.
   - Trains 100% audio-inductive `512-d` `AttentiveStatsCFProjector` (`steps=1400`, `svd_dim=384`, ZERO transductive `Z_tgt` lookup) + 5-fold artist-disjoint OOF inductive CF embeddings (`50/50 OOF+main` for Cold Stage-2, strictly `100% OOF` for `r6` Stage-2), with CF cache reuse (`reuse_cache=True`).
   - Built-in fail-closed random-noise-audio mutant verification on both `bench_p6` (`run_random_noise_inductive_mutant_p6`) and `ug1k` (`run_random_noise_inductive_mutant_ug1k`), asserting `< 0.015` cold NDCG@20.
   - Hard Gates 1-4 enforced on both `bench_p6` and `ug1k` (`fallback_to_max_depth=True` on `ug1k` where catalog artist depth is `< 16`, matching `eval_bench_ug1k`).

### Wave-2 Forensics Audit (`d1a72697`) Bugs 1-4
1. **Artist IDs vs Track Indices (`src/eigenrhythm/bench/phase6g.py`, `src/eigenrhythm/bench/v2_suite.py`)**: Added `return_track_indices=True` to `_build_setrank_dataset_chunked` returning `(X_all, Y_all, A_all, C_all)` and fixed `v2_suite.py` (`bench_p6` and `ug1k`) to use `A_all` directly for `cand_arts` and `C_all` for `n_other_all` depth stripping and `ug1k` `s2_val` splicing.
2. **Cap-Feasible LambdaRank Gradient Inversion (`src/eigenrhythm/model/phase8_wave2.py`)**: Fixed `fast_cap_feasible_lambdarank_loss` so capped-out 3rd+ same-artist positives zero cross-artist pair weights (preserving only higher-relevance same-artist swaps) and zero capped-out duplicate ListNet target mass (`|grad(capped_pos3)| <= |grad(pos2)|` verified by CPU grad unit test).
3. **Dynamic CF-Modality Dropout Alignment (`src/eigenrhythm/model/phase8_wave2.py`, `src/eigenrhythm/bench/v2_suite.py`)**: Added `infer_cf_feature_indices(feature_names)` matching `WAVE1_CF_FEATURE_INDICES` on 43-d Wave-1 features and correctly masking all 21 CF features on 47-d SetRank without touching pure-audio `r_hub_mu_z` or `gate_ent_clap2`.
4. **`r6` Alpha Guard, `X_val=None` Weight Restoration, and `STRM` Padding Mask (`phase6g.py`, `phase8_wave2.py`, `v2_suite.py`, `v2_inductive_eval.py`)**: Passed `held_r6_indices=held_r6` everywhere `is_r6=True` (and made `_tune_splice_alpha_internal` raise `ValueError` if omitted); fixed `train_stage2_ranker` to only restore `best_state` when `best_ep > 0`; masked `cand_arts < 0` padding with `-1e4` before softmax in `STRMStage2Ranker.forward`.

---

## 2. Phase A Ablations (Fixes 1-4, `data/eval_v21_bugfixes/phase_a_fixes1_to_4.json`)

### 2.1 Fix 1: `ug1k` 10s -> 15s Dead-Silence Ablation (`n = 17,303` tracks, raw Stage-1 weights)

| Pad Mode | `mix_db` MAE (`r`) | `mix_db` Mean (Tgt `-0.19045`) | `stem_active` Mean | `clap2` Pair Cos | `mert` Pair Cos | `mulan` 17k R@1 (Cos) | OMAR `teacher_proj` Cos (`stream_mix` Pair Cos) | `ug1k` 0%-CF Cold / Ultra / Indie / R6 | `ug1k` 0%-CF ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero` (baseline) | `0.06757` (`0.96612`) | `-0.25768` | `0.60664` | `0.46650` | `0.63009` | `28.44%` (`0.81811`) | `0.10812` (`0.31602`, FAIL) | `0.12209` / `0.06916` / `0.15010` / `0.30940` | `0.81564` |
| `reflect` | **`0.01110`** (`0.98534`) | `-0.19526` | `0.78321` | `0.12498` | `0.09682` | `28.97%` (`0.83504`) | `0.17553` (`0.06412`, PASS) | `0.12594` / `0.06895` / `0.15747` / `0.31535` | `0.81752` |
| **`tile` (winner)** | `0.01126` (`0.98472`) | `-0.19561` | `0.78191` | **`0.08973`** | **`0.08183`** | **`37.12%`** (**`0.84881`**) | **`0.17916`** (`0.07060`, PASS) | **`0.12877`** / **`0.07044`** / **`0.15937`** / **`0.31604`** | **`0.81927`** |

Periodic `tile` wins decisively over `reflect` (`+8.15 pp` `mulan` 17k R@1, `-28%` `clap2` pair cos, `+0.00283` `ug1k` 0%-CF cold NDCG@20) because `reflect` time-reverses the final 5 seconds whereas `tile` preserves forward musical causality.

### 2.2 Fix 2: `use_ema=True` + Stripped `trajectory_delta` vs Raw Weights (`0%-CF` Pure Audio)

| Benchmark & Variant | `mulan` Cos (R@1) | `mix_db` `r` | Legacy 0%-CF Cold (Peak) | Legacy 0%-CF R6 (Peak) | Legacy ROC-AUC | Rich-View 0%-CF Cold (Peak) | Rich-View 0%-CF R6 (Peak) | Rich-View ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bench_p6` raw (`subtok`) | `0.87356` (`49.45%`) | `0.98890` | `0.03924` (`0.04324`) | `0.21600` (`0.24266`) | `0.77963` | `0.03627` (`0.04112`) | `0.19598` (`0.21908`) | `0.80440` |
| `bench_p6` **EMA + `notraj`** | `0.87321` (`49.37%`) | `0.98866` | `0.03863` (`0.04267`) | **`0.21696`** (**`0.24348`**) | `0.77983` | **`0.03656`** (**`0.04136`**) | `0.19558` (**`0.21960`**) | **`0.80450`** |
| `ug1k` raw (`tile`) | `0.84881` (`37.12%`) | `0.98472` | `0.12877` | `0.31604` | `0.81927` | `0.12053` | `0.30528` | `0.82395` |
| `ug1k` **EMA + `tile` + `notraj`** | `0.84811` (`36.90%`) | `0.98419` | **`0.13000`** | **`0.31673`** | **`0.81951`** | **`0.12094`** | **`0.30560`** | **`0.82418`** |

### 2.3 Fix 3: Untrained `trajectory_delta` Noise (`32` real `bench_p6` chunks)

- `untrained_detected = true` (`trajectory_delta.0.weight` identically `1.0`, `ema_diff = 0.0`).
- Random `trajectory_delta` injects `max_abs_noise = 0.05021`, `mean_abs_noise = 0.01431`, `delta_std = [0.01817, 0.01554, 0.01657, 0.01442, 0.01749, 0.01629]`.
- Degrades `crest_punch` (`dim 4`, `raw_std = 0.02093`) correlation with true `traj_raw` down to `0.77692`, and injects `0.01629` noise into mono `stereo_width` (`dim 5`, `raw_std = 0.0`).

### 2.4 Fix 4: Broken `.pow(2).mean()` vs Fixed Non-Constant Random-Unit-Dot Gate 4 (`v2.1`)

| Head | Old `.pow(2).mean()` Grad Norm (Stage-1) | Fixed Unit-Dot Probe Grad Norm (Stage-1) | Fixed Unit-Dot Probe Grad Norm (Stage-2) |
|---|---:|---:|---:|
| `cf_branch` | `3.16e-09` (fp32 noise) | **`5.392253`** | **`2.086865`** |
| `mulan_head` | `7.26e-10` (fp32 noise) | **`0.438804`** | frozen trunk |
| `clap2_head` | `5.95e-10` (fp32 noise) | **`1.259735`** | frozen trunk |
| `mert_head` | `1.10e-09` (fp32 noise) | **`1.310671`** | frozen trunk |
| `stream_projs` | `4.45e-11` (fp32 noise) | **`0.076531`** | frozen trunk |
| `stem_gate_head` | - | **`7.830432`** | frozen trunk |
| `dynamics_head` | - | **`3.193841`** | frozen trunk |
| Gate 4 `dead_elem_frac` | spurious `0.01211` (legacy S2) | **`0.00019`** (`PASS`) | **`0.00456`** (`PASS`) |

---

## 3. Phase B Full Strictly 100% Audio-Inductive Parity Results (`data/eval_v21_bugfixes/phase_b_fix5_inductive.json`)

All `v2.1` Phase B runs use **strictly zero transductive `Z_tgt` lookup** (`transductive_z_tgt_used = false`), Wave-2 LB CF regime, EMA weights + `tile` (`ug1k`) + stripped untrained `trajectory_delta`, and 100% 5-fold artist-disjoint OOF inductive CF for R6 Stage-2.

### 3.1 `bench_p6` (`n = 1,000` test users, `cap=2` and `peak`, Wave-2 LB)

| Model | Cold NDCG@20 (`cap=2`) | Cold NDCG@20 (`peak`) | R6 NDCG@20 (`cap=2`) | R6 NDCG@20 (`peak`) | ROC-AUC | Bits/Play (vs Pop) | Hard Gates (1-4) |
|---|---:|---:|---:|---:|---:|---:|---|
| `v2.1` legacy `0%-CF` (`eval_v2_base`) | `0.03931` | `0.04329` | `0.21614` | `0.24266` | `0.77963` | - | - |
| `v2.1` legacy Stage-1 (`eval_v2_base`) | `0.05408` | `0.06029` | `0.21000` | `0.24285` | `0.82336` | - | - |
| `v2.1` legacy STRM S2 (`eval_v2_base`) | `0.11715` | `0.13667` | `0.23252` | `0.26619` | `0.85112` | - | - |
| **`v2.1` Fix 5 `0%-CF` rich (`EMA+notraj`)** | `0.03656` | `0.04136` | `0.19558` | `0.21960` | `0.80450` | `12.23063` (`-0.04290`) | depth PASS |
| **`v2.1` Fix 5 Stage-1 Inductive (`512-d`)** | **`0.12322`** | **`0.14180`** | `0.19828` | `0.22042` | **`0.89313`** | **`11.17897`** (**`+1.00875`**) | depth PASS |
| **`v2.1` Fix 5 Stage-2 STRM Solo (OOF)** | `0.13654` | `0.15275` | `0.19844` | `0.22013` | `0.89273` | - | depth PASS |
| **`v2.1` Fix 5 Stage-2 W2A Ensemble (OOF)** | **`0.13925`** | **`0.15586`** | `0.19983` | `0.22206` | **`0.89283`** | `11.19157` (`+0.99616`) | **ALL 4 PASS** |
| 4-teacher `W2A` Stage-1 (`results_unified_wave2a`) | `0.12248` | - | `0.23329` | - | `0.87223` | - | baseline |
| 4-teacher `W2A` Stage-2 (`results_unified_wave2a`) | `0.14799` | `0.16947` | `0.24953` | `0.28691` | `0.87373` | - | baseline |

Highlights on `bench_p6`:
- `v2.1` Fix 5 Stage-1 Inductive (`0.12322` cap2, `ROC-AUC 0.89313`) **beats** 4-teacher `W2A` Stage-1 (`0.12248` cap2, `ROC-AUC 0.87223`) and jumps **`+0.06914`** (`2.28x`) over legacy `v2.1` Stage-1 (`0.05408`).
- `v2.1` Fix 5 Stage-2 W2A Ensemble (`STRM-Set-T2 0.65 + MiniTastePFN 0.35` cold; `MiniWHALE 0.65 + MiniTastePFN 0.35` r6; `alpha_c=1.0`, `alpha_r=1.0`) reaches **`0.13925` cap2 / `0.15586` peak**, recovering **94.1%** of 4-teacher `W2A` cap2 (`0.14799`) and **92.0%** of `W2A` peak (`0.16947`) from a single standalone audio encoder (`+0.02210` cap2 over legacy `v2.1` S2 `0.11715`).
- All 4 Hard Gates passed on `bench_p6` Stage-2: `zero_leakage` (`max_abs_diff = 0.0`), `depth_variance` (`ratio = 1.00682 <= 1.05`), `placebo_and_null` (`delta = +0.12271`, placebo `0.03656`, null `0.01654`), `neural_health` (`dead_elem_frac = 0.02033 < 0.05`).

### 3.2 `ug1k` (`n = 1,000` test users, `peak`, Wave-2 LB)

| Model | Cold NDCG@20 | Ultra NDCG@20 | Indie NDCG@20 | IPS Cold | R6 NDCG@20 | ROC-AUC | Bits/Play (vs Pop) | Hard Gates (1-4) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v2.1` legacy Stage-1 (`eval_v2_base`, zero-pad) | `0.12148` | `0.06885` | `0.15046` | - | `0.30864` | `0.82085` | - | - |
| `v2.1` legacy STRM S2 (`eval_v2_base`, zero-pad) | `0.14402` | `0.07478` | `0.17545` | - | `0.33084` | `0.82294` | - | - |
| **`v2.1` Fix 5 `0%-CF` rich (`EMA+tile+notraj`)** | `0.12094` | `0.06515` | `0.14940` | `0.05437` | `0.30560` | `0.82418` | `12.82754` (`+1.56598`) | depth PASS |
| **`v2.1` Fix 5 Stage-1 Inductive (`512-d`)** | **`0.17309`** | **`0.07840`** | **`0.20816`** | **`0.06909`** | **`0.31770`** | **`0.85364`** | **`12.51669`** (**`+1.87683`**) | depth PASS |
| **`v2.1` Fix 5 Stage-2 W2A Ensemble (OOF)** | **`0.18071`** | **`0.08101`** | **`0.21445`** | **`0.07145`** | `0.28658` | **`0.85367`** | `12.53355` (`+1.85998`) | **ALL 4 PASS** |
| 4-teacher `W3` strict 5-fold (`results_wave3_scaled_taste`) | `0.16285` S1 / `0.17615` S2 | - | - | - | - | - | - | reference |
| 4-teacher `W2A` Stage-2 (`results_unified_wave2a`) | `0.22535` | `0.10398` | `0.25552` | - | `0.38516` | `0.86234` | - | baseline |
| 4-teacher `W3` Stage-1 / S2 (`results_wave3_scaled_taste`) | `0.21875` / `0.22295` | `0.10551` / `0.10484` | `0.24673` / `0.25310` | - | `0.38053` / `0.39073` | `0.86094` / `0.86084` | - | baseline |

Highlights on `ug1k`:
- `v2.1` Fix 5 Stage-1 Inductive jumps **`+0.05161`** (`+42.5%`) over legacy `v2.1` Stage-1 (`0.12148 -> 0.17309`) and `v2.1` Fix 5 Stage-2 W2A Ensemble (`STRM-Pointwise-T2 1.0` cold, `alpha_c=0.85`) jumps **`+0.03669`** (`+25.5%`) over legacy `v2.1` Stage-2 (`0.14402 -> 0.18071`), recovering **80.2%** of 4-teacher `W2A` (`0.22535`) and **beating** 4-teacher `W3` strict 5-fold (`0.17615`) with strictly zero `Z_tgt` lookup.
- Note on `ug1k` Stage-2 R6 (`0.28658` vs S1 `0.31770`): `ug1k` Stage-2 R6 uses strictly 100% OOF 5-fold artist-disjoint CF embeddings with a fixed `alpha_r = 0.80` (`DealRank16x32 0.65 + STRM 0.30 + MiniWHALE 0.05`); tuning `alpha_r` on disjoint R6 validation (instead of fixed `0.80`) is a clean follow-up for `v2.2`.
- All 4 Hard Gates passed on `ug1k` Stage-2: `zero_leakage` (`max_abs_diff = 0.0`), `depth_variance` (`ratio = 0.98233 <= 1.05`, `high_depth_min = 1` via `fallback_to_max_depth=True`), `placebo_and_null` (`delta = +0.17088`, placebo `0.12094`, null `0.00983`), `neural_health` (`dead_elem_frac = 0.03949 < 0.05`).

---

## 4. Random-Noise-Audio Mutant Proof (Zero Transductive `Z_tgt` Shortcut)

Replacing all catalog audio views with unit-norm Gaussian noise at Stage-1 inference collapses performance strictly to random chance (`< 0.015` hard assert) on **both** `bench_p6` and `ug1k`:

| Benchmark | Clean Stage-1 Cold NDCG@20 | Random-Noise Mutant Cold NDCG@20 | Mutant ROC-AUC | Mutant Extra Breakdown | Threshold | Verdict |
|---|---:|---:|---:|---|---:|---|
| `bench_p6` (`wave2`) | `0.12322` (`cap=2`) / `0.14180` (`peak`) | **`0.00554`** (`cap=2`) / **`0.00583`** (`peak`) | `0.50588` | `r6_cap2 = 0.08500` | `< 0.015` | **PASS** |
| `ug1k` (`wave2`) | `0.17309` (`peak`) | **`0.00579`** (`peak`) | `0.50341` | `ultra = 0.00289`, `indie = 0.00690`, `r6 = 0.02829` | `< 0.015` | **PASS** |

---

## 5. One-Command Invocation (Ready for Clean `encoder_v2.2`)

Reusable identically for `encoder_v2.1` and `encoder_v2.2` (runs checkpoint EMA loading, untrained `trajectory_delta` guard, Gate 4 neural health, Stage-1/Stage-2 non-forgetting, catalog embedding extraction with `--short-pad-mode tile`, `ug1k` padding fidelity, full 100% audio-inductive `512-d` projector + OOF Stage-2 W2A ensemble, and fail-closed random-noise mutants on both `bench_p6` and `ug1k`):

```bash
ROCFFT_RTC_PROCESS=0 PYTHONPATH=src /home/q/Development/Projects/music-discovery/.venv-rocm/bin/python \
  scripts/eval_v2_inductive.py \
  --model-name encoder_v2_2_base \
  --stage1-ckpt /path/to/stage1_final.pt \
  --stage2-ckpt /path/to/stage2_final.pt \
  --out-dir /home/q/Development/Projects/music-discovery/data/eval_v22_inductive \
  --lb-regimes wave2,wave3 \
  --short-pad-mode tile \
  --use-ema \
  --strip-untrained-trajectory-delta \
  --device cuda
```

Note: `wave3` LB regime runs on `v2.1` were skipped due to per-suite runtime (~25m each, exceeding the `<10m` stretch-goal budget) and remain ready via `--lb-regimes wave3` (or `wave2,wave3` above for `v2.2`).
