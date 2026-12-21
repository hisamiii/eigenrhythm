# `#731` Architecture Specification: `V6E1` XLA-Native `EncoderV3-Chunk/AggNet` + `AudioHSTU-ColBERT`

**Status:** Design & CPU-verified implementation on branch `feat/eigen-731-v3-arch` (base `master = 8492728`).
**Goal:** Push 100% audio-inductive cold-start music discovery (`transductive_z_tgt_used=False`, zero item-ID lookup tables, `final_test` untouched) from `4T` (`~45-55%` of Bayes optimal) toward `70-80%` of true audio-inductive Bayes optimal, engineered natively for **TPU `V6E1` (`Trillium`, `32 GiB` HBM, `918 TFLOP/s` bf16, 100% static-shape XLA)** with full `G4`/`A100` GPU compatibility.

---

## 1. Strategic Pivot: Warm-Start from `#622b`, Zero Mandatory Offline Teachers

Because `#622b` (`v2.3.1-polish`, `234.8M` params) / `#714` with Audit #3 `P0-1` whitening (`lam = max(eps_ratio * mean_eig, 1e-7)`) already surpasses inductive `4T` on all cold-start headliners across `bench_p6` and `ug1k`, `#731` **skips re-extracting old 4T teachers (`MERT`/`CLAP2`/`OMAR-RQ`/`MuLan`/`HTDemucs`)** on the 300k-500k corpus.

The **primary `V6E1` training path** is continued end-to-end training from `#622b` using **only**:
1. **Raw audio** (full-length `W=4..6` chronological `15s` windows or `W=2` `30s` previews, padded to static `S_max=6`).
2. **Mega-taste graph** (`564,333` clean users, `154.3M` events, `ZeroLeakageBlocklist`-verified, `outputs/wave0_multi_source_mega`).
3. **Two primary teacher-free supervision signals (lean max-MFU default):**
   - Direct end-to-end audio-to-taste supervision through `AudioHSTU-ColBERT` + `k_causal=24` shared-pool + MoCo queue (`512`) 3-pass GradCache on `500k` tracks + `154.3M` events.
   - **Random variable-`W` crop dropout (default preview-to-full parity, 0 extra forward passes):** On `50%` of full-length tracks (`W=4..6`), randomly mask to a contiguous `W=2` (`30s`) slice inside the static `S_max=6` `window_mask` before Level-2 `SongStructureAggNet`, giving zero train/eval shift on 30s `bench_p6`/`ug1k` at full `V6E1` HBM & MFU.
   - **Gentle frozen `#622b` anchor**: `anchor_w = 0.05` on preserved acoustic heads (`mulan`, `clap2`, `mert`, `clap2_l`, `stream_compact`) and `0.0` on `v_taste_direct`, preventing catastrophic forgetting without capping taste gains.
   - **Opt-in DINO-A EMA self-distillation (`--enable-self-distill`, OFF by default):** Reserved for the final polish run; when enabled, an EMA copy of `EncoderV3` runs full-track `W=4..6` windows while the student runs a `W=2` `30s` crop.
4. **First-class optional encoder-only ASR vocal teacher hook (default disabled via `vocal_teacher_mask=0`):**
   - Primary optional slot: static-shape **encoder-only** hidden states from `Whisper-large-v3` (`1280-d`) or `Qwen3-ASR-1.7B` (1 static forward pass per track, zero slow autoregressive decoding) passed via `vocal_teacher_emb` + `vocal_teacher_mask` (`0` when absent so XLA shapes stay 100% static).
   - Additional optional static-masked slots (`MuQ-MuLan`, `BS-RoFormer` vocal/accomp/rhythm stems, `AcousticBrainz`/`allin1` descriptors) for ablation compatibility without dynamic control flow.

---

## 2. `EncoderV3-Chunk/AggNet` (`src/eigenrhythm/encoder_v3/`)

### 2.1 Level 1: Local `15s` Chunk Trunk (`EncoderV3ChunkTrunk`)
Matches `#622b` (`v2.3.1-polish`) tensor layout 1-to-1 for exact warm-start while baking Audit #6 stability ON by default:
- **Frontend:** `StereoMultiResFrontend` (stateless, 0 params, exact `240` channels: `96` mid-mel + `48` side-mel + `84` CQT + `12` energy; `dynamics[:, 8] == mix_db`).
- **Stem:** `MXUPatchAudioStem` (`patch=8`, `stride=6`, `240*8 = 1920 = 15*128`, `d_model=1024`, `stem_ffn_dim=2560`, `T_frames=1440 -> T_tok=240`).
- **Transformer Stack:** `12` x `PureRoPEDiffV2Block` (`d_model=1024`, `n_heads=8`, `n_kv_heads=4`, `head_dim=128`, `ffn_dim=3584 = 28*128`):
  - **Audit #6 stability defaults ON:** per-head RMSNorm `QK-Norm` (`use_qk_norm=True`), `SubLN` (`use_subln=True`), `FP32 RoPE` (`rope_fp32=True`), bounded `DiffV2` lambda (`diff_lambda_bounds=(0.05, 0.95)` on fresh init; `diff_lambda_bounds=None` on `#622b` warm-start to prevent 12-layer affine mutation!), `LayerScale` (`ls_attn`, `ls_ff`: `0.1` on fresh init; `1.0` on `#622b` warm-start so step-0 is identity!), and linear `DropPath` (`0.05` fresh / configurable). Permanently prevents `#622b`'s L10/11 SwiGLU `ff.w3` rank crush (`L11 tok_pr: 18.02`).
- **Preserved `#622b` Readout Heads & `pool_cf T=3.0`:**
  - Keeps all `#622b` heads (`mulan_emb 512`, `clap2_emb 512`, `mert_emb 512`, `clap2_l_emb 960`, `stream_compact 5x6x256`, `stem_active 6x4`, `dynamics_16 16`, `trajectory 6`, `acoustic_mrl_emb 256`, `cf_emb 512`).
  - Applies WSP-verified `pool_cf_temperature = 3.0` (configurable, cures `pool_cf` single-token collapse `eff_n: 13.7 -> 44.4 / 60`).

### 2.2 Multi-Layer Tap Routing & `M_a = 8` Disentangled `256-d` Aspect Adapters
Replaces the single-vector trunk crush (`PR = 367`) with `M_a = 8` specialized `256-d` unit-norm aspect vectors (`8 x 256 = 2,048` active dims, target composite `PR >= 950`):

| Index | Aspect Name | `#622b` Step-0 Seed Source | Tap Layers (`default`) | Role |
|---:|---|---|---|---|
| 0 | `v_timbre_inst` | `mert_emb` + `stream_compact[mix, other]` | `[4, 7, 10, 11]` | Instrumentation & timbral texture |
| 1 | `v_rhythm_groove` | `stream_compact[drums, bass]` + `dynamics_16` | `[4, 7, 10, 11]` | Transients, drums/bass groove, meter feel |
| 2 | `v_vocal_lyric` | `stream_compact[vocals]` + `mulan_emb` | `[4, 7, 10, 11]` | Singing style, multilingual phonology (+ optional Whisper/Qwen3-ASR hook) |
| 3 | `v_harmony_melody` | `mert_emb` + `stream_compact[other]` | `[4, 7, 10, 11]` | Pitch, chord progression, modal flavor |
| 4 | `v_production_era` | `clap2_emb` + `stream_compact[mix]` | `[4, 7, 10, 11]` | Fidelity, tape/lo-fi/DIY vs glossy mastering |
| 5 | `v_section_arc` | `acoustic_mrl_emb` + temporal std of `stream_compact` | `[4, 7, 10, 11]` | Intra-chunk structural contrast & dynamicity |
| 6 | `v_semantic_mood` | `mulan_emb` + `clap2_l_emb` | `[4, 7, 10, 11]` | High-level mood/aesthetic semantics |
| 7 | `v_taste_direct` | `cf_emb[:256]` (exact MRL-256 prefix) | `[4, 7, 10, 11]` | Unanchored end-to-end human-transition taste space (`0.0` in `0%-CF` mode) |

- **Non-Starving Residual Gating & Disentanglement (P0-4):** Each aspect computes `v_a = L2Norm(seed_proj_a(base_622b) + tanh(res_gate_a) * SwiGLU_adapter_a(tap_pool_a))` with orthogonal `seed_proj_a` init, staggered domain-prior `tap_logits` (early/mid layers for timbre/rhythm, upper/top layers for mood/taste), and `res_gate_a = 0.05` (above the `bf16` rounding floor; `strict_step0_parity=True` zeroes gates only for exact unit parity checks). `dynamics_16[:, 8]` (`mix_db`) is masked out before `v_rhythm_groove`, `SongStructureAggNet`, and `AudioHSTU` for exact `+6 dB` loudness invariance (`cos = 1.0000`).
- **Anti-Collapse & Cross-Aspect Decorrelation (Audit #6 P0-2 + P0-4):** Combines single-source-of-truth `compute_cross_head_vicreg_loss` (per-head batch-dual Gram uniformity + anti-cone guard) with rotation-invariant off-diagonal linear CKA / HSIC cross-aspect decorrelation (`compute_cross_aspect_decorrelation_loss`, `i != j` across all 8 aspect heads) computed full-batch on `U_static`.

### 2.3 Level 2: `SongStructureAggNet`
Operates over a static-shape window tensor `(B, S_max, ...)` (`S_max = 6` chronological `15s` windows; `W = 2` for `30s` previews padded to `S_max = 6` with boolean `window_mask: (B, 6)`), with optional static `W_total` active-window packing (`packed_window_cap` via `torch.topk` + `index_add`, P0-8) so padded zero slots consume zero `235M` trunk FLOPs:
- **Window Tokenization (P0-2 & P0-8):** Projects flattened `(8 * 256) + 16` (`mix_db`-masked) dynamics -> `d_agg = 512`, adds sinusoidal + MLP relative song-position embedding computed strictly within valid windows (`rp = (cumsum(wm) - 0.5) / valid_cnt`, guaranteeing `W=2` crops ALWAYS receive `[0.25, 0.75]` regardless of start offset!) and log-duration embedding `dur_mlp` (zero-masked whenever `valid_cnt <= 2` so `AggNet` cannot branch on clip length between 30s eval and `W=2` crops!).
- **2-Layer Pre-RMSNorm Transformer:** `d_agg = 512`, `n_heads = 8`, `ffn_dim = 1024`, `QK-Norm`, masked self-attention (self-diagonal unmasked on padded rows for zero `NaN` grads), non-starving `LayerScale` (`0.08` init).
- **Section-Asymmetry Weighting & Structural Gate:**
  - Learned window weights `w = softmax(asym_score(h_w) masked by window_mask)` (small `std=1e-2` final-layer init so `asym_scorer[1]` receives live step-0 gradients).
  - Song-level aspects: `aspects_song = L2Norm(final_aspect_proj @ (weighted_mean(aspects_chunk) + tanh(agg_gate) * proj(weighted_mean(h_w))))` with `agg_gate = 0.05` init.
  - Structural arc readout: `K_s = 4` learned cross-attention queries (`intro`, `body`, `peak`, `outro`) -> `arc_tokens: (B, 4, 256)`.

---

## 3. `AudioHSTU-ColBERT` (`src/eigenrhythm/audio_hstu/`)

### 3.1 Input Contract (Zero Item-ID Lookup Tables)
Consumes only `EncoderV3` outputs (`aspects: (*lead, 8, 256)`, `arc_tokens: (*lead, 4, 256)`, `dynamics_16: (*lead, 16)`) plus strictly causal behavioral signals:
- **4-Tier Graded Engagement Tokens:** `-2` (explicit hate / rapid-advance skip `5s <= dt < 60s`), `-1` (one-and-done rejection `>90d`), `+1` (exploratory play), `+2` (sticky adoption `>=3` plays across `>=2` sessions `>=24h`), `0` (padding / unknown).
- **Continuous Temporal & Session Context:** multi-scale `log1p(delta_prev_sec)`, `log1p(recency_sec)`, `session_id` relative gap (`session_id[i] - session_id[j]`), `session_boundary`, `log1p(play_count)`, `completion_ratio`.
- **Strict `ts[t+1]` Causality:** All inputs at position `t` are strictly `<= ts[t]`. Any forward-looking skip indicator on the final valid position `L_b - 1` is masked out inside the model (`_mask_last_valid_position`).
- **`0%-CF` Pure-Audio Mode:** Setting `pure_audio_only=True` (or `cf_keep_mask=0`) zeros aspect slot 7 (`v_taste_direct`) on both history and candidates and renormalizes `g_u` over aspects `0..6`.

### 3.2 Fast+Medium HSTU Transducer + Slow Memory Bank
- **Fast+Medium HSTU Stack (`L_fast = 256`, `d_model = 768`, `n_layers = 8`, `n_heads = 8`, `d_head = 96`):**
  - Pointwise-gated HSTU block (Zhai et al., ICML 2024 + P0-7): `U, V, Q, K = split(SiLU(W_uvqk(RMSNorm(x))))`, per-head `QK-Norm`, learned per-head `QK` scale, `FP32 RoPE`, additive causal relative attention bias from `log1p(|dt_i - dt_j|)` + `same_session(i, j)` + dual-timescale exponential decay (4 fast session heads + 4 medium 30-180d heads).
  - Strictly non-negative active-mass normalized pointwise attention (`softplus(scores) / active_mass`, eliminating `SiLU`'s negative valley and `1/L` fast-head crush at `L=256`, strictly masked for `j > i` or `~valid_mask[j]`, self-diagonal unmasked on padded rows for zero NaN grads), **per-head `RMSNorm(head_dim)`** before concatenating and gating `W_o(RMSNorm_h(attn @ V) * U)` + `LayerScale`.
- **Slow Memory Bank (`L_slow <= 4,096` -> `K_long = 16` persistent prototypes):**
  - 2-layer cross-attention compressor (`K_long = 16` queries, `d_slow = 512`, `n_heads = 8`, `QK-Norm`) over padded slow-history summary tokens (`slow_aspects`, `slow_play_count`, `slow_sticky_flag`, `slow_mask`), outputting `16` persistent multi-interest tokens projected to `d_model = 768` so `Q4` eclectic users never lose long-term taste islands. Handles all-False `slow_mask` cleanly (`0.0` residual, zero NaN).

### 3.3 Aspect-Routed ColBERT MaxSim + Eval-Only `top5_csls` + `SkipVetoHead`
- **Positive Prototypes (`K_u = 24`, configurable `16..32`):** Cross-attend `K_u` learned queries over positive (`+1/+2`) `[hist_ctx ; slow_bank]`, followed by 1 lightweight self-attention coordination layer across the `K_u=24` prototypes (P1) -> `q_pos: (B, K_u, 8, 256)` (unit-norm per aspect) + per-user aspect gate `g_u = softmax(gate_mlp(user_summary)) in Delta^8`.
- **Aspect-Routed ColBERT MaxSim (smooth-to-sharp `maxsim_temp: 0.12 -> 0.03` via 0-d device buffer, zero XLA recompiles):**
  $$\text{sim}_{\text{raw}}(u, c) = \sum_{a=0}^{7} g_{u,a} \cdot \tau \log\sum_{m=1}^{K_u} \exp\!\left(\frac{\langle q_{u,m,a}, v_{c,a} \rangle}{\tau}\right) + \gamma_{\text{arc}} \cdot \max_{r \in \{1..K_s\}} \langle q_{u,\text{arc}}, s_{c,r} \rangle$$
- **Eval-Only `top5_csls` Anti-Hubness (P0-1 + Blocker 2A):** Disabled by default during training (`apply_csls_in_train=False`, strictly `.detach()`ed if opted in) so autograd never repels positives from their own genre cluster; active at `eval()` with invalid candidate/MoCo slots masked to `-inf` (`0.0` contamination & `0.0` grad leak).
- **Foldable Linear Item Projection (`W_item_a`, P0-5):** Frozen to exact identity `I` during joint co-training (`freeze_item_proj_in_joint=True`) so `EncoderV3.agg_net.final_aspect_proj` is the single uniformity-regularized linear head; unfrozen (with uniformity + decorrelation regularization) ONLY in `hstu_only` Phase-1 warmup. `fuse_item_projection_into_encoder(encoder_v3, audio_hstu, extra_rotations=R)` folds strictly linear zero-bias `W_item_a @ R_a` into `final_aspect_proj` (`max_abs_diff < 1e-5`) and fails closed on non-zero affine `PCAWhitener` `-mu` shifts (kept explicit at eval/serving).
- **`SkipVetoHead` (`K_neg = 6`, configurable `4..8`, P0-6):** Cross-attends `K_neg` negative prototypes STRICTLY over Tier `-2` (explicit hate + causal skip proxy masked on `L_b - 1`) — Tier `-1` (one-and-done) is explicitly excluded from `SkipVetoHead` and routed exclusively to soft negative margin (`oad_margin_weight=0.18`).
- **Calibrated Loss (P1):** Sampled-softmax `log-Q` popularity-debiased InfoNCE (`-log_q_cand` from train-only empirical frequencies) + prototype load-balancing & orthogonality diversity loss across `K_u=24` (replacing redundant ListNet) + Tier `-1` one-and-done soft-negative margin (`w=0.18`) + Tier `-2` skip-veto margin (`w=0.25`). Single bounded trainable `logit_scale <= 32` with `temperature = 1.0` frozen during training (post-hoc val calibration only).

---

## 4. Parameter Counts, `V6E1` (`32 GiB`) HBM Budget & XLA Static-Shape Invariants

### 4.1 Exact Parameter Budget (Verified CPU Counts, Production `base` Presets)

| Component | Key Dims | Exact Params | Trainable in Stage-2 (`unfreeze_top=4`) |
|---|---|---:|---:|
| `EncoderV3` Level-1 Trunk (`#622b` warm-start) | `d=1024, L=12, 8Q/4KV, ffn=3584, mxu_patch` | `234,838,551` (`234.84M`) | `95,813,991` (`layers[8..11]` + heads + `cf_branch`) |
| `EncoderV3` `M_a=8` Tap Aspect Adapters | `8 x (4-layer tap + SwiGLU 1024->512->256 + seed)` | `17,282,302` (`17.28M`) | `17,282,302` (100%) |
| `EncoderV3` Level-2 `SongStructureAggNet` | `2L, d=512, H=8, ffn=1024, K_s=4, final_aspect_proj` | `9,136,537` (`9.14M`) | `9,136,537` (100%) |
| `EncoderV3` Optional Teacher Projs (training-only) | `Whisper-v3 1280` + optional slots | `1,277,952` (`1.28M`) | `1,277,952` (100%) |
| **Total `EncoderV3-Chunk/AggNet`** | | **`262,535,342` (`262.54M`)** | **`123,510,782` (`123.51M`)** |
| `AudioHSTU-ColBERT` (`base`, `35-50M` target) | `8L HSTU d=768, 2L Slow d=512, K_u=24 + 1L SelfAttn, K_neg=6, W_item` | **`49,402,987` (`49.40M`)** | **`48,878,699` (`48.88M`, `W_item` frozen in joint)** |
| **Combined End-to-End System** | | **`311,938,329` (`311.94M`)** | **`172,389,481` (`172.39M`)** |

### 4.2 `V6E1` (`32 GiB` HBM, `918 TFLOP/s` bf16) Memory & Compute Budget
Config: `B = 32` users, `L_fast = 256`, `L_slow = 256` (pre-aggregated from `<=4,096`), `k_causal = 24` (`768` transitions/step), `U_static = 1024` unique tracks, `micro_bs = 16`, `S_max = 6` windows (`W=2` or `W=6`), MoCo queue `Q = 512`, `bf16` autocast + selective grad checkpointing:

| Memory Bucket | Sizing | HBM (`GiB`) |
|---|---|---:|
| Model weights (`EncoderV3` + `AudioHSTU`, bf16 + fp32 master for trainable `170.56M`) | `309.6M * 2B + 170.6M * 4B` | `1.21 GiB` |
| Frozen `#622b` anchor refs (pre-cached; optional `--enable-self-distill` EMA `+0.52 GiB`) | pre-cached refs (`0.00 GiB` HBM) | `0.00 GiB` |
| AdamW FP32 moments (`m, v` for `170.56M` trainable params) | `170.6M * 8B` | `1.36 GiB` |
| Pass-1/3 `EncoderV3` micro-batch activations (`micro_bs=16, S_max=6, T=128..240`, grad-ckpt) | `bf16` | `~4.80 GiB` |
| Pass-2 `AudioHSTU-ColBERT` activations (`B=32, L=256, C=1024+512`) | `bf16` | `~3.40 GiB` |
| `Z_leaf` + `G_z` GradCache tables + MoCo ring buffer (`Q=512, 8x256`) | `fp32/bf16` | `~0.65 GiB` |
| XLA HLO compilation workspace & buffers | headroom | `~4.50 GiB` |
| **Estimated Peak HBM (lean default)** | **49.8% of 32 GiB (`16.08 GiB` safety margin)** | **`~15.92 GiB / 32.0 GiB`** |

Compute per step: `EncoderV3` (`U=1024`, `W=2` avg, `T=128` MXU-aligned drop) ~`85 TFLOPs` + `AudioHSTU` (`B=32, L=256`) ~`12 TFLOPs` -> **~97 TFLOPs/step** (~`0.24-0.35s/step` at `30-45%` MFU on `V6E1` `918 TFLOP/s`, supervising `768` transitions/step = `1.54M` transitions in 2,000 steps).

### 4.3 Mandatory XLA Static-Shape Invariants
1. **Zero dynamic control flow on tensor values:** No `if mask.any():`, no `.item()`, no `.nonzero()`, no `torch.unique()` inside compiled forward/backward/loss steps.
2. **Static window padding:** Always pass `feats: (B, S_max, 240, T_frames)` + `window_mask: (B, S_max)` (`S_max=6`); `W=2` crops set `window_mask[:, 2:] = False`.
3. **Static teacher masking:** Optional teacher losses multiply by static `teacher_mask: (B,)` with safe `denom = mask.sum().clamp_min(1.0)` and `torch.where(mask.sum() > 0, loss, zero)`.
4. **Static GradCache micro-batches:** `U_static` is always an exact multiple of `micro_bs`; overflow tracks fall back deterministically to cached embeddings outside the XLA graph.
5. **XLA-safe optimizer & EMA:** Never call `xla_tensor.fill_(py_float)` or `_foreach_lerp_` on XLA; pass `DeviceData` 0-d tensors for LR/EMA decay (`encoder_v2/distill.py` helpers).
6. **Whitening (`P0-1`):** Built-in evaluation/offline whitening calls `fit_whiten_allow_only(..., eps_ratio=0.02)` (Audit #3 `P0-1` eigen-scaled `lam = max(0.02 * mean_eig, 1e-7)`).

---

## 5. Falsifiable Kill-Criteria per Component

All evaluations strictly obey `transductive_z_tgt_used=False`, `final_test_touched=False`, all 4 `eval_harness.py` hard gates (`zero_leakage`, `depth_variance <= 1.05`, `beats_placebo_and_null`, `neural_health <5% dead grads`), and Gaussian noise mutants (`auc ~ 0.50`, `cold < 0.015`).

| Component | Verification Gate / Pilot | Falsifiable Kill-Criterion |
|---|---|---|
| `#622b -> EncoderV3` Warm-Start | Step-0 parity check on `ug1k` VAL | **KILL** warm-start loader if step-0 `#622b` acoustic outputs drift `> 1e-4` (strict mode) or VAL `PA` drops `> 0.001` at step 0. |
| `M_a=8` Aspect Adapters + Gram Uniformity | 500-step `V6E1` pilot (`ug1k` VAL) | **KILL** aspect routing if composite `PR < 650` by step 500 or if any aspect collapses to `mean_pair_cos > 0.35` (`v_taste_direct`, `v_semantic_mood`). |
| `SongStructureAggNet` + DINO-A Preview Parity | Full-track (`W=6`) vs 30s (`W=2`) VAL | **KILL** Level-2 AggNet if 30s `ug1k` VAL `NDCG@20` regresses by `> 0.002` vs chunk-only OR fails to beat chunk mean-pool by `>= +0.010` on full-track held-out retrieval. |
| `AudioHSTU-ColBERT` + `SkipVetoHead` + `top5_csls` | Mega-taste (`564k` users) VAL screen | **KILL** if standalone `0%-CF` fails to beat `0.145` on `ug1k` / `0.075` on `bench_p6`, OR if `SkipVetoHead` degrades `ultra` by `> 0.002`, OR if `depth_gate > 1.05`. |
| End-to-End `V6E1` GradCache (`k_causal=24` + MoCo) | 1,000-step `V6E1` run (`~40 CU`) | **KILL** / re-tune anchor if `ug1k PA < 0.155` or `bench_p6 S1/unified < 0.140` by 50% budget, or if MFU `< 25%` on preflight single-batch profile. |
