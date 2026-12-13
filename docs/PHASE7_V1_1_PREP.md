# Phase 7 `eigenrhythm-encoder-v1` v1.1 Architecture & Training Prep

**Date:** 2026-12-13  
**Status:** Local CPU Prep Complete (`#543`) — Ready for User Morning Review & Ear-Test before launching Phase 7 GPU Distillation (`#530`). **Zero Colab GPU hours spent.**  
**Grounded Against:** [`docs/ADVERSARIAL_AUDIT_2026.md`](ADVERSARIAL_AUDIT_2026.md) & [`docs/BENCHMARK_P6F_PROBES.md`](BENCHMARK_P6F_PROBES.md).

---

## 1. Minimalist v1.1 Architecture Specs (Surviving Red-Team Upgrades Only)

Every speculative / bloated proposal rejected in the adversarial audit (`LAST` looping, `TTT`, `LoopCD-Hidden`, `Delta-MHAR`, `mHC`, `Gated Attention`, `Register Tokens`, `Zipformer`, `AudioRWKV`, `PHI-S`, `LeJEPA/SIGReg`, `SF-NorMuon`, `SignRot`, `CLAP-music`, `Meta Audiobox Aesthetics`) was **permanently excluded**. Only the six high-ROI, zero-risk upgrades were cleanly integrated into `src/eigenrhythm/encoder_v1/`:

1. **Verified Stage 1 Teacher Ensemble (`model.py`, `distill.py`, `datasets.py`):**
   - `MuQ-MuLan` (`512-d`, whitened) -> serving head `mulan_emb`
   - **`CLAP2-L`** (`laion/clap2-large-audioxl-s1B`, `512-d` whitened `drop_pc1=True, power=0.50`) -> training-only Stage 1 head `clap2_teacher` (promoted in `#542`: `+19.7%` Cold / `+26.0%` Sticky on strict 0-play artists)
   - **`MERT-v1-330M`** (`3` layer groups x `1024-d`) -> training-only Stage 1 head `mert_teacher_groups`
   - Loudness-clean `OMAR-RQ` (`K=6 x G=3 x 1024-d` full-mix + masked `HTDemucs` 4-stems) -> training-only `TeacherDistillProjector`
   - **Permanently dropped:** `laion/larger_clap_music` and `facebook/audiobox-aesthetics`.
2. **Fused Single `n_fft=2048` Stereo STFT Frontend (`frontend.py`):**
   - Replaced 3 redundant STFT passes (`mid` 1024 + `side` 1024 + `mid` 2048) with **one single batched `n_fft=2048` stereo STFT** over `[mid, side]` plus one fused GEMM (`mid_proj_fb` `(1025, 184)` for Mid Mel + CQT + 4 energy bands).
   - Preserves exact output shapes `(B, 240, 1440)` and `(B, 1440, 4)`, exact mono invariance, and `-20 dBFS` loudness invariance with true raw loudness preserved in `aux_stats[..., 0]`.
3. **`QK-Norm` + Per-Head Learned Layer-Weighting (`model.py`):**
   - Pure-PyTorch ONNX-friendly `RMSNorm` applied to `Q` and `K` inside every unshared RoPE Macaron Conformer attention block (`1,536` floats total on `base`, `1,280` on `nano`).
   - `WavLM`/`MERT`-style `PerHeadLayerWeighting(num_layers)` (`nn.Parameter(torch.zeros(L))` softmax weights — `12` floats/head on `base`, `10` on `nano`) for each of the 5 serving head families (`stream`, `gate`, `mulan`, `cf`, `dynamics`) so timbre/stem/semantic/CF heads pull automatically from their optimal depth.
4. **Matryoshka (`MRL`) Nested `[64, 128, 256]` `cf_emb` Head (`model.py`, `distill.py`):**
   - `Stage2SigLIPTasteLoss` supervises L2-normalized nested prefixes `cf_emb[:, :64]`, `cf_emb[:, :128]`, and `cf_emb[:, :256]` simultaneously (`loss_siglip_d64`, `loss_siglip_d128`, `loss_siglip_d256`).
   - Downstream 1M-track coarse catalogs can index **64-d INT8 `cf_emb`** in **`~64 MB` (`61.0 MiB`)** (4x smaller than 256-d INT8!).
5. **`AdamW + WSD (Warmup-Stable-Decay) + ModelEMA` & Safe Colab Sniping (`distill.py`, `train_colab.py`):**
   - `build_wsd_scheduler` (linear warmup -> flat anytime-interruptible plateau -> final 15% cosine decay) + `ModelEMA` (`decay=0.999` with warmup-adjusted effective decay) wired directly into `stage1_train_step`, `stage2_train_step`, and remote Colab workers.
   - `train_colab.py` enforces exact priority sniping **`H100 -> G4 -> A100 -> V6E1`** (strictly rejecting `L4` and `T4`), fixed-shape batching (`drop_last=True`) + `torch_xla` support for `V6E1` TPU readiness, and `stop_named_colab_session` in `finally:`.
6. **DINO-Style `e-means` Cluster-Balanced Curation Loader (`datasets.py`):**
   - `fit_emeans_clusters` (`faiss.contrib.e_means` / `faiss.Kmeans` if installed, clean deterministic PyTorch/NumPy mini-batch spherical k-means fallback), `deduplicate_by_cluster`, `compute_cluster_balanced_weights` (`w_i ~ |c_i|^(beta - 1)`), and `ClusterBalancedCuratedSampler` (with `sample_cluster_hard_negative_batch`) so popular genres never drown out underground niches across `FMA-large` + `MTG-Jamendo` + `ListenBrainz`.

---

## 2. Exact Parameter Budgets (`base` vs `nano`)

| Tier | `d_model` | Layers | Heads | `ffn_dim` | Serving Params (ONNX) | Stage 1 Teacher Heads (Train-Only) | Total Train Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`nano`** | 320 | 10 | 5 | 640 | **17,966,854 (17.97M)** | 4,424,192 (4.42M) | 22,391,046 (22.39M) |
| **`base`** | 768 | 12 | 12 | 1536 | **114,929,696 (114.93M)** | 7,639,040 (7.64M) | 122,568,736 (122.57M) |

- Total serving parameter overhead of `QK-Norm` + `PerHeadLayerWeighting` vs v1.0: **`+1,596` params (`+0.0014%`) on `base`** and **`+1,330` params (`+0.0074%`) on `nano`**.

---

## 3. Fused Single `n_fft=2048` STFT Frontend Latency Benchmark (`threads=8`, `nice -n 5`)

Measured locally on **flowz13** (`AMD Ryzen AI MAX+ 395`, `CPUExecutionProvider`, `intra_op_num_threads=8`, opset 18):

| Frontend Variant | STFT Passes | ONNX `1x15s` Chunk Median | ONNX `3x15s` Track Median | Speedup (`3x15s`) |
|---|---:|---:|---:|---:|
| v1.0 Dual-STFT (`1024` mid + `1024` side + `2048` mid) | 3 | 90.91 ms | 291.07 ms | baseline |
| **v1.1 Fused Single Stereo `n_fft=2048` STFT** | **1** | **81.12 ms** (`-10.8%`) | **244.11 ms** (`-16.1%`, `-47.0 ms`) | **1.19x** |

---

## 4. ONNX Opset 18 Dynamic INT8 Export, Size, Latency & Parity (`threads=8`, `nice -n 5`)

Exported cleanly to `/tmp/enc_v1_1_onnx` (deleted after benchmark; zero `.onnx` binaries committed). Keeping the two tiny constant frontend DSP filterbank `MatMul` nodes (`mid_proj_fb`, `mel_side_fb`) in FP32 while dynamically quantizing the full Conformer backbone + heads to `QUInt8` achieves **`> 0.99985` cosine parity across EVERY head AND EVERY MRL `cf_emb` prefix**:

| Tier | Precision | ONNX Size (MB) | Min Cosine vs PyTorch | `cf_emb` MRL Parity (`d64` / `d128` / `d256`) | `1x15s` Chunk Median (ms) | `3x15s` Track Batched Median (ms) | Chunk / Track RTF |
|---|---|---:|---:|---|---:|---:|---:|
| **`nano`** (17.97M) | FP32 | 71.25 | 1.000000 | `1.000000 / 1.000000 / 1.000000` | 95.54 | 292.45 | 157.0x / 153.9x |
| **`nano`** (17.97M) | FP16 (weights) | 36.59 | 1.000000 | `1.000000 / 1.000000 / 1.000000` | - | - | - |
| **`nano`** (17.97M) | **INT8 (dynamic)** | **22.37** | **0.999875** | **`0.999868 / 0.999877 / 0.999875`** | **93.71** | **257.13** | **160.1x / 175.0x** |
| **`base`** (114.93M) | FP32 | 441.10 | 1.000000 | `1.000000 / 1.000000 / 1.000000` | 123.06 | 373.14 | 121.9x / 120.6x |
| **`base`** (114.93M) | FP16 (weights) | 221.66 | 1.000000 | `1.000000 / 1.000000 / 1.000000` | - | - | - |
| **`base`** (114.93M) | **INT8 (dynamic)** | **119.74** | **0.999876** | **`0.999856 / 0.999873 / 0.999876`** | **111.58** | **357.14** | **134.4x / 126.0x** |

### Exact Per-Head INT8 Cosine Parity (`encoder_v1` v1.1)

| Output Head | Shape | `nano` INT8 Cosine | `base` INT8 Cosine |
|---|---|---:|---:|
| `stream_compact` | `(B, 5, 6, 256)` | 0.999949 | 0.999942 |
| `stem_active` | `(B, 6, 4)` | 1.000000 | 1.000000 |
| `mulan_emb` | `(B, 512)` | 0.999924 | 0.999887 |
| `cf_emb` (full 256-d) | `(B, 256)` | 0.999875 | 0.999876 |
| `cf_emb[:64]` (MRL coarse) | `(B, 64)` | 0.999868 | 0.999856 |
| `cf_emb[:128]` (MRL mid) | `(B, 128)` | 0.999877 | 0.999873 |
| `dynamics_16` | `(B, 16)` | 0.999980 | 0.999918 |
| `trajectory` | `(B, 6)` | 0.999997 | 0.999997 |

### Storage Footprint (100k / 1M Tracks)
- **Full `track_compact` INT8 index (all 5 streams + gates + MuLan + CF + dynamics):** `8,580 B/track` (`8.38 KiB`) -> **`818.25 MiB` / 100k tracks** (`21.85x` smaller than `embeddings_v2` fp16).
- **Coarse `MRL-64` INT8 `cf_emb` index (for instant global ANN retrieval):** `66 B/track` (`64` int8 + `2` fp16 scale) -> **`~63 MiB` / 1M tracks**.

---

## 5. Phase 7 (`#530`) Launch Readiness Checklist (Pending User Greenlight)
- [x] Verified Stage 1 teacher ensemble locked (`MuQ-MuLan` + `CLAP2-L` + `MERT-v1-330M` + loudness-clean `OMAR-RQ` mix & 4-stems)
- [x] Minimalist v1.1 architecture implemented & unit-tested (`QK-Norm`, per-head layer weighting, fused single STFT, MRL `[64, 128, 256]`)
- [x] `AdamW + WSD + ModelEMA` + `e-means` cluster-balanced curation loader verified
- [x] Colab sniping hardened to `H100 -> G4 -> A100 -> V6E1` (zero `L4`/`T4` fallback, `drop_last=True` TPU fixed-shape ready, `stop_named_colab_session` cleanup)
- [x] ONNX opset 18 dynamic INT8 verified (`> 0.99985` parity across every head + MRL prefix, `134.4x` chunk / `126.0x` track RTF on `base`, `160.1x` / `175.0x` on `nano` at `threads=8`)
- [ ] **Awaiting user morning ear-test & explicit greenlight before starting `#530` Colab extraction/distillation.**
