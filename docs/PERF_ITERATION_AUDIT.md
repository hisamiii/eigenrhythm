# EigenRhythm End-to-End Performance & Iteration-Speed Audit

Empirical profiling, root-cause diagnosis, and implemented CPU speedups across the entire EigenRhythm ML research loop:
1. Local CPU benchmark & scoring stack (`bench_1k_p6.py`, `phase6g.py`, `fast_eval.py`, `eval_suite.py`, `unified_v3.py`, `setrank_v2.py`, `reranker_v1.py`, `heads_v2.py`, `frontier_models.py`, `phase6e.py`, `phase6f_probes.py`, `external_lb_cf.py`)
2. Colab GPU training, distillation & teacher-extraction pipelines (`encoder_v1/{train_colab,datasets,distill,model,augs}.py`, `bench/{extract_teachers_p6e,extract_teachers_p6f_probes,extract_colab}.py`, `audio/encoders_v2.py`)
3. Local inference & serving path (`audio/chunks.py`, `encoder_v1/export_onnx.py`, `server/app.py`, `model/recommend.py`)

All local measurements were collected on **flowz13** (ROG Flow Z13, **AMD Ryzen AI MAX+ 395**, 16 physical Zen 5 cores / 32 threads, AVX-512 + AVX-512-BF16, 128 GB unified RAM, Arch Linux, Python 3.13, NumPy 2.5.5 w/ `scipy_openblas64`, PyTorch 2.15.0+cpu, SciPy 1.18.1, ONNX Runtime 1.32.0) reading `/home/q/Development/Projects/music-discovery/data/bench_p6` (10,247 tracks, 1,000 held-out eval users, 258 corpus eval users) strictly read-only.

---

## Executive Summary: Measured Local CPU Before vs After

All implemented optimizations preserve strict numerical & metric parity (`0.000e+00` max metric diff across all `evaluate_model_1k` and `evaluate_scores` metrics; `<= 4.3e-7` max diff on EB-Ridge weights; `<= 1.5e-8` cosine diff on PCA whitening).

| Stage / Operation | Baseline (Unset Env) | Baseline (`OPENBLAS=16`) | Optimized (Auto-Configured) | Speedup vs `OPENBLAS=16` (vs Default) | Verified Parity |
|---|---:|---:|---:|---:|---|
| `build_multiteacher_audio_views` (10,247 tracks) | `> 180.0s` (livelock) | `46.012s` | **`6.661s`** | **6.9x** (**>27x**) | `<= 1.5e-8` cosine |
| `whiten_clap2_views` (3-scale CLAP2-L) | `~14s` | `4.298s` | **`1.346s`** | **3.2x** | `0.000e+00` cosine |
| `fit_external_taste_precision` (12 views, 25k users) | `~12s` | `10.15s` (`0.846s x 12`) | **`4.39s`** (`0.49s` + `11 x 0.35s`) | **2.3x** | `0.000e+00` (exact) |
| `fast_ridge_weights_for_view` (1k users, 512d) | `6.195s` (1t) / `5.918s` (16t) | `3.354s` (8t) | **`0.612s`** | **5.5x** (**10.1x vs 1t/16t**) | `<= 4.3e-7` |
| `EigenRhythmUnifiedV3.score_components` (1k users, +LOO, 8 views) | `162.598s` (8t) | `135.332s` (16t) | **`35.267s`** (16t) | **3.8x** (**4.6x vs 8t**) | `mean=4.6e-7`, **metric diff `0.0`** |
| `build_setrank_features` (1k users x Top-500, 47 feats) | `29.386s` | `29.386s` | **`6.526s`** | **4.5x** | `mean=4.5e-8`, 46/47 cols `<= 1e-5` |
| `build_setrank_features` (12k train users extrapolated) | `352.6s` (5.9 min) | `352.6s` | **`78.3s`** (1.3 min) | **4.5x** | identical |
| `build_top_k_rerank_features` (1k users x Top-200) | `13.162s` | `13.162s` | **`3.345s`** | **3.9x** | `<= 6.7e-6` all cols |
| `evaluate_model_1k` (1k users, cap=2, w/ R6) | `17.825s` | `17.825s` | **`0.990s`** | **18.0x** | **`0.000e+00` exact** |
| `evaluate_model_1k` x 10 models (full benchmark ladder) | `178.3s` (3.0 min) | `178.3s` | **`9.9s`** | **18.0x** | **`0.000e+00` exact** |
| `evaluate_scores` (`fast_eval.py`, 258 users, all regimes) | `3.204s` | `3.204s` | **`0.175s`** | **18.3x** | **`0.000e+00` exact** |
| `SetRankV2` `train` (1ep, 1k users) / `predict` (1k) | `10.257s` / `1.658s` | `10.257s` / `1.658s` | **`8.504s`** / **`1.144s`** | **1.2x** / **1.45x** | fused `F.rms_norm` |
| `fit_external_easer_B` (10,247 x 10,247 Cholesky+inv) | `9.722s` (8t) | `9.163s` (16t) | **`5.753s`** (16t) | **1.6x** | exact |
| `chunks.frame_features` (4-min track STFT/flux) | `688.58ms` | `688.58ms` | **`247.92ms`** | **2.78x** | `rms=0.0`, `flux<=6.1e-5` |
| ONNX Runtime `nano` INT8 default session (`export_onnx.py`) | `366.8ms` (32t) / `228.0ms` (16t) | `228.0ms` (16t) | **`162.6ms`** (8t cap) | **1.4x** (**2.3x vs 32t**) | bit-exact |

**End-to-end impact on a full Phase 6g iteration cycle (without re-training SetRankV2 from scratch):**
- **Before (default env)**: `>180s` (view whitening livelock) + `163s` (Stage-1 main) + `163s` (Stage-1 R6) + `118s` (4x eval/val SetRank features) + `178s` (10x `evaluate_model_1k`) + `32s` (10x `evaluate_scores`) = **>14 minutes** (and **~9.5 minutes** even with manual `OPENBLAS_NUM_THREADS=16`).
- **After (out-of-the-box, zero env vars required)**: `8.0s` (views) + `70.5s` (2x Stage-1) + `~18s` (val/eval SetRank features with shared `precomputed_W`) + `9.9s` (10x `evaluate_model_1k`) + `1.8s` (10x `evaluate_scores`) = **~1.8 minutes** (**5.3x faster than tuned baseline, ~8x+ faster than default env**).

---

## Area 1: Local CPU Benchmark & Scoring Stack

### 1.1 Systemic Zen 5 OpenBLAS Thread Oversubscription (12x-67x Slowdown)
- **Measured before**: With `OPENBLAS_NUM_THREADS` unset (the default when running `python -m eigenrhythm.bench...`), `scipy_openblas64` spawns **32 busy-wait SMT threads** that collide with PyTorch's OpenMP thread pool.
  - `build_multiteacher_audio_views`: **>180s** (hung past timeout at 1,762% CPU) vs `46.01s` at `OPENBLAS_NUM_THREADS=16`.
  - `(10247, 2048)` covariance + `eigh` (`torch`): **54.492s** (32t) vs **0.816s** (16t) = **66.8x slowdown**.
  - `(10247, 2048)` covariance + `eigh` (`numpy`): **9.993s** (32t) vs **0.858s** (16t) = **11.6x slowdown**.
  - `(10247, 512)` covariance + `eigh` (`numpy`): **2.254s** (32t) vs **0.061s** (16t) = **37.0x slowdown**.
  - `fit_catalog_taste_clusters`: **0.633s** (default) vs **0.219s** (16t) = **2.9x slowdown**.
- **Root cause**: OpenBLAS spins across all 32 logical SMT threads on Zen 5, contending for execution ports and OS scheduler slots with PyTorch OpenMP barriers.
- **Implemented fix**:
  - `src/eigenrhythm/__init__.py`: sets `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, and `OMP_NUM_THREADS` via `os.environ.setdefault` to physical core count (`min(16, logical // 2)` = 16 on Zen 5), AND calls `threadpoolctl.threadpool_limits(limits=16, user_api="blas")` if `numpy`/`scipy` was already imported before `eigenrhythm`.
  - `src/eigenrhythm/device.py`: added `physical_cpu_count(max_cores=16)` and `configure_cpu_threads(torch_threads=..., blas_threads=...)`; wired into `bench_1k_p6.py` and `phase6g.py`.

### 1.2 Multi-Teacher PCA Whitening (`frontier_models.py`, `phase6e.py`, `phase6f_probes.py`)
- **Measured before**: `build_multiteacher_audio_views = 46.012s` (at 16t), `whiten_clap2_views = 4.298s`.
- **Root cause**:
  1. `pca_whiten_embeddings` ran full thin SVD `np.linalg.svd(Z, full_matrices=False)` on tall `(10247, 2048)` and `(10247, 512)` matrices instead of symmetric eigendecomposition on the `(D, D)` covariance matrix `cov = (Z.T @ Z) / (N - 1)`:
     - Microbenchmark `(10247, 2048)`: `np.linalg.svd = 31.247s` vs `cov + eigh = 0.858s` (**36.4x faster**).
     - Microbenchmark `(10247, 512)`: `np.linalg.svd = 4.382s` vs `cov + eigh = 0.061s` (**71.8x faster**).
  2. `build_multiteacher_audio_views` decomposed identical matrices multiple times for different `eps_ratio` scales: 3x on `mu_mean` (`mu_s`, `mu_m`, `mu_l`), 2x on `clap_mean` (`clap_s`, `clap_m`), 2x on `mert_cat` (`mert_s`, `mert_m`). Similarly `whiten_clap2_views` fit `PCAWhitener` 3x on `c_mean`.
- **Implemented fix**:
  - Added `_pca_eigenbasis` (uses `cov + np.linalg.eigh` when `N > 2*D` with deterministic column sign canonicalization) and `pca_whiten_multi_scale` (computes one shared eigenbasis + projection `Z @ V[:, :k]` across all `eps_ratios`).
  - Updated `phase6e.py` (`build_multiteacher_audio_views`) and `phase6f_probes.py` (`whiten_clap2_views`) to reuse one fit per source matrix.
- **Measured after**: `build_multiteacher_audio_views = 6.661s` (**6.9x faster**), `whiten_clap2_views = 1.346s` (**3.2x faster**); cosine matrix parity `0.000e+00` to `1.49e-8`.

### 1.3 External Taste Precision Estimation (`external_lb_cf.py`)
- **Measured before**: `0.846s` per view (`~10.15s` across 12 views).
- **Root cause**: Every call reopened and decompressed `ext_lb_train_40k.npz` and rebuilt the `(40956, 10247)` filtered CSR matrix from scratch even when called 12 times on the exact same file and exclusion mask.
- **Implemented fix**: Added `@lru_cache(maxsize=4)` helper `_load_filtered_taste_csr` keyed on `(resolved_path, mtime_ns, size, n_items, excl_tracks, excl_artists, max_users, min_items, seed)`.
- **Measured after**: Cold call `0.489s`, cached calls `0.354s` -> 12 views in **`4.39s`** (**2.3x faster**, bit-identical).

### 1.4 Stage-1 `EigenRhythmUnifiedV3` Scoring & EB-Ridge Solver (`unified_v3.py`, `heads_v2.py`)
- **Measured before**: `162.598s` (8t) / `135.332s` (16t) for 1,000 users across 8 views with LOO artist coherence (`16` view-scoring passes).
  - **cProfile breakdown (162.60s)**:
    - `_score_one_view_unified` body (14,000 skinny `E_ev @ Xp.T` GEMMs + 14,000 `sim_c` allocations): `98.779s` (60.8%)
    - `torch.topk` (28,000 calls: 2x per view because `k=5` and `k=15` ran separately AND local + CSLS ran separately): `51.386s` (31.6%)
    - `torch.linalg.solve` (6,000 unbatched `(512, 512)` LU solves): `6.763s` (4.2%)
  - `fast_ridge_weights_for_view` (1k users, 512d) thread sweep: `1t=6.195s`, `4t=3.634s`, `8t=3.354s`, `16t=5.918s` (OpenMP barrier overhead made 16t slower than 8t!).
- **Implemented fixes**:
  1. **`solve_eb_ridge_weights_fast`** (`unified_v3.py`, also wired into `reranker_v1.fast_ridge_weights_for_view`):
     - Fixed `P_reg` (non-adaptive or `prec_mat is None`): simultaneous generalized eigendecomposition of `(G_all, P_reg)` turns every user's `M_L^{-1}` into a 1D diagonal vector, solving an `(L, L)` Woodbury Cholesky (`L ~ 70 << D = 512`) in parallel across 16 workers with `torch.set_num_threads(1)`.
     - Adaptive `eb_mix(L)` (Phase 6g): 3-tier length-grouped `torch.linalg.cholesky` + `torch.cholesky_solve` across 16 workers (eliminating SciPy Python wrapper overhead and redundant `(512, 512)` inversions for singleton lengths `c_L == 1`):
       - `c_L == 1` (156 of 276 unique lengths in 1k eval): direct `(D, D)` Cholesky + 1-RHS solve (`0.33 D^3`, 4x fewer FLOPs than inverting `M_L`).
       - `c_L >= 2` and `c_L * L < D`: factor `M_L` once + solve all `c_L * L` RHS columns together + `(L, L)` Woodbury.
       - `c_L * L >= D`: invert `M_L` once + matmul + `(L, L)` Woodbury.
     - Direct `(D, D)` Cholesky fallback for `L >= D`, negative skip histories (`user_neg_items`), or non-positive weights.
  2. **kNN local & CSLS scoring** (`_score_one_view_unified`):
     - Precomputes `S_full = E_tr @ E_ev.T` once per view (`~0.13s`) when `N <= 20,000` and `total_refs > N`, replacing 1,000 skinny GEMMs with contiguous row gathers `S_full[idxs]`.
     - Runs a **single** `torch.topk(sim_t, max(knn_ks), dim=0)` shared across all `knn_ks` (`5` and `15`) AND shared between local and CSLS (since `-csls_alpha * r_hub` is constant across a track's history neighbors, subtracting it after the weighted mean is mathematically exact).
     - Parallelizes the memory-latency-bound gather + `topk` across 32 SMT threads (`torch.set_num_threads(1)` per worker; sweep: `8w=2.26s`, `16w=1.45s`, `24w=1.23s`, `32w=1.11s/view`).
  3. **`compute_csls_hubness`** (`heads_v2.py`): masks self-diagonal to `-inf` and uses `torch.topk(..., sorted=False)` (`0.466s -> 0.396s`).
- **Measured after**:
  - `fast_ridge_weights_for_view` (1k users, 512d): **`0.612s`** (**5.5x faster than best 8t baseline, 10.1x vs 1t/16t**; `max_diff <= 4.3e-7`).
  - `EigenRhythmUnifiedV3.score_components` (1k users, +LOO, 8 views): **`35.267s`** (16t) (**4.6x faster than 8t baseline**; `mean_diff = 4.6e-7`, `evaluate_model_1k` metric diff = **`0.0`**).

### 1.5 SetRank & Top-200 Rerank Feature Extraction (`setrank_v2.py`, `reranker_v1.py`, `phase6g.py`)
- **Measured before**: `build_setrank_features` (1k x Top-500) = **`29.386s`** (`~352.6s` for 12k train users); `build_top_k_rerank_features` (1k x Top-200) = **`13.162s`**.
  - **cProfile breakdown (`29.39s`)**: 5x `fast_ridge_weights_for_view` = `13.238s` (45%), Python loop body (repeated `E[cands]` gathers, redundant sticky MaxSim GEMMs, Python artist dicts) = `9.863s` (34%), `_topk_wmean` (8,976 `argpartition` calls) = `4.598s` (16%).
- **Implemented fixes**:
  - Routed all 5 Ridge views to `solve_eb_ridge_weights_fast` (`13.24s -> ~3.0s`).
  - Cached candidate slices `E_c = E[cands]`, reused `sim_cf`/`sim_mu` for sticky MaxSim (eliminating duplicate GEMMs), fused `(k=5, k=15)` into a single `_topk_wmean_pair` pass, applied CSLS hubness subtraction post-topk, vectorized per-candidate artist-context stats (removing Python dict loops over 500 candidates), and parallelized per-user feature construction across 32 workers with `threadpool_limits(1)`.
  - In `phase6g.py`: added `_precompute_setrank_W` to share the 5 solved Ridge weight matrices across paired `include_artist_features=False` and `include_artist_features=True` calls on val (600u), eval (1,000u), and 258u splits (eliminating 50% of val/eval Ridge work), and replaced `np.isin(arts, seen_arr)` inside `_tune_splice_alpha_internal` (6x redundant across `alpha_grid`), `_make_user_cands_and_y`, `_build_setrank_dataset_chunked`, and `_build_258_cands` with O(1) bounds-checked boolean masks.
- **Measured after**: `build_setrank_features` (1k x Top-500) = **`6.526s`** (**4.5x faster**; 12k train users `352.6s -> 78.3s`); `build_top_k_rerank_features` (1k x Top-200) = **`3.345s`** (**3.9x faster**).

### 1.6 Evaluation & Metrics (`bench_1k_p6.py`, `eval_suite.py`, `fast_eval.py`)
- **Measured before**: `evaluate_model_1k` (1k users, cap=2, w/ R6) = **`17.825s`/model** (`~178.3s` across 10 models); `evaluate_scores` (258 users) = **`3.204s`**.
  - **cProfile breakdown (`17.83s`)**:
    - `fast_roc_auc` (2,585 calls, pure-Python `while i < n:` tie-scan loop): `9.942s` (55.8%)
    - `sklearn.metrics.average_precision_score` (`precision_recall_curve` + `check_array` + validation overhead): `~6.2s` (34.8%)
    - 4x redundant `np.argsort` on the exact same `cand_sc` array per user: `2.334s` (13.1%)
    - `np.isin(arts, seen_arr)` + `np.isin(cand, tgt_arr)`: `0.492s`
- **Implemented fixes**:
  - Replaced pure-Python `while i < n` loop in `eval_suite.fast_roc_auc` with exact O(N) vectorized NumPy tie-aware `roc_auc_from_sorted_desc` (`abs_err <= 1e-16` including heavy ties and all-equal edge cases).
  - Added exact tie-aware `average_precision_from_sorted_desc` matching `sklearn.metrics.average_precision_score` to `<= 1.1e-16` with zero sklearn overhead.
  - Updated `evaluate_model_1k` (`bench_1k_p6.py`) and `evaluate_scores` (`fast_eval.py`) to sort `cand_sc` **once** descending per user (reusing `ord_c`, `s_desc`, `dist_c` across cold ROC-AUC, cold PR-AUC, sticky ROC-AUC, sticky PR-AUC, and a single sort for R6), use O(1) bounds-checked boolean masks (`0 <= a_id < n_art_max` with negative-ID `np.isin` fallback), precompute `-log2(pop)` once outside the user loop, and use `np.bincount` for `cluster_kl@20`.
- **Measured after**: `evaluate_model_1k` = **`0.990s`/model** (**18.0x faster**, 10 models `178.3s -> 9.9s`); `evaluate_scores` = **`0.175s`** (**18.3x faster**); max metric diff vs `HEAD` = **`0.000e+00`**!

### 1.7 CPU Neural Training (`SetRankV2` & `AttentiveStatsCFProjector`)
- **Measured**:
  - `SetRankV2` `train_setrank_v2` (1 ep, 1k users, B=64): `10.257s -> 8.504s` (12k x 8 ep `~816s` / 13.6 min); `predict_setrank_v2` (1k): `1.658s -> 1.144s` (fused `F.rms_norm` in `RMSNorm.forward`).
  - **cProfile breakdown (`8.48s`)**: `run_backward = 3.227s` (38%), **`torch.dropout = 1.842s` (22%)**, `SDPA = 1.191s` (14%), `F.rms_norm = 0.441s`, `linear = 0.341s`, `setrank_listwise_loss = 0.215s`.
  - **Key finding on CPU `torch.dropout` & BF16**: PyTorch CPU `dropout` runs a single-threaded MT19937 RNG loop (`50 calls = 780ms` at 8t, `1,247ms` at 16t!). Thread sweep (10 steps, B=64): `1t=13.22s`, `4t=8.11s`, **`8t=7.06s`** (optimal), `16t=11.49s`. CPU `torch.amp.autocast('cpu', dtype=torch.bfloat16)` was benchmarked and found **slower** at 4t/8t (`14.78s` vs `7.06s` FP32) and only marginally faster at 16t (`6.49s`) with precision loss, so FP32 at `torch_threads=8` was retained.
  - `train_attentive_stats_cf_projector`: `100 steps (16t) = 32.03s` -> `1,400 steps ~= 448.5s` (x4 projectors = `~30 min`). cProfile (20 steps = `8.33s`): `run_backward = 2.952s`, `torch.dropout = 1.227s`, `linear = 0.699s`, `randn_like = 0.400s`, `rng.choice(145801, 384, p=p, replace=False) = 0.204s/100` (replaceable with precomputed CDF `searchsorted` at `0.006s/100`, 34x faster).
- **Recommended follow-up (if training SetRankV2 / CF projectors frequently locally)**:
  - Offload `SetRankV2` and `AttentiveStatsCFProjector` training to the Strix Halo iGPU (ROCm) or Colab GPU (**15-40x speedup**, turning 13-30 min CPU training into ~30-60s).
  - On CPU, replacing per-element `nn.Dropout` on `(B, 500, 64)` intermediate attention/FFN tensors with lightweight token/feature dropout (`Dropout1d` / shared mask) cuts `dropout` overhead by 4-8x when retraining is acceptable.

---

## Area 2: Colab GPU Training, Distillation & Teacher Extraction Audit

No Colab/GPU jobs were launched during this audit; all bottlenecks below were identified via full code inspection combined with real CPU microbenchmarks of the exact preprocessing functions executed inside the Colab scripts.

### 2.1 `encoder_v1` Training & Distillation (`train_colab.py`, `datasets.py`, `distill.py`, `model.py`, `augs.py`)

| # | Severity | File & Location | Bottleneck / Root Cause | Measured / Estimated Impact | Exact Fix & Expected Speedup |
|---|---|---|---|---|---|
| 1 | **CRITICAL** | `augs.py:66-143`, `datasets.py:216` | **CPU DataLoader starvation from waveform STFT/FFT augmentations**: `DomainInvarianceAugmentor` runs `simulate_lossy_codec` (`torch.stft` + `istft`) and `apply_eq_tilt` (360k-point `rfft`/`irfft`) sample-by-sample on CPU inside DataLoader workers. | **Measured**: **`122.31 ms/sample`** (`3,914 ms` per batch of 32 on 1 worker!). With `num_workers=2`, data delivery caps at **~0.5 batches/s** while H100/A100 step time is `~20ms` -> **<1.5% GPU utilization**! | Move `DomainInvarianceAugmentor` out of `Dataset.__getitem__` into a batched GPU `nn.Module` right after `.to(device, non_blocking=True)` (`<0.5 ms/batch` on GPU). **Expected speedup: 15-40x end-to-end training throughput.** |
| 2 | **CRITICAL** | `datasets.py:130-163` | **Duplicate shard bug + full-tar buffering**: `ShardedTarDistillDataset.__iter__` ignores `torch.utils.data.get_worker_info()`, so every worker reads every `.tar` shard (2x-8x redundant decoding & duplicate samples per epoch). It also loads an entire 512-track `.tar` into RAM dicts before yielding sample 0. | 2x-8x wasted I/O + multi-second stall at every shard boundary. | Shard `tar_paths` by `worker_info.id :: worker_info.num_workers`; stream members sequentially (pack each track's `.opus`/`.npy` files adjacently inside the tar or use WebDataset/memmap packed shards). **Expected speedup: 2-8x I/O + zero stall.** |
| 3 | **HIGH** | `distill.py:269,389,395,497,508,549,560,576,580` | **16x CPU-GPU `.item()` syncs per microbatch**: `AMRadioMultiTeacherLoss.forward` and `Stage2SigLIPTasteLoss.forward` call `.item()` on 8-16 scalar tensors every single microbatch even though logs print every 25 steps (`train_colab.py:553`). | Forces 16 full CUDA stream flushes per microbatch (`~2-6ms` stall/step on H100, breaks `torch.compile` graph). | Return detached GPU scalar tensors; only call `.item()` inside `if step % log_every == 0:`. **Expected speedup: 1.3-2.0x on fast GPUs + enables full-graph `torch.compile`.** |
| 4 | **HIGH** | `model.py:251-253` | **No FlashAttention / SDPA**: `RoPEMultiHeadAttention.forward` explicitly computes `matmul(q, k.T) -> softmax -> dropout -> matmul(..., v)`, materializing `(B, H, T, T)` attention matrices in HBM. | `T ~ 375-750` frames: 2-3x slower attention + 4x higher activation memory (blocks large batch sizes). | Replace lines 251-253 with `F.scaled_dot_product_attention(q, k, v, attn_mask=..., dropout_p=...)` (routes to FlashAttention-2 on A100/H100). **Expected speedup: 1.8-2.5x forward+backward + 2-4x larger batch size.** |
| 5 | **HIGH** | `train_colab.py:390-445,510-585` | **Missing GPU compiler, optimizer & DataLoader flags**: no `torch.compile(model)`, `AdamW` without `fused=True`, missing `torch.backends.cuda.matmul.allow_tf32 = True` / `cudnn.benchmark = True`, `num_workers=2` without `pin_memory=True` / `persistent_workers=True` / `prefetch_factor=4`, `batch_size=32, grad_accum=2` underutilizes 80 GB H100/A100. | Leaves 3-5x GPU throughput on the table once CPU augs are fixed. | Enable `allow_tf32=True`, `cudnn.benchmark=True`, `AdamW(..., fused=True)`, `torch.compile(model, mode="default")`, `num_workers=8, pin_memory=True, persistent_workers=True, prefetch_factor=4`, and `batch_size=128-256, grad_accum=1`. **Expected speedup: 2-4x.** |
| 6 | **MEDIUM** | `train_colab.py:130-150`, `train_colab.py:600-640` | **Per-tensor Python EMA loop + synchronous checkpoint writes**: `ModelEMA.update` loops over every parameter tensor in Python (`~250` kernel launches/step); `torch.save` blocks GPU training while writing ~900 MB to Drive/disk. | `~3-5ms/step` kernel launch overhead + 10-30s training stalls at every checkpoint. | Use `torch._foreach_lerp_(ema_params, model_params, 1.0 - decay)` (single fused kernel); offload `torch.save` to a background thread after async `.to("cpu", non_blocking=True)` state-dict copy. |

### 2.2 Teacher Extraction Scripts (`extract_teachers_p6e.py`, `extract_teachers_p6f_probes.py`, `extract_colab.py`, `audio/encoders_v2.py`)

| # | Severity | File & Location | Bottleneck / Root Cause | Measured / Estimated Impact | Exact Fix & Expected Speedup |
|---|---|---|---|---|---|
| 1 | **CRITICAL** | `extract_teachers_p6e.py:195-330`, `extract_teachers_p6f_probes.py:170-260` | **Zero CPU/GPU pipelining**: Both scripts synchronously decode `.opus`, resample on CPU, run HuggingFace processors/patchifiers, and only then invoke the GPU model. GPU sits completely idle during all audio I/O & resampling. | Measured `.opus` decode (`40.47 ms/chunk`) + resample (`5.7 ms/chunk`) = `~46 ms/chunk` (`~2.2s` per 48-chunk batch on 1 thread) while H100 inference takes `~50-100ms` -> **50-85% GPU idle time**. | Use a PyTorch `DataLoader(num_workers=8, pin_memory=True, prefetch_factor=4)` or `ThreadPoolExecutor` producer queue (`queue.Queue(maxsize=4)`) to decode & transfer batch `N+1` while GPU runs batch `N`. **Expected speedup: 3-5x.** |
| 2 | **HIGH** | `extract_teachers_p6e.py`, `extract_teachers_p6f_probes.py`, `extract_colab.py` | **Uncached `torchaudio.functional.resample` on CPU**: Rebuilds the Kaiser-sinc filter kernel on every call instead of reusing a cached GPU `torchaudio.transforms.Resample`. | **Measured (50 x 10s chunks, 24k->48k on CPU)**: `AF.resample = 0.287s` vs batched cached `AT.Resample = 0.115s` (**2.5x faster on CPU**; **>20x faster on GPU**). | Keep raw 24 kHz audio through DataLoader, transfer once to GPU, and run cached `AT.Resample(orig_sr, target_sr).to(device)` in batch on GPU. |
| 3 | **HIGH** | `extract_teachers_p6f_probes.py:130-165,240-265` | **GIL-bound `clap_preproc` in threads + FP32 Audiobox**: Runs HuggingFace `clap_preproc` inside `ThreadPoolExecutor` (Python GIL serializes NumPy/feature-extractor calls) and runs Audiobox Aesthetics in FP32 without BF16/TF32. | Serializes preprocessing and leaves 2-3x TensorCore throughput unused on A100/H100. | Replace `clap_preproc` with batched GPU `torchaudio.transforms.MelSpectrogram` (matching CLAP mel params) and enable `torch.amp.autocast("cuda", dtype=torch.bfloat16)` + `allow_tf32=True`. |
| 4 | **HIGH** | `extract_teachers_p6e.py:240-270` | **CPU `Wav2Vec2FeatureExtractor` list conversion**: Converts batched audio to Python lists of NumPy arrays on CPU just to perform `(x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)`. | Unnecessary CPU copy + list overhead every batch. | Perform zero-mean/unit-variance normalization in 1 line on the GPU tensor. |
| 5 | **MEDIUM** | `extract_teachers_p6e.py`, `extract_teachers_p6f_probes.py`, `extract_colab.py` | **Undersized batches, serial `tar xf`, synchronous checkpointing**: `batch_chunks=48/72` on 80 GB GPUs; `for f in shard_*.tar: tar xf`; `gc.collect()` + `np.savez` every 500 tracks blocks GPU. | 2-3x slower shard unpack + 1.5-2x lower GPU occupancy. | Unpack shards in parallel (`xargs -P 16 -I{} tar xf {}`); bump `batch_chunks` to `192-256` in BF16; write checkpoints asynchronously or to uncompressed `.npy` memmaps. |
| 6 | **MEDIUM** | `audio/encoders_v2.py:210-340` | **Mid-pipeline GPU->CPU syncs**: `_run_chunked(..., to_cpu=True)` pulls intermediate tensors to CPU between stages, and `active_idx = torch.nonzero(...); active_idx.cpu()` forces a CUDA sync per batch. | Breaks GPU pipelining during multi-teacher extraction. | Keep intermediate tensors on GPU until final embedding collection and avoid `.cpu()` syncs inside inner chunk loops. |

---

## Area 3: Inference & Serving Path Audit

### 3.1 ONNX Runtime `STFT` Bottleneck (73% of `nano`, 56% of `base`!)

Empirical profiling of `encoder_v1` ONNX models (`nano` 18M params, `base` 115M params, 15s @ 24 kHz = 360,000 samples) on Zen 5 (`onnxruntime 1.32.0`, `CPUExecutionProvider`):

#### Latency & Thread Sweep (1 x 15s clip, warm median ms)

| Model | PyTorch FP32 (16t) | ORT FP32 (16t) | ORT FP16-weights (16t) | ORT INT8 (1t) | ORT INT8 (4t) | **ORT INT8 (8t)** | ORT INT8 (16t) | ORT INT8 (32t) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nano` (18M)** | `171.3ms` | `206.2ms` | `262.9ms` (slower!) | `216.8ms` | `202.7ms` | **`162.6ms`** | `244.5ms` | `366.8ms` (2.3x slower!) |
| **`base` (115M)** | `204.0ms` | `249.1ms` | `229.6ms` (slower!) | - | `229.8ms` | **`203.0ms`** | `213.0ms` | `513.6ms` (2.5x slower!) |

*(3-chunk batched inference at 16t: `nano` FP32=`550.8ms`, INT8=`541.6ms`; `base` FP32=`610.5ms`, INT8=`555.2ms`.)*

#### ONNX Runtime Per-Op Profile (`enable_profiling=True`, 8 threads)

| Model | Total ORT Time | **`STFT` Op Alone** | Conformer + All 6 Heads | `torch.stft` (PocketFFT) Reference |
|---|---:|---:|---:|---:|
| **`nano` INT8 (8t)** | `178.5ms` | **`130.36ms` (73.0%)** | `48.1ms` (27.0%) | **`14.87ms`** (**8.8x faster than ORT `STFT`!**) |
| **`base` INT8 (8t)** | `222.7ms` | **`124.22ms` (55.8%)** | `98.5ms` (44.2%) | **`14.87ms`** (**8.4x faster than ORT `STFT`!**) |

**Key findings & fixes**:
1. **ORT threading (IMPLEMENTED in `src/eigenrhythm/encoder_v1/export_onnx.py`)**:
   - `_make_ort_session` previously defaulted to `min(16, cpu_count)` (16t -> `244.5ms` on `nano`), and unset callers hit 32t (`366.8ms` on `nano`, `513.6ms` on `base`!).
   - Updated `_make_ort_session` to default `intra_op_num_threads` to `min(8, physical_cores)` (`8` on Zen 5), set `ExecutionMode.ORT_SEQUENTIAL`, and enable `enable_mem_pattern=True` -> **`162.6ms` on `nano` (1.5x faster than 16t, 2.3x faster than 32t)**.
2. **External PocketFFT STFT export (HIGHEST-ROI NEXT STEP for `encoder_v1` ONNX)**:
   - ORT's built-in CPU `STFT` kernel (`124-130ms`) is **8.5x slower** than `scipy.fft.rfft` / `torch.stft` PocketFFT (`14.87ms`)!
   - Exporting the ONNX graph starting from precomputed log-mel or power spectrogram (computed externally in `14.9ms` via `scipy.fft.rfft` / `torch.stft`) will drop **`nano` from `162.6ms -> ~63ms` (2.6x faster, ~240x real-time)** and **`base` from `203.0ms -> ~113ms` (1.8x faster, ~133x real-time)** with zero accuracy loss.
3. **Avoid FP16-weight ONNX on CPU**: `convert_fp32_to_fp16_weights_onnx` inserts `Cast(FP16->FP32)` before every MatMul on `CPUExecutionProvider`, making `nano` **27% slower** than FP32 (`262.9ms` vs `206.2ms`). Use FP16 only for GPU/DirectML/CoreML/WebGPU and INT8 dynamic quantization for CPU.

### 3.2 Audio Loading & Chunk Selection (`audio/chunks.py`)
- **Measured before**:
  - `.opus` decode via `soundfile.read`: `40.47 ms/chunk` (`2.024s` for 50 chunks; disk/codec bound, scales linearly across processes/threads).
  - `chunks.frame_features` on a 4-minute 24 kHz track (`5,760,000` samples): **`688.58 ms`** (allocated a **78 MB `int64` fancy-index matrix** + ran FP64 `np.fft.rfft`).
- **Implemented fix (`src/eigenrhythm/audio/chunks.py`)**:
  - Replaced `int64` fancy-index frame matrix + FP64 `np.fft.rfft` with zero-copy `numpy.lib.stride_tricks.sliding_window_view` + FP32 `scipy.fft.rfft` (PocketFFT).
- **Measured after**: **`247.92 ms`** (**2.78x faster**, peak memory `-78 MB`, `max_diff_rms = 0.0`, `max_diff_flux = 6.1e-5`).

### 3.3 Serving Layer (`server/app.py`, `model/recommend.py`)
Audited for hot-path latency issues (recommended follow-up):
1. `Engine.items` (`server/app.py`): runs N+1 per-item SQLite queries (`SELECT ... WHERE id = ?` inside a loop) instead of a single batched `WHERE id IN (?, ?, ...)`.
2. `Engine.crate` (`server/app.py`): instantiates `HeardIndex(con)` from scratch on every HTTP request (full SQLite table scan). Cache `HeardIndex` in memory and invalidate on feedback/sync writes.
3. `Engine._bank_encoder` (`server/app.py`): runs a Python loop calling `rapidfuzz.fuzz.token_set_ratio` item-by-item instead of vectorized C++ `rapidfuzz.process.cdist(..., workers=-1)`.

---

## Prioritized Follow-Up Roadmap

1. **Colab `encoder_v1` training (15-40x speedup)**: Move `DomainInvarianceAugmentor` to GPU, fix `ShardedTarDistillDataset` `get_worker_info()` sharding, replace explicit attention with `F.scaled_dot_product_attention`, defer `.item()` syncs to `log_every`, and enable `torch.compile` + `AdamW(fused=True)` + `allow_tf32=True` + `num_workers=8, pin_memory=True, persistent_workers=True`.
2. **Colab teacher extraction (3-5x speedup)**: Add async `DataLoader` prefetching, batched GPU `AT.Resample`, GPU mel/norm preprocessing, BF16 autocast for Audiobox, and parallel `tar xf`.
3. **ONNX external PocketFFT STFT (2.0-2.6x CPU inference speedup)**: Split STFT out of the ONNX graph and compute it via `scipy.fft.rfft` (`14.9ms` vs ORT's `130ms` `STFT` op).
4. **Serving SQLite & HeardIndex caching (`server/app.py`)**: Batch `WHERE id IN (...)` in `Engine.items`, cache `HeardIndex` across requests, and use `rapidfuzz.process.cdist`.
5. **Local GPU offload for `SetRankV2` & `AttentiveStatsCFProjector` (15-40x training speedup)**: Enable ROCm/CUDA device selection when training neural Stage-2 rerankers or CF projectors.
