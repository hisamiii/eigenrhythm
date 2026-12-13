# EigenRhythm Silent ML Bug & Teacher Extraction Audit

**Scope**: Full line-by-line audit of `src/eigenrhythm/` (commit `1457f73` on `master`) plus the live `#530` Phase 7 v1.2 bundle (`data/phase7_v12/eigenrhythm_src.tar.gz`, `local_pack/bench_teachers_core.npz`, `local_pack/bench_omar_temporal.npy`, `local_pack/bench_omar_stems.npy`, and `local_pack/stage2_cf_targets.npz`), cross-checked against upstream Hugging Face / GitHub configs and source code for `mtg-upf/omar-rq-multifeature-25hz-fsq`, `OpenMuQ/MuQ-MuLan-large`, `m-a-p/MERT-v1-330M`, `laion/larger_clap_music`, and `laion/clap2-large-audioxl-s1B`.

**Methodology**: Static line-by-line review of every audio, teacher extraction, whitening, retrieval, reranker, foundation model, distillation, training, evaluation, and personal-library module, backed by read-only local CPU numerical checks against the actual cached tensors (zero modifications to `data/`, zero Colab/GPU calls).

---

## Executive Summary & Urgent Triage

### 1. Live `#530` `encoder_v1` (v1.2) Stop-Ship Findings

Five independent bugs directly degrade the currently running `#530` distillation / Stage-2 CF training, plus `phase7_eval.py` contains fatal API crashes and a 5-fold data leak that will fire immediately upon local evaluation:

1. **[CRITICAL] Raw un-centered / un-whitened teacher targets cause trivial constant-mean collapse in Stage 1 (`bench_teachers_core.npz`, `bench_omar_temporal.npy`, `bench_omar_stems.npy`, `encoder_v1/distill.py:80-95`)**:
   - Measured directly on `data/phase7_v12/local_pack/`: random-pair cosine similarity is **`0.9974`** in `bench_omar_stems.npy`, **`0.9613`** (`const_mean_cos = 0.9808`) in `bench_omar_temporal.npy`, **`0.9472`** (`const_mean_cos = 0.9736`) in `mert_330m`, **`0.7407`** (`const_mean_cos = 0.8594`) in `clap2_l` (raw 960-d), and **`0.3629`** (`const_mean_cos = 0.5985`) in `mulan`.
   - `Stage1DistillLoss.cosine_smooth_l1_loss` computes `1 - cos(pred, target)` on these raw vectors without subtracting the catalog mean or whitening PC1. A constant-vector student achieves `cos = 0.9987` on `stem_omar`, `0.9808` on `mix_omar`, and `0.9736` on `mert_330m`, causing homoscedastic `log_vars` to pin at `-0.7` and spending 96-99.7% of gradient energy reproducing the static loudness/mean bias instead of discriminative track differences.
2. **[CRITICAL] `Stage2SigLIPTasteLoss` passes `pair_weights` as BCE target `y` instead of loss weight (`encoder_v1/distill.py:461-472`)**:
   - On the real `stage2_cf_targets.npz` (`N = 195,848` pairs), **`78.92%` of positive CF pairs have `weight < 0.50`** (`mean = 0.4135, median = 0.3756`), and **`33.68%` have `weight < 0.30`**.
   - Minimizing `BCE(logit, y = pw)` pushes positive pairs toward `logit* = log(pw / (1 - pw))` (median **`-0.508`**, negative for 78.9% of all positives!), actively repelling genuine co-listened pairs.
3. **[CRITICAL] `StereoMultiResFrontend` joint 240-channel per-frame `layer_norm` causes massive Mono-vs-Stereo domain shift (`encoder_v1/frontend.py:339-341` in both `master` v1.1 and live `#530` v1.2)**:
   - On mono `.opus` chunks (`bench_p6`, `bench_underground_1k`, personal library), `side = 0` pins all 48 `side_mel` channels to `log(1e-6) = -13.8155` (`-1.865` post-norm), inflating the 240-channel variance by `6.6x`.
   - Verified empirically on identical stereo vs mono-folded audio: **`mid_mel` std collapses to `0.388x` (2.58x compression)**, **`cqt_log` std collapses to `0.388x`**, and stereo-vs-mono `mid_mel` cosine similarity drops to **`0.3157`**. Training on stereo FMA/Jamendo MP3s and serving/evaluating on mono `.opus` chunks feeds a severely shifted distribution.
4. **[CRITICAL] Stage-1 augmentations destroy `K=6` temporal and `dynamics_16` target alignment (`encoder_v1/augs.py:91-95`, `datasets.py:477-484, 554-557`, `train_colab.py:220-221`)**:
   - Default `DomainAugConfig` applies `p_time_shift=0.75, max_shift_sec=1.5` (circular `torch.roll` shifting up to 60% of a 2.5s `K=6` sub-token and wrapping the tail onto `k=0`!) and `p_loudness=0.80` (`+/- 6 dB` + soft-limit) while `omar_mix (K=6)` and `dynamics_16` targets remain unshifted/un-jittered.
5. **[CRITICAL] `bench/phase7_eval.py` (inside `eigenrhythm_src.tar.gz`) has 6 fatal API crashes + an 88.1% Stage-2 leakage in its "Strict 5-Fold 0-Play Artist Audit"**:
   - `evaluate_model_1k` (`phase7_eval.py:468`), `select_stratified_commercial_subset` (`:583`), `compute_win_rates` (`:593`), `fast_rank_subset_artist_capped(cap=)` (`:774`), `rank_metrics_from_top(ks=)` (`:778`), and swapped `fast_roc_auc(y_bin, sc)` (`:785`, raises `IndexError`) will all crash at runtime; `ips_debiased_ndcg_at_k` (`:781`) receives probability `p_ips` in `[1e-4, 1.0]` instead of raw play counts (nullifying IPS debiasing); `ug1k` EASE^R (`:807-818`) computes unnormalized low-rank Ridge `I - lam*P` instead of `-P / diag(P)` with zero diagonal; and the 258-user 5-fold audit (`:609-654`) evaluates the single `cf_emb` checkpoint whose Stage-2 targets already contain **`1,327 / 1,506` (`88.1%`)** of the 5-fold held-out artists.

### 2. Top Teacher Extraction & Core Pipeline Findings (Outside `#530`)

1. **[CRITICAL] System-wide `mix_db = dynamics[:, 0]` (`drums_db`) bug across 7 files (`phase6e.py`, `phase6f.py`, `phase6f_probes.py`, `phase6g.py`, `bench_1k_p6.py`, `personal_p6f.py`, `phase7_eval.py`)**:
   - `encoders_v2.py:169-171` stores `drums_db` at index `0` and `mix_db` at index `8`. Only `r = 0.6645` correlates them. On whitened `mert_330m`, using `col 0` underreports true loudness correlation by **`3.23x`** (`0.0554` vs `0.1790`), while on raw `mert_330m` it flags drum presence (`0.6113`) as a loudness confound (`0.4616` true).
2. **[CRITICAL] `external_lb_cf.py:725-737, 945-957` `if i < int(j):` drops directed RDLAE/EASE neighbors asymmetrically by track index**:
   - Verified on real `stage2_cf_targets.npz` (`149,574` pure RDLAE pairs): a track's own kept neighbor out-degree collapses **`22.17x`** from index decile 0 (`39.46`) to decile 9 (`1.78`), starving the last 30% of the catalog of **`1.63x`** fewer total CF training pairs.
3. **[CRITICAL] `unified_v3.py:319-331` & `heads_v2.py:234-243` CF projector SigLIP `B^2` denominator bug + unmasked in-batch positive collisions**:
   - `loss_sig` divides by `~B^2` (`~147k`) instead of `B` (`384`), crushing SigLIP gradient by `~200x` vs InfoNCE.
   - `same_art` fails to mask `ia[i] == ia[j]` or `ib[i] == ib[j]` off-diagonal collisions (`59.2` unmasked collisions/batch at `B=384`, affecting `14.2%` of rows).
4. **[CRITICAL] `setrank_v2.py:607, 835-851, 905-910, 962-968` `valid_mask=None` at inference + `same_art_bias` dead by default**:
   - Default `n_inducing=24 > 0` disables `self.use_artist_bias` completely, and `predict_setrank_v2` passes `ab=None -> valid_mask=None`.
5. **[HIGH] Crippled teacher extraction across OMAR-RQ, MuQ-MuLan, MERT-330M, CLAP, and CLAP2-L**:
   - **OMAR-RQ**: Double `rms_normalize_chunks` + double soft-clipping in `encoders_v2.py` (`11.78 dB` distortion SNR on high-crest audio); zero RMS norm in daily `audio/encoders.py` (train/serve skew); `bench_p6/embeddings_v2/omar.npy` was extracted pre-RMS-norm (`pc1 = 0.9707`, `r(mix_db) = 0.9660`).
   - **MuQ-MuLan**: Upstream `OpenMuQ/MuQ-MuLan-large` hardcodes `use_layer_idx = -1` (last layer only) projected through text-contrastive bottleneck (`rand_cos = 0.3629`), leaving raw mid-layer `MuQ-large` SSL features untapped; `(lat1 + lat2) * 0.5` is never re-normalized (`min norm = 0.791`).
   - **MERT-330M & CLAP2-L**: Both truncate 15s chunks to `max_s=10.0` (discarding 33% of audio, including `[25s, 30s]` of every 30s preview), hard-clip `np.clip(mono * gain, -1, 1)` instead of soft-limiting, and `MERT_GROUPS = ((4, 9), (12, 17), (20, 25))` drops layers `9, 10, 11` (peak semantic layers in MERT-330M) and `17, 18, 19`. All `.opus` chunks are 24 kHz mono (~32.5 kbps, 12 kHz Nyquist) upsampled to 32 kHz (CLAP2-L) and 48 kHz (CLAP) with an empty 12-16/24 kHz band.

---

## Master Severity Index

| ID | Severity | Subsystem | Location | Summary | Verified |
|---|---|---|---|---|---|
| P7-01 | CRITICAL | `encoder_v1` (#530) | `local_pack/*.npy,npz`, `distill.py:80-95` | Raw un-centered teacher targets (`rand_cos` up to `0.9974`) -> constant-mean collapse | CPU check 4, 7a |
| P7-02 | CRITICAL | `encoder_v1` (#530) | `encoder_v1/distill.py:461-472` | `pair_weights` passed as BCE target `y` -> 78.92% of positive CF pairs pushed to negative logits | CPU check 5 |
| P7-03 | CRITICAL | `encoder_v1` (#530) | `encoder_v1/frontend.py:339-341` | Joint 240-ch `layer_norm` compresses mono `mid_mel`/`cqt_log` std to `0.388x` (`cos=0.3157`) | CPU check 3 |
| P7-04 | CRITICAL | `encoder_v1` (#530) | `encoder_v1/train_colab.py:243-255` | Stage-2 Colab worker pairs random unrelated tracks as positive pairs | Code trace |
| P7-05 | CRITICAL | `encoder_v1` (#530) | `encoder_v1/datasets.py:527-561` | `ShardedTarDistillDataset` missing `get_worker_info()` sharding + zero shuffling | Code trace |
| P7-06 | CRITICAL | `encoder_v1` (#530) | `encoder_v1/train_colab.py:206-214,257-284` | `sched.step()` runs 2x slow (WSD decay never triggers); resume drops opt/sched/`log_vars`; WD on scalars/norms; no `GradScaler` | Code trace |
| P7-07 | CRITICAL | `encoder_v1` (#530) | `encoder_v1/augs.py:91-95`, `datasets.py:477-484` | Circular `1.5s` time-shift & `+/-6 dB` loudness aug breaks `K=6` temporal & `dynamics_16` targets | Code trace |
| P7-08 | CRITICAL | `encoder_v1` (#530) | `bench/phase7_eval.py` (v1.2 tar) | 6 fatal API crashes, swapped `fast_roc_auc`, broken IPS/EASE^R, 88.1% 5-fold Stage-2 leakage | CPU check 4, 6d |
| AUD-01 | CRITICAL | Audio / Bench | 7 files (`phase6e..g`, `bench_1k_p6`, `personal_p6f`, `phase7_eval`) | `dynamics[:, 0]` (`drums_db`) used as `mix_db` (`dynamics[:, 8]`) | CPU check 1, 7c |
| RET-01 | CRITICAL | CF / Retrieval | `bench/external_lb_cf.py:725-737,945-957` | `if i < int(j):` drops late-index RDLAE/EASE neighbors (`22.17x` out-deg, `1.63x` total-deg bias) | CPU check 7d |
| RET-02 | CRITICAL | CF / Retrieval | `model/unified_v3.py:319-331`, `heads_v2.py:234-243` | SigLIP `B^2` denominator (`~200x` dilution) + unmasked in-batch collisions (`59.2/batch` at `B=384`) | CPU check 5 |
| RET-03 | CRITICAL | Stage-2 Reranker | `model/setrank_v2.py:607,835-851,905-910,962-968` | `same_art_bias` dead when `n_inducing>0`; `predict_setrank_v2` passes `valid_mask=None` | CPU check 6b |
| LEG-01 | CRITICAL | Phase 5 Projector | `model/taste_projector.py:544-555` | Same `pair_weights` as BCE target `y` bug as `encoder_v1` | Code trace |
| P7-09 | HIGH | `encoder_v1` (#530) | `encoder_v1/distill.py:264-268` (v1.2) | `has_stems=False` batches still drift `log_vars["stem_*"]` to `-0.7` (`2.01x` weight inflation) | Code trace |
| P7-10 | HIGH | `encoder_v1` (#530) | `encoder_v1/model.py:367-382` | 16x scale mismatch between `stream_projs` (LN) and `group_projs` (no LN on unit vec) | Code trace |
| P7-11 | HIGH | `encoder_v1` (#530) | `encoder_v1/datasets.py:440-443` | Raw 960-d `clap2_l` fallback crashes 512-d `clap2_emb` head unless pre-whitened | CPU check 4 |
| AUD-02 | HIGH | Audio / OMAR-RQ | `audio/encoders_v2.py:263-280,502-517` & `encoders.py` | Double `rms_normalize_chunks` (`11.78 dB` SNR loss on high-crest) + zero RMS norm in daily `encoders.py` | CPU check 2 |
| AUD-03 | HIGH | Teachers | `bench/extract_teachers_p6e.py`, `p6f_probes.py` | 10s truncation of 15s chunks, MERT skips layers 9-11 & 17-19, hard clip `[-1,1]`, 12 kHz Opus Nyquist | Code + HF spec |
| AUD-04 | HIGH | Teachers / MuQ | `audio/encoders.py:126-135`, `encoders_v2.py:295-302` | MuQ-MuLan last-layer `-1` bottleneck only; un-renormalized `(lat1+lat2)*0.5` (`min norm 0.791`) | CPU check 4 + HF |
| RET-04 | HIGH | Retrieval / CSLS | `model/unified_v3.py:657,727-732`, `reranker_v1.py:231-235` | One-sided CSLS misses history `r_hub[idxs]` (100% identical top-k to local kNN) + wrong `r_hub` on LOO | CPU check 6c |
| RET-05 | HIGH | Stage-2 Reranker | `bench/phase6g.py:315-330,517-518,943-945,1036-1038` | `sr_1t` trained on LOO-base features/pool, tested on 1-track; 5-view Ridge train vs 6-view+CSLS eval; dead `top20_skip_rate` | Code trace |
| RET-06 | HIGH | Stage-2 Reranker | `model/reranker_v1.py:147-176,303-326` | Ignores `v3_cfg` adaptive shrinkage; `ListNetRerankerMLP` lacks padding mask, early stop, scheduler | Code trace |
| RET-07 | HIGH | Heads / CSLS | `model/heads_v2.py:56-58,463,826` | `compute_csls_hubness` uses `topk[:,1:]` without `-inf` diagonal; `LeanSignedMaxSimV2` uses `views[0]` hub for all views | Code trace |
| EVL-01 | HIGH | Personal Pipeline | `bench/personal_p6f.py:315,412,416-418,706-728` | `drums_db` as `mix_db`; bench-fitted PCAWhitener on personal OMAR (`norm 11.48 vs 8.42`); previews un-reranked; skips dropped | CPU check 7b |
| P7-12 | MEDIUM | `encoder_v1` (#530) | `encoder_v1/distill.py:466-469` | Stage-2 `siglip_loss` lacks `ia[i]==ia[j]` / `ib[i]==ib[j]` collision masking (`26.1/batch` at `B=256`) | CPU check 5 |
| AUD-05 | MEDIUM | Audio / Demucs | `audio/encoders_v2.py:217-227` | HTDemucs `overlap=0.05` (seam artifacts), `shifts=1` (non-deterministic), duplicated mono stereo | Code trace |
| AUD-06 | MEDIUM | Audio / OMAR-RQ | `omar-rq` upstream `conformer.py` | Causal Conformer causes `k=0` vs `k=5` norm/context asymmetry (`13.12 -> 12.80`) | CPU check 4 |
| RET-08 | MEDIUM | Retrieval / Blend | `model/unified_v3.py:745-793` | `known_artist_boost`/`known_track_boost` scale shifts ~2x between `beta > 0` and `beta == 0` | Code trace |
| RET-09 | MEDIUM | Whitening | `model/whitening.py:145-147` | `rank_quantile_bounded` breaks ties by row index instead of average rank | Code trace |
| RET-10 | MEDIUM | Stage-2 Reranker | `model/setrank_v2.py:746-757` | `bce_weight=0.20` gradient is `0.017x` of ListNet (`0.00019` on top-20) due to 497/500 negative ratio | CPU check 6a |
| EVL-02 | MEDIUM | Bench / EASE^R | `bench/bench_1k_p6.py:741-789` | `tune_external_easer_l2` includes `val_users` inside `G_base = X.T @ X` (val hyperparam leak) | Code trace |
| EVL-03 | MEDIUM | Prod Eval / Rec | `model/eval.py:47,249-251`, `recommend.py:129`, `find.py:73-86,303` | `cf_proj_cosine_scores` shape mismatch on missing keys; raw `.casefold()` artist caps; raw OMAR stems in `find.py` | Code trace |

---

## Section 1: Phase 7 `encoder_v1` Foundation Model, Live `#530` Distillation & Eval Pipeline

### P7-01 [CRITICAL] Raw Un-Centered / Un-Whitened Teacher Targets in Live `#530` Cause Trivial Constant-Mean Collapse
- **Locations**:
  - `data/phase7_v12/local_pack/bench_teachers_core.npz` (`mert_330m`, `clap2_l`, `mulan`)
  - `data/phase7_v12/local_pack/bench_omar_temporal.npy`
  - `data/phase7_v12/local_pack/bench_omar_stems.npy`
  - `src/eigenrhythm/encoder_v1/distill.py:80-95` (`cosine_smooth_l1_loss`) and v1.2 `distill.py`
- **Mechanism**:
  `cosine_smooth_l1_loss(pred, target)` directly L2-normalizes raw `pred` and raw `target` without centering by the catalog mean or projecting out the dominant loudness/anisotropy PC1:
  ```python
  p_n = F.normalize(pred, dim=-1)
  t_n = F.normalize(target, dim=-1)
  return (1.0 - (p_n * t_n).sum(dim=-1)).mean() + 0.25 * F.smooth_l1_loss(p_n, t_n, beta=0.1)
  ```
  However, the cached teacher arrays packed into `data/phase7_v12/local_pack/` are **completely raw**:
  - **`bench_omar_stems.npy`** `(8198, 3, 4, 3, 1024)`: random-pair cosine = **`0.9974`**, `pc1_var = 0.8171` (even after L2 norm!).
  - **`bench_omar_temporal.npy`** `(8198, 3, 6, 3, 1024)`: random-pair cosine = **`0.9613`**, constant-mean cosine = **`0.9808`**, raw `pc1_var = 0.9667`, `r(mix_db) = 0.9616`!
  - **`mert_330m`** `(8198, 3, 3, 1024)`: element mean `+2.1793`, std `7.9367`, norm `256.58`, random-pair cosine = **`0.9472`**, constant-mean cosine = **`0.9736`** (`group 0: 0.9600`, `group 1: 0.9561`, `group 2: 0.9782`).
  - **`clap2_l`** `(8198, 3, 960)`: random-pair cosine = **`0.7407`**, constant-mean cosine = **`0.8594`**.
  - **`mulan`** `(8198, 3, 512)`: random-pair cosine = **`0.3629`**, constant-mean cosine = **`0.5985`**.
  Because every track points inside a razor-thin cone around the teacher's mean/loudness vector, a student outputting a static bias vector immediately drives `stem_omar` loss to `~0.0013`, `mix_omar` to `~0.019`, and `mert` to `~0.026`. Combined with homoscedastic `log_vars` uncertainty weighting (`0.5 * exp(-lv) * raw_l`), the tiny raw losses pin `log_vars` to `-0.7` and waste 96-99.7% of gradient norm fitting the static offset instead of inter-track musical structure. Even if the student learns small residual perturbations, `phase7_eval.py` later PCA-whitens the student's `mulan`/`clap2`/`stream_mix` outputs, amplifying whatever tiny noise sits orthogonal to that mean vector.
- **Fix**: Fit per-teacher `(mean, PCAWhitener)` strictly on the Stage-1 training split (`drop_pc1=True` for `omar_temporal` and `omar_stems`; centered `PCAWhitener(power=0.5, eps_ratio=0.005)` for `mert_330m`, `clap2_l` -> 512-d, and `mulan`), and distill onto those isotropic unit-norm targets (or center-and-normalize inside `cosine_smooth_l1_loss` using saved training-set whitening matrices).

### P7-02 [CRITICAL] `Stage2SigLIPTasteLoss` Passes `pair_weights` as BCE Target `y` Instead of Loss Weight
- **Location**: `src/eigenrhythm/encoder_v1/distill.py:461-472` (identical in `master` v1.1 and live `#530` v1.2) and `src/eigenrhythm/encoder_v1/datasets.py:660`
- **Mechanism**:
  ```python
  if pair_weights is not None:
      pw = pair_weights.float().to(logits.device).clamp(0.15, 1.0)
      y = torch.diagonal_scatter(y, pw)
  bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
  ```
  Passing continuous edge confidence `pw in [0.15, 1.0]` as the **label** `y` in binary cross-entropy changes the optimal logit from `+inf` to `logit* = log(pw / (1 - pw))`. Whenever `pw < 0.50`, `logit* < 0`!
- **Empirical Proof (CPU Check 5 on real `data/phase7_v12/local_pack/stage2_cf_targets.npz`)**:
  - Across all `195,848` Stage-2 CF pairs: `mean = 0.4135, median = 0.3756, p25 = 0.2602, p75 = 0.4875`.
  - **`78.92%` of positive CF pairs have `w < 0.50`** and are actively pushed toward **negative logits / negative cosine similarities**!
  - **`33.68%` have `w < 0.30`**, pushed toward `logit < -0.85`.
  - Median implied optimal logit is **`-0.508`**.
  - Furthermore, `datasets.py:660` normalizes `w / max_w`, which on heavy-tailed RDLAE weights pushes the bulk of edges toward `0.15` (`logit* = -1.735`).
- **Fix**: Keep binary targets `y = torch.eye(B)` (`1.0` for positives, `0.0` for negatives), and apply `pair_weights` strictly as a multiplicative sample weight on the positive diagonal loss term: `loss_pos = (bce_diag * pw).sum() / pw.sum().clamp(min=1e-6)`.

### P7-03 [CRITICAL] `StereoMultiResFrontend` Joint 240-Channel `layer_norm` Breaks Mono-vs-Stereo Parity
- **Location**: `src/eigenrhythm/encoder_v1/frontend.py:339-341` (both `master` v1.1 and live `#530` v1.2, and `extract_stft_features_numpy` in v1.2)
- **Mechanism**:
  `StereoMultiResFrontend` concatenates 4 heterogeneous feature groups into 240 channels (`mid_mel[0:96]`, `side_mel[96:144]`, `cqt_log[144:228]`, `energy[228:240]`) and applies a single `F.layer_norm` across all 240 channels per frame.
  When input audio is mono (all `bench_p6`, `bench_underground_1k`, and personal library `.opus` chunks are mono duplicated to 2 channels via `np.repeat(y, 2, axis=1)`), `side = 0.5 * (L - R) = 0`, so all 48 `side_mel` channels sit flat at `log(1e-6) = -13.8155` (vs `~-6` on stereo FMA/Jamendo tracks). Those 48 extreme negative values drag the 240-channel mean down and inflate the 240-channel std by `~2.58x`, crushing the scale of `mid_mel`, `cqt_log`, and `energy`!
- **Empirical Proof (CPU Check 3 on identical stereo vs mono-folded 24 kHz audio, both v1.1 & live v1.2)**:
  - `mid_mel[0:96]`: stereo `mean=-0.507, std=0.753` -> mono `mean=+0.225, std=0.292` (**std ratio = `0.388x`**, **cosine similarity = `0.3157`**, `mean_abs_diff = 0.849`).
  - `cqt_log[144:228]`: stereo `std=0.967` -> mono `std=0.375` (**std ratio = `0.388x`**).
  - `energy[228:240]`: stereo `std=0.115` -> mono `std=0.045` (**std ratio = `0.389x`**).
  - `side_mel[96:144]`: stereo `mean=-0.461, std=0.645` -> mono `mean=-1.865, std=0.004`.
- **Fix**: Normalize each feature block independently (`layer_norm` separately on `mid_mel`, `cqt_log`, and `energy`; for `side_mel`, compute relative to `mid_mel` energy or zero-mask when `||side|| < 1e-5` instead of letting `log(1e-6)` pollute the shared norm). During training, also randomly mono-fold stereo FMA/Jamendo tracks with `p=0.50`.

### P7-04 [CRITICAL] Stage-2 Colab Worker Pairs Random Unrelated Tracks as Positive Pairs
- **Location**: `src/eigenrhythm/encoder_v1/train_colab.py:243-255`
- **Mechanism**:
  In `stage == "stage2"`, `train_colab.py` reads independent single tracks from `ShardedTarDistillDataset`, splits the batch in half (`audio[:half]` vs `audio[half:2*half]`), and calls `criterion(oa, ob)` with `y_matrix=None, pair_weights=None, artist_a=None, artist_b=None`. Inside `Stage2SigLIPTasteLoss`, `y_matrix=None` defaults to `torch.eye(half)`, treating random unrelated pairs `(track[i], track[i + B/2])` as `y = 1.0` positive CF matches!
- **Fix**: Stage 2 must iterate over `Stage2CFPairAudioDataset` (returning genuine CF pairs `(audio_a, audio_b, weight, artist_a, artist_b, svd_a, svd_b)`), never `ShardedTarDistillDataset` sliced in half.

### P7-05 [CRITICAL] `ShardedTarDistillDataset` Missing `get_worker_info()` Sharding + Zero Shuffling
- **Location**: `src/eigenrhythm/encoder_v1/datasets.py:527-561` & `src/eigenrhythm/encoder_v1/train_colab.py:223-228`
- **Mechanism**:
  `ShardedTarDistillDataset` subclasses `IterableDataset` but never calls `torch.utils.data.get_worker_info()`. When `train_colab.py:226` creates `DataLoader(ds, batch_size=..., num_workers=2)`, both workers open the exact same tar shards in identical sorted order from index 0, yielding 100% duplicate samples per batch and zero shuffling across epochs.
- **Fix**: Partition `self.shards` by `worker_info.id :: worker_info.num_workers`, shuffle shard order per epoch using a seeded epoch RNG, and maintain a local sample shuffle buffer (`buffer_size=512`).

### P7-06 [CRITICAL] `train_colab.py` Scheduler, Resume, Weight-Decay & FP16 Bugs
- **Location**: `src/eigenrhythm/encoder_v1/train_colab.py:170-186, 206-214, 257-284`
- **Mechanism**:
  1. **WSD decay never triggers (`:208-214, 257-267`)**: `step` increments every microbatch up to `max_steps`, while `sched.step()` only fires when `(step + 1) % accum == 0`. With default `accum=2`, the scheduler only reaches `0.50 * total_steps`, never reaching `decay_start = 0.85 * total_steps` and staying stuck at peak plateau LR until training ends.
  2. **Broken resume (`:178-186, 274-284`)**: Checkpoints save `model`, `ema`, `step`, `cfg`, but omit `optimizer`, `scheduler`, and `criterion.state_dict()` (`log_vars`, `logit_scale`, `logit_bias`). Resuming resets LR to step-0 warmup, wipes AdamW first/second moments, and resets all learned `log_vars` to `0.0`.
  3. **Weight decay on scalars & norms (`:206-207`)**: A single parameter group applies `weight_decay=0.05` to `criterion.log_vars`, `Stage2SigLIPTasteLoss.logit_scale`/`logit_bias`, `PerHeadLayerWeighting.logits`, and every `RMSNorm`/`LayerNorm`/bias tensor, shrinking learnable temperatures and layer-weighting logits toward zero.
  4. **FP16 without `GradScaler` (`:170-171`)**: Selecting `amp="fp16"` runs `torch.amp.autocast(dtype=torch.float16)` without `torch.amp.GradScaler`, risking silent gradient underflow to zero.
- **Fix**: Track optimizer steps (`opt_step`) separately from microbatches and pass `total_opt_steps` to `WSD`; save/restore `opt`, `sched`, and `criterion` state dicts; split AdamW into decay vs no-decay (`ndim < 2` or norm/logit/bias/log_var) param groups; attach `GradScaler(enabled=(amp == "fp16"))`.

### P7-07 [CRITICAL] Stage-1 Augmentations Break `K=6` Temporal & `dynamics_16` Target Alignment
- **Location**: `src/eigenrhythm/encoder_v1/augs.py:91-95`, `datasets.py:477-484, 554-557`, `train_colab.py:220-221`
- **Mechanism**:
  During Stage-1 distillation, `DomainInvarianceAugmentor` defaults to `p_time_shift=0.75, max_shift_sec=1.5` (circular `torch.roll` shifting up to 60% of a 2.5s `K=6` sub-token and wrapping the last 1.5s of the chunk onto `k=0`!) and `p_loudness=0.80` (`+/- 6 dB` gain + tanh soft-limit). Meanwhile, `omar_mix (K=6, 3, 1024)` and `dynamics_16` (`mix_db`, crest factor, per-stem dB) targets were extracted on the **unshifted, un-jittered** audio. Additionally, `ShardedTarDistillDataset` sets `random_crop=True` for audio longer than 15s, decoupling the cropped window from fixed teacher targets.
- **Fix**: Disable circular `time_shift` (`p_time_shift=0.0`) and `random_crop` during Stage-1 teacher distillation (or shift/extract targets synchronously); if loudness jitter is active, either disable it on batches supervising `dynamics_16` or adjust target dB columns (`[0..3, 8]`) by the exact applied gain in dB.

### P7-08 [CRITICAL] Live `bench/phase7_eval.py` (in `eigenrhythm_src.tar.gz`) Has 6 Runtime Crashes, Broken Baselines & 88.1% 5-Fold Data Leakage
- **Location**: `eigenrhythm/bench/phase7_eval.py` inside `data/phase7_v12/eigenrhythm_src.tar.gz`
- **Mechanism**:
  1. **Fatal crash #1 (`:468-474`)**: Calls `evaluate_model_1k(s_c, s_r, eval_users, arts, ..., artist_cap=cap)` with 13 positional args and wrong kwarg `artist_cap`, whereas `bench_1k_p6.py:455` defines `evaluate_model_1k(eval_users, cold_scores, r6_scores, *, ..., max_per_artist=None)` returning `(summary, pu)` tuple (not a single dict).
  2. **Fatal crash #2 (`:583`)**: Calls `select_stratified_commercial_subset(eval_users, n_total=300, seed=2026)`, whereas `bench_1k_p6.py:797` accepts `(eval_users, *, n_per_tier=100)`.
  3. **Fatal crash #3 (`:593-606`)**: Passes raw `np.ndarray` to `compute_win_rates`, which expects `dict[str, np.ndarray]` (`bench_1k_p6.py:651`).
  4. **Fatal crash #4 (`:774`)**: Calls `fast_rank_subset_artist_capped(..., cap=cap)` instead of `max_per_artist=cap`.
  5. **Fatal crash #5 (`:778-783`)**: Calls `rank_metrics_from_top(..., ks=(20,))` and indexes `rm["ndcg@20"]`, `rm["hit@20"]`; actual signature is `(top_indices, targets, k_ndcg=20, k_rec=50)` returning `{"ndcg", "recall", "mrr"}`.
  6. **Fatal crash #6 (`:784-785`)**: Swapped arguments `fast_roc_auc(y_bin, sc[cands])` instead of `fast_roc_auc(sc[cands], y_bin)`. Verified in CPU Check 6d: raises `IndexError: arrays used as indices must be of integer (or boolean) type`.
  7. **Silent IPS corruption (`:763, 781`)**: Passes probability `p_ips in [1e-4, 1.0]` into `ips_debiased_ndcg_at_k` which computes `1 / sqrt(plays + 1)`. Every item gets weight in `[0.707, 1.0]`, collapsing IPS-NDCG into plain unweighted NDCG.
  8. **Broken `ug1k` EASE^R baseline (`:807-818`)**: Computes `(U_sp @ K_mat) = X_u @ Z (Z^T Z + lam I)^{-1} Z^T = X_u (I - lam P)`, omitting both the column normalization `-P / diag(P)` and the zero-diagonal Lagrangian constraint (`diag(B) = 0`).
  9. **Silent 5-fold data leakage (`:609-654`)**: Evaluates the single `encoder_v1` checkpoint as a "Strict 5-Fold 0-Play Artist Audit on 258-user corpus". Verified in CPU Check 4: while `held_r6_indices` has `0/2,049` overlap with `stage2_cf_targets.npz`, **`1,327 / 1,506` (`88.1%`) of the 258-user 5-fold held-out test artists are ALREADY inside `stage2_cf_targets.npz`**! Only `bench_underground_1k` and Regime 6 are genuinely 0-play for `encoder_v1`.
  10. **Silent audio zeroing fallback (`:203-209`)**: If `sr != 24000`, tries `import torchaudio.functional as AF` (not installed on CPU `.venv`), caught by bare `except Exception` and silently replaced with an all-zero waveform!
  11. **Wrong loudness column (`:414`)**: Overrides `raw_loudness` with `pack.dynamics[:, 0]` (`drums_db`) instead of `[:, 8]` (`mix_db`).
- **Fix**: Fix all 6 signatures, swap `fast_roc_auc(sc[cands], y_bin)`, pass raw `pop_cnt` to `ips_debiased_ndcg_at_k`, implement proper EASE^R with `-P / diag(P)` and zero diagonal (or Woodbury diagonal correction), replace `torchaudio` fallback with `scipy.signal.resample_poly`, fix `pack.dynamics[:, 8]`, and label the 258-user eval honestly as non-disjoint from Stage-2 CF (using `ug1k` + Regime 6 as the true zero-play artist/track audits).

### P7-09 [HIGH] `has_stems=False` Batches Drift `log_vars["stem_omar"]` and `log_vars["stem_gate"]` to Clamp `-0.7`
- **Location**: Live v1.2 `encoder_v1/distill.py:264-268` (`_combine`) and stem masking block
- **Mechanism**:
  When a Stage-1 batch comes from stem-free audio (`has_stems=False`, e.g., FMA/MTG-Jamendo batches without HTDemucs targets), `l_stem = 0.0` and `l_gate = 0.0`, yet `_combine` still adds `0.5 * prior_w * (lv - lo)` to the total loss. With zero data term (`0.5 * exp(-lv) * 0 = 0`), gradient descent monotonically drives `log_vars["stem_omar"]` and `log_vars["stem_gate"]` down to `lo = -0.7`, inflating their weight by `exp(+0.7) = 2.01x` whenever a real stem batch arrives. Similarly, `compact_rel` (MSE of cosine matrix, `~0.01-0.05`) and `dynamics` (`smooth_l1(beta=0.1)`, `~0.01-0.05`) have optimal `lv* = log(2 * raw_l) << -0.7`, pinning both against the clamp.
- **Fix**: Skip `_combine` completely (zero contribution and zero gradient to `lv`) whenever a head has zero active samples in the batch (`mask.sum() == 0`), and normalize each head's raw loss scale before homoscedastic weighting.

### P7-10 [HIGH] 16x Scale Mismatch in `TeacherDistillProjector` Collapses Depth-Group Diversity at Init
- **Location**: `src/eigenrhythm/encoder_v1/model.py:367-382` (both v1.1 & v1.2)
- **Mechanism**:
  `TeacherDistillProjector` computes `stream_projs[s](x)` (which includes `nn.LayerNorm(256)` -> per-element std `~1.0`) and adds `group_projs[g](compact)` (a bare `nn.Linear(256, 256)` with **no** `LayerNorm`, fed unit-norm `compact` of per-element std `1/sqrt(256) = 0.0625`). At initialization, `stream_projs` is `~16x` larger than `group_projs`, drowning out depth-group conditioning across the 3 OMAR-RQ layer groups.
- **Fix**: Add `nn.LayerNorm(d_compact)` inside `group_projs` or normalize both branches before addition.

### P7-11 [HIGH] 960-d Raw `clap2_l` Shape Mismatch Against 512-d `clap2_emb` Head
- **Location**: `src/eigenrhythm/encoder_v1/datasets.py:440-443` & `data/phase7_v12/local_pack/bench_teachers_core.npz`
- **Mechanism**:
  `bench_teachers_core.npz` stores raw `clap2_l` with shape `(8198, 3, 960)` (`datasets.py:440-443` falls back to `clap2_l.npy` when `clap2_l_whitened.npy` is absent). Unless the remote training script explicitly projects 960-d -> 512-d (e.g., via PCAWhitener) before calling `Stage1DistillLoss`, `cosine_smooth_l1_loss` either crashes against the 512-d `clap2_emb` head or requires an extra linear head that discards whitening.
- **Fix**: Pre-whiten `clap2_l` to `(N, 3, 512)` isotropic unit vectors (`PCAWhitener(k=512, power=0.5, eps_ratio=0.005)`) in the Stage-1 local pack and assert `shape[-1] == 512` at dataset load time.

### P7-12 [MEDIUM] `Stage2SigLIPTasteLoss` Missing Same-Anchor / Same-Target Off-Diagonal Collision Masking
- **Location**: `src/eigenrhythm/encoder_v1/distill.py:466-469`
- **Mechanism**:
  `ignore` only checks `artist_a[i] == artist_b[j]`. When two sampled pairs in a `B=256` batch share an anchor (`ia[i] == ia[j]`) or target (`ib[i] == ib[j]`), their cross-pair `(ia[i], ib[j])` is treated as a hard negative even though it shares a node with a sampled positive edge. Verified in CPU Check 5: **`26.1` unmasked collisions/batch** at `B=256`, affecting **`9.6%` of rows**.
- **Fix**: Pass `(idx_a, idx_b)` and mask `(idx_a[:, None] == idx_a[None, :]) | (idx_b[:, None] == idx_b[None, :])` (off-diagonal) or check the full positive adjacency matrix for all `(i, j)` pairs in the batch.

---

## Section 2: Audio Preprocessing & Multi-Teacher Extraction (OMAR-RQ, MuQ, MERT-330M, CLAP, CLAP2-L, HTDemucs)

### AUD-01 [CRITICAL] System-Wide `mix_db = dynamics[:, 0]` (`drums_db`) Indexing Bug Across 7 Files
- **Locations**:
  - Definition (`CORRECT`): `src/eigenrhythm/audio/encoders_v2.py:169-171` -> `[0..3] = stem_db` (`[0]` = `drums_db`, `[1]` = `bass_db`, `[2]` = `other_db`, `[3]` = `vocals_db`), `[4..7] = stem_ratios`, **`[8] = mix_db`**.
  - Mis-documented (`WRONG`): `src/eigenrhythm/bench/fast_eval.py:192` (`# (N, 16) float32 (raw mean, col 0 = mix_db)`).
  - Buggy call sites (`WRONG`): `phase6e.py:71, 354`, `phase6f.py:311`, `phase6f_probes.py:643`, `phase6g.py:769`, `bench_1k_p6.py:1963`, `personal_p6f.py:412`, and `phase7_eval.py:414` (v1.2 tar).
- **Empirical Proof (CPU Checks 1 & 7c on `data/bench_p6/embeddings_v2/` and `data/embeddings_v2/`)**:
  - `bench_p6`: `col 0 (drums_db)` has `mean = -0.39, std = 0.26, p05 = -1.00` (silent drums on acoustic/classical/ambient tracks!) vs `col 8 (mix_db)` `mean = -0.18, std = 0.08, p05 = -0.34`. Pearson `r(col0, col8) = 0.6645` (`0.6493` on personal library).
  - On **raw teachers**, `check_embedding_health` reports:
    - `omar.npy`: `loud_corr(WRONG drums_db) = 0.6505` vs `loud_corr(TRUE mix_db) = 0.9660`!
    - `mert_330m.npy`: `loud_corr(WRONG drums_db) = 0.6113` (flags **drum presence** as loudness!) vs `loud_corr(TRUE mix_db) = 0.4616`.
  - On **whitened teachers (`drop_pc1=False`)**, `check_embedding_health` severely **underreports** real loudness leakage:
    - `mert_330m`: `0.0554` (WRONG) vs **`0.1790` (TRUE, `3.23x` higher)**
    - `mulan`: `0.1103` (WRONG) vs **`0.1885` (TRUE, `1.71x` higher)**
    - `clap2_l`: `0.0631` (WRONG) vs **`0.1024` (TRUE, `1.62x` higher)**
- **Fix**: Replace `dynamics[:, 0]` with `dynamics[:, 8]` in all 7 files and fix the docstring in `fast_eval.py:192`.

### AUD-02 [HIGH] Double RMS Normalization + Double Soft-Clipping in `encoders_v2.py` & Zero RMS Norm in Daily `encoders.py`
- **Locations**:
  - `src/eigenrhythm/audio/encoders_v2.py:263-264, 279-280, 502, 515-517`
  - `src/eigenrhythm/audio/encoders.py:66-100` (used by `audio/embed.py`)
- **Mechanism**:
  1. In `extract_v2_manifest`, `encoders_v2.py:502` calls `rms_normalize_chunks(wavs)` before passing `wavs_norm` to `omar.extract_mix` (`:263-264`) and `omar.extract_pooled` (`:279-280`), which EACH call `rms_normalize_chunks` a **second time** internally (same for active stems at `:515-517`). On high-crest tracks or sparse stems (drums, vocals), pass 1 soft-clips peaks (`tanh`), lowering RMS below `-16 dBFS`; pass 2 boosts the already-clipped signal again and soft-clips a second time.
  2. Verified in **CPU Check 2**: on high-crest percussive/acoustic audio (`rms_in = -27.78 dB`), pass 1 produces `-18.82 dB` (`peak=1.0000`), and pass 2 re-boosts to `-17.23 dB` with `max|w2 - w1| = 0.2508` and **`diff_SNR = 11.78 dB`**! Even on brickwall-mastered `bench_p6` Deezer previews, `max|w2 - w1|` reached `0.0350`.
  3. Meanwhile, `audio/encoders.py` (used for daily local embedding in `audio/embed.py`) does **no** RMS normalization at all, AND `bench_p6/embeddings_v2/omar.npy` (`pc1 = 0.9707`, `r(mix_db) = 0.9660`) and `data/embeddings_v2/omar_temporal.npy` (`pc1 = 0.5924`, `r(mix_db) = 0.8819`) were clearly extracted before RMS normalization took effect (confirmed by `meta.json` lacking any `rms_normalize` field and `r(mix_db) = 0.9660`). Upstream `mtg-upf/omar-rq-multifeature-25hz-fsq` `config.gin` confirms `Waveform.norm_mean = None` (raw unnormalized waveform into a linear patch projection of size 960), which is the exact root cause of OMAR-RQ's 97% loudness PC1!
- **Fix**: Remove the outer `rms_normalize_chunks` calls in `extract_v2_manifest` (or add `already_normalized=True` flag) so audio is normalized exactly once; apply identical single-pass RMS normalization in `audio/encoders.py` so daily serving matches v2 extraction.

### AUD-03 [HIGH] Crippled MERT-330M, CLAP, and CLAP2-L Extraction (10s Truncation, Skipped Semantic Layers, Hard Clipping, 12 kHz Opus Bandwidth)
- **Locations**:
  - `src/eigenrhythm/bench/extract_teachers_p6e.py:66, 69, 97, 103, 151-159`
  - `src/eigenrhythm/bench/extract_teachers_p6f_probes.py:81, 109`
- **Mechanism**:
  1. **33% audio truncation (`max_s=10.0`)**: Both scripts slice every 15.0s chunk to `10.0s`, discarding the last 5 seconds of every early/peak/late chunk. Because 30s previews are chunked at `[0-15s, 7.5-22.5s, 15-30s]`, truncating to 10s completely drops `[25s, 30s]` of every track (and drops `[10s, 15s]` of full tracks' peak/late sections). Upstream `m-a-p/MERT-v1-330M` and `laion/clap2-large-audioxl-s1B` (NaFlex ViT, `audio_seq_len=1504`) support full 15s natively!
  2. **MERT-330M drops its peak semantic layers (`extract_teachers_p6e.py:66`)**: `MERT_GROUPS = ((4, 9), (12, 17), (20, 25))` uses half-open Python slices `[4:9]` (layers 4-8), `[12:17]` (layers 12-16), `[20:25]` (layers 20-24), **completely dropping layers `9, 10, 11` and `17, 18, 19`**. In MERT-v1-330M (24 Transformer layers, `hidden_states` 0..24), layers 7-12 are empirically the strongest genre/mood/semantic music layers!
  3. **Hard clipping (`extract_teachers_p6e.py:97`, `p6f_probes.py:81`)**: Both scripts normalize RMS to `-16 dBFS` and then run `np.clip(mono * gain, -1.0, 1.0)`, introducing harsh odd-harmonic distortion on every high-crest acoustic/jazz/classical track (unlike `encoders_v2.py`'s smooth `tanh` soft-limiter).
  4. **12 kHz Nyquist ceiling on upsampled `.opus` chunks**: `audio/chunks.py` writes mono 24 kHz Ogg/Opus (~32.5 kbps, hard low-pass at `12 kHz`). Upsampling to 48 kHz (CLAP expects up to 14 kHz) and 32 kHz (CLAP2-L expects up to 16 kHz) creates an unnatural dead band above 12 kHz (`[12, 16] kHz` for CLAP2-L, `[12, 14] kHz` for CLAP).
- **Fix**: Extract full 15.0s chunks for MERT-330M and CLAP2-L; cover contiguous MERT layer bands `((4, 11), (11, 18), (18, 25))` (or store per-layer means to learn optimal layer weights); replace `np.clip` with `tanh` soft-limiting; when re-chunking from lossless/FLAC/320k sources for Phase 7+ teachers, decode directly or store 32-48 kHz stereo chunks.

### AUD-04 [HIGH] `OpenMuQ/MuQ-MuLan-large` Last-Layer Bottleneck & Un-Renormalized Window Mean
- **Locations**: `src/eigenrhythm/audio/encoders.py:126-135`, `src/eigenrhythm/audio/encoders_v2.py:295-302`
- **Mechanism**:
  1. Verified from upstream `OpenMuQ/MuQ-MuLan-large` (`config.json`, `muq_mulan/models/audio.py`): `MuQ-MuLan` instantiates `OpenMuQ/MuQ-large-msd-iter` with **`use_layer_idx: -1`** (last layer only!) and projects it through a 512-d text-contrastive bottleneck. Text-aligned contrastive heads induce strong cone anisotropy (`rand_cos = 0.3629`, `const_mean_cos = 0.5985`) and discard fine acoustic texture present in mid-layers (layers 4-9 of 12) of pure `MuQ-large`.
  2. Both `encoders.py:134` and `encoders_v2.py:301` average two unit-norm 10s sub-windows (`0-10s` and `5-15s`) via `(lat1 + lat2) * 0.5` **without re-normalizing**. Verified in **CPU Check 4**: `mulan.npy` chunk norms range down to **`0.7910`** (`p05 = 0.9580`), silently down-weighting dynamic/contrasting sections when chunks are averaged into track embeddings!
- **Fix**: Re-normalize `F.normalize(lat1 + lat2, dim=-1)` in both `encoders.py` and `encoders_v2.py`. For Phase 7+ teacher quality, extract pure `OpenMuQ/MuQ-large-msd-iter` mid-layer representations (layers 5-9) alongside `MuQ-MuLan` text-aligned embeddings.

### AUD-05 [MEDIUM] HTDemucs `overlap=0.05`, Non-Deterministic `shifts=1`, and Duplicated Mono Input
- **Location**: `src/eigenrhythm/audio/encoders_v2.py:217-227`
- **Mechanism**: `StemSeparator.separate` uses `overlap=0.05` (HTDemucs default is `0.25`), introducing cross-fade seam artifacts inside 15s chunks (HTDemucs segment length is ~7.8s, so every 15s chunk splits across 2 segments), `shifts=1` (adds random shift non-determinism across runs unless seeded per track), and duplicates mono audio to 2 identical channels (`expand(-1, 2, -1)`) for a stereo separation model.
- **Fix**: Use `overlap=0.25` and `shifts=0` (or deterministic per-chunk seed); feed native stereo audio when available.

### AUD-06 [MEDIUM] Upstream OMAR-RQ Causal Conformer Context Asymmetry Across `K=6` Sub-Tokens
- **Location**: Upstream `mtg-upf/omar-rq-multifeature-25hz-fsq` (`config.gin`: `is_causal = True`) + `encoders_v2.py:258-276`
- **Mechanism**: Upstream OMAR-RQ uses a **causal** Conformer (`24` layers, `24 kHz`, patch `960` = `25 Hz`). Sub-token `k=0` (`[0, 2.5s]`) sees almost zero left context, while `k=5` (`[12.5, 15.0s]`) sees the full 15s history. Verified in **CPU Check 4**: `omar_temporal` norms decay monotonically across `k=0..5`: `[13.123, 13.028, 12.964, 12.898, 12.848, 12.803]`. Meanwhile `encoder_v1` predicts `K=6` tokens using **bidirectional** attention without accounting for this causal context ramp.
- **Fix**: Acceptable if `omar_temporal` targets are per-sub-token centered/whitened (P7-01), or use bidirectional teacher features (MERT/MuQ) for temporal arc distillation.

---

## Section 3: Retrieval, CF Projectors, EB-Ridge, CSLS, Whitening & Stage-2 Rerankers

### RET-01 [CRITICAL] `external_lb_cf.py` `if i < int(j):` Asymmetrically Drops CF Pairs for Late-Indexed Tracks
- **Location**: `src/eigenrhythm/bench/external_lb_cf.py:725-737` (EASE) and `:945-957` (RDLAE)
- **Mechanism**:
  Inside the per-track `for i in range(N):` top-`k=35` neighbor loop, the code guards deduplication with:
  ```python
  for j, w in zip(nbrs, vals):
      if i < int(j):
          pairs.append((i, int(j)))
  ```
  Because EASE/RDLAE `B` is **directed and asymmetric** (tail track `i` has popular track `j` in its top-35, whereas popular track `j` does NOT have tail track `i` in its top-35), discarding `i > j` throws away **100% of track `N-1`'s own top-35 neighbors** while keeping **100% of track `0`'s own top-35 neighbors**!
- **Empirical Proof (CPU Check 7d on real `stage2_cf_targets.npz`, `149,574` pure RDLAE pairs)**:
  - `100.0%` of pairs satisfy `p[:, 0] < p[:, 1]`.
  - **Own kept out-degree (`col 0`) by track-index decile**: `[39.46, 33.32, 28.12, 23.16, 18.27, 13.92, 11.00, 8.52, 4.93, 1.78]` -> **`22.17x` drop from decile 0 to decile 9!**
  - **Total pair degree by track-index decile**: `[44.83, 43.45, 42.78, 42.67, 41.20, 38.65, 30.13, 26.05, 27.67, 27.49]` -> **`1.63x` systematic CF training starvation** on the last 30% of catalog tracks (which in `bench_p6` are disproportionately long-tail / late-inserted tracks!).
- **Fix**: Canonicalize every directed neighbor edge `(a, b) = (min(i, j), max(i, j))` into a dict `pair_w[(a, b)] = max(pair_w.get((a, b), 0.0), w)` (or sum/average) instead of `if i < int(j):`.

### RET-02 [CRITICAL] `AttentiveStatsCFProjector` & `WhitenedCFProjector` SigLIP `B^2` Denominator Bug + Unmasked In-Batch Collisions
- **Locations**: `src/eigenrhythm/model/unified_v3.py:319-331`, `src/eigenrhythm/model/heads_v2.py:234-243`
- **Mechanism**:
  1. **`B^2` SigLIP denominator**: `loss_sig = sig_mat.sum() / (~same_art).float().sum().clamp(min=1.0)` divides the total `B x B` SigLIP sum by `~B^2` (`~147,000` at `B=384`) instead of `B` (`384`, per Zhai et al. SigLIP). This crushes `loss_sig` gradient by `~200x` relative to `loss_nce`, biases `logit_bias` strongly negative (since 99.7% of terms are negatives), and wastes the `0.40 * loss_sig` loss term.
  2. **Unmasked in-batch positive collisions**: `same_art` only masks `(art[ia[i]] == art[ib[j]]) | (ia[i] == ib[j])`. It never masks `ia[i] == ia[j]` or `ib[i] == ib[j]` (or genuine graph edges `(ia[i], ib[j])` that happen to appear off-diagonal). Because pairs are sampled with popularity/weight probability `p_probs`, popular anchors/targets repeat frequently in `B=384` batches, creating contradictory gradients (simultaneously pulling the same positive pair together on the diagonal and pushing it apart off-diagonal).
- **Empirical Proof (CPU Check 5 at `B=384` on real RDLAE pairs)**:
  - Average **`59.2` unmasked same-anchor/target off-diagonal collisions per batch**, corrupting **`14.2%` of all rows** in every gradient step!
- **Fix**: Divide `sig_mat` by `B` (or average positive and negative terms separately with balanced weighting); mask `(ia[:, None] == ia[None, :]) | (ib[:, None] == ib[None, :])` (off-diagonal) and any true off-diagonal edges present in `pos_adj`.

### RET-03 [CRITICAL] `SetRankV2` `same_art_bias` Dead by Default & `valid_mask=None` at Inference/Val
- **Location**: `src/eigenrhythm/model/setrank_v2.py:607, 764, 835-851, 882-884, 905-910, 962-968`
- **Mechanism**:
  1. `SetRankV2.__init__` defaults to `n_inducing=24` (`:607`), which forces `self.use_artist_bias = False` (verified in **CPU Check 6b**: `default n_inducing=24 -> use_artist_bias=False`; only `n_inducing=0` enables it). Every `ISABSetRankBlock` completely ignores `same_art_mask`, making the artist-aware attention architecture dead code in all default runs!
  2. In `predict_setrank_v2` (`:962-968`), `ab = None` when `not model.use_artist_bias`, which forces `vm = None` even when `train_setrank_v2` passed a non-None `valid_mask` (`:882-884`)! Any padded candidate slots (`len(cands) < K`) attend freely during inference.
- **Fix**: Always build and pass `valid_mask` independently of `use_artist_bias` in both `train_setrank_v2` and `predict_setrank_v2`; if artist-context attention is desired with ISAB, inject same-artist context via an explicit per-candidate artist-group pooled residual (mean/max of same-artist candidates in the Top-K list) or set `n_inducing=0` for `K <= 200`.

### RET-04 [HIGH] One-Sided CSLS Ignores History Hubness + Wrong `r_hub` on LOO Artist Centroids
- **Locations**: `src/eigenrhythm/model/unified_v3.py:657, 727-732`, `src/eigenrhythm/model/reranker_v1.py:231-235`
- **Mechanism**:
  1. `sim_c = sim - alpha * rh.unsqueeze(1)` subtracts only the **candidate** hubness `rh[c]`, omitting the **history item** hubness `rh[idxs]`. Because `rh[c]` is constant across all `L` user history columns for a given candidate row `c`, `torch.topk(sim_c, kk, dim=1)` selects the **exact same `kk` history tracks** as plain `local` kNN! Verified in **CPU Check 6c**: **`100.00%` identical top-12 history indices**. Thus hub items inside the user's own history are never penalized when computing local similarity.
  2. At `unified_v3.py:727-732`, when scoring leave-one-out artist centroids `loo_e`, `score_view` passes track-level `spec.r_hub` as `eval_r_hub`, even though `loo_e` is a unit-normalized average of multiple tracks (whose hubness distribution differs from single tracks).
- **Fix**: Subtract both sides: `sim_c = 2.0 * sim - alpha * rh.unsqueeze(1) - alpha * rh[idxs].unsqueeze(0)` (exact Conneau et al. CSLS); recompute `r_hub` for `loo_e` against the catalog (or set `eval_r_hub` from `loo_e @ catalog.T`).

### RET-05 [HIGH] `phase6g.py` Stage-2 SetRank Train/Test Mismatch & Dead Veto Metric Key
- **Location**: `src/eigenrhythm/bench/phase6g.py:315-330, 517-518, 943-945, 1036-1038`
- **Mechanism**:
  1. `sr_1t_m` and `sr_1t_r` (1-track SetRank models) are trained on `X_tr_m[:, :, :F1]`, whose `stage1_z` features (cols 0..3) and Top-500 candidate pool were generated by **LOO artist-coherence Stage-1** (`use_art_coh_base=True`), yet evaluated on **1-track Stage-1** scores and candidate pools!
  2. `_build_setrank_dataset_chunked` (`:315-330`) builds training Stage-1 scores using pure 5-view Ridge (`0%` CSLS, `0%` `mu_m`, `0%` `omar`/`stems`), whereas evaluation Stage-1 uses 88% 6-view Ridge + 12% CSLS.
  3. `phase6g.py:517-518` reads `vm_all.get("top20_skip_rate", 0.0)`, which does not exist in `veto_metrics` (returns `"skip_supp@20"`), silently logging `0.0`.
- **Fix**: Generate `sr_1t` training pools/features with `use_art_coh_base=False`; use the exact Stage-1 `EigenRhythmUnifiedV3` scorer (including CSLS and all views) when building Stage-2 training datasets; fix key name to `"skip_supp@20"`.

### RET-06 [HIGH] `reranker_v1.py` Ignores `v3_cfg` Adaptive Shrinkage & Lacks Padding Mask / Early Stop
- **Location**: `src/eigenrhythm/model/reranker_v1.py:147-150, 174-176, 303-326`
- **Mechanism**:
  `build_top_k_rerank_features` never accepts or forwards `v3_cfg` to `fast_ridge_weights_for_view`, silently ignoring Phase 6g's adaptive shrinkage/EB-mix config. `train_listnet_mlp_reranker` assumes fixed-width `K` with no padding mask if `len(cands) < K`, has no validation split / early stopping, and uses constant LR with no scheduler.
- **Fix**: Thread `v3_cfg` into `fast_ridge_weights_for_view`; add a boolean `valid_mask` (masking padded logits to `-1e9` before `log_softmax`), cosine LR decay, and validation early stopping.

### RET-07 [HIGH] `heads_v2.py` Hubness Self-Exclusion Bug & Wrong Multi-View Hub Subtraction
- **Location**: `src/eigenrhythm/model/heads_v2.py:56-58, 463, 826`
- **Mechanism**:
  1. `compute_csls_hubness` (`:56-58`) computes `topk(sim, kk + 1)[:, 1:]` instead of masking the diagonal to `-inf`. If two catalog tracks have identical embeddings (duplicates/remasters) or a track has zero norm (so self-sim `0.0` is NOT the argmax!), `[:, 1:]` either retains the self-match or drops a valid neighbor.
  2. `LeanSignedMaxSimV2` (`:463`) subtracts `views[0]`'s single `hub_vec` from **every** view `vi` (`sim_vi - 0.5 * hub_vec`), applying MuLan's hubness vector to OMAR-RQ, MERT, and stems!
- **Fix**: Explicitly fill the diagonal block `sim[row_i, col_i] = -1e9` before `topk(..., kk)`; pass per-view hubness vectors `hub_vecs[vi]` in `LeanSignedMaxSimV2`.

### RET-08 [MEDIUM] `unified_v3.py` `known_artist_boost` / `known_track_boost` ~2x Scale Shift Between `beta > 0` and `beta == 0`
- **Location**: `src/eigenrhythm/model/unified_v3.py:745-793`
- **Mechanism**: When `artist_coherence_beta > 0`, `combine_track_and_artist_coherence` z-scores the combined output (`std = 1.0`). When `beta == 0`, the raw weighted average of per-view z-scores has `std ~ 0.5-0.65` (since views are imperfectly correlated), making additive `known_artist_boost` and `known_track_boost` effectively `~1.7-2.0x` stronger in the `beta == 0` regime.
- **Fix**: Always z-score the combined Stage-1 score before adding `known_artist_boost` / `known_track_boost` (or scale boosts by the score row std).

### RET-09 [MEDIUM] `rank_quantile_bounded` Tie-Breaking Depends on Catalog Row Index
- **Location**: `src/eigenrhythm/model/whitening.py:145-147`
- **Mechanism**: `order = np.argsort(x, kind="mergesort")` assigns strictly increasing ranks `0, 1, ..., N-1` even to tied values (e.g., all tracks with `0` drums or identical quantized dynamicity values). Identical feature values get mapped to completely different quantiles depending on catalog row index!
- **Fix**: Use average ranks for ties (`scipy.stats.rankdata(x, method="average")`, or a 5-line NumPy equivalent).

### RET-10 [MEDIUM] `SetRankV2` `bce_weight=0.20` Auxiliary Head Contributes Near-Zero Top-20 Gradient at `K=500`
- **Location**: `src/eigenrhythm/model/setrank_v2.py:746-757`
- **Empirical Proof (CPU Check 6a on `B=32, K=500`, 3 positives + 497 negatives)**:
  - `ListNet (w=1.00)`: `total_grad = 0.05086` (`top20 = 0.05055`)
  - `LambdaRank (w=0.35)`: `total_grad = 0.02292` (`top20 = 0.02269`, `0.45x` of ListNet - healthy)
  - `BCE (w=0.20)`: `total_grad = 0.00086` (`top20 = 0.00019`, **`0.017x` of ListNet**) because averaging over `K=500` items with only ~3 positives dilutes positive BCE gradients by ~160x even with `pos_weight=4.0`.
- **Fix**: Normalize positive and negative BCE terms separately (or scale `pos_weight` proportionally to `(K - n_pos) / n_pos`) if binary calibration is desired.

---

## Section 4: Evaluation, Benchmark Splits & Personal Library Pipelines

### EVL-01 [HIGH] `personal_p6f.py` Multiple Silent Quality Leaks (Wrong `mix_db`, Cross-Domain PCAWhitener, Un-Reranked Previews, Dropped Skips)
- **Location**: `src/eigenrhythm/bench/personal_p6f.py:315, 412, 416-418, 706-728`
- **Mechanism**:
  1. **Wrong loudness column (`:412`)**: `p_db = p_dyn[:, 0]` (`drums_db` instead of `mix_db = p_dyn[:, 8]`).
  2. **Bench-to-personal distribution shift (`:416-418`)**: Applies `bench_p6`-fitted `PCAWhitener(drop_pc1=True)` directly to personal `omar_temporal`. Verified in **CPU Check 7b**: `bench_p6` OMAR has `norm = 11.483, pc1 = 0.9667, r(mix_db) = 0.9616` vs personal OMAR `norm = 8.416, pc1 = 0.5924, r(mix_db) = 0.8819` (while PC1 direction aligns at `|cos| = 0.9828`, the variance spectrum and mean norm differ by `36%`, distorting whitening eigenvalues on personal FLACs!).
  3. **Previews never reranked (`:706-728`)**: Stage-2 ListNet reranker is only applied to local track pools (`chrono_all_idx`, `a_pool_idx`), leaving `chrono/sticky` and `artist/sticky` 30s preview candidates un-reranked.
  4. **Explicit personal skips silently discarded (`:315`)**: `if intensity <= 0: continue` drops all Quod Libet / user skip negatives instead of passing them to `user_neg_items` (crippling personal skip vetoing!).
- **Fix**: Use `p_dyn[:, 8]` for `mix_db`; L2-normalize before `PCAWhitener` and refit or adapt whitening statistics on personal+candidate embeddings; run the Stage-2 reranker on preview pools too; pass `intensity < 0` items to `user_neg_items`.

### EVL-02 [MEDIUM] `bench_1k_p6.py` `tune_external_easer_l2` Validation Leakage Inside `G_base`
- **Location**: `src/eigenrhythm/bench/bench_1k_p6.py:741-789`
- **Mechanism**: `val_users` are sampled from `train_npz_path`, yet `tune_external_easer_l2` builds `G_base = (X.T @ X)` over **all** users in `train_npz_path` (including `val_users`'s full histories, i.e., their held-out test tracks!). Evaluating `X_val @ B` against `val_users`'s test tracks biases L2 selection toward under-regularization (smaller `lam`).
- **Fix**: Exclude `val_users`'s local indices from `X` before forming `G_base`.

### EVL-03 [MEDIUM] Production Eval & Recommendation Bugs (`eval.py`, `recommend.py`, `find.py`)
- **Locations**: `src/eigenrhythm/model/eval.py:47, 249-251`, `src/eigenrhythm/model/recommend.py:129`, `src/eigenrhythm/find.py:73-86, 303`
- **Mechanism**:
  1. **`eval.py:249-251`**: `cf_proj_cosine_scores` filters `keys` by `k in cf_map` without filtering `w = np.exp(lab.actr[played])` -> shape mismatch error whenever any played key is absent from `cf_map`.
  2. **`recommend.py:129` & `find.py:303`**: Artist diversity caps key on raw `artist.casefold()` instead of `norm_artist` / `primary_artist`, allowing `"Artist"`, `"Artist feat. X"`, and `"The Artist"` to bypass the per-artist cap.
  3. **`find.py:73-86`**: Zero-shot stem arithmetic (`--drums-like`, `--melody-like`, `--vocals-like`) averages raw un-whitened `omar_stems` (which we proved has **`0.9974`** random-pair cosine similarity and `81.7%` PC1 dominance!), causing stem search to match stem loudness rather than drum/vocal timbre.
- **Fix**: Filter `w` jointly with `k in cf_map`; key artist caps on `primary_artist(artist)`; center and drop PC1 (or PCA-whiten) `omar_stems` per stem in `find.py`.

---

## Section 5: Legacy Phase 5/6 Perceiver, TasteProjector & Session Models

### LEG-01 [CRITICAL] `GlobalTasteProjector` (`model/taste_projector.py`) Has the Same `pair_weights`-as-BCE-Target Bug
- **Location**: `src/eigenrhythm/model/taste_projector.py:439, 544-555`
- **Mechanism**:
  ```python
  norm_w = np.clip(ds.weights / max_w, 0.15, 1.0)
  y_mat[diag] = np.maximum(y_mat[diag], norm_w[sel])
  bce = F.binary_cross_entropy_with_logits(logits_sig, y_t, reduction="none")
  ```
  Every graph/label/low-score ListenBrainz edge with `norm_w < 0.50` (e.g., `graph_neighbor` `w <= 0.9` divided by `max_w = 4.0` -> `y_t = 0.225`) is pushed toward a **negative** logit (`logit(0.225) = -1.24`). This is the upstream origin of bug `P7-02` in `encoder_v1/distill.py`.
- **Fix**: Use binary `y_t = 1.0` for all positive edges and use `norm_w` strictly as the per-pair loss weight.

---

## Section 6: Summary of Local Read-Only CPU Empirical Verifications

All checks were executed locally on CPU via `uv run python` strictly read-only against `/home/q/Development/Projects/music-discovery/data/`:

| Check | Target | Key Measured Result |
|---|---|---|
| Check 1 | `bench_p6` & `personal` `dynamics.npy` + raw teachers | `r(col0 drums_db, col8 mix_db) = 0.6645` (`bench_p6`), `0.6493` (`personal`). Raw `omar.npy`: `pc1 = 0.9707`, `loud_corr(col0) = 0.6505` vs `loud_corr(col8) = 0.9660`. Raw `mert_330m.npy`: `loud_corr(col0) = 0.6113` vs `loud_corr(col8) = 0.4616`. |
| Check 2 | `encoders_v2.rms_normalize_chunks` 1x vs 2x | High-crest synth (`-27.78 dB`): 1x -> `-18.82 dB`, 2x -> `-17.23 dB`, `max|w2-w1| = 0.2508`, **`diff_SNR = 11.78 dB`**. 50 real `bench_p6` `.opus` chunks: `max|w2-w1| = 0.0350`. |
| Check 3 | `StereoMultiResFrontend` (both v1.1 & live #530 v1.2) | Stereo vs mono-folded identical audio: **`mid_mel` std ratio = `0.388x`**, **`cos = 0.3157`** (`mean_abs_diff = 0.849`); `cqt_log` std ratio = `0.388x`; `side_mel` pinned at `-1.865` (`std = 0.004`). |
| Check 4 | Live `#530` `bench_teachers_core.npz` + `omar_temporal` + `mulan` + 5-fold overlap | `mert_330m` `rand_cos = 0.9472` (`const_mean_cos = 0.9736`); `clap2_l` `(8198,3,960)` `rand_cos = 0.7407` (`const_mean_cos = 0.8594`); `mulan` `rand_cos = 0.3629` (`min norm = 0.7910`); `omar_temporal` `k=0..5` norms `[13.123..12.803]`. `held_r6` overlap = `0/2049`, but **5-fold test artist overlap = `1,327 / 1,506` (`88.1%`)**. |
| Check 5 | Live `#530` `stage2_cf_targets.npz` weights + batch collisions | **`78.92%`** of `195,848` CF pairs have `w < 0.50` (`33.68% < 0.30`), median optimal logit = **`-0.508`**. Unmasked same-anchor/target collisions: **`59.2/batch` (`14.2%` of rows)** at `B=384`, **`26.1/batch` (`9.6%` of rows)** at `B=256`. |
| Check 6 | `SetRankV2` + CSLS + `phase7_eval.py:785` | `SetRankV2` default `n_inducing=24 -> use_artist_bias=False`; `K=500` `BCE` grad = `0.017x` of ListNet (`LambdaRank = 0.451x`). One-sided CSLS top-12 indices **`100.00%` identical** to plain local kNN. Swapped `fast_roc_auc(y_bin, sc)` raises **`IndexError`**. |
| Check 7 | Live `#530` `bench_omar_*.npy`, personal OMAR, whitened teachers, RDLAE deciles | `bench_omar_temporal`: **`rand_cos = 0.9613`, `const_mean_cos = 0.9808`**; `bench_omar_stems`: **`rand_cos = 0.9974`**. Personal vs bench OMAR: norm `8.416` vs `11.483` (`PC1 |cos| = 0.9828`). Whitened `mert_330m`: `col0` corr `0.0554` vs `col8` **`0.1790` (`3.23x`)**. Pure RDLAE out-degree decile 0 vs 9: `39.46` vs `1.78` (**`22.17x`**), total degree `44.83` vs `27.49` (**`1.63x`**). |

---

## Section 7: Prioritized Remediation Roadmap

### P0: Stop-Ship Fixes Before / Immediately After `#530`
1. **Fix `Stage2SigLIPTasteLoss` (`P7-02`, `P7-12`)**: Keep `y = eye(B)` binary and use `pair_weights` strictly as a loss weight; add same-anchor/same-target collision masking.
2. **Center & whiten all Stage-1 teacher targets (`P7-01`, `P7-11`)**: Pre-whiten `bench_omar_temporal`, `bench_omar_stems` (`drop_pc1=True`), `mert_330m`, `clap2_l` (`960 -> 512`), and `mulan` so every teacher target has `rand_cos ~ 0.0` before `cosine_smooth_l1_loss`.
3. **Fix `StereoMultiResFrontend` per-block normalization (`P7-03`)**: Normalize `mid_mel`, `cqt_log`, `energy`, and `side_mel` separately + add `p=0.5` mono-fold aug in training.
4. **Fix `train_colab.py` & `datasets.py` (`P7-04`, `P7-05`, `P7-06`, `P7-07`, `P7-09`)**: Wire `Stage2CFPairAudioDataset` into Stage 2, add `get_worker_info()` sharding + shuffling, step WSD on optimizer steps, save/restore full resume state, exclude norms/scalars from weight decay, disable circular `time_shift` in Stage 1, and mask `log_vars` updates when `has_stems=False`.
5. **Fix `phase7_eval.py` (`P7-08`)**: Repair all 6 API crashes, swap `fast_roc_auc`, fix IPS input and `ug1k` EASE^R, fix `dynamics[:, 8]`, and remove the leaky 5-fold Stage-2 claim.

### P1: High-ROI Teacher Extraction, Stage-1 & Stage-2 Quality Fixes
1. **Fix `mix_db = dynamics[:, 8]` everywhere (`AUD-01`)** across all 7 files.
2. **Fix `external_lb_cf.py` `if i < int(j):` (`RET-01`)** and rebuild RDLAE pairs symmetrically (recovers late-index/long-tail CF coverage).
3. **Fix `unified_v3.py` / `heads_v2.py` CF projector (`RET-02`)**: Fix SigLIP `B^2` denominator and off-diagonal collision masking.
4. **Fix `unified_v3.py` two-sided CSLS (`RET-04`)** and `heads_v2.py` diagonal masking (`RET-07`).
5. **Fix `SetRankV2` (`RET-03`, `RET-05`)**: Always pass `valid_mask` at inference, fix `sr_1t` train/test mismatch, and match Stage-1 feature builder (`6-view + CSLS`).
6. **Upgrade teacher extraction (`AUD-02`, `AUD-03`, `AUD-04`)**: Eliminate double RMS norm in `encoders_v2.py` (and add single-pass RMS norm to `encoders.py`); extract full 15s chunks for MERT-330M (with contiguous layers `4..24` including 9-11) and CLAP2-L with smooth soft-clipping; re-normalize MuLan `(lat1 + lat2)` and evaluate raw `MuQ-large` mid-layers (`5-9`).

### P2: Production & Personal Library Cleanups
1. Fix `personal_p6f.py` (`EVL-01`), `taste_projector.py` (`LEG-01`), `find.py` stem whitening & `eval.py`/`recommend.py` (`EVL-03`), `whitening.py` tie ranks (`RET-09`), and `bench_1k_p6.py` EASE^R validation exclusion (`EVL-02`).


---

# Round 2 Deep Audit Addendum (`#537` `underground_1k`, `encoder_v1` v1.2 Math & ONNX/INT8, Commercial API Matching & Data-Integrity Sweep)

**Round 2 Scope**:
1. Full line-by-line read-only audit of the live `#537` worktree (`/home/q/.local/share/seimei/worktrees/937cf09e-eigenrhythm-underground-1k/src/eigenrhythm/bench/underground_1k/*`) and `data/bench_underground_1k/`.
2. Deep mathematical and numerical audit of live `#530` `encoder_v1` v1.2 (`RMSNorm`, `RoPEGQAAttention`, `SwiGLUConformerFFN`, `FreqTimeConv2dStem`, `AttentiveStatsPool`, PocketFFT external STFT, and ONNX FP16 / Dynamic INT8 quantization).
3. Remaining modules (`bench/frontier_apis.py`, `bench/api_cache.py`, `bench/dynamicity.py`, `bench/eval_suite.py`, `bench/frontier_models.py`, `bench/baselines.py`, `harvest/graph.py`, `harvest/previews.py`, `ingest/matching.py`, `textnorm.py`, `audio/chunks.py`).
4. Exhaustive read-only data-integrity sweep across all 53,880 tracks in `bench_p6` (`10,247`), `bench_underground_1k` (`17,303`), `personal` (`26,330`), and `fast_pack_p6f.npz` (NaNs, Infs, fp16 saturation, zero-norm rows, silent chunks, duplicate remasters, cross-artist audio duplicates, and artist-name collisions).

---

## Round 2 Master Severity Index

| ID | Severity | Subsystem | Location | Summary | Verified |
|---|---|---|---|---|---|
| UG1K-01 | CRITICAL | `#537` Commercial APIs | `underground_1k/commercial_apis.py:56-58`, `evaluate.py:1132` | `collect_api_subset_seeds` uses `seed=42+local_0..249` instead of `42+orig_0..999` -> 29.5% of top-6 cold seeds differ across 90.4% of 250u users | CPU check R2-3 (537-A) |
| UG1K-02 | CRITICAL | `#537` Eval Metrics | `underground_1k/evaluate.py:96-105` | `fast_pr_auc` uses `mergesort` with zero tie-averaging -> up to 85x PR-AUC inflation (`0.1190` vs `0.0014`) on flat-zero sparse models | CPU check R2-3 (537-B) |
| UG1K-03 | CRITICAL | `#537` 5-Fold Audit | `underground_1k/evaluate.py:1102, 1306` | `strict_5fold_0play_artist_audit` ranks over 5x smaller `fold_pool` (~3,460 tracks vs ~16,900) -> ~1.75x NDCG@20 inflation | CPU check R2-3 (537-C) |
| UG1K-04 | CRITICAL | `#537` x `#530` Phase 7 | `phase7_eval.py:194-209, 764` + `underground_1k/corpus.py:920-948` | `ug1k` chunks are `48 kHz / 10.0s` (not `24 kHz / 15s`) -> `torchaudio` missing silently returns 100% all-zero silence for all 17,303 tracks, plus 33% zero-padding & `dynamics[:, 8]` `IndexError` on 8-d array | CPU check R2-3 (537-E) |
| UG1K-05 | CRITICAL | `#537` Deezer API | `underground_1k/commercial_apis.py:119` | Calls `norm_artist(t.get("title"))` instead of `norm_title(...)` on Deezer radio titles -> drops leading `"the "` and fails to strip version/feat noise | Code trace |
| UG1K-06 | HIGH | `#537` 250u Subset | `underground_1k/corpus.py:1602, 1639-1642` | 250u API subset selects top-41 heaviest power users per genre (`med 515` tracks vs `296` for 750u, `1.74x` heavier), inflating 250u scores +21-27% | CPU check R2-3 (537-D) |
| UG1K-07 | HIGH | `#537` Eval / Audit | `underground_1k/commercial_apis.py:493`, `evaluate.py:296-299,563,844,985` | `art_to_dz` overwrites valid Deezer ID with `0`; `ips_debiased_ndcg_at_k` uses 1k bench plays instead of external LB plays; `+art_coh` lacks `tau=2.0` shrinkage; `cap=2` is a 100% no-op (`max=2` tracks/artist); R6 leaks seen-artist siblings | CPU check R2-2 |
| V12-01 | CRITICAL | `encoder_v1` v1.2 | `v12_model.py:197-199, 490-493` | `RMSNorm` and `AttentiveStatsPool` lack `fp32` upcast -> under fp16 a single `|x| > 256` silently zeroes out the entire 768-d token (`isfinite=True`!) | CPU check R2-4 |
| V12-02 | HIGH | `encoder_v1` v1.2 | `v12_model.py:298` (`FreqTimeConv2dStem`) | Second joint 240-ch `feat_norm = RMSNorm(240)` STILL rescales mono `mid_mel` by `1.1193x` vs stereo even after fixing `StereoMultiResFrontend` | CPU check R2-4 |
| V12-03 | HIGH | `encoder_v1` v1.2 ONNX | `v12_export_onnx.py:171-177, 372` | `quantize_dynamic` uses `per_channel=False` `QUInt8` + asserts `min_cosine >= 0.999` on INT8 -> drops to `0.9920` on SwiGLU outlier matrices (`0.99925` with `per_channel=True`) | CPU check R2-4 |
| V12-04 | HIGH | `encoder_v1` v1.2 | `v12_model.py:741-746, 763-780` | Single shared `stem_gate_head` (no stem ID embedding, reuses `stream_queries` on `h_gate`) + single shared `final_norm` & `global_pool` across all 6 layer-weighted heads | Code trace |
| DATA-01 | HIGH | Catalog / TextNorm | `textnorm.py:9, 12`, `bench_p6`, `ug1k` | `remaster(ed)?( \d{4})?` misses `"2004 Remaster"` -> `161` audio dup pairs (`cos > 0.999`) in `bench_p6` (`44` cross-artist, leaking into `9` cold-unseen-artist users!) + `29` in `ug1k`; `\bwith\b` truncates band names (`"In Love With a Ghost" -> "in love"`, `"My Life with the Thrill Kill Kult" -> "my life"`) | CPU check R2-2 |
| DATA-02 | HIGH | Cross-Bench Overlap | `bench_p6` vs `bench_underground_1k` | `422 / 12,097` (`3.49%`) artists and `109 / 17,303` tracks overlap between `bench_p6` and `ug1k` (contradicting `phase7_eval.py`'s "0% seen tracks/artists" claim); `0/1000` user overlap verified clean | CPU check R2-5 |
| DATA-03 | MEDIUM | Embeddings / Audio | `bench_p6`, `personal` `dynamics.npy` | `0` NaNs / `0` Infs / `0` zero-norm rows across all 53,880 tracks (clean!), but `11` silent chunks (`3` all-silent tracks) in `bench_p6` and `7` (`2` all-silent tracks) in `personal` | CPU check R2-1 |
| MISC-01 | MEDIUM | Commercial Match / Graph | `frontier_apis.py:924, 977`, `harvest/graph.py:347-350`, `baselines.py:514, 785`, `dynamicity.py:104` | `split_artists` called on already-normalized `norm_artist` (never splits); `CatalogMatcher` cache key omits `extra_artists`; `harvest/graph.py` clusters artists on raw loudness-dominated OMAR; `baselines.py` repeats `B^2` SigLIP / collision bugs; `dynamicity.py` pools all 4 stems in one PCAWhitener | Code trace |

---

## Section 8: Live `#537` `bench_underground_1k` Worktree Audit (Read-Only)

### UG1K-01 [CRITICAL] `collect_api_subset_seeds` Uses Local Index `0..249` Instead of Original `0..999` for Cold-Split Seed
- **Location**: `src/eigenrhythm/bench/underground_1k/commercial_apis.py:56-58` and `evaluate.py:1132-1145` (in `#537` worktree)
- **Mechanism**:
  In `evaluate.py:276`, the ground-truth unseen-artist split for user `ui` (`0..999`) uses `seed = 42 + ui`. When Stage 5 evaluates the 250-user API subset (`evaluate.py:1132`), it slices `api_users = [corpus["users"][i] for i in api_indices]` (length 250) and passes it to `score_and_audit_commercial_apis` -> `collect_api_subset_seeds`, which runs:
  ```python
  for ui, u in enumerate(api_users):
      csp = make_cold_artist_split(u.listens, track_artist_id, holdout_frac=0.20, seed=42 + ui)
  ```
  Because `ui` here is `0..249` instead of `api_indices[ui]` (`0..999`), the cached API seeds are collected from the **wrong 80/20 artist split**! Scoring then runs on the true `api_c_items`, causing silent cache misses on the commercial APIs (`YTM Radio`, `Tidal v2`, `Deezer Radio`) whenever a user's true top-6 training seeds were held out in the mismatched split. (Note: `run_ug1k_stage45_merge:1424` passes all 1,000 users so `ui == orig_ui` matches there, but the 250-user path in `run_ug1k_benchmark:1132` is affected.)
- **Empirical Proof (CPU Check R2-3 / 537-A on real `bench_underground_1k/corpus.sqlite`)**:
  - **`443 / 1,500` (`29.5%`) of top-6 cold-split seeds differ** between `seed = 42 + local_ui` and `seed = 42 + orig_ui`, affecting **`226 / 250` (`90.4%`) of the 250 API subset users**!
- **Fix**: Pass `api_c_items`, `api_t_items`, `api_r6_items` directly into `collect_api_subset_seeds` (or pass `orig_user_indices`) instead of recomputing splits inside `commercial_apis.py`.

### UG1K-02 [CRITICAL] `fast_pr_auc` Uses `mergesort` Without Tie Handling, Massively Distorting Sparse API / Zero-Score PR-AUC
- **Location**: `src/eigenrhythm/bench/underground_1k/evaluate.py:96-105`
- **Mechanism**:
  `order = np.argsort(-scores, kind="mergesort")` breaks all ties by catalog `track_id` index order. On sparse commercial APIs (`YTM`, `Tidal`, `Deezer`) and `EASE^R`/`Popularity` in Regime 6 (where 95-100% of candidates have `score == 0.0`), `fast_pr_auc` awards huge precision to whichever zero-scored positives happen to have low catalog indices!
- **Empirical Proof (CPU Check R2-3 / 537-B)**:
  - On 3,460 flat-zero candidates with 5 positives: early-index positives yield `ug1k fast_pr_auc = 0.1190` vs true exact AP = `0.0014` (**`85x` inflation!**); late-index positives yield `0.0009` (`36%` deflation).
- **Fix**: Use tie-grouped exact Average Precision (matching `sklearn.metrics.average_precision_score` as in `bench_1k_p6.py:431`).

### UG1K-03 [CRITICAL] `strict_5fold_0play_artist_audit` Ranks Over a 5x Smaller Candidate Pool (`fold_pool`), Inflating NDCG@20 by ~1.75x
- **Location**: `src/eigenrhythm/bench/underground_1k/evaluate.py:1102-1114` and `:1306-1318`
- **Mechanism**:
  In `cold_unseen_artist` (`:549`), candidates are ALL unseen-artist tracks (`~16,900` tracks). In `strict_5fold_0play_artist_audit` (`:1102`), `fold_pool = np.where(np.isin(arts, list(excl_a_set)))[0]` restricts the candidate pool to ONLY the 20% held-out fold tracks (`~3,460` tracks, 5x fewer distractors!).
- **Empirical Proof (CPU Check R2-3 / 537-C)**:
  - For an identical score distribution (`10` positives, `mean +2.2`), shrinking the candidate pool from `16,900` to `3,460` inflates `NDCG@20` from **`0.2113` to `0.3707` (`1.75x` artificial inflation)**! Comparing `strict_5fold` NDCG@20 directly against `cold_unseen_artist` NDCG@20 is invalid.
- **Fix**: Score and rank held-out fold targets against the FULL unseen-artist candidate pool `~np.isin(arts, seen_artists)` (just like `phase6g.py` and `cold_unseen_artist`), not `fold_pool` alone.

### UG1K-04 [CRITICAL] `ug1k` 48 kHz / 10.0s Chunks Trigger All-Zero Silence + `IndexError` in `phase7_eval.py`
- **Locations**: `underground_1k/corpus.py:920-948`, `underground_1k/extract_colab.py:126-164`, and `bench/phase7_eval.py:194-209, 764` (v1.2 tar)
- **Empirical Proof (CPU Check R2-3 / 537-E on 10 real `bench_underground_1k/chunks/*.opus` files)**:
  - Actual `ug1k` chunks are **`48,000 Hz`**, **`10.0s`** (`dynamics.npy` shape `(17303, 3, 8)` with `mix_db` at col `0`).
  - `phase7_eval.py:203-209`: sees `sr == 48000 != 24000`, tries `import torchaudio.functional as AF` (not installed in CPU `.venv`), catches `ModuleNotFoundError` in bare `except Exception`, and **silently returns all-zero waveforms for all 17,303 tracks**!
  - Even after fixing resampling, `phase7_eval.py:194-207` copies 10.0s into a 15.0s zero buffer (`360,000` samples), turning the final 5.0s (`480/1440` frames, `k=4, 5`) into digital silence (`log(1e-6) = -13.82` across all 240 channels!).
  - And `phase7_eval.py:764` indexes `dynamics.mean(axis=1)[:, 8]` on an 8-column array -> immediate **`IndexError`**.
- **Fix**: Use `scipy.signal.resample_poly(w, 1, 2, axis=-1)` (48k -> 24k); loop/reflect-pad or run dynamic-length 10s inference on 10s chunks instead of zero-padding 33% silence; index `[:, 0]` when `dynamics.shape[-1] == 8`.

### UG1K-05 [CRITICAL] `cache_ug1k_deezer` Calls `norm_artist` Instead of `norm_title` on Track Titles
- **Location**: `src/eigenrhythm/bench/underground_1k/commercial_apis.py:119`
- **Mechanism**: `"norm_title": norm_artist(t.get("title") or "")` strips leading `"the "` from titles (breaking `"The End"`, `"The River"`, etc.) and fails to strip bracketed `(Remastered)` / `(Radio Edit)` noise, causing silent track-matching misses inside `map_deezer_scores`.
- **Fix**: Import and call `norm_title(t.get("title") or "")`.

### UG1K-06 [HIGH] 250-User Commercial API Subset Selects Top-41 Heaviest Power Users Per Genre (Not Stratified!)
- **Location**: `src/eigenrhythm/bench/underground_1k/corpus.py:1602, 1639-1642`
- **Empirical Proof (CPU Check R2-3 / 537-D)**:
  - `corpus.py:1602` sorts qualifying users descending by `(matched_artists, matched_tracks)`, and `:1641` takes `sel_by_g[g][:41]` for `is_api_subset=1`.
  - Result: the 250 API subset users have **median `515` tracks / `450` artists** vs **median `296` tracks / `256` artists** for the remaining 750 users (**`1.74x` heavier power users!**). That directly explains why `models_250_api_subset` scores **`+21-27%` higher** than `models_1000_users` (`eigenrhythm_flagship_cap2`: `0.2551` vs `0.2102`; `pure_audio_1track`: `0.1822` vs `0.1440`).
- **Fix**: Sample `api_subset` uniformly (or stratified by activity quartiles) within each macro-genre rather than taking the top-41 slice of a richness-sorted list.

### UG1K-07 [HIGH] Additional `#537` Subtle Evaluation & Coverage Audit Flaws
- **Locations**: `underground_1k/commercial_apis.py:493`, `underground_1k/evaluate.py:296-299, 563, 844, 985, 1046-1048`
- **Mechanisms**:
  1. `commercial_apis.py:493`: `art_to_dz = {m["norm_artist"]: int(m.get("deezer_artist_id") or 0) for m in catalog_meta}` overwrites a valid non-zero Deezer artist ID with `0` whenever a later track by the same artist came from iTunes/SoundCloud, inflating reported Deezer artist miss rates.
  2. `evaluate.py:296-299, 563`: `ips_debiased_ndcg_at_k` weights positives by `corpus["global_train_plays"]` (summed from the 1,000 benchmark users' temporal train splits, sparse and cross-user coupled) instead of `ext_track_plays` (disjoint external LB plays).
  3. `evaluate.py:844, 985, 1101`: Combines track + artist coherence via raw `zscore_rows(eb) + beta * zscore_rows(art)` **without** `tau=2.0` artist-size shrinkage (`combine_track_and_artist_coherence`). Since `art` is `0.0` for 1-track artists (which are a huge share of `ug1k`), z-scoring shifts all 1-track artists by `-mean(art)/std(art)`.
  4. **Artist cap `cap=2` is a 100% no-op on `ug1k`**: Verified in CPU Check R2-2: `100.0%` of `ug1k`'s `12,097` artists have `<= 2` tracks (`max = 2`), which is why `eigenrhythm_flagship_cap2` (`0.21018`) and `eigenrhythm_peak_capNone` (`0.21018`) are identical to 5 decimal places.
  5. **Regime 6 (`zero_play_cold_start`) tests seen-artist sibling transfer**: Because `make_zero_play_holdout` holds out 20% of *tracks* rather than *artists*, `r6_train_items` retains the user's sibling tracks by the same artist; LOO artist coherence (`+art_coh`) matches the held-out track's sibling directly to itself in the user's training history (explaining why `+art_coh` jumps `+0.062` on R6 while slightly hurting `cold_unseen_artist` on `pure_audio`).

---

## Section 9: `encoder_v1` v1.2 Deep Architecture, Numerical Precision & ONNX/INT8 Audit

### V12-01 [CRITICAL] `RMSNorm` & `AttentiveStatsPool` Lack `fp32` Upcast -> Silent Zero-Collapse Under `fp16` & Drift Under `bf16`
- **Location**: Live v1.2 `encoder_v1/model.py:197-199` (`RMSNorm.forward`) and `:490-493` (`AttentiveStatsPool.forward`)
- **Mechanism**:
  ```python
  rms_inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
  return (x * rms_inv) * self.weight
  ```
  Neither `RMSNorm` nor `AttentiveStatsPool` upcasts `x` to `torch.float32` before squaring and averaging.
- **Empirical Proof (CPU Check R2-4 & Confirmation Check)**:
  - In `fp16`, when a single channel hits `|x| = 300` (`300^2 = 90000 > 65504 -> Inf`), `rsqrt(Inf) = 0.0`, so `x * 0.0 = 0.0` **silently zeroes out the ENTIRE 768-dim token (`max_abs = 0.000000`) while `torch.isfinite(y).all() == True`!** Completely invisible to NaN/Inf assertions!
  - In `bf16` at small activation scale (`std=0.02`), naive `bf16` RMSNorm increases max abs error from `0.0237` (fp32 upcast) to `0.0299` across each of the 60 RMSNorm layers.
- **Fix**: Compute `xf = x.float(); y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps); return (y * self.weight.float()).to(x.dtype)` (and same `float()` upcast inside `AttentiveStatsPool`).

### V12-02 [HIGH] `FreqTimeConv2dStem` Joint `feat_norm = RMSNorm(240)` Perpetuates Mono-vs-Stereo Shift
- **Location**: Live v1.2 `encoder_v1/model.py:251, 298`
- **Mechanism**: Even after fixing `StereoMultiResFrontend` (`P7-03`) to normalize each feature block separately and zero out `side_mel` on mono inputs, `FreqTimeConv2dStem.forward` immediately applies a second joint `RMSNorm(240)` over `[mid_mel(96), side_mel(48), cqt_log(84), energy(12)]`.
- **Empirical Proof (CPU Check R2-4 / V12-B)**: When `side_mel == 0` (mono) vs `std == 1` (stereo), `RMSNorm(240)` inflates mono `mid_mel` and `cqt_log` std by **`1.1193x`** (`sqrt(240 / 192) = 1.1180x`).
- **Fix**: Replace joint `feat_norm = RMSNorm(240)` with 4 independent branch norms (`RMSNorm(96)`, `RMSNorm(48)`, `RMSNorm(84)`, `RMSNorm(12)`).

### V12-03 [HIGH] Dynamic INT8 Export Uses `per_channel=False` `QUInt8` & Asserts `min_cosine >= 0.999`
- **Location**: Live v1.2 `encoder_v1/export_onnx.py:171-177, 372`
- **Mechanism**: `quantize_dynamic(..., weight_type=QuantType.QUInt8)` defaults to **`per_channel=False`** (one single quantization scale for an entire `768 x 2304` QKV or SwiGLU matrix), yet `export_and_benchmark_tier:372` asserts `min_cosine=0.999` on the INT8 graph! The smoke test passed (`0.99985`) ONLY because it tested untrained Gaussian weights. Trained SwiGLU projections consistently develop channel outliers.
- **Empirical Proof (CPU Check R2-4 / V12-D)**: On a `768 x 1152` matrix with 4 outlier channels (`15x`), `per_channel=False` `QUInt8` drops non-outlier cosine to **`0.99200`** (failing the `0.999` assertion!) while `per_channel=True` holds **`0.99925`** (`10.7x` lower cosine error).
- **Fix**: Set `per_channel=True` (and `weight_type=QuantType.QInt8` for symmetric signed weights) in `quantize_dynamic`, and use `min_cosine=0.995` for INT8 verification while keeping `0.999` for FP32/FP16.

### V12-04 [HIGH] Shared `stem_gate_head`, `final_norm`, and `global_pool` Bottleneck Per-Head Layer Weighting
- **Location**: Live v1.2 `encoder_v1/model.py:741-746, 763-780`
- **Mechanism**:
  1. `stem_gate_head` is a single shared MLP across all 4 stems (`drums, bass, other, vocals`) with no stem-identity embedding, and `gate_stream_h = self._stream_attend(h_gate, K)` reuses `self.stream_queries` (trained on `h_stream` for OMAR distillation) on `h_gate` (a different layer-weighted mixture).
  2. All 6 layer-weighted heads (`stream`, `gate`, `mulan`, `clap2`, `cf`, `dynamics`) share ONE `self.final_norm` weight vector and ONE `self.global_pool` (`AttentiveStatsPool`), forcing every head to attend to identical frames in the same normalized subspace and undermining per-head layer specialization.
- **Fix**: Add a learnable `(4, d_model)` stem-ID embedding (or 4 lightweight gate heads) and give each global head family its own `RMSNorm` + `AttentiveStatsPool` (~0.5% extra params).

---

## Section 10: Deep Data-Integrity, Deduplication & Remaining Module Findings

### DATA-01 [HIGH] Remaster Regex Misses `"YYYY Remaster"` + `\bwith\b` Truncates Band Names -> Cross-Artist Cold-Start Leakage
- **Locations**: `src/eigenrhythm/textnorm.py:9, 12`, `bench_p6`, `bench_underground_1k`
- **Empirical Proof (CPU Check R2-2 & Confirmation Check)**:
  1. `_NOISE` (`textnorm.py:12`) uses `remaster(ed)?( \d{4})?`, which misses **`2004 Remaster` / `2011 Remastered Version` / `2015 Remaster`** (year BEFORE `remaster`). Result: **`161` near-identical audio duplicate pairs (`mulan cos > 0.999`) in `bench_p6`** (e.g., `Fleetwood Mac - Dreams` vs `Dreams - 2004 Remaster`, `cos = 1.0`) and **`29` in `ug1k`** (`Tito & Tarantula - After Dark` vs `After Dark - 2015 Remaster`, `cos = 1.0`; `You & Me Song` vs `You and Me Song`, `cos = 1.0`).
  2. **`44` of the `161` `bench_p6` audio-duplicate pairs sit under DIFFERENT artist IDs**, directly leaking exact audio (`cos > 0.999`) across **`9` users (`10` pairs)** in `bench_p6`'s 258-user `cold_unseen_artist` train/test split!
  3. `_FEAT` (`textnorm.py:9`) includes `with`, truncating real band names: `'In Love With a Ghost' -> 'in love'` (`bench_p6`), `'My Life with the Thrill Kill Kult' -> 'my life'`, `'Away With Words' -> 'away'`, `'Good With Grenades' -> 'good'`, `'We Butter The Bread With Butter' -> 'we butter the bread'` (`ug1k`).
  4. `ug1k` collapses **`98` distinct `artist_mbid`s** onto identical `norm_artist` strings (merging unrelated homonymous bands like `"The Birthday Party"`, `"Irene"`, `"The Feeling"`).
- **Fix**: Update `_NOISE` to `(?:\b\d{4}\s+)?remaster(?:ed)?(?:\s+\d{4})?(?:\s+version)?\b`; restrict `with` in `_FEAT` to parenthetical/delimited collaboration patterns (not mid-band-name `with`); deduplicate catalogs by audio cosine `> 0.998` before building benchmark splits; key `track_artist_id` on `artist_mbid` when present before falling back to `norm_artist`.

### DATA-02 [HIGH] `bench_p6` vs `bench_underground_1k` Catalog Overlap (`422` Artists, `109` Tracks)
- **Empirical Proof (Confirmation Check)**:
  - `bench_p6` and `bench_underground_1k` share **`422 / 12,097` (`3.49%`) artists** and **`109 / 17,303` exact tracks** (while user overlap is verified **`0 / 1,000`**).
  - Because `phase7_eval.py:689` claims `bench_underground_1k` is `"(0% seen tracks/artists!)"` for `encoder_v1` (which trained on 80% of `bench_p6`), evaluation on `ug1k` should either mask out those `422` overlapping artists or exclude them from `bench_train_manifest.json`.

### DATA-03 [MEDIUM] Clean Finite Arrays Across All 53,880 Tracks, Plus Minor Silent-Chunk Contamination
- **Empirical Proof (CPU Check R2-1)**:
  - **Verified clean**: `0` NaNs, `0` Infs, and `0` zero-norm track/chunk embeddings across every `.npy` in `bench_p6` (`10,247`), `ug1k` (`17,303`), `personal` (`26,330`), and `fast_pack_p6f.npz`.
  - **Minor contamination**: `11` silent chunks (`<-57 dB`, `3` all-silent tracks) in `bench_p6` and `7` silent chunks (`2` all-silent tracks) in `personal` (`0` in `ug1k`, thanks to `corpus.py:928` `rms < 1e-4` gate). `mert_330m.npy` has fp16 `absmax = 286.75` (`ULP = 0.25` at `~256`).

### MISC-01 [MEDIUM] Remaining Subtle Bugs in Commercial Matching, Harvester Clustering & Baselines
- **`bench/frontier_apis.py:924` (`CatalogMatcher.match_artist`)**: Calls `split_artists(cand)` on already-normalized `norm_artist` strings (where `&`, `,`, `/` were already replaced with spaces by `norm_artist`), so multi-artist strings never split. Also `:977` cache key `ck = (code, na, nt, vtoks)` omits `extra_artists`.
- **`harvest/graph.py:347-350` (`_artist_embedding_clusters`)**: Clusters user library artists via k-means over **raw un-whitened `omar`** (97% loudness PC1) concatenated with `mulan`, grouping artists by loudness rather than genre/style.
- **`bench/baselines.py:505-514, 785`**: `train_bench_cf_projector` repeats the `B^2` SigLIP denominator and unmasked collision bugs (`RET-02`); `PrecomputedCatalogTensors` (`:785`) omits `drop_pc1=True` on raw OMAR-RQ.
- **`bench/dynamicity.py:104`**: Fits one single `PCAWhitener` across all 4 stems pooled together (top PCs encode stem identity rather than within-stem timbre drift).

---

# Round 3 Deep Addendum: Live `#530` v1.2 Audit, Remaining Modules, Personal Pipeline Leaks & Test Blind Spots

Round 3 audited the live `#530` worktree (`/home/q/.local/share/seimei/worktrees/05e1344c-eigenrhythm-p7-distill/`), every remaining untouched module in `src/eigenrhythm/` (`ingest/`, `harvest/`, `db.py`, `find.py`, `textnorm.py`, `model/data.py`, `model/eval.py`, `model/bandit.py`, `model/session.py`, `model/recommend.py`, `model/setrank_v2.py`, `model/reranker_v1.py`, `encoder_v1/compat.py`, `audio/quality.py`, `audio/embed.py`, `audio/dora_remote.py`, `server/app.py`), the `tests/` suite for tautological ML tests, and deep numerical/tie-breaking/split edge cases (`bf16` autocast matmul downcast, Barron softmax/BCE saturation, OMAR-RQ fp16 dynamic range, tie-breaking, and chronological splits).

**Round 3 New Findings Totals:** **6 CRITICAL**, **9 HIGH**, **2 MEDIUM** (bringing cumulative Rounds 1+2+3 totals to **25 CRITICAL**, **27 HIGH**, **12 MEDIUM**).

---

## Section 11: Live `#530` (`encoder_v1` v1.2) Fresh Bugs & Remaining Gaps

> **Verified already fixed in live `#530`**: `RMSNorm` & `AttentiveStatsPool` fp32 upcast (`V12-01`), independent per-stream `FreqTimeConv2dStem` norms (`V12-02`), `quantize_dynamic(per_channel=True, QInt8)` + `min_cosine=0.995` (`V12-03`), `ug1k` `dyn_ug_raw` col-0 fix & reflect-padding in `_decode_and_stft_track` (`UG1K-04`), and `import torch.nn.functional as F` in `tests/test_phase7_eval.py`. The 3 bugs below remain live in `#530`.

### P7-13 [CRITICAL] Guaranteed Crash (`TypeError` + Reversed Tuple Unpack) in Live `#530` `phase7_eval.py`
- **Location**: Live `#530` `src/eigenrhythm/bench/phase7_eval.py:686-696` vs `src/eigenrhythm/model/unified_v3.py:249-350`
- **Mechanism**:
  1. `evaluate_encoder_v1_on_bench_p6` calls `cf_f_emb, _ = train_attentive_stats_cf_projector(..., out_dim=256, epochs=25, seed=seed + fi)`.
  2. `train_attentive_stats_cf_projector` accepts `proj_dim: int = 512` and `steps: int = 1200` (it has NO `out_dim` and NO `epochs` parameters -> immediate `TypeError`!).
  3. Its return signature is `tuple[AttentiveStatsCFProjector, np.ndarray]` (`(model, emb)`), NOT `(emb, model)`. Unpacking `cf_f_emb, _` assigns the PyTorch `nn.Module` to `cf_f_emb` and discards the embeddings!
- **Empirical Proof (CPU Check R3-1)**: `inspect.signature(train_attentive_stats_cf_projector)` confirms `has out_dim: False`, `has epochs: False`, return annotation `tuple[AttentiveStatsCFProjector, np.ndarray]`.
- **Fix**: Replace with `_, cf_f_emb = train_attentive_stats_cf_projector(..., proj_dim=256, steps=600, seed=seed + fi)` and add a dry-run test in `tests/test_phase7_eval.py` that actually executes `evaluate_encoder_v1_on_bench_p6` on a tiny synthetic pack.

### P7-14 [CRITICAL] `train_colab.py` Stage 2 Never Wires P7-12 / FM-1 / PureSVD Inputs + Unnormalized `pair_weights` Shrinks Positives `2.43x`
- **Locations**: Live `#530` `src/eigenrhythm/encoder_v1/train_colab.py:322-325, 434, 472-484` and `src/eigenrhythm/encoder_v1/distill.py:551-552`
- **Mechanism**:
  1. `#530` added `idx_a`, `idx_b`, `neg_weight_matrix`, `svd_target_a`, and `svd_target_b` to `Stage2SigLIPTasteLoss` (`distill.py:511-583`) and built signed negative RDLAE edges (`FM-1`) in `stage2_cf_targets.npz`, yet `train_colab.py:322-325` calls `criterion(oa, ob, pair_weights=pw, artist_a=art_a, artist_b=art_b, anchor_a=anchor_a, anchor_b=anchor_b)` passing NONE of `idx_a`, `idx_b`, `neg_weight_matrix`, or `svd_target`. Moreover, `run_colab_encoder_train` (`:434, 472-484`) requires `n_shards > 0` and never uploads `stage2_pairs.json` / `stage2_cf_targets.npz` to Colab.
  2. In `distill.py:551-552`, `weight_mat = torch.diagonal_scatter(weight_mat, pw)` places raw `pair_weights` directly on positive pairs while every negative gets weight `1.0` (or up to `2.5` with `neg_weight_matrix`) without mean-normalizing `pw`.
- **Empirical Proof (CPU Check R3-2)**: On live `data/phase7_v12/local_pack/stage2_cf_targets.npz` (`286,953` pairs), `weights.mean() = 0.4118` (`median = 0.3635`, `77.32% < 0.50`). Placing unnormalized `pw` against `1.0` negatives silently down-weights all positive CF edges by **`2.43x`** (optimal logit bias shift `log(0.4118) = -0.887`).
- **Fix**: Wire `idx_a`, `idx_b`, `neg_weight_matrix`, `svd_target_a`, `svd_target_b` in `train_colab.py` (and upload Stage-2 pair artifacts when `stage == "stage2"`). Mean-normalize `pw = pw / pw.mean().clamp(min=1e-4)` before scattering onto `weight_mat` so relative pair confidence is preserved without shifting global pos/neg balance.

### P7-15 [HIGH] `torch.amp.autocast("cuda", dtype=bfloat16)` Silently Downcasts `.float()` Matmuls (`@`) Inside Stage 1 & Stage 2 Losses
- **Locations**: Live `#530` `src/eigenrhythm/encoder_v1/distill.py:198-199, 534-540` and `src/eigenrhythm/encoder_v1/train_colab.py:303-325`
- **Mechanism**: `train_colab.py:303-325` calls `criterion(...)` inside `with torch.amp.autocast("cuda", dtype=amp_dtype):`. Although `relational_affinity_loss` (`:193-199`) and `Stage2SigLIPTasteLoss.siglip_loss` (`:534-540`) explicitly call `.float()` on `s_n`, `t_n`, `za_n`, `zb_n`, PyTorch autocast **overrides fp32 inputs at `aten::mm` (`@`) and silently casts them back to `bfloat16`** (7 mantissa bits)!
- **Empirical Proof (CPU Check R3-3)**: Under `torch.amp.autocast("cpu", dtype=torch.bfloat16)`, `za_f.dtype == torch.float32` yet `(za_f @ zb_f.T).dtype == torch.bfloat16`, producing `max_sim_err = 8.35e-4` (`14,000x` larger than fp32's `5.96e-8`) and `max_logit_err = 0.0334` at `scale=40` (up to `0.156` near `sim=0.5`). Wrapping in `torch.amp.autocast(..., enabled=False)` restores exact `torch.float32` (`5.96e-8` error).
- **Fix**: Wrap `AMRadioMultiTeacherLoss.forward`, `relational_affinity_loss`, and `Stage2SigLIPTasteLoss.siglip_loss` in `with torch.amp.autocast(device_type=za.device.type, enabled=False):` (or move `criterion(...)` outside the autocast context in `train_colab.py`).

---

## Section 12: Personal Library, Text Normalization, Ingestion & Serving Bugs

### PERS-01 [CRITICAL] 42.1% (`172 / 409`) of Personal `veto/skip-vs-play` Eval Tracks Leaked From Pre-Cutoff Training + Unfiltered Feedback/Skip Timestamps
- **Locations**: `src/eigenrhythm/model/eval.py:311-349` and `src/eigenrhythm/model/data.py:277-282, 345-360, 393-403`
- **Mechanism**:
  1. `eval.py:328-346` builds `veto/skip-vs-play` (documented as `"100% excluded from chrono training"` at `:733`) by skipping ONLY tracks with `0 < max(last_played, last_started) < cutoff` in Quod Libet. It NEVER checks `tr_counts[k] == 0` (pre-cutoff YTM/Last.fm plays) AND uses lifetime cumulative `q["play_count"]` whenever `last_ev >= cutoff`.
  2. `eval.py:316` defines `chrono/new` ("never-played-before local tracks") using ONLY `tr_counts[k] == 0` (`uni.plays`), ignoring `lab.ql_plays > 0` / `lab.ql_skips > 0` that `make_labels` (`include_quodlibet=True` default) already injected into pre-cutoff training labels!
  3. `model/data.py:277-282, 393-403`: `build_universe` aggregates `feedback` and `skip_events` across all time with zero `ts` column stored, so any `make_labels(..., cutoff=..., include_feedback=True)` leaks all post-cutoff feedback & Spotify skips across the chronological boundary.
- **Empirical Proof (CPU Check R3-6 on live read-only `data/library.db`, 3,643 tracks)**:
  - **`172 / 409 (42.1%)`** of `veto/skip-vs-play` evaluation tracks ALREADY had pre-cutoff YTM plays in the chrono training set!
  - (On the current DB snapshot, `chrono/new` QL leak count is `0` only because current QL timestamps are `>= cutoff` or `0`, but the code path leaks immediately for any user with pre-cutoff QL plays.)
- **Fix**: Filter `veto_keys` by `tr_counts[k] == 0` (and require `added >= cutoff` or strictly post-cutoff skips), filter `chrono/new` by `tr_counts[k] == 0 and ql_plays_map[k] == 0 and ql_skips_map[k] == 0`, and store `(ts, delta)` pairs in `Universe.feedback` so `make_labels` filters `ts < cutoff`.

### PERS-02 [CRITICAL] Multi-Artist Compilation Folders Poison `hard_negatives` (`45.1%` of Entire Personal Library!)
- **Locations**: `src/eigenrhythm/ingest/matching.py:305-319` and `src/eigenrhythm/model/data.py:406-425, 460-468`
- **Mechanism**: `hard_negatives` / `_hard_negs` groups tracks strictly by `folder` (and in `matching.py` by `("album", norm_artist, norm_album)` without excluding empty `norm_album == ""` or root folder `"."`). If ANY single track in a folder has `>= 5` plays (`sibling_min`), **every other track in that folder** with `<= 1` play is marked `hard_negative = 1` and paired in `hn_pairs` ("same mastering, same artist, same era, the user had them and still skipped them").
- **Empirical Proof (CPU Check R3-6 on live read-only `data/library.db`)**:
  - **`1,643 / 3,643` (`45.1%` of the user's entire local library!)** are labeled `hard_negative = 1`!
  - Root cause: massive multi-artist rhythm-game compilations sitting in single folders (`SOUND VOLTEX ...` with **273 tracks**, `beatmania IIDX 25` with **113 tracks**, `beatmania IIDX 26` with **101 tracks**, `WACCA COMPLETE ALBUM` with **96 tracks**, `The Obsidia Collection` with **55 tracks**). Playing 1 song 5 times in a 273-track various-artists compilation marks 272 unrelated tracks by other artists as explicit hard negatives!
- **Fix**: Require `same primary artist` (not just same `folder`), skip empty `norm_album == ""` / root folder `"."`, and cap eligible album group size (e.g., `2 <= len(tids) <= 30`) so various-artists compilations and flat download folders never manufacture false hard negatives.

### TEXT-01 [CRITICAL] `textnorm.py` `_FEAT` Regex `\bwith\b.*$` Empties & Truncates Real Track Titles + `split_artists` Fragments Band Names
- **Locations**: `src/eigenrhythm/textnorm.py:9, 29, 40, 54-57` (used by `ingest/matching.py`, `harvest/previews.py`, `model/data.py`, `bench/corpus.py`)
- **Mechanism**:
  1. `_FEAT = re.compile(r"\b(feat\.?|ft\.?|featuring|with)\b.*$", re.I)` is applied unconditionally inside BOTH `norm_artist` and `norm_title`! Any song title starting with `"With ..."` becomes `""` (empty string -> **unmatchable** by `Matcher.match` at `matching.py:109` and **silently dropped** during benchmark corpus ingestion!), and any title containing `" with "` loses everything after `"with"`, causing unrelated songs to collide (`"Dancing With Myself"` == `"Dancing With Tears In My Eyes"` == `"dancing"`).
  2. `split_artists` (`textnorm.py:56`) unconditionally splits on `,`, `&`, `/`, `and`, `x`, shattering real single-entity band names (`"Above & Beyond"` -> `["above", "beyond"]`, `"Chase & Status"` -> `["chase", "status"]`, `"Tyler, the Creator"` -> `["tyler", "creator"]`, `"AC/DC"` -> `["ac", "dc"]`, `"Simon and Garfunkel"` -> `["simon", "garfunkel"]`). Because `model/data.py:206` uses `split_artists(name)[0]` as `primary_artist` and `HeardIndex` indexes every fragment, unrelated artists collide and leak across artist holdout splits.
- **Empirical Proof (CPU Checks R3-5 & R3-6/A)**:
  - Personal `library.db`: **`10` tracks truncated**, **`4` real library tracks reduced to `""`** (`'With You Friends'`, `'With You, Friends (Long Drive)'`, `'with U'`, `'with U(FULL Ver)'`) so they can NEVER match listening history!
  - `bench_p6` (`N=10,247`): **`70` titles truncated** by `\bwith\b.*$`.
  - `ug1k` (`N=17,303`): **`103` titles truncated** by `\bwith\b.*$` (and all `"With ..."` titles were silently dropped at ingest because `norm_title == ""`).
- **Fix**: Remove bare `with` from `_FEAT` (only strip parenthetical `(with ...)` or `[with ...]`, which `_BRACKETS` already handles for titles), and in `split_artists` split only on explicit collaboration markers (`feat.`, `ft.`, `featuring`, `;`, ` vs. `) unless corroborated against known artist entities (or keep full normalized artist name alongside primary tokens).

### SERV-01 [CRITICAL] `find.py` Zero-Shot Stem Arithmetic Uses Raw Uncentered `omar_stems` (`median=0.9979`), Drowned `42.4x` by `norm_taste`
- **Locations**: `src/eigenrhythm/find.py:73-86, 237-241, 257-261, 280-294`
- **Mechanism**:
  1. `_stem_unit_vectors` computes raw unit-norm cosines directly on `v2["omar_stems"]` without mean-centering or PC1 loudness removal (`drop_pc1=True`).
  2. `find_tracks` (`:285-289`) blends raw stem cosine `st_s` directly with `taste_weight * norm_taste` (`0.35 * [-1, +1]`, span `0.70`), and similarly blends raw MuQ-MuLan text cosine `tx_s` (without hubness subtraction, unlike `recommend.py:90`) directly with `0.35 * norm_taste`.
- **Empirical Proof (CPU Check R3-9 on real `bench_p6/embeddings_v2/omar_stems.npy` drums)**:
  - Raw `_stem_unit_vectors` drums cosine across 500 tracks: **`min = 0.8699`, `median = 0.9979`, `max = 0.9999`, `p95 - p05 spread = 0.0165`**!
  - Blending `st_s` (`spread = 0.0165`) + `0.35 * norm_taste` (`spread = 0.7000`) makes `norm_taste` **`42.4x` stronger** than stem similarity, while the remaining `2%` stem signal is dominated by loudness PC1!
- **Fix**: Center + ZCA/PCA-whiten `omar_stems` per stem with `drop_pc1=True` before cosine scoring, subtract MuLan text hubness (matching `recommend.py:90`), and z-score `st_s`, `tx_s`, and `taste` over the candidate pool before weighted linear blending.

### SERV-02 [HIGH] `encoder_v1/compat.py` Overwrites `dynamics_16[..., 4:8]` (`stem_energy_ratio`) With `stem_active` Probability & Drops `clap2_emb`
- **Locations**: `src/eigenrhythm/encoder_v1/compat.py:181-183, 234-374`
- **Mechanism**: Both `to_signed_maxsim_inputs` (`:182-183`) and `EncoderV1Store.get_v2_arrays` (`:316-318`) overwrite `dynamics[..., 4:8]` (which represents `stem_energy_ratio` summing to `~1.0` in `audio/encoders_v2.py`) with `stem_active.mean(dim=2)` (independent `[0, 1]` presence probabilities summing to `~3.8`). This corrupts `SignedMaxSimMember`'s energy-proportional stem gating AND breaks `find_tracks --no-vocals` (`find.py:208, 211`, which checks `dynamics[:, :, 7] < 0.10` expecting vocal energy share, not vocal activity probability!). Additionally, `EncoderV1Store` stores only 6 of v1.2's 7 serving outputs, silently discarding `clap2_emb`.
- **Fix**: Keep `dynamics_16[..., 4:8]` untouched (already predicted directly by `encoder_v1`'s `dynamics_head`), use `stem_active` solely for the boolean/probabilistic `stem_active` mask, and add `clap2_q` / `clap2_scale` to `EncoderV1Store`.

### SERV-03 [HIGH] `model/bandit.py` Unbounded Additive Reward + Permanent Retrain Double-Counting + Schema Default Mismatch
- **Locations**: `src/eigenrhythm/model/bandit.py:32-37, 77-82`, `src/eigenrhythm/model/recommend.py:67-68`, `src/eigenrhythm/model/data.py:398-403`, `src/eigenrhythm/db.py:100`
- **Mechanism**:
  1. `posterior()` computes `post_mu = mu + alpha - beta`, adding raw cumulative reward sums directly onto a unit-variance z-score `mu` with zero averaging or conjugate prior shrinkage (10 plays adds `+3.5` sigma permanently).
  2. `make_labels` (`data.py:398-403`) folds `feedback` rows into `actr`/`intensity` on every `mdisc train`, yet `score_all` (`recommend.py:67-68`) never resets or decays `bandit_arms.alpha`/`beta` -> feedback is permanently **double-counted** (baked into `mu` AND re-added via `alpha - beta`).
  3. `db.py:100` defines `DEFAULT 1` for `alpha, beta` while `bandit.py:33` assumes `0, 0` (shrinking `post_sd` by `0.577x` on any row inserted via schema default).
- **Fix**: Use a proper Normal-Normal conjugate update (`post_mu = (tau0 * mu + sum_r) / (tau0 + n)`), decay/reset `bandit_arms` reward counters for feedback timestamps `<= model_trained_at` on retrain, and align `db.py:100` defaults to `0`.

---

## Section 13: Ranking, Tie-Breaking, Eval & Reranker Loss Bugs

### RANK-01 [HIGH] `bench_1k_p6.py` `max_per_artist` Short-Circuits & Disables `tiebreak_zeros=True` (Sparse API / R6 Index Bias)
- **Location**: `src/eigenrhythm/bench/bench_1k_p6.py:522-527, 582-587, 594-597` and `src/eigenrhythm/bench/fast_eval.py:100-141`
- **Mechanism**: All three ranking blocks (`cold`, `long_tail`, `r6`) use `if max_per_artist is not None and max_per_artist > 0: fast_rank_subset_artist_capped(...) elif tiebreak_zeros: rank_subset_tiebreak(...)`. Whenever `max_per_artist` is enabled (`cap=2` / `cap=1`) on sparse models (`ease_r` on R6, commercial APIs), `tiebreak_zeros=True` is silently ignored and `fast_rank_subset_artist_capped` breaks all `0.0` ties deterministically via `argpartition` + `mergesort`.
- **Empirical Proof (CPU Check R3-7)**: On flat-zero scores (`N=2000`, `cap=2`), `fast_rank_subset_artist_capped` deterministically returns the exact same indices (`[1976, 1977, 1978, ...]`) across every run/user.
- **Fix**: Add `tiebreak_zeros: bool = False, seed: int = 0` directly inside `fast_rank_subset_artist_capped` (randomly permuting zero-tied tail candidates before enforcing the artist cap) and pass `tiebreak_zeros` through in `bench_1k_p6.py`.

### RANK-02 [HIGH] Four Silent Eval Bugs in `model/eval.py` (`pr_auc` 200x Tie Inflation, `cf_proj_cosine_scores` Crash, `froz_u[:, :256]` Slice, Deterministic Ties)
- **Locations**: `src/eigenrhythm/model/eval.py:44-58, 147-157, 249-252, 495-496`
- **Mechanism**:
  1. `pr_auc` (`:147-157`) sorts ties by index (`np.argsort(-scores, kind="mergesort")`) without grouping equal scores, reproducing the exact `UG1K-02` flat-zero inflation bug (`1.0000` vs true `0.0050` on early positives -> **`200x` inflation**, verified in CPU Check R3-B!).
  2. `cf_proj_cosine_scores` (`:249-252`): `keys` filters `if p and k in cf_map` while `w = np.exp(lab.actr[played])` does NOT filter `k in cf_map` -> `ValueError` shape mismatch whenever any played track is absent from `cf_map`.
  3. Session encoder feature construction (`:495-496`): `froz_u[:, :256]` takes the first 256 raw unrotated dimensions of `[omar_1024, mulan_512]`, discarding 75% of OMAR-RQ and 100% of MuQ-MuLan!
  4. `ndcg_at_k` / `recall_at_k` / `veto_metrics` (`:44-58, 169`) use deterministic `np.argsort(-scores)` with no tie-breaking.
- **Fix**: Use tie-grouped PR-AUC (matching `sklearn.metrics.average_precision_score`), filter `w` with the exact same mask as `keys` in `cf_proj_cosine_scores`, project `froz_u` via PCA/whitening instead of `[:, :256]`, and apply seeded tie-breaking on tied scores.

### RANK-03 [HIGH] `model/session.py` Optimistic Tie-Breaking Awards `rank = 1` (`Hit@20 = 1.0`, `MRR = 1.0`) on Degenerate Zero Scores
- **Location**: `src/eigenrhythm/model/session.py:468-470, 503`
- **Mechanism**: `rank = int((arr > tgt_sc).sum()) + 1` counts only strictly greater scores. Whenever `exp_qs[bi]` has near-zero norm (`:468`, e.g., opposing plays/skips cancel) or a model emits constant scores, `arr == 0.0` everywhere -> `(arr > 0.0).sum() == 0` -> **`rank = 1`, `Hit@20 = 1.0`, `NDCG@20 = 1.0`, `MRR = 1.0`** (verified in CPU Check R3-8)!
- **Fix**: Compute average/expected tie rank `n_gt = int((arr > tgt_sc).sum()); n_eq = int((arr == tgt_sc).sum()); rank = n_gt + 0.5 * (n_eq + 1)` (or add deterministic seeded tie-break jitter).

### RANK-04 [HIGH] `SetRankV2` & `ListNetRerankerMLP` Zero-Positive List Dilution, 50:1-100:1 BCE Negative Dominance & Graded-vs-Binary Val Mismatch
- **Locations**: `src/eigenrhythm/model/setrank_v2.py:688-712, 809` and `src/eigenrhythm/model/reranker_v1.py:322-327`
- **Mechanism**:
  1. In `setrank_listwise_loss` (`:697-710`), lists with `y_m.sum() == 0` contribute `0.0` to `loss_listnet` (diluting `.mean()` across batch `B`), while `loss_bce` still pushes all `K=500` logits to `-inf` on those zero-positive lists!
  2. Both `setrank_v2.py:703-710` and `reranker_v1.py:325-327` compute unweighted-negative BCE over `K=500` lists with `~1%` positives (`pos_w = where(y>0, y, 1.0)` -> `50:1` to `100:1` negative dominance in BCE), driving the linear bias to `~ -4.5`.
  3. `setrank_v2.py:809` (`_eval_val_ndcg20`) computes **binary** `1.0 if yv[p] > 0 else 0.0` for early stopping even when trained on graded `{0, 1, 3}` sticky targets.
- **Fix**: Mask `has_pos = y_m.sum(dim=1) > 0` before averaging `loss_listnet` and `loss_bce`, scale `pos_weight` inversely with positive density (or use focal/balanced BCE), and evaluate graded gains (`yv[p]`) in `_eval_val_ndcg20` when sticky gains are active.

---

## Section 14: Test Suite Blind Spots & Verified-Clean Numerical Checks

### TEST-01 [HIGH] Tautological ML Tests That Allowed 25+ CRITICAL Bugs Past CI
1. **`tests/test_ml_guardrails.py:107`**: The guardrail test itself indexes `dyn_mm[sel].mean(axis=1)[:, 0]` (`drums_db`) instead of `[:, 8]` (`mix_db`), propagating the column-0 myth into `fast_eval.py`, `phase6f.py`, and `phase7_eval.py`.
2. **`tests/test_encoder_v1.py:262-304`**: Tests `Stage2SigLIPTasteLoss` with `weights=[1.0, 0.8, 0.5, 0.3]` using ONLY `losses[-1] < losses[0]` (which passed even when `w < 0.5` actively pushed positive pairs apart!). Never tests `has_stems=False` (`log_vars` runaway), never tests `mid_mel`/`cqt_log` invariance between `stereo_wide` and `0.5*(L+R)` mono fold-down, and never tests `ShardedTarDistillDataset` under `num_workers=2`.
3. **`tests/test_bench_1k_p6.py:108-191`**: Never tests `evaluate_model_1k` with `max_per_artist=2` + `tiebreak_zeros=True` on flat-zero scores (hiding `RANK-01`).
4. **`tests/test_phase6e_unified.py:165-244`**: Tests `build_external_ease_cf_pairs_and_svd` only on `N=60` (`600` pairs << `max_pairs=3_000_000`), completely missing the `RET-01` `22.17x` late-index starvation bug.
5. **Live `#530` `tests/test_phase7_eval.py:194-265`**: Dry-runs only low-level helpers (`evaluate_model_1k`, `fast_rank_subset_artist_capped`) and never invokes `evaluate_encoder_v1_on_bench_p6`, allowing `P7-13` (`out_dim=256, epochs=25` `TypeError` + reversed tuple unpack) to pass CI.

### NUM-01 [LOW / MEDIUM] Verified-Clean Deep Numerical Checks (Zero False Positives)
- **Barron / `bf16` Softmax & BCE Saturation Check (CPU Check R3-4 & R3-C)**: Tested `F.log_softmax` (`K=500`, `span=[-20, +20]`) and `F.binary_cross_entropy_with_logits` (`B=256`, `scale=20`, `bias=-8`) in `bfloat16` vs `float32`. PyTorch accumulates reductions internally in `fp32`: `ListNet grad_cos = 0.999992`, `SigLIP neg_grad_zero_frac = 0.000`, `Softmax bf16_exact_zero_frac = 0.000`. The REAL `bf16` precision hazard in this codebase is `P7-15` (autocast downcasting `@` matmuls inside loss functions), NOT `log_softmax` underflow.
- **OMAR-RQ `fp16` Dynamic Range Check (CPU Check R3-10)**: On real `bench_p6/embeddings_v2/omar.npy` (`4,000` tracks), `max_abs = 2.71`, `mean_norm = 12.04`, `p99_norm = 28.52`, `n_nonfinite = 0` (no fp16 overflow occurred in stored embeddings). Still, `audio/encoders_v2.py:244` defaults `OmarTemporalEncoder(amp="fp16")` while `MulanEncoder` (`:288`) uses `amp="bf16"`; switching `OmarTemporalEncoder` to `amp="bf16"` on Ampere+ GPUs eliminates any future fp16 DeepNorm drift risk (`LOW`).
- **Simultaneous Timestamps in `bench/eval_suite.py:88-117` (`make_temporal_split`)**: Verified clean; `make_temporal_split` explicitly partitions on strict `< cutoff_ts` vs `>= cutoff_ts` with `uniq_ts` check (`0` timestamp overlap possible). Note `eval_suite.py:336-337` (`rank_subset`) uses unstable `argpartition`/`argsort` without zero-tie randomization (`MEDIUM` if invoked on sparse baselines).

---

# Round 4 Deep Addendum: Live `#530` / `#537` / `#555` Post-Fix Verification, Personal Ear-Test, Ingestion & End-to-End CLI Serving

Round 4 performed a live read-only verification of all three active worktrees AFTER Rounds 1-3 bug intercepts (`#530` `feat/p7-distill-v12`, `#537` `feat/bench-underground-1k`, and `#555` `perf/iteration-speed-audit` across 16 modified ML files), plus an exhaustive sweep of every remaining untouched file (`audio/chunks.py`, `ingest/lists.py`, `ingest/takeout.py`, `ingest/lastfm.py`, `ingest/listenbrainz.py`, `bench/personal_p6f.py`, `bench/api_cache.py`, `server/opensubsonic.py`, `cli.py`, `model/train.py`, `model/whitening.py`) and end-to-end brand-new track serving.

**Round 4 New Findings Totals:** **4 CRITICAL**, **6 HIGH**, **2 MEDIUM** (bringing cumulative Rounds 1+2+3+4 totals to **29 CRITICAL**, **33 HIGH**, **14 MEDIUM**).

---

## Section 15: Live `#530` Post-Fix Verification (3 Fresh Colab Crashes + OOM)

> **Verified fixed in live `#530`**: `P7-13` (`phase7_eval.py:689` now unpacks `_, cf_f_emb` with `proj_dim=256, steps=600`), `P7-14` (`distill.py:571-573` mean-normalizes `pw`, `train_colab.py` wires `idx_a`/`idx_b`/`neg_w_mat`/`svd_a`/`svd_b`), `P7-15` (`distill.py:548` wraps `siglip_loss` in `autocast(enabled=False)` and `train_colab.py` calls `criterion` outside autocast), and `SERV-02` (`compat.py` preserves `dynamics[..., 4:8]` and adds `clap2_q`). However, the fresh Stage-2 rewrite introduced **3 guaranteed crashes** and **1 OOM bomb**:

### P7-16 [CRITICAL] Live `#530` Generated Colab Worker Crashes on Startup (`NameError: np`, `ModuleNotFoundError`, `default_collate KeyError`) + Dense `N x N` OOM
- **Locations**: Live `#530` `src/eigenrhythm/encoder_v1/train_colab.py:158-183, 287, 293, 504-506`, `src/eigenrhythm/encoder_v1/__init__.py:13, 85`, `src/eigenrhythm/encoder_v1/datasets.py:673-675`
- **Mechanism**:
  1. **Missing `import numpy as np` (`train_colab.py:158-167, 287`)**: The generated Stage-2 worker script imports only `glob, json, os, sys, time, Path, torch, DataLoader`, yet line `287` executes `svd_by_key = {k: np.asarray(v, dtype=np.float32) ...}` -> immediate **`NameError: name 'np' is not defined`** whenever `svd_by_key` is non-empty!
  2. **Guaranteed `ModuleNotFoundError` on Colab for BOTH Stage 1 & Stage 2 (`train_colab.py:504-506` + `encoder_v1/__init__.py:13, 85`)**: `run_colab_encoder_train` uploads ONLY `encoder_v1/*.py` into `{REMOTE}/src/eigenrhythm/encoder_v1/`. On Colab, the very first `from eigenrhythm.encoder_v1.augs import ...` executes `encoder_v1/__init__.py`, which eagerly imports `compat.py` (top-level `from eigenrhythm.model.signed_maxsim import SignedMaxSimMember`) and `train_colab.py` (top-level `from eigenrhythm.audio.colab_bulk import ...` and `from eigenrhythm.config import Config`). None of `eigenrhythm.model`, `eigenrhythm.audio`, or `eigenrhythm.config` are uploaded -> instant `ModuleNotFoundError` on startup!
  3. **Partial `svd_by_key` `DataLoader` `KeyError` (`datasets.py:673-675`)**: `Stage2CFPairAudioDataset.__getitem__` conditionally sets `out["svd_a"]` / `out["svd_b"]` only when both keys exist in `svd_by_key`. Whenever a batch mixes covered and uncovered tracks, PyTorch's `default_collate` immediately crashes with **`KeyError('svd_a')`**!
  4. **Dense `N x N` `neg_lut` OOM (`train_colab.py:293`)**: `neg_lut = torch.zeros((n_keys, n_keys), dtype=torch.float32)` allocates `4 * n_keys^2` bytes (`10.81 GB` RAM at `N=53,880`; `37.25 GB` at `N=100,000`) for a sparse negative edge list (`~100k` edges).
- **Empirical Proof (CPU Checks R4-1 & R4-2)**: Verified `generated script imports numpy: False`, `uses np.asarray: True`, `encoder_v1/__init__.py` eager import chain to un-uploaded modules, `default_collate([sample_with, sample_without]) -> KeyError('svd_a')`, and `10.81 GB / 37.25 GB` dense RAM footprint.
- **Fix**: Add `import numpy as np` to the generated script; lazy-import `compat`/`train_colab` in `encoder_v1/__init__.py` (or upload needed modules / remove `train_colab` import from remote worker); always return `svd_a`/`svd_b` + boolean `svd_mask_a`/`svd_mask_b` (zeros when absent) and mask `l_svd` in `distill.py:731-733` by `svd_mask`; replace dense `neg_lut` with a sparse `dict[tuple[int, int], float]` lookup (`< 5 MB`).

### P7-17 [HIGH] Live `#530` `Stage2SigLIPTasteLoss` `l_svd` Unmasked Zero-Norm Targets Dilute PureSVD Supervision
- **Location**: Live `#530` `src/eigenrhythm/encoder_v1/distill.py:731-735`
- **Mechanism**: `tgt_svd = F.normalize(torch.cat([svd_target_a, svd_target_b], dim=0).float(), dim=-1); l_svd = (1.0 - (pred_svd * tgt_svd).sum(dim=-1)).mean()`. Any track with `svd_mask == False` (`svd_target == 0.0`) produces `1.0 - 0.0 = 1.0` constant loss with zero gradient, diluting the mean gradient over real SVD-covered tracks.
- **Fix**: Mask by `valid = tgt_raw.norm(dim=-1) > 1e-6` and average `(1.0 - cos)[valid].mean()` (with `pred_svd.float()`).

---

## Section 16: Live `#537` (`underground_1k`) & Live `#555` (`perf-profiler`) Audits

### UG1K-08 [CRITICAL / HIGH] Live `#537` Still Has Unfixed `RET-01` Hub Starvation + Stale Unhashed `ug1k_cf_embeddings.npz` + Sparse `ease_r` Deterministic Ties
- **Locations**: Live `#537` `src/eigenrhythm/bench/external_lb_cf.py:954-957` and `src/eigenrhythm/bench/underground_1k/evaluate.py:643-646, 925, 969, 986-997`
- **Mechanism**:
  1. `#537` branched from `371bd7f` and never pulled the `RET-01` fix into `external_lb_cf.py:954-957` (`if i < int(j): pair_rows.append(...)`). On a realistic hub-and-spoke catalog where popular hubs sit at lower indices and niche underground tracks at higher indices, `if i < j` starves late-index niche tracks completely.
  2. `evaluate.py:986-997` reloads `data/bench_underground_1k/ug1k_cf_embeddings.npz` (timestamp `Dec 13 12:08`, built with the buggy `RET-01` pairs!) with **zero cache-key, git/code hash, or mtime check**.
  3. `evaluate.py:969, 925` evaluates `ease_r_ext_lb` (which has large zero-score tails on underground tracks) and `popularity_ext_lb` with `is_sparse_api=False`, so `cold_unseen_artist` (`:643-646`), `chrono_new` (`:606`), `long_tail` (`:622, 678`), and `pop_tier` (`:707`) fall into `fast_rank_subset` (deterministic index-order tie-breaking instead of `rank_subset_tiebreak`).
- **Empirical Proof (CPU Check R4-8 & Hub Check)**: On a 2,000-track hub-skewed graph (`top_k=35`), `#537`'s `if i < j` leaves the last decile with **`mean_deg = 0.00` (`100%` zero-degree tracks!)** vs **`mean_deg = 35.00` (`0%` zero-degree)** for symmetric union.
- **Fix**: Port `#530`'s symmetric-union `RET-01` fix into `#537` `external_lb_cf.py`, invalidate/delete `ug1k_cf_embeddings.npz` (and add a config/source-mtime cache key), and pass `tiebreak_zeros=True` / `is_sparse_api=True` for `ease_r_ext_lb` and `popularity_ext_lb`.

### PERF-01 [MEDIUM] Live `#555` (`perf/iteration-speed-audit`) Verification: Core Math Exact, Two Subtle Bounds/Cache Edge Cases
- **Verified numerically exact (CPU Checks R4-3 & Woodbury Check)**:
  - `eval_suite.py` `roc_auc_from_sorted_desc` vs reference Mann-Whitney U: **`abs_err = 0.00e+00`** across continuous, heavy-ties, and all-zeros.
  - `unified_v3.py` Woodbury simultaneous-diagonalization EB-Ridge (`solve_eb_ridge_weights_fast`) vs direct `np.linalg.solve`: **`max_abs_diff = 4.47e-08`**.
  - `unified_v3.py` CSLS per-catalog constant shift pull-out and `heads_v2.py` self-diagonal mask: exact.
- **Subtle Edge Case 1 (`#555` `bench_1k_p6.py:532` & `fast_eval.py:401`)**: `seen_art_mask[seen_arr] = True; ~seen_art_mask[arts]` lacks the `0 <= a_id < n_art_max` guard that `#555` added in `phase6g.py:350`. Verified in CPU Check R4-4: any negative `-1` unknown artist ID aliases `seen_art_mask[-1]` (the last artist `n_art_max - 1`) and gets wrongly excluded; any `seen_arr` ID `>= n_art_max` throws `IndexError`.
- **Subtle Edge Case 2 (`#555` `bench/phase6g.py:310-314` + `bench/external_lb_cf.py:997`)**: `phase6g.py` reuses `precomputed_W` across views with default `lam=10.0` (consistent today, but silently breaks if per-view `ridge_lam` ever differs across `cf_s` vs `cf_m`); `_load_filtered_taste_csr` (`@lru_cache(maxsize=4)`) retains up to 4 large CSR matrices in RSS across 5-fold runs unless cleared between folds.

---

## Section 17: Personal Ear-Test (`personal_p6f.py`) & End-to-End CLI Serving Bugs

### PERS-03 [CRITICAL] `bench/personal_p6f.py` Disables Whitening via `352x-440x` Oversized `lam`, Skips Rerankers on Sticky Eval, and Leaks 42.1% Veto Tracks
- **Location**: `src/eigenrhythm/bench/personal_p6f.py:222-223, 399, 412, 475-476, 514-537, 620, 673-745`
- **Mechanism**:
  1. **`352.7x` / `440.8x` over-regularized whitening (`:222-223, 475-476`)**: `SharedFeatureBundle.fit` passes absolute `lam=0.002` and `lam=0.025` on unit-norm `mulan` (and `lam=0.005` / `0.04` on unit-norm `b_cf_raw`) instead of scaling by `mean_eig` (`eps_ratio * mean_eig`). On `bench_p6` `mulan.npy`, `mean_eig = 0.001134`, so true `eps_ratio=0.005` is `lam = 5.67e-6` and `eps_ratio=0.05` is `lam = 5.67e-5`. Using `lam=0.002` / `0.025` is `352.7x` / `440.8x` too large, suppressing whitening across 95% of dimensions!
  2. **Rerankers never run on `chrono/sticky` or `artist/sticky` (`:706, 721, 742, 745`)**: `_score_personal_user` reranks ONLY `chrono_all_idx` / `a_pool_idx` (local `source=0` tracks), then evaluates `chrono/sticky` and `artist/sticky` on completely disjoint preview indices (`source=1`) whose scores were never touched by the reranker!
  3. **Train/inference mismatch + un-shrunk 1-track artist coherence (`:514-537, 620, 633-638`)**: `mlp_art` is trained on 3-view 1-track `ext_base` (no artist coherence), then fed 7-view `sc_coh_v` with un-shrunk `ART_BETA * zscore_rows(sc_art)` (duplicating 1-track artists with `beta_eff=0.45` instead of `0.0`).
  4. **Copies `PERS-01` 42.1% `veto/skip-vs-play` leak (`:677-695`)**, audits loudness health on wrong column `p_db = p_dyn[:, 0]` (`drums_db` instead of `mix_db`, `:412`), and crashes with `KeyError` at `:399` (`store.v2_rows(p_keys)`) on any newly embedded track absent from `embeddings_v2/`.
- **Empirical Proof (CPU Check R4-6 on real `bench_p6/embeddings_v2/mulan.npy`)**:
  - `raw_mulan`: `pc1=0.1273`, `top10_var=0.6919`
  - `personal_p6f` `lam=0.002` (`352.7x` high): `pc1=0.0367`, `top10_var=0.3269`
  - `personal_p6f` `lam=0.025` (`440.8x` high): `pc1=0.0758`, `top10_var=0.5379` (barely whitened!)
  - True `eps_ratio=0.005` (`lam=5.67e-6`): `pc1=0.0079`, **`top10_var=0.0870`** (`4x` to `6x` better isotropy!).
- **Fix**: Scale `lam = eps_ratio * mean_eig` in `SharedFeatureBundle.fit` and `w_cf_s`/`w_cf_m`, use `combine_track_and_artist_coherence` with `tau=2.0`, train `mlp_art` on matching Stage-1 features, run `_score_personal_user` on `chrono_sticky_idx` / `a_st_idx`, fix `p_db = p_dyn[:, 8]`, and guard `v2_rows` for tracks missing from `embeddings_v2`.

### SERV-04 [CRITICAL] Brand-New Tracks Added via `mdisc daily` Receive All-Zero Stems & `+5.77 Sigma` OOD Zero-Dynamics
- **Locations**: `src/eigenrhythm/cli.py:136-158`, `src/eigenrhythm/audio/embed.py:36-55`, `src/eigenrhythm/model/data.py:124-149`, `src/eigenrhythm/model/recommend.py:21-65`, `src/eigenrhythm/model/whitening.py:23-99`
- **Mechanism**:
  1. `mdisc daily` runs `embed_local`, which calls v1 `audio/encoders.py:embed_manifest` and writes ONLY `data/embeddings/local_*.npz` (`omar + mulan`), never updating `data/embeddings_v2/`.
  2. When `train_production` (`variant="full"`, `use_stems=True, use_temporal=True`) and `score_all` score those new tracks while `store.has_v2 == True`, `store.get_v2_arrays` fills missing v2 tracks with `omar_stems = 0`, `stem_active = False`, and **`dynamics = 0.0` (all 16 dims zero!)**.
  3. Meanwhile, `PCAWhitener` (`model/whitening.py`) has zero `save`/`load` serialization, so the Phase 6f/6g pipeline cannot serialize its whiteners/projectors to score brand-new unseen tracks incrementally without a full refit.
- **Empirical Proof (CPU Check R4-9 on real `data/embeddings_v2/dynamics.npy`)**: Substituting `0.0` for missing `dynamics` lands **`+5.77 sigma`** out of distribution (`mix_db` `+2.34 sigma`, `other_db` `+3.11 sigma`, `vocals_db` `+1.84 sigma`, `bass_db` `+1.64 sigma`, `drums_db` `+1.48 sigma`)!
- **Fix**: Compute v2 `dynamics` (cheap CPU DSP) and `omar_temporal` (already free from `OmarEncoder.extract_with_temporal`) in `embed_local` (or impute missing `dynamics` with the training catalog mean rather than `0.0`, and transition `embed_local` to `encoder_v1` INT8 ONNX once shipped); add `PCAWhitener.to_dict()` / `from_dict()` `.npz` serialization.

### SERV-05 [HIGH] OpenSubsonic `submission=false` ("Now Playing" at `t=0s`) Rewards Every Skipped Track With Positive `+0.35` Feedback
- **Location**: `src/eigenrhythm/server/opensubsonic.py:186-199`
- **Mechanism**: In the Subsonic/OpenSubsonic API spec, `/rest/scrobble?id=...&submission=false` is a **"Now Playing" start-of-playback ping at `t = 0s`**, sent by Feishin, Symfonium, Supersonic, and Finamp the instant playback begins. Line `193` maps `submission=false` to `action = "played"` -> `bandit.record_feedback(..., "played")`, permanently writing `+0.35` positive reward into `feedback` and `bandit_arms.alpha` even when the user skips the song 2 seconds later!
- **Fix**: Treat `submission=false` as a no-op (or record only a `now_playing` timestamp without positive reward); record positive `"completed"` feedback only on `submission=true`.

---

## Section 18: Ingestion & File-Overwrite Corruption Bugs

### ING-01 [CRITICAL] `ingest/lists.py` Overwrites Previous CSV Lists' Chunk Audio on Disk + Re-Harvesting Destroys `bucket='history'`
- **Locations**: `src/eigenrhythm/ingest/lists.py:101, 114-129` and `src/eigenrhythm/harvest/previews.py:360-362`
- **Mechanism**:
  1. `ingest/lists.py:101` writes resolved chunks to `chunks_dir / f"list_{idx:05d}"` (`idx` resets to `0` on every CSV import!). Importing a second CSV list overwrites `list_00000_{0,1,2}.opus` on disk with completely different songs while previously imported candidate IDs in SQLite still point to those overwritten paths.
  2. Both `ingest/lists.py:116` and `harvest/previews.py:362` execute `ON CONFLICT(source, source_id) DO UPDATE SET ... bucket=excluded.bucket, query=excluded.query`. If a track already exists with `bucket='history'` (linked to `history_plays` for training!), re-harvesting overwrites `bucket='history'` to `'outside'`/`'deep_cut'`, removing it from `Universe` (`WHERE bucket='history'`) and leaking an already-heard track into discovery buckets!
- **Fix**: Key chunk filenames by deterministic hash of `(source, source_id)` (or DB `c{cid:06d}` after insert), and guard SQL upsert with `bucket = CASE WHEN candidates.bucket = 'history' THEN 'history' ELSE excluded.bucket END`.

### ING-02 [HIGH] `ingest/takeout.py` Silently Ignores Numeric/Non-EU Timezones (`UTC+2`, `GMT+02:00`, `IST`) + `ingest/listenbrainz.py` Pollutes `recording_mbid` With MessyBrainz `recording_msid`
- **Locations**: `src/eigenrhythm/ingest/takeout.py:26-38` and `src/eigenrhythm/ingest/listenbrainz.py:31, 113-124`
- **Mechanism**:
  1. `takeout.py:28, 37`: `_DATE` matches only `[A-Z]{2,5}` and `_TZ.get(m.group(2), 0)` silently defaults unknown abbreviations (`IST`, `AEST`, `KST`, `SGT`, `BRT`) and ignores numeric offsets (`UTC+2`, `GMT+02:00`), parsing all of them as `UTC+0`.
  2. `listenbrainz.py:31` falls back to MessyBrainz `rec.get("recording_msid")` when `recording_mbid` is absent. Because `msid` matches UUID regex `_UUID_RE`, `harvest_listenbrainz_cf` queries ListenBrainz Labs with non-MBID UUIDs and caches empty results. Also `listenbrainz.py:113-124` stops paginating on `ts <= newest_existing`, permanently preventing historical backfill after any partial `pages=1` sync.
- **Empirical Proof (CPU Check R4-7)**: `parse_date` returns the exact same Unix timestamp `1765570500` for `"Dec 12, 2025, 8:15:00 PM UTC+2"`, `"GMT+02:00"`, `"IST"`, and `"UTC"` (2h to 5.5h timestamp corruption, breaking `dedup_s=120` cross-source dedup and session boundaries).
- **Fix**: Parse explicit `[+-]HH(:?MM)?` offsets and `zoneinfo` / complete IANA timezone map in `takeout.py`; store ONLY genuine `recording_mbid` (never `recording_msid`) in `listenbrainz.py`; use `min_ts`/`max_ts` cursors properly so backfill can fetch older listens.

### ING-03 [MEDIUM] Verified-Clean `audio/chunks.py` Opus Rate + Short-Track Zero-Padding Note
- **Verified clean (CPU Check R4-5)**: `sf.read` on real `.opus` chunks in `data/chunks/` and `data/bench_p6/chunks/` returns exact `sr = 24000, samples = 360000, dur = 15.000s` (no 48 kHz header mismatch in libsndfile).
- **Subtle edge case (`audio/chunks.py:105-118`)**: Tracks/previews shorter than `15.0s` get zero-padded (`np.pad(..., constant)`) with digital silence on all 3 identical `start=0.0` chunks rather than reflect-padded.


