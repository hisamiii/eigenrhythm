# Phase 6d Full ML Signal-Math Audit (`docs/SIGNAL_AUDIT_P6D.md`)

**Date:** 2026-12-12  
**Scope:** Line-by-line signal-math audit of all remaining ML, audio, ranking, distillation, and underground harvest modules prior to Phase 7 (`eigenrhythm-encoder-v1` GPU training) and `bench_underground_1k` scaling:

- `src/eigenrhythm/model/{train.py,recommend.py,bandit.py,perceiver.py,session.py,data.py,signed_maxsim.py,heads_v2.py}`
- `src/eigenrhythm/encoder_v1/{frontend.py,model.py,distill.py,augs.py,datasets.py,compat.py,train_colab.py}`
- `src/eigenrhythm/harvest/underground.py`

All fixes below are verified by automated ML guardrails in `src/eigenrhythm/model/diagnostics.py` and `tests/test_ml_guardrails.py`.

---

## Executive Summary

Following Phase 6c's discovery of 6 silent ML bugs in `baselines.py`, `signed_maxsim.py`, `dynamicity.py`, `taste_projector.py`, and `encoders_v2.py`, this pre-Phase 7 audit uncovered **14 additional genuine signal-math, teacher-weighting, loudness-invariance, masking, and parsing bugs** across the rest of the codebase.

Most critical for Phase 7 GPU efficiency:
1. **`encoder_v1/distill.py` Stage 1 Teacher Hijacking:** `AMRadioMultiTeacherLoss` gave equal initial weight to `mix_omar`, `stem_omar`, `mulan`, `stem_gate`, `dynamics`, and `compact_rel`, while `compact_rel` matched **raw unwhitened `OMAR-RQ` alone** (84.5% loudness PC1, `r=0.968`) and wide `log_var_bounds=(-2.0, 2.5)` allowed an easy loudness-cone teacher to gain up to **90x** uncertainty precision weight over isotropic `MuQ-MuLan`.
2. **`encoder_v1/frontend.py` + `model.py` Loudness Leakage:** Raw un-normalized audio entered the 240-ch Mel/CQT/energy frontend, leaking mastering volume (`±6 dB` jitter or `-24..-4 dBFS` real tracks) into all semantic/stem heads and `stem_gate_head`.
3. **Two High-Severity Noise-SNR Bugs (`session.py:340` & `heads_v2.py:153-159, 183`):** Fixed raw Gaussian noise (`0.03` / `0.035`) was added directly onto L2-normalized embeddings whose per-coordinate std is `1/sqrt(D)` (`0.051` at `D=384`, `0.044` at `D=512`), injecting **48% to 96% noise-to-signal ratio** on every training step.
4. **Silent-Stem Veto `.max()` Zero-Floor Bug (`perceiver.py:412` & `signed_maxsim.py:270`):** Multiplying `neg_sim` by `v_gate = 0` produced `0.0`, which won `.max(dim=1)` whenever all active tokens had negative cosine similarity with a negative prototype, breaking silent-stem invariance.

---

## Detailed Findings & Before/After Fixes

### 1. Noise-SNR Bug in `CausalSessionTransformer` Training (`src/eigenrhythm/model/session.py:340`)
- **Severity:** High
- **Before:** `V` is L2-normalized (`||v||_2 = 1`, per-coordinate std `1/sqrt(D)`). Training added raw `b_v = b_v + 0.03 * torch.randn_like(b_v)`. At `D=256`, `std=0.0625` -> SNR ratio `0.48`; at `D=512`, `std=0.0442` -> SNR ratio `0.68`; at `D=1024`, `std=0.0312` -> SNR ratio `0.96` (nearly 1:1 noise!).
- **After:** Scales jitter strictly to unit-norm coordinate std (`eff_noise_std = 0.12 / math.sqrt(item_dim)`) and L2-renormalizes `b_v = F.normalize(b_v + eff_noise_std * torch.randn_like(b_v), dim=-1)`. Noise-to-signal ratio is strictly `0.12 <= 0.25` for all dimensions `D`.

### 2. Noise-SNR Bug in `WhitenedCFProjector` (`src/eigenrhythm/model/heads_v2.py:153-159, 183`)
- **Severity:** High
- **Before:** Inputs `mu_sharp`, `mu_smooth`, `omar_w`, `stems_w` are L2-normalized in `D=384` (per-coordinate std `1/sqrt(384) = 0.0510`). Default `noise_std=0.035` added raw `0.035 * randn_like(x)` -> noise/signal std ratio = **`0.686` (68.6%)**, adding a `0.686`-norm random vector to every unit vector!
- **After:** Scales jitter relative to each input tensor's per-coordinate std (`(noise_std * t.detach().std().clamp(min=1e-4)) * randn_like(t)`) and L2-renormalizes, with calibrated relative default `noise_std=0.12` (SNR strictly `<= 0.12` for all `D`).

### 3. `apply_preview_domain_aug` Unsynced `raw_dynamics` & Unscaled Noise (`src/eigenrhythm/model/train.py:194-251, 812-830`)
- **Severity:** Medium-High
- **Before:**
  1. When `apply_preview_domain_aug` replaced all `S` sections of `o, m, st, act, dn` with random section `sec_idx`, `raw_dn` was NOT replicated. `stem_energy_gate(act, raw_dn)` therefore paired `act` from section `sec_idx` with `raw_dn` energy shares from the un-augmented sections!
  2. Both `apply_preview_domain_aug` (`jitter_std=0.08`) and `train_member` (`variant.noise_std=0.07`) added raw noise without scaling by per-tensor std, and added noise into silent stem slots (`act == False`).
- **After:**
  1. `apply_preview_domain_aug` accepts and replicates `raw_dynamics` with the exact same `sec_idx` so `act` and `raw_dn` stay 100% synchronized.
  2. Both `apply_preview_domain_aug` and `train_member` scale Gaussian noise by `x.detach().std().clamp(min=1e-4)` (identical on unit-std tensors, safe on raw low-variance embeddings) and mask stem noise strictly by `act`.

### 4. Unwhitened / Loudness-Poisoned Frozen Anchor (`src/eigenrhythm/model/train.py:302-402`, `src/eigenrhythm/model/perceiver.py:494-554`)
- **Severity:** High
- **Before:** `fit_frozen_anchor` and `TasteEnsemble.frozen_anchor_stats` concatenated per-dim z-scored `OMAR` (which still retains its 84.5% loudness PC1 across collinear channels) 50/50 with uncentered `MuQ-MuLan` (`F.normalize(mulan)` still sitting in its `0.42`-cosine anisotropic cone).
- **After:** Adaptively detects and corrects both pathologies strictly on training items:
  - When `OMAR` exhibits a dominant PC1 (`explained variance > 0.30`), extracts `anc_om_pc1` via rank-1 SVD and shrinks PC1 by 85% before L2-normalization.
  - When `MuQ-MuLan` exhibits cone anisotropy (`||mean(unit_mulan)||^2 > 0.15`), centers `mulan` by training mean `anc_mu_mu` before L2-normalization.
  - Down-weights `OMAR` to `0.25` relative to `MuQ-MuLan` (`1.0`) when `use_mulan=True` on real audio (`D >= 128` or detected pathology), storing `anc_om_pc1`, `anc_om_weight`, and `anc_mu_mu` as `TasteEnsemble` buffers (backward-compatible with legacy checkpoints via `load_ensemble`).

### 5. `StereoMultiResFrontend` & `EigenRhythmEncoderV1` Loudness-Invariance vs Raw Dynamics Separation (`src/eigenrhythm/encoder_v1/frontend.py:283-325`, `model.py:467-474`)
- **Severity:** Critical (Pre-Phase 7 Gate)
- **Before:** Raw waveform amplitude flowed directly into Mid/Side Mel (144 ch), CQT (84 ch), and energy features (12 ch). Because `LayerNorm(240)` normalizes across mixed log-power and gain-invariant channels (`crest`, `flux`, `stereo_width`, `lr_balance`), global gain shifts (`±6 dB` loudness aug or real mastering differences) leaked directly into the Conformer backbone, `stream_compact`, `mulan_emb`, `cf_emb`, and `stem_active`.
- **After:**
  - `StereoMultiResFrontend` RMS-normalizes input audio to `-20 dBFS` (`target_rms = 0.1`, safe silence guard `clip_rms > 1e-5`, gain clamped to `[0.01, 100.0]`) before STFT / Mel / CQT / relative energy computation, making the 240-ch backbone input, `stream_compact`, `mulan_emb`, and `cf_emb` mathematically loudness-invariant.
  - True un-normalized frame `raw_log_rms` is preserved in `aux_stats[..., 0]` so `dynamics_head` still has full raw mastering loudness (`mix_db`).
  - `stem_gate_head` receives clip-mean-subtracted relative segment loudness (`aux_seg_rel`) so `stem_active` is ALSO strictly loudness-invariant.
  - 100% pure PyTorch ops (ONNX opset 18 FP32/FP16/INT8 parity preserved >0.999 / >0.99).

### 6. Stage 1 Multi-Teacher Distillation Hijacking & Loudness-Poisoned Relational Target (`src/eigenrhythm/encoder_v1/distill.py:38-195`)
- **Severity:** Critical (Pre-Phase 7 Gate)
- **Before:**
  1. `compact_rel` forced the 256-d serving bottleneck `stream_compact[:, 0]` to match pairwise cosine affinities of **raw unwhitened `OMAR-RQ` alone** (ignoring `MuQ-MuLan` completely!).
  2. All 6 teachers had equal prior weight (`1.0`) with wide `log_var_bounds=(-2.0, 2.5)`. Because raw `OMAR-RQ` sits in an easy loudness cone, homoscedastic uncertainty weighting could drive `exp(-lv_omar) = 7.39` while driving isotropic `MuQ-MuLan` down to `0.082` (**~90x OMAR over-weighting**).
  3. `cosine_smooth_l1_loss` computed unscaled `smooth_l1_loss(p_n, t_n, beta=0.1)` over `D=512..1024` unit-norm coordinates where `|p_i - t_i| ~ 1/sqrt(D)`, causing the L1 term to vanish as `O(1/D)` (~200x smaller than cosine loss).
- **After:**
  1. Added calibrated prior `DEFAULT_TEACHER_WEIGHTS = {"mulan": 2.5, "compact_rel": 1.5, "stem_gate": 1.0, "dynamics": 0.6, "mix_omar": 0.5, "stem_omar": 0.5}` and tightened `log_var_bounds=(-0.7, 1.5)`.
  2. `compact_rel` now matches a **MuQ-MuLan-primary (`0.80`) + OMAR (`0.20`)** batch-centered fusion (and automatically prefers pre-whitened `mulan_whitened` / `omar_mix_whitened` target keys when provided).
  3. `cosine_smooth_l1_loss` scales unit-norm vectors by `sqrt(D)` before `smooth_l1_loss(..., beta=0.5)` so the Smooth-L1 term is `O(1)` and dimension-invariant across `D=256/512/1024`.

### 7. Stage 2 Colab Script Missing Frozen Acoustic Anchor (`src/eigenrhythm/encoder_v1/train_colab.py:152-215`)
- **Severity:** Medium
- **Before:** Generated remote Stage 2 training worker instantiated `Stage2SigLIPTasteLoss(anchor_weight=1.0)` but never instantiated/uploaded `anchor_model` or passed `anchor_a`/`anchor_b`, leaving acoustic anchor regularization silently disabled (`loss_anchor == 0.0`).
- **After:** Uploads `anchor_ckpt` as `anchor.pt` (or self-copies initial Stage 1 weights when omitted) and passes frozen `anchor_a`/`anchor_b` into `Stage2SigLIPTasteLoss`.

### 8. Silent-Stem Veto `.max()` Zero-Floor Bug (`src/eigenrhythm/model/perceiver.py:412-413`, `src/eigenrhythm/model/signed_maxsim.py:270-271`)
- **Severity:** High
- **Before:** `neg_sim = einsum(v_tok, p_neg) * v_gate` followed by `neg_max = neg_sim.max(dim=1).values`. A silent vocal stem (`v_gate = 0.0`) produced `neg_sim = 0.0`, which was strictly GREATER than negative cosine similarities (e.g. `-0.4`) on active mix tokens — causing a silent vocal stem to win `.max(dim=1)` and increase `max_veto`!
- **After:** Strictly masks tokens with `v_gate <= 1e-4` to `-1e4` before `.max(dim=1)` (with safe fallback `0.0` only if all tokens are inactive). Silent vocal stems now have exact zero impact on `max_veto` and `score`.

### 9. Unclamped `scale` & Stem-Count Bias in `chamfer_score` (`src/eigenrhythm/model/perceiver.py:364, 391-398`)
- **Severity:** Medium
- **Before:** `self.scale` was unclamped (could flip sign or blow up logits), and `chamfer_score` took unnormalized `logsumexp` over `M` moments and `T_valid` tokens, giving tracks with 4 active stems a systematic `+tau * log(T_valid)` bonus over instrumental tracks with 3 active stems.
- **After:** Clamps `scale = self.scale.abs().clamp(1.0, 12.0)` and subtracts `math.log(M)` and `log(T_valid)` inside `chamfer_score` for exact token-count invariance.

### 10. Right-Aligned Mask Indexing Bug in `CausalSessionTransformer.forward` (`src/eigenrhythm/model/session.py:172`)
- **Severity:** Medium
- **Before:** Docstring promised `(right-aligned or left-aligned)` `pad_mask`, but `lengths = pad_mask.long().sum(dim=1).clamp(min=1) - 1` selected a padded zero slot if `pad_mask` was right-aligned (`[False, False, True, True]`).
- **After:** Selects the exact last `True` index via `(torch.arange(L) * pad_mask.long()).max(dim=1).values`, working identically for left-aligned and right-aligned sequences.

### 11. Production vs Eval PU-Label Mismatch (`src/eigenrhythm/model/train.py:1154-1156`)
- **Severity:** Medium
- **Before:** `eval.py` applied `make_pu_labels(cfg, store, lab)` whenever `variant.pu_debias=True`, but `train_production` skipped `make_pu_labels` even for default `variant_name="full"` (`pu_debias=True`), leaving unplayed local tracks in the production negative pool.
- **After:** `train_production` applies `lab = make_pu_labels(cfg, store, lab)` whenever `variant.pu_debias` is True, matching `eval.py` 1:1.

### 12. Quod Libet Played Tracks Falsely Flagged as Hard Negatives (`src/eigenrhythm/model/data.py:411`)
- **Severity:** Medium
- **Before:** `make_labels` populated hard-negative play counts from `n_plays[j]` (YTM/Last.fm/LB only) instead of `total_plays[j] = n_plays[j] + ql_plays[j]`, flagging heavily played Quod Libet local tracks (`ql_plays >= 5, n_plays == 0`) as album hard negatives!
- **After:** Uses `pc[tid] = int(total_plays[j])`.

### 13. EQ-Tilt Frequency Grid DC Offset & Silent-Stem Normalization (`src/eigenrhythm/encoder_v1/augs.py:179`, `compat.py:175-180, 307-311`)
- **Severity:** Low-Medium
- **Before:**
  1. `apply_eq_tilt` built `freqs = linspace(20.0, sr/2, n_f)`, shifting every FFT bin frequency because `rfft` bin 0 is DC (`0 Hz`).
  2. `to_signed_maxsim_inputs` and `EncoderV1Store.get_v2_arrays` pooled active stems without re-normalizing active vectors or zeroing inactive stems.
- **After:**
  1. Uses `linspace(0.0, sr/2, n_f).clamp(min=20.0)` for exact FFT bin frequencies.
  2. L2-normalizes active pooled stem vectors and strictly zeros inactive stems (`stem_act_chunk == False`).

### 14. Bandcamp `"Discography of <artist>"` Artist-Tag Parsing Bug (`src/eigenrhythm/harvest/underground.py:310-341`)
- **Severity:** Low-Medium (Data Hygiene)
- **Before:** `enumerate_ytdlp_page` fell back to `data.get("title")` for `page_artist`, which on Bandcamp artist pages is `"Discography of usao"` / `"Music | usao"` / `"usao | Bandcamp"`, polluting candidate `artist` and `norm_artist` fields.
- **After:** Added `_clean_page_artist()` stripping Bandcamp/SoundCloud page-title wrappers (`"Discography of usao"` -> `"usao"`, `"Music | usao"` -> `"usao"`, `"usao | Bandcamp"` -> `"usao"`).

### 15. Residual Loudness PC1 Correlation in Shrunk-Whitened `OMAR-RQ` (`src/eigenrhythm/model/taste_projector.py:480`)
- **Severity:** Medium (Caught directly by `test_real_bench_p6_embeddings_v2_health_gate`!)
- **Before:** Shrunk PCA whitening (`eig / (eig + lam)`) with `drop_pc1=False` shrinks `OMAR-RQ`'s PC1 variance share from `84.5%` to `3-9%`, **but** because `eig / (eig + lam)` is monotonic in `eig`, the loudness axis still remains PC1 with `|r(PC1, mix_db)| = 0.6175..0.6378` (`> 0.50` guardrail) on real `data/bench_p6/embeddings_v2/omar.npy`!
- **After:** Setting `drop_pc1=True` when whitening raw `OMAR-RQ` drops `max |r(PC1..3, mix_db)|` from `0.638` down to **`0.025`** (`pc1_var_ratio = 0.037`, `mean_pair_cosine = -0.002`), passing every health gate cleanly. Applied in `taste_projector.py:480` and `fast_eval.py`.

---

## Audited Clean (No Signal-Math Bugs Found)

- **`src/eigenrhythm/model/bandit.py`:** `posterior`, `thompson`, `implicit_event_action`, and `record_feedback` are mathematically clean; `post_sd = sigma / sqrt(1 + n) + 0.05` stays strictly positive and well-behaved for non-negative `alpha, beta, sigma`.
- **`src/eigenrhythm/model/recommend.py`:** `score_all` matches `train.py`'s `Feats` + `ensemble_scores` pipeline; `zero_shot_tags` explicitly subtracts full-catalog hubness `hub = (all_M @ T.T).mean(0)` which removes raw MuQ-MuLan cone offset for text-audio cosine retrieval; `rank_bucket` applies artist diversity cap (max 2/artist) and heard filtering cleanly.
- **`src/eigenrhythm/encoder_v1/datasets.py`:** Clean mono-to-stereo broadcast (`Mid=x, Side=0`), leak-free `exclude_artists` filtering in `build_stage2_pairs_from_db`, deterministic center-crop vs random-crop modes, and atomic tar-shard writing.

---

## Fast Local Iteration Pack & True-Discovery Baselines (`data/bench_p6/fast_pack.npz`)

Built `src/eigenrhythm/bench/fast_eval.py` -> `data/bench_p6/fast_pack.npz` (`31.8 MB`, loads in `0.16s`, evaluates a candidate scorer across all 258 users in `2.22s` on local CPU) with loudness-clean `drop_pc1=True` whitened `OMAR-RQ` & 4-stems and two new true-discovery metrics:

1. **Unseen-Artist Sticky Adoption (`plays >= 3`) NDCG@20 & ROC-AUC** (`n = 235` users with `>= 1` held-out unseen-artist track replayed `>= 3` times in ListenBrainz).
2. **IPS Popularity-Debiased `cold_unseen_artist` NDCG@20** (`w(i) = 1 / sqrt(global_train_plays[i] + 1)`).

| Model | Cold NDCG@20 | Cold AUC | Sticky (>=3) NDCG@20 | Sticky (>=3) AUC | IPS Cold NDCG@20 |
|---|---:|---:|---:|---:|---:|
| `tidal_v2_api` | 0.0920 | 0.7627 | 0.0622 | 0.7319 | 0.0635 |
| `p6c_head_ab_fusion_cf` | 0.0485 | 0.8008 | 0.0347 | 0.8286 | 0.0421 |
| `p6c_head_a_ridge_cf` | 0.0489 | 0.8041 | 0.0373 | **0.8333** | 0.0410 |
| `p6c_head_a_cf_+fixed_dyn` | 0.0489 | 0.8041 | 0.0375 | 0.8332 | 0.0409 |
| `p6c_head_a_ridge_audio` | 0.0471 | 0.7921 | 0.0373 | 0.8240 | 0.0402 |
| `p6c_head_b_maxsim_v2_cf` | 0.0464 | 0.7764 | 0.0317 | 0.8008 | 0.0400 |
| `ytm_radio_plus_related_api` | 0.0569 | 0.7672 | 0.0316 | 0.7369 | 0.0378 |
| `ytm_radio_api` | 0.0601 | 0.7596 | 0.0335 | 0.7236 | 0.0377 |
| `p6c_head_b_maxsim_v2_audio` | 0.0434 | 0.7691 | 0.0293 | 0.7957 | 0.0374 |
| `deezer_radio_api` | 0.0476 | 0.7891 | 0.0352 | 0.7722 | 0.0369 |
| `p6b_frozen_muq_mulan_pca_whitened` | 0.0418 | 0.7800 | 0.0283 | 0.8130 | 0.0331 |
| `listenbrainz_cf_api` | 0.0273 | 0.6119 | 0.0138 | 0.5832 | 0.0194 |
| `popularity` | 0.0276 | 0.6513 | 0.0105 | 0.5773 | 0.0084 |

Key takeaways:
- On **Unseen-Artist Sticky Adoption (`plays >= 3`) ROC-AUC**, `p6c_head_a_ridge_cf` (`0.8333`) and pure-audio `p6c_head_a_ridge_audio` (`0.8240`) beat every commercial API by `+0.05` to `+0.11` (`tidal_v2_api` `0.7319`, `ytm_radio_plus_related_api` `0.7369`, `deezer_radio_api` `0.7722`).
- On **IPS Popularity-Debiased `cold_unseen_artist` NDCG@20**, `p6c_head_ab_fusion_cf` (`0.0421`), `p6c_head_a_ridge_cf` (`0.0410`), and pure-audio `p6c_head_a_ridge_audio` (`0.0402`) all outperform `ytm_radio_plus_related_api` (`0.0378`), `ytm_radio_api` (`0.0377`), and `deezer_radio_api` (`0.0369`), while `popularity` collapses by 70% (`0.0276` -> `0.0084`).

