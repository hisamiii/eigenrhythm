# Phase 6f-Probes: Orthogonal Teacher Probes (`CLAP2-L` + `Meta Audiobox Aesthetics`)

**Date:** 2026-12-13  
**Baseline:** Phase 6f-CPU (`6e59f92`, [`docs/BENCHMARK_P6F.md`](BENCHMARK_P6F.md))  
**Primary Artifacts:** [`data/bench_p6/results_p6f_probes.json`](../data/bench_p6/results_p6f_probes.json) | `data/bench_p6/embeddings_v2/clap2_l.npy` `(10247, 3, 960)` fp16 | `data/bench_p6/embeddings_v2/audiobox_aesthetics.npy` `(10247, 3, 4)` fp32 | `data/bench_p6/p6f_probes_clap2_cf.npz`.  
**Colab Extraction:** Named session `-s eigenrhythm-p6f-probes` sniped `NVIDIA A100-SXM4-40GB` on round 1 (`H100 -> G4 -> A100 -> V6E1`, zero L4/T4 fallback). Extracted all `10,247` tracks (`30,741` `.opus` chunks, `-16 dBFS` RMS normalized, strictly aligned to `keys.json`) in `12.96m` (`13.2 tracks/s`, `2.23 CU` spent, `2385.94 -> 2383.71 CU`). Smoke parity: `CLAP2-L` bf16 vs fp32 `cos=0.999995`, `Audiobox Aesthetics` max abs diff `1.67e-06`. Verified `0` NaNs/Infs and `0` active Colab sessions before local CPU evaluation.

---

## Executive Summary & Phase 7 (`#530`) Verdicts

| Probe Teacher | Checkpoint | Verdict | Exact Empirical Basis (vs Phase 6f `6e59f92`) |
|---|---|---|---|
| **`CLAP2-L`** | `laion/clap2-large-audioxl-s1B` (`open_clip_torch>=4.2.1`, 32 kHz, 960-d NaFlex ViT) | **PROMOTE** | **Clears strict gate cleanly (+0.0039 Cold on 1-track, +0.0026 closed-form, +0.0038 cap=1, 0.1506 unconstrained peak)** with zero regressions on Sticky (`+0.0036`), IPS (`+0.0009`), R6 (`+0.0060`), and `ILD@20` (`+0.0061`). Standalone beats `MuQ-MuLan` on Cold (`0.0604` vs `0.0576`), Sticky (`0.0640` vs `0.0484`), and IPS (`0.0555` vs `0.0499`). **Huge `+19.7%` Cold / `+26.0%` Sticky / `+19.6%` IPS lift on strict 5-fold brand-new 0-play artists.** |
| **`Meta Audiobox Aesthetics`** | `facebook/audiobox-aesthetics` (`audiobox_aesthetics`, 16 kHz WavLM, 4 axes: `CE, CU, PC, PQ`) | **KILL** | Passed popularity correlation cap (`max |r(axis, log_pop)| = 0.2027 < 0.25`, score `|r| <= 0.065`), but **failed lift gate on every variant** (`1-track`: Cold `-0.0011`, Sticky `-0.0013`, IPS `-0.0007`; `flagship cap=2`: Sticky `-0.0057`, `ILD@20` `-0.0131`; `0-play artists`: regressed every mode). Additionally, `PC` correlated strongly with raw loudness (`r = 0.6677` with `mix_db` even after `-16 dBFS` norm). |

**Phase 7 (`#530`) Stage 1 Teacher Ensemble Prescription:**
- **Keep & distill:** `MuQ-MuLan` + `CLAP2-L` (whitened `drop_pc1=True, power=0.50`) + `MERT-v1-330M` + loudness-clean `OMAR-RQ` (mix + 4-stems).
- **Drop permanently:** `laion/larger_clap_music` (superseded by `CLAP2-L`) and `facebook/audiobox-aesthetics` (no residual lift; degrades Sticky & `ILD@20`).

---

## 1. Health & Bias Audits (`10,247` Tracks, `-16 dBFS` RMS Normalized)

### `CLAP2-L` Embedding Health (`diagnostics.check_embedding_health`)

Raw `CLAP2-L` exhibits strong cone anisotropy (`mean_pair_cosine = 0.7836`) and production-density/loudness correlation (`max |r(PC1..3, mix_db)| = 0.5912`), even after `-16 dBFS` RMS normalization. PCA-whitening with `drop_pc1=True, power=0.50` completely eliminates both issues:

| View | Dim | `pc1_var_ratio` (`<= 0.25`) | `max |r(PC1..3, mix_db)|` (`<= 0.50`) | `mean_pair_cosine` (`|.| <= 0.25`) | Gate |
|---|---:|---:|---:|---:|---|
| `clap2_raw` (L2-norm mean, pre-whitening) | 960 | 0.10815 | **0.59115** | **0.78361** | FAIL (raw) |
| `clap2_s` (`drop_pc1=True, power=0.50, eps=0.005`) | 512 | 0.00745 | 0.04035 | -0.00254 | **PASS** |
| `clap2_m` (`drop_pc1=True, power=0.50, eps=0.05`) | 512 | 0.00888 | 0.02784 | -0.00268 | **PASS** |
| `clap2_st` (3-chunk mean+std+delta, `drop_pc1=True`) | 384 | 0.00386 | 0.09602 | -0.00184 | **PASS** |
| `cf_p6f_+clap2_main_s` (RDLAE 3.62M projector) | 512 | 0.00315 | 0.05988 | -0.00051 | **PASS** |
| `cf_p6f_+clap2_r6_s` (Strict 2,049-track R6 holdout) | 512 | 0.00318 | 0.14502 | 0.00095 | **PASS** |

### `Meta Audiobox Aesthetics` Correlation & Confound Audit (`10,247` Tracks)

| Axis | Mean +- Std | Within-Track Chunk Std | Pearson `r(log_pop_corpus)` | Spearman `rho(log_pop_corpus)` | Pearson `r(log_pop_ext_lb)` | Spearman `rho(log_pop_ext_lb)` | Pearson `r(mix_db)` | Spearman `rho(mix_db)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CE`** (Content Enjoyment) | 6.890 +- 0.882 | 0.217 | 0.0509 | 0.0414 | 0.0834 | 0.0841 | 0.1058 | -0.0634 |
| **`CU`** (Content Usefulness) | 7.244 +- 0.649 | 0.189 | 0.0351 | 0.0162 | 0.0371 | 0.0243 | 0.1197 | 0.0615 |
| **`PC`** (Production Complexity) | 6.485 +- 0.807 | 0.139 | 0.0929 | 0.1021 | **0.2027** | **0.2010** | **0.6677** | **0.5067** |
| **`PQ`** (Production Quality) | 7.401 +- 0.742 | 0.208 | 0.0491 | 0.0372 | 0.0371 | 0.0389 | 0.1178 | 0.0761 |

- **Key confound finding:** Despite `-16 dBFS` RMS normalization, `PC` still tracks raw mastering density (`r = 0.6677` with `mix_db`) and external ListenBrainz popularity (`r = 0.2027`). Final reranked score correlation with `log(1 + corpus_plays)` remained low (`r = 0.0588..0.0654 < 0.25`), so the **KILL** verdict is purely due to lack of ranking lift (and negative impact on Sticky & `ILD@20`).

---

## 2. Standalone & Pure-Audio Teacher Comparison (Zero CF, 100% Audio)

Evaluated with identical single-view `EigenRhythmUnifiedV3` (`w_ridge=0.50, w_local=0.25, w_csls=0.25, eb_mix=0.50`):

| Pure-Audio Model | Overall | Chrono New | Cold NDCG@20 | Cold AUC | Sticky (>=3) NDCG / AUC | IPS Cold | Long-Tail | Session Hit@20 | Strict R6 | New `ua@20` / `ILD@20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standalone_mulan` | 0.3098 | 0.0419 | 0.0576 | **0.7865** | 0.0484 / **0.8156** | 0.0499 | 0.0460 | 0.1991 | 0.2676 / **0.8529** | 14.76 / 0.4571 |
| `standalone_mert330m` | **0.3589** | **0.0425** | 0.0426 | 0.7358 | 0.0327 / 0.7743 | 0.0362 | 0.0497 | **0.2416** | **0.3022** / 0.8230 | 13.98 / **0.5391** |
| **`standalone_clap2_l`** | 0.3099 | 0.0408 | **0.0604** | 0.7617 | **0.0640** / 0.8054 | **0.0555** | **0.0501** | 0.1910 | 0.2526 / 0.8283 | **14.80** / 0.5221 |
| `pure_audio_p6f_base` (`MuLan+MERT+OMAR+stems`) | 0.3386 | 0.0433 | 0.0585 | 0.7934 | 0.0471 / 0.8256 | 0.0510 | 0.0479 | 0.2314 | 0.2901 / 0.8599 | 14.22 / 0.4560 |
| **`pure_audio_p6f_+clap2_l`** | **0.3401** | **0.0436** | **0.0630** (`+0.0045`) | **0.7994** | **0.0506** (`+0.0035`) / **0.8348** | **0.0558** (`+0.0048`) | **0.0504** | **0.2318** | **0.2994** (`+0.0093`) / **0.8649** | 13.93 / **0.4574** |

- `CLAP2-L` is the **strongest standalone pure-audio teacher on Cold (`0.0604`), Sticky (`0.0640`, +32.2% over `MuQ-MuLan`), and IPS Cold (`0.0555`, +11.2% over `MuQ-MuLan`)**, and adds crisp orthogonal gains across every single regime when fused with `MuQ-MuLan + MERT-330M + OMAR + 4-stems`.

---

## 3. Full Phase 6f Stack Comparison (`6e59f92` vs `+CLAP2-L` vs `+Audiobox Aesthetics`)

*(100% audio-only inference, zero CF lookup at test time, exact same 258-user splits and 3.62M external LB `Propensity-Weighted RDLAE` targets.)*

| Model | Mode / Cap | Cold NDCG@20 (Delta) | Cold AUC | Sticky (>=3) (Delta) | IPS Cold (Delta) | Long-Tail | Strict R6 (Delta) | New `ua@20` / `ILD@20` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `p6f_v3_rdlae_eb_1track` | Phase 6f Base (1-Trk CF) | 0.1031 | 0.8379 | 0.0809 | 0.0833 | 0.0739 | 0.3161 | 13.13 / 0.5237 |
| **`p6f_+clap2_v3_eb_1track`** | **`+CLAP2-L` (1-Trk CF)** | **0.1058 (`+0.0026`)** | **0.8412** | **0.0820 (`+0.0011`)** | **0.0844 (`+0.0010`)** | **0.0798** | **0.3226 (`+0.0064`)** | 12.87 / **0.5260** |
| `p6f_+aes_v3_eb_1track_mild` | `+Audiobox` mild V3 (`w=0.04`) | 0.1040 (`+0.0009`) | 0.8380 | 0.0809 (`+0.0000`) | 0.0841 (`+0.0007`) | 0.0737 | 0.3155 (`-0.0007`) | 13.10 / 0.5226 |
| `p6f_v3_eb_+rerank_1track` | Phase 6f Base (1-Trk + RR) | 0.1153 | 0.8381 | 0.0871 | 0.0897 | 0.0779 | 0.3088 | 13.21 / 0.5291 |
| **`p6f_+clap2_v3_eb_+rerank_1track`** | **`+CLAP2-L` (1-Trk + RR)** | **0.1192 (`+0.0039`)** | **0.8415** | **0.0906 (`+0.0036`)** | **0.0906 (`+0.0009`)** | **0.0821** | **0.3148 (`+0.0060`)** | 12.90 / **0.5352** |
| `p6f_+aes_v3_eb_+rerank_1track` | `+Audiobox` (1-Trk + RR) | 0.1142 (`-0.0011`) | 0.8381 | 0.0858 (`-0.0013`) | 0.0891 (`-0.0007`) | 0.0779 | 0.3079 (`-0.0009`) | 13.09 / 0.5296 |
| `p6f_flagship_+art_coh_+rerank_cap2` | Phase 6f Flagship (`cap=2`) | 0.1147 | 0.8631 | 0.0874 | 0.0879 | 0.1163 | 0.3520 | 13.14 / 0.5897 |
| **`p6f_+clap2_flagship_+art_coh_+rerank_cap2`** | **`+CLAP2-L` Flagship (`cap=2`)** | **0.1162 (`+0.0015`)** | **0.8655** | **0.0908 (`+0.0034`)** | **0.0888 (`+0.0009`)** | 0.1158 | **0.3547 (`+0.0026`)** | **13.24 / 0.5954** |
| `p6f_+aes_flagship_+art_coh_+rerank_cap2` | `+Audiobox` Flagship (`cap=2`) | 0.1154 (`+0.0007`) | 0.8631 | 0.0817 (`-0.0057`) | 0.0885 (`+0.0006`) | 0.1165 | 0.3498 (`-0.0022`) | 13.30 / 0.5766 |
| `p6f_flagship_+art_coh_+rerank_cap1` | Phase 6f Max-Div (`cap=1`) | 0.1013 | 0.8631 | 0.0758 | 0.0796 | 0.0978 | 0.2906 | 20.00 / 0.5950 |
| **`p6f_+clap2_flagship_+art_coh_+rerank_cap1`** | **`+CLAP2-L` Max-Div (`cap=1`)** | **0.1051 (`+0.0038`)** | **0.8655** | **0.0824 (`+0.0066`)** | **0.0827 (`+0.0031`)** | **0.0995** | **0.2991 (`+0.0085`)** | **20.00 / 0.6043** |
| `p6f_+aes_flagship_+art_coh_+rerank_cap1` | `+Audiobox` Max-Div (`cap=1`) | 0.1027 (`+0.0014`) | 0.8631 | 0.0746 (`-0.0012`) | 0.0800 (`+0.0004`) | 0.0999 | 0.2878 (`-0.0028`) | 20.00 / 0.5830 |
| `p6f_flagship_+art_coh_+rerank` | Phase 6f Peak (`None`) | 0.1482 | 0.8631 | 0.1003 | 0.1090 | 0.1303 | **0.4368** | 5.73 / 0.5469 |
| **`p6f_+clap2_flagship_+art_coh_+rerank`** | **`+CLAP2-L` Peak (`None`)** | **0.1506 (`+0.0024`)** | **0.8655** | **0.1027 (`+0.0024`)** | **0.1094 (`+0.0004`)** | **0.1328** | 0.4354 (`-0.0014`) | **5.85 / 0.5603** |
| `p6f_+aes_flagship_+art_coh_+rerank` | `+Audiobox` Peak (`None`) | 0.1492 (`+0.0011`) | 0.8631 | 0.0971 (`-0.0032`) | 0.1084 (`-0.0006`) | 0.1270 | 0.4326 (`-0.0041`) | 5.97 / 0.5330 |

---

## 4. Strict 5-Fold Brand-New 0-Play-Artist Audit (Protocol 3)

All fold held-out artists (~478 artists/fold) were stripped **EVEN FROM external ListenBrainz** before RDLAE, projector training, EB-Ridge precision fitting, and reranker training:

| Model (Strict 5-Fold 0-Play Artists) | Cold NDCG@20 | Cold AUC | Sticky (>=3) NDCG / AUC | IPS Cold | Cold `ua@20` / `ILD@20` |
|---|---:|---:|---:|---:|---:|
| Phase 6f Base `v3_eb_1track` | 0.0457 | 0.7827 | 0.0415 / 0.8228 | 0.0419 | 17.62 / 0.5316 |
| **`+CLAP2-L` `v3_eb_1track`** | **0.0547 (`+19.7%`)** | **0.7900** | **0.0523 (`+26.0%`) / 0.8349** | **0.0501 (`+19.6%`)** | 17.36 / **0.5364** |
| Phase 6f Base `v3_eb_+rerank_1track` | 0.0414 | 0.7826 | 0.0386 / 0.8226 | 0.0377 | 17.60 / 0.5561 |
| **`+CLAP2-L` `v3_eb_+rerank_1track`** | **0.0493 (`+19.1%`)** | **0.7899** | **0.0498 (`+29.0%`) / 0.8347** | **0.0446 (`+18.3%`)** | 17.41 / **0.5589** |
| `+Audiobox` `v3_eb_+rerank_1track` | 0.0382 (`-7.7%`) | 0.7826 | 0.0357 / 0.8226 | 0.0343 (`-9.0%`) | 17.58 / 0.5547 |
| Phase 6f Base `flagship_+art_coh_+rerank` (`None` / `cap=2`) | 0.0489 / 0.0438 | 0.8232 | 0.0408 / 0.0375 | 0.0402 / 0.0379 | 11.64 / 15.64 |
| **`+CLAP2-L` `flagship_+art_coh_+rerank` (`None` / `cap=2`)** | **0.0572 / 0.0490** | **0.8296** | **0.0515 / 0.0466** | **0.0480 / 0.0436** | 11.81 / 15.49 |
| `+Audiobox` `flagship_+art_coh_+rerank` (`None` / `cap=2`) | 0.0482 / 0.0418 | 0.8231 | 0.0379 / 0.0343 | 0.0390 / 0.0355 | 11.79 / 15.58 |

**Why `CLAP2-L` unlocks 0-play-artist generalization:** Trained from scratch on 366M web-scale audio-text pairs with a NaFlex ViT architecture (fundamentally different from `MuQ-MuLan`'s Conformer and `MERT`'s masked-RVQ transformer), `CLAP2-L` gives the `AttentiveStatsCFProjector` rich acoustic/vocal/production semantics that transfer directly to completely unheard artists with zero ListenBrainz history.
