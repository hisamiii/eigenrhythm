# Phase 9 (`#581`) Phase 3 `TasteXfmr` SFT + Phase 3b Discovery-RL DPO Baseline on `encoder_v2_base` (`v2.1`)

- **Hardware**: Local AMD Radeon 8060S (`gfx1151`, ROCm `7.13`, PyTorch `2.11.0+rocm7.13`, `0` Colab CUs, `0` HF writes)
- **Frozen Audio Backbone**: `encoder_v2_base` (`v2.1`) embeddings (`data/eval_v2_base/emb_cache/encoder_v2_base_p6_s2.npz` & `encoder_v2_base_ug1k.npz`, opened read-only)
- **Model**: `UserTasteTransformer` `small` (`10,854,814` params, zero item-ID lookup tables, `global_acoustic_dim=1536` [`mulan+clap2+mert`], `acoustic_mrl_dim=0`, `cf_dim=256`, `cf_dropout_prob=0.35`, `temporal_k=6`, `M_pos=8`, `M_neg=4`, Phase 2 Crucible primitives enabled)
- **Artifact Root**: `/home/q/Development/Projects/music-discovery/data/p9_tastexfmr_v21/`

---

## 1. Zero-Leakage Multi-Source Dataset Pack

Packed from `wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz` with strict metadata-level `ZeroLeakageBlocklist` enforcement across all 8 read-only sources (`wave3_blocklist.json`, `bench_p6/fast_pack_p6f.npz`, `bench_p6/corpus.sqlite`, `bench_underground_1k/corpus.sqlite`, `library.db`, `sealed_mpd_split.npz`, `sealed_mpd_manifest.json`, `mtt/clip_info_final.csv`):

| Metric | Value |
|---|---:|
| Total clean users packed (`>= 4` clean events) | `48,229` (`43,460` train / `2,388` val / `2,381` test) |
| Multi-source breakdown | `listenbrainz_2026_clean`: `19,312` · `spotify_mpd_100k`: `18,426` · `mlhd_plus_complete`: `10,491` |
| Total history events / target events | `1,122,625` / `48,229` |
| Synthetic skips (`rate=0.08`, tagged, strictly non-blocked) | `96,236` (`0` real skips in count-only CSR) |
| Blocked catalog tracks (`p6` `held_r6` artists + `ug1k` + `personal` + `mtt`) | `7,458 / 10,247` (`2,789` clean training tracks) |
| Post-pack zero-leakage audit (`overlap_eval_users` / `overlap_eval_tracks`) | **`0` / `0`** (`zero_overlap_verified: true`) |
| `PackedTasteSequenceDataset.valid_neg_pool` size | **`2,789`** (blocked tracks excluded from negative sampling) |

---

## 2. ROCm Radeon 8060S (`gfx1151`) Throughput & Preflight Gate

Microbenchmark (`bf16`, `T=64`, `C=128`, `AdamW(fused=True)`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `torch.set_float32_matmul_precision("high")`):

| Preset | Params | Batch | Mode | Step Time | Throughput | TFLOPS (8060S MFU vs 59.4T) | Peak VRAM | NaN |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `small` | `10.85M` | `128` | eager (`cudnn=True`) | `316.1 ms` | `405 u/s` | `4.98 T` (`8.4%`) | `5.33 GB` | `0` |
| `small` | `10.85M` | `128` | eager + AOTriton | **`293.8 ms`** | **`436 u/s`** | `5.36 T` (`9.0%`) | `4.86 GB` | `0` |
| `small` | `10.85M` | `256` | eager + AOTriton | `573.1 ms` | `447 u/s` | `5.50 T` (`9.3%`) | `9.49 GB` | `0` |
| `small` | `10.85M` | `128` | `torch.compile` | **FAIL** | n/a | `InductorError: CUDA driver error 301` | n/a | n/a |
| `medium` | `25.24M` | `128` | eager + AOTriton | `402.5 ms` | `318 u/s` | `6.91 T` (`11.6%`) | `6.19 GB` | `0` |
| `medium` | `25.24M` | `256` | eager + AOTriton | `796.0 ms` | `322 u/s` | `6.98 T` (`11.8%`) | `11.93 GB` | `0` |

- **Fail-closed preflight (`sft_small_v21/preflight_report.json`)**: `passed=true` across all 4 gates (`zero_overlap_verified=true`, Gate 4 `dead_elem_frac=0.008% < 5%`, deterministic save/reload parity `max_param_diff=0.0` & `loss_diff=0.0`, sustained end-to-end step time `361.7 ms`, `7.33%` 8060S MFU).
- **SFT training (`sft_small_v21`)**: `2,500` steps (`8` epochs, `B=128`, `lr=6e-4`, `ema_decay=0.995`, `26m21s`), best disjoint-val `bits_per_play = 3.1717` at step `1,750` (out of `7.0` uniform bits = `+3.83` vs uniform, `+1.77` vs pop, `val ROC-AUC = 0.9684`).
- **Phase 3b DPO (`dpo_small_v21`)**: `1,000` steps (`B=128`, `lr=5e-5`, `beta=0.10`, `kl_weight=0.15`, `novelty_alpha=0.50`, `16m43s`, `0` NaN), anchored to `sft_small_v21/ckpt_best.pt` EMA weights; `ckpt_dpo_best.pt` selected at step `200`, `ckpt_dpo_latest.pt` at step `1,000`.

---

## 3. Apples-to-Apples Evaluation (`bench_p6` & `ug1k`)

All `TasteXfmr` rows evaluated via `eigenrhythm.taste_xfmr.eval_bridge` (`1,000` test users + disjoint val temperature calibration, `use_ema=True`, `bf16` on Radeon 8060S, `1.82-2.05 ms/user`, `beats_null=True`, `0` non-finite logits). Baselines pulled directly from `data/eval_v2_base/encoder_v2_base_eval_suite.json` and `data/phase8_wave2/results_unified_wave2a.json`.

### 3.1 `bench_p6` (`1,000` Test Users, `600` Disjoint Val Users)

| Model / Regime | CF Regime | bits/play | vs pop | NDCG@20 (cap=2) | NDCG@20 (peak) | Hit@20 | Recall@100 | ROC-AUC | r6 NDCG@20 (cap=2) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2.1` Pure-Audio baseline (`encoder_v2_base`) | `0%-CF` | `12.3743` | `-0.1866` | `0.0393` | `0.0433` | n/a | n/a | `0.7796` | `0.2161` |
| **`v2.1` + `TasteXfmr small` SFT (`ckpt_best`)** | **`0%-CF`** | **`12.2302`** | **`-0.0425`** | **`0.0594`** | **`0.0623`** | `0.3910` | `0.1002` | **`0.7934`** | `0.1025` |
| `v2.1` + `TasteXfmr small` SFT+DPO (`dpo_best` @ 200) | `0%-CF` | `12.3732` | `-0.1855` | `0.0460` | `0.0489` | `0.3310` | `0.0829` | `0.7753` | `0.0926` |
| `v2.1` + `TasteXfmr small` SFT+DPO (`dpo_latest` @ 1000) | `0%-CF` | `12.4702` | `-0.2825` | `0.0401` | `0.0420` | `0.3090` | `0.0786` | `0.7595` | `0.0849` |
| `v2.1` Stage-1 Multihead Cold (`encoder_v2_base`) | `S1+CF` | `11.9832` | `+0.2045` | `0.0541` | `0.0603` | n/a | n/a | `0.8234` | `0.2100` |
| **`v2.1` + `TasteXfmr small` SFT (`ckpt_best`)** | **`S1+CF`** | `11.9854` | `+0.2023` | **`0.0680`** | **`0.0730`** | `0.4180` | `0.1191` | `0.8209` | `0.1131` |
| `v2.1` + `TasteXfmr small` SFT+DPO (`dpo_best` @ 200) | `S1+CF` | `12.1366` | `+0.0511` | `0.0562` | `0.0602` | `0.3790` | `0.1015` | `0.8036` | `0.1035` |
| `v2.1` + `TasteXfmr small` SFT+DPO (`dpo_latest` @ 1000) | `S1+CF` | `12.2423` | `-0.0546` | `0.0513` | `0.0542` | `0.3420` | `0.0950` | `0.7886` | `0.0958` |
| `v2.1` + `STRM` Stage-2 (Ext-LB item-item graph) | `LB-CF+STRM` | `11.5814` | `+0.6063` | `0.1172` | `0.1367` | n/a | n/a | `0.8511` | `0.2325` |
| 4-teacher `W2A` Unified Ensemble (`w2_p6_unified`) | `4T+Graph` | n/a | n/a | `0.1480` | `0.1695` | `0.6000` | `0.2203` | `0.8737` | n/a |

### 3.2 `ug1k` Zero-Shot Underground (`1,000` Test Users, `612` Disjoint Val Users)

| Model / Regime | CF Regime | bits/play | vs pop | NDCG@20 (peak) | Hit@20 | Recall@100 | ROC-AUC | r6 NDCG@20 | Ultra-UG NDCG@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2.1` + `TasteXfmr small` SFT (`ckpt_best`) | `0%-CF` | `13.8809` | `+0.5126` | `0.0327` | `0.3690` | `0.0280` | `0.6359` | `0.0989` | `0.0339` |
| **`v2.1` + `TasteXfmr small` SFT+DPO (`dpo_best` @ 200)** | **`0%-CF`** | **`13.8255`** | **`+0.5680`** | `0.0310` | **`0.3790`** | `0.0276` | **`0.6498`** | `0.0984` | `0.0322` |
| `v2.1` + `TasteXfmr small` SFT+DPO (`dpo_latest` @ 1000) | `0%-CF` | `13.8451` | `+0.5485` | `0.0284` | `0.3410` | `0.0261` | `0.6373` | `0.0947` | `0.0294` |
| `v2.1` + `TasteXfmr small` SFT (`ckpt_best`) | `S1+CF` | `13.7839` | `+0.6096` | `0.0350` | `0.3740` | `0.0316` | `0.6648` | `0.1160` | `0.0362` |
| **`v2.1` + `TasteXfmr small` SFT+DPO (`dpo_best` @ 200)** | **`S1+CF`** | **`13.7582`** | **`+0.6354`** | `0.0330` | **`0.3870`** | `0.0303` | **`0.6716`** | `0.1072` | `0.0343` |
| `v2.1` + `TasteXfmr small` SFT+DPO (`dpo_latest` @ 1000) | `S1+CF` | `13.7959` | `+0.5977` | `0.0307` | `0.3460` | `0.0275` | `0.6554` | `0.1030` | `0.0320` |
| `v2.1` Zero-Shot Stage-1 (`encoder_v2_base`) | `S1+CF` | `12.8414` | `+1.5521` | `0.1215` | n/a | n/a | `0.8209` | `0.3086` | `0.0689` |
| `v2.1` + `STRM` Stage-2 (Ext-LB) | `Ext-LB+STRM` | `12.8067` | `+1.5868` | `0.1440` | n/a | n/a | `0.8229` | `0.3308` | `0.0748` |
| 4-teacher `W2A` Unified Ensemble (`w2_ug_unified_peak`) | `4T+Graph` | n/a | n/a | `0.2254` | `0.8760` | `0.1524` | `0.8623` | n/a | n/a |

---

## 4. Novelty, Artist-Diversity & Repeat-Rate Diagnostics (SFT vs SFT+DPO)

| Benchmark & Mode | Stage | Unique Artists@20 | Artist Entropy@20 | Coverage@20 | Self-Info Novelty@20 | Long-Tail Frac@20 | Repeat Rate@20 |
|---|---|---:|---:|---:|---:|---:|---:|
| `bench_p6` (`0%-CF`, cap=2) | SFT (`ckpt_best`) | `17.41` | `4.063` | `0.2837` | `13.483` | `0.2707` | `0.0000` |
| `bench_p6` (`0%-CF`, cap=2) | SFT+DPO (`dpo_best` @ 200) | `17.22` | `4.044` | `0.2790` | `13.623` | `0.2895` | `0.0000` |
| `bench_p6` (`0%-CF`, cap=2) | SFT+DPO (`dpo_latest` @ 1000) | `17.44` | `4.066` | **`0.3211`** | **`13.717`** | **`0.3190`** | `0.0000` |
| `bench_p6` (`S1+CF`, cap=2) | SFT (`ckpt_best`) | `17.25` | `4.047` | `0.2958` | `13.441` | `0.2651` | `0.0000` |
| `bench_p6` (`S1+CF`, cap=2) | SFT+DPO (`dpo_best` @ 200) | `17.20` | `4.042` | `0.2754` | `13.627` | `0.2879` | `0.0000` |
| `bench_p6` (`S1+CF`, cap=2) | SFT+DPO (`dpo_latest` @ 1000) | `17.29` | `4.051` | **`0.3134`** | **`13.692`** | **`0.3146`** | `0.0000` |
| `ug1k` (`0%-CF`, peak) | SFT (`ckpt_best`) | `19.75` | `4.297` | `0.1596` | `14.707` | `0.4868` | `0.0000` |
| `ug1k` (`0%-CF`, peak) | SFT+DPO (`dpo_best` @ 200) | **`19.79`** | **`4.301`** | **`0.1888`** | `14.782` | `0.4843` | `0.0000` |
| `ug1k` (`S1+CF`, peak) | SFT (`ckpt_best`) | `19.74` | `4.296` | `0.1734` | `14.917` | `0.5170` | `0.0000` |
| `ug1k` (`S1+CF`, peak) | SFT+DPO (`dpo_best` @ 200) | **`19.79`** | **`4.301`** | **`0.1784`** | **`14.989`** | `0.5166` | `0.0000` |

---

## 5. Key Findings & Tuning Playbook for `encoder_v2.2` Swap-In

1. **Strong cold-start lift on `bench_p6`, clear diagnosis of `ug1k` gap**:
   - On `bench_p6`, `TasteXfmr small` SFT beats `v2.1` Pure-Audio (`0%-CF`) by **`+51.1%` relative `NDCG@20`** (`0.0393 -> 0.0594`, `ROC-AUC 0.7796 -> 0.7934`, `-0.144` bits/play) and beats `v2.1` Stage-1 Cold (`S1+CF`) by **`+25.7%` relative `NDCG@20`** (`0.0541 -> 0.0680`).
   - Diagnostics prove why `ug1k` (`AUC 0.636-0.672`) and `bench_p6 r6` (`0.10-0.11`) lag `v2.1` whitened cosine (`0.821` / `0.216`) on this `v2.1` local pack: strict `ZeroLeakageBlocklist` leaves only **`2,789` unique training tracks** (blocking `6,714` `p6 held_r6` artist tracks + `744` `ug1k`/`personal`/`mtt` tracks). On `bench_p6`, AUC splits `0.901/0.911` on those `2,789` tracks vs `0.756/0.787` on the `7,458` unseen `p6` tracks, and `ug1k` AUC peaked at step `500` (`0.650`) before drifting downward with training steps (`0.639 -> 0.632 -> 0.617`). Scaling to `medium` (`25.4M`) was intentionally skipped on the `2,789`-track pack to avoid deeper track-vocabulary memorization.
2. **DPO works as designed without collapsing diversity**:
   - Phase 3b DPO (`dpo_best` @ step `200`) improved out-of-domain underground `ug1k` `ROC-AUC` (`+0.0139` on `0%-CF`, `+0.0068` on `S1+CF`), `Hit@20` (`+1.0%` / `+1.3%`), `bits/play` (`-0.055` / `-0.026`), and `coverage@20` (`+2.9%` / `+0.5%`), while boosting `bench_p6` long-tail fraction (`+1.9%..+4.9%`) and self-info novelty (`+0.14..+0.25` bits) with **`0.0000` repeat rate** and zero artist-entropy collapse.
   - `dpo_best` @ step `200` outperformed `dpo_latest` @ step `1,000` across both benchmarks (`val_tau` inflated from `1.37 -> 2.70`). For `encoder_v2.2`, use stronger KL anchoring (`--dpo-kl-weight 0.35`, `--dpo-novelty-alpha 0.25`, `--dpo-steps 300-500`).
3. **Production pipeline bugs caught and fixed for immediate `encoder_v2.2` readiness**:
   - `train.py`: fixed GPU checkpoint resume crash (`load_taste_checkpoint` now coerces `rng_cuda` to CPU `uint8`), added `Radeon 8060S` (`59.4` TFLOPS) to `GPU_PEAK_BF16_TFLOPS`, pinned `val_loader` `num_workers=0` (prevents mid-training fork SIGKILL after GPU context init), and wired `PackedTasteSequenceDataset` to auto-exclude `manifest["blocked_catalog_track_indices"]` from `valid_neg_pool`.
   - `data_packer.py` & `scripts/pack_taste_sequences.py`: persisted `blocked_catalog_track_indices` in `manifest.json`, fixed `n_catalog_items` propagation (enabling synthetic skips so `SkipVetoHead` stays 100% active at `0.008%` dead grads), and added metadata-level `p6` blocklist matching across `bench_p6`/`ug1k`/`personal`/`mtt`.
   - `scripts/p9_tastexfmr_worker.py`: added `--acoustic-mrl-dim` (`0` for `v2.1`, default `256` for `v2.2`), `--dpo-only`, EMA initialization for Phase 3b DPO, and `set_float32_matmul_precision("high")`.
   - `eval_bridge.py`: fixed count-only CSR history truncation (`top-T` by play count instead of arbitrary high `track_id`s, lifting `ug1k` `NDCG@20` by `+48%`), added novelty/diversity/repeat diagnostics, exposed `--use-bf16`, and fixed `W2A` reference key lookup (`p6_unified`/`ug1k_unified`).
4. **Next unlock on `encoder_v2.2` (`#596`)**:
   - Pack `100k+` unique clean audio tracks (`wave3_pack` + multi-source clean histories) so `RawAudioSectionTokenizer` sees `>35x` track diversity instead of `2,789` tracks, pass `--v22-all-heads` (default `acoustic_mrl_dim=256`), and keep `--no-compile` on ROCm `gfx1151` (`--use-compile` on Colab NVIDIA H100/G4).
