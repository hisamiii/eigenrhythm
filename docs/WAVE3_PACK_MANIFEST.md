# Wave 3 Scaled Taste + CC Audio Training Pack Manifest (#574)

**Date:** 2026-12-14  
**Branch:** `feat/w3-dataprep`  
**HF Cache Location:** `hisamiii/eigenrhythm-cache` (`repo_type="dataset"`, prefix `wave3_pack/`)  
**Hardware & Policy:** 100% local CPU (`nice -n 19`, `OMP_NUM_THREADS=16`). Zero Google Colab usage. Strictly read-only (`sqlite3` URI `mode=ro`) on `data/bench_p6/corpus.sqlite`, `data/bench_underground_1k/corpus.sqlite`, and `data/library.db`. Zero mutations to `data/bench_p6/results_*.json`, `corpus.sqlite`, or `data/library.db`.

---

## 1. Zero-Leakage Blocklist & Deterministic Verification

Every taste matrix and audio shard in `wave3_pack/` was built and verified against a single authoritative blocklist (`wave3_pack/wave3_blocklist.json`) generated read-only from the benchmark corpora:

| Blocklist Partition | Count | SHA-256 Checksum (sorted entries) |
|---|---:|---|
| `bench_p6` corpus usernames (`corpus.sqlite`) | `939` | `feb75db6385b559e0f005c2a57f47287c2100b0d4da837f63bda5c1e18cebe27` |
| `bench_p6` held-out 1k test user IDs (`eval_orig_ids`) | `1,000` | `4d7460958b70378058e06edd8949069845d4e6bcd61ec47b19cf4eee26c8602d` |
| `bench_underground_1k` held-out 1k test usernames | `1,000` | `fb3b67f6b92b8887d5ae818c4884e55b9629c7c06efb4730c577e3ab4fcc99b4` |
| ListenBrainz blocked username union (`p6` corpus + `ug1k` 1k) | `1,934` | - |
| `bench_p6` `held_r6` tracks / unique artists | `2,049` / `1,213` | - |
| `bench_underground_1k` full catalog artists / artist-titles | `17,854` / `25,200` | - |
| **Audio pack blocked union (artists / artist-titles)** | **`18,955` / `27,225`** | `d5637a33...` / `7a04f828...` (`0` overlap across all `106,000` tracks) |

Deterministic verification (`scripts/prepare_wave3_pack.py verify`, saved to `wave3_pack/wave3_verification_report.json`):
- `taste_p6`: `overlap_eval_1k = 0`, `train_orig_ids` disjoint from `p6_eval_1k_orig_ids`, `zero_overlap_verified = true`.
- `taste_ug1k`: `overlap_eval_1k = 0`, `excluded_ug1k_eval_1k_users = 1000`, `zero_overlap_verified = true`.
- `audio_pack`: `106,000` unique track IDs verified, `0` blocked artist hits, `0` blocked `(artist, title)` hits, `0` `p6` `held_r6` artist hits, `0` `ug1k` catalog artist hits, `50/50` `soundfile.info` spot-checks passed across shards.

---

## 2. Expanded External Taste Co-Listening Matrices

Both matrices preserve full drop-in compatibility with `src/eigenrhythm/bench/external_lb_cf.py` (`t_ptr`, `t_idx`, `t_cnt`, `a_ptr`, `a_idx`, `a_cnt`, `track_artist_id`, `meta_json`) and add per-user source tags (`t_source_id`, `a_source_id`) so Wave 3 training can apply principled source-balanced weighting.

All added sources (`Spotify MPD 100k`, `MLHD+ Complete`, `LastFM-360k`, `LFM-1b`) are 100% platform-disjoint from 2026 ListenBrainz test users, layered on top of the already-stripped clean 2026 ListenBrainz bases (`ext_lb_train_40k.npz` for `p6` and `external_lb_underground.npz` for `ug1k`).

### 2.1 Scale Comparison vs Baseline (`32k` / `40k`)

| Matrix | Track Users | Track Interactions | Track Cov | Artist Users | Artist Interactions | Artist Cov | Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bench_p6` baseline (`ext_lb_train_40k.npz`) | 40,956 | 3,464,848 | 10,040 / 10,247 (97.98%) | 39,707 | 1,397,816 | 3,773 / 3,956 (95.37%) | 9.0 MB |
| **`external_lb_wave3_p6.npz`** | **121,423 (2.96x)** | **8,257,677 (2.38x)** | **10,059 / 10,247 (98.17%)** | **352,080 (8.87x)** | **18,026,308 (12.90x)** | **3,863 / 3,956 (97.65%)** | **64.3 MB** |
| `ug1k` baseline (`external_lb_underground.npz`) | 23,492 | 273,354 | 16,977 / 17,303 (98.12%) | 31,850 | 539,759 | 12,058 / 12,097 (99.68%) | 2.4 MB |
| **`external_lb_wave3_ug1k.npz`** | **64,217 (2.73x)** | **643,796 (2.36x)** | **17,024 / 17,303 (98.39%)** | **290,539 (9.12x)** | **7,966,512 (14.76x)** | **12,070 / 12,097 (99.78%)** | **24.8 MB** |

### 2.2 Per-Source Breakdown

| Source (`source_id`) | `p6` Track Users (Intx / Cov) | `p6` Artist Users (Intx / Cov) | `ug1k` Track Users (Intx / Cov) | `ug1k` Artist Users (Intx / Cov) |
|---|---:|---:|---:|---:|
| `listenbrainz_2026_clean` (`0`) | 40,956 (3.46M / 98.0%) | 39,707 (1.40M / 95.4%) | 23,492 (273k / 98.1%) | 31,850 (540k / 99.7%) |
| `spotify_mpd_100k` (`1`, HF) | 69,773 (867k / 44.3%) | 89,512 (1.56M / 62.9%) | 30,432 (119k / 31.8%) | 47,555 (244k / 52.4%) |
| `mlhd_plus_complete` (`2`, 6 shards) | 10,694 (3.93M / 44.3%) | 10,711 (2.70M / 56.4%) | 10,293 (251k / 13.7%) | 10,684 (1.28M / 53.1%) |
| `lastfm_360k_zenodo` (`3`, Zenodo) | 0 | 133,442 (2.11M / 54.3%) | 0 | 123,406 (806k / 48.7%) |
| `lfm_1b_zenodo` (`4`, Zenodo) | 0 | 78,708 (10.26M / 66.5%) | 0 | 77,044 (5.10M / 65.8%) |

---

## 3. Local CPU Inductive CF Lift Check (Zero Test-User Leakage)

Verified via `scripts/prepare_wave3_pack.py eval-cf --seed 7` (`wave3_pack/wave3_cf_lift_check.json`) using our leak-free DEQL + Artist-Graph SVD -> closed-form multi-view Ridge audio projector + `EigenRhythmUnifiedV3` scoring pipeline (`ease_l2 = 25.0`, `woodbury_rank = 384`, `svd_dim = 256`).

### Key Engineering Finding for Wave 3 (`#550`): Source Balancing Is Mandatory

Raw unweighted concatenation of historical 2005-2014 datasets (`7.18M` `ug1k` artist interactions) against 2026 ListenBrainz (`540k` artist interactions) causes **13:1 era drowning** and domain shift in `P_eb`/`G_pop`, dropping `ug1k` Cold NDCG@20 from `0.2459` to `0.2140`.

Applying a **principled zero-leakage inverse-volume source-balancing rule** (computed strictly from external training matrix interaction volumes with zero test-user tuning: `source_id == 0` weight `1.0`, historical sources scaled inversely by interaction volume so their combined Gram budget equals `hist_total_ratio = 0.15` of 2026 ListenBrainz, with `P_eb`/`G_pop` estimated strictly on in-domain `source_id == 0`) lifts `ug1k` across **every single metric**:

| Benchmark & Variant | Cold NDCG@20 | CF-Only Cold | Ultra-UG `5-40` | Indie-UG `41-500` | CF-Only `41-500` | Strict R6 (0-play) |
|---|---:|---:|---:|---:|---:|---:|
| `ug1k` Baseline `32k` LB (`external_lb_underground.npz`) | 0.24591 | 0.26889 | 0.10582 | 0.27064 | 0.28436 | 0.35823 |
| `ug1k` Wave 3 Raw Unweighted (13:1 era drowning) | 0.21395 | 0.22599 | 0.10420 | 0.24240 | 0.24842 | 0.35202 |
| **`ug1k` Wave 3 Source-Balanced (`0.15` + in-domain `P_eb`)** | **0.25139 (+0.00548)** | **0.27121 (+0.00232)** | **0.10963 (+0.00381)** | **0.27576 (+0.00512)** | **0.28886 (+0.00450)** | **0.36017 (+0.00194)** |

Clean strict 5-fold 0-play-artist audit on `bench_p6` (`n = 4,968` user-fold evaluations, held-out fold artists stripped from `X`, `DEQL`, `P_eb`, `G_pop`, and whitening):

| `bench_p6` Clean Strict 5-Fold Variant | `use_artist_graph` | Clean 5-Fold Cold NDCG@20 | Clean 5-Fold CF-Only NDCG@20 |
|---|---|---:|---:|
| Baseline `40k` LB (`ext_lb_train_40k.npz`) | `False` | 0.14009 | 0.14051 |
| Wave 3 Raw Unweighted (`external_lb_wave3_p6.npz`) | `True` | 0.13843 | 0.13940 |
| Wave 3 Source-Balanced (`0.15` + in-domain `P_eb`) | `True` | 0.13928 | 0.14020 |

Note: `bench_p6` is already dense at `40k` ListenBrainz users (`97.98%` track coverage), so linear ridge 5-fold stays at parity (`0.1405 -> 0.1402` CF-only), whereas Wave 3 GPU training (`#550`) can exploit the `3x-9x` larger multi-source user pool for non-linear neural CF / `Taste2LoRA` (`A09`) while keeping `t_source_id`/`a_source_id` source weighting.

---

## 4. Scaled CC Audio Pack (`106,000` Clean Validated `.opus` Tracks)

All audio tracks were decoded on local CPU (`nice -n 19`), encoded to stereo `24,000 Hz` Ogg/Opus (`libsndfile`, `compression_level=0.85`, capped at `30.0s`), individually validated via `soundfile.info()` (`frames > 0`, `samplerate == 24000`, `duration >= 5.0s`, finite non-silent PCM), checked against `wave3_blocklist.json`, and packed into sequential `.tar` shards directly compatible with `eigenrhythm.encoder_v1.datasets.ShardedTarDistillDataset`.

- **Total clean tracks packed:** `106,000` across `106` full `1,000`-track shards (`wave3_audio_000.tar` .. `wave3_audio_105.tar`)
- **Total shard size:** `32.553 GB` (`32.376 GB` `.opus` payload)
- **Blocklist overlap:** `0 / 106,000` (`4,097` tracks dropped by blocklist during ingest: `4,092` FMA + `5` Jamendo)
- **Corrupt / silent / short files skipped:** `308` FMA + `0` Jamendo

### Source Breakdown

| Source | Scanned | Blocklist Dropped | Corrupt / Short Skipped | Packed Clean Tracks | Breakdown |
|---|---:|---:|---:|---:|---|
| `fma_large` (`os.unil.cloud.switch.ch`) | 106,574 | 4,092 | 308 | **102,174** | `large`: `78,563`, `medium`: `16,063`, `small`: `7,548` (tagged in `fma_subset` so `#550` can train on all or large-only) |
| `mtg_jamendo_raw30s` (`shards 12..19`, skipping `00..11`) | 4,311 | 5 | 0 | **3,826** | `12`: 517, `13`: 528, `14`: 528, `15`: 541, `16`: 548, `17`: 558, `18`: 547, `19`: 59 (ID3 tags probed via `ffprobe` for blocklist check) |
| **Total** | **110,885** | **4,097** | **308** | **106,000** | **106 shards (`wave3_audio_000.tar` .. `wave3_audio_105.tar`)** |

---

## 5. HF Cache Layout (`hisamiii/eigenrhythm-cache`)

Total verified remote files under `wave3_pack/`: **`114`** (`8` top-level files + `106` audio `.tar` shards):

```text
wave3_pack/
  wave3_blocklist.json               (4.35 MB)
  external_lb_wave3_p6.npz           (64.26 MB)
  external_lb_wave3_ug1k.npz         (24.84 MB)
  wave3_taste_summary.json           (8 KB)
  wave3_cf_lift_check.json           (3 KB)
  wave3_audio_manifest.jsonl         (39.7 MB, 106,000 records)
  wave3_audio_summary.json           (1 KB)
  wave3_verification_report.json     (1 KB)
  audio_shards/
    wave3_audio_000.tar              (~314 MB, 1,000 .opus tracks)
    ...
    wave3_audio_105.tar              (~314 MB, 1,000 .opus tracks)
```

---

## 6. Reproduction Commands

```bash
# 1. Build zero-leakage blocklist (strictly read-only on corpus.sqlite)
OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/prepare_wave3_pack.py blocklist

# 2. Build expanded clean taste matrices (p6 + ug1k)
OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/prepare_wave3_pack.py taste \
  --mpd-slices 100 --mlhd-shards 0,1,2,3,4,5 --mlhd-seconds 360

# 3. Verify local CPU inductive CF lift
OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/prepare_wave3_pack.py eval-cf --seed 7

# 4. Download, filter, transcode, validate, and pack CC audio shards
OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/prepare_wave3_pack.py audio \
  --tracks-per-shard 1000 --workers 12 --jamendo-shards 12,13,14,15,16,17,18,19

# 5. Deterministic zero-leakage assertion check + HF upload
OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/prepare_wave3_pack.py verify
OMP_NUM_THREADS=16 nice -n 19 .venv/bin/python scripts/prepare_wave3_pack.py upload --delete-local-shards
```
