# eigenrhythm

Audio-first music taste representation learning and cold-start retrieval. Learns from listening behavior (ACT-R activation, skips, sessions) and frozen multi-depth audio embeddings (OMAR-RQ, MuQ-MuLan) with strict zero-leakage eval gates. WIP.

## 1,000-user benchmark vs commercial APIs

All panels are zero-leakage offline evals. EigenRhythm is `#622b` + stem_active-gated Whisper-v3-turbo S2w2, 100% audio-inductive (`transductive_z_tgt_used=False`, zero target-item IDs). Commercial APIs query proprietary global user-item graphs; 4T S2w2 is 100% audio-inductive. `bench_p6`: 1,000 stratified users, 10,247 tracks, cap=2. `ug1k`: 1,000 users, 17,303 underground tracks, cap=2 is a no-op (max 2 tracks/artist).

![EigenRhythm 4-panel summary vs commercial APIs](docs/charts/eigenrhythm_benchmark_bars.png)

*4-panel summary: Stage-2 W2A snapshot (1,000 held-out users per suite; `bench_p6` cold NDCG@20 0.1245, `ug1k` cold 0.1948, `ug1k` ultra-underground 0.0984, cold ROC-AUC 0.879 / 0.861). This snapshot predates the full 1k battery below and carries pre-backfill commercial API caches (YTM 0.1070, Tidal 0.1155 on `bench_p6`). The full-battery tables below are current.*

![bench_p6 full 8-panel battery](docs/charts/fig1_bench_p6_full.png)

*`bench_p6` full 8-panel battery: 1,000 stratified users, 10,247 tracks. Values in the table below are from `outputs/bet12_vocal_prod_pilot/full_academic_charts/full_metrics.json`.*

![ug1k full 8-panel battery](docs/charts/fig2_ug1k_full.png)

*`ug1k` full 8-panel battery: 1,000 users, 17,303 underground tracks. Values in the table below are from `full_metrics.json`.*

### `bench_p6` (1,000 stratified users, 10,247 tracks)

| Model | Cold NDCG@20 | Cold ROC-AUC | Cold Recall@50 | Sticky (>=3 plays) ROC-AUC | R6 0-play ROC-AUC | R6 0-play NDCG@20 | IPS-debiased cold NDCG@20 | Long-tail cold NDCG@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deezer Radio API | 0.0550 | 0.7833 | 0.0762 | 0.8088 | 0.8422 | 0.1728 | 0.0315 | 0.0550 |
| YTM Radio API | 0.1128 | 0.8211 | 0.1448 | 0.8436 | 0.8713 | 0.3434 | 0.0532 | 0.0526 |
| Tidal v2 API | 0.1291 | 0.8186 | 0.1508 | 0.8471 | 0.8530 | 0.2568 | 0.0631 | 0.0604 |
| 4T S2w2 (cap=2) | 0.1231 | 0.8750 | 0.1363 | 0.9019 | 0.7772 | 0.1491 | 0.0772 | 0.0777 |
| **EigenRhythm `#622b` + gated Whisper-v3-turbo S2w2 (cap=2)** | **0.1268** | **0.8791** | **0.1425** | **0.9076** | 0.7652 | 0.1283 | **0.0781** | **0.0777** |

### `ug1k` (1,000 users, 17,303 underground tracks)

| Model | Cold NDCG@20 | Ultra-UG NDCG@20 | Ultra-UG ROC-AUC | Cold ROC-AUC | Sticky (>=3 plays) ROC-AUC | R6 0-play ROC-AUC | Cold Recall@50 | Catalog coverage@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deezer Radio API | 0.2183 | 0.0647 | 0.5708 | 0.6873 | 0.7318 | 0.6782 | 0.0871 | 29.5% |
| YTM Radio API | 0.1736 | 0.0537 | 0.5500 | 0.6512 | 0.6949 | 0.6446 | 0.0835 | 22.8% |
| Tidal v2 API | 0.2696 | 0.0707 | 0.5419 | 0.6584 | 0.7056 | 0.6528 | 0.1042 | 25.6% |
| 4T S2w2 | 0.1925 | 0.1012 | 0.8631 | 0.8594 | 0.8966 | 0.8369 | 0.0901 | 43.5% |
| **EigenRhythm `#622b` + gated Whisper-v3-turbo S2w2** | **0.1956** | **0.0988** | **0.8632** | **0.8614** | **0.9007** | 0.8344 | **0.0916** | 41.8% |

Chart notes: shaded bands are 1k Chao1-thinned (`p=0.620` for `bench_p6`, `p=0.594` for `ug1k`) to Gamma-Poisson MLE Bayes ceilings with zero test peeking. Random ROC-AUC = 0.50. Sources: `results_p6g_1k_comm.json` (1k commercial APIs, same seed=2026 users, pre-canonical-dedup), `results_underground_1k.json` (1k commercial APIs), and CPU-verified inductive `4T S2w2` / `#714` metrics.

## Internal protocol results (`#731` v2)

Zero-leakage offline evals on held-out `bench_p6` and `ug1k`, NDCG@20 unless noted. Base reference `#622b` (234.8M params): `bench_p6` 0.05606, `ug1k` 0.14411. These are `#731` v2 internal-protocol numbers, a different cohort/protocol from the 1,000-user commercial comparison above; compare only same-protocol runs.

| Checkpoint / Run | `bench_p6` | `ug1k` |
|---|---:|---:|
| `#622b` base encoder (5-head P0-1) | 0.05606 | 0.14411 |
| `v3_init_from_622b` trunk parity | 0.05655 | 0.14448 |
| AudioHSTU phase-1 best (step 3500, P0-1 ZCA) | 0.03535 cap2 (eval-refit) | 0.10906 (auc 0.79934, cov@20 33.61%) |
| Local phase-1 proof (800 steps vs collapsed v1) | cap2 0.01763 -> 0.04024 (2.28x) | cold 0.01874 -> 0.12172 (6.50x), cov@20 1.60% -> 45.41% |
| Phase-2 joint cotrain (step 150, collapsed) | cap2 0.02408 | cold 0.03277 |
| Phase-2 centered 8-aspect ridge | 0.05310 | 0.13391 |
| `v3_init` centered 8-aspect ridge (ref) | 0.05182 | 0.13192 |

Other tracked CPU-verified deltas: closed-form ridge top-4 aspects `[7,6,2,5]` (+25.3 / +60.8 bps); DualGCN 3-hop PPR (+129.5 bps solo, +148.3 / +125.7 bps stacked on `ug1k`); DRPO + Soft-Cap2 (+63.4 bps `bench_p6`); S-DPO (+57.9 / +72.8 bps sticky).

Protocol drift caveat: commit `4370974` tightened the eval allow-mask, shifting absolute `#622b` references from `ug1k` 0.14411 to 0.13116 and `bench_p6` 0.05606 to 0.06075; use matched in-run anchors for comparisons (`docs/V4_FRONTIER_RESEARCH.md`).

## Data scale and throughput

- ~650k audio harvest: 500,268 30 s previews (480.02 GiB, 125 shards) + 148,628/148,675 full-length tracks (99.97%, 612.898 GiB, 116 shards) = 648,896 tracks. The 47 missing full-length tracks are unharvestable (40 FMA: 25 ffprobe-confirmed <45 s, 15 missing from the FMA zip; 7 Jamendo: 6 <45 s, 1 absent from the HF mirror).
- Taste graph: 564,333 users / 154.3M events. V3 extraction: 68,604/68,604 (0 non-finite).
- TPU v6e1 phase-1: 282 ms/step, 99.9% XLA cache hit, 8.34/32 GiB HBM. Harvest: ~35-46 tracks/s, packing ~90 MB/s, shard upload 51.2 MiB/s.

## Status (WIP)

- AudioHSTU-ColBERT v1 suffered query/cone hub collapse; five P0 bugs were fixed (own-history negative poisoning, inverted log-Q, broken MoCo queue, `q_pos` hub shortcut, EncoderV3 step-0 noise).
- Phase-2 joint cotrain still drifted into mean-shift cone collapse by step 90-150 (collapse guard failed closed), while its centered 8-aspect ridge beat `v3_init` on both suites.
- Adversarial gate rounds R1-R3 closed P0/P1 launch blockers (R3: GO, 2026-12-25). TPU v6e1 v3 run with corrected log-Q, uniform negatives, and cross-user uniformity is in prep.

## Architecture and eval methodology

- **Labels**: ACT-R base-level activation `B = ln sum_k (t - t_k)^-d`, 30m session splits, in-album hard negatives (<= 1 play vs >= 5 play sibling).
- **Audio**: 3 structural 15 s sections (`early`, `peak`, `late`) via frozen OMAR-RQ (24-layer conformer, 3 depth groups) and MuQ-MuLan.
- **Models**: `EncoderV3` (8 acoustic aspects, ZCA whitening) co-trained with `AudioHSTU-ColBERT` (sequential encoder + MaxSim late interaction).
- **Zero leakage**: disjoint train-fold fitting, 100% test-track exclusion masks, `assert_zero_leakage` + placebo/null + dead-grad gates. 1k-user suites use `transductive_z_tgt_used=False`, `final_test_touched=False`, exact split-matched API seeds, tie-grouped PR-AUC, seeded random zero-tie-breaking, disjoint external-ListenBrainz IPS weights, and a strict 5-fold 0-play-artist audit (5,000 user-folds; cold NDCG@20 0.0846 [0.0812, 0.0878], ROC-AUC 0.8343 [0.8327, 0.8360]).
- **Caveats**: 1k-user comparisons are single-round offline evals; commercial APIs use proprietary global graphs and are not audio-inductive; 4T S2w2 and EigenRhythm are 100% audio-inductive. `bench_p6` uses cap=2 for inductive models; `ug1k` cap=2 is a no-op because every artist has at most 2 catalog tracks. The 4-panel summary chart is an earlier Stage-2 W2A snapshot; use the full-battery tables above for current numbers.

Layout: `src/eigenrhythm/{audio,audio_hstu,bench,data,encoder_v1,encoder_v2,encoder_v3,harvest,ingest,model,stage2_v4,taste_xfmr,v4,v5}/`, `scripts/`, `tests/`, `docs/`.

## Setup & Verify

Requires Python >= 3.12, < 3.14 and `uv`.

```sh
uv sync --extra dev                   # core + pytest + ruff (CPU torch)
uv sync --extra dev --extra encoders  # + OMAR-RQ / MuQ-MuLan
cp config.example.toml config.toml

scripts/run_invariant_gate.sh         # lint + ML invariant gate (<30s CPU)
.venv/bin/ruff check --select F,E9 src tests scripts
PYTHONPATH=src .venv/bin/python -m pytest -q
```

Docs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/EVAL.md](docs/EVAL.md) | [docs/SPEC_731_V3_HSTU.md](docs/SPEC_731_V3_HSTU.md) | [docs/BENCHMARK_P6.md](docs/BENCHMARK_P6.md) | [docs/BENCHMARK_UNDERGROUND_1K.md](docs/BENCHMARK_UNDERGROUND_1K.md) | [docs/ML_SILENT_BUG_AUDIT.md](docs/ML_SILENT_BUG_AUDIT.md)

## License

MIT ([LICENSE](LICENSE)). Encoder weights: OMAR-RQ CC BY-NC-SA 4.0, MuQ-MuLan CC BY-NC 4.0.
