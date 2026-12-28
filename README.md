# eigenrhythm

Audio-first music taste representation learning and cold-start retrieval. Learns from listening behavior (ACT-R activation, skips, sessions) and frozen multi-depth audio embeddings (OMAR-RQ, MuQ-MuLan) with strict zero-leakage eval gates. WIP.

## Verified Results

Zero-leakage offline evals on held-out `bench_p6` and `ug1k` (1,000-user underground cold-start suite), NDCG@20 unless noted. Base reference `#622b` (234.8M params): `bench_p6` 0.05606, `ug1k` 0.14411.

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

Scale & throughput: taste graph 564,333 users / 154.3M events; wave0 previews 500,268 tracks (480.02 GiB, 125 shards); full audio 148,628/148,675 tracks (99.97%, 612.898 GiB, 116 shards); V3 extraction 68,604/68,604 (0 non-finite). TPU v6e1 phase-1: 282 ms/step, 99.9% XLA cache hit, 8.34/32 GiB HBM. Harvest: ~35-46 tracks/s, packing ~90 MB/s, shard upload 51.2 MiB/s.

## Status (WIP)

- AudioHSTU-ColBERT v1 suffered query/cone hub collapse; five P0 bugs were fixed (own-history negative poisoning, inverted log-Q, broken MoCo queue, `q_pos` hub shortcut, EncoderV3 step-0 noise).
- Phase-2 joint cotrain still drifted into mean-shift cone collapse by step 90-150 (collapse guard failed closed), while its centered 8-aspect ridge beat `v3_init` on both suites.
- Adversarial gate rounds R1-R3 closed P0/P1 launch blockers (R3: GO, 2026-12-25). TPU v6e1 v3 run with corrected log-Q, uniform negatives, and cross-user uniformity is in prep.

## Architecture

- **Labels**: ACT-R base-level activation `B = ln sum_k (t - t_k)^-d`, 30m session splits, in-album hard negatives (<= 1 play vs >= 5 play sibling).
- **Audio**: 3 structural 15 s sections (`early`, `peak`, `late`) via frozen OMAR-RQ (24-layer conformer, 3 depth groups) and MuQ-MuLan.
- **Models**: `EncoderV3` (8 acoustic aspects, ZCA whitening) co-trained with `AudioHSTU-ColBERT` (sequential encoder + MaxSim late interaction).
- **Zero leakage**: disjoint train-fold fitting, 100% test-track exclusion masks, `assert_zero_leakage` + placebo/null + dead-grad gates.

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
