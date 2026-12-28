# eigenrhythm

audio-first music taste representation learning and retrieval. eigenrhythm learns taste from
listening behavior (plays, skips, sessions) and raw audio, and retrieves unheard tracks across
large underground catalogs. this repo is the research codebase: frozen multi-depth audio
encoders, sequential taste models, zero-leakage eval harnesses, and the data packers that feed
them. work in progress.

## goals

- labels from listening, not hoarding: plays and skips drive the taste model. ACT-R base-level
  activation `B = ln sum_k (t - t_k)^-d` on an active-listening clock, 30 minute session splits,
  and in-album hard negatives (a track with <= 1 play sharing an album with a >= 5 play sibling).
- audio computed once: 3 structural 15 s sections per track (`early`, `peak`, `late`) embedded
  with frozen multi-depth encoders: OMAR-RQ (24-layer conformer pooled into three depth groups:
  timbre, rhythm/harmony, structure) and MuQ-MuLan (joint audio-text space).
- frontier sequence modeling: EncoderV3 (8 acoustic aspects, ZCA whitening) co-trained with
  AudioHSTU-ColBERT (HSTU sequential encoder plus MaxSim late interaction) from a frozen anchor
  checkpoint.
- zero leakage by construction: scalers, whitening, calibrators, and thresholds fit strictly on
  disjoint train folds; eval allow-masks exclude 100% of test tracks; hard gates
  (`assert_zero_leakage`, placebo/null, dead-grad and codebook-utilization health) must pass
  before any result is logged.

## verified results

all numbers are zero-leakage offline evals on two held-out suites, `bench_p6` and `ug1k`
(1,000-user underground cold-start suite), NDCG@20 unless noted. base reference is the `#622b`
encoder (234.8M params): `bench_p6` 5-head P0-1 `0.05606`, `ug1k` `0.14411`.

| checkpoint / mechanism | bench_p6 | ug1k |
|---|---|---|
| `#622b` base encoder, 5-head P0-1 | 0.05606 | 0.14411 |
| `v3_init_from_622b` trunk parity | 0.05655 | 0.14448 |
| AudioHSTU phase-1 best (step 3500, allow-only P0-1 ZCA) | 0.03535 cap2 (eval-refit) | 0.10906 (auc 0.79934, cov@20 33.61%) |
| local phase-1 proof, 800 steps, vs collapsed v1 | cap2 0.01763 -> 0.04024 (2.28x) | cold 0.01874 -> 0.12172 (6.50x), auc 0.60557 -> 0.80583, cov@20 1.60% -> 45.41% |
| phase-2 joint cotrain (step 150, collapsed) | cap2 0.02408 | cold 0.03277 |
| phase-2 centered 8-aspect ridge | 0.05310 | 0.13391 |
| `v3_init` centered 8-aspect ridge (reference) | 0.05182 | 0.13192 |

additional CPU-verified mechanism wins, as recorded in tracked history: closed-form ridge top-4
aspects `[7,6,2,5]` (+25.3 / +60.8 bps); DualGCN 3-hop PPR distillation (+129.5 bps solo,
+148.3 / +125.7 bps stacked on ug1k); DRPO + Soft-Cap2 (+63.4 bps bench_p6); S-DPO
(+57.9 / +72.8 bps sticky).

data scale: mega taste graph 564,333 clean users / 154.3M events; wave0 preview corpus 500,268
tracks (125 shards, 480.02 GiB); full-length audio 148,628 / 148,675 tracks (99.97%, 116 shards,
612.898 GiB); raw taste lake 276.73 GB. V3 extraction: 68,604 / 68,604 items, 0 non-finite.

measured throughput: TPU v6e1 phase-1 282 ms/step (338 ms/step in the earlier run), 99.9% XLA
cache hit, 8.34 GiB peak HBM of 32 GiB; full-length audio harvest sustained ~35-46 tracks/s with
packing up to ~90 MB/s; resumable shard upload measured at 51.2 MiB/s (3.4x over baseline).

## status (WIP)

- known open problem: AudioHSTU-ColBERT v1 failed cold-start retrieval through query/cone hub
  collapse despite lower val loss. five P0 root causes were found and fixed: own-history negative
  poisoning, an inverted log-Q proposal over uniform negatives, a broken MoCo aspect queue
  (0/512 valid entries), a `q_pos` global hub shortcut with aspect death, and EncoderV3 step-0
  residual noise. v2 phase-1 is healthy (table above), but phase-2 joint cotrain drifted into
  mean-shift cone collapse by step 90-150 and the collapse guard correctly failed closed; the
  centered 8-aspect ridge on the same checkpoint still beats `v3_init` on both suites, so the
  acoustic trunk keeps improving where the sequential head collapsed.
- the R1-R3 adversarial gate rounds closed all P0/P1 launch blockers on master (R3 verdict: GO,
  CPU-only 6-plane fresh-eyes verification, 2026-12-25). the next TPU v6e1 run (v3) is being
  prepared with corrected-logq, uniform negatives, and cross-user uniformity losses, while
  AudioHSTU P0 knobs and streaming shard glue land on master.

## layout

```
src/eigenrhythm/
  audio/         chunk cutting, quality checks, frozen-encoder embedding
  audio_hstu/    AudioHSTU-ColBERT model, losses, config
  bench/         eval harness, hard gates, corpora, bench_p6 / ug1k suites
  encoder_v1/    two-tier foundation audio encoder, distillation, onnx export
  encoder_v2/    stage-1 geometry + stage-2 taste-cf distillation encoder
  encoder_v3/    8-aspect encoder with ZCA whitening and aspect adapters
  data/          zero-leakage blocklist, zstd shard io
  harvest/       graph and history discovery, preview resolvers, leakage gate
  ingest/        library scan, listening-history imports, play matching
  model/         perceiver MIL, setrank reranker, whitening, bandit, train/eval
  stage2_v4/     cap-aware rerank, oof features, posterior calibration
  taste_xfmr/    TasteXformer: dpo/drpo/s-dpo, parattt, gradcache cotrain
  v4/, v5/       frontier mechanism experiments (signed cf, semco, dualgcn ppr, craft zca)
scripts/         training, eval, and harvest workers; invariant gate
tests/           pytest unit, parity, adversarial mutant, and ML invariant suites
docs/            design, benchmark, and audit reports
```

## setup

requires python >= 3.12, < 3.14 and `uv`. CPU torch is the default; CUDA/ROCm/MPS wheels can be
installed per `pyproject.toml`.

```bash
uv sync --extra dev                  # core + pytest + ruff (CPU torch)
uv sync --extra dev --extra encoders # + OMAR-RQ / MuQ-MuLan frozen encoders
cp config.example.toml config.toml   # all knobs live here; secrets only via *_file keys
```

verify before any ML change:

```bash
scripts/run_invariant_gate.sh                                   # lint + ML invariant gate (<30s CPU)
.venv/bin/ruff check --select F,E9 src tests scripts
PYTHONPATH=src .venv/bin/python -m pytest -q
```

key docs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (design and data flow),
[docs/EVAL.md](docs/EVAL.md) (chronological and unseen-artist protocol),
[docs/SPEC_731_V3_HSTU.md](docs/SPEC_731_V3_HSTU.md) (EncoderV3 + AudioHSTU spec),
[docs/BENCHMARK_P6.md](docs/BENCHMARK_P6.md) and
[docs/BENCHMARK_UNDERGROUND_1K.md](docs/BENCHMARK_UNDERGROUND_1K.md) (suite reports),
[docs/ML_SILENT_BUG_AUDIT.md](docs/ML_SILENT_BUG_AUDIT.md) (silent ML bug catalog).

## license

MIT ([LICENSE](LICENSE)). runtime encoder weights keep their own licenses (OMAR-RQ CC BY-NC-SA 4.0,
MuQ-MuLan CC BY-NC 4.0).
