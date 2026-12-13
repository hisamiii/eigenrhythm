# AGENTS.md - music-discovery (eigenrhythm)

Local-first standalone audio music discovery engine (`src/eigenrhythm`).

## Directory Map
- `src/eigenrhythm/`: CLI (`cli.py`), config (`config.py`), DB (`db.py`), device (`device.py`), fetch/find/sync.
  - `audio/`: chunks, quality, OMAR-RQ/MuQ-MuLan embedding, Colab bulk/DoRA helpers.
  - `bench/`: frozen `eval_harness.py` (with hard gates), corpora, baselines, fast eval, charts.
  - `encoder_v1/`: standalone two-tier foundation audio encoder, distillation, ONNX export.
  - `harvest/`: graph/history discovery, ListenBrainz CF, resolvers, `slskd`.
  - `ingest/`: library scan + Last.fm, ListenBrainz, Spotify, Takeout, Quod Libet, CSV lists.
  - `model/`: Perceiver MIL, SetRank/reranker, whitening, diagnostics, bandit, train, eval.
  - `server/`: FastAPI HTTP API + OpenSubsonic (`/rest/*`).
- `tests/`: pytest unit, parity, and ML invariant guardrail suites.
- `scripts/`: Poweramp pull-sync (`sync_picks.sh`).
- `docs/`: design, eval, and audit docs (do not move/delete files in `docs/`).
- `data/`, `config.toml`: personal data and caches (gitignored).

## Venvs & Verify Commands
- `.venv`: CPU PyTorch + `pytest` + `ruff` (unit tests, lint, CPU benchmarks).
- `.venv-rocm`: AMD ROCm PyTorch for local Radeon 8060S (`gfx1151`) GPU runs only.
- Worktrees reuse main repo venvs at `/home/q/Development/Projects/music-discovery/.venv*`.
- Verify:
  ```bash
  .venv/bin/ruff check --select F,E9 src tests
  PYTHONPATH=src .venv/bin/python -m pytest -q
  ```

## Non-Negotiable ML Invariants
- **Zero leakage**: fit scalers, whitening, fusion, calibrators, and conformal thresholds strictly on disjoint train/val folds, artists, and users; never tune on test users or unseen artists.
- **Read-only datasets**: open `data/library.db` with `mode=ro`; never mutate `data/library.db`, `corpus.sqlite`, or `data/bench_p6/results_*.json`. Write new outputs under `data/<experiment>/`.
- **Feature contract**: `dynamics[:, 8]` = `mix_db`.
- **Eval harness & hard gates**: run all ML experiments via `bench/eval_harness.py` (`fit`/`score`/`latency_ms`) and pass `run_hard_gates(...)` (`assert_zero_leakage`, `assert_depth_variance_flat <= 1.05`, `assert_beats_placebo_and_null`, `assert_neural_health < 5%` dead grads / `> 70%` codebook util) before logging results or killing neural models.
- **Standalone**: zero `seimei` coupling; keep paths/knobs in `config.toml` and secrets in `*_file` keys.
- **Shared Colab**: never run `colab stop --all` or touch `[?]` sessions.
- **HF cache**: `hisamiii/eigenrhythm-cache`.
- **Chart palette**: warm-paper `#faf9f5` background / `#d94e2a` accent.

## Authoritative Docs
- `docs/ARCHITECTURE.md`: package design and data flow.
- `docs/EVAL.md`: chronological and unseen-artist benchmark protocol.
- `docs/ENCODER_V1.md`: two-tier foundation encoder architecture.
- `docs/ML_SILENT_BUG_AUDIT.md`: silent ML bug catalog and teacher extraction pitfalls.
