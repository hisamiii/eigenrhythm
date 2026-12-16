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
- `scripts/`: invariant gate (`run_invariant_gate.sh`), Poweramp pull-sync (`sync_picks.sh`), and training/eval workers.
- `docs/`: design, eval, and audit docs (do not move/delete files in `docs/`).
- `data/`, `config.toml`: personal data and caches (gitignored).

## Venvs & Verify Commands
- `.venv`: CPU PyTorch + `pytest` + `ruff` (unit tests, lint, CPU benchmarks).
- `.venv-rocm`: AMD ROCm PyTorch for local Radeon 8060S (`gfx1151`) GPU runs only.
- Worktrees reuse main repo venvs at `/home/q/Development/Projects/music-discovery/.venv*`.
- Verify:
  ```bash
  scripts/run_invariant_gate.sh
  .venv/bin/ruff check --select F,E9 src tests scripts
  PYTHONPATH=src .venv/bin/python -m pytest -q
  ```

## ML Engineering & Anti-Bug Guardrails (Mandatory)
1. **Single source of truth (zero copy-pasted math/normalizers/blocklists)**: import shared helpers (`textnorm`, `canonicalize_entity_artist_ids`, `external_lb_cf`, `eval_harness`) instead of duplicating logic across scripts or modules.
2. **Adversarial mutant tests required for all ML/eval/loss/packer PRs**: happy-path shape tests are insufficient; every ML, eval, loss, or packer PR must include negative/mutant checks (Gaussian noise -> `AUC ~ 0.50` / `NDCG < 0.015`, `NaN`/`Inf` -> fail closed never `AUC=1.0` or `PASS`, `policy == ref` under `train()` -> `KL == 0.0`, shift/trim invariance on audio fingerprints, dead-grad detection).
3. **Real-data read-only (`?mode=ro`) smoke checks**: packers, blocklists, and canonicalizers MUST run a fast smoke probe against a tiny slice of real local `data/` (when present, opened read-only) in addition to synthetic mocks.
4. **Small focused PRs + mandatory read-only adversarial gate**: keep PRs tightly scoped (~1-5 files when possible); never merge ML/eval/training/data-prep PRs without a separate read-only adversarial gate `PASS`.
5. **Runtime contract assertions in prod code**: assert finite tensors, actual ID disjointness (never trust cached JSON booleans), and `model.training` parity at runtime; run `scripts/run_invariant_gate.sh` before every commit.

## Non-Negotiable ML Invariants
- **Zero leakage**: fit scalers, whitening, fusion, calibrators, and conformal thresholds strictly on disjoint train/val folds, artists, and users; never tune on test users or unseen artists.
- **Read-only datasets**: open SQLite DBs (`data/library.db`, `corpus.sqlite`) with `?mode=ro` (`mode=ro`); never mutate `data/library.db`, `corpus.sqlite`, or `data/bench_p6/results_*.json`. Write new outputs under `data/<experiment>/`.
- **No recursive grep in `data/`**: never run `grep -rn` inside `data/` (huge binary/tar/sqlite caches).
- **No `rocprofv3`**: never run `rocprofv3` on this machine.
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
