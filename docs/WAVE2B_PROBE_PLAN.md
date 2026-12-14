# EigenRhythm Phase 8 Wave 2B Colab GPU Probe Plan (#573)

**Status:** Ready for immediate post-`#530` launch (locally unit-tested & `--dry-run` verified on CPU)  
**Branch:** `feat/p8-wave2b-probes`  
**Driver / Worker:** `scripts/run_wave2b_colab.py` + `scripts/wave2b_remote_worker.py`  
**HF Cache Target:** `hisamiii/eigenrhythm-cache` (`repo_type="dataset"`, prefix `wave2b_probes/<run_id>/`)  
**Frozen Evaluator:** `src/eigenrhythm/bench/eval_harness.py` (all 4 mandatory pre-leaderboard hard gates)

---

## 1. Anti-Waste Colab Snipe & VM Discipline

Learned directly from `#530` CU waste and idle kernel reaps:

1. **Multi-Round Hard GPU Snipe Priority:** `G4 -> A100:HM -> A100 -> H100` (`A100:HM` maps to `--gpu A100 --high-mem`) across **6 rounds** with stepped backoff (`15s, 30s, 45s, 60s, 90s, 120s`).
2. **Strict `L4` / `T4` Refusal:**
   - `T4` is **permanently forbidden**.
   - `L4` is **refused in all rounds by default** (`--allow-l4-after-rounds 0`) and is **NEVER permitted in round 1** even when `--allow-l4-after-rounds N` (`N >= 1`) is explicitly passed.
3. **Full Tarball Payload, Bootstrap & PID Liveness:**
   - Uploads the complete `src/eigenrhythm` tree + `scripts/wave2b_remote_worker.py` tarball, verifies `import eigenrhythm.bench.eval_harness, wave2b_remote_worker` before launch, securely syncs HF auth token (`~/.cache/huggingface/token` -> `/content/.hf_token`, `chmod 600`, never printed), installs missing Colab deps, and pulls ONLY `hisamiii/eigenrhythm-cache/phase7_v12/*` (skipping the 32.5 GB audio-only `wave3_pack/audio_shards/` tars).
   - Remote launcher writes `/content/worker.pid` and uses an `EXIT` trap so `/content/status` (`OK` or `FAILED: ...`) is guaranteed even on immediate import/OOM crashes. Polling verifies `os.path.isfile('/content/status')` and `os.kill(pid, 0)` so a dead worker aborts polling immediately.
4. **2.5-Minute (`150s`) Kernel Heartbeat & Transient Error Resilience:** Driver sends a `150s` heartbeat and wraps downloads, JSON parsing, HF pushes, execs, and heartbeats so transient network/timeout blips retry cleanly without aborting.
5. **NEVER Stop a Warm VM on Script Exception:** Inside `finally:`, `stop_named_colab_session(cfg, session)` is executed **ONLY** when `completed_cleanly == True` AND `--stop-on-done` was explicitly passed. On any worker error, timeout, or Python exception, the warm sniped VM stays alive for instant `--reuse-session` re-attach without burning CU re-sniping. Teardown NEVER runs `colab stop --all` and NEVER touches `[?]` or foreign sessions.
6. **Incremental HF Cache Push & Zero Live Synthetic Fallback:** Immediately after each probe writes its atomic `probe_<probe_id>.json` verdict, the driver downloads and pushes it to `hisamiii/eigenrhythm-cache/wave2b_probes/<run_id>/<probe_id>/probe_<probe_id>.json`. Live mode (`dry_run=False`) strictly forbids synthetic Gaussian fallback and fails/skips loudly if real data or `>=32 kHz` audio (`A43`) is absent.

---

## 2. Exact Wave 2B Probe Matrix

All teacher/separator probes evaluate frozen embeddings with strictly train-only whiteners (`drop_pc1=True, power=0.50`) and train-only ridge probes across `bench_p6`, `ug1k`, and `MTT` (`MagnaTagATune` official `12/1/3` top-50 split). All `nano` micro-ablations run identical data, identical seed (`7`), and identical `2,000` steps against baseline `EigenRhythmEncoderV1(EncoderV1Config.nano())`.

| Order | Probe ID | Category | Candidates vs Baseline | Eval Benchmarks / Slices | Est. A100 Time |
|---:|---|---|---|---|---:|
| 1 | `A07_mert_v2_clap2_ep_alf` | Teacher Probe | `m-a-p/MERT-v2-30s` + `m-a-p/MERT-v2-FullSong` vs fixed `m-a-p/MERT-v1-330M`; `laion/clap2-large-audioxl-s1B` mid-layers `16,18,20,22` + `NaFlex K=6` + `EP` (`2506.10178`) / `ALF` (`2601.09322`) vs final pooled `CLAP2-L` | `bench_p6` (Pure-Audio NDCG@20 + `electronic`/`jazz` AUC), `ug1k`, `MTT` top-50 ROC-AUC | ~25 min |
| 2 | `A31_A46_sep_vocal_teachers` | Separator + Vocal/Lyric Probe | **A46:** `SCNet-XL` & `MelRoformer` stereo vocal separation vs `HTDemucs` (`htdemucs_ft`). **A31:** Vocal-gated (`stem_active[:, vocal] > 0.30`) `WEALY` (`openai/whisper-medium` penultimate decoder) + `Qwen/Qwen3-ASR-1.7B` + quick `Cohere Transcribe 2.0` rap/vocal A/B | Isolated lift on `ug1k` `hiphop_rap`, `indie`, `folk`, `metal`, overall `ug1k 41-500`, `bench_p6` (`hiphop_rnb`, `electronic`), `MTT`, plus instrumental guard (`electronic`, `jazz`) | ~35 min |
| 3 | `A12_looped_conformer_loopcd` | 2k-Step `nano` Ablation | Middle-Block Looped Conformer (`2` entry + `3` weight-shared core x `T=2` w/ rank-8 loop LoRA + `2` exit = `10` eff. layers) + `LoopCD` (`T=2`) inductive projector vs baseline `nano` (`10` unshared layers) | Wall-clock ratio, param ratio, held-out val cosine (`MuLan`/`CF`/`CLAP2`), `MTT` & `bench_p6` probe delta | ~25 min |
| 4 | `A15_attnres_diffv2_mamba3` | 2k-Step `nano` Ablation | Independent ablations vs baseline `nano`: (a) `Block AttnRes` (`2603.15031`, 5 blocks of 2L), (b) `DIFF V2` noise-cancelling RoPE attention, (c) `Mamba-3` complex-oscillator MIMO SSM (`2603.15569`, chunk-parallel fallback or graceful `skip` with `--strict-mamba-kernel` if `mamba_ssm` CUDA kernel absent) | Wall-clock ratio, held-out val cosine, `MTT` & `bench_p6` probe delta | ~45 min |
| 5 | `A43_32khz_dualres_stft` | 2k-Step `nano` Ablation | `DualResStereo32kFrontend` (`32 kHz`, `n_fft=512` + `4096`, `16`-band `ILD`/`ICC_cos`/`IPD_sin`, `avg_pool2d` HPSS, K-weighted LUFS, strict mono-safe per-branch norms) vs `24 kHz` `StereoMultiResFrontend` baseline `nano` | Wall-clock ratio, held-out val cosine, `MTT`/`p6` probe delta, hard mono-safety check (`stereo` vs folded-mono `mid_mel`+`cqt` cos `>= 0.999` & zero spatial leak) | ~25 min |
| 6 | `A47_5x12s_aggnet` | 2k-Step `nano` Ablation | `5x12s` multi-crop + factorized `AggNet` (`z_core` position-invariant bag + coverage-gated `alpha(cov) * z_arc`) vs `1x30s` single-crop baseline `nano` | Wall-clock ratio, held-out val cosine, `MTT`/`p6` probe delta, hard `z_core` preview-vs-full domain-leakage gate (`ROC-AUC <= 0.58`) | ~30 min |

**Total Estimated Budget (Full Wave 2B on A100/G4):** `~3.0 - 3.5 hours` (`~18 - 40 CU` depending on `G4` vs `A100` vs `H100`).

---

## 3. Mandatory Hard Gates & Promote / Kill Thresholds

Every probe MUST pass all applicable `eval_harness.py` gates before a `promote` verdict is allowed; any gate breach emits an explicit `kill` verdict with the violation logged in JSON:

1. **Gate 1 (`assert_zero_leakage`, `atol <= 1e-5`):** Perturbing held-out artists/tracks/users produces zero change in train-fitted whiteners, scalers, and ridge probes.
2. **Gate 2 (`assert_depth_variance_flat`, `ratio <= 1.05`):** Unseen-pool `std(score[d>=16]) / std(score[d==0]) <= 1.05` on multi-artist catalogs.
3. **Gate 3 (`assert_beats_placebo_and_null`):** Candidate must strictly beat baseline, `param=0` placebo, and label-shuffle null control by at least the probe's minimum delta.
4. **Gate 4 (`assert_neural_health`, `< 5%` dead grads):** Every neural module (`EP`, `ALF`, `A12`, `A15`, `A43`, `A47`, baseline `nano`) must have `< 5%` zero/unconnected gradients and zero non-finite gradients on backward.

### Explicit Promote / Kill Rules

| Probe ID | Promote Condition (ALL Hard Gates Must Pass) | Kill Condition |
|---|---|---|
| `A07_mert_v2_clap2_ep_alf` | `MERT-v2`: `p6` Pure-Audio NDCG@20 `>= +0.005` OR `electronic`/`jazz` AUC `>= +0.010` OR `MTT` ROC-AUC `>= +0.005`. `CLAP2-L` mid/`NaFlex`+`EP`/`ALF`: `p6` or `ug1k` NDCG@20 `>= +0.004` OR `MTT` ROC-AUC `>= +0.004`. | Fails Gate 1/2/3/4 OR below all lift thresholds. |
| `A31_A46_sep_vocal_teachers` | **A46:** Lower vocal bleed than `HTDemucs` AND throughput `<= 1.50x` AND (`p6` `electronic` AUC `>= +0.005` OR `ug1k` NDCG@20 `>= +0.004`). **A31:** (`ug1k` `hiphop_rap` `>= +0.008` OR `ug1k 41-500` `>= +0.005` OR `p6` `hiphop_rnb` `>= +0.010`) AND worst instrumental genre (`electronic`, `jazz`) delta `>= -0.002`. | Fails Gate 1/3 OR regresses instrumental genres `< -0.002` OR `> 1.50x` separator slowdown. |
| `A12_looped_conformer_loopcd` | (`val_cos >= +0.005` OR `MTT` AUC `>= +0.004` OR `p6` NDCG@20 `>= +0.004`) AND `wall_ratio <= 1.15x` AND passes Gate 1/3/4. | Fails any gate or exceeds `1.15x` wall-clock without clearing lift threshold. |
| `A15_attnres_diffv2_mamba3` | Per variant (`block_attnres`, `diff_v2`, `mamba3`): (`val_cos >= +0.004` OR `MTT`/`p6` `>= +0.004`) AND `wall_ratio <= 1.25x`. (`mamba3` emits `skip` under `--strict-mamba-kernel` if CUDA kernel absent.) | Fails gate or exceeds `1.25x` latency budget. |
| `A43_32khz_dualres_stft` | (`val_cos >= +0.004` OR `MTT`/`p6` `>= +0.004`) AND `mono_mid_and_energy_cos >= 0.999` AND `mono_spatial_max == 0.0` AND `wall_ratio <= 1.25x` (on `>=32 kHz` source audio; auto-skips if pack is `<=24 kHz` like `wave3_pack`). | Any mono-vs-stereo feature shift (`cos < 0.999` or non-zero spatial leak) OR insufficient lift. |
| `A47_5x12s_aggnet` | (`val_cos >= +0.004` OR `p6` NDCG@20 `>= +0.005` OR `MTT` `>= +0.004`) AND `wall_ratio <= 2.80x` AND `z_core` preview-vs-full `domain_leak_auc <= 0.58` (crops strictly within actual `<=30s` track length). | `z_core` leaks preview vs full (`AUC > 0.58`), `wall_ratio > 2.80x`, OR insufficient lift. |

---

## 4. HF Cache & Checkpoint Paths

### Input Packs (`hisamiii/eigenrhythm-cache`, `repo_type="dataset"`)
- `phase7_v12/local_pack/bench_teachers_core.npz`, `bench_omar_temporal.npy`, `bench_omar_stems.npy`, `stage2_cf_targets.npz` (`#530` teacher-labeled `bench_p6` store)
- `phase7_v12/fma_teachers/*.npy` + `phase7_v12/whiteners_v12.npz` (pre-whitened Stage-1 teacher arrays)
- `phase7_v12/shards/*.tar` (teacher-bearing `.tar` shards containing paired audio + `.npz` teachers; audio-only `wave3_pack/audio_shards/*.tar` are strictly excluded from distillation!)

### Upstream Teacher & Separator Checkpoints (Read-Only Pull on Colab)
- `A07`: `m-a-p/MERT-v2-30s`, `m-a-p/MERT-v2-FullSong`, `m-a-p/MERT-v1-330M`, `laion/clap2-large-audioxl-s1B`
- `A46`: `htdemucs_ft`, `SCNet-XL`, `Mel-Band-Roformer`
- `A31`: `openai/whisper-medium` (`WEALY` penultimate decoder), `Qwen/Qwen3-ASR-1.7B`, `CohereLabs/cohere-transcribe-2.0` (quick rap/vocal A/B; graceful skip if unavailable)

### Output Cache Layout (`hisamiii/eigenrhythm-cache/wave2b_probes/`)
```text
wave2b_probes/
  <run_id>/
    A07_mert_v2_clap2_ep_alf/probe_A07_mert_v2_clap2_ep_alf.json
    A31_A46_sep_vocal_teachers/probe_A31_A46_sep_vocal_teachers.json
    A12_looped_conformer_loopcd/probe_A12_looped_conformer_loopcd.json
    A15_attnres_diffv2_mamba3/probe_A15_attnres_diffv2_mamba3.json
    A43_32khz_dualres_stft/probe_A43_32khz_dualres_stft.json
    A47_5x12s_aggnet/probe_A47_5x12s_aggnet.json
    summary/wave2b_summary.json
```

---

## 5. Exact Launch Commands

### 5.1 Local CPU Pre-Flight `--dry-run` (Zero Colab, Zero HF, `<15s`)
```bash
PYTHONPATH=src .venv/bin/python scripts/run_wave2b_colab.py \
  --dry-run \
  --out-dir data/wave2b_probes/dry_run_smoke
```

### 5.2 Immediate Post-`#530` Colab Launch (Warm VM Preserved on Error, Incremental HF Push)
```bash
PYTHONPATH=src .venv/bin/python scripts/run_wave2b_colab.py \
  --session eigenrhythm-wave2b \
  --gpus G4,A100:HM,A100,H100 \
  --rounds 6 \
  --allow-l4-after-rounds 0 \
  --heartbeat-s 150 \
  --steps 2000 \
  --seed 7 \
  --run-id wave2b_post530_v1 \
  --out-dir data/wave2b_probes/wave2b_post530_v1
```

### 5.3 Clean Auto-Teardown Run (Stops ONLY `eigenrhythm-wave2b` on `OK`, Still Never Stops on Error)
```bash
PYTHONPATH=src .venv/bin/python scripts/run_wave2b_colab.py \
  --session eigenrhythm-wave2b \
  --run-id wave2b_post530_v1 \
  --stop-on-done
```

### 5.4 Re-Attach to a Warm VM After a Worker Fix (Zero Re-Snipe Delay)
```bash
PYTHONPATH=src .venv/bin/python scripts/run_wave2b_colab.py \
  --session eigenrhythm-wave2b \
  --reuse-session \
  --run-id wave2b_post530_v1 \
  --probes A12_looped_conformer_loopcd,A15_attnres_diffv2_mamba3,A43_32khz_dualres_stft,A47_5x12s_aggnet
```
