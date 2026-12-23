# R1 Grid-Cell Expansion — Preparation Doc

**Date:** 2026-12-23
**Author:** cat2 (catbus mesh), task from nekomata
**Context:** recommendation R1 of `docs/BAYES_OOD_SCALING_ANALYSIS.md` — extend the original 12-cell Chinchilla grid (`data/scaling_grid/scaling_law_bayes_floor.json`) to larger data fractions D to pin the Bayes floor `L_inf` (95% CI currently `[0.0, 12.186]`) and the data exponent `beta` BEFORE any 70% pct_of_bayes_optimal scale-up commit.
**Status:** configs generated and dry-run-tested (CPU-only, 0 CU). **No cell has been fired.** The requested 2x/4x cells are gated on data that does not exist yet (see §3).

---

## 1. Deliverables in this directory

| file | what it is |
|---|---|
| `generate_r1_configs.py` | cell-config generator. Builds cells with the ORIGINAL grid step rule, validates combined-design identifiability (fail closed), emits cells JSON + plan JSON. CPU-only, no Colab/HF calls. |
| `fire_r1.py` | dispatch driver. Reuses the exact Colab machinery + safety invariants of `scripts/run_scaling_grid_colab.py` (snipe priority, foreground keepalive, never `stop --all`, never kill warm VMs, HF token via 0600 file). Defaults to `--dry-run` (0 CU). Enforces gates G1/G2 in code. |
| `r1_requested_2x_4x_cells.json` + `_plan.json` | the 4 cells nekomata requested: 125m+250m at D=212,532 (2x) and D=425,064 (4x). **Gated: pool does not exist yet (§3).** |
| `r1_stageA_1p33x_cells.json` + `_plan.json` | achievable NOW: 125m+250m at D=140,820 (wave-3 + wave-4 union; wave-4 teachers already extracted). |
| `r1_stageB_1p80x_cells.json` + `_plan.json` | achievable after teacher extraction: 125m+250m at D=191,733 (adds the 50,913 verified net-new harvest tracks). |

## 2. Design decisions (why the configs look like this)

1. **Regime consistency.** R1 cells use the original grid's step rule `steps_stage1 = default_steps_full * sqrt(D/106266) * 0.35`, `steps_stage2 = 1000`, `seed = 7`, `drop_ratio = 0.60`, `use_qk_norm`, per-tier batch sizes (256/128). The stock planner cannot express this (it derives steps from `sqrt(data_fraction)` relative to `total_teacher_samples`, which silently changes the regime at fixed D), so `fire_r1.py` renders worker commands directly with explicit `--steps-stage1` / `--max-train-tracks`. Joint refit with the original 12 points is then regime-consistent.
2. **Identifiability is validated on the COMBINED design** (original 12 + R1 cells), not the R1 subset — a standalone 4-cell/2-tier set fails the stock gate (`n_unique_N>=3`, `n_unique_D>=3`, `n_points>=6`). Verified: 12+4 requested → 16 points, dof=11, |corr(logN,logD)|=0.245; 12+2 stageA → 14 points, dof=9, |corr|=0.131. Both pass (<0.70).
3. **No checkpoint collisions.** R1 cells use `hf_ckpt_prefix = wave3_v2_scaling_grid_r1` and `r1_`-prefixed cell ids; original `wave3_v2_scaling_grid/scale_*` subdirs are never touched.
4. **Nested subsets preserved.** `--data-fraction 1.0 --max-train-tracks D` with fixed seed → the worker's seeded permutation gives strict nested subsets across D targets.

## 3. Data availability assessment (ID-level verified 2026-12-23)

Method: distinct `track_id`/`catalog_track_id` sets compared across `data/wave3_dataprep/wave3_audio_manifest.jsonl` (106,000 rows), `data/wave4_expansion/wave4_manifest.jsonl` (34,820 rows), and the decoded `outputs/harvest_731/harvest_731_manifest.jsonl.zst` (225,848 rows; 160,229 `track` + 65,619 `artist_target`).

| source | distinct tracks | overlap with wave-3 pool | net-new vs wave-3 | net-new vs wave-3+wave-4 |
|---|---:|---:|---:|---:|
| wave-3 pool (current grid D=106,266 teacher samples; audio manifest 106,000: 102,174 fma_large + 3,826 mtg_jamendo, 30s opus crops) | 106,000 | — | — | — |
| wave-4 expansion (deezer 18,874 + itunes 3,985 + bandcamp 11,961 previews; **zero-leakage verified**, teachers ALREADY extracted in `data/wave4_v2_teachers/`) | 34,820 | **0** | 34,820 | 34,820 |
| harvest `fma_full_taste_upgrade` | 66,065 | 66,065 (100%) | 0 | 0 |
| harvest `fma_full_open_cc` | 28,088 | 27,969 | 119 | 119 |
| harvest `mtg_jamendo_full_upgrade` | 3,728 | 3,728 (100%) | 0 | 0 |
| harvest `mtg_jamendo_full_new` | 50,794 | 0 | 50,794 | 50,794 |
| harvest `bandcamp_catalog_full_upgrade` | 11,554 | 0 | 11,554 | **0** (all overlap wave-4 bandcamp previews) |
| harvest queued `artist_target` rows (bandcamp MB archive 28,873 / lb_underground 20,299 / deezer pending-CC 16,447) | unresolved (no track ids yet) | — | — | — |

**Verified maximum union pool: 191,733 tracks = 1.80x current D** (106,000 + 34,820 + 50,913).

| D target | multiple | feasible? | gap |
|---|---:|---|---:|
| 140,820 | 1.33x | **YES, now** — wave-4 teachers already extracted; worker flag `--include-wave4` exists | 0 |
| 191,733 | 1.80x | **YES, after teacher extraction** for the 50,913 net-new harvest tracks (50,794 jamendo_full_new + 119 fma_open_cc) | 0 after prep |
| 212,532 | 2.00x | **NOT yet** — short by 20,799 even at max verified union; reachable by resolving part of the 65,619 queued artist_target rows (bandcamp MB-archive 28,873 has MBIDs and alone could close the gap) | 20,799 |
| 425,064 | 4.00x | **NO identified path** — short by 233,331; would need raw_taste-driven (MLHD+ 276.73 GB) matching plus new audio resolvers beyond the current harvest plan | 233,331 |

Other staged data: gdrive `raw_audio_731` = 98,890 tracks (92,119 fma_full — almost entirely overlapping the wave-3 pool; 6,771 jamendo_full — partial download of the 50,794 needed). gdrive `raw_taste` = 276.73 GB (MLHD+ complete, MPD-1M, MusicBrainz dump, MSID-MBID mappings, ListenBrainz feedback) — raw material for resolving the queued rows, not directly countable as pool tracks. Local disk is 99% full (14 GB free): build all packs on Colab/gdrive.

**Consequence for the requested 2x/4x cells:** the configs are generated and ready, but the pool gate (G2) fails closed today (verified 140,820 < 212,532). Recommended firing order: **stage A now → stage B after jamendo teacher extraction → 2x cells only after queue resolution pushes the verified pool past 212,532 → 4x remains NO-GO.**

## 4. Data assembly plan (per stage)

**Stage A (D=140,820, fire first):**
1. Verify on HF (`hisamiii/eigenrhythm-cache`) that the wave-4 pack referenced by `--include-wave4` is complete: `wave4_expansion/wave4_manifest.jsonl`, `wave4_expansion/audio_shards`, `wave4_v2_teachers`, `wave4_blocklist.json` (local copies exist under `data/wave4_expansion/` and `data/wave4_v2_teachers/`).
2. Build the G2 pool manifest = distinct `track_id` present in BOTH the teacher shards and the audio pack after blocklist/clean-mask filtering (snippet in §7). Must be >= 140,820.
3. `fire_r1.py --cells r1_stageA_1p33x_cells.json --pool-manifest <manifest> --dry-run`, inspect, then `--launch` when H100 time is available.

**Stage B (D=191,733, after teacher extraction):**
1. Assemble the R1 harvest pack for the 50,913 net-new tracks (50,794 `mtg_jamendo_full_new` + 119 `fma_full_open_cc`): download audio (MTG-Jamendo full is public; gdrive `raw_audio_731` already has 6,771 jamendo shards staged — complete the rest), transcode to the **wave-3 format policy (30s crops, opus 24 kHz — match `scripts/clean_wave3_data.py`) to avoid a duration confound on the D axis**.
2. Re-run the zero-leakage screen against the CURRENT blocklists (`src/eigenrhythm/data/zero_leakage_blocklist.py`; bench_p6 / ug1k / final_test) — the harvest manifest was screened on 2026-12-21 but blocklists may have moved.
3. Run `scripts/w3_teacher_worker.py` on Colab GPU (`--manifest-jsonl <r1 manifest> --pack-name r1_harvest --hf-audio-prefix <r1 audio prefix>`; shard-size 2000, clip-seconds 15) → uploads `teacher_shard_*.npz` under a new prefix (configs assume `wave3_v2_teachers_r1`).
4. Extend the stage-2 surgical NPZ (gate G4, §6) to cover the new tracks.
5. Upload pack manifest + audio tars + blocklist under the placeholder paths used in the stageB/requested configs (`wave4_expansion/r1_harvest_manifest.jsonl`, `wave4_expansion/r1_audio_shards`, `wave4_expansion/r1_blocklist.json`, teachers `wave3_v2_teachers_r1`) — **or regenerate the configs with the real paths via `--worker-extra-arg`** (the paths in the emitted JSONs are placeholders until the pack exists).
6. Build the G2 pool manifest (must be >= 191,733), dry-run, launch.

**Stage C (D=212,532, conditional):** resolve queued `artist_target` rows (bandcamp MB-archive 28,873 via MBID→audio matching first — cheapest; then lb_underground 20,299 via raw_taste MLHD+ + resolvers; deezer 16,447 pending CC resolve) until the verified pool >= 212,532, then fire the 2x cells from `r1_requested_2x_4x_cells.json` (regenerate with real pack paths). **4x (425,064) stays NO-GO** until a new acquisition program exists.

## 5. How to fire (commands)

```bash
cd /home/q/Development/Projects/music-discovery
PYTHONPATH=src:. .venv/bin/python scripts/scaling_grid_r1_configs/fire_r1.py \
  --cells scripts/scaling_grid_r1_configs/r1_stageA_1p33x_cells.json \
  --pool-manifest <pool_manifest.jsonl> --dry-run     # 0 CU, prints plan + rendered commands
# ... inspect, confirm gates green ...
PYTHONPATH=src:. .venv/bin/python scripts/scaling_grid_r1_configs/fire_r1.py \
  --cells scripts/scaling_grid_r1_configs/r1_stageA_1p33x_cells.json \
  --pool-manifest <pool_manifest.jsonl> --launch      # spends CU; snipes H100 per stock priority
```

Safety invariants preserved from `run_scaling_grid_colab.py`: dry-run default (0 CU); snipe priority `("G4","A100:HM","A100","H100","H100:HM")`, L4 forbidden round 1, T4 always forbidden; foreground `colab exec -s <session> --timeout 0` keepalive with <=60s heartbeats (never nohup); never `colab stop --all`, never touch `[?]` sessions, never kill a warm VM on exception; HF token via 0600 file only. `--stop-on-done` is opt-in and only stops explicitly named `eigenrhythm-r1-scale-w*` sessions after clean completion.

## 6. Expected runtime (ESTIMATES, unverified for R1 pool sizes)

Basis: per-tier stage-1 s/step measured on the original H100 grid (125m ≈ 0.172 s/step, 250m ≈ 0.159 s/step) + 15% large-pool loading allowance; stage-2 ≈ original per-tier walls (~125-204 s per cell at 1,000 steps).

| cell | D | steps_s1 | est stage1 | est stage2 | est PFLOPs |
|---|---:|---:|---:|---:|---:|
| r1_125m_d140820 | 140,820 | 4,041 | ~13.5 min | ~3 min | 80.3 |
| r1_250m_d140820 | 140,820 | 4,835 | ~15.6 min | ~2.5 min | 108.3 |
| r1_125m_d191733 | 191,733 | 4,696 | ~15.7 min | ~3 min | 93.3 |
| r1_250m_d191733 | 191,733 | 5,635 | ~18.0 min | ~2.5 min | 126.3 |
| r1_125m_d212532 | 212,532 | 4,950 | ~16.5 min | ~3 min | 98.3 |
| r1_250m_d212532 | 212,532 | 5,940 | ~18.9 min | ~2.5 min | 133.1 |
| r1_125m_d425064 | 425,064 | 7,000 | ~23.4 min | ~3 min | 139.0 |
| r1_250m_d425064 | 425,064 | 8,400 | ~26.7 min | ~2.5 min | 188.2 |

Stage A on 2 parallel H100 workers: **~16-19 min wall**. Requested 4 cells (2x/4x): ~83 min sequential, ~40-45 min on 2 workers. **Dominant prep cost is stage-B teacher extraction** (~51k new tracks through `w3_teacher_worker.py`; the original wave-3 teacher extraction predates this session — budget several H100-hours, UNVERIFIED estimate) plus audio download/transcode. Original 12-cell grid reference: 97.2 min total wall on H100 (~99 CU all-in).

## 7. What we will learn + go/no-go criteria

**Learning:** the joint refit (original 12 + R1 points; 16 points, dof=11 for the requested set) constrains `B*D^-beta` at D beyond the original 106k ceiling, which is what currently leaves `L_inf` unidentified (CI [0.0, 12.186]). Expected outcome: a materially tighter `L_inf`/`beta` CI and a defensible answer to "what D does 70% actually need". Expectation, not guarantee — if the CI remains wide after stage B, add D points at the largest feasible pool rather than scaling N.

**Go/no-go gates (G1/G2 enforced in `fire_r1.py` code; G3-G5 process):**
- **G1 identifiability** — combined design must pass `validate_scaling_grid_identifiability` (enforced; launch aborts otherwise).
- **G2 pool size** — verified teacher-covered, leakage-clean union pool >= max cell D (enforced; launch refuses otherwise; the worker silently caps `--max-train-tracks` at pool size, so this gate is what prevents a silently-wrong D).
- **G3 actual-D recording** — after each run, record each cell's ACTUAL n_train from worker logs and use it (not planned D) in the refit.
- **G4 stage-2 surgical alignment** — the stock surgical NPZ (`wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz`) covers only the wave-3 pool; new wave-4/harvest tracks are unaligned, so stage-2 CF pairs silently cover only the wave-3 subset. This does not affect the pure-audio 0%-CF metric directly, but stage-2 shared-trunk updates are a potential regime confound even for pure audio. **GO requires either extending the surgical NPZ to the new tracks (recommended) or an explicit documented acceptance of the confound.**
- **G5 regime consistency** — steps rule, seed, drop_ratio, qk_norm, batch sizes, and the 30s-crop audio policy must match the original grid (enforced by config; verify in worker logs). Any deviation invalidates joint refit comparability.

**Pool-manifest snippet for G2** (teacher-covered ∩ audio ∩ clean):
```python
import json
ids = set()
for line in open("<audio pack manifest.jsonl>"):
    ids.add(json.loads(line)["track_id"])
# intersect with teacher-shard track_ids (from the HF teacher prefix) and apply
# the clean mask / blocklists, then write one {"track_id": ...} per line.
```

**Refit command (after cells complete, with actual D):**
```bash
PYTHONPATH=src:. .venv/bin/python scripts/fit_scaling_grid_bayes_floor.py \
  --grid-dir <dir with original + R1 cell measurements> \
  --out-json data/scaling_grid/scaling_law_bayes_floor_r1.json
```

## 8. Risks and open items

1. **Placeholder HF paths.** The stageB/requested cells JSONs carry placeholder pack paths (`wave4_expansion/r1_*`, `wave3_v2_teachers_r1`) that do not exist yet. The G2 pool gate prevents accidental firing, but the paths MUST be replaced (regenerate with `--worker-extra-arg`) before any launch.
2. **Duration confound.** Wave-3/wave-4 pools are 30s crops/previews; harvest full-length tracks (45-900s) must be cropped to the wave-3 policy or the D axis conflates track count with track duration.
3. **Teacher coverage gaps.** Pool size must be counted on teacher-covered tracks, not audio manifests (the grid's D0=106,266 teacher samples vs 106,000 audio rows shows these differ slightly).
4. **Stage-2 alignment (G4)** — see above; needs a decision from nekomata if extending the surgical NPZ is too costly.
5. **Local disk 99% full** — all pack building on Colab/gdrive.
6. **Untested path.** The `--launch` dispatch path is wired to the stock machinery but has not been executed (0 CU spent); dry-run rendering, gates, and identifiability are tested. First launch should be stage A (smallest, cheapest) as a shakeout.
7. **cat3 HOLD order.** cat3 reported a HOLD on bundle builds pending the wave0 mega repack (2026-12-23); coordinate R1 pack building with cat3 so the repack and the R1 harvest pack do not collide on the same source data.
