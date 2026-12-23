# Pre-existing Test Failure Triage (master @ 93aa3b2)

- Author: cat1, 2026-12-23, CPU-only
- Requested by: nekomata (merge-gate noise cleanup)
- Method: every failure reproduced on the worktree branch AND re-run on clean master (main repo, unmodified src) to confirm pre-existence; error signatures captured with `--tb=line`; code under test read for root-cause categorization.
- Important context: the observation window (11:23-11:46) **postdates the wave0 shards repack (~11:22)** and a **torch reinstall (/tmp/torch_install.log, 11:41)**. Failures in tests that read real artifacts may be repack-induced data drift rather than long-standing drift; numerical-parity failures may be torch-version drift. Categories below flag this where relevant.

## Summary table

| # | Test | Signature | Category | Severity | Confidence |
|---|------|-----------|----------|----------|------------|
| 1 | test_encoder_v2.py::test_v21_legacy_checkpoint_strict_load_and_parity | RuntimeError loading state_dict (strict) from local `data/wave3_v2_checkpoints/stage2_final.pt` | data-drift (stale local checkpoint vs current model code) | low | high |
| 2 | test_eval_fast_arch.py::test_ug1k_evaluate_multi_cap_parity_and_mutants[True] | fast-vs-ref metric parity diff 1.1e-4 > atol 1e-6 (ug1k mrr.mean) | code-bug or environment (numerical); needs owner dig | medium | medium |
| 3 | test_eval_fast_arch.py::test_phase6g_tune_splice_alpha_and_full_radio_parity | selected alpha 0.35 vs ref 0.65 (argmax flip) | code-bug or environment (numerical near-tie argmax flip) | medium | medium |
| 4 | test_eval_fast_arch.py::test_batched_tune_splice_alpha_adversarial_edge_cases | batched vs ref tune mismatch (0.9 vs 0.35) | code-bug or environment | medium | medium |
| 5 | test_flop_opt.py::test_shared_cand_pool_and_k_causal_zero_leakage | causal target 48 not in hist_item_idx | code-bug or test-data drift | medium | medium |
| 6 | test_flop_opt.py::test_cautious_wd_exact_sign_and_momentum_mutant | allclose fails on pure synthetic SGD/AdamW cautious-WD math | code-bug or environment (torch optimizer internals) | medium | medium-high |
| 7 | test_flop_opt.py::test_moco_log_q_skip_mask_nondiag_pos_and_live_dup_scrub | shape (4,26) != expected (4,28) | code-bug (queue/live-pool sizing changed) | medium | medium-high |
| 8-10 | test_parattt_tastexfmr_wire.py::test_strict_zero_leakage_causality[3 params] | hist_ctx changes by 2.81 when is_skip_proxy flipped everywhere | **code-bug (potential real label leakage) or stale test premise** | **high** | medium |
| 11 | test_parattt_tastexfmr_wire.py::test_warm_start_from_wave0_state_dict_and_full_grad_flow | step-0 branch-0 weight 0.8175, expected ~1.0 | data-drift (wave0 repack 11:22) or code-bug | medium | medium |
| 12 | test_phase2.py::test_slskd_peer_neighbor_harvester_mocked | parsed artist '01 ArtistZ' vs expected 'ArtistZ' | code-bug (track-number prefix not stripped) or test drift | low-medium | medium-high |
| 13 | test_phase8_wave2.py::test_w1_bug1_cf_dropout_masks_all_cf_proxies | 'post_t_stat_z' missing from WAVE1_CF_FEATURE_INDICES | code-bug (feature registry not updated) or stale test | low-medium | high |
| 14 | test_s1_geometry_clap2l.py::test_cross_head_vicreg_decorrelation_and_variance_floor | margin assertions fail (0.0749 vs 0.575; 0.0352 vs 0.103) | environment (numerical drift) or code-bug | medium | low-medium |
| 15 | test_step1_causal22k.py::test_step2_aux_regularizers_mutants_and_grad_flow | (signature not captured; re-run needed) | uncategorized | medium | low |
| 16 | test_wave4_harvest.py::test_zero_leakage_blocklist_mutants_and_fail_closed | block_reason("X-Coast") returns None with "coast" blocked | **code-bug: real leakage-gate weakness (separator tokenization)** | **high** | high |

## Cross-cutting environment notes

- `/tmp/torch_install.log` (mtime 11:41) shows a **torch reinstall during the observation window** by another session. Numerical-parity failures (#2-#4, #6, #14) are prime torch-version-drift candidates; re-run them on a pinned torch before concluding code-bug.
- The **wave0 shards repack (~11:22)** changed real artifacts mid-window. Tests reading real wave0 artifacts (#11, and the real-shard loader test in test_731_v3_hstu.py which currently passes) may fail from repack-induced data drift rather than long-standing drift. My earlier "pre-existing on master" verification ran post-repack, so it confirms pre-existence *in the current environment*, not necessarily before the repack.

## Detailed notes and recommended actions

### #1 encoder_v2 legacy checkpoint (data-drift, low)
`load_state_dict(strict=True)` fails on the local `stage2_final.pt`. The checkpoint predates a config/architecture change. Action: re-save the legacy checkpoint with current code, or convert the test to skip-with-reason when the artifact is stale. No production impact.

### #2-#4 eval_fast_arch parity failures (medium, needs owner dig)
All three are fast-path vs reference-path parity checks in splice-alpha tuning / ug1k metrics. Signatures: metric diff 1.1e-4 (larger than float32 noise), and argmax flips (0.35 vs 0.65; 0.9 vs 0.35) consistent with near-tie selection amplified by small numeric differences. Action: (1) re-run on the pinned torch to exclude environment drift; (2) if they persist, diff the fast vs reference implementations — a real algorithmic divergence here directly affects eval metric trust, so treat as the top code-bug candidate after #8-#10 and #16.

### #5-#7 flop_opt (medium)
- #5: causal target outside visible history violates the "0 extra encoder FLOPs" invariant — if real, it is a perf/leakage regression in causal target sampling; if the test's synthetic batch no longer satisfies sampler preconditions, it is test drift. Owner dig.
- #6: pure synthetic optimizer math (no data) — isolates to `apply_cautious_weight_decay_from_update` / `convert_param_groups_to_cautious_wd` behavior or torch optimizer internals. Re-run on pinned torch first.
- #7: MoCo queue augmented shape (4,26) vs expected (4,28) — queue-valid count or live-pool sizing changed; check `trainer._moco_queue_valid` logic. Owner dig.

### #8-#10 parattt strict_zero_leakage_causality (HIGH — verify first)
The test asserts `encode_history_causal` is invariant to flipping `is_skip_proxy` at all positions ("ParaTTT never reads is_skip_proxy"). It now changes hist_ctx by 2.81. Code fact: `encode_history_causal` (src/eigenrhythm/taste_xfmr/model.py:2918-2929) rebuilds `ImplicitEngagement` including `is_skip_proxy=_mf_tail(hist_engagement.is_skip_proxy)` — the field is now threaded into the history path. Two possibilities: (a) someone added is_skip_proxy as a legitimately causal-masked feature and the test premise is stale (test drift — update the test to flip only fields the model must not read, or assert invariance under the same _mf_tail masking); (b) is_skip_proxy is consumed **unshifted** by a tokenizer — that is a real label-leakage bug (current-event outcome feature used to encode the current event). **Action: owner must verify which; if (b), treat as a training-leakage incident.** The test is doing exactly its job either way.

### #11 parattt warm_start (medium)
Step-0 branch-0 weight 0.8175 vs expected ~1.0. If the test loads real wave0 artifacts, the 11:22 repack is the prime suspect (data-drift); otherwise the branch-weight init changed (code-bug). Owner dig; check whether the test reads outputs/wave0_multi_source_mega.

### #12 phase2 slskd mock (low-medium)
Parsed artist retains a '01 ' track-number prefix ('01 ArtistZ' vs 'ArtistZ'). Synthetic mock, so: parser regression (code-bug) or changed mock format (test drift). Action: check the slskd peer-neighbor parser's track-number stripping; low production severity (harvest parsing).

### #13 phase8_wave2 CF proxy registry (low-medium)
`post_t_stat_z` missing from `WAVE1_CF_FEATURE_INDICES` — registry not updated when the feature was added/renamed, or the test expects a removed feature. Action: sync the registry or update the test; low severity.

### #14 s1_geometry_clap2l (medium, low confidence)
Margin assertions fail by small amounts (0.0749 vs 0.575; 0.0352 vs 0.103). Numerical-drift candidate (torch reinstall) or real geometry-loss regression. Re-run on pinned torch; if persistent, owner dig into the vicreg decorrelation/variance floor computation.

### #15 step1_causal22k (uncategorized)
Failure signature was not captured in the triage logs (grep window missed it). Action: re-run `tests/test_step1_causal22k.py::test_step2_aux_regularizers_mutants_and_grad_flow` with `--tb=short` and categorize from the signature.

### #16 wave4_harvest separator tokenization (HIGH — real leakage-gate weakness)
**Finding.** `Wave4Blocklist.block_reason("X-Coast", "Boing Trak")` returns None even with `"coast"` in `blocked_artists` (tests/test_wave4_harvest.py:160-162). The sibling mutant `"ChouCho"` vs blocked `"chocho"` IS caught (CJK romaji 2-hop works), so the gap is specifically **separator tokenization**: no code path splits a normalized artist on dash/underscore/slash separators, so `"x-coast"` never yields the token `"coast"`.

**Root cause.** `extract_leakage_artist_tokens` (src/eigenrhythm/textnorm.py:651) collects raw chunks, `split_artists` results, backing-band leads, and `_LEAKAGE_COLLAB_SPLIT_RE` parts — none of which split on `-`/`_`/`/`. `norm_artist`/`norm_artist_nfkd` (textnorm.py:499) fold case/diacritics but do not emit separator-split parts. `block_reason` (src/eigenrhythm/harvest/wave4.py:878) matches tokens by exact set membership against `blocked_artists`, so a dash-prefixed variant of a blocked artist evades the gate. The same extractor feeds `verify_manifest_zero_overlap` and `leakage_gate._extract_row_artist_candidates` (per the comment at wave4.py:930-933), so the weakness spans harvest-time blocking AND manifest verification.

**Impact.** Any blocked artist with a separator-prefixed variant in the wild (side projects, colon/dash aliases, "X-Artist" credit formats) evades the zero-leakage gate at harvest time. This is a genuine leakage vector, not test noise.

**Proposed fix (single source of truth).** In `extract_leakage_artist_tokens` (textnorm.py), after computing `folded` in `_collect_credit`, add separator-part expansion mirroring the existing collab-split guard:

```python
for part in re.split(r"[-_/\s]+", folded):
    p = part.strip()
    if not p or p == folded:
        continue
    if len(p) >= 3 or not p.isascii():   # same over-blocking guard as the collab split
        raw_chunks.append(p)
```

Rationale: reuses the existing `len(p) >= 3 or not p.isascii()` guard so 1-2 char ASCII fragments (e.g. "x" in "x-coast") cannot over-block, while "coast" (5 chars) is emitted and matched. Because the fix lands in the shared extractor, `block_reason`, `verify_manifest_zero_overlap`, and `leakage_gate._extract_row_artist_candidates` all gain the behavior identically — preserving the fail-closed boundary invariant the code comments require. Add mutant tests for "X-Coast"/"coast", "dj-coast"/"coast", and a clean-artist control (e.g. blocked "coast" must NOT block "Coastline" — exact token match prevents substring over-blocking; and a 2-char fragment control like blocked "al" must not block "x-al-y" via the length guard).

**Caveat to review before merging:** separator splitting can over-block hyphenated names that legitimately contain a blocked token as a segment (e.g. blocked "coast" would also block "Port-Coast"). The test suite's intent (the mutant MUST be caught) says this trade-off is accepted; call it out for nekomata/sign-off.

## Recommended order of work

1. #16 wave4 separator fix (real leakage vector; fix proposal above ready to implement).
2. #8-#10 parattt is_skip_proxy causality verification (potential real label leakage).
3. #2-#4 eval_fast_arch parity (eval metric trust) after re-running on pinned torch.
4. #5-#7, #11-#14 owner digs; #1 checkpoint refresh; #15 re-run for signature.

---

## Update 2026-12-23 (post-merge full-suite sweep, master @ 41172d3)

- Author: cat1, CPU-only, during the skip-proxy fix verification (branch fix/skip-proxy-heard-mask-causal @ 557d27a).
- Method: all 91 test files swept on the fix branch; every failure re-run with the fix stashed (unmodified master code) to confirm pre-existence; signatures captured with `--tb=line` on master @ 41172d3. E-line-to-test mapping follows pytest execution order (approximate where noted).
- Count correction: **11 new pre-existing failures** (not 9 as initially reported -- arithmetic slip: 2+1+1+3+1+3).

### Resolved since the original triage

- #8-#10 (test_strict_zero_leakage_causality, 3 params): FIXED by 557d27a (heard_mask skip override now reads shifted prev_is_skip_proxy only), merged as 41172d3. All 3 params pass with diff 0.0.
- #16 (wave4 separator tokenization): FIXED by b0346bb, merged as e527b37.
- #17 (wave4 manifest smoke test, deezer:75785672): RESOLVED as over-block, not a leak. Root cause (nekomata's dig): the #16 separator-split len>=3 guard false-positive blocked 67 wave4 tracks on short name fragments (KRS-One->"one", Hi-Tek->"tek", F-MAN->"man", P-SOL->"sol", J-flo->"flo", IAM_PHI->"phi", etc.). Fix: guard raised to len>=4 (7c8bee7, merged as f6004ad); #16 intent preserved (X-Coast still catches "coast", 5 chars). Verified by nekomata: wave4 manifest test PASS, 30/30 regression, invariant gate 40/40, ruff clean.

### New pre-existing failures (verified on unmodified master)

| # | Test | Signature (--tb=line, approx mapping) | Category | Severity | Confidence |
|---|------|----------------------------------------|----------|----------|------------|
| 17 | test_tastexfmr_100k_tpu.py::test_real_data_ro_smoke_wave4_manifest_and_inventory | "Unexpected leak in Wave-4 track deezer:75785672: blocked_artist_norm" | **RESOLVED (over-block, not a leak)** -- len>=3 guard false-positive on short name fragments; fixed by len>=4 (7c8bee7 / f6004ad), see Resolved section | low (resolved) | high |
| 18 | test_tastexfmr_100k_tpu.py::test_tpu_sdpa_masked_dropout_disabled_and_main_blocks_preserved | bare "assert False" | uncategorized -- needs owner dig | medium | low |
| 19 | test_wave0_signals_and_tastexfmr.py::test_v2_signals_skip_proxy_duration_guard_and_val_isolation | assert plays_so_far_track[2] == 2, got 1 | code-bug or data drift in shard-builder plays accumulation | medium | medium-high |
| 20 | test_v2_interp_eval.py::test_w3_train_worker_scaling_presets_and_deterministic_subsampling | config dict mismatch ({'tier': 'bas...': 24000, ...} != {...}) | code-bug or stale test premise (preset registry drift) | medium | medium |
| 21 | test_w4_teacher_prep_fixes.py::test_finding7_evaluate_ug1k_padding_fidelity_v22_zca_and_group_projs | AttributeError: 'NoneType' object has no attribute 'zero_' | code-bug or environment (None tensor path) | medium | medium |
| 22 | test_w4_teacher_prep_fixes.py::test_finding11_jamendo_empty_album_dedup | assert ('fma_000001' in [...] and 'fma_000002' in [...]) fails | code-bug or data drift (dedup expectations) | medium | medium |
| 23 | test_w4_teacher_prep_fixes.py::test_finding12_stem_active_k_clean_gate_and_dynamics_spectral_batch_fraction | assert 0.0914... == 0.0 | code-bug or numerical drift | medium | medium |
| 24 | test_wave1_wave2a_invariants.py::test_bug_a04a_cf_dropout_masks_all_cf_derived_features | assert 'post_t_stat_z' in {...} fails | **likely same root cause as #13** (WAVE1_CF_FEATURE_INDICES registry not updated) | low-medium | medium-high |
| 25 | test_wave3_tpu_and_audit_fixes.py::test_finding13_and_16_rdlae_deql_dual_feasible_and_symmetric_pairs | AttributeError: 'AlignedStage2CFDataset' object has no attribute 'wide_pairs' (did you mean 'base_pairs'?) | code-bug or stale test (API rename drift) | medium | medium-high |
| 26 | test_wave3_tpu_and_audit_fixes.py::test_blocker3_and_4_double_resume_preflight_concurrency_and_fused_log | AttributeError: '_StubIdx' object has no attribute 'track_ids' | code-bug or stale test (stub/API drift) | medium | medium-high |
| 27 | test_wave3_tpu_and_audit_fixes.py::test_blocker3_compile_gap_before_preflight_preserves_exact_cursor | AttributeError: '_StubIdx' object has no attribute 'track_ids' (same as #26) | code-bug or stale test (stub/API drift) | medium | medium-high |

### Notes for the cleanup line

- #17 (deezer:75785672 wave4 manifest flag) is RESOLVED -- see the Resolved section: it was an over-block from the len>=3 separator guard (67 tracks false-positive blocked), fixed by raising the guard to len>=4 (f6004ad). Lesson recorded: separator-part expansion guards must be validated against real artist-name fragment lengths before merging (2-3 char fragments like "one"/"tek"/"man"/"sol"/"flo"/"phi" are common in stylized names); the original #16 review accepted the over-block trade-off in principle, but the len>=3 threshold was too permissive in practice.
- #24 + #13 share the 'post_t_stat_z' registry signature -- one fix likely clears both.
- #25-#27 look like mechanical API/stub drift (renames: wide_pairs->base_pairs, track_ids missing on _StubIdx) -- likely fast fixes.
- Running total on master @ f6004ad: 16 original + 11 new = 27 tracked, 3 resolved (#8-10, #16, #17) = **24 open pre-existing failures**.
