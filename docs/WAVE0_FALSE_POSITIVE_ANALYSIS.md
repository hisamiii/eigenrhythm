# Wave0 False-Positive Data Loss Analysis: Cross-Space Blocklist Rule and the Repack Decision

**Date:** 2026-12-23
**Author:** cat2 (catbus mesh), requested by nekomata
**Question from seimei (via nekomata):** the fast filter removed leakage (verified 0 contamination both spaces) but cannot restore data the OLD cross-space rule falsely dropped. cat1 estimated ~1.6k wrong ft tracks blocked, ~1.7k wrong val tracks blocked, up to ~19.5k users potentially falsely dropped (unverified). Is a full MLHD+/MPD re-stream worth it?
**Scope:** CPU-only, read-only forensic analysis. All shard reads were on `outputs/wave0_multi_source_mega/shards_contaminated_backup/` (the original packer output) BEFORE that directory was deleted at ~11:38 today in an approved disk cleanup (see §9 item 4). No shards were modified.

---

## 1. Executive Summary

1. **cat1's false-positive estimates are CONFIRMED EXACTLY as the old rule's potential:** 1,592 ft tracks and 1,659 val tracks blocked only by the old cross-space rule (false positives), and 19,544 users (LB 2,001 / MLHD+ 17,183 / MPD 360) that the old user-drop rule would drop but the new aligned rule would not. The old and new user-drop sets are **disjoint** (overlap 0): the old rule had 0% precision on user drops.
2. **DECISIVE FINDING: this volume is PRESENT in the current training shards.** Direct measurement on the original packer output (backup) and on the current clean shards shows 7,004,167 events on the falsely-blocked ft tracks, 3,243,358 events on the falsely-blocked val tracks (3,187,231 train + 56,127 val), and all 19,544 would-be-dropped users still present (LB subset 2,001/2,001 verified by exact hash matching). **Realized false-positive loss from the cross-space rule is approximately ZERO.**
3. **The old rule's real defect was FALSE NEGATIVES, not false positives:** it missed 3,136 ft + 3,511 val tracks of true contamination (new-rule-only blocks). That contamination sat in the shards until today's fast filter removed it: 280,826 events / 76 users, with recomputed-vs-actual reconciliation exact and 0 residual contamination in both spaces.
4. **Recommendation: NO re-stream needed for the cross-space false positives.** A full MLHD+/MPD re-stream would recover nothing, because the cross-space artist-level blocks never took effect in item space at pack time (evidence in §5). If seimei wants to recover attrited data, the actual target is **pack-time hygiene attrition** (~23.6k LB users / ~5.0M LB events beyond rule drops, driven by bot quarantine of 74,819 users, seq-length filters, double-scrobble collapse) -- a separate decision that needs its own false-positive analysis of the bot heuristics, and that a rule-only re-stream would NOT fix (the packer would drop the same users again).
5. **Ops (resolved):** the pre-filter backup directory was deleted at ~11:38 local today -- confirmed by nekomata as INTENTIONAL, approved disk cleanup (window 11:38-11:44 CET; clean shards verified 0-leak both spaces; no broken swap, no rogue process). Current `shards/` is the verified-clean filtered version, safe for V6E1. The gdrive tar safety-copy question is moot given the deletion was approved.

---

## 2. Background: the two rules

**Old rule (commits c65aab8 and d0cafec, `scripts/pack_mega_taste_graph.py`):**

```python
ft_artist_tracks = {idx for idx in range(n_tracks) if int(artist_ids_cat[idx]) in blocklist.final_test_artist_ids}
blocked_tracks.update(blocklist.final_test_track_indices)
blocked_tracks.update(ft_artist_tracks)
# event filter: skip if item in blocked_tracks or (train and item in val_artist_tracks)
# user drop: if last_aid in blocklist.final_test_artist_ids or last_it in blocklist.final_test_track_indices
```

The defect (fixed by cat1 in `7e3be4d "fix(wave7): align artist id spaces fail-closed"`): `blocklist.final_test_artist_ids` lives in **wave34 manifest space** while `artist_ids_cat` lives in **catalog space**. The comparison is cross-space, so matches are coincidental ID collisions, not true artist identity matches. Same defect class on the user-drop side (`last_aid` compared against wave34-space ids).

**New rule (current master):** `align_final_test_artist_ids_to_catalog` (`src/eigenrhythm/data/zero_leakage_blocklist.py:661`, one-shot, fail-closed, mutates the blocklist in place) maps the final-test artist ids into catalog space via `outputs/lb_user_scale/stage2_wide_pairs/wave34_train_manifest.json`, called from `build_catalog_lookup`. The fast filter `scripts/repack_wave0_filter.py` (266 lines) then applies the aligned blocks to the existing shards: `all_blocked = blocked_tracks | ft_artist_tracks | ft_track_indices`, `train_only_blocked = val_artist_tracks | val_track_indices`, user drop on last non-blocked event.

**Timeline:** pack build manifest `built_utc = 2026-12-21T15:55:06Z`. Commit `d0cafec` (which CREATED `pack_mega_taste_graph.py`) is dated 2026-12-21T15:58:14Z, about 3 minutes AFTER the build completed. The parent `c65aab8` already contained the unaligned artist-level blocks.

---

## 3. Method

- **Stage 1 (block-set replication):** replicated the old rule from `git show d0cafec` and parent `c65aab8` code against today's inputs, and the new aligned rule from current master; compared the resulting track/user block sets.
- **Stage 2 (backup forensics):** read the original packer output (`shards_contaminated_backup/`, 569,798 users / 154,306,691 events, `item_idx` in catalog space) before its deletion; counted events on old-blocked vs new-blocked tracks, per source; counted would-be-dropped users. **Methodology validation:** recomputing the new rule's removals on the backup reproduced the filter's actual removals EXACTLY (280,826 events removed; 154,306,691 - 154,025,865 = 280,826), which proves `item_idx` in the backup equals today's catalog space and that today's inputs reproduce pack-time behavior.
- **Stage 3b (LB raw-stream counterfactual):** exact recount on the raw ListenBrainz stream (`outputs/lb_user_scale/raw_buckets/b_00.bin..b_63.bin`, 64 username-partitioned buckets, 29,822,876 records / 77,932 users): applied old rule and new rule to the raw records; then hash-matched users into the current clean shards (`blake2b(username, digest_size=12)`, the packer's LB user hash) to measure actual survival.
- **Input-drift check:** the pack-time audit's `usernames_sha256 = 2ae34762eab7dc08f392e91e493c9b2774470f6e89dd128c3f0148a2d2a40801` and `mpd_pids_sha256 = 9fda388960d773cb610c7bc0afb00c41a05b78cfc5264cfce881f4e54bc5fc63` both MATCH today exactly; all blocklist field counts match (755 ft artists, 1,576 ft track indices, 755 val artists, 1,511 val track indices). Input drift is ruled out; only tiny text-field normalization drifts exist (e.g. art_norm 28,016 to 28,008).

---

## 4. Findings A: false-positive potential (cat1's estimates confirmed)

Track-level block sets, old rule vs new aligned rule (current inputs):

| set | old rule | new rule | old-only (FALSE POSITIVE) | new-only (MISSED by old) | both |
|---|---:|---:|---:|---:|---:|
| ft_artist_tracks | 1,671 | 3,215 | **1,592** | 3,136 | 79 |
| val_artist_tracks | 1,745 | 3,597 | **1,659** | 3,511 | 86 |
| blocked union | 3,206 | 6,774 | **1,591** | 5,159 | 1,615 |

User-level drops (last-event artist rule), backup shards:

| source | old rule drops | new rule drops | old-only (FALSE POSITIVE) | new-only | both |
|---|---:|---:|---:|---:|---:|
| LB | 2,001 | 8 | 2,001 | 8 | 0 |
| MLHD+ | 17,183 | 68 | 17,183 | 68 | 0 |
| MPD | 360 | 0 | 360 | 0 | 0 |
| **total** | **19,544** | **76** | **19,544** | **76** | **0** |

The old and new user-drop sets are completely disjoint: every one of the old rule's 19,544 user drops is a false positive relative to the aligned rule, and the old rule missed all 76 true drops. This confirms cat1's "~19.5k users" estimate exactly.

Val/train reclassification: old rule puts 10,860 users in val vs new rule 5,671; 244 users old-train/new-val and 36 old-val/new-train, matching the filter's repack stats (`n_reclassified_train_to_val=244`, `n_reclassified_val_to_train=36`) exactly.

---

## 5. Findings B (decisive): the falsely-blocked volume is PRESENT in current data

Measured on the original packer output (backup, before deletion) and on the current clean shards:

| quantity | backup (original packer output) | current clean shards |
|---|---:|---:|
| events on old-blocked ft tracks (`in_ft_old`) | 7,004,259 | 7,004,167 on false-positive ft tracks |
| events on old val_artist_tracks (`in_val_old`) | 3,250,904 (3,187,307 train + 63,597 val) | 3,243,358 on false-positive val tracks (3,187,231 train + 56,127 val) |
| events on val_track_indices | 273,243 | present |
| events on new-rule blocked tracks | 234,136 | **0** (filter removed them) |
| events on new-rule-only (missed) ft tracks | 234,121 | **0** (filter removed them) |
| would-be-dropped users (old rule) | all 19,544 present | LB 2,001/2,001 hash-verified present; MLHD+/MPD not hash-verifiable (see caveats) |

By source, events on old-blocked tracks in the backup: LB 691,515 / MLHD+ 6,310,939 / MPD 1,805. Events on new-blocked tracks: LB 92,237 / MLHD+ 141,831 / MPD 68.

**Interpretation (INFERRED, high confidence):** the artist-level cross-space blocks did NOT take effect in `item_idx` space at pack time. Supporting evidence:

1. The backup retains 100% of the events and users the old rule would have removed (7.0M events on old-blocked ft tracks, 3.25M on val_old, all 19,544 users).
2. The pack build (15:55:06Z) predates commit `d0cafec` (15:58:14Z) that created the packer script, so the build plausibly ran a working-tree version without those filter lines.
3. Blocklist input hashes are identical since pack time, and the new-rule reconciliation on the backup is exact (280,826 removed, 0 residual both spaces), proving the item space and inputs are unchanged.

**Confidence labeling:** "the current data contains the allegedly-falsely-dropped volume" is DIRECT MEASUREMENT (confirmed). "The old rule never ran in item space at pack time" is INFERENCE (high confidence; the exact pack-time working tree is unrecoverable since uncommitted changes at build time are possible). A residual unknown: if the pack-time build applied its blocks in some other (wrong) space, coincidental collisions there could have dropped some events; that volume is unknowable from current artifacts and bounded by the wrong-space collision rate (same order as the ~1.6k catalog-space collisions).

---

## 6. Findings C: the old rule's real defect was false negatives

The old rule missed 3,136 ft + 3,511 val tracks (5,159 union tracks) of TRUE contamination that the aligned rule catches. This contamination was present in the shards from pack time until today's fast filter removed it:

- Filter removals: **280,826 events / 76 users** (0.182% of events, 0.013% of users).
- Recomputed removals on the backup match the filter's actual removals EXACTLY (280,826), and post-filter residual contamination is 0 in both spaces (cat1's audit, independently consistent with my stage-2 recount: 0 clean events on new-blocked tracks, 0 on missed-ft tracks).

So the net effect of the old rule was: it let real contamination through (now cleaned), while its false-positive blocks never actually removed data.

---

## 7. Findings D: LB raw-stream exact recount (rule-level counterfactual)

Raw ListenBrainz stream: 29,822,876 records / 77,932 users (64 username-partitioned buckets, zero cross-bucket overlap, verified).

| rule applied to raw stream | users kept | events kept | users dropped | events dropped |
|---|---:|---:|---:|---:|
| old cross-space rule | 74,048 | 24,528,758 | 3,884 (3,002 ft-last-artist + 882 no-eligible) | 4,049,974 (3,333,006 blocked + 716,968 val-train) |
| new aligned rule | 76,905 | 24,660,209 | 1,027 | 5,157,516 (2,921,358 blocked + 2,236,158 val-train) |

- False-positive (old-only) drops: **2,985 users / 1,239,460 events**.
- Missed (new-only) drops: 128 users / 467 events.
- Survival into current clean shards (hash-matched): 53,262 of 77,932 users survive; of the survivors, 2,001 are old-rule-droppable -- matching the stage-2 independent count of 2,001 exactly, which validates the hash-matching method. Survivor events: 25,422,965 raw events belong to surviving users.

**Raw-to-clean attrition decomposition (LB):**

- Raw: 29,822,876 events / 77,932 users. Current clean LB: 19,643,171 events (17,488,528 train + 2,154,643 val) / 53,262 hash-matched users.
- Non-surviving users account for 24,670 users / 4,399,911 events.
- Beyond the new rule's own drops, pack-time hygiene removed roughly **5.0M further LB events and ~23.6k further LB users** (new rule would keep 24,660,209 events / 76,905 users vs 19,643,171 / 53,262 actually present). Hygiene mechanisms: bot quarantine (74,819 users pack-wide), double-scrobble collapse (269,141 events), seq-length filters, blocked usernames (1,936). This decomposition is NOT fully itemized (UNVERIFIED at mechanism level).

---

## 8. Materiality for V6E1 training

| quantity | value | fraction |
|---|---:|---:|
| false-positive track blocks (union) | 1,591 tracks | ~1.1% of the 141,782-track catalog |
| events on false-positive ft tracks, present in clean shards | 7,004,167 | ~4.5% of 154,025,865 events |
| events on false-positive val tracks, present in clean shards | 3,243,358 (3,187,231 train + 56,127 val) | ~2.1% (ft and val sets may overlap; reported separately) |
| false-positive user drops (old rule) | 19,544 users | 3.43% of 569,798 -- all present in current data |
| true contamination removed by fast filter | 280,826 events / 76 users | 0.182% / 0.013% |
| LB hygiene attrition beyond rule drops | ~23.6k users / ~5.0M events | ~30% of raw LB users / ~17% of raw LB events |

Even in the worst case (had the old rule taken effect in item space), the false-positive loss would have been ~1.6k tracks / ~19.5k users. In reality the realized loss is ~0: the data is in the current shards and available to V6E1 training today.

---

## 9. Recommendation

1. **NO re-stream needed for the cross-space false positives.** The allegedly falsely-dropped data is present in the current clean shards (direct measurement, §5). A full MLHD+/MPD re-stream would recover nothing attributable to the cross-space rule, because that rule never took effect in item space at pack time.
2. **The old rule's real cost (false negatives) is already paid and fixed:** true contamination that survived pack time was removed by today's fast filter (280,826 events / 76 users), with exact reconciliation and 0 residual contamination in both spaces. No further action needed on this axis.
3. **If seimei wants to recover attrited data, the real target is pack-time hygiene, not the blocklist rule:** ~23.6k LB users / ~5.0M LB events beyond rule drops (plus an unknown MLHD+/MPD share), driven by bot quarantine (74,819 users), seq-length filters, and double-scrobble collapse. This is a separate decision: relaxing hygiene risks re-admitting bot users into training data, and it needs its own false-positive analysis of the bot heuristics. Note that a re-stream with ONLY the aligned rule would NOT recover hygiene-dropped data -- the packer would drop the same users again.
4. **Ops (resolved 2026-12-23, per nekomata):** the deletion of `outputs/wave0_multi_source_mega/shards_contaminated_backup/` at ~11:38 local today was INTENTIONAL, approved disk cleanup (approved window 11:38-11:44 CET), not a rogue process or broken swap. Deletion manifest: (1) wave0 `shards_contaminated_backup` (clean shards verified 0-leak both spaces), (2) old Drive-backed checkpoints `outputs/v3_731_v6e1`, `outputs/v3_731_v6e1_v2`, executioner `stage_a_v5..v8/merged_strict` (`stage_a_v10` untouched), (3) `~/.cache/huggingface` (re-download approved), (4) stale worktree targets/venvs/data + system caches. ~170GB freed (disk 99% to 83%). Post-cleanup verification by cat2: `outputs/v3_731_v6e1_v3/` and `outputs/step2_gradcache_cotrain_v2/` (cat3's bundle-build inputs) confirmed PRESENT; `outputs/v3_731_v6e1` and `outputs/v3_731_v6e1_v2` confirmed gone, matching the manifest exactly. Current `shards/` is the verified-clean filtered version (154,025,865 events / 569,722 users, internally consistent), safe for V6E1. All forensic numbers in this doc were computed on the backup BEFORE deletion and are preserved here. Standing instruction acknowledged: no further filter/repack/cleanup on wave0 directories.

---

## 10. Caveats and confidence labels

- **CONFIRMED (direct measurement):** all block-set comparisons (§4), all presence numbers (§5), the exact reconciliation (§3, §6), the LB raw-stream recount and hash-match survival (§7), blocklist input-hash identity since pack time (§3).
- **INFERRED (high confidence):** the old cross-space rule never took effect in item space at pack time (§5). The exact pack-time working tree is unrecoverable (uncommitted changes at build time are possible).
- **UNVERIFIED:** gdrive tar contents; MLHD+/MPD user-level survival (their user hashes use uid/pid, not usernames, and the source chunks were deleted by the packer -- bounded instead: the filter removed only 76 users total, disjoint from the 19,544); the hygiene attrition decomposition by mechanism; any residual wrong-space collision drops at pack time (unknowable, bounded by ~wrong-space collision rate).
- **Environment note:** one analysis process was OOM-killed during concurrent cat jobs (machine hit 29/30 GB); heavy forensics should be scheduled around GPU/eval jobs and use chunked mmap reads.

---

## Appendix: reproduction pointers

- Analysis scripts (scratch, may not survive reboot): `/tmp/cat2_fp_stage1.py`, `/tmp/cat2_fp_stage2.py`, `/tmp/cat2_fp_stage3b.py`; intermediate results `/tmp/cat2_fp_sets.json`, `/tmp/cat2_fp_stage2.json`, `/tmp/cat2_fp_stage3.json`, `/tmp/cat2_fp_aid.npy`.
- Key source references: `scripts/pack_mega_taste_graph.py` (old rule at ~lines 312/315/1139 in c65aab8/d0cafec), `src/eigenrhythm/data/zero_leakage_blocklist.py:661` (align helper), `scripts/repack_wave0_filter.py` (fast filter, 266 lines), commit `7e3be4d` (cat1's P0-1 alignment fix), commit `d0cafec` (packer creation), parent `c65aab8`.
- Shard formats: `user_ptr` int64, `user_split` uint8, `item_idx` int32 (catalog space), `artist_id` int32, `source_id` uint8 (0=LB, 1=MLHD+, 2=MPD, 3=LFM, 4=LB_PLAYLIST). LB raw buckets: `struct.Struct("<HIIh")` 10-byte header (ulen u16, ts u32, item u32, comp i16) + username bytes; LB user hash `blake2b(username.encode(), digest_size=12)`.
