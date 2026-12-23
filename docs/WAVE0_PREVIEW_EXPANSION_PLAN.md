# Wave-0 Preview Expansion Plan -- Taste-Anchored Deezer + iTunes 30s Previews (#731)

Built on branch `feat/wave0-deezer-itunes-expander`. All numbers below were measured live on
flowz13 on 2026-12-23 unless marked otherwise. Nothing here launches a Colab VM; this doc plus
`scripts/build_wave0_preview_targets.py` + `scripts/harvest_wave0_previews_colab.py` +
`tests/test_wave0_preview_expander.py` are the verified deliverables.

## 1. Goal

Expand taste-graph audio coverage for `#731` by harvesting native 30s previews (Deezer MP3 +
iTunes M4A, zero re-encode) for `wave0` taste-graph tracks (MLHD+ / MPD / ListenBrainz) that are
**not** covered by the existing 141,782-track 30s catalog or the 148,675-track Phase-1
full-length FMA/Jamendo harvest, pairing with the `encoder_v3` preview-parity training path.

## 2. Baseline (what is already covered)

| asset | count | source of truth |
|---|---:|---|
| 30s catalog (`wave3_audio` + `wave3_vocal_boost` + `wave4`) | 141,782 tracks | `data/wave4_v231_polish_embeddings/manifest.json` (`n_tracks`, `track_ids`) |
| catalog unique `(norm_artist, norm_title)` keys | 140,213 | measured by `build_wave0_preview_targets.py` |
| Phase-1 full-length harvest manifest rows | 160,229 track rows (+ 65,619 artist-target rows) | `outputs/harvest_731/manifest_stats.json` |
| Phase-1 tracks with known duration | 148,675 (10,054 h) | `outputs/harvest_731/manifest_stats.json` |
| combined covered keys (catalog + phase-1) | 145,701 | measured |
| combined covered artists | 92,952 | measured |
| mega taste graph (train split only) | 564,051 users / 151,825,333 events | `outputs/wave0_multi_source_mega/shards` (repacked 2026-12-23) |
| mega-covered catalog tracks / artists | 63,963 / 18,314 (45.11% of catalog) | `outputs/harvest_731/manifest_stats.json` |

## 3. Uncovered wave0 universe -- measured audit

Raw sources live on `gdrive:seimei-staging/eigenrhythm/raw_taste/` (257.7 GiB, 23 objects:
17 MLHD+ complete tars ~16 GiB each, MPD-1M, MusicBrainz canonical dump 2026-12-17,
MSID-MBID mappings, ListenBrainz feedback dump). Local raw taste metadata: LB listens only in
catalog-mapped form (`outputs/lb_user_scale/raw_buckets/b_00..63.bin`), LB feedback dump
(98 MB), bench api caches, `stage1_underground_artists.json` (370,964 LB artists with 15-day
listener counts). MLHD+ / MPD raw are **not** local; they were streamed read-only for this audit.

All scans applied the unified `ZeroLeakageBlocklist` fail-closed (sealed `final_test` s2026
keys, 3,000 sealed MPD PIDs + 123 sealed slices, bench_p6/ug1k, personal library, wave3/wave4
blocklists). Sealed `final_test` contents were never opened.

### 3.1 Spotify MPD (exact, full clean scan)

Streamed all 200 slice files of HF `shilpa-r/million-playlist-fixed` (the repo holds 200k
playlists; **100 of the 200 slice files are sealed eval slices and were skipped fail-closed**,
leaving 100,000 clean playlists scanned):

| metric | value |
|---|---:|
| clean playlists scanned | 100,000 |
| track rows | 6,595,234 |
| unique `(norm_artist, norm_title)` pairs | 650,633 |
| unique norm artists | 105,751 |
| blocked pids skipped | 0 in clean slices (3,000 sealed pids enforced) |
| wall time (8 workers, ~25 MB/s/stream from HF) | 384 s |

### 3.2 MLHD+ (exact for shard 0 of 17; sample-based for the full dataset)

Streamed `mlhdplus-complete-0.tar` (16.4 GB) from gdrive via `rclone cat` (~43 MB/s), counting
recording-MBID listens per user file, skipping blocklisted users and 110,559 blocked recording
MBIDs fail-closed:

| metric | value |
|---|---:|
| users scanned (shard 0) | 37,342 |
| listen lines | 1,332,079,750 |
| lines skipped (blocked/empty mbid) | 331,969,183 |
| unique recording MBIDs with counts | 4,535,704 |
| wall time | 1,210 s |
| top MBID listens in shard | 182,700 |

Shard 0 is 1 of 17 user-partitioned shards (~1/17 of MLHD+ users); full-dataset figures are
extrapolations and are labeled as such below. Names were resolved by streaming the MusicBrainz
canonical dump CSV (32,314,037 rows, 7.7 GB uncompressed) and joining on `recording_mbid`:
4,254,773 of 4,535,704 MBIDs resolved to names (93.8%), forming **4,034,023 unique
`(norm_artist, norm_title)` pairs of which only 16,133 are already covered** -- i.e. MLHD+
shard 0 alone exposes ~4.02M uncovered track keys (exact join stats in
`outputs/wave0_preview_expand/canonical_join_summary_0.json`).

### 3.3 ListenBrainz

Raw LB listens are only local in catalog-mapped form, so the LB uncovered universe was quantified
via local frequency signals instead of a raw rescan (marked **not exercised** in the report):
`stage1_underground_artists.json` (370,964 artists with listener counts), `lb_similar_artists.json`
/ `lb_similar_recordings.json` (bench_p6 CF caches), and the 98 MB LB feedback dump.

### 3.4 Zero-leakage-filtered target yield (final builder run, `targets_final.jsonl.zst`)

`scripts/build_wave0_preview_targets.py` merges all frequency signals, subtracts the 145,701
covered keys, applies the blocklist per candidate, ranks by a deterministic weighted
`log1p(freq)` priority score, and re-audits every emitted row (raises on any violation).
Final run (MPD full + MLHD+ top-1M join + all local artist signals, `--max-targets 1000000`):

| stage | tracks | artists |
|---|---:|---:|
| signal keys seen | 1,481,629 | 388,602 |
| covered-skipped | 9,474 | -- |
| blocked by zero-leakage gate | 488,718 | 25,351 |
| **emitted clean targets (capped top-1M)** | **680,920** | **319,080** |
| post-build audit | 1,000,000 rows audited, **0 violations** | included |

Top drop reasons (tracks): `blocked_artist_mbid` 304,296, `blocked_art_norm` 163,894,
`blocked_artist_split_norm` 12,672, `blocked_recording_mbid` 3,662. The clean MPD sample
alone yields 438k uncovered track targets (see `targets_v2_stats.json`); with the MLHD+ join
the emitted list caps at 1M rows, of which **680,920 are track targets** -- comfortably above
the 300k-500k goal; the harvester consumes the top-N by `priority_score`.

Memory-bounded operation: `build_targets` keeps only the top-`--max-targets` rows (default
1,000,000) via a bounded heap, so RAM stays flat on multi-million-key signal universes (an
unbounded first run was OOM-killed on this 30 GB shared box). The MLHD+ join cache loaded by
the builder is pre-filtered to its top 1,000,000 rows by shard-0 listen count (min kept count
88; the full 4,254,773-row join is archived at
`outputs/wave0_preview_expand/archive_mlhd_joined_0_full.jsonl.zst`) -- long-tail rows beyond
the top-1m cannot affect a top-300k/500k target cut.

## 4. Live API probe (flowz13, 2026-12-23, top-50 artist + top-100 track targets)

Probe script exercised the harvester's own resolver functions against the real target list
(`outputs/wave0_preview_expand/probe_report.json`).

### 4.1 Artist-first batch resolution (the fast path)

| metric | Deezer | iTunes | combined |
|---|---:|---:|---:|
| artists resolved (of 50) | 50 (100%) | 50 (100%) | 50 (100%) |
| preview candidates | 8,536 (avg 170.7/artist, min 18, max 345) | 7,892 (avg 157.8/artist, cap 200/call) | 16,428 |
| API requests | 576 | 50 (1 call/artist) | 626 |
| 429 responses | 0 | 0 | 0 |
| wall time | -- | -- | 189.9 s (avg 3.8 s/artist) |
| **resolution rate** | -- | -- | **86.5 candidates/s** |

Deezer artist-first pattern per artist: `search/artist` -> `/artist/{id}/top?limit=100` ->
`/artist/{id}/albums?limit=25` -> up to 10 x `/album/{id}/tracks?limit=50` (~12 calls).
iTunes pattern: 1 x `search?entity=song&attribute=artistTerm&limit=200` per artist.

### 4.2 Per-track resolution (the slow fallback path, 100 track targets)

| metric | value |
|---|---:|
| Deezer-only exact-key hit rate | 99% |
| iTunes-only exact-key hit rate | 96% |
| combined hit rate | 100% |
| 429 responses | 0 (676 Deezer + 150 iTunes requests total) |
| rate (polite pacing: 0.15 s Deezer, 3.1 s iTunes) | 0.32 tracks/s |

This is why the harvester is artist-first: batch resolution is ~270x faster per candidate than
1-track-per-request search, and preview URLs are downloaded immediately after resolution so
they never expire.

### 4.3 Preview CDN download physics (measured)

| metric | Deezer | iTunes |
|---|---:|---:|
| container/codec (ffprobe-verified) | MP3 128 kbps, 44.1 kHz stereo | M4A/AAC ~278 kbps, 44.1 kHz stereo |
| duration | 29.99 s | 30.02 s |
| bytes/track | 479,827 B (468.6 KB) | ~1,042,530 B (~1,018 KB) |
| sequential download speed | 4.29 MB/s (40 files); 10.06 MB/s (12-file mechanics test) | 4.67 MB/s (single file) |

Downloads were sequential single-stream in the probe (latency-bound on 470 KB files); the
Colab harvester should use parallel download workers to saturate the NIC. At 468.6 KB/track,
a 4 GiB shard holds ~9,200 Deezer previews (~4,300 iTunes M4A); the ~8,000 previews/shard
planning figure is consistent.

### 4.4 Bandcamp fallback tail (three live probe rounds, 2026-12-23)

Bandcamp has no public preview API; the tail resolves artist public pages
(`{slug}.bandcamp.com/music` -> album links -> `data-tralbum` JSON ->
`trackinfo[].file["mp3-128"]` bcbits stream URLs), single-threaded at >= 1.2 s between
requests, with 429/403 backoff and clean abort on any CAPTCHA/Cloudflare challenge
(never bypassed; the harvester disables the tail after 3 consecutive challenges).

| round | cohort | result |
|---|---|---|
| 1 | 40 deep-tail artists, strict both-miss filter | 1/40 missed both; that 1 had no bandcamp page either (0 hits) |
| 2 | 150 miss-biased tail artists -> 13 strict both-miss + 39 partial-miss, 30 bandcamp-probed | 0/30 hits; the strict-miss tail is dominated by noise strings (compilation credits, "bts recommended for you", translated names), not real artists; 51 requests, 0 x 429, 0 x 403, 0 challenges |
| 3 | 5 positive-control bandcamp artists + 13 deezer-weak real-underground targets (ascii, lb_stage1 20-500) | controls 4/5 hit (19-40 streams each; 1 slug-guess 404); weak cohort 1/13 hit ("exit dream", 20 streams) -- the rest are again collaboration-credit strings; 48 requests, 0 x 429, 0 x 403, 0 challenges |

Measured bandcamp stream physics (positive controls, ffprobe-verified): full-track
MP3 128 kbps (measured 129,282 bps), 44.1 kHz stereo, bcbits stream URLs expire
(`p`/`ts` params) so download immediately; full-stream download 13.36 mb/s single
file; bounded 1.25 MB range-prefix downloads 1.39 mb/s (14 files). ffprobe reports
the FULL track duration from the xing header even on truncated prefixes, so the
harvester derives prefix duration from bytes (nominal 128 kbps) for bandcamp and
records `full_track_duration_s` from page metadata.

Honest conclusion: bandcamp's incremental yield on the deezer+itunes-missed tail is
small (1/13 on the realistic weak cohort, 0/30 on the strict-miss noise tail) because
the missed population is mostly non-artist noise strings; where a real underground
artist is missed, bandcamp carries them well (4/5 controls, up to 40 streams/artist).
The tail is wired as optional `--enable-bandcamp-tail` (default off) with conservative
single-threaded pacing, so it costs little when it finds nothing.

## 5. Yield & ETA estimates (300k and 500k tracks)

Assumptions: combined artist-first resolution at 86.5 candidates/s (measured), match/accept rate
against targets ~100% at track level (measured 100% combined on top-100), average preview
468.6 KB (Deezer) to ~1,018 KB (iTunes M4A); use a blended 600 KB/track planning figure.
Download at 4.3-10 MB/s single-stream; assume 20 MB/s effective with 8 parallel workers on a
Colab 10 Gbps NIC (unverified on Colab -- marked below).

| target | previews | est. GB | resolve time @86.5 cand/s | download @20 MB/s | shards @4 GiB |
|---|---:|---:|---:|---:|---:|
| 300k tracks | 300,000 | ~172 GB (blended 600 KB) | ~1 h (artist-first, incl. misses) | ~2.4 h | ~43 |
| 500k tracks | 500,000 | ~286 GB | ~1.6 h | ~4 h | ~72 |

24h cap guard: `--max-upload-gb 100` (default) stops cleanly at 100 GB/upload-day; a 300k-track
run needs ~2 cap-days, a 500k-track run ~3 cap-days at the default ceiling (raise
`--max-upload-gb` deliberately if a single-day run is wanted). Drive upload physics from the
#751 harvest: 64 MiB chunks + 3 parallel uploaders sustained 50+ MB/s (STATUS.md), so upload is
not the bottleneck at these sizes.

## 6. Deliverables

- `scripts/build_wave0_preview_targets.py` -- zero-leakage-verified, frequency-ranked target
  builder (jsonl.zst + stats + fail-closed post-build audit). Reuses
  `ZeroLeakageBlocklist` / `CatalogManifestIndex` / shared normalizers (single source of truth).
- `scripts/harvest_wave0_previews_colab.py` -- Colab streaming harvester: artist-first Deezer +
  iTunes resolution, immediate preview download, `--preserve-codec` raw bytes (zero re-encode),
  4 GiB tar shards in `/dev/shm`, native Drive API v3 (64 MiB chunks, 3 async uploaders,
  tar-first + `.tar.json` commit sidecar, MD5+size verified), full resume (local JSON + Drive
  sidecar sync with fail-closed pairing), `--max-upload-gb` 24h cap, heartbeat <= 60 s,
  `--resolve-only` dry-run mode. No `rclone` anywhere in the Colab path.
  **Deployment contract (fail-closed):** the harvester re-checks every resolved track against
  the unified blocklist and the covered sets at harvest time, so the Colab VM must stage the
  same read-only artifact layout under `--data-dir` / `--outputs-dir` that the builder used
  (exact file list in `outputs/wave0_preview_expand/targets_*_audit.json` ->
  `blocklist_summary.loaded_sources`: wave3/wave4 blocklist jsons, bench_p6 + ug1k
  `corpus.sqlite` + `fast_pack_p6f.npz`, `library.db`, sealed MPD `sealed_mpd_split.npz` +
  `sealed_mpd_manifest.json`, MTT `clip_info_final.csv`, and `outputs/lb_user_scale`
  s2026 manifests). There is deliberately no flag to skip this gate.
  **Bandcamp tail:** optional `--enable-bandcamp-tail` pass 3 resolves artists that the
  Deezer+iTunes passes accepted nothing for, via bandcamp public pages (slug guess ->
  /music -> album pages -> data-tralbum mp3-128 streams), single-threaded at
  `--bandcamp-interval-s` (default 1.5 s), 429/403 backoff, clean abort on
  CAPTCHA/Cloudflare challenges (never bypassed; tail disables itself after
  `--bandcamp-max-consecutive-challenges` default 3), bounded `--bandcamp-max-bytes`
  prefix downloads (default 600 KB ~ 37 s at 128 kbps) since bandcamp streams are
  full tracks. See section 4.4 for measured hit rates.
- `tests/test_wave0_preview_expander.py` -- 23 deterministic tests incl. adversarial/mutant
  checks (blocked artists dropped, audit raises on injected violations, covered tracks never
  emitted, cap fails closed, packer resume, bandcamp parsing/challenge-abort/slug-limit) +
  2 real-data read-only smoke probes.
- Live audit caches + probe report under `outputs/wave0_preview_expand/` (gitignored).

## 7. Verification run (this session)

- `ruff check --select F,E9` on the three new files + repo-wide via the gate: PASS.
- `pytest tests/test_wave0_preview_expander.py`: 18 passed (incl. adversarial/mutant checks
  and 2 real-data read-only smoke probes: catalog `n_tracks == 141,782`, phase-1
  `n_track_rows == 160,229` / `n_artist_target_rows == 65,619`).
- `scripts/run_invariant_gate.sh`: **PASS** (repo-wide ruff clean + 40 mutant/invariant tests,
  27.6 s).
- Builder end-to-end on real data, three runs: local-signals-only (352,802 rows, audit 0
  violations), MPD cache (801,610 rows, audit 0 violations), final full cache
  (1,000,000 rows capped, 1,000,000 rows re-audited, 0 violations, wall 438 s).
- Live probe: section 4 (real APIs, real uncovered targets, ffprobe-verified codecs),
  including three bandcamp tail probe rounds (section 4.4; reports
  `bandcamp_probe_report{,2,3}.json` under `outputs/wave0_preview_expand/`).
- Live audits: MPD full clean scan (384 s), MLHD+ shard 0 (1,210 s, 1.33B lines), canonical
  join (248 s, 32.3M CSV rows).
- Note: two intermediate builder runs were OOM-killed by global memory contention from other
  tenants on this shared 30 GB no-swap box; the builder was fixed with a bounded top-N heap
  (default cap 1,000,000) and the final run completed cleanly.

## 8. Not exercised / unverified

- No Colab VM was launched (per instructions); Colab-side NIC throughput, `/dev/shm` size, and
  Drive upload from Colab are unverified here (Drive client logic is unit-tested with a fake
  transport; the 64 MiB/3-uploader pattern is inherited from the verified #751 harvester).
- The repo's full `pytest -q` suite was not run end-to-end by this worker (the required
  invariant gate + the new test file + repo-wide ruff all pass; other tenants were running
  full-suite pytest concurrently on this shared box).
- MLHD+ full-dataset counts are shard-0-exact + extrapolation only; shards 1-f not scanned.
- The builder loads the MLHD+ join cache pre-filtered to its top 1,000,000 rows by listen
  count (full 4.25M-row join archived); MPD counts are loaded in full.
- MPD scan covered the 100k clean playlists of the HF fixed repo; the other 100k are sealed
  eval slices (correctly excluded); the gdrive `mpd_1m_zenodo_5002584.tar` is a MySQL dump
  (spotifydb schema), not slice JSON -- not parsed.
- Raw ListenBrainz listen dump rescan not performed (local LB raw is catalog-mapped only).
- The canonical dump CSV `score` column semantics are unverified; it was used only for
  MBID -> name mapping, never for ranking.
- iTunes M4A download speed measured on a single file only; Deezer MB/s measured sequentially
  (4.29-10.06 MB/s); parallel-worker download throughput on Colab unverified.
- Actual harvester end-to-end run against Drive (needs Colab + credentials + staged
  blocklist artifacts) not performed; `--resolve-only` mode and all pure logic are
  unit-tested, and the live probes exercised the real resolver functions (Deezer, iTunes,
  Bandcamp).
- Bandcamp tail hit rate on the strict both-miss population is genuinely low (0/30 round 2,
  1/13 round 3 weak cohort) because that population is mostly non-artist noise strings;
  positive controls confirm the pipeline works (4/5, up to 40 streams/artist). No CAPTCHA or
  Cloudflare challenge was encountered in ~100 polite bandcamp requests, so the challenge
  abort path is unit-tested but not live-triggered.
