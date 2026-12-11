# evaluation

generated 2026-12-11 13:49 by `mdisc eval` (448 s on cpu). raw numbers: `data/eval_results.json`.

## data

- embedded items: 6361 (3643 local tracks, 1633 previews of songs played on youtube music but not on disk)
- chronological cutoff: **2025-11-12** (train on everything before, test on 2025-11-12 .. 2026-12-11)
- chrono training set: 5140 items, 2680 with YTM plays, 0 Quod Libet pre-cutoff played, 0 Quod Libet pre-cutoff skip negatives, 1282 in-album hard negatives (4395 pairs), 42772 session co-listen pairs
- unseen-artist holdout: 111 of 600 library artists removed from training entirely (818 local tracks, 11 previews; train set has 350 Quod Libet played and 161 Quod Libet skip negatives)

every model row is a 5-member deep ensemble (mean of member z-scores). 95% bootstrap intervals in brackets.

## chronological, all local tracks (re-listening + discovery)

pool 3643 tracks, 739 relevant.

| method | NDCG@20 | Recall@50 | ROC-AUC |
|---|---|---|---|
| ACT-R recency only (no audio) | 0.853 [0.79, 0.93] | 0.066 | 0.678 [0.66, 0.70] |
| (1) frozen mean-cosine baseline | 0.197 [0.09, 0.37] | 0.035 | 0.551 [0.53, 0.57] |
| (2) phase 1 perceiver MIL (plain BT) | 0.378 [0.24, 0.51] | 0.041 | 0.616 [0.59, 0.64] |
| (3) phase 1 baseline (d9b5489: hardneg + InfoNCE + GRL) | 0.356 [0.26, 0.48] | 0.046 | 0.636 [0.61, 0.66] |
| (4) phase 2 step A: drop hardneg + InfoNCE + GRL | 0.438 [0.28, 0.59] | 0.043 | 0.635 [0.61, 0.66] |
| (5) phase 2 step B: + graded repeat-intensity & skip-ratio | 0.537 [0.36, 0.71] | 0.051 | 0.629 [0.60, 0.65] |
| (6) phase 2 step C: + residual frozen-proto anchor & reg | 0.433 [0.28, 0.56] | 0.032 | 0.595 [0.57, 0.62] |
| (7) phase 2 full: + multi-aspect section floor pooling | 0.449 [0.29, 0.56] | 0.037 | 0.592 [0.57, 0.62] |

## chronological, never-played-before local tracks (pure discovery)

pool 2460 tracks, 322 relevant.

| method | NDCG@20 | Recall@50 | ROC-AUC |
|---|---|---|---|
| (1) frozen mean-cosine baseline | 0.133 [0.02, 0.23] | 0.047 | 0.487 [0.45, 0.52] |
| (2) phase 1 perceiver MIL (plain BT) | 0.049 [0.00, 0.11] | 0.019 | 0.497 [0.46, 0.53] |
| (3) phase 1 baseline (d9b5489: hardneg + InfoNCE + GRL) | 0.060 [0.00, 0.17] | 0.016 | 0.516 [0.48, 0.55] |
| (4) phase 2 step A: drop hardneg + InfoNCE + GRL | 0.006 [0.00, 0.06] | 0.019 | 0.504 [0.47, 0.53] |
| (5) phase 2 step B: + graded repeat-intensity & skip-ratio | 0.009 [0.00, 0.03] | 0.016 | 0.509 [0.48, 0.54] |
| (6) phase 2 step C: + residual frozen-proto anchor & reg | 0.046 [0.00, 0.16] | 0.019 | 0.490 [0.46, 0.52] |
| (7) phase 2 full: + multi-aspect section floor pooling | 0.046 [0.00, 0.17] | 0.019 | 0.491 [0.46, 0.52] |

## unseen artists, local tracks (cross-artist generalisation)

pool 818 tracks, 381 relevant.

| method | NDCG@20 | Recall@50 | ROC-AUC |
|---|---|---|---|
| (1) frozen mean-cosine baseline | 0.145 [0.06, 0.25] | 0.073 | 0.589 [0.55, 0.62] |
| (2) phase 1 perceiver MIL (plain BT) | 0.249 [0.12, 0.46] | 0.071 | 0.591 [0.55, 0.63] |
| (3) phase 1 baseline (d9b5489: hardneg + InfoNCE + GRL) | 0.378 [0.21, 0.52] | 0.068 | 0.600 [0.57, 0.64] |
| (4) phase 2 step A: drop hardneg + InfoNCE + GRL | 0.315 [0.16, 0.54] | 0.073 | 0.603 [0.57, 0.64] |
| (5) phase 2 step B: + graded repeat-intensity & skip-ratio | 0.432 [0.21, 0.62] | 0.060 | 0.556 [0.51, 0.60] |
| (6) phase 2 step C: + residual frozen-proto anchor & reg | 0.328 [0.18, 0.48] | 0.079 | 0.598 [0.56, 0.63] |
| (7) phase 2 full: + multi-aspect section floor pooling | 0.327 [0.16, 0.51] | 0.076 | 0.598 [0.56, 0.63] |

## chronological stickiness: which newly heard songs became repeats

136 previews, 38 repeats (>= 2 plays).

| method | ROC-AUC |
|---|---|
| (1) frozen mean-cosine baseline | 0.581 [0.48, 0.67] |
| (2) phase 1 perceiver MIL (plain BT) | 0.567 [0.46, 0.67] |
| (3) phase 1 baseline (d9b5489: hardneg + InfoNCE + GRL) | 0.603 [0.50, 0.71] |
| (4) phase 2 step A: drop hardneg + InfoNCE + GRL | 0.568 [0.47, 0.68] |
| (5) phase 2 step B: + graded repeat-intensity & skip-ratio | 0.540 [0.43, 0.65] |
| (6) phase 2 step C: + residual frozen-proto anchor & reg | 0.619 [0.51, 0.70] |
| (7) phase 2 full: + multi-aspect section floor pooling | 0.613 [0.51, 0.69] |

## unseen-artist stickiness

11 previews, 8 repeats (>= 2 plays).

| method | ROC-AUC |
|---|---|
| (1) frozen mean-cosine baseline | 0.792 [0.22, 1.00] |
| (2) phase 1 perceiver MIL (plain BT) | 0.542 [0.13, 0.89] |
| (3) phase 1 baseline (d9b5489: hardneg + InfoNCE + GRL) | 0.833 [0.38, 1.00] |
| (4) phase 2 step A: drop hardneg + InfoNCE + GRL | 0.708 [0.31, 1.00] |
| (5) phase 2 step B: + graded repeat-intensity & skip-ratio | 0.583 [0.25, 0.90] |
| (6) phase 2 step C: + residual frozen-proto anchor & reg | 0.792 [0.22, 1.00] |
| (7) phase 2 full: + multi-aspect section floor pooling | 0.792 [0.22, 1.00] |

## protocol notes

- labels come only from real listening (youtube music watch history, last.fm when configured). takeout playlists are never read. owning a file is not a positive.
- every pool is homogeneous in audio source (only local files, or only previews), so a model cannot score well by recognising preview audio.
- preview items enter training only once played before the cutoff (their existence implies a play).
- Quod Libet cumulative counts enter chronological training ONLY when `max(last_played, last_started) < cutoff` (zero post-cutoff leakage); ratings carry no timestamp and are excluded from all offline evals.
- ACT-R uses an active-listening clock (gaps capped at 12 h) so export dropouts do not erase memory.
- `actr-recency` is a strong non-audio reference for re-listening; audio models are what matter for `new`, `sticky` and unseen-artist rows, which is where recommendations of unheard music live.
