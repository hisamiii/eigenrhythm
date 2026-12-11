# evaluation

generated 2026-12-11 12:36 by `mdisc eval` (403 s on cpu). raw numbers: `data/eval_results.json`.

## data

- embedded items: 5549 (3643 local tracks, 1633 previews of songs played on youtube music but not on disk)
- chronological cutoff: **2026-09-03** (train on everything before, test on 2026-09-03 .. 2026-12-11)
- chrono training set: 5207 items, 2019 with plays, 492 in-album hard negatives (952 pairs), 30314 session co-listen pairs
- unseen-artist holdout: 111 of 600 library artists removed from training entirely (818 local tracks, 11 previews)

every model row is a 5-member deep ensemble (mean of member z-scores). 95% bootstrap intervals in brackets.

## chronological, all local tracks (re-listening + discovery)

pool 3643 tracks, 221 relevant.

| method | NDCG@20 | Recall@50 | ROC-AUC |
|---|---|---|---|
| ACT-R recency only (no audio) | 0.603 [0.47, 0.77] | 0.186 | 0.843 [0.81, 0.88] |
| (1) frozen mean-cosine baseline | 0.202 [0.09, 0.42] | 0.113 | 0.727 [0.69, 0.76] |
| (2) multi-depth perceiver MIL (plain BT) | 0.454 [0.32, 0.61] | 0.136 | 0.783 [0.75, 0.82] |
| (3) full model | 0.477 [0.35, 0.62] | 0.149 | 0.831 [0.80, 0.86] |
| full minus in-album hard negatives | 0.456 [0.32, 0.59] | 0.158 | 0.814 [0.78, 0.85] |
| full minus session InfoNCE | 0.529 [0.39, 0.65] | 0.145 | 0.834 [0.80, 0.87] |
| full minus artist GRL | 0.478 [0.35, 0.62] | 0.149 | 0.831 [0.80, 0.86] |
| full minus ACT-R (weights + head) | 0.521 [0.39, 0.65] | 0.145 | 0.788 [0.76, 0.82] |

## chronological, never-played-before local tracks (pure discovery)

pool 3188 tracks, 59 relevant.

| method | NDCG@20 | Recall@50 | ROC-AUC |
|---|---|---|---|
| (1) frozen mean-cosine baseline | 0.000 [0.00, 0.05] | 0.051 | 0.603 [0.52, 0.68] |
| (2) multi-depth perceiver MIL (plain BT) | 0.017 [0.00, 0.09] | 0.068 | 0.577 [0.49, 0.66] |
| (3) full model | 0.000 [0.00, 0.04] | 0.034 | 0.616 [0.54, 0.69] |
| full minus in-album hard negatives | 0.043 [0.00, 0.12] | 0.051 | 0.610 [0.53, 0.69] |
| full minus session InfoNCE | 0.065 [0.00, 0.14] | 0.034 | 0.617 [0.53, 0.70] |
| full minus artist GRL | 0.000 [0.00, 0.04] | 0.034 | 0.616 [0.54, 0.69] |
| full minus ACT-R (weights + head) | 0.020 [0.00, 0.07] | 0.034 | 0.578 [0.49, 0.66] |

## unseen artists, local tracks (cross-artist generalisation)

pool 818 tracks, 173 relevant.

| method | NDCG@20 | Recall@50 | ROC-AUC |
|---|---|---|---|
| (1) frozen mean-cosine baseline | 0.224 [0.07, 0.40] | 0.121 | 0.684 [0.65, 0.72] |
| (2) multi-depth perceiver MIL (plain BT) | 0.341 [0.14, 0.52] | 0.127 | 0.649 [0.60, 0.69] |
| (3) full model | 0.288 [0.12, 0.48] | 0.121 | 0.674 [0.63, 0.72] |
| full minus in-album hard negatives | 0.437 [0.25, 0.63] | 0.110 | 0.688 [0.64, 0.73] |
| full minus session InfoNCE | 0.299 [0.18, 0.51] | 0.150 | 0.679 [0.64, 0.72] |
| full minus artist GRL | 0.288 [0.12, 0.48] | 0.121 | 0.674 [0.63, 0.72] |
| full minus ACT-R (weights + head) | 0.295 [0.15, 0.52] | 0.139 | 0.682 [0.64, 0.73] |

## chronological stickiness: which newly heard songs became repeats

69 previews, 4 repeats (>= 2 plays).

| method | ROC-AUC |
|---|---|
| (1) frozen mean-cosine baseline | 0.681 [0.51, 0.84] |
| (2) multi-depth perceiver MIL (plain BT) | 0.454 [0.17, 0.75] |
| (3) full model | 0.519 [0.23, 0.77] |
| full minus in-album hard negatives | 0.515 [0.17, 0.77] |
| full minus session InfoNCE | 0.450 [0.22, 0.65] |
| full minus artist GRL | 0.519 [0.23, 0.77] |
| full minus ACT-R (weights + head) | 0.458 [0.17, 0.69] |

## unseen-artist stickiness

11 previews, 8 repeats (>= 2 plays).

| method | ROC-AUC |
|---|---|
| (1) frozen mean-cosine baseline | 0.792 [0.22, 1.00] |
| (2) multi-depth perceiver MIL (plain BT) | 0.542 [0.00, 0.96] |
| (3) full model | 0.583 [0.00, 1.00] |
| full minus in-album hard negatives | 0.583 [0.00, 1.00] |
| full minus session InfoNCE | 0.583 [0.00, 1.00] |
| full minus artist GRL | 0.583 [0.00, 1.00] |
| full minus ACT-R (weights + head) | 0.542 [0.00, 1.00] |

## protocol notes

- labels come only from real listening (youtube music watch history, last.fm when configured). takeout playlists are never read. owning a file is not a positive.
- every pool is homogeneous in audio source (only local files, or only previews), so a model cannot score well by recognising preview audio.
- preview items enter training only once played before the cutoff (their existence implies a play).
- ACT-R uses an active-listening clock (gaps capped at 12 h) so export dropouts do not erase memory.
- `actr-recency` is a strong non-audio reference for re-listening; audio models are what matter for `new`, `sticky` and unseen-artist rows, which is where recommendations of unheard music live.
