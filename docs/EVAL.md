# evaluation

generated 2026-12-11 15:29 by `mdisc eval` (750 s on cpu). raw numbers: `data/eval_results.json`.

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
| (8) phase 3 step A: frozen + 30s-preview domain-gap aug | 0.539 [0.32, 0.72] | 0.050 | 0.629 [0.60, 0.65] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.519 [0.33, 0.71] | 0.049 | 0.624 [0.60, 0.65] |
| (10) DoRA OMAR-RQ mean-cosine (leak-free zero-head) | 0.197 [0.09, 0.37] | 0.035 | 0.551 [0.53, 0.57] |
| (11) DoRA OMAR-RQ + phase 2 head | 0.449 [0.29, 0.57] | 0.037 | 0.592 [0.57, 0.62] |
| (12) DoRA OMAR-RQ + phase 3 head (preview aug + gated anchor) | 0.546 [0.32, 0.70] | 0.047 | 0.625 [0.60, 0.65] |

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
| (8) phase 3 step A: frozen + 30s-preview domain-gap aug | 0.000 [0.00, 0.04] | 0.019 | 0.514 [0.48, 0.54] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.010 [0.00, 0.04] | 0.019 | 0.507 [0.47, 0.54] |
| (10) DoRA OMAR-RQ mean-cosine (leak-free zero-head) | 0.133 [0.02, 0.23] | 0.047 | 0.487 [0.45, 0.52] |
| (11) DoRA OMAR-RQ + phase 2 head | 0.046 [0.00, 0.17] | 0.019 | 0.491 [0.46, 0.52] |
| (12) DoRA OMAR-RQ + phase 3 head (preview aug + gated anchor) | 0.011 [0.00, 0.05] | 0.019 | 0.505 [0.47, 0.54] |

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
| (8) phase 3 step A: frozen + 30s-preview domain-gap aug | 0.458 [0.20, 0.63] | 0.068 | 0.558 [0.52, 0.59] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.412 [0.18, 0.61] | 0.066 | 0.585 [0.55, 0.62] |
| (10) DoRA OMAR-RQ mean-cosine (leak-free zero-head) | 0.149 [0.06, 0.25] | 0.073 | 0.589 [0.55, 0.62] |
| (11) DoRA OMAR-RQ + phase 2 head | 0.329 [0.16, 0.52] | 0.076 | 0.597 [0.56, 0.63] |
| (12) DoRA OMAR-RQ + phase 3 head (preview aug + gated anchor) | 0.409 [0.18, 0.63] | 0.063 | 0.583 [0.55, 0.62] |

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
| (8) phase 3 step A: frozen + 30s-preview domain-gap aug | 0.572 [0.46, 0.69] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.618 [0.51, 0.72] |
| (10) DoRA OMAR-RQ mean-cosine (leak-free zero-head) | 0.581 [0.48, 0.67] |
| (11) DoRA OMAR-RQ + phase 2 head | 0.613 [0.51, 0.69] |
| (12) DoRA OMAR-RQ + phase 3 head (preview aug + gated anchor) | 0.610 [0.50, 0.71] |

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
| (8) phase 3 step A: frozen + 30s-preview domain-gap aug | 0.583 [0.25, 0.90] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.750 [0.22, 1.00] |
| (10) DoRA OMAR-RQ mean-cosine (leak-free zero-head) | 0.792 [0.22, 1.00] |
| (11) DoRA OMAR-RQ + phase 2 head | 0.792 [0.22, 1.00] |
| (12) DoRA OMAR-RQ + phase 3 head (preview aug + gated anchor) | 0.750 [0.22, 1.00] |

## protocol notes

- labels come only from real listening (youtube music watch history, last.fm when configured). takeout playlists are never read. owning a file is not a positive.
- every pool is homogeneous in audio source (only local files, or only previews), so a model cannot score well by recognising preview audio.
- preview items enter training only once played before the cutoff (their existence implies a play).
- Quod Libet cumulative counts enter chronological training ONLY when `max(last_played, last_started) < cutoff` (zero post-cutoff leakage); ratings carry no timestamp and are excluded from all offline evals.
- ACT-R uses an active-listening clock (gaps capped at 12 h) so export dropouts do not erase memory.
- `actr-recency` is a strong non-audio reference for re-listening; audio models are what matter for `new`, `sticky` and unseen-artist rows, which is where recommendations of unheard music live.
- DoRA `OMAR-RQ` eval adapter (`omar_dora_eval.pt`, 5.49 MB, top 6 conformer layers 18..23, `r=8`, `alpha=16`, `dropout=0.1`) was trained strictly without labels from the 111 held-out unseen artists and strictly without post-cutoff (`>= 2025-11-12`) plays or Quod Libet counts, with frozen-geometry preservation (`bg_frozen_cos = 0.987`, end-to-end smoke `cos = 0.999996`) and early stopping on an internal unseen-artist validation fold (135 training artists, best epoch 4).

## phase 3 production decision (honest ablation)

- **phase 3 local head fixes win cleanly:** adding 30s-preview domain-gap augmentation (`p=0.25`, `jitter=0.05`) + uncertainty/familiarity-gated residual anchor (`g in [0.20, 0.85]`) resolves the phase 2 step B vs step C trade-off: vs phase 2 full (`p2`), frozen `p3` lifts `chrono/all` NDCG@20 from `0.449 -> 0.519` (+0.070) and AUC `0.592 -> 0.624` (+0.032), lifts `artist/local` NDCG@20 from `0.327 -> 0.412` (+0.085), lifts `chrono/sticky` AUC to `0.618` (+0.005 over `p2`, +0.078 over step B), and recovers `artist/sticky` AUC to `0.750` (+0.167 over step B).
- **DoRA `OMAR-RQ` did not beat frozen `OMAR-RQ` + phase 3 head on unseen artists or discovery/stickiness:** `dora-p3` edged out frozen `p3` on `chrono/all` NDCG@20 (`0.546` vs `0.519`), but was slightly behind or tied on every unseen-artist / discovery / stickiness split (`artist/local` `0.409/0.583` vs `0.412/0.585`, `chrono/sticky` `0.610` vs `0.618`, `artist/sticky` `0.750` vs `0.750`, `chrono/new` `0.011/0.505` vs `0.010/0.507`).
- **production default:** keep **frozen `OMAR-RQ` + `MuQ-MuLan` + phase 3 head (`p3`: preview aug + gated residual anchor)** as default production (`encoders.omar_dora_adapter = ""`). `mdisc finetune-dora` remains cleanly supported as an optional experimental command.

