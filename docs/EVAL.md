# evaluation

generated 2026-12-12 01:52 by `mdisc eval` (3493 s on cpu). raw numbers: `data/eval_results.json`.

## data

- embedded items: 10229 (3643 local tracks, 1630 previews of songs played on youtube music but not on disk)
- chronological cutoff: **2025-11-12** (train on everything before, test on 2025-11-12 .. 2026-12-11)
- chrono training set: 5137 items, 2677 with YTM plays, 0 Quod Libet pre-cutoff played, 0 Quod Libet pre-cutoff skip negatives, 1282 in-album hard negatives (4395 pairs), 42713 session co-listen pairs
- unseen-artist holdout: 111 of 600 library artists removed from training entirely (818 local tracks, 11 previews; train set has 350 Quod Libet played and 161 Quod Libet skip negatives)

every model row is a 5-member deep ensemble (mean of member z-scores). 95% bootstrap intervals in brackets.

## chronological, all local tracks (re-listening + discovery)

pool 3643 tracks, 739 relevant.

| method | NDCG@20 | Recall@50 | ROC-AUC |
|---|---|---|---|
| ACT-R recency only (no audio) | 0.853 [0.79, 0.93] | 0.066 | 0.678 [0.66, 0.70] |
| (1) frozen mean-cosine baseline | 0.197 [0.09, 0.37] | 0.035 | 0.551 [0.53, 0.57] |
| (P5-S3a) global CF SigLIP+SVD projector (zero-head cosine, audio-only) | 0.349 [0.18, 0.51] | 0.037 | 0.553 [0.53, 0.58] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.502 [0.31, 0.69] | 0.050 | 0.622 [0.60, 0.65] |
| (P5-5.1) Tier S1+S2: PU 3-tier negs + skip-contrastive + REACTA/PLE-lite 3 heads | 0.572 [0.37, 0.73] | 0.042 | 0.611 [0.59, 0.63] |
| (P5-5.2) + Tier S3: Global CF SigLIP+SVD + ACARec artist-catalog (50% drop) | 0.460 [0.32, 0.65] | 0.039 | 0.604 [0.58, 0.63] |
| (P5-5.3s) Tier S4: Energy-gated Signed MaxSim over 4-stem + K=6 temporal (no CF) | 0.522 [0.33, 0.67] | 0.042 | 0.611 [0.59, 0.64] |
| (P5-5.3c) + Tier S3(CF only, no ACARec): Signed MaxSim + 4-stem + K=6 temporal + audio-only CF | 0.494 [0.31, 0.69] | 0.042 | 0.611 [0.59, 0.64] |
| (P5-5.3a) + Tier S4: Factorized 4-stem + K=6 temporal Perceiver MIL + veto + CF + ACARec | 0.514 [0.33, 0.69] | 0.039 | 0.605 [0.58, 0.63] |
| (P5-5.3b) + Tier S4: Parameter-lean Energy-gated Signed MaxSim + veto + CF + ACARec | 0.501 [0.28, 0.68] | 0.037 | 0.621 [0.60, 0.64] |

## chronological, never-played-before local tracks (pure discovery)

pool 2460 tracks, 322 relevant.

| method | NDCG@20 | Recall@50 | ROC-AUC |
|---|---|---|---|
| (1) frozen mean-cosine baseline | 0.133 [0.02, 0.23] | 0.047 | 0.487 [0.45, 0.52] |
| (P5-S3a) global CF SigLIP+SVD projector (zero-head cosine, audio-only) | 0.065 [0.01, 0.17] | 0.043 | 0.487 [0.45, 0.52] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.017 [0.00, 0.04] | 0.022 | 0.502 [0.47, 0.54] |
| (P5-5.1) Tier S1+S2: PU 3-tier negs + skip-contrastive + REACTA/PLE-lite 3 heads | 0.000 [0.00, 0.04] | 0.016 | 0.508 [0.47, 0.54] |
| (P5-5.2) + Tier S3: Global CF SigLIP+SVD + ACARec artist-catalog (50% drop) | 0.030 [0.00, 0.08] | 0.012 | 0.485 [0.45, 0.52] |
| (P5-5.3s) Tier S4: Energy-gated Signed MaxSim over 4-stem + K=6 temporal (no CF) | 0.038 [0.00, 0.11] | 0.022 | 0.500 [0.46, 0.53] |
| (P5-5.3c) + Tier S3(CF only, no ACARec): Signed MaxSim + 4-stem + K=6 temporal + audio-only CF | 0.053 [0.00, 0.13] | 0.025 | 0.495 [0.46, 0.53] |
| (P5-5.3a) + Tier S4: Factorized 4-stem + K=6 temporal Perceiver MIL + veto + CF + ACARec | 0.009 [0.00, 0.03] | 0.006 | 0.484 [0.45, 0.51] |
| (P5-5.3b) + Tier S4: Parameter-lean Energy-gated Signed MaxSim + veto + CF + ACARec | 0.000 [0.00, 0.07] | 0.019 | 0.498 [0.46, 0.53] |

## unseen artists, local tracks (cross-artist generalisation)

pool 818 tracks, 381 relevant.

| method | NDCG@20 | Recall@50 | ROC-AUC |
|---|---|---|---|
| (1) frozen mean-cosine baseline | 0.145 [0.06, 0.25] | 0.073 | 0.589 [0.55, 0.62] |
| (P5-S3a) global CF SigLIP+SVD projector (zero-head cosine, audio-only) | 0.186 [0.07, 0.30] | 0.071 | 0.590 [0.55, 0.62] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.403 [0.19, 0.63] | 0.066 | 0.583 [0.55, 0.62] |
| (P5-5.1) Tier S1+S2: PU 3-tier negs + skip-contrastive + REACTA/PLE-lite 3 heads | 0.402 [0.19, 0.59] | 0.071 | 0.594 [0.55, 0.63] |
| (P5-5.2) + Tier S3: Global CF SigLIP+SVD + ACARec artist-catalog (50% drop) | 0.399 [0.21, 0.54] | 0.081 | 0.574 [0.54, 0.61] |
| (P5-5.3s) Tier S4: Energy-gated Signed MaxSim over 4-stem + K=6 temporal (no CF) | 0.473 [0.30, 0.61] | 0.079 | 0.586 [0.55, 0.63] |
| (P5-5.3c) + Tier S3(CF only, no ACARec): Signed MaxSim + 4-stem + K=6 temporal + audio-only CF | 0.425 [0.29, 0.60] | 0.079 | 0.574 [0.53, 0.61] |
| (P5-5.3a) + Tier S4: Factorized 4-stem + K=6 temporal Perceiver MIL + veto + CF + ACARec | 0.457 [0.23, 0.65] | 0.081 | 0.593 [0.55, 0.63] |
| (P5-5.3b) + Tier S4: Parameter-lean Energy-gated Signed MaxSim + veto + CF + ACARec | 0.399 [0.25, 0.56] | 0.076 | 0.582 [0.54, 0.62] |

## chronological stickiness: which newly heard songs became repeats

136 previews, 38 repeats (>= 2 plays).

| method | ROC-AUC |
|---|---|
| (1) frozen mean-cosine baseline | 0.581 [0.48, 0.67] |
| (P5-S3a) global CF SigLIP+SVD projector (zero-head cosine, audio-only) | 0.578 [0.47, 0.67] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.624 [0.51, 0.73] |
| (P5-5.1) Tier S1+S2: PU 3-tier negs + skip-contrastive + REACTA/PLE-lite 3 heads | 0.588 [0.48, 0.69] |
| (P5-5.2) + Tier S3: Global CF SigLIP+SVD + ACARec artist-catalog (50% drop) | 0.589 [0.48, 0.69] |
| (P5-5.3s) Tier S4: Energy-gated Signed MaxSim over 4-stem + K=6 temporal (no CF) | 0.645 [0.53, 0.75] |
| (P5-5.3c) + Tier S3(CF only, no ACARec): Signed MaxSim + 4-stem + K=6 temporal + audio-only CF | 0.624 [0.51, 0.72] |
| (P5-5.3a) + Tier S4: Factorized 4-stem + K=6 temporal Perceiver MIL + veto + CF + ACARec | 0.578 [0.47, 0.69] |
| (P5-5.3b) + Tier S4: Parameter-lean Energy-gated Signed MaxSim + veto + CF + ACARec | 0.660 [0.55, 0.75] |

## unseen-artist stickiness

11 previews, 8 repeats (>= 2 plays).

| method | ROC-AUC |
|---|---|
| (1) frozen mean-cosine baseline | 0.792 [0.22, 1.00] |
| (P5-S3a) global CF SigLIP+SVD projector (zero-head cosine, audio-only) | 0.792 [0.22, 1.00] |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.792 [0.22, 1.00] |
| (P5-5.1) Tier S1+S2: PU 3-tier negs + skip-contrastive + REACTA/PLE-lite 3 heads | 0.750 [0.13, 1.00] |
| (P5-5.2) + Tier S3: Global CF SigLIP+SVD + ACARec artist-catalog (50% drop) | 0.792 [0.22, 1.00] |
| (P5-5.3s) Tier S4: Energy-gated Signed MaxSim over 4-stem + K=6 temporal (no CF) | 0.875 [0.58, 1.00] |
| (P5-5.3c) + Tier S3(CF only, no ACARec): Signed MaxSim + 4-stem + K=6 temporal + audio-only CF | 0.708 [0.00, 1.00] |
| (P5-5.3a) + Tier S4: Factorized 4-stem + K=6 temporal Perceiver MIL + veto + CF + ACARec | 0.750 [0.29, 1.00] |
| (P5-5.3b) + Tier S4: Parameter-lean Energy-gated Signed MaxSim + veto + CF + ACARec | 0.750 [0.10, 1.00] |

## explicit skip veto: real skips vs completed plays (all artists)

pool 556 tracks (271 completed plays, 285 verified skips; 100% excluded from chrono training).

| method | Play-vs-Skip ROC-AUC | Skip PR-AUC | Skip-Suppression@20 |
|---|---|---|---|
| (1) frozen mean-cosine baseline | 0.503 [0.45, 0.56] | 0.499 | 0.750 |
| (P5-S3a) global CF SigLIP+SVD projector (zero-head cosine, audio-only) | 0.506 [0.46, 0.56] | 0.500 | 0.800 |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.612 [0.56, 0.66] | 0.576 | 0.800 |
| (P5-5.1) Tier S1+S2: PU 3-tier negs + skip-contrastive + REACTA/PLE-lite 3 heads | 0.591 [0.55, 0.63] | 0.556 | 0.750 |
| (P5-5.2) + Tier S3: Global CF SigLIP+SVD + ACARec artist-catalog (50% drop) | 0.628 [0.58, 0.67] | 0.595 | 0.900 |
| (P5-5.3s) Tier S4: Energy-gated Signed MaxSim over 4-stem + K=6 temporal (no CF) | 0.594 [0.55, 0.64] | 0.562 | 0.750 |
| (P5-5.3c) + Tier S3(CF only, no ACARec): Signed MaxSim + 4-stem + K=6 temporal + audio-only CF | 0.605 [0.56, 0.65] | 0.571 | 0.700 |
| (P5-5.3a) + Tier S4: Factorized 4-stem + K=6 temporal Perceiver MIL + veto + CF + ACARec | 0.625 [0.58, 0.67] | 0.595 | 0.900 |
| (P5-5.3b) + Tier S4: Parameter-lean Energy-gated Signed MaxSim + veto + CF + ACARec | 0.639 [0.59, 0.68] | 0.593 | 0.850 |

## explicit skip veto: real skips vs completed plays (within liked artists)

pool 432 tracks (225 completed plays, 207 verified skips; 100% excluded from chrono training).

| method | Play-vs-Skip ROC-AUC | Skip PR-AUC | Skip-Suppression@20 |
|---|---|---|---|
| (1) frozen mean-cosine baseline | 0.525 [0.48, 0.58] | 0.489 | 0.750 |
| (P5-S3a) global CF SigLIP+SVD projector (zero-head cosine, audio-only) | 0.527 [0.48, 0.58] | 0.489 | 0.800 |
| (9) phase 3 full (frozen): + preview aug + gated residual anchor | 0.610 [0.56, 0.67] | 0.545 | 0.800 |
| (P5-5.1) Tier S1+S2: PU 3-tier negs + skip-contrastive + REACTA/PLE-lite 3 heads | 0.576 [0.52, 0.63] | 0.516 | 0.750 |
| (P5-5.2) + Tier S3: Global CF SigLIP+SVD + ACARec artist-catalog (50% drop) | 0.629 [0.58, 0.68] | 0.569 | 0.900 |
| (P5-5.3s) Tier S4: Energy-gated Signed MaxSim over 4-stem + K=6 temporal (no CF) | 0.592 [0.54, 0.65] | 0.534 | 0.750 |
| (P5-5.3c) + Tier S3(CF only, no ACARec): Signed MaxSim + 4-stem + K=6 temporal + audio-only CF | 0.600 [0.55, 0.66] | 0.536 | 0.700 |
| (P5-5.3a) + Tier S4: Factorized 4-stem + K=6 temporal Perceiver MIL + veto + CF + ACARec | 0.635 [0.58, 0.68] | 0.571 | 0.850 |
| (P5-5.3b) + Tier S4: Parameter-lean Energy-gated Signed MaxSim + veto + CF + ACARec | 0.625 [0.58, 0.68] | 0.549 | 0.850 |

## session/next-cross-artist (Tier A: tiny HSTU vs zero-param exp-decay centroid, strictly different artist)

base static ranker: `p5-stem-temporal`. strictly `< 2025-11-12` train (21448 transitions), `>= 2025-11-12` test (2000 transitions over 3643 local tracks).

| method | Hit@20 | NDCG@20 | MRR |
|---|---|---|---|
| static global ranker | 0.052 | 0.024 | 0.020 |
| zero-param exp-decay session centroid + skip-subtraction | 0.119 | 0.069 | 0.059 |
| static + exp-decay centroid blended | 0.054 | 0.027 | 0.023 |
| tiny HSTU causal session transformer only (d=128) | 0.069 | 0.040 | 0.035 |
| static + tiny HSTU blended (alpha=0.5) | 0.101 | 0.059 | 0.051 |

## chronological in-session next-track (all non-repeat transitions)

base static ranker: `p5-stem-temporal`. strictly `< 2025-11-12` train (21448 transitions), `>= 2025-11-12` test (2000 transitions over 3643 local tracks).

| method | Hit@20 | NDCG@20 | MRR |
|---|---|---|---|
| static global ranker | 0.083 | 0.039 | 0.032 |
| zero-param exp-decay session centroid + skip-subtraction | 0.119 | 0.066 | 0.057 |
| static + exp-decay centroid blended | 0.091 | 0.043 | 0.036 |
| tiny HSTU causal session transformer only (d=128) | 0.257 | 0.208 | 0.197 |
| static + tiny HSTU blended (alpha=0.5) | 0.295 | 0.224 | 0.206 |

## protocol notes

- labels come only from real listening (youtube music watch history, last.fm when configured). takeout playlists are never read. owning a file is not a positive.
- every pool is homogeneous in audio source (only local files, or only previews), so a model cannot score well by recognising preview audio.
- preview items enter training only once played before the cutoff (their existence implies a play).
- Quod Libet cumulative counts enter chronological training ONLY when `max(last_played, last_started) < cutoff` (zero post-cutoff leakage); ratings carry no timestamp and are excluded from all offline evals.
- ACT-R uses an active-listening clock (gaps capped at 12 h) so export dropouts do not erase memory.
- `actr-recency` is a strong non-audio reference for re-listening; audio models are what matter for `new`, `sticky` and unseen-artist rows, which is where recommendations of unheard music live.

## phase 5 ablation summary & production selection

- **production winner (`VARIANTS["full"] = p5-stem-temporal`)**: parameter-lean energy-gated **Signed MaxSim** (`arch="signed_maxsim"`) over 4-stem `HTDemucs` + `K=6` `OMAR-RQ` temporal sub-tokens + 16-dim dynamics + RMS stem energy gates + homogeneous bottom-quantile PU-safe negatives + skip-contrastive repulsion + `REACTA`/`PLE`-lite 3 heads. beats Phase 3 (`p3`) simultaneously on all 5 core benchmarks:
  - `chrono/all` NDCG@20: `0.502 -> 0.522` (`+0.020`)
  - `chrono/new` NDCG@20: `0.017 -> 0.038` (`2.2x`)
  - `chrono/sticky` ROC-AUC: `0.624 -> 0.645` (`+0.021`)
  - `artist/local` NDCG@20 (100% unseen artists): `0.403 -> 0.473` (`+0.070`, Recall@50 `0.066 -> 0.079`)
  - `artist/sticky` ROC-AUC (100% unseen artists): `0.792 -> 0.875` (`+0.083`)
- **Signed MaxSim vs Factorized Perceiver MIL (`p5-perceiver-v2`)**: parameter-lean Signed MaxSim beat the heavier Factorized Perceiver MIL on `chrono/all` (`0.522` vs `0.514`), `chrono/new` (`0.038` vs `0.009`), `chrono/sticky` (`0.645` vs `0.578`), `artist/local` (`0.473` vs `0.457`), and `artist/sticky` (`0.875` vs `0.750`) while training 30% faster; `p5-perceiver-v2` is kept as an opt-in ablation variant only.
- **Global CF SigLIP+SVD Projector & `ACARec` (`cf-proj-cosine`, `p5-maxsim-cf`, `p5-maxsim-v2`)**: standalone zero-head `cf-proj-cosine` gave a large pure-audio lift over `mean-cosine` (`chrono/all` `0.197 -> 0.349` [+77%], unseen `artist/local` `0.145 -> 0.186` [+28%]), and `p5-maxsim-v2` hit the highest `chrono/sticky` (`0.660`) and `veto/skip-vs-play` (`0.639`, `within-liked` `0.625`). However, adding `ACARec` degraded unseen-artist `artist/local` (`0.473 -> 0.399`) due to seen-vs-unseen artist-token shift, and pure audio-only `p5-maxsim-cf` (`0.425` `artist/local`, `0.624` `chrono/sticky`) still trailed `p5-stem-temporal` (`0.473` / `0.645`). Both CF variants remain opt-in and are disabled in default `full`.
- **Session / Mood Context (`session/next-cross-artist`)**: on 2,000 strictly different-artist in-session transitions, zero-parameter **exponential-decay session centroid + skip-subtraction** (`Hit@20 = 0.119`, `NDCG@20 = 0.069`, `MRR = 0.059`, `3.0x` static MRR) beat the trained tiny HSTU causal transformer (`Hit@20 = 0.101`, `MRR = 0.051`), even though HSTU won on all-artist transitions (`0.295` vs `0.119`). Live `--session` therefore defaults to zero-param `exp_centroid` (with `mode="hstu"` opt-in).
- **Lorentz / Hyperbolic Cones**: dropped up-front per `docs/FRONTIER_RESEARCH.md` (Riemannian instability for negligible gain at 192-256d / 10k catalog scale).
- **Important PU-negative domain lesson**: injecting YouTube `outside full_3x15s` tracks into `source == 0` local FLAC training induced a FLAC-vs-YouTube codec shortcut (`chrono/all` dropped to `0.391`); restricting PU negatives to the homogeneous bottom-30% acoustically distant local FLACs eliminated the codec shortcut completely.

