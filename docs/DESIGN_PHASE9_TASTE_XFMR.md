# Phase 9 (`#581`): 10M-50M Raw-Embedding Cross-Attention User-Taste Transformer

## 1. Frontier Research Motivation

Phase 8 established that linear/shallow per-user heads over averaged track vectors plateau well below the empirical Bayes optimal `bits_per_play` ceiling on pure-audio (`0% CF`) cold-start discovery (`bench_p6`, `bench_underground_1k`, and sealed `Spotify MPD`). Two structural bottlenecks dominate that gap:

1. **Vector collapse at both the song and user levels**: averaging a song into a single global vector destroys localized hooks (drop, vocal timbre, rhythmic switchup), and averaging a user into a single centroid conflates distinct listening facets and ignores temporal session context.
2. **Missing implicit negative signal**: real listeners do not click explicit thumbs-up/down buttons; they reveal taste through continuous completion ratio / skip-time (`0.0..1.0`), repeat plays, recency, and session boundaries. A single hated acoustic element (e.g., grating vocal timbre or undesired sub-genre instrumentation) should veto a candidate even when its global cosine similarity looks reasonable.

Phase 9 (`#581`) addresses both bottlenecks with a scalable **10M (`base`) / ~46M (`large`)** pure-`bf16` **Raw-Embedding Cross-Attention User-Taste Transformer** that contains **zero item-ID lookup tables** and operates directly on raw `encoder_v2_base` audio outputs.

---

## 2. Architecture (`src/eigenrhythm/taste_xfmr/model.py`)

```mermaid
flowchart LR
    A["Raw encoder_v2_base features (stream_compact 5x6x256, trajectory 6, dynamics_16, stem_active 6x4)"] --> B["RawAudioSectionTokenizer (stem-gated K=6 sections + track token)"]
    E["ImplicitEngagementTokenizer (completion, play_count, recency, delta_t, session_boundary)"] --> C["Causal RoPE + DIFF V2 + QK-Norm History Stack"]
    B --> C
    C --> D["Multi-Query Positive Cross-Attention DIFF V2 (M_pos taste facets)"]
    C --> F["Token-Level SkipVetoHead Cross-Attention (M_neg prototypes over skipped K-sections)"]
    B --> F
    B --> G["Candidate Song K=6 Section Tokens (L2-normalized)"]
    D --> H["MaxSimScoringHead (ColBERT late interaction)"]
    G --> H
    F --> I["Bounded Skip Veto Penalty (-max_veto <= veto <= 0)"]
    G --> I
    H --> J["Calibrated Logit = (pos_score + veto_penalty) / tau"]
    I --> J
```

### 2.1 Zero Item-ID Contract & Raw `encoder_v2_base` Inputs
- Strictly **zero `nn.Embedding` item-ID tables** (`model.assert_no_item_id_tables()`). Permuting catalog IDs leaves scores mathematically invariant, guaranteeing 100% zero-shot cold-start generalization to unseen tracks and unseen artists.
- Exact `encoder_v2_base` feature contract (`TrackAudioFeatures`):
  - `stream_compact`: `(..., 5, 6, 256)` (`mix, drums, bass, other, vocals` across `K=6` temporal song sections)
  - `stem_active`: `(..., 6, 4)` (`drums, bass, other, vocals` activity gates per section; non-mix stems are softly gated by `0.25 + 0.75 * stem_active`)
  - `trajectory`: `(..., 6)` (`bar_switchup`, `section_evolution`, `peak_drop_jump`, `stem_breathing`, `crest_punch`, `stereo_width`)
  - `dynamics_16`: `(..., 16)` preserving the non-negotiable invariant `dynamics_16[..., 8] = mix_db`
  - Optional `global_acoustic`: `(..., D_glob)` when global acoustic heads (`mulan`, `clap2`, `mert`) are appended.

### 2.2 Parameter Presets (64-Aligned Tensor Core Dimensions)

| Preset | `d_model` | `d_section` | `n_heads` | `ffn_dim` | `n_layers` | `pos_cross` | `neg_cross` | `M_pos / M_neg` | Exact Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tiny` (tests) | 128 | 64 | 4 | 256 | 2 | 1 | 1 | 4 / 2 | 1,106,780 (1.11M) |
| `base` (~10M) | 320 | 256 | 5 | 896 | 3 | 2 | 1 | 8 / 4 | 10,268,842 (10.27M) |
| `large` (~46M) | 512 | 384 | 8 | 1536 | 6 | 3 | 2 | 12 / 6 | 46,451,364 (46.45M) |

### 2.3 Implicit Engagement Tokenization (`ImplicitEngagementTokenizer`)
Encodes 18 continuous behavioral features per history event without explicit like/dislike clicks:
- Completion ratio `c`, `c^2`, soft skip severity `clamp((tau_skip - c) / tau_skip, 0, 1)`, binary skip (`c < 0.30`), and full-listen indicator (`c >= 0.80`).
- Repeat intensity `log1p(play_count) / 4` and saturated play signal `log1p(c) / (1 + log1p(c))`.
- Multi-scale log recency (`1m, 1h, 1d, 1w, 30d`) and multi-scale inter-event delta (`10s, 1m, 10m, 1h, 1d`).
- Session boundary flag modulated via FiLM (`scale, shift`) + learned session-boundary embedding.

### 2.4 Causal RoPE + `DIFF V2` + `QK-Norm` Backbone
- Matches `encoder_v2`'s promoted `DIFF V2` differential attention (`o1 - sigmoid(lambda(x)) * o2`) with per-head fp32-safe `RMSNorm` QK-Norm and RoPE.
- Causal masking strictly enforces `j <= i & hist_mask[b, j]` with padded-row self-diagonal guarding so padded or short sequences never produce NaN gradients and future history items have exact `0.0` influence on earlier representations.

### 2.5 Multi-Token Song-Section `MaxSim` & Token-Level Skip-Veto Head
- **Positive `MaxSim` (`MaxSimScoringHead`)**: `M_pos` learned taste-facet queries cross-attend over contextualized history (`CrossDiffV2Attention` with engagement key bias), then score candidate songs via ColBERT late interaction over `K=6` L2-normalized section tokens:
  `pos_score(u, c) = scale * sum_m w_m * max_{k in 0..K-1} <q_{u,m}, s_{c,k}>`.
- **Token-Level Negative Skip-Veto (`SkipVetoHead`)**: `M_neg` learned negative-taste prototypes cross-attend directly over the `T * K` individual section tokens of skipped history events (`completion_ratio < skip_threshold`), fused with session context and skip severity. Candidate veto penalty is:
  `veto(u, c) = -max_veto * tanh(softplus(beta * (neg_match - margin)) / max_veto) * I[has_skips(u)]`.
  This mathematically guarantees `-max_veto <= veto <= 0.0`, exact `0.0` when a user has no skips, and strict monotonicity as a candidate's worst-matching section aligns with skipped acoustic elements.

### 2.6 End-to-End Audio-to-Taste Fine-Tuning Hook
`AudioToTasteBridge` and `configure_end_to_end_finetuning(audio_encoder, unfreeze_top_n)` cleanly freeze `encoder_v2_base` (`unfreeze_top_n=0`, `no_grad` feature extraction) or unfreeze strictly the top `N` `PureRoPEDiffV2Block` layers + readout heads (`unfreeze_top_n > 0`) for Phase 9.2 joint audio-to-taste fine-tuning.

---

## 3. Losses, `eval_harness.py` Wiring & High-MFU Colab Orchestration

- **Multi-objective loss (`src/eigenrhythm/taste_xfmr/train.py`)**:
  1. Listwise / sampled-softmax cross-entropy (`-sum_i y_i log softmax(logits - log_q)`), directly minimizing `bits_per_play`.
  2. Top-`K` hard-negative InfoNCE over the highest-scoring non-positive candidates per user.
  3. Explicit skip-veto ranking margin loss (`relu(margin + veto_skip - veto_pos)` + positive non-veto anchor + combined score margin).
  4. Multi-query off-diagonal orthogonality regularizer preventing `M_pos` query collapse.
- **`eval_harness.py` integration**: `TasteXfmrRankerPlugin` implements `RankerPlugin` (`fit` / `score` / `latency_ms`), and `evaluate_taste_xfmr_bits(...)` calibrates scalar softmax temperature `tau` strictly on disjoint validation users via `calibrate_softmax_temperature(...)` before computing held-out `bits_per_play`, `bits_saved_vs_uniform`, and `bits_saved_vs_pop` via `compute_bits_per_play_metrics(...)` + `run_hard_gates(...)`.
- **Real shard training loop & HF shard sync**: `CatalogAudioStore`, `PackedTasteSequenceDataset`, `build_taste_dataloaders`, `TasteModelEMA`, and `train_taste_xfmr(...)` implement multi-step/multi-epoch `bf16` + `AdamW` + cosine warmup training with periodic EMA validation `bits_per_play`, atomic checkpoint save/resume (`ckpt_latest.pt`, `ckpt_best.pt`, `ckpt_step_*.pt`), and optional incremental HF checkpoint pushes; `scripts/train_taste_xfmr_colab.py` downloads `hf_shards_prefix` via `snapshot_download` and fails closed on `$SHARD_DIR/manifest.json` before invoking training.
- **30s Preflight Gate & Colab Safety (`scripts/train_taste_xfmr_colab.py`)**:
  - Reuses `#550` multi-round GPU sniping `("G4", "A100:HM", "A100", "H100")` (`L4` strictly forbidden in round 1; `T4` always forbidden).
  - Never calls `colab stop --all`, never touches `[?]` sessions, and enforces `stop_on_exception=False` (warm VM preserved on any error).
  - Fail-closed 30s preflight gate (`run_taste_preflight_gate`) checks zero-leakage manifest audit, Gate 4 neural health (`< 5%` dead grads, zero NaN/Inf), deterministic checkpoint save+reload parity (`max_param_diff == 0.0`, `loss_diff <= 1e-4`), and sustained BF16 MFU% before committing GPU CUs.

---

## 4. Zero-Leakage `290k-1M+` Sequence Packer & Local Data Inventory

### 4.1 Verified Local Disk Inventory (`scripts/pack_taste_sequences.py --inventory-only`)

| Dataset | Role | Track Users / Interactions | Artist Users / Interactions | Timestamps / Real Skips |
|---|---|---:|---:|---|
| `wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz` | Trainable (5 sources) | 108,917 / 7,528,999 | 340,235 / 17,948,496 | Count-only CSR (synthetic timeline + optional tagged synthetic skips) |
| `wave3_hygiene/external_lb_wave3_ug1k_clean_surgical.npz` | Trainable (5 sources) | 46,720 / 604,816 | 258,383 / 7,872,609 | Count-only CSR |
| `wave3_dataprep/external_lb_wave3_p6.npz` (pre-hygiene) | Superseded by surgical | 121,423 / 8,257,677 | 352,080 / 18,026,308 | Count-only CSR |
| `wave3_dataprep/external_lb_wave3_ug1k.npz` (pre-hygiene) | Superseded by surgical | 64,217 / 643,796 | 290,539 / 7,966,512 | Count-only CSR |
| `bench_p6/corpus.sqlite` (`mode=ro`) | **Eval / Blocklist only** | 939 users (258 qual) / 89,181 | 11,500 catalog tracks | Blocked from training |
| `bench_underground_1k/corpus.sqlite` (`mode=ro`) | **Eval / Blocklist only** | 1,000 users / 2,351,510 | 25,200 catalog tracks | Blocked from training |
| `academic_suite/spotify_mpd_sealed/` | **Eval / Blocklist only** | 3,000 playlists (`tr/va/te`) | 100 disjoint MPD eval slices | Blocked from training |
| `library.db` (`mode=ro`) | **Personal Eval only** | 3,643 tracks / 80,671 YTM + 18,491 LFM | 2,619 sessions, 0 skip_events | Never used in global pretraining |
| Raw `LFM-2b` / full `MPD` / full `ListenBrainz` dumps | 1M+ Streaming Hooks | Not on laptop disk | Supported via `iter_lfm2b_tsv`, `iter_spotify_mpd_slices`, `iter_listenbrainz_jsonl` | Real timestamps & real completion/skip ratios supported |

### 4.2 Zero-Leakage Blocklist Enforcement (`ZeroLeakageBlocklist`)
Assembled strictly read-only (`mode=ro`) from `wave3_blocklist.json`, `fast_pack_p6f.npz`, `bench_p6/corpus.sqlite`, `bench_underground_1k/corpus.sqlite`, `library.db`, `sealed_mpd_split.npz`, and `sealed_mpd_manifest.json` using hardened Wave-3 normalization (NFKD diacritic stripping preserving kana dakuten, ligature folding, punctuation & leading `"the "` stripping, collaboration splitting, and `>=4`-char collapsed artist keys, verified at `0 / 2,049` `bench_p6` `held_r6` and `0 / 25,200` `ug1k` raw track bypasses):
- **Users blocked**: `1,934` normalized eval usernames (`bench_p6` + `ug1k`), `1,000` `p6` eval orig IDs, `3,000` sealed MPD playlist IDs, `100` disjoint MPD eval slices.
- **Tracks / Artists blocked (0%-CF pure-audio isolation)**: `2,049` `bench_p6` `held_r6` unseen-artist track indices (`1,213` artists), `18,955` normalized eval artists, `27,225` `artist|||title` keys, `15,799` recording MBIDs, `19,009` artist MBIDs.
- **Fail-closed post-pack audit**: `pack_user_sequences(...)` verifies `overlap_eval_users == 0` and `overlap_eval_tracks == 0`, enforces `max(hist_ts) <= min(target_ts)`, and writes SHA-256 blocklist fingerprints into `manifest.json` alongside zero-copy `.npy` memmap shards (`MemmapSequenceShardReader`).
