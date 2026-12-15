"""Phase 9 (`#581`) Raw-Embedding Cross-Attention User-Taste Transformer.

Pure audio-generalizing user-taste modeling operating directly on raw `encoder_v2_base`
embeddings (`stream_compact`, `trajectory`, `dynamics_16`, `stem_active`) with:
  - Zero item-ID lookup tables (100% zero-shot cold-start generalization).
  - Continuous implicit engagement tokenization (completion ratio / skip-time, play count,
    multi-scale recency, inter-event gaps, session boundaries).
  - Causal pure-`bf16` RoPE + `DIFF V2` + `QK-Norm` user history transformer.
  - Multi-query cross-attention + ColBERT-style multi-token song-section `MaxSim` head.
  - Explicit token-level negative skip-veto head (`veto <= 0`, exact 0 when no skips).
  - Clean end-to-end audio-to-taste fine-tuning hook for unfreezing top `N` `encoder_v2_base` layers.
  - Zero-leakage `290k-1M+` multi-source memmap user sequence packer and `eval_harness.py` wiring.
"""

from eigenrhythm.taste_xfmr.data_packer import (
    SECTION_SPAN_MODES,
    InteractionEvent,
    MemmapSequenceShardReader,
    PackerConfig,
    UserSequenceRecord,
    ZeroLeakageBlocklist,
    ZeroLeakagePackError,
    assert_chronological_section_contract,
    collapse_artist_text,
    extract_artist_keys,
    inventory_local_user_datasets,
    iter_lfm2b_tsv,
    iter_listenbrainz_jsonl,
    iter_spotify_mpd_slices,
    iter_wave3_surgical_csr,
    normalize_artist,
    normalize_title,
    pack_user_sequences,
)
from eigenrhythm.taste_xfmr.model import (
    AudioToTasteBridge,
    CausalDiffV2Attention,
    CrossDiffV2Attention,
    CrucibleSessionScoringHead,
    ImplicitEngagement,
    ImplicitEngagementTokenizer,
    MaxSimScoringHead,
    RawAudioSectionTokenizer,
    SkipVetoHead,
    TasteTransformerBlock,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
    build_heard_section_mask,
    compute_causal_session_geometry,
    configure_end_to_end_finetuning,
    pool_track_section_vectors,
)

_LAZY_TRAIN_EXPORTS = frozenset({
    "CatalogAudioStore",
    "PackedTasteSequenceDataset",
    "TasteLossConfig",
    "TasteModelEMA",
    "TastePreflightConfig",
    "TastePreflightError",
    "TasteTrainConfig",
    "TasteXfmrLoss",
    "TasteXfmrRankerPlugin",
    "build_taste_dataloaders",
    "collate_taste_batch",
    "estimate_taste_xfmr_step_flops",
    "evaluate_taste_xfmr_bits",
    "evaluate_val_loader_bits",
    "push_checkpoint_to_hf",
    "run_taste_preflight_gate",
    "save_catalog_audio_npz",
    "train_taste_xfmr",
})


def __getattr__(name: str):
    if name in _LAZY_TRAIN_EXPORTS:
        from eigenrhythm.taste_xfmr import train as _train

        return getattr(_train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "SECTION_SPAN_MODES",
    "AudioToTasteBridge",
    "CatalogAudioStore",
    "CausalDiffV2Attention",
    "CrossDiffV2Attention",
    "CrucibleSessionScoringHead",
    "ImplicitEngagement",
    "ImplicitEngagementTokenizer",
    "InteractionEvent",
    "MaxSimScoringHead",
    "MemmapSequenceShardReader",
    "PackedTasteSequenceDataset",
    "PackerConfig",
    "RawAudioSectionTokenizer",
    "SkipVetoHead",
    "TasteLossConfig",
    "TasteModelEMA",
    "TastePreflightConfig",
    "TastePreflightError",
    "TasteTrainConfig",
    "TasteTransformerBlock",
    "TasteXfmrConfig",
    "TasteXfmrLoss",
    "TasteXfmrRankerPlugin",
    "TrackAudioFeatures",
    "UserSequenceRecord",
    "UserTasteTransformer",
    "ZeroLeakageBlocklist",
    "ZeroLeakagePackError",
    "assert_chronological_section_contract",
    "build_heard_section_mask",
    "build_taste_dataloaders",
    "collapse_artist_text",
    "collate_taste_batch",
    "compute_causal_session_geometry",
    "configure_end_to_end_finetuning",
    "estimate_taste_xfmr_step_flops",
    "evaluate_taste_xfmr_bits",
    "evaluate_val_loader_bits",
    "extract_artist_keys",
    "inventory_local_user_datasets",
    "iter_lfm2b_tsv",
    "iter_listenbrainz_jsonl",
    "iter_spotify_mpd_slices",
    "iter_wave3_surgical_csr",
    "normalize_artist",
    "normalize_title",
    "pack_user_sequences",
    "pool_track_section_vectors",
    "push_checkpoint_to_hf",
    "run_taste_preflight_gate",
    "save_catalog_audio_npz",
    "train_taste_xfmr",
]
