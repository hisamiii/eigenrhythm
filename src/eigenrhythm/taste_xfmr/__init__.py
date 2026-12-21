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
    CATALOG_NAME_TO_ID,
    ID_TO_CATALOG_NAME,
    SECTION_SPAN_MODES,
    CatalogManifestIndex,
    CatalogTrackMeta,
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
    iter_remapped_surgical_csr,
    iter_spotify_mpd_slices,
    iter_wave3_surgical_csr,
    normalize_artist,
    normalize_title,
    pack_user_sequences,
)
from eigenrhythm.taste_xfmr.dpo import (
    TasteDPOForwardLossModule,
    TasteXfmrDPOConfig,
    TasteXfmrDPOLoss,
    compute_inverse_pop_novelty_weights,
    is_implicit_skip,
    mine_dpo_preference_indices,
)
from eigenrhythm.taste_xfmr.model import (
    ASPECT_NAMES_6,
    AudioToTasteBridge,
    CausalDiffV2Attention,
    CrossDiffV2Attention,
    CrucibleSessionScoringHead,
    ImplicitEngagement,
    ImplicitEngagementTokenizer,
    MaxSimScoringHead,
    MultiAspectColBERTScoringHead,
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
    "DEFAULT_P9_HF_CKPT_PREFIX",
    "CatalogAudioStore",
    "PackedTasteSequenceDataset",
    "TasteForwardLossModule",
    "TasteLossConfig",
    "TasteModelEMA",
    "TastePreflightConfig",
    "TastePreflightError",
    "TasteTrainConfig",
    "TasteXfmrLoss",
    "TasteXfmrRankerPlugin",
    "assert_state_dict_finite",
    "batch_has_skip_supervision",
    "build_taste_dataloaders",
    "build_taste_optimizer_param_groups",
    "call_taste_forward_loss_module",
    "collate_taste_batch",
    "compute_null_safe_ranking_metrics",
    "estimate_taste_xfmr_step_flops",
    "evaluate_taste_xfmr_bits",
    "evaluate_val_loader_bits",
    "load_taste_checkpoint",
    "maybe_compile_taste_module",
    "push_checkpoint_to_hf",
    "run_taste_preflight_gate",
    "save_catalog_audio_npz",
    "save_taste_checkpoint",
    "train_taste_xfmr",
    "validate_p9_hf_ckpt_prefix",
})

_LAZY_EVAL_BRIDGE_EXPORTS = frozenset({
    "encode_catalog_sections",
    "evaluate_scores_apples_to_apples",
    "evaluate_tastexfmr_on_bench_p6",
    "evaluate_tastexfmr_on_ug1k",
    "format_comparison_markdown",
    "load_reference_baselines",
    "load_tastexfmr_from_checkpoint",
    "score_user_histories_with_tastexfmr",
})

_LAZY_GRADCACHE_EXPORTS = frozenset({
    "AlignedFrontendStore",
    "EncoderMicroBatchForward",
    "GradCacheCoTrainConfig",
    "GradCacheCoTrainer",
    "GradCacheNaNError",
    "InMemoryFrontendStore",
    "PackedUniqueTrackBatch",
    "TasteGradCacheForwardLossModule",
    "assert_no_catalog_buffer_leakage",
    "build_encoder_layerwise_param_groups",
    "configure_gradcache_encoder_unfreezing",
    "load_models_for_cotrain",
    "load_ordered_track_ids_from_manifest",
    "pack_unique_track_batch",
    "resolve_active_audio_fields",
    "save_cotrain_checkpoints",
    "stage1_anchor_loss",
})

_LAZY_MULTIPLIER_EXPORTS = frozenset({
    "BestRecipe",
    "ComputeMultiplierHarness",
    "DEFAULT_MAX_CATALOG_RAM_MB",
    "DEFAULT_MICRO_WALL_CLOCK_S",
    "DEFAULT_SCALE_TRANSFER_FACTOR",
    "FinalTestGuard",
    "HardNegCurriculumSchedule",
    "InMemoryStage2Catalog",
    "LeakageGuardReport",
    "LedgerRecord",
    "MuonAdamWHybrid",
    "Phase3MultiplierConfig",
    "RunResult",
    "STRICT_MFU_FLOOR",
    "SigLIPPairwiseLoss",
    "assert_artist_and_track_disjoint_split",
    "assert_valid_mfu",
    "assert_zero_leakage",
    "build_default_phase3_candidates",
    "build_muon_param_groups",
    "build_phase3_optimizer",
    "compute_dwell_time_weights",
    "compute_multiplier_metrics",
    "estimate_phase3_step_flops",
    "zeropower_via_newtonschulz5",
})


def __getattr__(name: str):
    if name in _LAZY_TRAIN_EXPORTS:
        from eigenrhythm.taste_xfmr import train as _train

        return getattr(_train, name)
    if name in _LAZY_EVAL_BRIDGE_EXPORTS:
        from eigenrhythm.taste_xfmr import eval_bridge as _eval_bridge

        return getattr(_eval_bridge, name)
    if name in _LAZY_GRADCACHE_EXPORTS:
        from eigenrhythm.taste_xfmr import gradcache_cotrain as _gradcache

        return getattr(_gradcache, name)
    if name in _LAZY_MULTIPLIER_EXPORTS:
        from eigenrhythm.taste_xfmr import multiplier_search as _ms

        return getattr(_ms, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ASPECT_NAMES_6",
    "CATALOG_NAME_TO_ID",
    "DEFAULT_P9_HF_CKPT_PREFIX",
    "ID_TO_CATALOG_NAME",
    "SECTION_SPAN_MODES",
    "AudioToTasteBridge",
    "CatalogAudioStore",
    "CatalogManifestIndex",
    "CatalogTrackMeta",
    "CausalDiffV2Attention",
    "CrossDiffV2Attention",
    "CrucibleSessionScoringHead",
    "ImplicitEngagement",
    "ImplicitEngagementTokenizer",
    "InteractionEvent",
    "MaxSimScoringHead",
    "MemmapSequenceShardReader",
    "MultiAspectColBERTScoringHead",
    "PackedTasteSequenceDataset",
    "PackerConfig",
    "RawAudioSectionTokenizer",
    "SkipVetoHead",
    "TasteDPOForwardLossModule",
    "TasteForwardLossModule",
    "TasteLossConfig",
    "TasteModelEMA",
    "TastePreflightConfig",
    "TastePreflightError",
    "TasteTrainConfig",
    "TasteTransformerBlock",
    "TasteXfmrConfig",
    "TasteXfmrDPOConfig",
    "TasteXfmrDPOLoss",
    "TasteXfmrLoss",
    "TasteXfmrRankerPlugin",
    "TrackAudioFeatures",
    "UserSequenceRecord",
    "UserTasteTransformer",
    "ZeroLeakageBlocklist",
    "ZeroLeakagePackError",
    "assert_chronological_section_contract",
    "assert_state_dict_finite",
    "batch_has_skip_supervision",
    "build_heard_section_mask",
    "build_taste_dataloaders",
    "build_taste_optimizer_param_groups",
    "call_taste_forward_loss_module",
    "collapse_artist_text",
    "collate_taste_batch",
    "compute_causal_session_geometry",
    "compute_inverse_pop_novelty_weights",
    "compute_null_safe_ranking_metrics",
    "configure_end_to_end_finetuning",
    "encode_catalog_sections",
    "estimate_taste_xfmr_step_flops",
    "evaluate_scores_apples_to_apples",
    "evaluate_taste_xfmr_bits",
    "evaluate_tastexfmr_on_bench_p6",
    "evaluate_tastexfmr_on_ug1k",
    "evaluate_val_loader_bits",
    "extract_artist_keys",
    "format_comparison_markdown",
    "inventory_local_user_datasets",
    "is_implicit_skip",
    "iter_lfm2b_tsv",
    "iter_listenbrainz_jsonl",
    "iter_remapped_surgical_csr",
    "iter_spotify_mpd_slices",
    "iter_wave3_surgical_csr",
    "load_reference_baselines",
    "load_taste_checkpoint",
    "load_tastexfmr_from_checkpoint",
    "maybe_compile_taste_module",
    "mine_dpo_preference_indices",
    "normalize_artist",
    "normalize_title",
    "pack_user_sequences",
    "pool_track_section_vectors",
    "push_checkpoint_to_hf",
    "run_taste_preflight_gate",
    "save_catalog_audio_npz",
    "save_taste_checkpoint",
    "score_user_histories_with_tastexfmr",
    "train_taste_xfmr",
    "validate_p9_hf_ckpt_prefix",
]
