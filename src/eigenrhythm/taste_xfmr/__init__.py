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
    InteractionEvent,
    MemmapSequenceShardReader,
    PackerConfig,
    UserSequenceRecord,
    ZeroLeakageBlocklist,
    ZeroLeakagePackError,
    inventory_local_user_datasets,
    iter_lfm2b_tsv,
    iter_listenbrainz_jsonl,
    iter_spotify_mpd_slices,
    iter_wave3_surgical_csr,
    pack_user_sequences,
)
from eigenrhythm.taste_xfmr.model import (
    AudioToTasteBridge,
    CausalDiffV2Attention,
    CrossDiffV2Attention,
    ImplicitEngagement,
    ImplicitEngagementTokenizer,
    MaxSimScoringHead,
    RawAudioSectionTokenizer,
    SkipVetoHead,
    TasteTransformerBlock,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
    configure_end_to_end_finetuning,
)

_LAZY_TRAIN_EXPORTS = frozenset({
    "TasteLossConfig",
    "TastePreflightConfig",
    "TastePreflightError",
    "TasteTrainConfig",
    "TasteXfmrLoss",
    "TasteXfmrRankerPlugin",
    "estimate_taste_xfmr_step_flops",
    "evaluate_taste_xfmr_bits",
    "run_taste_preflight_gate",
})


def __getattr__(name: str):
    if name in _LAZY_TRAIN_EXPORTS:
        from eigenrhythm.taste_xfmr import train as _train

        return getattr(_train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AudioToTasteBridge",
    "CausalDiffV2Attention",
    "CrossDiffV2Attention",
    "ImplicitEngagement",
    "ImplicitEngagementTokenizer",
    "InteractionEvent",
    "MaxSimScoringHead",
    "MemmapSequenceShardReader",
    "PackerConfig",
    "RawAudioSectionTokenizer",
    "SkipVetoHead",
    "TasteLossConfig",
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
    "configure_end_to_end_finetuning",
    "estimate_taste_xfmr_step_flops",
    "evaluate_taste_xfmr_bits",
    "inventory_local_user_datasets",
    "iter_lfm2b_tsv",
    "iter_listenbrainz_jsonl",
    "iter_spotify_mpd_slices",
    "iter_wave3_surgical_csr",
    "pack_user_sequences",
    "run_taste_preflight_gate",
]
