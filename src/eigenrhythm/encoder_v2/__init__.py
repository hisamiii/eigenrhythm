"""EigenRhythm Encoder V2 reusable backbone building blocks (#579 / #550).

Implements the Wave 3 iso-wall-time backbone showdown candidates cleanly for direct reuse in
`encoder_v2`:
  - `DiffV2Attention`: Wave 2B A15 promoted noise-cancelling RoPE attention (SDPA + ONNX-safe)
  - `RoPEConformerDiffV2Block`: Macaron SwiGLU + DIFF V2 + Depthwise 1D Conv
  - `PureRoPEDiffV2Block`: Pre-RMSNorm DIFF V2 + SwiGLU Transformer (no per-layer 1D convs)
  - `ConvNeXt1DBlock`: Fast O(T) local depthwise-conv + SwiGLU block for hybrid front-ends
  - Exact-RoPE AudioMAE random token dropping (`sample_token_drop_indices` + `apply_rope_indexed`)
  - `EigenRhythmEncoderV2` + `EncoderV2ServingWrapper` (external-STFT ONNX compatible)
"""

from eigenrhythm.encoder_v2.backbone import (
    BACKBONE_TYPES,
    UPPER_ABLATION_CANDIDATES,
    BlockAttnResGate,
    ConvNeXt1DBlock,
    DiffV2Attention,
    EigenRhythmEncoderV2,
    EncoderV2Config,
    EncoderV2ServingWrapper,
    LoopStepLoRAAdapter,
    PureRoPEDiffV2Block,
    RoPEConformerDiffV2Block,
    apply_rope_indexed,
    build_encoder_v2,
    estimate_encoder_v2_step_flops,
    gather_sequence_tokens,
    sample_token_drop_indices,
)
from eigenrhythm.encoder_v2.distill import (
    CommercialMasteringAugConfig,
    CommercialMasteringAugmentor,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    FeatureSpecAugment,
    SpecAugmentConfig,
    build_v2_adamw,
    compute_active_drop_ratio,
    in_raw_audio_parity_tail,
    load_v2_checkpoint,
    sanitize_scalar_target,
    sanitize_teacher_target,
    save_v2_checkpoint,
    stage1_v2_train_step,
    stage2_v2_train_step,
)
from eigenrhythm.encoder_v2.export_onnx import (
    convert_v2_fp16_onnx,
    export_v2_all_variants,
    export_v2_fp32_onnx,
    quantize_v2_int8_onnx,
    run_v2_external_stft_onnx,
    verify_v2_onnx_parity,
)
from eigenrhythm.encoder_v2.model import (
    ONNX_V2_INPUT_NAMES,
    ONNX_V2_OUTPUT_NAMES,
    CFResidualLoRAAdapterBlock,
    EncoderV2Base,
    EncoderV2BaseConfig,
    EncoderV2BaseServingWrapper,
    MultiQueryStemCrossAttention,
    Stage2NonForgettingCFBranch,
    build_encoder_v2_base,
    estimate_encoder_v2_base_step_flops,
)

__all__ = [
    "BACKBONE_TYPES",
    "ONNX_V2_INPUT_NAMES",
    "ONNX_V2_OUTPUT_NAMES",
    "UPPER_ABLATION_CANDIDATES",
    "BlockAttnResGate",
    "CFResidualLoRAAdapterBlock",
    "CommercialMasteringAugConfig",
    "CommercialMasteringAugmentor",
    "ConvNeXt1DBlock",
    "DiffV2Attention",
    "EigenRhythmEncoderV2",
    "EncoderV2Base",
    "EncoderV2BaseConfig",
    "EncoderV2BaseServingWrapper",
    "EncoderV2Config",
    "EncoderV2ServingWrapper",
    "EncoderV2Stage1Loss",
    "EncoderV2Stage2Loss",
    "FeatureSpecAugment",
    "LoopStepLoRAAdapter",
    "MultiQueryStemCrossAttention",
    "PureRoPEDiffV2Block",
    "RoPEConformerDiffV2Block",
    "SpecAugmentConfig",
    "Stage2NonForgettingCFBranch",
    "apply_rope_indexed",
    "build_encoder_v2",
    "build_encoder_v2_base",
    "build_v2_adamw",
    "compute_active_drop_ratio",
    "convert_v2_fp16_onnx",
    "estimate_encoder_v2_base_step_flops",
    "estimate_encoder_v2_step_flops",
    "export_v2_all_variants",
    "export_v2_fp32_onnx",
    "gather_sequence_tokens",
    "in_raw_audio_parity_tail",
    "load_v2_checkpoint",
    "quantize_v2_int8_onnx",
    "run_v2_external_stft_onnx",
    "sample_token_drop_indices",
    "sanitize_scalar_target",
    "sanitize_teacher_target",
    "save_v2_checkpoint",
    "stage1_v2_train_step",
    "stage2_v2_train_step",
    "verify_v2_onnx_parity",
]
