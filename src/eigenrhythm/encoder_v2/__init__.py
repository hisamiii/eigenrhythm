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

__all__ = [
    "BACKBONE_TYPES",
    "UPPER_ABLATION_CANDIDATES",
    "BlockAttnResGate",
    "ConvNeXt1DBlock",
    "DiffV2Attention",
    "EigenRhythmEncoderV2",
    "EncoderV2Config",
    "EncoderV2ServingWrapper",
    "LoopStepLoRAAdapter",
    "PureRoPEDiffV2Block",
    "RoPEConformerDiffV2Block",
    "apply_rope_indexed",
    "build_encoder_v2",
    "estimate_encoder_v2_step_flops",
    "gather_sequence_tokens",
    "sample_token_drop_indices",
]
