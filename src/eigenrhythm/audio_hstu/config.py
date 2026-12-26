"""Configuration & engagement tier contract for `AudioHSTU-ColBERT` (`#731`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from eigenrhythm.encoder_v3.config import TASTE_DIRECT_ASPECT_INDEX

# 4-tier graded engagement tokens (+ 0 padding)
ENGAGEMENT_TIER_SKIP: int = -2
ENGAGEMENT_TIER_ONE_AND_DONE: int = -1
ENGAGEMENT_TIER_PAD: int = 0
ENGAGEMENT_TIER_EXPLORATORY: int = 1
ENGAGEMENT_TIER_STICKY: int = 2
# #774 verified top-4 inductive aspects: v_taste_direct(7), v_semantic_mood(6), v_vocal_lyric(2), v_section_arc(5)
TOP4_ASPECT_INDICES: tuple[int, ...] = (7, 6, 2, 5)


@dataclass
class AudioHSTUConfig:
    """Configuration for `AudioHSTU-ColBERT` (`~43M` params in `base()`, strictly 35-50M)."""

    preset: str = "base"

    # Input EncoderV3 contract (zero item-ID lookup tables!)
    n_aspects: int = 8
    d_aspect: int = 256
    n_arc_tokens: int = 4
    dynamics_dim: int = 16
    taste_direct_index: int = TASTE_DIRECT_ASPECT_INDEX

    # Fast+Medium HSTU Transducer (L=256)
    d_model: int = 768
    n_layers: int = 8
    n_heads: int = 8
    max_fast_len: int = 256
    rope_theta: float = 10000.0
    dropout: float = 0.0
    layer_scale_init: float = 0.1

    # Slow Memory Bank (<= 4,096 history -> K_long=16 persistent prototypes)
    max_slow_len: int = 4096
    n_slow_prototypes: int = 16
    d_slow: int = 512
    n_slow_layers: int = 2
    n_slow_heads: int = 8
    slow_ffn_dim: int = 1024

    # Aspect-Routed ColBERT MaxSim Positive Prototypes (K_u = 16..32) + Prototype Self-Attn (P1)
    n_pos_prototypes: int = 24
    n_pos_cross_layers: int = 1
    n_pos_self_layers: int = 1  # P1: 1 lightweight self-attention layer across K_u=24 prototypes
    pos_cross_ffn_dim: int = 1536
    maxsim_temp: float = 0.12        # P1: smooth-to-sharp schedule (0.12 -> 0.03; <=0 => hard max)
    maxsim_temp_start: float = 0.12
    maxsim_temp_end: float = 0.03

    # Anti-collapse query anchoring, in-context Ridge, aspect-gate floor, and coherent scoring (#731 collapse fix)
    # #1026 P0-1: res gate un-muted (was capped at 0.30 = 23% of query weight; measured Spearman 0.9749
    # even at the cap, i.e. the 49.5M transformer residual was functionally deleted).
    history_anchor_enabled: bool = True
    history_anchor_res_gate_init: float = 0.5
    history_anchor_res_gate_max: float = 1.0
    history_anchor_dim: int = 64
    in_context_ridge_enabled: bool = True
    in_context_ridge_lam: float = 10.0
    in_context_ridge_dedup_alpha: float = 0.50
    # #1026 P0-2: memory-bounded in-context ridge for full-history l_slow=4096. When L_slow exceeds
    # this block size, the dedup similarity and the Gram/RHS accumulation are computed in L-blocks
    # (padded to a static multiple) instead of materializing (B, L, L) / (B, M, L, Da) full tensors.
    # 0 disables chunking (naive full-tensor path, bit-identical to pre-#1026 behavior).
    in_context_ridge_chunk_l: int = 512
    # Step-0 / V4 BiLevel-CatRidge upgrades (docs/V4_FRONTIER_RESEARCH.md Axis 2 / Exp #2):
    # Matches unified_v3.py:760 with catalog background Gram (bg*L)*G_all, length-adaptive lam(L),
    # sticky/recency/negative skip terms, and SNR-preserving un-normalized sol_r (100% XLA static-shape!).
    in_context_ridge_bg: float = 3.0
    in_context_ridge_bg_ema_decay: float = 0.95
    in_context_ridge_adaptive_lam: bool = True
    in_context_ridge_lam_light: float = 20.0
    in_context_ridge_lam_heavy: float = 6.0
    in_context_ridge_lam_ref_len: float = 60.0
    in_context_ridge_sticky_boost: float = 0.25
    in_context_ridge_rec_boost: float = 0.45
    in_context_ridge_rec_pow: float = 1.5
    in_context_ridge_neg_enabled: bool = True
    in_context_ridge_neg_alpha: float = 0.50
    in_context_ridge_neg_target: float = 0.50
    in_context_ridge_preserve_snr: bool = True
    # #1026 P0-4: aspect gate floor removed (was 0.55, forcing g_u near-uniform; measured Spearman
    # 0.9982 vs uniform, i.e. aspect routing was muted). 0.0 lets the gate route freely.
    aspect_gate_floor: float = 0.0
    aspect_gate_temp: float = 1.5
    top4_aspect_prior_logit: float = 0.0  # #774: optional warm prior boost on aspects [7, 6, 2, 5]
    scoring_mode: str = "hybrid_coupled"  # "aspect_maxsim" | "coupled_maxsim" | "hybrid_coupled"
    hybrid_centroid_weight_init: float = 0.85

    # Skip Veto Head (K_neg = 4..8, strictly Tier -2 only; Tier -1 excluded per P0-6!)
    n_neg_prototypes: int = 6
    d_neg: int = 512
    n_neg_heads: int = 8
    n_neg_cross_layers: int = 1
    neg_ffn_dim: int = 1024
    max_veto_penalty: float = 6.0
    veto_init_margin: float = 0.25
    veto_init_beta: float = 4.0

    # top5_csls anti-hubness (P0-1: OFF in train by default, ON at eval; detached if enabled in train)
    csls_k: int = 5
    csls_init_alpha: float = 0.25
    max_csls_alpha: float = 1.0
    apply_csls_in_train: bool = False
    detach_csls_in_train: bool = True
    # P0-5: freeze W_item_a = I during joint co-train so EncoderV3.final_aspect_proj is the single linear head
    freeze_item_proj_in_joint: bool = True
    arc_bonus_init: float = 0.10
    # P1: single bounded trainable logit_scale <= 32; temperature frozen to 1.0 in train (post-hoc val calibration only!)
    init_logit_scale: float = 8.0
    min_logit_scale: float = 1.0
    max_logit_scale: float = 32.0
    init_temperature: float = 1.0
    min_temperature: float = 0.05
    max_temperature: float = 5.0

    def __post_init__(self) -> None:
        if int(self.n_aspects) != 8:
            raise ValueError(f"AudioHSTUConfig requires n_aspects=8, got {self.n_aspects}")
        if int(self.d_model) % int(self.n_heads) != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        if (int(self.d_model) // int(self.n_heads)) % 2 != 0:
            raise ValueError(f"head_dim={self.d_model // self.n_heads} must be even for FP32 RoPE")
        if int(self.d_slow) % int(self.n_slow_heads) != 0:
            raise ValueError(f"d_slow={self.d_slow} not divisible by n_slow_heads={self.n_slow_heads}")
        if int(self.d_neg) % int(self.n_neg_heads) != 0:
            raise ValueError(f"d_neg={self.d_neg} not divisible by n_neg_heads={self.n_neg_heads}")
        if not (1 <= int(self.n_pos_prototypes) <= 64):
            raise ValueError(f"n_pos_prototypes must be in [1, 64], got {self.n_pos_prototypes}")
        if not (1 <= int(self.n_neg_prototypes) <= 32):
            raise ValueError(f"n_neg_prototypes must be in [1, 32], got {self.n_neg_prototypes}")
        if int(self.n_slow_prototypes) < 1:
            raise ValueError(f"n_slow_prototypes must be >= 1, got {self.n_slow_prototypes}")
        if float(self.max_veto_penalty) <= 0.0:
            raise ValueError(f"max_veto_penalty must be > 0, got {self.max_veto_penalty}")
        if not (0.0 < float(self.min_logit_scale) <= float(self.init_logit_scale) <= float(self.max_logit_scale)):
            raise ValueError("logit_scale bounds invalid")
        if not (0.0 < float(self.min_temperature) <= float(self.init_temperature) <= float(self.max_temperature)):
            raise ValueError("temperature bounds invalid")
        if int(self.history_anchor_dim) < 8:
            raise ValueError(f"history_anchor_dim must be >= 8, got {self.history_anchor_dim}")
        if not (0.0 <= float(self.aspect_gate_floor) <= 1.0):
            raise ValueError(f"aspect_gate_floor must be in [0, 1], got {self.aspect_gate_floor}")
        if float(self.aspect_gate_temp) <= 0.0:
            raise ValueError(f"aspect_gate_temp must be > 0, got {self.aspect_gate_temp}")
        if float(self.top4_aspect_prior_logit) < 0.0:
            raise ValueError(f"top4_aspect_prior_logit must be >= 0, got {self.top4_aspect_prior_logit}")
        if self.scoring_mode not in ("aspect_maxsim", "coupled_maxsim", "hybrid_coupled"):
            raise ValueError(f"Unsupported scoring_mode={self.scoring_mode!r}")
        if not (0.0 < float(self.hybrid_centroid_weight_init) < 1.0):
            raise ValueError(f"hybrid_centroid_weight_init must be in (0, 1), got {self.hybrid_centroid_weight_init}")
        if float(self.in_context_ridge_bg) < 0.0:
            raise ValueError(f"in_context_ridge_bg must be >= 0, got {self.in_context_ridge_bg}")
        if not (0.0 <= float(self.in_context_ridge_bg_ema_decay) <= 1.0):
            raise ValueError(f"in_context_ridge_bg_ema_decay must be in [0, 1], got {self.in_context_ridge_bg_ema_decay}")
        if float(self.in_context_ridge_lam_light) <= 0.0 or float(self.in_context_ridge_lam_heavy) <= 0.0:
            raise ValueError("in_context_ridge_lam_light and in_context_ridge_lam_heavy must be > 0")
        if float(self.in_context_ridge_lam_ref_len) < 1.0:
            raise ValueError(f"in_context_ridge_lam_ref_len must be >= 1, got {self.in_context_ridge_lam_ref_len}")
        if float(self.in_context_ridge_sticky_boost) < 0.0 or float(self.in_context_ridge_rec_boost) < 0.0:
            raise ValueError("in_context_ridge_sticky_boost and in_context_ridge_rec_boost must be >= 0")
        if float(self.in_context_ridge_neg_alpha) < 0.0 or float(self.in_context_ridge_neg_target) < 0.0:
            raise ValueError("in_context_ridge_neg_alpha and in_context_ridge_neg_target must be >= 0")
        if int(self.in_context_ridge_chunk_l) < 0:
            raise ValueError(f"in_context_ridge_chunk_l must be >= 0, got {self.in_context_ridge_chunk_l}")

    @classmethod
    def base(cls, **overrides: Any) -> AudioHSTUConfig:
        """Production `V6E1` `AudioHSTU-ColBERT` preset (~43M params, target 35-50M)."""
        return cls(**overrides)

    @classmethod
    def tiny(cls, **overrides: Any) -> AudioHSTUConfig:
        """Lightweight deterministic CPU preset (~1.2M params) for fast adversarial tests."""
        params: dict[str, Any] = dict(
            preset="tiny",
            d_aspect=32,
            n_arc_tokens=4,
            dynamics_dim=16,
            d_model=128,
            n_layers=2,
            n_heads=4,
            max_fast_len=64,
            max_slow_len=128,
            n_slow_prototypes=4,
            d_slow=64,
            n_slow_layers=1,
            n_slow_heads=4,
            slow_ffn_dim=128,
            n_pos_prototypes=8,
            n_pos_cross_layers=1,
            pos_cross_ffn_dim=256,
            history_anchor_dim=32,
            n_neg_prototypes=4,
            d_neg=64,
            n_neg_heads=4,
            n_neg_cross_layers=1,
            neg_ffn_dim=128,
            dropout=0.0,
        )
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioHSTUConfig:
        d = dict(data)
        # Backward compatibility for pre-collapse-fix checkpoints saved without these keys
        if "history_anchor_enabled" not in d:
            d["history_anchor_enabled"] = False
            d.setdefault("in_context_ridge_enabled", False)
            d.setdefault("aspect_gate_floor", 0.0)
            d.setdefault("aspect_gate_temp", 1.0)
            d.setdefault("scoring_mode", "aspect_maxsim")
        elif "in_context_ridge_enabled" not in d:
            d["in_context_ridge_enabled"] = False
            d.setdefault("history_anchor_res_gate_max", 1.0)
        # Backward compatibility for pre-step0-fix checkpoints saved without BiLevel-CatRidge keys
        if "in_context_ridge_bg" not in d:
            d["in_context_ridge_bg"] = 0.0
            d.setdefault("in_context_ridge_adaptive_lam", False)
            d.setdefault("in_context_ridge_sticky_boost", 0.0)
            d.setdefault("in_context_ridge_rec_boost", 0.0)
            d.setdefault("in_context_ridge_neg_enabled", False)
            d.setdefault("in_context_ridge_preserve_snr", False)
        return cls(**d)
