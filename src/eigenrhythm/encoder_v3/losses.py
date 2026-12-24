"""XLA static-shape losses & variable-`W` crop dropout for `EncoderV3-Chunk/AggNet` (`#731`).

Single-source-of-truth guarantees:
  - Per-head batch-dual Gram uniformity & anti-cone guard delegates directly to
    `eigenrhythm.encoder_v2.distill.compute_cross_head_vicreg_loss` (Audit #6 P0-2).
  - Teacher target sanitization delegates directly to
    `eigenrhythm.encoder_v2.distill.{sanitize_teacher_target, sanitize_scalar_target}`.
  - Zero dynamic control flow on tensor values (`if mask.any():`, `.item()`, `.nonzero()`) so
    every loss compiles into one static XLA HLO graph on `V6E1`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from eigenrhythm.encoder_v2.distill import (
    compute_cross_head_vicreg_loss,
    sanitize_scalar_target,
    sanitize_teacher_target,
)
from eigenrhythm.encoder_v3.config import ASPECT_NAMES_8

ANCHOR_622B_ACOUSTIC_HEADS: tuple[str, ...] = (
    "mulan_emb",
    "clap2_emb",
    "mert_emb",
    "clap2_l_emb",
)


@dataclass
class EncoderV3LossOutput:
    total: torch.Tensor
    uniformity_cov: torch.Tensor
    uniformity_var: torch.Tensor
    cross_aspect_decorr: torch.Tensor
    anchor_622b: torch.Tensor
    dino_preview: torch.Tensor
    optional_teachers: torch.Tensor
    anchor_v3_aspect: torch.Tensor | None = None


def apply_variable_w_crop_dropout(
    window_mask: torch.Tensor,
    *,
    crop_windows: int = 2,
    crop_prob: float = 0.50,
    training: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Randomly crop full-length tracks (`valid_W > crop_windows`) to a contiguous `crop_windows` slice.

    100% static-shape XLA-safe (returns the exact same `(B, S_max)` boolean shape, zero dynamic
    branching). Tracks already at `<= crop_windows` valid windows (e.g. `W=2` 30s previews) are
    preserved verbatim.
    """
    wm = window_mask.to(dtype=torch.bool)
    if (not training) or float(crop_prob) <= 0.0:
        return wm
    B, S = wm.shape
    cw = max(1, min(int(crop_windows), S))
    device = wm.device

    valid_cnt = wm.long().sum(dim=-1)  # (B,)
    can_crop = valid_cnt > cw
    u_drop = torch.rand((B,), device=device, dtype=torch.float32, generator=generator)
    do_crop = can_crop & (u_drop < float(crop_prob))  # (B,)

    # Pick random contiguous start in [0, valid_cnt - cw] assuming valid windows are prefix-packed
    max_start = (valid_cnt - cw).clamp_min(0).float()  # (B,)
    u_pos = torch.rand((B,), device=device, dtype=torch.float32, generator=generator)
    start = torch.floor(u_pos * (max_start + 1.0)).long().clamp(min=0, max=max(0, S - cw))  # (B,)

    idx = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
    crop_slice = (idx >= start.unsqueeze(1)) & (idx < (start + cw).unsqueeze(1)) & wm
    # Safety: if a sample had non-prefix windows and crop_slice became empty, fall back to original wm
    crop_nonempty = crop_slice.any(dim=-1)
    eff_crop = do_crop & crop_nonempty
    return torch.where(eff_crop.unsqueeze(1), crop_slice, wm)


def compute_cross_aspect_decorrelation_loss(
    aspects: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    include_taste_direct: bool = True,
) -> torch.Tensor:
    """P0-4 cross-aspect off-diagonal linear CKA / HSIC decorrelation loss (`i != j` across `M_a = 8` aspects).

    Rotation- and scale-invariant via centered batch-dual Gram matrices `G_m = A_m @ A_m^T` (`(M, B, B)`):
    `CKA(A_i, A_j) = <G_i, G_j>_F / (||G_i||_F * ||G_j||_F) in [0, 1]`. Penalizing off-diagonal
    entries (`i != j`) prevents the 8 aspect adapters from collapsing into rotated copies of one another.
    100% static-shape XLA-safe with exact `0.0` when `< 2` valid samples exist.
    """
    B, M, D = aspects.shape
    device = aspects.device
    zero = aspects.new_zeros((), dtype=torch.float32)
    n_use = M if include_taste_direct else min(M, 7)
    if B < 2 or n_use < 2:
        return zero

    vm = (
        torch.ones((B,), device=device, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(device=device, dtype=torch.bool)
    )
    n_valid = vm.float().sum()
    vf = vm.float()[:, None, None]  # (B, 1, 1)

    z = torch.nan_to_num(aspects[:, :n_use, :].float(), nan=0.0, posinf=0.0, neginf=0.0) * vf  # (B, M_use, D)
    mean = z.sum(dim=0, keepdim=True) / n_valid.clamp_min(1.0)
    centered = (z - mean) * vf  # (B, M_use, D)

    # Batch-dual Gram matrices G_m = A_m @ A_m^T: (M_use, B, B)
    gram = torch.einsum("bmd,nmd->mbn", centered, centered)
    flat_g = gram.reshape(n_use, B * B)
    g_norm = flat_g.norm(dim=-1, keepdim=True)
    g_unit = torch.where(g_norm > 1e-6, flat_g / g_norm.clamp_min(1e-6), torch.zeros_like(flat_g))
    cka_mat = g_unit @ g_unit.T  # (M_use, M_use)

    off_diag_f = (~torch.eye(n_use, device=device, dtype=torch.bool)).to(dtype=cka_mat.dtype)
    decorr = (cka_mat * off_diag_f).clamp_min(0.0).sum() / off_diag_f.sum().clamp_min(1.0)
    return torch.where(n_valid >= 2.0, decorr, zero)


def compute_aspect_uniformity_loss(
    aspects: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    cov_weight: float = 1.0,
    var_weight: float = 1.0,
    mean_norm_weight: float = 1.0,
    include_taste_direct: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-aspect Audit #6 P0-2 batch-dual Gram uniformity + anti-cone guard over `(B, 8, d_aspect)`."""
    B, M, _D = aspects.shape
    device = aspects.device
    vm = (
        torch.ones((B,), device=device, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(device=device, dtype=torch.bool)
    )
    entries: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    n_use = M if include_taste_direct else min(M, 7)
    for a_idx in range(n_use):
        entries.append((ASPECT_NAMES_8[a_idx], aspects[:, a_idx], vm))
    return compute_cross_head_vicreg_loss(
        entries,
        cov_weight=float(cov_weight),
        var_weight=float(var_weight),
        mean_norm_weight=float(mean_norm_weight),
    )


def compute_622b_anchor_loss(
    outputs: Mapping[str, torch.Tensor],
    ref_outputs: Mapping[str, torch.Tensor] | None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gentle cosine anchor onto frozen `#622b` acoustic heads ONLY (exact `0.0` on `v_taste_direct`/`cf_emb`)."""
    ref_tensor = outputs["aspects"]
    zero = ref_tensor.new_zeros((), dtype=torch.float32)
    if ref_outputs is None:
        return zero

    B = ref_tensor.shape[0]
    device = ref_tensor.device
    vm = (
        torch.ones((B,), device=device, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(device=device, dtype=torch.bool)
    )
    total = zero
    n_heads = 0
    for hname in ANCHOR_622B_ACOUSTIC_HEADS:
        if hname not in outputs or hname not in ref_outputs:
            continue
        pred = outputs[hname].float()
        tgt_clean, ok = sanitize_teacher_target(ref_outputs[hname].detach(), valid_mask=vm)
        p_n = F.normalize(pred, dim=-1, eps=1e-6)
        t_n = F.normalize(tgt_clean, dim=-1, eps=1e-6)
        cos_loss = (1.0 - (p_n * t_n).sum(dim=-1)) * ok.float()
        denom = ok.float().sum()
        h_loss = torch.where(denom > 0.0, cos_loss.sum() / denom.clamp_min(1.0), zero)
        total = total + h_loss
        n_heads += 1
    if n_heads == 0:
        return zero
    return total / float(n_heads)


def compute_v3_aspect_anchor_loss(
    outputs: Mapping[str, torch.Tensor],
    ref_outputs: Mapping[str, torch.Tensor] | None,
    valid_mask: torch.Tensor | None = None,
    *,
    include_taste_direct: bool = True,
) -> torch.Tensor:
    """Cosine anchor on all active V3 aspects directly against frozen `v3_init` reference aspects.

    Prevents Phase-2 aspect adapters and `SongStructureAggNet` from drifting unanchored into a
    mean-shift cone while `#622b` trunk anchor only constrains legacy acoustic heads.
    """
    pred_asp = outputs["aspects"].float()
    zero = pred_asp.new_zeros((), dtype=torch.float32)
    if ref_outputs is None or "aspects" not in ref_outputs:
        return zero
    ref_asp = ref_outputs["aspects"].detach().float()
    B, M, _D = pred_asp.shape
    n_use = M if include_taste_direct else min(M, 7)
    if B == 0 or n_use == 0:
        return zero
    device = pred_asp.device
    vm = (
        torch.ones((B,), device=device, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(device=device, dtype=torch.bool)
    )
    p = pred_asp[:, :n_use, :]
    r = ref_asp[:, :n_use, :]
    finite_ok = torch.isfinite(p).all(dim=(-2, -1)) & torch.isfinite(r).all(dim=(-2, -1))
    ok = vm & finite_ok
    p_n = F.normalize(torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0), dim=-1, eps=1e-6)
    r_n = F.normalize(torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0), dim=-1, eps=1e-6)
    cos_err = (1.0 - (p_n * r_n).sum(dim=-1)).mean(dim=-1)  # (B,)
    ok_f = ok.float()
    denom = ok_f.sum()
    return torch.where(denom > 0.0, (cos_err * ok_f).sum() / denom.clamp_min(1.0), zero)


def compute_preview_parity_dino_loss(
    student_aspects_crop: torch.Tensor,
    teacher_aspects_full: torch.Tensor | None,
    valid_mask: torch.Tensor | None = None,
    *,
    student_temp: float = 0.15,
    teacher_temp: float = 0.07,
) -> torch.Tensor:
    """Opt-in DINO-A preview-to-full consistency loss (`W=2` student crop vs detached EMA `W=4..6` teacher).

    Static-shape and XLA-safe: combines direct aspect cosine alignment with batch-similarity KL
    so 30s preview crops preserve both absolute orientation and relative neighborhood geometry.
    """
    zero = student_aspects_crop.new_zeros((), dtype=torch.float32)
    if teacher_aspects_full is None:
        return zero
    B, M, _D = student_aspects_crop.shape
    device = student_aspects_crop.device
    vm = (
        torch.ones((B,), device=device, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(device=device, dtype=torch.bool)
    )

    # er6_a051: check finiteness and sanitize before F.normalize so NaN*0 cannot poison valid rows
    finite_ok = torch.isfinite(student_aspects_crop).all(dim=(-2, -1)) & torch.isfinite(teacher_aspects_full).all(dim=(-2, -1))
    s_f = F.normalize(
        torch.nan_to_num(student_aspects_crop.float(), nan=0.0, posinf=0.0, neginf=0.0),
        dim=-1,
        eps=1e-6,
    )
    t_f = F.normalize(
        torch.nan_to_num(teacher_aspects_full.detach().float(), nan=0.0, posinf=0.0, neginf=0.0),
        dim=-1,
        eps=1e-6,
    )
    ok = vm & finite_ok
    ok_f = ok.float()
    n_ok = ok_f.sum()

    # 1. Direct per-aspect cosine consistency
    cos_err = (1.0 - (s_f * t_f).sum(dim=-1)).mean(dim=-1)  # (B,)
    cos_loss = torch.where(n_ok > 0.0, (cos_err * ok_f).sum() / n_ok.clamp_min(1.0), zero)

    # 2. Relational neighborhood KL (DINO-A self-distillation) when B >= 2
    if B < 2:
        return cos_loss

    s_flat = F.normalize(s_f.reshape(B, -1), dim=-1, eps=1e-6)
    t_flat = F.normalize(t_f.reshape(B, -1), dim=-1, eps=1e-6)
    eye = torch.eye(B, device=device, dtype=torch.bool)
    pair_ok = ok.unsqueeze(1) & ok.unsqueeze(0) & (~eye)
    row_has_nbr = pair_ok.any(dim=-1)

    sim_s = (s_flat @ s_flat.T) / max(float(student_temp), 1e-3)
    sim_t = (t_flat @ t_flat.T) / max(float(teacher_temp), 1e-3)
    # Guard rows with zero valid neighbors via self-diagonal unmask inside softmax
    safe_mask = pair_ok | eye
    log_ps = F.log_softmax(sim_s.masked_fill(~safe_mask, -1e4), dim=-1)
    pt = torch.softmax(sim_t.masked_fill(~safe_mask, -1e4), dim=-1)
    kl_row = (pt * (torch.log(pt.clamp_min(1e-8)) - log_ps)).sum(dim=-1)
    n_rows = row_has_nbr.float().sum()
    kl_loss = torch.where(n_rows > 0.0, (kl_row * row_has_nbr.float()).sum() / n_rows.clamp_min(1.0), zero)
    return cos_loss + 0.25 * kl_loss


def compute_vocal_lyric_teacher_loss(
    pred_vocal_lyric: torch.Tensor,
    vocal_teacher_emb: torch.Tensor | None,
    vocal_teacher_mask: torch.Tensor | None = None,
    vocal_teacher_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """First-class static-shape encoder-only ASR vocal distillation loss (`Whisper-large-v3` / `Qwen3-ASR-1.7B`).

    Supports continuous per-track vocal probability weights `vocal_teacher_weight` (`p_vocal in [0, 1]`)
    when provided (falling back to binary `vocal_teacher_mask` when absent).
    Zero dynamic control flow: returns exact `0.0` when `vocal_teacher_emb is None` or effective
    weights sum to zero so XLA shapes remain 100% static whether ASR targets are present or absent.
    """
    zero = pred_vocal_lyric.new_zeros((), dtype=torch.float32)
    if vocal_teacher_emb is None:
        return zero
    tgt, ok = sanitize_teacher_target(vocal_teacher_emb, valid_mask=vocal_teacher_mask)
    if vocal_teacher_weight is not None:
        w_raw = vocal_teacher_weight.to(device=pred_vocal_lyric.device, dtype=torch.float32)
        w_fin = torch.isfinite(w_raw)
        w_clean = torch.nan_to_num(w_raw, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0, max=1.0)
        eff_w = torch.where(ok & w_fin, w_clean, torch.zeros_like(w_clean))
    else:
        eff_w = ok.float()
    pred = F.normalize(pred_vocal_lyric.float(), dim=-1, eps=1e-6)
    tgt_n = F.normalize(tgt, dim=-1, eps=1e-6)
    denom = eff_w.sum()
    return torch.where(
        denom > 0.0,
        ((1.0 - (pred * tgt_n).sum(dim=-1)) * eff_w).sum() / denom.clamp_min(1.0),
        zero,
    )


def compute_optional_teacher_distill_loss(
    outputs: Mapping[str, torch.Tensor],
    teacher_targets: Mapping[str, torch.Tensor] | None = None,
    teacher_masks: Mapping[str, torch.Tensor] | None = None,
    *,
    vocal_teacher_emb: torch.Tensor | None = None,
    vocal_teacher_mask: torch.Tensor | None = None,
    vocal_teacher_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Static-shape optional offline teacher distillation hooks (default disabled when masks == 0).

    First-class optional input:
      - `vocal_teacher_emb` + `vocal_teacher_mask` + optional continuous `vocal_teacher_weight` (`p_vocal`):
        `(B, teacher_vocal_lyric_dim)` encoder-only `Whisper-large-v3` / `Qwen3-ASR-1.7B` hidden states.
    Additional optional keys via `teacher_targets` / `teacher_masks`:
      - `vocal_lyric`, `mulan`, `bs_roformer_stems`, `acoustic_descriptors`.
    """
    ref = outputs["aspects"]
    zero = ref.new_zeros((), dtype=torch.float32)
    masks = teacher_masks or {}
    total = zero

    # 1. First-class encoder-only multilingual ASR vocal distillation (`Whisper-large-v3` / `Qwen3-ASR-1.7B`)
    voc_emb = vocal_teacher_emb if vocal_teacher_emb is not None else (teacher_targets or {}).get("vocal_lyric")
    voc_msk = vocal_teacher_mask if vocal_teacher_mask is not None else masks.get("vocal_lyric")
    if voc_emb is not None and "pred_vocal_lyric" in outputs:
        total = total + compute_vocal_lyric_teacher_loss(
            outputs["pred_vocal_lyric"],
            voc_emb,
            voc_msk,
            vocal_teacher_weight=vocal_teacher_weight,
        )

    if not teacher_targets:
        return total

    # 2. Optional MuQ-MuLan embedding
    if "mulan" in teacher_targets and "pred_mulan_teacher" in outputs:
        tgt, ok = sanitize_teacher_target(teacher_targets["mulan"], valid_mask=masks.get("mulan"))
        pred = F.normalize(outputs["pred_mulan_teacher"].float(), dim=-1, eps=1e-6)
        tgt_n = F.normalize(tgt, dim=-1, eps=1e-6)
        denom = ok.float().sum()
        l_mu = torch.where(denom > 0.0, ((1.0 - (pred * tgt_n).sum(dim=-1)) * ok.float()).sum() / denom.clamp_min(1.0), zero)
        total = total + l_mu

    # 3. Optional BS-RoFormer 3-stem targets (vocal, accomp, rhythm)
    if "bs_roformer_stems" in teacher_targets and "pred_roformer_stems" in outputs:
        tgt, ok = sanitize_teacher_target(
            teacher_targets["bs_roformer_stems"], valid_mask=masks.get("bs_roformer_stems")
        )
        pred = F.normalize(outputs["pred_roformer_stems"].float(), dim=-1, eps=1e-6)
        tgt_n = F.normalize(tgt, dim=-1, eps=1e-6)
        denom = ok.float().sum()
        l_st = torch.where(denom > 0.0, ((1.0 - (pred * tgt_n).sum(dim=-1)) * ok.float()).sum() / denom.clamp_min(1.0), zero)
        total = total + l_st

    # 4. Optional AcousticBrainz / allin1 scalar descriptors
    if "acoustic_descriptors" in teacher_targets and "pred_acoustic_desc" in outputs:
        tgt, ok = sanitize_scalar_target(
            teacher_targets["acoustic_descriptors"], valid_mask=masks.get("acoustic_descriptors")
        )
        pred = outputs["pred_acoustic_desc"].float()
        per_item = F.smooth_l1_loss(pred, tgt, reduction="none").mean(dim=-1)
        denom = ok.float().sum()
        l_desc = torch.where(denom > 0.0, (per_item * ok.float()).sum() / denom.clamp_min(1.0), zero)
        total = total + l_desc

    return total


def compute_encoder_v3_aux_losses(
    outputs: Mapping[str, torch.Tensor],
    *,
    valid_mask: torch.Tensor | None = None,
    ref_622b_outputs: Mapping[str, torch.Tensor] | None = None,
    ema_full_aspects: torch.Tensor | None = None,
    vocal_teacher_emb: torch.Tensor | None = None,
    vocal_teacher_mask: torch.Tensor | None = None,
    vocal_teacher_weight: torch.Tensor | None = None,
    teacher_targets: Mapping[str, torch.Tensor] | None = None,
    teacher_masks: Mapping[str, torch.Tensor] | None = None,
    uniformity_cov_weight: float = 0.05,
    uniformity_var_weight: float = 0.05,
    mean_norm_weight: float = 1.0,
    cross_aspect_decorr_weight: float = 0.05,
    anchor_622b_weight: float = 0.05,
    anchor_v3_aspect_weight: float = 0.0,
    dino_preview_weight: float = 0.0,
    optional_teacher_weight: float = 0.25,
    include_taste_direct: bool = True,
    require_ref_if_anchor_enabled: bool = False,
) -> EncoderV3LossOutput:
    """Compute all auxiliary `EncoderV3` regularization, cross-aspect decorr, `#622b` + `v3_init` anchors, opt-in DINO-A, and masked vocal/teacher losses."""
    if require_ref_if_anchor_enabled and ref_622b_outputs is None:
        if float(anchor_622b_weight) > 0.0 or float(anchor_v3_aspect_weight) > 0.0:
            raise ValueError(
                "FAIL-CLOSED: anchor loss enabled "
                f"(anchor_622b_weight={float(anchor_622b_weight)}, "
                f"anchor_v3_aspect_weight={float(anchor_v3_aspect_weight)}) "
                "but ref_622b_outputs is None!"
            )
    l_cov, l_var = compute_aspect_uniformity_loss(
        outputs["aspects"],
        valid_mask=valid_mask,
        cov_weight=1.0 if float(uniformity_cov_weight) > 0.0 else 0.0,
        var_weight=1.0 if float(uniformity_var_weight) > 0.0 else 0.0,
        mean_norm_weight=float(mean_norm_weight),
        include_taste_direct=include_taste_direct,
    )
    l_decorr = (
        compute_cross_aspect_decorrelation_loss(
            outputs["aspects"],
            valid_mask=valid_mask,
            include_taste_direct=include_taste_direct,
        )
        if float(cross_aspect_decorr_weight) > 0.0
        else outputs["aspects"].new_zeros((), dtype=torch.float32)
    )
    l_anc = compute_622b_anchor_loss(outputs, ref_622b_outputs, valid_mask=valid_mask)
    l_anc_v3 = (
        compute_v3_aspect_anchor_loss(
            outputs,
            ref_622b_outputs,
            valid_mask=valid_mask,
            include_taste_direct=include_taste_direct,
        )
        if float(anchor_v3_aspect_weight) > 0.0 and ref_622b_outputs is not None
        else outputs["aspects"].new_zeros((), dtype=torch.float32)
    )
    l_dino = (
        compute_preview_parity_dino_loss(outputs["aspects"], ema_full_aspects, valid_mask=valid_mask)
        if float(dino_preview_weight) > 0.0 and ema_full_aspects is not None
        else outputs["aspects"].new_zeros((), dtype=torch.float32)
    )
    l_teach = (
        compute_optional_teacher_distill_loss(
            outputs,
            teacher_targets,
            teacher_masks,
            vocal_teacher_emb=vocal_teacher_emb,
            vocal_teacher_mask=vocal_teacher_mask,
            vocal_teacher_weight=vocal_teacher_weight,
        )
        if (teacher_targets or vocal_teacher_emb is not None)
        else outputs["aspects"].new_zeros((), dtype=torch.float32)
    )

    total = (
        float(uniformity_cov_weight) * l_cov
        + float(uniformity_var_weight) * l_var
        + float(cross_aspect_decorr_weight) * l_decorr
        + float(anchor_622b_weight) * l_anc
        + float(anchor_v3_aspect_weight) * l_anc_v3
        + float(dino_preview_weight) * l_dino
        + float(optional_teacher_weight) * l_teach
    )
    return EncoderV3LossOutput(
        total=total,
        uniformity_cov=l_cov,
        uniformity_var=l_var,
        cross_aspect_decorr=l_decorr,
        anchor_622b=l_anc,
        dino_preview=l_dino,
        optional_teachers=l_teach,
        anchor_v3_aspect=l_anc_v3,
    )
